r"""PSML-only pseudopotential parser and confined NAO radial basis loader.

Theory:
    Parses norm-conserving ``.psml`` (v1.0/v1.1) XML pseudopotentials exclusively
    (rejecting legacy ``.psf`` files) to extract:

    - Semilocal / local pseudopotential :math:`V_{\text{loc}}(r)` (Hartree)
    - Separable Kleinman-Bylander (KB) projectors :math:`\chi_{lj}(r)` and energies
      :math:`E^{\text{KB}}_{lj}` (supporting both scalar-relativistic and :math:`j`-dependent
      spin-orbit coupling channels)
    - Valence density :math:`\rho^{\text{NA}}(r)` and pseudo-core charge :math:`\rho^{\text{core}}(r)`
    - Neutral-atom screening potential :math:`V^{\text{NA}}(r) = V_{\text{loc}}(r) + V_H[\rho^{\text{NA}}](r)`

    Confined Numerical Atomic Orbitals (NAOs) :math:`\phi_{nl\zeta m}(\mathbf{r}) = R_{nl\zeta}(r) Y_{lm}(\hat{\mathbf{r}})`
    are loaded from ``.ion.json`` tables (or generated as smooth Sankey-confined
    split-valence orbitals) with unique sequential ``pao_iz`` shell indices.

Algorithm:
    Uses ``lxml.etree`` / ``xml.etree.ElementTree`` to parse PSML XML into
    uniform radial tables on ``[0, r_max]``, solves the 1D radial Poisson integral
    for :math:`V_H[\rho^{\text{NA}}](r)` via cumulative trapezoidal quadrature, and
    constructs ``SpeciesData``, ``BasisData``, and ``SparsePattern`` PyTrees.

Invariants:
    - Legacy ``.psf`` files raise ``ValueError`` explicitly.
    - Every orbital shell gets a strictly unique sequential ``pao_iz`` counter.
    - :math:`4\pi \int_0^\infty r^2 \rho^{\text{NA}}(r)\,dr = Z_{\text{val}}` (normalized).
    - :math:`V^{\text{NA}}(r) \to 0` smoothly beyond :math:`r_c^{\text{NA}}`.

SIESTA Mapping:
    Replaces ``atom.F``, ``basis_specs.f``, ``psml_wrappers.F90``, ``atmfuncs.F``,
    and supercell neighbor list initialization in ``listsc_init``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import jax.numpy as jnp
import numpy as np
from dataclasses import replace
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from jax_siesta.core.types import BasisData, SparsePattern, SpeciesData, Structure

_L_MAP = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_HA_PER_UNIT = {
    "hartree": 1.0,
    "ha": 1.0,
    "rydberg": 0.5,
    "ry": 0.5,
    "ev": 1.0 / 27.211386245988,
}
_BOHR_PER_UNIT = {
    "bohr": 1.0,
    "a0": 1.0,
    "angstrom": 1.0 / 0.529177210903,
    "ang": 1.0 / 0.529177210903,
}


_MIN_RADIAL_POINTS = 401


def _uniform_grid_from_sources(sources: list[np.ndarray], r_max: float, min_points: int = _MIN_RADIAL_POINTS) -> np.ndarray:
    """Uniform grid on ``[0, r_max]`` at least as fine as the finest source grid spacing.

    SIESTA ``.ion.xml`` tables use a separate fine grid per function (e.g. 0.0046 Bohr for a Co 3s semicore
    PAO); a fixed coarse grid with linear interpolation loses accuracy in S, T and V_KB (review H2).
    """
    steps = [float(np.min(np.diff(r))) for r in sources if len(r) > 1 and float(np.min(np.diff(r))) > 0.0]
    d_min = min(steps) if steps else r_max / (min_points - 1)
    n_pts = max(min_points, int(np.ceil(r_max / d_min)) + 1)
    return np.linspace(0.0, r_max, n_pts, dtype=np.float64)


def _spline_resample(r_src: np.ndarray, f_src: np.ndarray, r_dst: np.ndarray, power: int = 0) -> np.ndarray:
    """Cubic-spline resampling of ``f_src(r) * r**power``, zero beyond the last source point."""
    cs = CubicSpline(np.asarray(r_src, dtype=np.float64), np.asarray(f_src, dtype=np.float64))
    inside = r_dst <= float(r_src[-1]) + 1e-12
    vals = cs(np.clip(r_dst, float(r_src[0]), float(r_src[-1]))) * (r_dst**power if power else 1.0)
    return np.where(inside, vals, 0.0)


def _parse_float_array(text: str | None) -> np.ndarray:
    if not text or not text.strip():
        return np.array([], dtype=np.float64)
    return np.fromstring(text.strip(), sep=" ", dtype=np.float64)


def _strip_xml_namespaces(root: ET.Element) -> None:
    """Strip XML namespace prefixes in-place for uniform PSML v1.0/v1.1 querying."""
    for elem in root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]


def _parse_ion_xml_two_col(radfunc_el: ET.Element | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse SIESTA ``.ion.xml`` ``<radfunc><data>`` two-column ``(r_bohr, value)`` table."""
    if radfunc_el is None:
        return None
    data_el = radfunc_el.find("data")
    if data_el is None or not data_el.text:
        return None
    arr = np.fromstring(data_el.text.strip(), sep=" ", dtype=np.float64)
    if len(arr) < 4 or len(arr) % 2 != 0:
        return None
    pts = arr.reshape(-1, 2)
    return pts[:, 0], pts[:, 1]


# Sets of a PSML file that hold a complete operator without j dependence, in the order of preference.
_SCALAR_SETS = ("scalar_relativistic", "non_relativistic", "spin_average", "")
# Sets that are only parts of an operator (the spin-orbit or spin-difference term): never used alone.
_PARTIAL_SETS = ("spin_orbit", "spin_difference", "up", "down")


def _is_j_dependent(block: ET.Element, child: str) -> bool:
    """Whether a ``<nonlocal-projectors>`` / ``<semilocal-potentials>`` block holds ``j``-dependent (lj) entries."""
    if block.get("set", "").lower() == "lj":
        return True
    # any entry with j (an s channel may be written without j=1/2, as in the synthetic Co fixture)
    return any(e.get("j") is not None for e in block.findall(child))


def select_psml_set(root: ET.Element, tag: str, spin_orbit: bool) -> tuple[ET.Element | None, str]:
    r"""Choose the ``<nonlocal-projectors>`` or ``<semilocal-potentials>`` block of a PSML file for a spin mode.

    Theory:
        A fully relativistic PSML file (``relativity="dirac"``) may carry several sets: ``scalar_relativistic``
        (the :math:`j`-average), ``spin_orbit`` (only the spin-orbit difference, not a complete operator) and
        ``lj`` (one projector or potential per :math:`l, j = l \pm 1/2`). Spin-orbit coupling needs the ``lj``
        set; every other spin mode needs a set without :math:`j` dependence. The order of the blocks in the file
        carries no meaning.

    Algorithm:
        A block is ``j``-dependent when its ``set`` is ``lj`` or any entry has a ``j`` attribute (the synthetic
        test fixtures label such a block ``spin_orbit`` and write the ``s`` channel without ``j``). With ``spin_orbit`` the first ``j``-dependent block is
        returned, else the first complete set without ``j`` (``scalar_relativistic``, ``non_relativistic``,
        ``spin_average``, unlabelled). Without ``spin_orbit`` the preference is reversed: a set without ``j``,
        else the ``j``-dependent one (the caller averages it over ``j``). ``spin_orbit`` / ``spin_difference`` /
        ``up`` / ``down`` sets without ``j`` are never returned.

    Parameters:
        root: ``<psml>`` element (namespaces stripped).
        tag: ``"nonlocal-projectors"`` or ``"semilocal-potentials"``.
        spin_orbit: Whether the run has spin-orbit coupling (``nspin`` 8).

    Returns:
        ``(block, kind)`` with ``kind`` ``"lj"`` (``j``-dependent), the set name of a block without ``j``
        (``"scalar_relativistic"``...; ``"unlabelled"`` without a ``set`` attribute), or ``(None, "none")``.

    Invariants:
        - The result does not depend on the order of the blocks in the file.
        - With ``spin_orbit`` a ``j``-dependent block is returned whenever the file has one; without it, a block
          without ``j`` whenever the file has one.

    SIESTA Mapping:
        ``get_psml_kbprojs`` in ``atom.F`` (``ps_Projector_Filter`` with ``SET_LJ`` when ``lj_projs``, i.e.
        ``spin%SO_offsite``, else ``SET_SREL`` / ``SET_NONREL`` / ``SET_SPINAVE``) and ``m_ncps_translators``
        for the semilocal potentials. SIESTA stops where this returns a ``j``-dependent block for a run without
        spin-orbit (no scalar-relativistic projectors) and where it returns no ``j``-dependent block for a
        spin-orbit run; those decisions are left to the caller.
    """
    child = "proj" if tag == "nonlocal-projectors" else "slps"
    blocks = root.findall(tag)
    lj = [b for b in blocks if _is_j_dependent(b, child)]
    scalar = [b for b in blocks if b not in lj and b.get("set", "").lower() not in _PARTIAL_SETS]
    scalar.sort(key=lambda b: _SCALAR_SETS.index(b.get("set", "").lower()) if b.get("set", "").lower() in _SCALAR_SETS else len(_SCALAR_SETS))
    first, second = (lj, scalar) if spin_orbit else (scalar, lj)
    for group in (first, second):
        if group:
            blk = group[0]
            if blk in lj:
                return blk, "lj"
            return blk, blk.get("set", "").lower() or "unlabelled"
    return None, "none"


def psml_relativistic_content(psml_path: str | Path) -> dict[str, Any]:
    r"""What a PSML file offers for spin-orbit coupling: its relativity and its projector and potential sets.

    Theory:
        Spin-orbit coupling (``nspin`` 8) is taken from ``j``-dependent Kleinman-Bylander projectors. A file is
        fully relativistic (``relativity="dirac"``) or not; a fully relativistic file may still lack the ``lj``
        projectors (only semilocal potentials, or only the ``scalar_relativistic`` and ``spin_orbit`` sets), and
        then jsiesta cannot honour a spin-orbit run with it.

    Algorithm:
        Parses the XML and classifies the ``<nonlocal-projectors>`` and ``<semilocal-potentials>`` blocks as in
        :func:`select_psml_set`.

    Parameters:
        psml_path: PSML file.

    Returns:
        A dict with the keys ``relativity`` (str), ``projector_sets`` and ``semilocal_sets`` (tuples of set
        names), ``has_lj_projectors`` and ``fully_relativistic`` (bool); a set is named ``"lj"`` when it is
        ``j``-dependent. ``fully_relativistic`` is true for ``relativity="dirac"`` or any ``lj`` /
        ``spin_orbit`` set.

    Invariants:
        Reads the file only; never raises for a well-formed PSML file.

    SIESTA Mapping:
        ``ps_PseudoAtomSpec_Get(relativity=...)`` and the set filters of libpsml used in ``atom.F``.
    """
    root = ET.fromstring(Path(psml_path).read_bytes())
    _strip_xml_namespaces(root)
    spec = root.find("pseudo-atom-spec")
    relativity = (spec.get("relativity", "") if spec is not None else "").lower()

    def names(tag: str, child: str) -> tuple[str, ...]:
        return tuple(
            "lj" if _is_j_dependent(b, child) else (b.get("set", "").lower() or "unlabelled") for b in root.findall(tag)
        )

    proj = names("nonlocal-projectors", "proj")
    semi = names("semilocal-potentials", "slps")
    return {
        "relativity": relativity,
        "projector_sets": proj,
        "semilocal_sets": semi,
        "has_lj_projectors": "lj" in proj,
        "fully_relativistic": relativity == "dirac" or any(s in ("lj", "spin_orbit") for s in proj + semi),
    }


def _radial_hartree_potential(r: np.ndarray, rho: np.ndarray) -> np.ndarray:
    r"""Compute :math:`V_H[\rho](r) = \frac{4\pi}{r}\int_0^r r'^2\rho\,dr' + 4\pi\int_r^\infty r'\rho\,dr'`."""
    n = len(r)
    dr = np.diff(r)
    integrand_inner = 4.0 * np.pi * (r**2) * rho
    integrand_outer = 4.0 * np.pi * r * rho

    q_inner = np.zeros(n, dtype=np.float64)
    q_inner[1:] = np.cumsum(0.5 * (integrand_inner[:-1] + integrand_inner[1:]) * dr)

    tail_outer = np.zeros(n, dtype=np.float64)
    rev_int = 0.5 * (integrand_outer[:-1] + integrand_outer[1:]) * dr
    tail_outer[:-1] = np.cumsum(rev_int[::-1])[::-1]

    v_h = np.zeros(n, dtype=np.float64)
    v_h[1:] = q_inner[1:] / r[1:] + tail_outer[1:]
    v_h[0] = tail_outer[0]
    return v_h


def _generate_confined_pao_orbitals(
    r_grid: np.ndarray,
    shells: list[tuple[int, int]],
    z_val: float,
    rcut: float = 6.0,
    zeta_count: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], list[int], list[float]]:
    """Generate smooth Sankey-confined split-valence PAO radial orbitals on ``[0, rcut]``."""
    pao_r = np.linspace(0.0, rcut, 201, dtype=np.float64)
    vals: list[np.ndarray] = []
    pao_l: list[int] = []
    pao_n: list[int] = []
    pao_zeta: list[int] = []
    pao_rcut: list[float] = []

    for zeta in range(1, zeta_count + 1):
        for n_q, l_q in shells:
            alpha = (1.05 if zeta == 1 else 2.15) * (1.0 + 0.22 * z_val / max(n_q, 1))
            cut = np.exp(-0.15 / np.maximum(rcut - pao_r, 1e-4))
            cut[-1] = 0.0
            rad = (pao_r**l_q) * np.exp(-alpha * pao_r) * cut
            norm = float(np.sqrt(np.trapezoid((rad**2) * (pao_r**2), pao_r)))
            if norm > 0.0:
                rad = rad / norm
            vals.append(rad)
            pao_l.append(l_q)
            pao_n.append(n_q)
            pao_zeta.append(zeta)
            pao_rcut.append(rcut)
    return pao_r, np.stack(vals, axis=0), pao_l, pao_n, pao_zeta, pao_rcut


def _resample_last_axis(r: np.ndarray, values: np.ndarray, n_new: int) -> tuple[np.ndarray, np.ndarray]:
    """Cubic-spline resample ``values[..., :]`` given on ``r`` onto ``n_new`` uniform points of ``[r[0], r[-1]]``."""
    r_new = np.linspace(float(r[0]), float(r[-1]), n_new)
    return r_new, np.asarray(CubicSpline(r, values, axis=-1)(r_new), dtype=np.float64)


def _resample_rows_on_support(
    r: np.ndarray, rows: np.ndarray, n_new: int, cuts: Any, zero_at_cut: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Resample each row of ``rows`` (on ``r``) onto ``n_new`` uniform points, splining it below its cut only.

    A radial function that ends at its cut-off radius with a kink (an orbital, ``rho_NA``) or a jump (``V_NA``) is
    smooth on its support; a spline across the cut rings inside it. With ``zero_at_cut`` the row goes to zero at its
    cut (orbitals, densities); otherwise the spline of the points below the cut is continued up to it. Zero beyond.
    """
    r_new = np.linspace(float(r[0]), float(r[-1]), n_new)
    out = np.zeros(rows.shape[:-1] + (n_new,), dtype=np.float64)
    for i, (row, cut) in enumerate(zip(rows, cuts, strict=True)):
        cut = min(float(cut), float(r[-1]))
        keep = r < cut - 1e-9
        if cut >= float(r[-1]) or int(np.sum(keep)) < 4:
            out[i] = CubicSpline(r, row)(r_new)
            continue
        xs, ys = (np.append(r[keep], cut), np.append(row[keep], 0.0)) if zero_at_cut else (r[keep], row[keep])
        out[i] = np.where(r_new < cut, CubicSpline(xs, ys)(np.minimum(r_new, cut)), 0.0)
    return r_new, out


def unify_species_tables(species: list[SpeciesData]) -> list[SpeciesData]:
    r"""Give all species radial tables of equal length so the C++ kernels can stack them.

    Theory:
        The FFI kernels store the PAO, Kleinman-Bylander and neutral-atom tables of all species in one rectangular
        array on a uniform grid ``[0, r_max]``. Species whose tables come from sources of different density (for
        example H and O ``.ion.xml`` files) must therefore be put on a common point count without losing accuracy:
        the finest table sets the count and shorter ones are resampled with a cubic spline (not linearly,
        review H2 / D-017). Orbitals, projectors, ``V_NA`` and ``rho_NA`` are splined on their own support, up to
        their cut-off radius (a spline across the cut rings inside it, D-083); ``rho_NA`` keeps its charge under the
        trapezoid rule.

    Algorithm:
        Takes the largest ``len(r_grid)``, ``len(pao_r)`` and ``len(kb_r)`` over the species and resamples the
        arrays defined on each grid; species already at that length are returned unchanged.

    Parameters:
        species: Species of one calculation.

    Returns:
        New list in the same order (the input objects are not modified).

    Invariants:
        - Each ``r_max`` is unchanged; a single species, or species with equal lengths, are returned as is.
        - Afterwards all ``r_grid``, all ``pao_r`` and all ``kb_r`` have one common length.

    SIESTA Mapping:
        None; SIESTA keeps per-species tables and interpolates each one separately.
    """
    if len(species) < 2:
        return list(species)
    n_r = max(int(sp.r_grid.shape[0]) for sp in species)
    n_pao = max(int(sp.pao_r.shape[0]) for sp in species)
    n_kb = max(int(sp.kb_r.shape[0]) for sp in species)
    out: list[SpeciesData] = []
    for sp in species:
        changes: dict[str, Any] = {}
        if int(sp.r_grid.shape[0]) != n_r:
            r0 = np.asarray(sp.r_grid, dtype=np.float64)
            r_new = None
            for name in ("v_local", "rho_core", "tau_core"):
                arr = getattr(sp, name)
                if arr is None:
                    continue
                r_new, new = _resample_last_axis(r0, np.asarray(arr, dtype=np.float64), n_r)
                changes[name] = jnp.asarray(new, dtype=jnp.float64)
            # V_NA jumps to zero at rcut_na and rho_NA has a kink where it ends: splined on their supports (D-083)
            v_na = np.asarray(sp.v_na, dtype=np.float64)
            rho = np.asarray(sp.rho_na, dtype=np.float64)
            v_last = int(np.nonzero(v_na)[0][-1]) if np.any(v_na) else r0.size - 1
            v_end = float(r0[min(v_last + 1, r0.size - 1)])
            if float(r0[v_last]) < float(sp.rcut_na) <= v_end:
                v_end = float(sp.rcut_na)
            rho_end = float(r0[min(int(np.nonzero(rho > 0.0)[0][-1]) + 1, r0.size - 1)]) if np.any(rho > 0.0) else float(r0[-1])
            r_new, v_new = _resample_rows_on_support(r0, v_na[None], n_r, (v_end,), zero_at_cut=False)
            r_new, rho_new = _resample_rows_on_support(r0, rho[None], n_r, (rho_end,), zero_at_cut=True)
            changes["v_na"] = jnp.asarray(v_new[0], dtype=jnp.float64)
            rho_new = np.maximum(rho_new[0], 0.0)
            q_old = float(np.trapezoid(4.0 * np.pi * r0**2 * rho, r0))
            q_new = float(np.trapezoid(4.0 * np.pi * r_new**2 * rho_new, r_new))
            changes["rho_na"] = jnp.asarray(rho_new * (q_old / q_new if q_new > 1e-12 else 1.0), dtype=jnp.float64)
            changes["r_grid"] = jnp.asarray(r_new, dtype=jnp.float64)
        if int(sp.pao_r.shape[0]) != n_pao:
            r_new, new = _resample_rows_on_support(
                np.asarray(sp.pao_r, dtype=np.float64), np.asarray(sp.pao_values, dtype=np.float64), n_pao, sp.pao_rcut, True
            )
            changes["pao_r"], changes["pao_values"] = jnp.asarray(r_new), jnp.asarray(new)
        if int(sp.kb_r.shape[0]) != n_kb:
            r_new, new = _resample_rows_on_support(
                np.asarray(sp.kb_r, dtype=np.float64), np.asarray(sp.kb_projectors, dtype=np.float64), n_kb, sp.kb_rcut, False
            )
            changes["kb_r"], changes["kb_projectors"] = jnp.asarray(r_new), jnp.asarray(new)
        out.append(replace(sp, **changes) if changes else sp)
    return out


class PSMLBasisLoader:
    """PSML-only pseudopotential & NAO basis loader implementing ``BasisAndPseudos``.

    Theory:
        Enforces PSML-only norm-conserving pseudopotential ingestion, computes
        short-range neutral-atom screening :math:`V^{\text{NA}}(r)`, and organizes
        orbital and KB projector index tables across unit-cell atoms.

    Algorithm:
        Parses ``.psml`` XML and optional ``.ion.json`` radial basis tables,
        resampling radial functions onto dense uniform grids for fast C++ cubic
        spline interpolation.

    Invariants:
        - Rejects ``.psf`` files with ``ValueError``.
        - Guarantees unique sequential ``pao_iz`` shell indices per ``(l, m)``.

    SIESTA Mapping:
        Implements ``BasisAndPseudos`` replacing ``atom.F`` and ``basis_specs.f``.
    """

    def load_species(
        self,
        symbol: str,
        psml_path: str,
        ion_path: str | None = None,
        **kwargs: Any,
    ) -> SpeciesData:
        r"""Load one chemical species from a ``.psml`` XML file and optional ``.ion.json``.

        Theory:
            Extracts :math:`V_{\text{loc}}(r)`, :math:`\rho^{\text{NA}}(r)`, :math:`\rho^{\text{core}}(r)`,
            KB projectors :math:`(\chi_{lj}, E^{\text{KB}}_{lj})`, and confined PAOs
            :math:`R_{nl\zeta}(r)`, converting all units explicitly to Bohr and Hartree.

        Algorithm:
            Reads PSML XML grid and radial datasets, normalizes :math:`\rho^{\text{NA}}(r)`
            to :math:`Z_{\text{val}}`, solves 1D radial Poisson for :math:`V^{\text{NA}}(r)`,
            and aligns PAO radial tables onto uniform grids.

        Parameters:
            symbol: Element/species label (e.g. ``"Si"``, ``"Co"``).
            psml_path: Path to ``.psml`` XML pseudopotential file.
            ion_path: Optional path to ``.ion.json`` PAO radial basis table.
            **kwargs: Optional ``rcut_bohr`` or ``zeta_count`` overrides when generating PAOs;
                ``prefer_lj_projectors`` (spin-orbit run): the ``j``-dependent projectors of the ``.ion.xml`` file
                when it has them, else the ``lj`` set of the PSML file (:func:`select_psml_set`, independent of
                the order of its blocks), else the ``.ion.xml`` projectors without ``j``. Without it the
                ``.ion.xml`` projectors are used when present (``lj`` ones are averaged over ``j`` by
                ``build_basis``), else the set of the PSML file without ``j`` (or its ``lj`` set).

        Returns:
            Immutable ``SpeciesData`` PyTree.

        Invariants:
            - Raises ``ValueError`` if ``psml_path`` ends with ``.psf`` or lacks ``<psml>``, or when the file has
              only semilocal potentials and no ``.ion.xml`` projectors (the nonlocal part would be zero).
            - ``has_spin_orbit`` is true exactly when the projectors taken are ``j``-dependent.

        SIESTA Mapping:
            Replaces ``read_psml`` and ``read_ion`` in ``m_psml_parse`` and ``atom.F``; the projector set as
            ``get_psml_kbprojs`` (``lj`` set for off-site spin-orbit).
        """
        p = Path(psml_path)
        if p.suffix.lower() == ".psf":
            raise ValueError(
                f"Legacy .psf format is explicitly unsupported ({p}); provide a .psml pseudopotential."
            )
        if not p.is_file():
            raise FileNotFoundError(f"PSML file not found: {p}")

        raw_bytes = p.read_bytes()
        psml_sha = hashlib.sha256(raw_bytes).hexdigest()
        root = ET.fromstring(raw_bytes)
        _strip_xml_namespaces(root)
        if root.tag != "psml":
            raise ValueError(f"Expected <psml> root element in {p}, got <{root.tag}>.")

        e_unit = root.get("energy_unit", "hartree").lower()
        l_unit = root.get("length_unit", "bohr").lower()
        e_scale = _HA_PER_UNIT.get(e_unit, 1.0)
        l_scale = _BOHR_PER_UNIT.get(l_unit, 1.0)

        pa_spec = root.find("pseudo-atom-spec")
        if pa_spec is None:
            raise ValueError(f"Missing <pseudo-atom-spec> in {p}.")
        atomic_number = int(pa_spec.get("atomic-number", "0"))
        z_val = float(pa_spec.get("z-pseudo", "0.0"))
        mass = float(pa_spec.get("atomic-mass", str(max(1.0, 2.0 * atomic_number))))
        relativity = pa_spec.get("relativity", "scalar").lower()

        shells: list[tuple[int, int]] = []
        occ_map: dict[tuple[int, int], float] = {}
        vc = pa_spec.find("valence-configuration")
        if vc is not None:
            if z_val <= 0.0:
                z_val = float(vc.get("total-valence-charge", "0.0"))
            for sh in vc.findall("shell"):
                n_q = int(sh.get("n", "1"))
                l_raw = sh.get("l", "s").lower()
                l_q = _L_MAP[l_raw] if l_raw in _L_MAP else int(l_raw)
                shells.append((n_q, l_q))
                occ_str = sh.get("occupation")
                if occ_str is not None:
                    occ_map[(n_q, l_q)] = occ_map.get((n_q, l_q), 0.0) + float(occ_str)
        if not shells:
            shells = [(1, 0)]

        grid_el = root.find("grid/grid-data")
        if grid_el is None:
            raise ValueError(f"Missing <grid><grid-data> in {p}.")
        r_raw = _parse_float_array(grid_el.text) * l_scale
        if len(r_raw) < 10:
            raise ValueError(f"PSML radial grid too short ({len(r_raw)} pts) in {p}.")

        # Resolve optional .ion.json or SIESTA-generated .ion.xml basis table early
        # so missing <local-potential> in semilocal PSMLs can fall back cleanly.
        if ion_path is None:
            for cand in (p.with_suffix(".ion.json"), p.with_suffix(".ion.xml")):
                if cand.is_file():
                    ion_path = str(cand)
                    break

        ion_xml_root: ET.Element | None = None
        if ion_path is not None and str(ion_path).endswith(".ion.xml") and Path(ion_path).is_file():
            ion_xml_root = ET.fromstring(Path(ion_path).read_bytes())
            _strip_xml_namespaces(ion_xml_root)
            z_xml = ion_xml_root.findtext("valence")
            if z_xml and z_val <= 0.0:
                z_val = float(z_xml)
            m_xml = ion_xml_root.findtext("mass")
            if m_xml:
                mass = float(m_xml)

        # Parse local potential (with Coulombic -z_val/r tail beyond tabulated span)
        # With a SIESTA .ion.xml, use the local potential SIESTA actually used to build V_NA and the KB
        # projectors (``reduced_vlocal``); it can differ from the PSML one (e.g. Co: SIESTA regenerates it
        # from ``chlocal``, changing the ion self-energy by 24 meV/atom; review H2, D-017).
        vloc_parent = root.find("local-potential")
        vloc_el = vloc_parent.find("radfunc/data") if vloc_parent is not None else None
        ion_has_vlocal = ion_xml_root is not None and ion_xml_root.find("reduced_vlocal/radfunc") is not None
        if vloc_el is not None and vloc_parent is not None and not ion_has_vlocal:
            v_loc_raw = _parse_float_array(vloc_el.text) * e_scale
            loc_grid_el = vloc_parent.find("grid/grid-data")
            r_loc = (
                _parse_float_array(loc_grid_el.text) * l_scale
                if loc_grid_el is not None
                else r_raw[: len(v_loc_raw)]
            )
        elif ion_xml_root is not None:
            rvl_pair = _parse_ion_xml_two_col(ion_xml_root.find("reduced_vlocal/radfunc"))
            if rvl_pair is None:
                raise ValueError(f"Missing both PSML <local-potential> and .ion.xml <reduced_vlocal> in {p}.")
            r_loc, rvl_ry = rvl_pair
            v_loc_raw = np.zeros_like(r_loc)
            nz_mask = r_loc > 1e-10
            v_loc_raw[nz_mask] = (0.5 * rvl_ry[nz_mask] - z_val) / r_loc[nz_mask]
            if len(v_loc_raw) > 2:
                v_loc_raw[0] = v_loc_raw[1] - r_loc[1] * (v_loc_raw[2] - v_loc_raw[1]) / max(
                    r_loc[2] - r_loc[1], 1e-12
                )
        else:
            raise ValueError(f"Missing <local-potential> in {p}.")

        rho_parent = root.find("valence-charge")
        rho_el = rho_parent.find("radfunc/data") if rho_parent is not None else None
        if rho_el is not None:
            rho_na_raw = _parse_float_array(rho_el.text) / (l_scale**3)
            # Official PSML 1.1 stores 4*pi*rho(r) in valence-charge; rescaled below anyway.
            r_rho = r_raw[: len(rho_na_raw)]
        else:
            r_rho = r_raw
            sigma = 1.2
            rho_na_raw = (z_val / (np.pi**1.5 * sigma**3)) * np.exp(-((r_raw / sigma) ** 2))

        # Resample onto a clean uniform radial grid for fast C++ cubic splines
        r_max = min(float(r_raw[-1]), 12.0)
        n_unif = 301
        r_unif = np.linspace(0.0, r_max, n_unif, dtype=np.float64)
        v_loc = np.where(
            r_unif <= float(r_loc[-1]),
            np.interp(r_unif, r_loc, v_loc_raw),
            -z_val / np.maximum(r_unif, 1e-12),
        )
        rho_na = np.maximum(np.interp(r_unif, r_rho, rho_na_raw, right=0.0), 0.0)
        # Ensure exact integral 4*pi*r^2 rho_na dr = z_val
        q_na = float(np.trapezoid(4.0 * np.pi * (r_unif**2) * rho_na, r_unif))
        if q_na > 1e-12:
            rho_na = rho_na * (z_val / q_na)

        v_h_na = _radial_hartree_potential(r_unif, rho_na)
        v_na = v_loc + v_h_na
        # Determine neutral-atom screening cutoff where |v_na| and rho_na drop below 1e-7
        active_idx = np.where((np.abs(v_na) > 1e-7) | (rho_na > 1e-7))[0]
        rcut_na = float(r_unif[min(int(active_idx[-1]) + 5, n_unif - 1)]) if len(active_idx) else 4.0
        taper = np.where(r_unif < rcut_na, 1.0, 0.0)
        v_na = v_na * taper
        rho_na = rho_na * taper
        q_na_cut = float(np.trapezoid(4.0 * np.pi * (r_unif**2) * rho_na, r_unif))
        if q_na_cut > 1e-12:
            rho_na = rho_na * (z_val / q_na_cut)

        # Parse NLCC pseudo-core charge: official PSML v1.1 uses <pseudocore-charge> (4*pi*rho_core)
        # while synthetic fixtures may use <pseudo-core-charge> (already rho_core).
        pc_parent = root.find("pseudocore-charge")
        pc_div_4pi = True
        if pc_parent is None:
            pc_parent = root.find("pseudo-core-charge")
            pc_div_4pi = False
        pc_el = pc_parent.find("radfunc/data") if pc_parent is not None else None
        core_src: tuple[np.ndarray, np.ndarray] | None = None
        tau_src: tuple[np.ndarray, np.ndarray] | None = None
        if pc_el is not None:
            rho_core_raw = _parse_float_array(pc_el.text) / (l_scale**3)
            if pc_div_4pi:
                rho_core_raw = rho_core_raw / (4.0 * np.pi)
            r_core = r_raw[: len(rho_core_raw)]
            core_src = (r_core, rho_core_raw)
            rho_core = np.maximum(np.interp(r_unif, r_core, rho_core_raw, right=0.0), 0.0)
            has_nlcc = bool(np.max(rho_core) > 1e-12)
        else:
            rho_core = np.zeros_like(r_unif)
            has_nlcc = False

        # Parse NLCC pseudo-core kinetic energy density for meta-GGA functionals:
        # official PSML v1.1 stores 4*pi*tau_core (matching <pseudocore-charge>).
        tk_parent = root.find("pseudocore-kinetic-energy-density")
        tk_div_4pi = True
        if tk_parent is None:
            tk_parent = root.find("pseudo-core-kinetic-energy-density")
            tk_div_4pi = False
        tk_el = tk_parent.find("radfunc/data") if tk_parent is not None else None
        if tk_el is not None:
            tau_core_raw = _parse_float_array(tk_el.text) / (l_scale**5)
            if tk_div_4pi:
                tau_core_raw = tau_core_raw / (4.0 * np.pi)
            r_tcore = r_raw[: len(tau_core_raw)]
            tau_src = (r_tcore, tau_core_raw)
            tau_core = np.maximum(np.interp(r_unif, r_tcore, tau_core_raw, right=0.0), 0.0)
            has_tau_core = bool(np.max(tau_core) > 1e-12)
        else:
            tau_core = np.zeros_like(r_unif)
            has_tau_core = False

        # Parse Kleinman-Bylander projectors from .ion.xml (if present) or PSML
        kb_projs: list[np.ndarray] = []
        kb_l: list[int] = []
        kb_j2: list[int] = []
        kb_energies: list[float] = []
        kb_rcut: list[float] = []
        has_soc = False

        # The projectors of the .ion.xml file are used when it has them, as SIESTA does with User.Basis; their j is
        # read (a SIESTA spin-orbit run writes lj projectors with a j attribute), so that a run without spin-orbit
        # averages them over j instead of adding both (before, every .ion.xml projector was taken as j-independent).
        # With spin-orbit (prefer_lj_projectors) and an .ion.xml file without j, the lj set of the PSML file is used
        # (before, the PSML lj set was used even when the .ion.xml file had SIESTA's own lj projectors).
        prefer_lj = bool(kwargs.get("prefer_lj_projectors", False))
        ion_projs = ion_xml_root.findall("kbs/projector") if ion_xml_root is not None else []
        ion_has_j = bool(ion_projs) and all(pr.get("j") is not None for pr in ion_projs)
        psml_nl, psml_kind = select_psml_set(root, "nonlocal-projectors", spin_orbit=prefer_lj)
        use_ion_kbs = bool(ion_projs) and (not prefer_lj or ion_has_j or psml_kind != "lj")
        if use_ion_kbs:
            kb_raw_pairs: list[tuple[np.ndarray, np.ndarray]] = []
            max_kb_rc = 4.0
            for proj in ion_projs:
                parsed = _parse_ion_xml_two_col(proj.find("radfunc"))
                if parsed is None:
                    continue
                r_k, y_k = parsed
                l_val = int(proj.attrib["l"])
                ekb = 0.5 * float(proj.attrib["ref_energy"])  # Ry -> Ha
                rc_kb = float(r_k[-1])
                max_kb_rc = max(max_kb_rc, rc_kb)
                kb_raw_pairs.append((r_k, y_k))
                kb_l.append(l_val)
                j_attr = proj.get("j")
                kb_j2.append(int(round(2.0 * float(j_attr))) if (ion_has_j and j_attr is not None) else 0)
                kb_energies.append(ekb)
                kb_rcut.append(rc_kb)
            has_soc = ion_has_j
            kb_r_unif = _uniform_grid_from_sources([r for r, _ in kb_raw_pairs], max_kb_rc, min_points=201)
            for (r_k, y_k), l_k in zip(kb_raw_pairs, kb_l, strict=True):
                kb_projs.append(_spline_resample(r_k, y_k, kb_r_unif, power=l_k))
        else:
            nl_el = psml_nl
            raw_kb_records: list[tuple[np.ndarray, np.ndarray, float]] = []
            max_kb_rc = 4.0
            if nl_el is not None:
                for proj in nl_el.findall("proj"):
                    l_str = proj.get("l", "s").lower()
                    l_val = _L_MAP[l_str] if l_str in _L_MAP else int(l_str)
                    ekb = float(proj.get("ekb", "0.0")) * e_scale
                    j_attr = proj.get("j")
                    if j_attr is not None:
                        j2_val = int(round(2.0 * float(j_attr)))
                        has_soc = True
                    else:
                        j2_val = 0
                    pdata_el = proj.find("radfunc/data")
                    if pdata_el is None:
                        continue
                    chi_raw = _parse_float_array(pdata_el.text)
                    r_proj = r_raw[: len(chi_raw)]
                    rcut_attr = proj.get("rcut")
                    if rcut_attr is not None:
                        rc_kb = float(rcut_attr) * l_scale
                    else:
                        nz = np.where(np.abs(chi_raw) > 1e-10)[0]
                        rc_idx = min(int(nz[-1]) + 2, len(r_proj) - 1) if len(nz) else 0
                        rc_kb = max(float(r_proj[rc_idx]), 0.5)
                    max_kb_rc = max(max_kb_rc, rc_kb)
                    raw_kb_records.append((r_proj, chi_raw, rc_kb))
                    kb_l.append(l_val)
                    kb_j2.append(j2_val)
                    kb_energies.append(ekb)
                    kb_rcut.append(rc_kb)
            # Cubic splines on a uniform grid of 0.005 Bohr (801 points for 4 Bohr). It was 201 points with linear
            # interpolation: Bi (libpsml 83_Bi_r, semicore 5d) lost 0.31 eV per atom against the projectors SIESTA
            # tabulates from the same file (0.4 meV now). Not as fine as the file's grid: the logarithmic grids of
            # the synthetic fixtures would give 4000 points and several GB in the symmetry tests.
            kb_r_unif = np.linspace(
                0.0, max_kb_rc, max(201, int(np.ceil(max_kb_rc / 0.005)) + 1) if raw_kb_records else 161,
                dtype=np.float64,
            )
            for r_proj, chi_raw, rc_kb in raw_kb_records:
                chi_u = np.where(kb_r_unif <= rc_kb, _spline_resample(r_proj, chi_raw, kb_r_unif), 0.0)
                kb_projs.append(chi_u)

        if not kb_projs and root.find("semilocal-potentials") is not None:
            # Without this the nonlocal part would silently be zero.
            raise ValueError(
                f"{p}: the PSML file has semilocal potentials but no Kleinman-Bylander projectors, and no .ion.xml "
                "file provides them; this loader does not build projectors (generate_species_from_psml does)."
            )
        if not kb_projs:
            kb_r_unif = np.linspace(0.0, 4.0, 161, dtype=np.float64)
            kb_projs = [np.zeros_like(kb_r_unif)]
            kb_l = [0]
            kb_j2 = [0]
            kb_energies = [0.0]
            kb_rcut = [1.0]
        if relativity in ("dirac", "spin-orbit", "spin_orbit"):
            has_soc = has_soc or any(j2 > 0 for j2 in kb_j2)

        # Load .ion.xml, .ion.json basis, or auto-generate confined split-valence PAOs
        if ion_xml_root is not None:
            orbs = ion_xml_root.findall("paos/orbital")
            pao_raw: list[tuple[np.ndarray, np.ndarray, float]] = []
            pao_l_list: list[int] = []
            pao_n_list: list[int] = []
            pao_zeta_list: list[int] = []
            pao_rcut_list: list[float] = []
            max_rc = 0.0
            for orb in orbs:
                parsed = _parse_ion_xml_two_col(orb.find("radfunc"))
                if parsed is None:
                    continue
                r_o, y_o = parsed
                l_o = int(orb.attrib["l"])
                n_o = int(orb.attrib["n"])
                z_o = int(orb.attrib["z"])
                rc_o = float(r_o[-1])
                max_rc = max(max_rc, rc_o)
                # SIESTA .ion.xml stores R_{nl}(r) / r^l; jsiesta stores R_{nl}(r)
                pao_raw.append((r_o, y_o, rc_o))
                pao_l_list.append(l_o)
                pao_n_list.append(n_o)
                pao_zeta_list.append(z_o)
                pao_rcut_list.append(rc_o)
            pao_r = _uniform_grid_from_sources([r for r, _, _ in pao_raw], max_rc)
            pao_vals_list = [
                _spline_resample(r_o, y_o, pao_r, power=l_o)
                for (r_o, y_o, _rc), l_o in zip(pao_raw, pao_l_list, strict=True)
            ]
            pao_values = np.stack(pao_vals_list, axis=0)

            # Use SIESTA exact V_NA, core, and atomic PAO rho_atm on aligned uniform grid
            vna_pair = _parse_ion_xml_two_col(ion_xml_root.find("vna/radfunc"))
            core_pair = _parse_ion_xml_two_col(ion_xml_root.find("core/radfunc"))
            if vna_pair is not None:
                r_vna_x, vna_ry_x = vna_pair
                rcut_na = float(r_vna_x[-1])
                r_unif_new = _uniform_grid_from_sources([r_vna_x], max(rcut_na, 8.0))
                v_na = 0.5 * _spline_resample(r_vna_x, vna_ry_x, r_unif_new)
                v_loc = np.where(
                    r_unif_new <= float(r_loc[-1]),
                    _spline_resample(r_loc, v_loc_raw, r_unif_new),
                    -z_val / np.maximum(r_unif_new, 1e-12),
                )
                # Reconstruct exact SIESTA neutral-atom density from first-zeta PAOs
                rho_atm = np.zeros_like(r_unif_new)
                for l_o, n_o, z_o, r_vals_u in zip(
                    pao_l_list, pao_n_list, pao_zeta_list, pao_vals_list, strict=True
                ):
                    if z_o == 1:
                        occ = occ_map.get((n_o, l_o), 0.0)
                        if occ > 0.0:
                            r_on_u = _spline_resample(pao_r, r_vals_u, r_unif_new)
                            rho_atm += (occ / (4.0 * np.pi)) * (r_on_u**2)
                q_atm = float(np.trapezoid(4.0 * np.pi * (r_unif_new**2) * rho_atm, r_unif_new))
                if q_atm > 1e-12:
                    rho_na = rho_atm * (z_val / q_atm)
                else:
                    rho_na = np.maximum(np.interp(r_unif_new, r_rho, rho_na_raw, right=0.0), 0.0)
                    q_fallback = float(np.trapezoid(4.0 * np.pi * (r_unif_new**2) * rho_na, r_unif_new))
                    if q_fallback > 1e-12:
                        rho_na = rho_na * (z_val / q_fallback)
                if core_pair is not None:
                    r_c_x, rho_c_x = core_pair
                    rho_core = np.maximum(_spline_resample(r_c_x, rho_c_x, r_unif_new), 0.0)
                    has_nlcc = bool(np.max(rho_core) > 1e-12)
                elif core_src is not None:  # from the PSML grid, not through the coarse linear table above (D-083)
                    rho_core = np.maximum(_spline_resample(*core_src, r_unif_new), 0.0)
                else:
                    rho_core = np.zeros_like(r_unif_new)
                tau_core = (
                    np.maximum(_spline_resample(*tau_src, r_unif_new), 0.0)
                    if tau_src is not None
                    else np.zeros_like(r_unif_new)
                )
                r_unif = r_unif_new
        elif ion_path is not None and Path(ion_path).is_file():
            ion_data = json.loads(Path(ion_path).read_text(encoding="utf-8"))
            orbs = ion_data["orbitals"]
            max_rc = max(float(o["rcut_bohr"]) for o in orbs)
            pao_r = np.linspace(0.0, max_rc, 201, dtype=np.float64)
            pao_vals_list = []
            pao_l_list = []
            pao_n_list = []
            pao_zeta_list = []
            pao_rcut_list = []
            for o in orbs:
                r_o = np.asarray(o["r_bohr"], dtype=np.float64)
                v_o = np.asarray(o["values"], dtype=np.float64)
                rc_o = float(o["rcut_bohr"])
                interp_v = np.where(pao_r <= rc_o, np.interp(pao_r, r_o, v_o, right=0.0), 0.0)
                pao_vals_list.append(interp_v)
                pao_l_list.append(int(o["l"]))
                pao_n_list.append(int(o["n"]))
                pao_zeta_list.append(int(o["zeta"]))
                pao_rcut_list.append(rc_o)
            pao_values = np.stack(pao_vals_list, axis=0)
        else:
            pao_r, pao_values, pao_l_list, pao_n_list, pao_zeta_list, pao_rcut_list = (
                _generate_confined_pao_orbitals(
                    r_unif,
                    shells,
                    z_val,
                    rcut=float(kwargs.get("rcut_bohr", 6.0)),
                    zeta_count=int(kwargs.get("zeta_count", 2)),
                )
            )

        # Assign unique sequential radial pao_iz counter per angular momentum l
        iz_counter: dict[int, int] = {}
        pao_iz_list: list[int] = []
        for l_val in pao_l_list:
            cnt = iz_counter.get(l_val, 0)
            pao_iz_list.append(cnt)
            iz_counter[l_val] = cnt + 1

        return SpeciesData(
            symbol=symbol,
            atomic_number=atomic_number,
            valence_charge=z_val,
            mass_amu=mass,
            r_grid=jnp.asarray(r_unif, dtype=jnp.float64),
            v_local=jnp.asarray(v_loc, dtype=jnp.float64),
            v_na=jnp.asarray(v_na, dtype=jnp.float64),
            rho_na=jnp.asarray(rho_na, dtype=jnp.float64),
            rho_core=jnp.asarray(rho_core, dtype=jnp.float64),
            pao_r=jnp.asarray(pao_r, dtype=jnp.float64),
            pao_values=jnp.asarray(pao_values, dtype=jnp.float64),
            pao_l=tuple(pao_l_list),
            pao_n=tuple(pao_n_list),
            pao_zeta=tuple(pao_zeta_list),
            pao_iz=tuple(pao_iz_list),
            pao_rcut=tuple(pao_rcut_list),
            kb_r=jnp.asarray(kb_r_unif, dtype=jnp.float64),
            kb_projectors=jnp.asarray(np.stack(kb_projs, axis=0), dtype=jnp.float64),
            kb_l=tuple(kb_l),
            kb_j2=tuple(kb_j2),
            kb_energies=jnp.asarray(kb_energies, dtype=jnp.float64),
            kb_rcut=tuple(kb_rcut),
            has_nlcc=has_nlcc,
            has_spin_orbit=has_soc,
            rcut_na=rcut_na,
            psml_sha256=psml_sha,
            tau_core=jnp.asarray(tau_core, dtype=jnp.float64),
            has_tau_core=has_tau_core,
        )

    def build_basis(
        self,
        structure: Structure,
        species_map: dict[str, SpeciesData],
        include_soc_projectors: bool = False,
    ) -> BasisData:
        """Assemble flat unit-cell NAO and KB projector index tables across all atoms.

        Theory:
            Expands each radial shell :math:`(n, l, \\zeta)` into :math:`2l + 1` real
            spherical harmonic orbitals ordered canonically :math:`m \\in [-l, l]`,
            and similarly expands KB projectors.

        Algorithm:
            Iterates unit-cell atoms, accumulating flat tuples and JAX arrays for
            O(1) orbital-to-atom and orbital-to-shell lookup.

        Parameters:
            structure: Periodic or molecular ``Structure``.
            species_map: Mapping from species label to ``SpeciesData``.
            include_soc_projectors: If ``False``, collapses ``j``-split KB channels
                to scalar-relativistic channels when present, or keeps scalar channels.

        Returns:
            Immutable ``BasisData`` PyTree.

        Invariants:
            - ``len(atom_orb_offsets) == structure.n_atoms + 1``.
            - ``total_valence_electrons == sum(valence_charge)``.

        SIESTA Mapping:
            Replaces ``atomlist.F`` (``iphorb``, ``iaorb``, ``lasto``, ``iphkb``).
        """
        ordered_species: list[SpeciesData] = unify_species_tables(
            [species_map[lbl] for lbl in structure.species_labels]
        )
        orb_atom: list[int] = []
        orb_species: list[int] = []
        orb_shell: list[int] = []
        orb_l: list[int] = []
        orb_m: list[int] = []
        orb_iz: list[int] = []
        orb_rcut: list[float] = []
        atom_offsets: list[int] = [0]

        kb_atom: list[int] = []
        kb_species: list[int] = []
        kb_l: list[int] = []
        kb_m: list[int] = []
        kb_j2: list[int] = []
        kb_energies: list[float] = []
        kb_rcut: list[float] = []

        total_z_val = 0.0
        for ia, sp_idx in enumerate(structure.species_indices):
            sp = ordered_species[sp_idx]
            total_z_val += sp.valence_charge
            for sh_idx, (l_q, iz_q, rc_q) in enumerate(
                zip(sp.pao_l, sp.pao_iz, sp.pao_rcut, strict=True)
            ):
                for m_q in range(-l_q, l_q + 1):
                    orb_atom.append(ia)
                    orb_species.append(sp_idx)
                    orb_shell.append(sh_idx)
                    orb_l.append(l_q)
                    orb_m.append(m_q)
                    orb_iz.append(iz_q)
                    orb_rcut.append(rc_q)
            atom_offsets.append(len(orb_atom))

            sp_kb_e = np.asarray(sp.kb_energies, dtype=np.float64)
            for k_idx, (l_k, j2_k, rc_k) in enumerate(
                zip(sp.kb_l, sp.kb_j2, sp.kb_rcut, strict=True)
            ):
                if not include_soc_projectors and j2_k > 0 and l_k > 0:
                    # Weight by (2j+1)/(2*(2l+1)) when using scalar average or keep all if SOC
                    weight = (j2_k + 1.0) / (2.0 * (2 * l_k + 1.0))
                else:
                    weight = 1.0
                ek_val = float(sp_kb_e[k_idx]) * weight
                for m_k in range(-l_k, l_k + 1):
                    kb_atom.append(ia)
                    kb_species.append(sp_idx)
                    kb_l.append(l_k)
                    kb_m.append(m_k)
                    kb_j2.append(j2_k)
                    kb_energies.append(ek_val)
                    kb_rcut.append(rc_k)

        return BasisData(
            species=tuple(ordered_species),
            n_orb=len(orb_atom),
            n_kb=len(kb_atom),
            total_valence_electrons=total_z_val,
            orb_atom=tuple(orb_atom),
            orb_species=tuple(orb_species),
            orb_shell=tuple(orb_shell),
            orb_l=tuple(orb_l),
            orb_m=tuple(orb_m),
            orb_iz=tuple(orb_iz),
            orb_rcut=jnp.asarray(orb_rcut, dtype=jnp.float64),
            atom_orb_offsets=tuple(atom_offsets),
            kb_atom=tuple(kb_atom),
            kb_species=tuple(kb_species),
            kb_l=tuple(kb_l),
            kb_m=tuple(kb_m),
            kb_j2=tuple(kb_j2),
            kb_energies=jnp.asarray(kb_energies, dtype=jnp.float64),
            kb_rcut=jnp.asarray(kb_rcut, dtype=jnp.float64),
        )


def _expand_ranges(starts: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For ranges ``[starts[g], starts[g] + counts[g])`` return ``(group_of_item, item)`` in range order."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(np.sum(counts))
    group = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    item = np.repeat(np.asarray(starts, dtype=np.int64), counts) + (np.arange(total, dtype=np.int64) - first)
    return group, item


def _triplet_keys(idx: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Unique ``int64`` codes of ``(idx, T)`` rows (integer shifts ``T``), for deduplication."""
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    half = int(np.max(np.abs(t))) + 1
    stride = 2 * half + 1
    return (((idx * stride + (t[:, 0] + half)) * stride + (t[:, 1] + half)) * stride) + (t[:, 2] + half)


def _pattern_shift_box(
    structure: Structure, basis: BasisData, orbital_range_scale: float
) -> tuple[float, list[int], tuple[int, int, int], list[tuple[int, int, int]]]:
    """Interaction range, box half-widths, ``nsc`` and the box shifts (``(0, 0, 0)`` first) of the sparse pattern."""
    cell = np.asarray(structure.cell, dtype=np.float64)
    rc_orb = np.asarray(basis.orb_rcut, dtype=np.float64)
    rc_kb = np.asarray(basis.kb_rcut, dtype=np.float64)
    max_rc_orb = float(np.max(rc_orb)) if len(rc_orb) else 0.0
    max_rc_kb = float(np.max(rc_kb)) if len(rc_kb) else 0.0
    scale = float(orbital_range_scale)
    max_interaction_r = max(2.0 * max_rc_orb + 2.0 * max_rc_kb, scale * 2.0 * max_rc_orb)
    b_norms = np.linalg.norm(np.linalg.inv(cell), axis=1)
    n_half = [int(np.ceil(max_interaction_r * b_norms[ax])) if structure.pbc[ax] else 0 for ax in range(3)]
    nsc = (2 * n_half[0] + 1, 2 * n_half[1] + 1, 2 * n_half[2] + 1)
    shifts_list: list[tuple[int, int, int]] = [(0, 0, 0)]
    for s0 in range(-n_half[0], n_half[0] + 1):
        for s1 in range(-n_half[1], n_half[1] + 1):
            for s2 in range(-n_half[2], n_half[2] + 1):
                if (s0, s1, s2) != (0, 0, 0):
                    shifts_list.append((s0, s1, s2))
    return max_interaction_r, n_half, nsc, shifts_list


def build_sparse_pattern(
    structure: Structure,
    basis: BasisData,
    extra_edges: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    symmetry_closed: bool = False,
    orbital_range_scale: float = 1.0,
) -> SparsePattern:
    r"""Build the interacting static CSR/COO orbital-pair ``SparsePattern``.

    Theory:
        Collects all directed orbital pairs :math:`(\mu, \nu, \mathbf{T})` whose center
        distance :math:`|\mathbf{R}_{I(\nu)} + \mathbf{A}\mathbf{T} - \mathbf{R}_{I(\mu)}|`
        lies within :math:`r_c(\mu) + r_c(\nu)` OR that share an indirect Kleinman-Bylander
        projector bridge :math:`(\mu \leftrightarrow \chi_k \leftrightarrow \nu)`.
        Includes explicit transpose edges :math:`(\nu, \mu, -\mathbf{T})` for exact Hermiticity.
        With ``orbital_range_scale`` above one, pairs out to that multiple of the sum of the radii are included
        as well. Their overlap and semilocal Hamiltonian elements vanish; they carry the density matrix and the
        exchange matrix of a hybrid functional, which do not vanish there.

    Algorithm:
        Determines the supercell bounding box ``nsc`` from the largest orbital and KB cut-offs and the reciprocal
        lattice norms. A k-d tree over the atom images :math:`\mathbf{R}_J + \mathbf{A}\mathbf{T}` (``T`` in the
        box) gives the atom pairs within the largest range (cost linear in the number of atoms at fixed density).
        From them: the direct atom pairs (either direction within the sum of the largest radii), the atom-to-KB
        links, and through their common projector atom the KB-bridged atom pairs. Each atom pair is one block of
        orbital pairs, kept in full when bridged and filtered by :math:`d \le r_c(\mu) + r_c(\nu)` (either
        direction) otherwise; the blocks are written straight into their sorted position, so no global sort of
        the edges is needed, and the transpose of an edge is found through the transposed atom pair. With
        ``extra_edges`` (symmetry closure) the general builder runs instead: all edges and their transposes,
        deduplicated through ``int64`` edge codes and one sort.

    Parameters:
        structure: Periodic/molecular ``Structure``.
        basis: Unit-cell ``BasisData``.
        extra_edges: Optional extra ``(src_orb, dst_unit_orb, (sx, sy, sz))`` edges
            for symmetry closure.
        symmetry_closed: Whether the returned pattern is certified symmetry-closed.
        orbital_range_scale: Factor on the sum of the orbital radii in the pair criterion (at least one).

    Returns:
        Immutable ``SparsePattern`` PyTree.

    Invariants:
        - Every edge ``(u, v, T)`` has its exact Hermitian partner ``(v, u, -T)`` in the table.
        - ``row_ptr[-1] == n_edges``.
        - Edges are sorted by ``(src, cell index, dst)``; the box shifts come first, in
          lexicographic order with ``(0, 0, 0)`` at index 0, and any further shift (from
          KB bridges or ``extra_edges``) is appended in sorted order.
        - Both builders give bitwise identical arrays (``tests/test_setup_scaling.py`` compares the block builder
          with the previous per-atom builder on random, skewed, small and non-periodic cells).

    SIESTA Mapping:
        Replaces ``nsc`` determination and ``hsparse`` in ``hsparse.F`` and ``listsc_init``.
    """
    if float(orbital_range_scale) < 1.0:
        raise ValueError("orbital_range_scale must be at least one.")
    offs = np.asarray(basis.atom_orb_offsets, dtype=np.int64)
    orb_atom = np.asarray(basis.orb_atom, dtype=np.int64)
    atom_ordered = bool(np.all(np.diff(offs) >= 0)) and np.array_equal(
        orb_atom, np.repeat(np.arange(offs.size - 1, dtype=np.int64), np.diff(offs))
    )
    if extra_edges or not atom_ordered:
        return _build_sparse_pattern_general(structure, basis, extra_edges, symmetry_closed, orbital_range_scale)
    return _build_sparse_pattern_blocks(structure, basis, symmetry_closed, orbital_range_scale)


def _build_sparse_pattern_blocks(
    structure: Structure, basis: BasisData, symmetry_closed: bool, orbital_range_scale: float
) -> SparsePattern:
    """Block builder of ``build_sparse_pattern`` (no extra edges; orbitals numbered atom by atom)."""
    cell = np.asarray(structure.cell, dtype=np.float64)
    pos = np.asarray(structure.positions, dtype=np.float64)
    rc_orb = np.asarray(basis.orb_rcut, dtype=np.float64)
    rc_kb = np.asarray(basis.kb_rcut, dtype=np.float64)
    max_rc_orb = float(np.max(rc_orb)) if len(rc_orb) else 0.0
    max_rc_kb = float(np.max(rc_kb)) if len(rc_kb) else 0.0
    scale = float(orbital_range_scale)
    _, n_half, nsc, shifts_list = _pattern_shift_box(structure, basis, scale)
    box_shifts = np.asarray(shifts_list, dtype=np.int64)
    t_box = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)
    n_box = len(shifts_list)
    n_orb = basis.n_orb
    n_atoms = structure.n_atoms
    offs = np.asarray(basis.atom_orb_offsets, dtype=np.int64)
    n_orb_atom = offs[1:] - offs[:-1]
    atom_max_kb = np.zeros(n_atoms, dtype=np.float64)
    if rc_kb.size:
        np.maximum.at(atom_max_kb, np.asarray(basis.kb_atom, dtype=np.int64), rc_kb)
    atom_max_orb = np.zeros(n_atoms, dtype=np.float64)
    if rc_orb.size:
        np.maximum.at(atom_max_orb, np.asarray(basis.orb_atom, dtype=np.int64), rc_orb)
    has_kb = atom_max_kb > 0.0

    # Candidate atom pairs (i, j, s): atom images R_j + A T_s within the largest range (+1e-6 Bohr) of R_i. The
    # distances are then computed as the previous builder did (same expression), so the decisions are identical.
    img = (pos[:, None, :] + t_box[None, :, :]).reshape(-1, 3)
    r_cand = max(scale * 2.0 * max_rc_orb, max_rc_orb + max_rc_kb) + 1e-6
    sdm = cKDTree(pos).sparse_distance_matrix(cKDTree(img), r_cand, output_type="ndarray")
    ci = np.asarray(sdm["i"], dtype=np.int64)
    cimg = np.asarray(sdm["j"], dtype=np.int64)
    del sdm
    cj, cs = cimg // n_box, cimg % n_box
    dvec = img[cimg] - pos[ci]
    dist = np.sqrt(np.einsum("ka,ka->k", dvec, dvec))
    h_box = int(max(n_half)) + 1
    st_box = 2 * h_box + 1

    def _code_box(t: np.ndarray) -> np.ndarray:
        return ((t[:, 0] + h_box) * st_box + (t[:, 1] + h_box)) * st_box + (t[:, 2] + h_box)

    lut = np.full(st_box**3, -1, dtype=np.int64)
    lut[_code_box(box_shifts)] = np.arange(n_box, dtype=np.int64)
    neg_box = lut[_code_box(-box_shifts)]
    # distance of the transposed pair (j, i, -T), as the previous builder computed it from atom j
    dvec = img[ci * n_box + neg_box[cs]] - pos[cj]
    dist_r = np.sqrt(np.einsum("ka,ka->k", dvec, dvec))
    del dvec, img
    thr_atom = scale * (atom_max_orb[ci] + atom_max_orb[cj]) + 1e-9
    dmask = (dist <= thr_atom) | (dist_r <= thr_atom)
    lmask = (dist <= atom_max_orb[ci] + atom_max_kb[cj] + 1e-9) & has_kb[cj]
    del thr_atom

    # KB-bridged atom pairs (i, j, T_ik - T_jk) over all pairs of links (i, K, T_ik), (j, K, T_jk)
    l_order = np.argsort(cj[lmask], kind="stable")
    l_i, l_k, l_t = ci[lmask][l_order], cj[lmask][l_order], box_shifts[cs[lmask][l_order]]
    k_counts = np.bincount(l_k, minlength=n_atoms).astype(np.int64)
    k_offs = np.concatenate(([0], np.cumsum(k_counts)[:-1])).astype(np.int64)
    g_x, g_y = _expand_ranges(k_offs[l_k], k_counts[l_k])
    b_i, b_j, b_t = l_i[g_x], l_i[g_y], l_t[g_x] - l_t[g_y]
    del g_x, g_y, l_i, l_k, l_t

    # Atom pairs keyed by (i, j, code(T)); direct pairs carry both distances
    d_t = box_shifts[cs[dmask]]
    t_half = int(max(np.max(np.abs(b_t)) if b_t.size else 0, np.max(np.abs(box_shifts)))) + 1
    t_stride = 2 * t_half + 1
    n_codes = t_stride**3

    def _t_code(t: np.ndarray) -> np.ndarray:
        return ((t[:, 0] + t_half) * t_stride + (t[:, 1] + t_half)) * t_stride + (t[:, 2] + t_half)

    def _t_decode(c: np.ndarray) -> np.ndarray:
        return np.stack([c // (t_stride * t_stride) - t_half, (c // t_stride) % t_stride - t_half,
                         c % t_stride - t_half], axis=1)  # fmt: skip

    d_key = (ci[dmask] * n_atoms + cj[dmask]) * n_codes + _t_code(d_t)
    d_order = np.argsort(d_key)
    d_key = d_key[d_order]
    d_dist = dist[dmask][d_order]
    d_dist_r = dist_r[dmask][d_order]
    del ci, cj, cs, cimg, dist, dist_r, dmask, lmask, d_t, d_order
    b_key = np.unique((b_i * n_atoms + b_j) * n_codes + _t_code(b_t)) if b_t.size else np.zeros(0, np.int64)
    del b_i, b_j, b_t
    pair_key = np.union1d(d_key, b_key)
    bridged: np.ndarray = np.isin(pair_key, b_key, assume_unique=True)
    del b_key
    in_d = np.searchsorted(d_key, pair_key)
    is_direct = in_d < d_key.size
    is_direct[is_direct] = d_key[in_d[is_direct]] == pair_key[is_direct]
    p_dist: np.ndarray = np.full(pair_key.size, np.inf)
    p_dist_r: np.ndarray = np.full(pair_key.size, np.inf)
    p_dist[is_direct] = d_dist[in_d[is_direct]]
    p_dist_r[is_direct] = d_dist_r[in_d[is_direct]]
    del in_d, is_direct, d_key, d_dist, d_dist_r
    p_code = pair_key % n_codes
    p_i = pair_key // n_codes // n_atoms
    p_j = pair_key // n_codes % n_atoms
    del pair_key

    # Shift table: the box shifts first (in their order), then the other shifts in sorted (code) order
    extra_codes = np.setdiff1d(np.unique(p_code), _t_code(box_shifts))
    shifts_list.extend((int(r[0]), int(r[1]), int(r[2])) for r in _t_decode(extra_codes))
    shifts_np = np.asarray(shifts_list, dtype=np.int64)
    n_sh = len(shifts_list)
    code_to_idx = np.full(n_codes, -1, dtype=np.int64)
    code_to_idx[_t_code(shifts_np)] = np.arange(n_sh, dtype=np.int64)
    p_c = code_to_idx[p_code]

    # Atom pairs in (i, c, j) order; the element (a, b) of the block of pair p goes to its rank in the (src, c, dst)
    # order: rows of atom i, each row running over the blocks of i in order.
    sort_key = (p_i * n_sh + p_c) * n_atoms + p_j
    po = np.argsort(sort_key)
    sort_key = sort_key[po]
    p_i, p_j, p_c, p_code = p_i[po], p_j[po], p_c[po], p_code[po]
    bridged, p_dist, p_dist_r = bridged[po], p_dist[po], p_dist_r[po]
    del po
    n_pairs = int(p_i.size)
    ni = n_orb_atom[p_i]
    nj = n_orb_atom[p_j]
    blk_off = np.concatenate(([0], np.cumsum(ni * nj))).astype(np.int64)
    m_tot = int(blk_off[-1])
    w_i = np.bincount(p_i, weights=nj, minlength=n_atoms).astype(np.int64)
    cum_nj = np.cumsum(nj) - nj
    p_start = np.concatenate(([0], np.cumsum(np.bincount(p_i, minlength=n_atoms))[:-1])).astype(np.int64)
    colpos = cum_nj - cum_nj[np.minimum(p_start[p_i], max(n_pairs - 1, 0))]
    rowbase = np.concatenate(([0], np.cumsum(n_orb_atom * w_i)[:-1])).astype(np.int64)
    del cum_nj, p_start

    pe = np.repeat(np.arange(n_pairs, dtype=np.int64), ni * nj)
    a = np.arange(m_tot, dtype=np.int64) - blk_off[pe]
    b = a % nj[pe]
    a //= nj[pe]
    keep = bridged[pe]
    thr = scale * (rc_orb[offs[p_i[pe]] + a] + rc_orb[offs[p_j[pe]] + b]) + 1e-9
    keep |= p_dist[pe] <= thr
    keep |= p_dist_r[pe] <= thr
    del thr
    rank = rowbase[p_i[pe]] + a * w_i[p_i[pe]] + colpos[pe] + b
    by_rank = np.empty(m_tot, dtype=np.int64)
    by_rank[rank] = np.arange(m_tot, dtype=np.int64)
    del rank
    sel = by_rank[keep[by_rank]]
    del by_rank, keep
    n_edges = int(sel.size)
    pe_s = pe[sel]
    a_s = a[sel]
    b_s = b[sel]
    del pe, a, b
    src_orb = (offs[p_i[pe_s]] + a_s).astype(np.int32)
    dst_unit_orb = (offs[p_j[pe_s]] + b_s).astype(np.int32)
    edge_cell_idx = p_c[pe_s].astype(np.int32)
    # transpose: the element (b, a) of the block of the transposed pair (j, i, -T)
    eidx = np.full(m_tot, -1, dtype=np.int64)
    eidx[sel] = np.arange(n_edges, dtype=np.int64)
    del sel
    t_pair = np.searchsorted(sort_key, (p_j * n_sh + code_to_idx[_t_code(-_t_decode(p_code))]) * n_atoms + p_i)
    transpose_idx = eidx[blk_off[t_pair[pe_s]] + b_s * ni[pe_s] + a_s].astype(np.int32)
    del eidx, t_pair, a_s, b_s
    t_vecs = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)
    edge_vectors = ((pos[p_j] + t_vecs[p_c]) - pos[p_i])[pe_s]
    del pe_s
    row_ptr = np.zeros(n_orb + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(np.bincount(src_orb, minlength=n_orb))
    return SparsePattern(
        n_orb=n_orb,
        n_super_cells=n_sh,
        nsc=(int(nsc[0]), int(nsc[1]), int(nsc[2])),
        cell_shifts=jnp.asarray(np.asarray(shifts_list, dtype=np.int32), dtype=jnp.int32),
        src_orb=jnp.asarray(src_orb, dtype=jnp.int32),
        dst_unit_orb=jnp.asarray(dst_unit_orb, dtype=jnp.int32),
        edge_cell_idx=jnp.asarray(edge_cell_idx, dtype=jnp.int32),
        edge_vectors=jnp.asarray(edge_vectors, dtype=jnp.float64),
        row_ptr=jnp.asarray(row_ptr, dtype=jnp.int32),
        transpose_edge_idx=jnp.asarray(transpose_idx, dtype=jnp.int32),
        symmetry_closed=symmetry_closed,
    )


def _build_sparse_pattern_general(
    structure: Structure,
    basis: BasisData,
    extra_edges: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    symmetry_closed: bool = False,
    orbital_range_scale: float = 1.0,
) -> SparsePattern:
    """General builder of ``build_sparse_pattern`` (all edges and transposes, one sort); used with ``extra_edges``."""
    cell = np.asarray(structure.cell, dtype=np.float64)
    pos = np.asarray(structure.positions, dtype=np.float64)
    rc_orb = np.asarray(basis.orb_rcut, dtype=np.float64)
    rc_kb = np.asarray(basis.kb_rcut, dtype=np.float64)
    max_rc_orb = float(np.max(rc_orb)) if len(rc_orb) else 0.0
    max_rc_kb = float(np.max(rc_kb)) if len(rc_kb) else 0.0
    scale = float(orbital_range_scale)
    if scale < 1.0:
        raise ValueError("orbital_range_scale must be at least one.")
    max_interaction_r = max(2.0 * max_rc_orb + 2.0 * max_rc_kb, scale * 2.0 * max_rc_orb)

    inv_cell = np.linalg.inv(cell)
    # Bounding supercell half-widths along each lattice vector
    b_norms = np.linalg.norm(inv_cell, axis=1)
    n_half = [
        int(np.ceil(max_interaction_r * b_norms[ax])) if structure.pbc[ax] else 0
        for ax in range(3)
    ]
    nsc = tuple(2 * h + 1 for h in n_half)

    # Enumerate supercell shift triplets with (0,0,0) first
    shifts_list: list[tuple[int, int, int]] = [(0, 0, 0)]
    for s0 in range(-n_half[0], n_half[0] + 1):
        for s1 in range(-n_half[1], n_half[1] + 1):
            for s2 in range(-n_half[2], n_half[2] + 1):
                if (s0, s1, s2) != (0, 0, 0):
                    shifts_list.append((s0, s1, s2))
    box_shifts = np.asarray(shifts_list, dtype=np.int64)
    t_box = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)

    n_orb = basis.n_orb
    n_atoms = structure.n_atoms
    orb_atom = np.asarray(basis.orb_atom, dtype=np.int64)
    offs = np.asarray(basis.atom_orb_offsets, dtype=np.int64)
    n_orb_atom = offs[1:] - offs[:-1]

    atom_max_kb = np.zeros(n_atoms, dtype=np.float64)
    if rc_kb.size:
        np.maximum.at(atom_max_kb, np.asarray(basis.kb_atom, dtype=np.int64), rc_kb)
    atom_max_orb = np.zeros(n_atoms, dtype=np.float64)
    if rc_orb.size:
        np.maximum.at(atom_max_orb, orb_atom, rc_orb)

    # Atom-level distances |R_j + A T - R_i| for all (i, j, T): shape (n_atoms, n_atoms, n_shifts) per row i.
    shifted = pos[:, None, :] + t_box[None, :, :]

    def _dist_row(ia: int) -> np.ndarray:
        d = shifted - pos[ia][None, None, :]
        return np.sqrt(np.einsum("jsa,jsa->js", d, d))

    # Atom -> KB-atom links (i, K, T_k): |R_K + A T_k - R_i| <= max rc(orb on i) + max rc(KB on K)
    link_i: list[np.ndarray] = []
    link_k: list[np.ndarray] = []
    link_s: list[np.ndarray] = []
    has_kb = atom_max_kb > 0.0
    dist_rows: list[np.ndarray] = []
    for ia in range(n_atoms):
        d_row = _dist_row(ia)
        dist_rows.append(d_row)
        ka, si = np.nonzero((d_row <= (atom_max_orb[ia] + atom_max_kb)[:, None] + 1e-9) & has_kb[:, None])
        link_i.append(np.full(ka.size, ia, dtype=np.int64))
        link_k.append(ka.astype(np.int64))
        link_s.append(si.astype(np.int64))
    l_i = np.concatenate(link_i) if link_i else np.zeros(0, dtype=np.int64)
    l_k = np.concatenate(link_k) if link_k else np.zeros(0, dtype=np.int64)
    l_t = box_shifts[np.concatenate(link_s)] if link_s else np.zeros((0, 3), dtype=np.int64)
    k_order = np.argsort(l_k, kind="stable")
    k_counts = np.bincount(l_k, minlength=n_atoms).astype(np.int64)
    k_offs = np.concatenate(([0], np.cumsum(k_counts)[:-1])).astype(np.int64)
    i_counts = np.bincount(l_i, minlength=n_atoms).astype(np.int64)
    i_offs = np.concatenate(([0], np.cumsum(i_counts)[:-1])).astype(np.int64)

    edge_mu: list[np.ndarray] = []
    edge_nu: list[np.ndarray] = []
    edge_t: list[np.ndarray] = []
    for ia in range(n_atoms):
        mu_lo, n_mu = int(offs[ia]), int(n_orb_atom[ia])
        if n_mu == 0:
            continue
        mu_loc = np.arange(mu_lo, mu_lo + n_mu, dtype=np.int64)
        # Direct orbital-orbital overlaps: atom-level test, then per orbital pair
        d_row = dist_rows[ia]
        ja, si = np.nonzero(d_row <= scale * (atom_max_orb[ia] + atom_max_orb)[:, None] + 1e-9)
        if ja.size:
            grp, nu = _expand_ranges(offs[ja], n_orb_atom[ja])
            dist = d_row[ja[grp], si[grp]]
            mu_b = np.repeat(mu_loc[None, :], nu.size, axis=0)
            keep = dist[:, None] <= scale * (rc_orb[mu_b] + rc_orb[nu][:, None]) + 1e-9
            pr, pc = np.nonzero(keep)
            edge_mu.append(mu_loc[pc])
            edge_nu.append(nu[pr])
            edge_t.append(box_shifts[si[grp[pr]]])
        # KB-bridged pairs mu - chi_K - nu: T_ij = T_ik - T_jk for links (i, K, T_ik) and (j, K, T_jk)
        rows_i = np.arange(i_offs[ia], i_offs[ia] + i_counts[ia], dtype=np.int64)
        if rows_i.size:
            ks = l_k[rows_i]
            g2, rows_j_pos = _expand_ranges(k_offs[ks], k_counts[ks])
            rows_j = k_order[rows_j_pos]
            ja_b = l_i[rows_j]
            t_ij = l_t[rows_i[g2]] - l_t[rows_j]
            atom_key = _triplet_keys(ja_b, t_ij)
            _, uniq = np.unique(atom_key, return_index=True)
            ja_b, t_ij = ja_b[uniq], t_ij[uniq]
            grp, nu = _expand_ranges(offs[ja_b], n_orb_atom[ja_b])
            edge_mu.append(np.repeat(mu_loc[None, :], nu.size, axis=0).ravel())
            edge_nu.append(np.repeat(nu, n_mu))
            edge_t.append(np.repeat(t_ij[grp], n_mu, axis=0))

    e_mu = np.concatenate(edge_mu) if edge_mu else np.zeros(0, dtype=np.int64)
    e_nu = np.concatenate(edge_nu) if edge_nu else np.zeros(0, dtype=np.int64)
    e_t = np.concatenate(edge_t, axis=0) if edge_t else np.zeros((0, 3), dtype=np.int64)
    if extra_edges:
        x = np.asarray([(m, n, t[0], t[1], t[2]) for m, n, t in extra_edges], dtype=np.int64).reshape(-1, 5)
        e_mu = np.concatenate([e_mu, x[:, 0]])
        e_nu = np.concatenate([e_nu, x[:, 1]])
        e_t = np.concatenate([e_t, x[:, 2:5]], axis=0)

    # Guarantee Hermitian transpose closure (u, v, T) <-> (v, u, -T), then deduplicate
    a_mu = np.concatenate([e_mu, e_nu])
    a_nu = np.concatenate([e_nu, e_mu])

    # Shift table: the box shifts first (in their order), then any further shifts in sorted order
    t_half = int(max(np.max(np.abs(e_t)) if e_t.size else 0, np.max(np.abs(box_shifts)))) + 1
    t_stride = 2 * t_half + 1

    def _t_code(t: np.ndarray) -> np.ndarray:
        return ((t[:, 0] + t_half) * t_stride + (t[:, 1] + t_half)) * t_stride + (t[:, 2] + t_half)

    # Codes of all edges: those of the transposes follow from code(-T) = 2 t_half (s^2 + s + 1) - code(T).
    n_codes = t_stride**3
    e_code = _t_code(e_t) if e_t.size else np.zeros(0, dtype=np.int64)
    a_code = np.concatenate([e_code, 2 * t_half * (t_stride * t_stride + t_stride + 1) - e_code])
    used_codes = np.flatnonzero(np.bincount(a_code, minlength=n_codes)) if a_code.size else np.zeros(0, dtype=np.int64)
    box_codes = _t_code(box_shifts)
    extra_codes = np.setdiff1d(used_codes, box_codes)
    if extra_codes.size:
        ex = np.stack(
            [extra_codes // (t_stride * t_stride) - t_half, (extra_codes // t_stride) % t_stride - t_half,
             extra_codes % t_stride - t_half],
            axis=1,
        )
        ex_order = np.lexsort((ex[:, 2], ex[:, 1], ex[:, 0]))
        shifts_list.extend((int(row[0]), int(row[1]), int(row[2])) for row in ex[ex_order])
    shifts_np = np.asarray(shifts_list, dtype=np.int64)
    all_codes = _t_code(shifts_np)
    n_sh = len(shifts_list)
    # Shift codes are small integers: a lookup table maps them to shift indices.
    code_to_idx = np.full(n_codes, -1, dtype=np.int64)
    code_to_idx[all_codes] = np.arange(n_sh, dtype=np.int64)
    c_all = code_to_idx[a_code]

    # Sort by (src, shift index, dst) through one monotone key; dedupe
    keys = np.unique((a_mu * n_sh + c_all) * max(n_orb, 1) + a_nu)
    src_orb = (keys // (n_sh * max(n_orb, 1))).astype(np.int32)
    edge_cell_idx = ((keys // max(n_orb, 1)) % n_sh).astype(np.int32)
    dst_unit_orb = (keys % max(n_orb, 1)).astype(np.int32)

    t_vecs = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)
    edge_vectors = (pos[orb_atom[dst_unit_orb]] + t_vecs[edge_cell_idx]) - pos[orb_atom[src_orb]]
    neg_idx = code_to_idx[_t_code(-shifts_np)]
    t_keys = (dst_unit_orb.astype(np.int64) * n_sh + neg_idx[edge_cell_idx]) * max(n_orb, 1) + src_orb
    transpose_idx = np.searchsorted(keys, t_keys).astype(np.int32)
    row_counts = np.bincount(src_orb, minlength=n_orb).astype(np.int32)
    shifts_arr = np.asarray(shifts_list, dtype=np.int32)

    row_ptr = np.zeros(n_orb + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(row_counts)

    return SparsePattern(
        n_orb=n_orb,
        n_super_cells=len(shifts_list),
        nsc=(int(nsc[0]), int(nsc[1]), int(nsc[2])),
        cell_shifts=jnp.asarray(shifts_arr, dtype=jnp.int32),
        src_orb=jnp.asarray(src_orb, dtype=jnp.int32),
        dst_unit_orb=jnp.asarray(dst_unit_orb, dtype=jnp.int32),
        edge_cell_idx=jnp.asarray(edge_cell_idx, dtype=jnp.int32),
        edge_vectors=jnp.asarray(edge_vectors, dtype=jnp.float64),
        row_ptr=jnp.asarray(row_ptr, dtype=jnp.int32),
        transpose_edge_idx=jnp.asarray(transpose_idx, dtype=jnp.int32),
        symmetry_closed=symmetry_closed,
    )


def same_edges(a: SparsePattern, b: SparsePattern) -> bool:
    r"""True if two sparse patterns have the same edges.

    Theory:
        Two patterns with the same orbital pairs :math:`(\mu, \nu)` and the same cell shifts index sparse matrices
        identically, so a matrix on one is valid on the other (the edge vectors may differ).

    Algorithm:
        Compares the edge count, the cell-shift list and the ``src_orb``, ``dst_unit_orb`` and ``edge_cell_idx`` arrays.

    Invariants:
        Symmetric and reflexive.

    SIESTA Mapping:
        No SIESTA equivalent (SIESTA rebuilds its sparse pattern for every run).
    """
    return (
        a.n_edges == b.n_edges
        and np.array_equal(np.asarray(a.cell_shifts), np.asarray(b.cell_shifts))
        and np.array_equal(np.asarray(a.src_orb), np.asarray(b.src_orb))
        and np.array_equal(np.asarray(a.dst_unit_orb), np.asarray(b.dst_unit_orb))
        and np.array_equal(np.asarray(a.edge_cell_idx), np.asarray(b.edge_cell_idx))
    )

