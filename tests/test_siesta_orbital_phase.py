"""Orbital phase convention of the SIESTA files: :math:`M^{SIESTA}_{\\mu\\nu} = s_\\mu s_\\nu M^{jsiesta}_{\\mu\\nu}`.

SIESTA's real spherical harmonics (``rlylm`` in ``spher_harm.f``) carry the Condon-Shortley phase :math:`(-1)^m`;
jsiesta's do not. ``jax_siesta.io.siesta_files`` converts every matrix it reads or writes. The first tests need no
SIESTA. The last compares a density matrix written by SIESTA 5.4.2 for a distorted water molecule with DZP basis
(p and d orbitals, no symmetry) with jsiesta's integrals built from SIESTA's own basis tables; it runs from the
frozen reference ``tests/fixtures/references/siesta/siesta_orbital_phase.json`` where SIESTA is not installed.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.io import (
    SiestaSparsity,
    map_siesta_to_edges,
    parse_fdf,
    read_dm,
    read_dm_file,
    siesta_edge_signs,
    siesta_orbital_signs,
    write_dm,
    write_dm_file,
)
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.symmetry.projection import _real_solid_harmonics_unit
from jax_siesta.testing.frozen_refs import obtain_reference_run, parse_siesta_text

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent
PSEUDOS = ROOT.parent / "examples" / "pseudos"
HA_EV = 27.211386245988


def test_orbital_signs_of_s_p_d_f_shells() -> None:
    """``(-1)^m`` per orbital, ``m = -l..l`` within a shell."""
    orb_m = tuple(m for ang_l in range(4) for m in range(-ang_l, ang_l + 1))
    signs = siesta_orbital_signs(SimpleNamespace(orb_m=orb_m))  # type: ignore[arg-type]
    expected = [1.0] + [-1.0, 1.0, -1.0] + [1.0, -1.0, 1.0, -1.0, 1.0] + [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    assert signs.tolist() == expected


def _siesta_rlylm(pts: np.ndarray, l_max: int) -> np.ndarray:
    """Literal transcription of the general branch of SIESTA's ``rlylm`` (``spher_harm.f``) on unit vectors."""
    out = np.zeros((pts.shape[0], (l_max + 1) ** 2))
    for ip, (rx, ry, rz) in enumerate(pts):
        rxy = math.sqrt(rx * rx + ry * ry)
        p = np.zeros((l_max + 2, l_max + 2))
        for m in range(l_max, -1, -1):  # associated Legendre functions, Numerical Recipes' PLGNDR
            p[m, m] = 1.0
            fac = 1.0
            for _ in range(m):
                p[m, m] = -(p[m, m] * fac * rxy)
                fac += 2.0
            p[m + 1, m] = rz * (2 * m + 1) * p[m, m]
            for ang_l in range(m + 2, l_max + 1):
                p[ang_l, m] = (rz * (2 * ang_l - 1) * p[ang_l - 1, m] - (ang_l + m - 1) * p[ang_l - 2, m]) / (ang_l - m)
        cosphi, sinphi = rx / rxy, ry / rxy
        cosm, sinm = 1.0, 0.0
        for m in range(l_max + 1):
            for ang_l in range(m, l_max + 1):
                c = math.sqrt((2 * ang_l + 1) / (4 * math.pi) * math.factorial(ang_l - m) / math.factorial(ang_l + m))
                c *= math.sqrt(2.0) if m else 1.0
                out[ip, ang_l * ang_l + ang_l - m] = c * p[ang_l, m] * sinm
                out[ip, ang_l * ang_l + ang_l + m] = c * p[ang_l, m] * cosm
            cosm, sinm = cosm * cosphi - sinm * sinphi, cosm * sinphi + sinm * cosphi
    return out


def test_sign_vector_is_the_ratio_of_the_two_harmonic_definitions() -> None:
    """SIESTA's ``rlylm`` equals jsiesta's real harmonics times ``(-1)^m``, for every ``l <= 3`` and direction.

    jsiesta's harmonics are taken from the NumPy mirror of ``real_solid_harmonics_and_grad`` (``math_utils.hpp``),
    the recurrence the basis orbitals use.
    """
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(40, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    l_max = 3
    y_siesta = _siesta_rlylm(pts, l_max)
    y_js = _real_solid_harmonics_unit(pts, l_max)
    orb_m = tuple(m for ang_l in range(l_max + 1) for m in range(-ang_l, ang_l + 1))
    signs = siesta_orbital_signs(SimpleNamespace(orb_m=orb_m))  # type: ignore[arg-type]
    assert np.allclose(y_siesta, y_js * signs[None, :], atol=1e-13)
    assert not np.allclose(y_siesta, y_js, atol=1e-3)  # the two conventions do differ
    # p orbitals: SIESTA (-y, z, -x), jsiesta (y, z, x), times sqrt(3 / 4 pi)
    c1 = math.sqrt(3.0 / (4.0 * math.pi))
    assert np.allclose(y_siesta[:, 1:4], c1 * np.stack([-pts[:, 1], pts[:, 2], -pts[:, 0]], axis=1), atol=1e-13)


# ---------------------------------------------------------------------------------------------------------------
# Against SIESTA: a density matrix written by SIESTA, read by jsiesta
# ---------------------------------------------------------------------------------------------------------------

_LABEL = "h2o"
_FDF = f"""SystemLabel {_LABEL}
NumberOfSpecies 2
%block ChemicalSpeciesLabel
  1 8 O
  2 1 H
%endblock ChemicalSpeciesLabel
LatticeConstant 1.0 Ang
%block LatticeVectors
 9.0 0.0 0.0
 0.0 9.0 0.0
 0.0 0.0 9.0
%endblock LatticeVectors
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies
 0.00  0.00  0.00 1
 0.95  0.12  0.07 2
-0.31  0.90 -0.14 2
%endblock AtomicCoordinatesAndAtomicSpecies
XC.Functional GGA
XC.Authors PBE
PAO.BasisSize DZP
MeshCutoff 100 Ry
SCF.DM.Tolerance 1e-7
SCF.H.Tolerance 1e-6 eV
MaxSCFIterations 100
"""


def _dm_to_text(dm_path: Path, txt_path: Path) -> None:
    """Text copy of a ``.DM`` file (header, ``n_col``, 1-based columns per row, values per spin and row).

    The frozen references store text files only; ``_dm_from_text`` and ``write_dm_file`` rebuild the binary file.
    """
    sparsity, values = read_dm_file(dm_path)
    ptr = np.concatenate(([0], np.cumsum(sparsity.n_col))).astype(np.int64)
    lines = [f"{sparsity.no_u} {values.shape[0]} {' '.join(str(n) for n in sparsity.nsc)}"]
    lines.append(" ".join(str(int(n)) for n in sparsity.n_col))
    lines += [" ".join(str(int(c) + 1) for c in sparsity.list_col[ptr[i] : ptr[i + 1]]) for i in range(sparsity.no_u)]
    for s in range(values.shape[0]):
        lines += [" ".join(f"{v:.12e}" for v in values[s, ptr[i] : ptr[i + 1]]) for i in range(sparsity.no_u)]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dm_from_text(txt_path: Path) -> tuple[SiestaSparsity, np.ndarray]:
    """Inverse of ``_dm_to_text``."""
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    head = [int(x) for x in lines[0].split()]
    no_u, nspin, nsc = head[0], head[1], (head[2], head[3], head[4])
    n_col = np.asarray([int(x) for x in lines[1].split()], dtype=np.int32)
    rows = lines[2:]
    list_col = np.asarray([int(x) - 1 for i in range(no_u) for x in rows[i].split()], dtype=np.int64)
    values = np.asarray(
        [[float(x) for i in range(no_u) for x in rows[no_u * (1 + s) + i].split()] for s in range(nspin)]
    )
    return SiestaSparsity(no_u, nsc, n_col, list_col), values


@pytest.mark.frozen_reference("siesta_orbital_phase")
def test_siesta_density_matrix_is_read_in_jsiesta_phases(tmp_path: Path, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """SIESTA's ``.DM`` for distorted H2O (DZP), read with ``read_dm``, gives SIESTA's charge and energy terms.

    With jsiesta's integrals on SIESTA's basis tables: :math:`\\mathrm{Tr}[DS] = N_e`, :math:`\\mathrm{Tr}[DT]` is
    SIESTA's ``Ekin`` and :math:`\\mathrm{Tr}[D V_{KB}]` its ``Enl``; without the orbital signs the charge is off by
    2.5 electrons. SIESTA's orbital list (``.ORB_INDX``) has jsiesta's order. Writing the matrix back with
    ``write_dm`` gives SIESTA's numbers again.
    """
    run = tmp_path / "siesta"
    run.mkdir()
    (run / f"{_LABEL}.fdf").write_text(_FDF, encoding="utf-8")
    for el in ("O", "H"):
        (run / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())

    def _live() -> Path:
        from jax_siesta.testing.siesta_adapter import resolve_siesta_executable

        out = run / "siesta.out"
        with (run / f"{_LABEL}.fdf").open("rb") as fin, out.open("wb") as fout:
            subprocess.run([str(resolve_siesta_executable("siesta"))], cwd=run, stdin=fin, stdout=fout,
                           stderr=subprocess.STDOUT, timeout=600, check=True)
        _dm_to_text(run / f"{_LABEL}.DM", run / f"{_LABEL}.DMtxt")
        return out

    out, _ = obtain_reference_run(
        "siesta_orbital_phase", run, f"{_LABEL}.fdf", _live, output_files=(".FA", ".ORB_INDX", ".DMtxt")
    )
    energies = parse_siesta_text(out.read_text(encoding="utf-8"))["energies"]
    sparsity, values = _dm_from_text(run / f"{_LABEL}.DMtxt")
    write_dm_file(tmp_path / f"{_LABEL}.DM", sparsity, values)

    parsed = parse_fdf(run / f"{_LABEL}.fdf")
    structure, config = parsed["structure"], parsed["config"]
    loader = PSMLBasisLoader()
    species = {
        el: loader.load_species(el, str(run / f"{el}.psml"), ion_path=str(run / f"{el}.ion.xml")) for el in ("O", "H")
    }
    basis = loader.build_basis(structure, species)
    pattern = build_sparse_pattern(structure, basis)
    tc = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)

    # Orbital order: SIESTA's ORB_INDX (atom, n, l, m, zeta) against jsiesta's orbital list.
    orb_rows = []
    for ln in (run / f"{_LABEL}.ORB_INDX").read_text(encoding="utf-8").splitlines()[3 : 3 + basis.n_orb]:
        t = ln.split()
        orb_rows.append((int(t[1]) - 1, int(t[5]), int(t[6]), int(t[7]), int(t[8])))
    js_rows = [
        (basis.orb_atom[i], basis.species[basis.orb_species[i]].pao_n[basis.orb_shell[i]], basis.orb_l[i],
         basis.orb_m[i], basis.orb_iz[i] + 1)
        for i in range(basis.n_orb)
    ]
    assert orb_rows == js_rows
    assert {abs(m) for m in basis.orb_m} == {0, 1, 2}  # p and d orbitals: the sign matters

    dm, info = read_dm(tmp_path / f"{_LABEL}.DM", pattern, 1, return_info=True, basis=basis)
    assert info.n_edges_matched == info.n_file == pattern.n_edges
    d = np.asarray(dm)[0]
    raw = map_siesta_to_edges(sparsity, pattern, values)[0][0]  # the file's numbers, SIESTA's phases
    n_e = float(basis.total_valence_electrons)
    resid = {
        "charge_e": abs(float(np.sum(d * np.asarray(tc.overlap))) - n_e),
        "ekin_ev": abs(float(np.sum(d * np.asarray(tc.kinetic))) * HA_EV - energies["Ekin"]),
        "enl_ev": abs(float(np.sum(d * np.asarray(tc.v_kb))) * HA_EV - energies["Enl"]),
        "charge_without_signs_e": abs(float(np.sum(raw * np.asarray(tc.overlap))) - n_e),
    }
    tol = {"charge_e": 1e-4, "ekin_ev": 2e-3, "enl_ev": 2e-3}
    record_residuals(resid, tol)
    # Measured 2026-12-15 (SIESTA 5.4.2): 1e-6 e, 1e-4 eV, 1e-4 eV; without the signs 2.48 e.
    assert all(resid[k] < v for k, v in tol.items()), resid
    assert resid["charge_without_signs_e"] > 1.0, resid
    assert np.allclose(d, raw * siesta_edge_signs(pattern, basis), atol=0.0)

    # Back to SIESTA's convention: jsiesta writes SIESTA's own numbers.
    write_dm(tmp_path / "back.DM", pattern, dm, 1, basis=basis)
    back_sp, back_vals = read_dm_file(tmp_path / "back.DM")
    assert np.allclose(map_siesta_to_edges(back_sp, pattern, back_vals)[0][0], raw, rtol=0.0, atol=1e-15)
