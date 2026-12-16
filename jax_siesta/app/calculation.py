r"""High-level single-point calculation: one object in, energies, forces and stress out.

Theory:
    A static Kohn-Sham calculation is a fixed sequence: species tables (pseudopotential and basis), the sparsity
    pattern of the orbital pairs, the two-centre integrals, the self-consistent cycle, and one final evaluation
    of the energy, the forces and the stress at the output density matrix. ``Calculation`` holds the inputs of
    that sequence and ``Results`` its outputs, in the units SIESTA prints (eV, Angstrom).

Algorithm:
    ``Calculation.run`` chains ``PSMLBasisLoader.build_basis``, ``build_sparse_pattern`` (or
    ``build_native_symmetry``), ``TwoCenterEvaluator``, ``run_scf`` and ``StaticObservableEvaluator``; these are
    the same calls a user can make one by one for finer control. ``Calculation.from_fdf`` fills the inputs from a
    SIESTA input file.

Invariants:
    - Inputs are never modified: ``with_structure`` / ``with_config`` return new calculations.
    - ``Results`` always carries the post-SCF energy evaluated at the output density matrix.

SIESTA Mapping:
    The top-level flow of ``siesta.F`` for a single geometry (``siesta_init``, ``siesta_forces``,
    ``siesta_analysis``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
import difflib
import os
from pathlib import Path
import time
from typing import Any
import warnings as _warnings

import jax.numpy as jnp
import numpy as np

from jax_siesta.app.basis import (
    SPIN_ORBIT_PREFIX,
    build_species,
    find_pseudopotential,
    parse_pao_basis_block,
    projector_summary,
    spin_orbit_messages,
)
from jax_siesta.app.defaults import USER_DEFAULTS, default_scf_settings
from jax_siesta.app.errors import (
    InputError,
    InstallationError,
    JSiestaError,
    JSiestaWarning,
    NumericalBreakdownError,
    SCFConvergenceError,
)
from jax_siesta.app.provenance import JSON_SCHEMA_VERSION, collect_provenance
from jax_siesta.core.types import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    HARTREE_TO_EV,
    KB_HARTREE_PER_KELVIN,
    BasisData,
    KPointMesh,
    Observables,
    SCFConfig,
    SCFState,
    SparsePattern,
    SpeciesData,
    Structure,
)
from jax_siesta.grid.electrostatics import (
    E_BOHR_TO_DEBYE,
    ElectrostaticSetup,
    check_open_boundaries,
    electrostatic_setup,
    needs_electrostatic_setup,
)
from jax_siesta.grid.mesh import choose_mesh_dimensions
from jax_siesta.hfx import build_exact_exchange
from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.io.fdf import VDW_DF_AUTHORS, parse_fdf
from jax_siesta.io.siesta_files import read_dm, structure_from_xv
from jax_siesta.observables.bands import band_energies
from jax_siesta.observables.dos import (
    DensityOfStates,
    FrontierLevels,
    ProjectedDensityOfStates,
    density_of_states,
    frontier_levels,
)
from jax_siesta.observables.forces import StaticObservableEvaluator
from jax_siesta.observables.multipoles import DipoleMoment, dipole_moment
from jax_siesta.observables.populations import (
    HirshfeldPopulations,
    MullikenPopulations,
    hirshfeld_populations,
    mulliken_populations,
    orbital_labels,
    overlap_populations,
)
from jax_siesta.observables.volumetric import GridFunction, grid_functions
from jax_siesta.scf.driver import build_monkhorst_pack_mesh, run_scf
from jax_siesta.scf.eigensolver import overlap_conditioning
from jax_siesta.scf.subset_solver import choose_eigensolver
from jax_siesta.species.pao_generator import SpeciesBasisSpec
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern

EV_PER_ANG3_TO_GPA: float = 160.21766208
_Z_OF = {
    s: z
    for z, s in enumerate(
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y "
        "Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
        "Os Ir Pt Au Hg Tl Pb Bi Po At Rn".split(),
        start=1,
    )
}


def make_structure(
    cell: Any,
    symbols: list[str] | tuple[str, ...],
    positions: Any,
    fractional: bool = False,
    units: str = "Ang",
    initial_moments: Any | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> Structure:
    """Build a ``Structure`` from lattice vectors, element symbols and positions.

    Theory:
        jsiesta stores the lattice vectors as the columns of the cell matrix, in Bohr; structure files and
        SIESTA inputs give them as rows, usually in Angstrom. This helper takes the common form and converts.

    Algorithm:
        Unit conversion, optional fractional-to-Cartesian conversion, and species indices in order of first
        appearance of each symbol.

    Parameters:
        cell: Lattice vectors as rows ``(3, 3)``.
        symbols: Element symbol of each atom; a suffix after ``_`` distinguishes species of one element
            (``"Fe_up"``), and each distinct symbol needs its own pseudopotential file.
        positions: Atomic positions ``(n_atoms, 3)``.
        fractional: Positions are fractions of the lattice vectors.
        units: ``"Ang"`` or ``"Bohr"`` for ``cell`` and Cartesian ``positions``.
        initial_moments: Starting magnetic moments: ``(n_atoms,)`` along z or ``(n_atoms, 3)`` vectors, in Bohr
            magnetons. Only used by spin-polarised runs. All-zero moments count as not given:
            ``Calculation.from_structure`` then starts a spin-polarised run from the default of one Bohr magneton
            per atom (as SIESTA without ``DM.InitSpin``); pass ``initial_moments=0`` to ``from_structure`` to start
            from zero on purpose.
        pbc: Periodicity along each lattice vector.

    Returns:
        Immutable ``Structure`` in atomic units.

    Invariants:
        Raises ``ValueError`` for an unknown unit or element, or a cell with zero volume.

    SIESTA Mapping:
        ``LatticeVectors``, ``ChemicalSpeciesLabel`` and ``AtomicCoordinatesAndAtomicSpecies``.
    """
    if units.lower() not in ("ang", "angstrom", "bohr"):
        raise ValueError(f"units must be 'Ang' or 'Bohr', not {units!r}.")
    scale = 1.0 if units.lower() == "bohr" else ANGSTROM_TO_BOHR
    cell_cols = np.asarray(cell, dtype=np.float64).reshape(3, 3).T * scale
    if abs(np.linalg.det(cell_cols)) < 1e-12:
        raise ValueError("The lattice vectors are linearly dependent (zero cell volume).")
    pos_in = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    pos = (cell_cols @ pos_in.T).T if fractional else pos_in * scale
    labels: list[str] = []
    for sym in symbols:
        if sym not in labels:
            labels.append(sym)
    try:
        numbers = tuple(_Z_OF[sym.split("_")[0]] for sym in symbols)
    except KeyError as exc:
        raise ValueError(f"Unknown element symbol {exc.args[0]!r}.") from None
    moments = np.zeros((len(symbols), 3), dtype=np.float64)
    if initial_moments is not None:
        m = np.asarray(initial_moments, dtype=np.float64)
        if m.ndim == 1:
            moments[:, 2] = m
        else:
            moments[:] = m
    return Structure(
        cell=jnp.asarray(cell_cols),
        positions=jnp.asarray(pos),
        species_indices=tuple(labels.index(sym) for sym in symbols),
        atomic_numbers=numbers,
        species_labels=tuple(labels),
        initial_moments=jnp.asarray(moments),
        pbc=pbc,
    )


def _species_atomic_numbers(structure: Structure) -> dict[str, int]:
    """Atomic number of each species label of a structure."""
    return {
        structure.species_labels[sp]: int(z)
        for sp, z in zip(structure.species_indices, structure.atomic_numbers, strict=True)
    }


# Two atoms closer than this are an input error; closer than the warning distance they are reported (Angstrom).
MIN_DISTANCE_ERROR_ANG: float = 0.2
MIN_DISTANCE_WARNING_ANG: float = 0.5
# Setting names accepted by from_structure / with_config besides the fields of SCFConfig.
_SETTING_ALIASES = ("electronic_temperature_k",)
_OWN_SETTINGS = ("k_grid", "k_shift", "label", "mesh_shape")


def _load_library() -> dict[str, Any]:
    """Load the compiled library and return ``ffi_backend_info()``; ``InstallationError`` with build hints otherwise."""
    from jax_siesta.core.ffi import ffi_backend_info

    env = os.environ.get("JSIESTA_FFI_LIB")
    if env and not Path(env).is_file():
        raise InstallationError(
            f"JSIESTA_FFI_LIB={env} is not a file. Point it to libjsiesta_ffi.so (libjsiesta_ffi.dylib on macOS), "
            "or unset it to use the library of the installed package or cpp/build of the source tree."
        )
    try:
        return ffi_backend_info()
    except (FileNotFoundError, OSError) as exc:
        raise InstallationError(
            "The compiled jsiesta library (libjsiesta_ffi) was not found or could not be loaded"
            f" ({exc}). Install jsiesta with `pip install <jsiesta source directory>` (it builds the library), or "
            "build it in the source tree with `LIBXC_ROOT=/path/to/libxc make ffi` (Libxc is needed for meta-GGAs "
            "and hybrids), or set JSIESTA_FFI_LIB to the path of libjsiesta_ffi.so. `jsiesta --info` lists the "
            "places searched."
        ) from None


def _resolve_functional(name: str, has_libxc: bool) -> str:
    """Validate a functional name before any work; return a short description of it.

    Raises ``InputError`` with a one-line message for an unknown name, a vdW-DF functional, or a functional that
    needs Libxc when the library was built without it.
    """
    from jax_siesta.xc.functional import exact_exchange_spec, resolve_xc_spec

    key = name.strip().upper().replace("-", "_")
    if key in VDW_DF_AUTHORS or key.startswith("VDW"):
        raise InputError(
            f"XC functional {name!r}: vdW-DF functionals (XC.Functional VDW) are not implemented in jsiesta. rVV10 "
            "non-local correlation is available on top of a GGA with JSiesta.Dispersion RVV10 "
            "(Python: dispersion='RVV10')."
        )
    supported = (
        "LDA (CA, PZ), PW92, PBE, PBEsol, the meta-GGAs R2SCAN, R2SCAN01, SCAN, TPSS, the hybrids HSE06, PBE0, "
        "B3LYP, or LIBXC-<x>+<c> with Libxc numbers"
    )
    try:
        _, _, libxc_ids = resolve_xc_spec(name)
    except ValueError as exc:
        if key.startswith("LIBXC"):
            raise InputError(f"XC functional {name!r}: {exc}") from None
        raise InputError(f"XC functional {name!r} is not available in jsiesta; supported: {supported}.") from None
    except RuntimeError as exc:  # a Libxc id with a library built without Libxc
        raise InputError(
            f"XC functional {name!r}: {exc} Rebuild with Libxc (`LIBXC_ROOT=... make ffi`, or `LIBXC_ROOT=... pip "
            "install <jsiesta source>`)."
        ) from None
    if libxc_ids != (0, 0) and not has_libxc:
        raise InputError(
            f"XC functional {name!r} needs Libxc, but the compiled library was built without it; rebuild with "
            "`LIBXC_ROOT=/path/to/libxc make ffi` (source tree) or `LIBXC_ROOT=/path/to/libxc pip install <jsiesta "
            "source>`."
        )
    try:
        spec = exact_exchange_spec(name)
    except (ValueError, RuntimeError) as exc:
        raise InputError(f"XC functional {name!r}: {exc}") from None
    if spec.is_hybrid:
        return f"{name} (hybrid: alpha {spec.alpha:g}, beta {spec.beta:g}, omega {spec.omega:g} 1/Bohr; Libxc)"
    return f"{name} ({'Libxc' if libxc_ids != (0, 0) else 'built-in'})"


def _check_setting_names(names: Any, extra: tuple[str, ...], where: str) -> None:
    """``InputError`` with a did-you-mean suggestion for names that are neither ``SCFConfig`` fields nor ``extra``."""
    allowed = [f.name for f in fields(SCFConfig)] + list(_SETTING_ALIASES) + list(extra)
    for name in names:
        if name not in allowed:
            close = difflib.get_close_matches(name, allowed, n=1, cutoff=0.6)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise InputError(
                f"{where}: unknown setting {name!r}{hint} Settings are the fields of SCFConfig "
                f"(e.g. mesh_cutoff_ry, xc_functional, nspin) and electronic_temperature_k."
            )


def _apply_aliases(settings: dict[str, Any]) -> dict[str, Any]:
    """Translate the user-friendly aliases (``electronic_temperature_k``) into ``SCFConfig`` fields."""
    out = dict(settings)
    if "electronic_temperature_k" in out:
        if "electronic_temp_ha" in out:
            raise InputError("Give electronic_temperature_k (K) or electronic_temp_ha (Hartree), not both.")
        out["electronic_temp_ha"] = float(out.pop("electronic_temperature_k")) * KB_HARTREE_PER_KELVIN
    return out


def _make_config(base: SCFConfig | None, settings: dict[str, Any]) -> SCFConfig:
    """``SCFConfig`` from the user-facing defaults (or ``base``) and ``settings``; errors become ``InputError``."""
    try:
        if base is not None:
            return replace(base, **settings)
        return SCFConfig(**(default_scf_settings() | settings))
    except (TypeError, ValueError) as exc:
        raise InputError(f"invalid setting: {exc}") from None


def _seed_moments(structure: Structure, nspin: int, zero_is_explicit: bool) -> tuple[Structure, str]:
    """Apply the default starting moment of a spin-polarised run when no atom has a moment.

    Returns the structure and how the moments were set: ``"input"``, ``"default seed"``, ``"explicit zero"`` or
    ``"none"`` (``nspin`` 1).
    """
    if nspin == 1:
        return structure, "none"
    moments = np.asarray(structure.initial_moments, dtype=np.float64)
    if np.any(moments):
        return structure, "input"
    if zero_is_explicit:
        return structure, "explicit zero"
    seeded = np.zeros((structure.n_atoms, 3), dtype=np.float64)
    seeded[:, 2] = float(USER_DEFAULTS["initial_moment_mub"])
    return replace(structure, initial_moments=jnp.asarray(seeded)), "default seed"


def _moment_notes(source: str, fixed_spin_moment: float | None = None) -> list[str]:
    """Warning for a spin-polarised run started from zero moments on purpose (not with a fixed spin moment)."""
    if source == "explicit zero" and fixed_spin_moment is None:
        return [
            "all initial moments are zero in a spin-polarised run: it will usually converge to the non-magnetic "
            "solution (give moments, or omit them for the default of 1 Bohr magneton per atom)."
        ]
    return []


def _closest_atoms(structure: Structure) -> tuple[float, tuple[int, int]]:
    """Shortest distance (Bohr) between two atoms, periodic images included, and the pair (counted from one)."""
    from scipy.spatial import cKDTree

    pos = np.asarray(structure.positions, dtype=np.float64)
    n = len(pos)
    if n == 0:
        return float("inf"), (0, 0)
    cell = np.asarray(structure.cell, dtype=np.float64)
    ranges = [range(-1, 2) if periodic else range(0, 1) for periodic in structure.pbc]
    shifts = np.array([[i, j, k] for i in ranges[0] for j in ranges[1] for k in ranges[2]], dtype=np.float64)
    images = (pos[None, :, :] + (shifts @ cell.T)[:, None, :]).reshape(-1, 3)
    tree = cKDTree(images)
    dist, idx = tree.query(pos, k=2)
    i = int(np.argmin(dist[:, 1]))
    return float(dist[i, 1]), (i + 1, int(idx[i, 1]) % n + 1)


def _geometry_messages(structure: Structure) -> tuple[float, tuple[int, int], list[str]]:
    """Closest pair of atoms; ``InputError`` below ``MIN_DISTANCE_ERROR_ANG``, a warning below the warning distance."""
    d_bohr, pair = _closest_atoms(structure)
    d_ang = d_bohr * BOHR_TO_ANGSTROM
    if d_ang < MIN_DISTANCE_ERROR_ANG:
        raise InputError(
            f"atoms {pair[0]} and {pair[1]} are {d_ang:.3f} Ang apart (periodic images included); below "
            f"{MIN_DISTANCE_ERROR_ANG} Ang the input is almost certainly wrong (units, LatticeConstant, a duplicated "
            "line)."
        )
    if d_ang < MIN_DISTANCE_WARNING_ANG:
        return d_ang, pair, [
            f"atoms {pair[0]} and {pair[1]} are only {d_ang:.3f} Ang apart (periodic images included); check the "
            "units of the cell and of the coordinates."
        ]
    return d_ang, pair, []


def _emit(messages: list[str]) -> None:
    """Send messages to Python's ``warnings`` machinery (category ``JSiestaWarning``)."""
    for msg in messages:
        _warnings.warn(msg, JSiestaWarning, stacklevel=3)


def estimate_memory_bytes(
    n_orb: int, orb_rcut_bohr: Any, n_edges: int, kpoints_frac: Any, mesh_shape: tuple[int, int, int],
    volume_bohr3: float, nspin: int,
) -> dict[str, Any]:
    """Rough estimate of the peak memory of a run, by term, with the formula used.

    Theory:
        The largest arrays of a run are the dense Bloch matrices of the eigensolver (Hamiltonian, overlap,
        eigenvectors and work arrays for every k-point), the arrays on the real-space mesh (densities,
        potentials, gradients), the values of the orbitals at the mesh points they reach (the grid plan), and the
        sparse matrices with the mixer history.

    Algorithm:
        ``dense = 10 n_k n_ch n^2 b`` with ``n`` the number of orbitals (doubled for non-collinear spin),
        ``n_ch`` 2 for collinear spin and 1 otherwise, ``b`` 8 bytes when every k-point has integer ``2k`` and
        the spin is collinear (real matrices), 16 otherwise; ``grid = 20 N_mesh n_s 8`` with ``n_s`` 1, 2 or 4
        density components; ``plan = 8 sum_orbitals (4/3 pi rc^3) / dV`` with ``dV`` the volume per mesh point;
        ``sparse = 40 n_edges n_s 8``.

    Parameters:
        n_orb: Number of orbitals in the unit cell.
        orb_rcut_bohr: Cut-off radius of every orbital (Bohr).
        n_edges: Edges of the sparse pattern.
        kpoints_frac: k-points ``(n_k, 3)`` in fractional coordinates.
        mesh_shape: Real-space mesh.
        volume_bohr3: Cell volume.
        nspin: Spin mode.

    Returns:
        ``{"dense", "grid", "grid_plan", "sparse", "total"}`` in bytes, and ``"formula"`` (text).

    Invariants:
        An estimate for planning, not a measurement: the compiled code holds temporaries that are not counted,
        and XLA may keep several copies; expect the real peak within a factor of about two.

    SIESTA Mapping:
        None; SIESTA prints the memory it allocated (``alloc_report``) after the fact.
    """
    k = np.asarray(kpoints_frac, dtype=np.float64).reshape(-1, 3)
    n_k = len(k)
    n = n_orb * (2 if nspin >= 4 else 1)
    n_ch = 2 if nspin == 2 else 1
    real = nspin in (1, 2) and bool(np.all(2.0 * k == np.round(2.0 * k)))
    b = 8 if real else 16
    n_s = {1: 1, 2: 2, 4: 4, 8: 4}[nspin]
    n_mesh = int(np.prod(mesh_shape))
    dv = volume_bohr3 / max(n_mesh, 1)
    rc = np.asarray(orb_rcut_bohr, dtype=np.float64)
    out: dict[str, Any] = {
        "dense": int(10 * n_k * n_ch * n * n * b),
        "grid": int(20 * n_mesh * n_s * 8),
        "grid_plan": int(8 * np.sum(4.0 / 3.0 * np.pi * rc**3) / dv) if n_mesh else 0,
        "sparse": int(40 * n_edges * n_s * 8),
    }
    out["total"] = sum(out.values())
    out["formula"] = (
        f"dense 10 x n_k {n_k} x channels {n_ch} x n^2 ({n}^2) x {b} B; grid 20 x {n_mesh} points x {n_s} x 8 B; "
        f"orbital values on the mesh 8 B x sum over orbitals of (4/3 pi rc^3 / dV); sparse 40 x {n_edges} edges "
        f"x {n_s} x 8 B"
    )
    return out


def _wait_for(obs: Any) -> None:
    """Block until the arrays of an ``Observables`` are computed (for honest stage timings)."""
    for name in ("total_energy_ha", "forces_ha_per_bohr", "stress_ha_per_bohr3"):
        value = getattr(obs, name, None)
        if value is not None:
            np.asarray(value)


class ForcesNotComputedError(JSiestaError, RuntimeError):
    """Forces and stress were requested from a run that skipped them (``compute_forces_stress=False``).

    Theory:
        Forces and stress are derivatives of the energy at the converged density matrix; a run can stop at the
        energy, and they are then absent, not zero.

    Algorithm:
        Raised by ``Results.forces_ev_ang``, ``stress_ev_ang3`` and ``pressure_gpa``.

    Invariants:
        The message names ``Results.with_forces_and_stress``, which evaluates them without a new SCF.

    SIESTA Mapping:
        None (SIESTA always computes forces; the stress only for periodic systems).
    """


@dataclass(frozen=True)
class CheckReport:
    """What a calculation will be, established without running it (``Calculation.check``, ``jsiesta --check``).

    Theory:
        Every mistake that can be found before the SCF should be found before it: a wrong cell, overlapping
        atoms, an unsupported functional, a missing compiled library, a problem too large for the machine.

    Algorithm:
        Filled by ``Calculation.check`` from the same set-up steps as ``run`` (library, functional, basis,
        sparse pattern, k-points, mesh) without the symmetry engine, the integrals or any compilation.

    Invariants:
        - Lengths in Angstrom, volume in Ang^3, the mesh cutoff in Ry, memory in bytes.
        - ``memory_bytes`` is a rough estimate (see ``estimate_memory_bytes``).
        - With ``use_symmetry`` the k-point count is that of the full grid; the run reduces it.

    SIESTA Mapping:
        The set-up part of a SIESTA output, up to the first SCF iteration.
    """

    label: str
    cell_ang: list[list[float]]
    volume_ang3: float
    n_atoms: int
    species: dict[str, int]
    min_distance_ang: float
    closest_pair: tuple[int, int]
    n_orbitals: int
    n_projectors: int
    n_electrons: float
    n_edges: int
    k_grid: tuple[int, int, int]
    k_shift: tuple[float, float, float]
    n_kpoints: int
    mesh_shape: tuple[int, int, int]
    mesh_cutoff_ry: float
    requested_mesh_cutoff_ry: float
    functional: str
    has_libxc: bool
    has_cuda: bool
    library_path: str
    memory_bytes: dict[str, Any]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types (for JSON).

        Theory:
            A machine-readable form of the check, e.g. for a job script that decides where to run.

        Algorithm:
            ``dataclasses.asdict``.

        Returns:
            Dictionary of the fields.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        out = asdict(self)
        out["warnings"] = list(self.warnings)
        return out


@dataclass(frozen=True)
class BandStructure:
    """Band energies along a path in the Brillouin zone.

    Theory:
        Eigenvalues of the converged Hamiltonian at k-points along straight segments between named points,
        plotted against the path length.

    Algorithm:
        Produced by ``Results.band_structure``; plain NumPy arrays.

    Invariants:
        - ``energies_ev`` has shape ``(n_channels, n_k, n_bands)``; ``distances`` has length ``n_k``.
        - Energies are absolute (not shifted to the Fermi level).

    SIESTA Mapping:
        The contents of ``<SystemLabel>.bands``.
    """

    kpoints_frac: np.ndarray
    kpoints_cart: np.ndarray
    distances: np.ndarray
    energies_ev: np.ndarray
    fermi_level_ev: float
    ticks: tuple[tuple[float, str], ...]
    n_electrons: float
    nspin: int

    @property
    def n_occupied(self) -> int:
        """Number of fully occupied bands per channel at zero temperature (insulator filling)."""
        per_band = 2.0 if self.nspin == 1 else 1.0
        return int(round(self.n_electrons / per_band / (2 if self.nspin == 2 else 1)))

    @property
    def band_gap_ev(self) -> float:
        """Gap between the highest occupied and lowest empty band along the path (eV); 0 or less for a metal.

        For ``nspin`` 2 the occupation is taken from the Fermi level instead of an electron count per channel.
        """
        e = self.energies_ev
        if self.nspin == 2:
            occ = e[e <= self.fermi_level_ev]
            emp = e[e > self.fermi_level_ev]
            return float(emp.min() - occ.max()) if occ.size and emp.size else 0.0
        n_occ = self.n_occupied
        if n_occ <= 0 or n_occ >= e.shape[2]:
            return 0.0
        return float(e[0, :, n_occ].min() - e[0, :, n_occ - 1].max())

    def plot(self, ax: Any | None = None, shift_to_fermi: bool = True, **line_kwargs: Any) -> Any:
        """Plot the bands with matplotlib.

        Theory:
            Bands are drawn against the path length, with vertical lines at the named points.

        Algorithm:
            One line per band and channel (second spin channel dashed).

        Parameters:
            ax: Matplotlib axes (a new figure when ``None``).
            shift_to_fermi: Subtract the Fermi level, so that zero is the Fermi level.
            **line_kwargs: Passed to ``ax.plot``.

        Returns:
            The axes.

        Invariants:
            Needs ``matplotlib``; raises ``ImportError`` with an install hint otherwise.

        SIESTA Mapping:
            What ``gnubands`` plus a plotting program do with a ``.bands`` file.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("BandStructure.plot needs matplotlib (pip install matplotlib).") from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(5.0, 4.0))
        e0 = self.fermi_level_ev if shift_to_fermi else 0.0
        style: dict[str, Any] = {"color": "C0", "lw": 1.2} | line_kwargs
        for ich in range(self.energies_ev.shape[0]):
            ax.plot(self.distances, self.energies_ev[ich] - e0, ls="-" if ich == 0 else "--", **style)
        for x, _ in self.ticks:
            ax.axvline(x, color="0.6", lw=0.6)
        ax.set_xticks([x for x, _ in self.ticks])
        ax.set_xticklabels([lbl.replace("\\Gamma", "Γ").replace("Gamma", "Γ") for _, lbl in self.ticks])
        ax.set_xlim(self.distances[0], self.distances[-1])
        ax.set_ylabel("E − E$_F$ (eV)" if shift_to_fermi else "E (eV)")
        if shift_to_fermi:
            ax.axhline(0.0, color="0.3", lw=0.6, ls=":")
        return ax


@dataclass(frozen=True)
class Results:
    """Outcome of a single-point calculation, with SIESTA's output units (eV, Angstrom).

    Theory:
        Holds the converged state (Hamiltonian, density matrix), the observables of the final evaluation at the
        output density matrix, and what is needed for post-processing (basis, sparsity pattern, overlap,
        k-points). Energies are in eV, forces in eV/Ang, the stress in eV/Ang^3; the underlying objects keep
        Hartree atomic units.

    Algorithm:
        A frozen container; the unit conversions are properties.

    Invariants:
        - ``energy_ev`` and ``free_energy_ev`` come from the post-SCF evaluation, never from a mixed state.
        - ``scf_history`` has one entry per SCF iteration.
        - ``info`` holds ``"warnings"`` (every warning of the input and of the run) and ``"settings"`` (the
          options in effect, see ``Calculation.settings_in_effect``); after ``Calculation.run`` also
          ``"projectors"`` (per species label, ``projector_summary``: whether it has spin-orbit coupling),
          ``"mulliken"`` (``MullikenPopulations``), ``"mulliken_level"``, ``"eigenvalues_ev"`` (at the SCF
          k-points, reused by ``eigenvalues_ev()``), ``"frontier_levels"`` and, when requested, ``"hirshfeld"``
          and ``"overlap_populations"``.
        - When forces and stress were not computed, ``forces_ev_ang``, ``stress_ev_ang3`` and ``pressure_gpa``
          raise ``ForcesNotComputedError`` and ``post_scf`` keeps what ``with_forces_and_stress`` needs.
        - ``provenance`` is the record of ``jax_siesta.app.provenance.collect_provenance`` taken when the run
          started (code version and commit, library versions, compiled library, devices, threads, SHA-256 of the
          input files); empty for results not made by ``Calculation.run``.

    SIESTA Mapping:
        The final section of a SIESTA output (``siesta: Final energy``, ``Atomic forces``, ``Stress tensor``)
        plus the state SIESTA keeps in ``.DM`` / ``.HSX`` files.
    """

    label: str
    structure: Structure
    basis: BasisData
    pattern: SparsePattern
    kmesh: KPointMesh
    config: SCFConfig
    mesh_shape: tuple[int, int, int]
    overlap: Any
    scf_state: SCFState
    observables: Observables
    k_grid: tuple[int, int, int] = (1, 1, 1)
    scf_history: tuple[dict[str, float], ...] = ()
    timings: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)
    post_scf: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    provenance: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def converged(self) -> bool:
        """Whether the SCF cycle reached its tolerances."""
        return bool(self.observables.converged)

    @property
    def n_iterations(self) -> int:
        """Number of SCF iterations performed."""
        return len(self.scf_history) or int(self.observables.n_iterations)

    @property
    def energy_ev(self) -> float:
        """Kohn-Sham total energy :math:`E` (SIESTA's ``Total``, no entropy term), in eV."""
        return float(self.observables.total_energy_ha) * HARTREE_TO_EV

    @property
    def free_energy_ev(self) -> float:
        """Electronic free energy :math:`F = E - \\sigma S` (SIESTA's ``FreeEng``), in eV: the quantity forces derive from.

        :math:`S` is the generalised entropy of the occupation function (``config.occupation_function``).
        """
        return float(self.observables.final_post_scf_free_e_ha) * HARTREE_TO_EV

    @property
    def energy_extrapolated_ev(self) -> float:
        """Energy extrapolated to zero smearing width :math:`E_0`, in eV (an estimate; no force derives from it).

        :math:`(E + F)/2` for Fermi-Dirac and Gaussian occupations, :math:`(E + (2N+1)F)/(2N+2)` for
        Methfessel-Paxton of order :math:`N`, :math:`(E + 2F)/3` for cold smearing
        (``jax_siesta.scf.occupations.extrapolation_weights``). Equal to :math:`E` and :math:`F` for an insulator.
        """
        o = self.observables
        if o.energy_extrapolated_ha is None:
            from jax_siesta.scf.occupations import extrapolated_energy, occupation_kind

            kind = occupation_kind(self.config.occupation_function, self.config.mp_order)
            return extrapolated_energy(self.energy_ev, self.free_energy_ev, *kind)
        return float(o.energy_extrapolated_ha) * HARTREE_TO_EV

    @property
    def fermi_level_ev(self) -> float:
        """Fermi level in eV; at a fixed spin moment the mean of the two channel levels (``fermi_levels_ev``)."""
        return float(self.observables.fermi_level_ha) * HARTREE_TO_EV

    @property
    def fermi_levels_ev(self) -> tuple[float, float] | None:
        """Fermi levels ``(up, down)`` in eV of a run at a fixed spin moment, else ``None``.

        Their difference :math:`\\mu_\\uparrow - \\mu_\\downarrow = 2B` is the field (in energy units, the
        Zeeman energy :math:`\\mu_B B` per unit moment counted as :math:`B`) that would hold the moment without the
        constraint, and :math:`dF/dm = (\\mu_\\uparrow - \\mu_\\downarrow)/2`.
        """
        levels = self.observables.fermi_levels_spin_ha
        if levels is None:
            return None
        arr = np.asarray(levels, dtype=np.float64) * HARTREE_TO_EV
        return float(arr[0]), float(arr[1])

    @property
    def forces_computed(self) -> bool:
        """Whether the run evaluated forces and stress (``Calculation.run(compute_forces_stress=...)``)."""
        return bool(self.observables.forces_available)

    def _require_forces(self, what: str) -> None:
        """``ForcesNotComputedError`` when the run skipped forces and stress."""
        if not self.observables.forces_available:
            raise ForcesNotComputedError(
                f"Results.{what}: forces and stress were not computed (compute_forces_stress=False or "
                "JSiesta.ForcesAndStress F). Results.with_forces_and_stress() evaluates them at the converged "
                "density matrix without a new SCF."
            )

    @property
    def forces_ev_ang(self) -> np.ndarray:
        """Atomic forces ``(n_atoms, 3)`` in eV/Ang (``ForcesNotComputedError`` if the run skipped them)."""
        self._require_forces("forces_ev_ang")
        return np.asarray(self.observables.forces_ha_per_bohr, dtype=np.float64) * (HARTREE_TO_EV / BOHR_TO_ANGSTROM)

    @property
    def stress_ev_ang3(self) -> np.ndarray:
        """Stress tensor ``(3, 3)`` in eV/Ang^3, SIESTA's sign (negative under compression); may raise as forces."""
        self._require_forces("stress_ev_ang3")
        return np.asarray(self.observables.stress_ha_per_bohr3, dtype=np.float64) * (
            HARTREE_TO_EV / BOHR_TO_ANGSTROM**3
        )

    @property
    def pressure_gpa(self) -> float:
        """Hydrostatic pressure ``-trace(stress) / 3`` in GPa (positive under compression); may raise as forces."""
        return float(-np.trace(self.stress_ev_ang3) / 3.0 * EV_PER_ANG3_TO_GPA)

    @property
    def spin_moment(self) -> np.ndarray:
        """Total spin moment vector ``(mx, my, mz)`` in Bohr magnetons (zero for ``nspin`` 1)."""
        return np.asarray(self.observables.total_spin_moment, dtype=np.float64)

    @property
    def atomic_spin_moments(self) -> np.ndarray:
        """Mulliken spin moment of each atom ``(n_atoms, 3)`` in Bohr magnetons."""
        return np.asarray(self.observables.atomic_spin_moments, dtype=np.float64)

    @property
    def energies_ev(self) -> dict[str, float]:
        """Energy terms in eV: total, free, Harris, kinetic, neutral-atom, non-local, Hartree, xc, dispersion, -TS.

        ``entropy_term`` is :math:`-\\sigma S` with the generalised entropy of the occupation function (can be
        positive for Methfessel-Paxton and cold smearing); ``extrapolated`` is ``energy_extrapolated_ev``.

        For a hybrid functional ``xc`` is the semilocal part and ``exact_exchange`` the exact-exchange part (zero
        otherwise).

        ``neutral_atom`` corresponds to SIESTA's ``Ena + DEna - Eions``, ``nonlocal`` to ``Enl``, ``hartree`` to
        ``DUscf`` (the Hartree energy of the density minus the neutral-atom density).

        With the slab dipole correction or an external field, ``dipole_correction`` is their energy (SIESTA's
        ``DUext``), included in ``total``. With a net charge, ``madelung_correction`` is the Madelung correction
        added to ``total`` (non-zero only for an isolated system; SIESTA's ``Emad``) and ``total_uncorrected`` the
        total without it.
        """
        o = self.observables
        out = {
            "total": float(o.total_energy_ha) * HARTREE_TO_EV,
            "free": float(o.final_post_scf_free_e_ha) * HARTREE_TO_EV,
            "harris": float(o.harris_energy_ha) * HARTREE_TO_EV,
            "kinetic": float(o.e_kinetic_ha) * HARTREE_TO_EV,
            "neutral_atom": float(o.e_na_ha) * HARTREE_TO_EV,
            "nonlocal": float(o.e_kb_ha) * HARTREE_TO_EV,
            "hartree": float(o.e_hartree_ha) * HARTREE_TO_EV,
            "xc": float(o.e_xc_ha) * HARTREE_TO_EV,
            "exact_exchange": float(o.e_exact_exchange_ha) * HARTREE_TO_EV,
            "dispersion": float(o.e_disp_ha) * HARTREE_TO_EV,
            "entropy_term": float(o.e_entropy_ha) * HARTREE_TO_EV,
            "extrapolated": self.energy_extrapolated_ev,
        }
        if o.slab_dipole_e_bohr is not None:
            out["dipole_correction"] = float(o.e_dipole_ha) * HARTREE_TO_EV
        if self.config.net_charge != 0.0:
            applied = float(o.e_madelung_ha) * HARTREE_TO_EV if o.madelung_applied else 0.0
            out["madelung_correction"] = applied
            out["total_uncorrected"] = out["total"] - applied
        return out

    @property
    def electrostatics(self) -> ElectrostaticSetup | None:
        """The electrostatic treatment of the run (vacuum, slab correction, field, Madelung), if recorded."""
        value = self.info.get("electrostatics")
        return value if isinstance(value, ElectrostaticSetup) else None

    @property
    def dipole(self) -> DipoleMoment | None:
        """Dipole moment of the converged state (``jax_siesta.observables.multipoles``), if computed by the run."""
        value = self.info.get("dipole")
        return value if isinstance(value, DipoleMoment) else None

    @property
    def dipole_e_ang(self) -> np.ndarray:
        """Electric dipole of the cell (Cartesian, e Angstrom); NaN in components without vacuum.

        Defined along the lattice directions with vacuum (``jax_siesta.observables.multipoles``): all three
        components for a molecule, the component along the normal for a slab; all NaN for a bulk cell.
        """
        d = self.dipole
        return np.full(3, np.nan) if d is None else d.vector_e_ang

    @property
    def dipole_debye(self) -> np.ndarray:
        """``dipole_e_ang`` in Debye (1 e Ang = 4.803 D)."""
        return self.dipole_e_ang / BOHR_TO_ANGSTROM * E_BOHR_TO_DEBYE

    @property
    def positions_ang(self) -> np.ndarray:
        """Atomic positions ``(n_atoms, 3)`` in Angstrom."""
        return np.asarray(self.structure.positions, dtype=np.float64) * BOHR_TO_ANGSTROM

    @property
    def cell_ang(self) -> np.ndarray:
        """Lattice vectors as rows ``(3, 3)`` in Angstrom."""
        return np.asarray(self.structure.cell, dtype=np.float64).T * BOHR_TO_ANGSTROM

    @property
    def n_electrons(self) -> float:
        """Number of valence electrons of the run (valence charges minus ``net_charge``)."""
        return float(self.basis.total_valence_electrons - self.config.net_charge)

    def mulliken(self) -> MullikenPopulations:
        """Mulliken populations, net charges and spin moments per orbital, shell and atom.

        Theory:
            :math:`q_\\mu = \\sum_\\nu \\mathrm{Re}[D_{\\mu\\nu} S_{\\nu\\mu}]` over the sparse pattern with its supercell
            images, from the output density matrix of the last iteration; the net charge of an atom is its valence
            charge minus its population (see ``jax_siesta.observables.populations``).

        Algorithm:
            ``mulliken_populations`` on ``scf_state.dm_out`` and ``overlap`` (cached in ``info["mulliken"]`` by
            ``Calculation.run``).

        Returns:
            ``MullikenPopulations`` (electrons, e, Bohr magnetons).

        Invariants:
            Populations sum to ``Tr[D S]`` (the electron count to SCF precision); the atomic moments equal
            ``atomic_spin_moments``.

        SIESTA Mapping:
            ``WriteMullikenPop 1`` (``Charge.Mulliken.Format 1``).
        """
        cached = self.info.get("mulliken")
        if isinstance(cached, MullikenPopulations):
            return cached
        return mulliken_populations(
            self.scf_state.dm_out, self.overlap, self.pattern, self.basis, self.structure, self.config.nspin
        )

    def overlap_populations(self) -> list[dict[str, Any]]:
        """Mulliken overlap (bond) populations between pairs of atoms and the net on-site populations.

        Theory:
            :math:`n_{IJ}(\\mathbf{T})`, both orientations of a pair counted once (see
            ``jax_siesta.observables.populations.overlap_populations``).

        Algorithm:
            ``overlap_populations`` on ``scf_state.dm_out``.

        Returns:
            List of ``{"atom_i", "atom_j", "shift", "distance_bohr", "population"}`` sorted by distance.

        Invariants:
            All entries add up to ``Tr[D S]``.

        SIESTA Mapping:
            ``WriteMullikenPop 2`` (atomic overlap populations, in another layout).
        """
        return overlap_populations(
            self.scf_state.dm_out, self.overlap, self.pattern, self.basis, self.structure, self.config.nspin
        )

    def grid_functions(self, *names: str) -> dict[str, GridFunction]:
        """Densities and potentials of the converged state on the mesh of the run.

        Theory:
            ``rho`` (valence density), ``rho_atoms`` (free-atom superposition), ``delta_rho = rho - rho_atoms``,
            ``v_hartree`` (Hartree potential of ``delta_rho``, mean zero), ``v_na`` (neutral-atom potential),
            ``v_electrostatic = v_na + v_hartree`` (total electrostatic potential, SIESTA's ``.VH``) and
            ``v_total = v_electrostatic + v_xc`` (SIESTA's ``.VT``); see ``jax_siesta.observables.volumetric``.

        Algorithm:
            ``grid_functions`` from ``scf_state.dm_out``: one density evaluation, one neutral-atom evaluation,
            one Poisson solve and, for ``v_total``, one exchange-correlation evaluation. Nothing is cached.

        Parameters:
            *names: Function names (default ``"rho"``).

        Returns:
            ``{name: GridFunction}``; densities in e/Bohr^3, potentials in Hartree, lengths in Bohr.

        Invariants:
            ``rho`` integrates to the electron count to mesh accuracy; the arrays are not symmetrised.

        SIESTA Mapping:
            ``SaveRho``, ``SaveDeltaRho``, ``SaveElectrostaticPotential``, ``SaveNeutralAtomPotential``,
            ``SaveTotalPotential``.
        """
        return grid_functions(
            names or ("rho",), self.structure, self.basis, self.pattern, self.scf_state.dm_out, self.mesh_shape,
            self.config.nspin, xc_functional=self.config.xc_functional, dispersion=self.config.dispersion,
            electrostatics=self.electrostatics,
        )

    def grid_function(self, name: str = "rho") -> GridFunction:
        """One density or potential on the mesh (see ``grid_functions`` for the names and definitions).

        Theory:
            See ``grid_functions``.

        Algorithm:
            ``grid_functions(name)[name]``.

        Parameters:
            name: ``"rho"``, ``"rho_atoms"``, ``"delta_rho"``, ``"v_hartree"``, ``"v_na"``, ``"v_electrostatic"``
                or ``"v_total"``.

        Returns:
            ``GridFunction``.

        Invariants:
            Raises ``ValueError`` for an unknown name.

        SIESTA Mapping:
            The ``Save*`` grid outputs.
        """
        return self.grid_functions(name)[name]

    def density(self) -> GridFunction:
        """Self-consistent valence density on the mesh (``grid_function("rho")``).

        Theory:
            :math:`\\rho(\\mathbf{r}) = \\sum D_{\\mu\\nu}\\phi_\\mu\\phi_\\nu` at the mesh points; spin components ``up``
            and ``down`` for ``nspin`` 2, ``total, mx, my, mz`` for ``nspin`` 4 and 8.

        Algorithm:
            One ``rhoofd`` call from ``scf_state.dm_out``.

        Returns:
            ``GridFunction`` in e/Bohr^3.

        Invariants:
            Integrates to the electron count to mesh accuracy.

        SIESTA Mapping:
            ``SaveRho`` (``<SystemLabel>.RHO``).
        """
        return self.grid_function("rho")

    def hirshfeld(self) -> HirshfeldPopulations:
        """Hirshfeld populations, charges and spin moments of the atoms.

        Theory:
            The density on the mesh divided with the weights of the free-atom valence densities of the
            neutral-atom potential (see ``jax_siesta.observables.populations.hirshfeld_populations``).

        Algorithm:
            ``density`` and ``hirshfeld_populations`` (one evaluation of the neutral-atom kernel per atom).

        Returns:
            ``HirshfeldPopulations``.

        Invariants:
            The populations sum to the mesh integral of the density.

        SIESTA Mapping:
            ``WriteHirshfeldPop`` (SIESTA's free-atom densities come from the basis orbitals, jsiesta's from the
            pseudopotential file, so the numbers differ).
        """
        rho = self.density()
        v = rho.values
        if self.config.nspin == 1:
            total, mag = v[0], None
        elif self.config.nspin == 2:
            total, mag = v[0] + v[1], np.stack([np.zeros_like(v[0]), np.zeros_like(v[0]), v[0] - v[1]])
        else:
            total, mag = v[0], v[1:4]
        return hirshfeld_populations(self.structure, self.basis, total, mag)

    def _dos_inputs(
        self, k_grid: tuple[int, int, int] | None, k_shift: tuple[float, float, float] | None,
        energies: Any | None, window_ev: tuple[float, float] | None, n_points: int,
    ) -> tuple[KPointMesh, np.ndarray]:
        """k-point mesh (full Monkhorst-Pack grid) and energy grid of ``dos`` / ``pdos``."""
        grid = tuple(int(n) for n in (self.k_grid if k_grid is None else k_grid))
        shift = tuple(float(s) for s in (self.kmesh.shifts if k_shift is None else k_shift))
        kmesh = build_monkhorst_pack_mesh(grid, shift)  # type: ignore[arg-type]
        e: np.ndarray
        if energies is not None:
            e = np.asarray(energies, dtype=np.float64).reshape(-1)
        else:
            lo, hi = (-25.0, 10.0) if window_ev is None else window_ev
            e = np.linspace(self.fermi_level_ev + lo, self.fermi_level_ev + hi, int(n_points))
        return kmesh, e

    def dos(
        self,
        k_grid: tuple[int, int, int] | None = None,
        energies: Any | None = None,
        broadening_ev: float = 0.1,
        n_points: int = 1501,
        window_ev: tuple[float, float] | None = None,
        k_shift: tuple[float, float, float] | None = None,
        k_batch_size: int = 8,
    ) -> DensityOfStates:
        """Total density of states of the converged Hamiltonian on a Monkhorst-Pack grid.

        Theory:
            :math:`g(E) = s\\sum_k w_k \\sum_n e^{-(E-\\varepsilon_{nk})^2/\\sigma^2}/(\\sigma\\sqrt\\pi)` with SIESTA's width
            parameter :math:`\\sigma` (``broadening_ev``; standard deviation :math:`\\sigma/\\sqrt 2`) and
            :math:`s = 2` for ``nspin`` 1: :math:`\\int g\\,dE` is the number of states per cell (2 per band for
            ``nspin`` 1, 1 per band and channel for ``nspin`` 2, 1 per spinor band for ``nspin`` 4 and 8). A grid
            denser than the SCF one is a non-self-consistent calculation with the converged Hamiltonian.

        Algorithm:
            ``jax_siesta.observables.dos.density_of_states`` over the full (unreduced) Monkhorst-Pack grid,
            eigenvalues only, ``k_batch_size`` k-points at a time.

        Parameters:
            k_grid: Monkhorst-Pack divisions (default the SCF grid).
            energies: Explicit energy grid in eV (absolute); overrides ``window_ev`` and ``n_points``.
            broadening_ev: SIESTA's Gaussian width parameter (eV).
            n_points: Number of energies of the default grid.
            window_ev: ``(E1, E2)`` relative to the Fermi level (default ``(-25, 10)`` eV).
            k_shift: Grid displacement (default that of the SCF grid).
            k_batch_size: k-points diagonalised at once.

        Returns:
            ``DensityOfStates`` (absolute energies, ``fermi_level_ev`` carried along).

        Invariants:
            Independent of ``k_batch_size``; integral up to the Fermi level equals the electron count within the
            broadening error.

        SIESTA Mapping:
            ``%block ProjectedDensityOfStates`` with ``PDOS.kgrid.MonkhorstPack`` (``<SystemLabel>.DOS``).
        """
        kmesh, e = self._dos_inputs(k_grid, k_shift, energies, window_ev, n_points)
        values, _ = density_of_states(
            self.scf_state.h_sparse, self.overlap, self.pattern, kmesh.kpoints_frac, kmesh.weights,
            self.config.nspin, e, broadening_ev, project=False, k_batch_size=k_batch_size,
        )
        return DensityOfStates(
            energies_ev=e, values=values, channels=("up", "down") if self.config.nspin == 2 else ("total",),
            fermi_level_ev=self.fermi_level_ev, broadening_ev=float(broadening_ev),
            kpoints_frac=np.asarray(kmesh.kpoints_frac), k_weights=np.asarray(kmesh.weights),
            nspin=self.config.nspin, n_electrons=self.n_electrons,
        )

    def pdos(
        self,
        k_grid: tuple[int, int, int] | None = None,
        energies: Any | None = None,
        broadening_ev: float = 0.1,
        n_points: int = 1501,
        window_ev: tuple[float, float] | None = None,
        k_shift: tuple[float, float, float] | None = None,
        k_batch_size: int = 8,
    ) -> ProjectedDensityOfStates:
        """Mulliken-projected density of states per orbital (group with ``select``, ``by_atom``, ``by_l``...).

        Theory:
            Each state is distributed over the orbitals with
            :math:`w_{nk,\\mu} = \\mathrm{Re}[c^*_{\\mu}(S(k)c)_\\mu]`, which sum to one, so the PDOS summed over the
            orbitals is the DOS of ``dos`` (same normalisation and broadening). For ``nspin`` 4 and 8 the
            components are the charge and the magnetisation projections ``mx, my, mz``.

        Algorithm:
            ``density_of_states(project=True)``: eigenvectors of ``k_batch_size`` k-points at a time (never all),
            the Bloch overlap of the same k-points, one matrix product per k-point.

        Parameters:
            k_grid: Monkhorst-Pack divisions (default the SCF grid).
            energies: Explicit energy grid in eV (absolute).
            broadening_ev: SIESTA's Gaussian width parameter (eV).
            n_points: Number of energies of the default grid.
            window_ev: ``(E1, E2)`` relative to the Fermi level (default ``(-25, 10)`` eV).
            k_shift: Grid displacement (default that of the SCF grid).
            k_batch_size: k-points diagonalised at once (bounds the memory of the eigenvectors).

        Returns:
            ``ProjectedDensityOfStates``.

        Invariants:
            ``pdos.total`` equals ``dos.values`` (charge components) with the same arguments; independent of
            ``k_batch_size``.

        SIESTA Mapping:
            ``%block ProjectedDensityOfStates`` (``<SystemLabel>.PDOS``).
        """
        kmesh, e = self._dos_inputs(k_grid, k_shift, energies, window_ev, n_points)
        _, values = density_of_states(
            self.scf_state.h_sparse, self.overlap, self.pattern, kmesh.kpoints_frac, kmesh.weights,
            self.config.nspin, e, broadening_ev, project=True, k_batch_size=k_batch_size,
        )
        assert values is not None
        labels = orbital_labels(self.basis)
        comps = {1: ("total",), 2: ("up", "down")}.get(self.config.nspin, ("total", "mx", "my", "mz"))
        return ProjectedDensityOfStates(
            energies_ev=e, values=values, components=comps, fermi_level_ev=self.fermi_level_ev,
            broadening_ev=float(broadening_ev), nspin=self.config.nspin, orbital_atom=labels["atom"],
            orbital_n=labels["n"], orbital_l=labels["l"], orbital_m=labels["m"], orbital_zeta=labels["zeta"],
            atom_species=tuple(self.structure.species_labels[i] for i in self.structure.species_indices),
            kpoints_frac=np.asarray(kmesh.kpoints_frac),
        )

    def frontier_levels(self) -> FrontierLevels:
        """HOMO, LUMO and gap (direct or indirect) on the SCF k-points; metals and fractional occupations flagged.

        Theory:
            Occupied means an occupation above one half at the SCF Fermi level and smearing width, with the
            occupation function of the run (each channel at its own Fermi level at a fixed spin moment); a state
            whose occupation differs from 0 and from 1 by more than 0.001 makes the system metallic (or fractionally
            occupied) and no gap is given. Only the SCF k-points are searched: a band extremum between them is
            missed.

        Algorithm:
            ``jax_siesta.observables.dos.frontier_levels`` on ``eigenvalues_ev()`` (cached in
            ``info["frontier_levels"]`` by ``Calculation.run``).

        Returns:
            ``FrontierLevels`` (eV, fractional k-points).

        Invariants:
            ``direct_gap_ev >= gap_ev`` when both are given.

        SIESTA Mapping:
            None in SIESTA's output.
        """
        cached = self.info.get("frontier_levels")
        if isinstance(cached, FrontierLevels):
            return cached
        return frontier_levels(
            self.eigenvalues_ev(), np.asarray(self.kmesh.kpoints_frac), self.fermi_level_ev,
            self.config.electronic_temp_ha * HARTREE_TO_EV, occupation_function=self.config.occupation_function,
            mp_order=self.config.mp_order, fermi_levels_ev=self.fermi_levels_ev,
        )

    def with_forces_and_stress(self) -> Results:
        """These results with forces and stress, evaluated at the converged density matrix (no new SCF).

        Theory:
            Forces and stress are derivatives of the energy at fixed density and energy-density matrices, so a run
            that stopped at the energy can add them later from its final state.

        Algorithm:
            ``StaticObservableEvaluator.evaluate(compute_forces_stress=True)`` with the two-centre integrals,
            symmetry engine and exact-exchange stage kept by the run (``post_scf``); without them (results built by
            hand) the two-centre integrals are recomputed, which needs ``config.use_symmetry`` false.

        Returns:
            New ``Results`` (``self`` when the forces are already there); the energy terms are re-evaluated by
            the same function and do not change.

        Invariants:
            ``self`` is unchanged; ``timings["forces_and_stress"]`` records the cost.

        SIESTA Mapping:
            The force part of ``siesta_forces``.
        """
        if self.observables.forces_available:
            return self
        ctx = self.post_scf
        two_center = ctx.get("two_center")
        sym_proj = ctx.get("sym_proj")
        if two_center is None:
            if self.config.use_symmetry:
                raise ValueError(
                    "with_forces_and_stress: these results do not keep the symmetry engine of their run; rerun with "
                    "compute_forces_stress=True."
                )
            two_center = TwoCenterEvaluator().evaluate(self.structure, self.basis, self.pattern, self.config)
        t0 = time.perf_counter()
        obs = StaticObservableEvaluator().evaluate(
            self.structure, self.basis, self.pattern, two_center, self.kmesh, self.scf_state, self.config,
            mesh_shape=self.mesh_shape, sym_proj=sym_proj, compute_forces_stress=True,
            exact_exchange=ctx.get("exact_exchange"), electrostatics=self.electrostatics,
        )
        if sym_proj is not None:
            obs = replace(obs, active_symmetry_ops=sym_proj.n_ops, magnetic_subgroup=sym_proj.subgroup_label)
        _wait_for(obs)
        timings = dict(self.timings)
        timings["forces_and_stress"] = time.perf_counter() - t0
        return replace(self, observables=obs, timings=timings, post_scf={})

    def eigenvalues_ev(self, kpoints_frac: Any | None = None) -> np.ndarray:
        """Kohn-Sham eigenvalues in eV at the SCF k-points or at given k-points.

        Theory:
            Eigenvalues of the converged Hamiltonian; no further self-consistency is involved.

        Algorithm:
            ``jax_siesta.observables.band_energies`` on ``scf_state.h_sparse``.

        Parameters:
            kpoints_frac: k-points ``(n_k, 3)`` in fractional reciprocal coordinates (default: the k-points of
                the SCF mesh, ``Results.kmesh``).

        Returns:
            Array ``(n_channels, n_k, n_bands)``; two channels for collinear spin, one otherwise.

        Invariants:
            Ascending in the band index.

        SIESTA Mapping:
            ``<SystemLabel>.EIG``.
        """
        if kpoints_frac is None and isinstance(self.info.get("eigenvalues_ev"), np.ndarray):
            return np.array(self.info["eigenvalues_ev"])  # computed once by Calculation.run
        kpts = self.kmesh.kpoints_frac if kpoints_frac is None else kpoints_frac
        return band_energies(self.scf_state.h_sparse, self.overlap, self.pattern, kpts, self.config.nspin) * HARTREE_TO_EV

    def band_structure(
        self,
        path: list[tuple[str, tuple[float, float, float]]],
        points_per_segment: int | list[int] = 30,
    ) -> BandStructure:
        """Band energies along straight lines between named k-points.

        Theory:
            The band structure is a non-self-consistent property of the converged Hamiltonian.

        Algorithm:
            Linear interpolation between consecutive points (fractional reciprocal coordinates), the path
            length measured in Cartesian reciprocal space (1/Bohr), and ``eigenvalues_ev`` on all points.

        Parameters:
            path: ``[(label, (k1, k2, k3)), ...]`` in units of the reciprocal lattice vectors.
            points_per_segment: Number of k-points of each segment (one integer, or one per segment).

        Returns:
            ``BandStructure`` with energies in eV.

        Invariants:
            The first point of the path is included once; every later named point ends its segment.

        SIESTA Mapping:
            ``%block BandLines`` with ``BandLinesScale ReciprocalLatticeVectors``.
        """
        n_seg = len(path) - 1
        if n_seg < 1:
            raise ValueError("A band path needs at least two points.")
        counts = [points_per_segment] * n_seg if isinstance(points_per_segment, int) else list(points_per_segment)
        kpts = [np.asarray(path[0][1], dtype=np.float64)]
        tick_idx = [0]
        for (_, k0), (_, k1), n in zip(path[:-1], path[1:], counts, strict=True):
            a, b = np.asarray(k0, dtype=np.float64), np.asarray(k1, dtype=np.float64)
            kpts.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
            tick_idx.append(len(kpts) - 1)
        k_frac = np.asarray(kpts)
        k_cart = k_frac @ np.asarray(self.structure.reciprocal_cell, dtype=np.float64).T
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(k_cart, axis=0), axis=1))])
        return BandStructure(
            kpoints_frac=k_frac,
            kpoints_cart=k_cart,
            distances=dist,
            energies_ev=self.eigenvalues_ev(k_frac),
            fermi_level_ev=self.fermi_level_ev,
            ticks=tuple((float(dist[i]), lbl) for i, (lbl, _) in zip(tick_idx, path, strict=True)),
            n_electrons=float(self.basis.total_valence_electrons - self.config.net_charge),
            nspin=self.config.nspin,
        )

    def downfold(self, orbitals: Any, **options: Any) -> Any:
        """Down-fold to a lattice model of localised orbitals with a constrained-RPA interaction.

        Theory:
            The target bands are rotated to localised orbitals, which gives the hopping integrals; the Coulomb
            interaction between these orbitals is screened by all electronic transitions outside the target
            space (constrained random phase approximation). See ``docs/theory/rpa_downfolding.md``.

        Algorithm:
            ``jax_siesta.downfold.downfold_model`` on this result.

        Parameters:
            orbitals: Trial orbitals, one per orbital of the model, as basis-orbital indices or tuples
                ``(atom, l, m)`` with atoms counted from zero.
            **options: The other arguments of ``downfold_model``; one of ``bands``, ``window_ev`` and
                ``outer_bands`` is needed.

        Returns:
            ``jax_siesta.downfold.DownfoldedModel`` (Hartree and Bohr; its files are in eV and Angstrom).

        Invariants:
            - The calculation itself is not changed.
            - Only for Fermi-Dirac occupations without a fixed spin moment (the down-folding rebuilds Fermi-Dirac
              occupations from the common Fermi level); ``InputError`` otherwise.

        SIESTA Mapping:
            None in SIESTA.
        """
        from jax_siesta.downfold import downfold_model

        if self.config.occupation_function != "fd" or self.config.fixed_spin_moment is not None:
            raise InputError(
                "Results.downfold uses Fermi-Dirac occupations at the common Fermi level; this run has "
                f"occupation_function={self.config.occupation_function!r}"
                + (f" and a fixed spin moment {self.config.fixed_spin_moment:g}" if self.config.fixed_spin_moment
                   is not None else "")
                + ". Run the SCF with occupation_function='fd' and no fixed_spin_moment for a down-folding."
            )

        return downfold_model(self, orbitals, **options)

    def to_ase(self, pbc: bool | tuple[bool, bool, bool] = True) -> Any:
        """The result as an ``ase.Atoms`` object with a ``SinglePointCalculator`` (needs ASE).

        Theory:
            Hands a finished single point to ASE and to its file writers: energy (extrapolated to zero smearing,
            ``energy_extrapolated_ev``), free energy (force-consistent), forces, stress (Voigt order, eV/Ang^3, ASE's sign, which is jsiesta's) and, for
            spin-polarised runs, the total and atomic spin moments.

        Algorithm:
            ``jax_siesta.interop.ase.results_to_atoms``; ASE is imported only here.

        Parameters:
            pbc: Periodicity of the returned atoms; the stress is attached only when all three are periodic.

        Returns:
            ``ase.Atoms``.

        Invariants:
            Raises ``ImportError`` with an install hint when ASE is missing; the results are not changed.

        SIESTA Mapping:
            The final energies, forces and stress of a SIESTA output.
        """
        try:
            from jax_siesta.interop.ase import results_to_atoms
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Results.to_ase needs ASE (pip install jsiesta[ase] or pip install ase).") from exc
        return results_to_atoms(self, pbc=pbc)

    def to_dict(self) -> dict[str, Any]:
        """Results as plain Python numbers and lists (for JSON), in eV and Angstrom.

        Theory:
            A machine-readable record of the run, complementary to the text output.

        Algorithm:
            Collects the unit-converted properties.

        Returns:
            Dictionary with the label, convergence data, energies, Fermi level, forces, stress, pressure (``None``
            with ``"forces_computed": false`` when the run skipped them), spin moments, the Mulliken populations,
            net charges and moments of the atoms (``"mulliken"``), the frontier levels on the SCF k-points,
            Hirshfeld charges when they were computed, the dipole moment (``"dipole"``, components ``None``
            without vacuum) and the electrostatic treatment (``"electrostatics"``: vacuum directions, slab
            correction, field, net charge and Madelung correction), geometry, mesh, timings, the ``"settings"`` in effect,
            the ``"warnings"``, the ``"provenance"`` record and ``"schema_version"`` (of this layout, see
            ``docs/user_guide/running.rst``).

        Invariants:
            Only JSON types (no arrays).

        SIESTA Mapping:
            The information of SIESTA's final output section, as written to ``<SystemLabel>.json`` by ``jsiesta``.
        """
        computed = self.forces_computed
        hirsh = self.info.get("hirshfeld")
        return {
            "schema_version": JSON_SCHEMA_VERSION,
            "label": self.label,
            "converged": self.converged,
            "outcome": str(self.observables.outcome),
            "n_scf_iterations": self.n_iterations,
            "units": {"energy": "eV", "length": "Ang", "force": "eV/Ang", "stress": "eV/Ang^3", "pressure": "GPa"},
            "energies": self.energies_ev,
            "fermi_level": self.fermi_level_ev,
            "fermi_levels_spin": list(self.fermi_levels_ev) if self.fermi_levels_ev is not None else None,
            "fixed_spin_moment": self.config.fixed_spin_moment,
            "forces_computed": computed,
            "forces": self.forces_ev_ang.tolist() if computed else None,
            "stress": self.stress_ev_ang3.tolist() if computed else None,
            "pressure": self.pressure_gpa if computed else None,
            "total_spin_moment": self.spin_moment.tolist(),
            "atomic_spin_moments": self.atomic_spin_moments.tolist(),
            "mulliken": self.mulliken().to_dict(orbitals=False),
            "frontier_levels": self.frontier_levels().to_dict(),
            **({"hirshfeld": hirsh.to_dict()} if isinstance(hirsh, HirshfeldPopulations) else {}),
            "dipole": self.dipole.to_dict() if self.dipole is not None else None,
            "electrostatics": self.electrostatics.to_dict() if self.electrostatics is not None else None,
            "cell": self.cell_ang.tolist(),
            "positions": self.positions_ang.tolist(),
            "species": [self.structure.species_labels[i] for i in self.structure.species_indices],
            "n_orbitals": int(self.basis.n_orb),
            "n_kpoints": int(self.kmesh.n_k),
            "mesh": list(self.mesh_shape),
            "scf_history": [dict(h) for h in self.scf_history],
            "timings_s": dict(self.timings),
            "settings": dict(self.info.get("settings", {})),
            "warnings": list(self.info.get("warnings", [])),
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class Calculation:
    """Inputs of a single-point calculation: geometry, species, settings and k-point sampling.

    Theory:
        Everything a static Kohn-Sham calculation depends on, in one immutable object: the ``Structure``, one
        ``SpeciesData`` (pseudopotential and basis) per species label, the ``SCFConfig`` (functional, spin, mesh,
        tolerances, mixing) and the Monkhorst-Pack grid.

    Algorithm:
        Built directly, with ``Calculation.from_fdf`` (SIESTA input file) or ``Calculation.from_structure``
        (structure plus pseudopotential files); ``check`` reports the set-up without running, ``run`` executes it.
        Both builders take their defaults from ``jax_siesta.app.defaults.USER_DEFAULTS``.

    Invariants:
        - ``species`` has an entry for every label of ``structure.species_labels``.
        - Frozen: variations are made with ``with_structure`` and ``with_config``.
        - ``info["warnings"]`` lists every warning about the input; ``info["run_dir"]`` is the directory where
          restart files are read (and where the command writes its files).

    SIESTA Mapping:
        The contents of an ``.fdf`` file together with the pseudopotential files it refers to.
    """

    structure: Structure
    species: dict[str, SpeciesData]
    config: SCFConfig = field(default_factory=SCFConfig)
    k_grid: tuple[int, int, int] = (1, 1, 1)
    k_shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    label: str = "jsiesta"
    mesh_shape: tuple[int, int, int] | None = None
    info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_structure(
        cls,
        structure: Structure,
        pseudo_dir: str | Path = ".",
        basis: str | dict[str, str | SpeciesBasisSpec] | None = None,
        k_grid: tuple[int, int, int] | None = None,
        k_shift: tuple[float, float, float] | None = None,
        label: str = "jsiesta",
        energy_shift_ry: float | None = None,
        split_norm: float | None = None,
        split_norm_h: float | None = None,
        mesh_shape: tuple[int, int, int] | None = None,
        config: SCFConfig | None = None,
        initial_moments: Any | None = None,
        **settings: Any,
    ) -> Calculation:
        """Set up a calculation from a structure and a directory of PSML pseudopotentials.

        Theory:
            The Python counterpart of writing an input file: the basis is generated from each species'
            pseudopotential with the given size, energy shift and split norm. Settings that are not given take
            the same defaults as an ``.fdf`` file (``USER_DEFAULTS``: LDA, 300 Ry, 300 K, DZP, 0.01 Ry, one Bohr
            magneton per atom to start a spin-polarised run), so that the two interfaces give the same
            calculation.

        Algorithm:
            Checks the setting names, loads the compiled library, resolves the functional, then
            ``find_pseudopotential`` and ``build_species`` per species label.

        Parameters:
            structure: Geometry (see ``make_structure``).
            pseudo_dir: Directory with ``<Label>.psml`` files.
            basis: Basis size for all species, or a mapping from label to size or ``SpeciesBasisSpec``
                (default ``DZP``).
            k_grid: Monkhorst-Pack divisions (default the Gamma point).
            k_shift: Monkhorst-Pack displacement in grid units (0.5 for a shifted grid).
            label: Name used for output files.
            energy_shift_ry: ``PAO.EnergyShift`` in Ry (default 0.01).
            split_norm: ``PAO.SplitNorm`` (default 0.15).
            split_norm_h: ``PAO.SplitNormH``, the split norm of hydrogen species (default: ``split_norm``).
                The default 0.15 gives hydrogen a second zeta that is too extended; 0.5 is SIESTA's
                recommendation and brings the H2 bond length from 0.777 to 0.748 Ang with a DZP basis (PBE).
            mesh_shape: Explicit real-space mesh ``(n1, n2, n3)`` instead of the one ``mesh_cutoff_ry`` gives
                (``Mesh.Sizes``); useful to keep the mesh fixed while the cell changes.
            config: A complete ``SCFConfig``, used as it is (its own field defaults, not ``USER_DEFAULTS``);
                ``settings`` then override its fields.
            initial_moments: Starting moments ``(n_atoms,)`` or ``(n_atoms, 3)`` in Bohr magnetons, replacing those
                of ``structure``; ``0`` starts a spin-polarised run from zero moments on purpose (with a warning).
            **settings: ``SCFConfig`` fields, e.g. ``xc_functional="PBE"``, ``mesh_cutoff_ry=200``,
                ``nspin=2``, ``use_symmetry=True``, and ``electronic_temperature_k`` (Kelvin) as an alternative to
                ``electronic_temp_ha``.

        Returns:
            ``Calculation``; ``info`` records the settings given explicitly (``"given"``), the basis options and
            the warnings.

        Invariants:
            - Raises ``InputError`` for an unknown setting name (with a suggestion) or functional,
              ``InstallationError`` without the compiled library, ``FileNotFoundError`` when a pseudopotential is
              missing.
            - Warnings are also emitted with ``warnings.warn`` (category ``JSiestaWarning``).

        SIESTA Mapping:
            ``ChemicalSpeciesLabel`` + ``PAO.BasisSize`` + the general options of an ``.fdf`` file.
        """
        _check_setting_names(settings, (), "Calculation.from_structure")
        given = set(settings) | {
            name for name, value in (
                ("basis", basis), ("k_grid", k_grid), ("energy_shift_ry", energy_shift_ry),
                ("split_norm", split_norm), ("split_norm_h", split_norm_h), ("mesh_sizes", mesh_shape),
                ("initial_moments", initial_moments),
            ) if value is not None
        }
        if "electronic_temp_ha" in given or "electronic_temperature_k" in given:
            given.add("electronic_temperature_k")
        cfg = _make_config(config, _apply_aliases(settings))
        backend = _load_library()
        _resolve_functional(cfg.xc_functional, backend["has_libxc"])
        zero_explicit = False
        if initial_moments is not None:
            m = np.asarray(initial_moments, dtype=np.float64)
            full = np.zeros((structure.n_atoms, 3), dtype=np.float64)
            if m.ndim == 0:
                full[:, 2] = float(m)
            elif m.ndim == 1:
                full[:, 2] = m
            else:
                full[:] = m
            structure = replace(structure, initial_moments=jnp.asarray(full))
            zero_explicit = not np.any(full)
        structure, moments_source = _seed_moments(structure, cfg.nspin, zero_explicit)
        size_default = str(USER_DEFAULTS["basis"])
        basis_choice = size_default if basis is None else basis
        shift_ry = float(USER_DEFAULTS["energy_shift_ry"]) if energy_shift_ry is None else float(energy_shift_ry)
        split = float(USER_DEFAULTS["split_norm"]) if split_norm is None else float(split_norm)
        species: dict[str, SpeciesData] = {}
        basis_info: dict[str, Any] = {}
        z_of_label = _species_atomic_numbers(structure)
        for lbl in structure.species_labels:
            size = basis_choice.get(lbl, size_default) if isinstance(basis_choice, dict) else basis_choice
            psml = find_pseudopotential(lbl, [Path(pseudo_dir)])
            sp_split = split_norm_h if (split_norm_h is not None and z_of_label[lbl] == 1) else split
            species[lbl], basis_info[lbl] = build_species(
                lbl, psml, size, xc=cfg.xc_functional, energy_shift_ha=0.5 * shift_ry, split_norm=sp_split,
                spin_orbit=(cfg.nspin == 8),
            )
            basis_info[lbl]["pseudopotential"] = str(psml)
        messages = _moment_notes(moments_source, cfg.fixed_spin_moment)
        messages += spin_orbit_messages(species, cfg.nspin, basis_info)
        _emit(messages)
        info = {
            "basis": basis_info,
            "basis_options": {
                "basis": basis_choice if isinstance(basis_choice, str) else "per species",
                "energy_shift_ry": shift_ry, "split_norm": split, "split_norm_h": split_norm_h,
            },
            "given": sorted(given) if config is None else ["SCFConfig"] + sorted(given),
            "moments": moments_source,
            "zero_moments_explicit": zero_explicit,
            "warnings": messages,
            "run_dir": str(Path.cwd()),
        }
        return cls(
            structure, species, cfg,
            tuple(USER_DEFAULTS["k_grid"] if k_grid is None else k_grid),  # type: ignore[arg-type]
            tuple(USER_DEFAULTS["k_shift"] if k_shift is None else k_shift),  # type: ignore[arg-type]
            label, mesh_shape, info,
        )

    @classmethod
    def from_fdf(
        cls,
        fdf_path: str | Path,
        pseudo_dir: str | Path | None = None,
        run_dir: str | Path | None = None,
        ignore_unsupported: bool = False,
    ) -> Calculation:
        """Set up a calculation from a SIESTA ``.fdf`` input file.

        Theory:
            The input file gives the geometry and the options; the pseudopotential of each species is the file
            ``<Label>.psml``; the basis follows ``PAO.BasisSize`` / ``PAO.EnergyShift`` / ``PAO.SplitNorm`` /
            ``%block PAO.Basis``, or is read from ``<Label>.ion.xml`` with ``User.Basis T``. As in SIESTA, the run
            directory (where restart files are read and outputs written) is the current directory, not the
            directory of the input file.

        Algorithm:
            ``parse_fdf`` (which raises for unsupported options unless ``ignore_unsupported``), the compiled
            library, the functional, then the species. Pseudopotentials and ``.ion.xml`` files are searched in
            ``pseudo_dir``, the directory of the input file and ``SIESTA_PS_PATH``; ``MD.UseSaveXV T`` replaces the
            geometry by that of ``<run_dir>/<SystemLabel>.XV``. Restart of the density matrix (``DM.UseSaveDM``)
            is handled by ``run``, from ``run_dir`` too.

        Parameters:
            fdf_path: Input file.
            pseudo_dir: Directory searched first for pseudopotentials and ``.ion.xml`` files.
            run_dir: Directory of the restart files (default: the current directory at the time of the call).
            ignore_unsupported: Continue without unsupported options and misspelt labels (they become warnings).

        Returns:
            ``Calculation``; ``info`` keeps the parsed ``io`` flags, the band lines, the ``Downfold.*`` options,
            the requested analyses (``"analysis"``: Mulliken level, Hirshfeld, PDOS, grid files),
            the classes of labels (``"labels"``), the labels that were not used (``"unused"``), the options set in
            the file (``"given"``), ``"run_dir"``, ``"input_dir"`` and ``"warnings"``.

        Invariants:
            - Raises ``InputError`` (a ``ValueError``) for an input that cannot be run as written (including an
              input without atoms or with an unsupported functional), ``UnsupportedFeatureError`` for options
              jsiesta does not implement, ``InstallationError`` without the compiled library.
            - Every warning is in ``info["warnings"]`` and is also emitted with ``warnings.warn`` (category
              ``JSiestaWarning``).

        SIESTA Mapping:
            ``siesta_init`` (reading of the input and of the species files).
        """
        fdf_path = Path(fdf_path)
        parsed = parse_fdf(fdf_path, ignore_unsupported=ignore_unsupported)
        structure: Structure = parsed["structure"]
        config: SCFConfig = parsed["config"]
        if structure.n_atoms == 0:
            raise InputError(f"{fdf_path}: no atoms (AtomicCoordinatesAndAtomicSpecies block missing or empty).")
        backend = _load_library()  # before the basis is generated: fail early without the compiled kernels
        _resolve_functional(config.xc_functional, backend["has_libxc"])
        input_dir = fdf_path.resolve().parent
        run_path = (Path(run_dir) if run_dir is not None else Path.cwd()).resolve()
        dirs = ([Path(pseudo_dir)] if pseudo_dir is not None else []) + [input_dir]
        label = parsed["io"]["system_label"]
        messages = list(parsed["warnings"])
        if parsed["io"]["use_save_xv"]:
            xv = run_path / f"{label}.XV"
            if xv.is_file():
                structure = structure_from_xv(xv, template=structure)
            else:
                messages.append(f"MD.UseSaveXV: {xv} not found, using the geometry of the input file.")
        bset = parsed["basis"]
        explicit = (
            parse_pao_basis_block(
                bset["pao_basis"], config.xc_functional, bset["energy_shift_ha"], bset["split_norm"],
                split_norm_h=bset["split_norm_h"],
            )  # fmt: skip
            if bset["pao_basis"]
            else {}
        )
        species: dict[str, SpeciesData] = {}
        basis_info: dict[str, Any] = {}
        z_of_label = _species_atomic_numbers(structure)
        for lbl in structure.species_labels:
            psml = find_pseudopotential(lbl, dirs)
            split = bset["split_norm"]
            if bset["split_norm_h"] is not None and z_of_label[lbl] == 1:
                split = bset["split_norm_h"]
            ion = None
            if bset["user_basis"]:
                ion = next((d / f"{lbl}.ion.xml" for d in dirs if (d / f"{lbl}.ion.xml").is_file()), None)
                if ion is None:
                    raise FileNotFoundError(f"User.Basis: {lbl}.ion.xml not found in {', '.join(map(str, dirs))}.")
            species[lbl], basis_info[lbl] = build_species(
                lbl, psml, explicit.get(lbl, bset["size"]), xc=config.xc_functional,
                energy_shift_ha=bset["energy_shift_ha"], split_norm=split, ion_path=ion,
                spin_orbit=(config.nspin == 8),
            )
            basis_info[lbl]["pseudopotential"] = str(psml)
        messages += spin_orbit_messages(species, config.nspin, basis_info)
        if config.nspin == 1:
            moments_source = "none"
        elif parsed["moments_given"]:
            moments_source = "input" if np.any(np.asarray(structure.initial_moments)) else "explicit zero"
        else:
            moments_source = "default seed"
        _emit(messages)
        if bset["user_basis"]:
            basis_name = "User.Basis (.ion.xml files)"
        elif explicit:
            basis_name = "%block PAO.Basis" + (f", {bset['size']} for other species" if len(explicit) < len(species) else "")
        else:
            basis_name = bset["size"]
        info = {
            "basis": basis_info,
            "basis_options": {
                "basis": basis_name, "energy_shift_ry": bset["energy_shift_ha"] / 0.5, "split_norm": bset["split_norm"],
                "split_norm_h": bset["split_norm_h"],
            },
            "io": parsed["io"],
            "band_lines": parsed["band_lines"],
            "downfold": parsed["downfold"],
            "analysis": parsed["analysis"],
            "labels": parsed["labels"],
            "unused": parsed["unused"],
            "given": parsed["given"],
            "moments": moments_source,
            "zero_moments_explicit": moments_source == "explicit zero",
            "warnings": messages,
            "run_dir": str(run_path),
            "input_dir": str(input_dir),
            "input_file": str(fdf_path),
        }
        return cls(
            structure, species, config, parsed["k_grid"], parsed["k_shift"], label, parsed["mesh_sizes"], info
        )

    @classmethod
    def from_ase(cls, atoms: Any, pseudo_dir: str | Path = ".", **settings: Any) -> Calculation:
        """Set up a calculation from an ``ase.Atoms`` object (any structure ASE can read: CIF, POSCAR, XYZ...).

        Theory:
            The geometry of ``atoms`` (cell rows and positions in Angstrom, chemical symbols, initial magnetic
            moments) with the settings of ``from_structure``. jsiesta is periodic along all three lattice vectors,
            whatever ``atoms.pbc`` says.

        Algorithm:
            ``jax_siesta.interop.ase.structure_from_ase``, then ``from_structure``.

        Parameters:
            atoms: ASE ``Atoms`` with three non-zero cell vectors (``atoms.center(vacuum=...)`` for a molecule).
            pseudo_dir: Directory with ``<Label>.psml`` files.
            **settings: The keyword arguments of ``from_structure`` (``basis``, ``k_grid``, ``xc_functional``...).

        Returns:
            ``Calculation``.

        Invariants:
            Raises ``InputError`` for a cell without volume (with the ``atoms.center`` hint) and what
            ``from_structure`` raises.

        SIESTA Mapping:
            A structure converted to an ``.fdf`` geometry by an external tool.
        """
        from jax_siesta.interop.ase import structure_from_ase

        return cls.from_structure(structure_from_ase(atoms), pseudo_dir, **settings)

    def with_structure(self, structure: Structure) -> Calculation:
        """The same calculation for another geometry (same species, settings and k-grid).

        Theory:
            Energy-volume curves, finite-difference checks and scans repeat a calculation on modified
            structures with everything else fixed.

        Algorithm:
            ``dataclasses.replace``; compiled functions are reused when the array shapes do not change. A
            spin-polarised calculation given a structure without moments starts from the default moments, as
            ``from_structure`` does (unless zero moments were asked for explicitly).

        Parameters:
            structure: New geometry with the same species labels.

        Returns:
            New ``Calculation``.

        Invariants:
            ``self`` is unchanged.

        SIESTA Mapping:
            Editing the geometry blocks of an input file.
        """
        structure, source = _seed_moments(structure, self.config.nspin, bool(self.info.get("zero_moments_explicit")))
        info = dict(self.info)
        if source != "none":
            info["moments"] = source
        return replace(self, structure=structure, info=info)

    def with_config(self, **settings: Any) -> Calculation:
        """The same calculation with some ``SCFConfig`` fields changed.

        Theory:
            Convergence studies vary one numerical parameter (mesh cutoff, temperature, tolerance) at a time.

        Algorithm:
            ``dataclasses.replace`` on the configuration; ``k_grid``, ``k_shift``, ``label`` and ``mesh_shape``
            may be given too, and ``electronic_temperature_k`` as an alternative to ``electronic_temp_ha``. The
            basis is not regenerated (build a new calculation to change it), except that a change of ``nspin`` to
            or from 8 rebuilds the species with the same arguments for the other projector set (``lj`` projectors
            for spin-orbit) and checks them (``spin_orbit_messages``). A change of ``xc_functional`` is
            validated; a change to a spin-polarised run seeds the default moments when there are none.

        Parameters:
            **settings: ``SCFConfig`` fields and/or ``k_grid``, ``k_shift``, ``label``, ``mesh_shape``.

        Returns:
            New ``Calculation``.

        Invariants:
            - ``self`` is unchanged.
            - Raises ``InputError`` for an unknown setting name (with a suggestion) or functional.

        SIESTA Mapping:
            Editing options of an input file.
        """
        _check_setting_names(settings, _OWN_SETTINGS, "Calculation.with_config")
        settings = _apply_aliases(settings)
        own = {k: settings.pop(k) for k in _OWN_SETTINGS if k in settings}
        config = _make_config(self.config, settings)
        if config.xc_functional != self.config.xc_functional:
            _resolve_functional(config.xc_functional, _load_library()["has_libxc"])
        info = dict(self.info)
        renamed = {"electronic_temp_ha": "electronic_temperature_k", "mesh_shape": "mesh_sizes"}
        info["given"] = sorted(set(info.get("given", [])) | {renamed.get(k, k) for k in (*settings, *own)})
        structure, source = _seed_moments(self.structure, config.nspin, bool(info.get("zero_moments_explicit")))
        if source != "none" or "moments" in info:
            info["moments"] = source
        species = self.species
        if (config.nspin == 8) != (self.config.nspin == 8):
            # The projector set depends on spin-orbit (lj projectors or a set without j): rebuild the species that
            # build_species made, with the same basis arguments; then check the new spin mode.
            species = dict(self.species)
            basis_info = {lbl: dict(b) for lbl, b in info.get("basis", {}).items()}
            for lbl, binfo in basis_info.items():
                args = binfo.get("build")
                if lbl in species and isinstance(args, dict):
                    species[lbl], new_info = build_species(**{**args, "spin_orbit": config.nspin == 8})
                    basis_info[lbl] = {**binfo, **new_info}
            info["basis"] = basis_info
            new_messages = spin_orbit_messages(species, config.nspin, basis_info)
            info["warnings"] = [
                m for m in info.get("warnings", []) if not m.startswith(SPIN_ORBIT_PREFIX)
            ] + new_messages
            _emit(new_messages)
        return replace(self, config=config, structure=structure, info=info, species=species, **own)

    def settings_in_effect(self) -> dict[str, dict[str, Any]]:
        """The options that define this calculation, each with its value and whether it is a default.

        Theory:
            A result can only be reproduced or compared when every option that shaped it is known, including
            those the user did not set. The report header and ``<label>.json`` show this table.

        Algorithm:
            Reads ``config``, ``k_grid``, the basis options and the moments of ``info``; an option is marked
            ``"input"`` when it was set in the input file or passed explicitly, ``"default"`` otherwise
            (``"SCFConfig"`` for a calculation built directly from an ``SCFConfig``).

        Returns:
            ``{name: {"value": ..., "source": "input" | "default" | "SCFConfig"}}`` with JSON values; energies in
            the units named by the key.

        Invariants:
            The names are those of ``USER_DEFAULTS`` plus ``mesh_sizes``, ``initial_moments``,
            ``electronic_temperature_ev`` and ``h_tol_ev``.

        SIESTA Mapping:
            The ``redata`` echo of the options at the start of a SIESTA output.
        """
        cfg = self.config
        given = set(self.info.get("given", []))
        fallback = "SCFConfig" if ("SCFConfig" in given or "given" not in self.info) else "default"
        bopts = self.info.get("basis_options", {})
        io = self.info.get("io", {})
        temp_k = cfg.electronic_temp_ha / KB_HARTREE_PER_KELVIN
        moments = self.info.get("moments", "input" if cfg.nspin > 1 else "none")
        if moments == "default seed":
            moments_text = f"{float(USER_DEFAULTS['initial_moment_mub']):g} Bohr magneton per atom along z (default seed)"
        elif moments == "explicit zero":
            moments_text = "zero (given)"
        elif cfg.nspin == 1:
            moments_text = "none (no spin polarisation)"
        else:
            m = np.asarray(self.structure.initial_moments, dtype=np.float64)
            moments_text = "from input: " + ", ".join(f"{v:g}" for v in np.linalg.norm(m, axis=1)) + " Bohr magnetons"
        values: dict[str, Any] = {
            "basis": bopts.get("basis", "explicit SpeciesData"),
            "energy_shift_ry": bopts.get("energy_shift_ry"),
            "split_norm": bopts.get("split_norm"),
            "split_norm_h": bopts.get("split_norm_h"),
            "xc_functional": cfg.xc_functional,
            "dispersion": cfg.dispersion,
            "mesh_cutoff_ry": cfg.mesh_cutoff_ry,
            "mesh_sizes": list(self.mesh_shape) if self.mesh_shape is not None else None,
            "k_grid": list(self.k_grid),
            "k_shift": list(self.k_shift),
            "nspin": cfg.nspin,
            "initial_moments": moments_text,
            "net_charge": cfg.net_charge,
            "slab_dipole_correction": cfg.slab_dipole_correction,
            "external_field_v_ang": list(cfg.external_field_v_ang) if cfg.external_field_v_ang is not None else None,
            "electronic_temperature_k": temp_k,
            "electronic_temperature_ev": cfg.electronic_temp_ha * HARTREE_TO_EV,
            "occupation_function": cfg.occupation_function,
            "mp_order": cfg.mp_order,
            "fixed_spin_moment": cfg.fixed_spin_moment,
            "mixer_variant": cfg.mixer_variant,
            "mix_target": cfg.mix_target,
            "mix_weight": cfg.mix_weight if cfg.mix_weight is not None else "automatic",
            "mix_history": cfg.mix_history if cfg.mix_history is not None else "automatic",
            "kerker_q0sq_ry": cfg.kerker_q0sq_ry,
            "kerker_floor": cfg.kerker_floor,
            "grid_cell_sampling": [list(p) for p in cfg.grid_cell_sampling],
            "grid_cell_sampling_scf": cfg.grid_cell_sampling_scf,
            "eigensolver": cfg.eigensolver,
            "eigenstates": cfg.eigenstates if cfg.eigenstates is not None else "automatic",
            "d_tol": cfg.d_tol,
            "h_tol_ev": cfg.h_tol_ha * HARTREE_TO_EV,
            "e_tol_ha": cfg.e_tol_ha,
            "max_scf_iterations": cfg.max_scf_iterations,
            "use_symmetry": cfg.use_symmetry,
            "must_converge": bool(io.get("must_converge", USER_DEFAULTS["must_converge"])),
        }
        aliases = {"electronic_temperature_ev": "electronic_temperature_k", "h_tol_ev": "h_tol_ha"}
        out: dict[str, dict[str, Any]] = {}
        for name, value in values.items():
            key = aliases.get(name, name)
            source = "input" if key in given or (key == "electronic_temperature_k" and "electronic_temp_ha" in given) else fallback
            if name == "initial_moments":
                source = "default" if moments == "default seed" else ("input" if cfg.nspin > 1 else fallback)
            out[name] = {"value": value, "source": source}
        return out

    def _prepare(self) -> tuple[dict[str, Any], list[str], float, tuple[int, int]]:
        """Checks shared by ``check`` and ``run``: library, functional, species, geometry; run-time warnings."""
        backend = _load_library()
        _resolve_functional(self.config.xc_functional, backend["has_libxc"])
        if self.config.grid_cell_sampling:
            from jax_siesta.grid.mesh import check_grid_cell_sampling

            try:
                check_grid_cell_sampling(self.config.xc_functional)
            except ValueError as exc:
                raise InputError(str(exc)) from None
        missing =[lbl for lbl in self.structure.species_labels if lbl not in self.species]
        if missing:
            raise InputError(f"No species data for {missing}; species available: {sorted(self.species)}.")
        used = {lbl: self.species[lbl] for lbl in self.structure.species_labels}
        so_messages = spin_orbit_messages(used, self.config.nspin, self.info.get("basis", {}))
        d_min, pair, messages = _geometry_messages(self.structure)
        messages = messages + so_messages + _moment_notes(self.info.get("moments", ""), self.config.fixed_spin_moment)
        io = self.info.get("io", {})
        if io.get("use_save_dm"):
            dm_file = Path(self.info.get("run_dir", ".")).resolve() / io["dm_init_file"]
            if not dm_file.is_file():
                messages.append(f"DM.UseSaveDM: {dm_file} not found, starting from atomic densities.")
        known = set(self.info.get("warnings", []))
        return backend, [m for m in messages if m not in known], d_min, pair

    def check(self) -> CheckReport:
        """Set up everything short of the SCF and report it: what ``jsiesta --check`` prints.

        Theory:
            Errors that can be found before the self-consistent cycle (no compiled library, unknown functional,
            overlapping atoms, a cell in the wrong units, a problem too large for the machine) should cost
            seconds, not a failed job.

        Algorithm:
            The checks of ``run`` (compiled library first, functional, closest atoms), then the basis, the sparse
            pattern, the Monkhorst-Pack k-points and the real-space mesh as ``run`` builds them without symmetry,
            and ``estimate_memory_bytes``. No two-centre integrals, no symmetry engine, no compilation.

        Returns:
            ``CheckReport``.

        Invariants:
            - Raises what ``run`` would raise before its SCF (``InputError``, ``InstallationError``).
            - Run-time warnings are emitted with ``warnings.warn`` and listed in the report.

        SIESTA Mapping:
            The set-up phase of ``siesta_init`` (SIESTA has no dry-run mode).
        """
        backend, messages, d_min, pair = self._prepare()
        _emit(messages)
        st, cfg = self.structure, self.config
        functional = _resolve_functional(cfg.xc_functional, backend["has_libxc"])
        basis = PSMLBasisLoader().build_basis(st, self.species, include_soc_projectors=(cfg.nspin == 8))
        pattern = build_sparse_pattern(st, basis, orbital_range_scale=cfg.hfx_pattern_scale)
        kmesh = build_monkhorst_pack_mesh(self.k_grid, self.k_shift, time_reversal=cfg.nspin in (1, 2))
        n1, n2, n3 = self.mesh_shape or choose_mesh_dimensions(
            st.cell, cfg.mesh_cutoff_ry, criterion=cfg.mesh_criterion, mesh_subdivisions=cfg.mesh_subdivisions
        )
        mesh_shape = (int(n1), int(n2), int(n3))
        try:
            if not all(st.pbc):
                check_open_boundaries(st, basis)
            if needs_electrostatic_setup(cfg):
                elec = electrostatic_setup(st, basis, mesh_shape, cfg)
                new = [m for m in elec.messages if m not in messages]
                _emit(new)
                messages = messages + new
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        from jax_siesta.grid.mesh import siesta_mesh_cutoff_ry

        cell = np.asarray(st.cell, dtype=np.float64)
        volume = float(abs(np.linalg.det(cell)))
        memory = estimate_memory_bytes(
            basis.n_orb, np.asarray(basis.orb_rcut), pattern.n_edges, kmesh.kpoints_frac, mesh_shape, volume,
            cfg.nspin,
        )
        counts: dict[str, int] = {}
        for sp in st.species_indices:
            counts[st.species_labels[sp]] = counts.get(st.species_labels[sp], 0) + 1
        return CheckReport(
            label=self.label,
            cell_ang=(cell.T * BOHR_TO_ANGSTROM).tolist(),
            volume_ang3=volume * BOHR_TO_ANGSTROM**3,
            n_atoms=st.n_atoms,
            species=counts,
            min_distance_ang=d_min,
            closest_pair=pair,
            n_orbitals=int(basis.n_orb),
            n_projectors=int(basis.n_kb),
            n_electrons=float(basis.total_valence_electrons) - cfg.net_charge,
            n_edges=int(pattern.n_edges),
            k_grid=tuple(int(n) for n in self.k_grid),  # type: ignore[arg-type]
            k_shift=tuple(float(x) for x in self.k_shift),  # type: ignore[arg-type]
            n_kpoints=int(kmesh.n_k),
            mesh_shape=mesh_shape,
            mesh_cutoff_ry=float(siesta_mesh_cutoff_ry(st.cell, mesh_shape)),
            requested_mesh_cutoff_ry=float(cfg.mesh_cutoff_ry),
            functional=functional,
            has_libxc=bool(backend["has_libxc"]),
            has_cuda=bool(backend.get("has_cuda", False)),
            library_path=str(backend.get("library_path", "")),
            memory_bytes=memory,
            warnings=tuple(list(self.info.get("warnings", [])) + messages),
        )

    def run(
        self,
        log: Callable[[str], None] | None = None,
        initial_dm: Any | None = None,
        initial_h: Any | None = None,
        dm_correction: Any | None = None,
        must_converge: bool | None = None,
        compute_forces_stress: bool | None = None,
    ) -> Results:
        """Run the self-consistent cycle and evaluate energy, forces and stress.

        Theory:
            Solves the Kohn-Sham equations self-consistently for the fixed geometry, then evaluates the energy
            at the output density matrix and its derivatives with respect to the atomic positions (forces) and
            to strain (stress). The cheap analyses of the final state (Mulliken populations, frontier levels on
            the SCF k-points) are always done; Hirshfeld charges when the input asks for them.

        Algorithm:
            The checks of ``check`` (compiled library, functional, closest atoms) and the report header, then
            ``build_basis``, the sparsity pattern, k-points and mesh (through ``build_native_symmetry`` when
            ``config.use_symmetry``), the two-centre integrals, ``run_scf`` and ``StaticObservableEvaluator``.
            With ``DM.UseSaveDM T`` in the originating input file and no ``initial_dm``,
            ``<run_dir>/<SystemLabel>.DM`` is read if present.

        Parameters:
            log: Function receiving progress lines (e.g. ``print``); silent when ``None``. The lines are the
                report the ``jsiesta`` command prints: header, options in effect, species, SCF table, results and
                the warnings.
            initial_dm: Starting density matrix on the pattern of this calculation (see ``jax_siesta.io.read_dm``).
            initial_h: Starting Hamiltonian in Hartree (see ``jax_siesta.io.read_nc_restart``).
            dm_correction: Fixed matrix on the pattern added to the density matrix of the Kohn-Sham states in
                every iteration (``jax_siesta.downfold.CorrelatedSubspace.density_matrix_correction``), for
                charge self-consistency with a many-body solver. The energy is then the Kohn-Sham functional of
                the corrected density matrix; forces and stress are not its derivatives.
            must_converge: Raise ``SCFConvergenceError`` when the SCF does not converge. ``None`` (default) takes
                ``SCF.MustConverge`` of the input file, true otherwise. ``False`` returns the results of a run
                that did not converge, with ``Results.converged == False``.
            compute_forces_stress: Evaluate forces and stress after the SCF. ``None`` (default) takes
                ``JSiesta.ForcesAndStress`` of the input file, true otherwise. With ``False`` only the energy is
                evaluated; ``Results.forces_ev_ang`` (and the stress and pressure) then raise
                ``ForcesNotComputedError`` and ``Results.with_forces_and_stress()`` adds them later without a new
                SCF (the run keeps its two-centre integrals for that).

        Returns:
            ``Results``; ``Results.info`` holds the warnings and the settings in effect.

        Invariants:
            - Raises ``SCFConvergenceError`` (with ``.results``) when the SCF does not converge and
              ``must_converge``; the report is logged first.
            - Raises ``NumericalBreakdownError`` when the SCF breaks down numerically, ``InputError`` and
              ``InstallationError`` for the problems ``check`` finds.

        SIESTA Mapping:
            ``siesta_forces`` for one geometry; ``SCF.MustConverge``.
        """
        from jax_siesta.app import report

        say = log if log is not None else (lambda _line: None)
        timings: dict[str, float] = {}
        t_start = time.perf_counter()
        structure, config = self.structure, self.config
        io = self.info.get("io", {})
        if must_converge is None:
            must_converge = bool(io.get("must_converge", USER_DEFAULTS["must_converge"]))
        if compute_forces_stress is None:
            compute_forces_stress = bool(io.get("forces_and_stress", True))
        _, run_messages, _, _ = self._prepare()
        _emit(run_messages)
        all_warnings = list(self.info.get("warnings", [])) + run_messages
        provenance = collect_provenance(self, invocation=str(self.info.get("invocation", "Python interface")))
        for line in report.header_lines(self, all_warnings, provenance=provenance):
            say(line)
        basis = PSMLBasisLoader().build_basis(structure, self.species, include_soc_projectors=(config.nspin == 8))

        sym_proj = None
        mesh_shape = self.mesh_shape
        if config.use_symmetry:
            from jax_siesta.symmetry.engine import build_native_symmetry

            # An explicit mesh must be given to the engine, which tabulates how each operation permutes the
            # mesh points (and rejects a mesh that is not commensurate with the group).
            sym_proj, pattern, kmesh, mesh_shape = build_native_symmetry(
                structure, basis, self.k_grid, config, k_shifts=self.k_shift, mesh_shape_override=mesh_shape
            )
            two_center = sym_proj.evaluate_irreducible_two_center(structure, basis, pattern, config)
        else:
            pattern = build_sparse_pattern(structure, basis, orbital_range_scale=config.hfx_pattern_scale)
            # Time-reversal pairs (k, -k) are solved once for nspin 1 and 2; with spinors they differ.
            kmesh = build_monkhorst_pack_mesh(self.k_grid, self.k_shift, time_reversal=config.nspin in (1, 2))
            mesh_shape = mesh_shape or choose_mesh_dimensions(
                structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion,
                mesh_subdivisions=config.mesh_subdivisions,
            )
            two_center = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
        mesh_shape = tuple(int(x) for x in mesh_shape)  # type: ignore[assignment]
        # Vacuum, slab dipole correction, field, net charge: fixed for this geometry before the SCF.
        try:
            if not all(structure.pbc):
                check_open_boundaries(structure, basis)
            electrostatics = electrostatic_setup(structure, basis, mesh_shape, config)  # type: ignore[arg-type]
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        timings["setup"] = time.perf_counter() - t_start
        for line in report.system_lines(self, basis, pattern, kmesh, mesh_shape, sym_proj):
            say(line)
        for note in electrostatics.notes:
            say(f"jsiesta: electrostatics: {note}")
        elec_messages = [m for m in electrostatics.messages if m not in all_warnings]
        for msg in elec_messages:
            say(f"jsiesta: WARNING: {msg}")
        _emit(elec_messages)
        all_warnings += elec_messages
        # Conditioning of the basis: smallest overlap eigenvalue over the k-points (one eigvalsh of S per k-point).
        say("jsiesta: " + overlap_conditioning(two_center.overlap, pattern, kmesh).summary())
        # The SCF's eigensolver (full spectrum or the lowest states; jax_siesta.scf.subset_solver) and its states.
        say("jsiesta: " + choose_eigensolver(
            config.eigensolver, config.eigenstates, float(basis.total_valence_electrons) - config.net_charge,
            config.nspin, pattern.n_orb * (2 if config.nspin in (4, 8) else 1)).summary())  # fmt: skip

        if initial_dm is None and initial_h is None and io.get("use_save_dm"):
            dm_file = Path(self.info.get("run_dir", ".")).resolve() / io["dm_init_file"]
            if dm_file.is_file():
                initial_dm = read_dm(dm_file, pattern, config.nspin, basis=basis)
                say(f"jsiesta: density matrix read from {dm_file}")

        history: list[dict[str, float]] = []
        # Wall time at the end of each iteration (the callback receives host floats, so the iteration is done):
        # the first iteration includes the compilation of the SCF step, the later ones reuse it.
        iteration_ends: list[float] = []

        def _on_iteration(rec: dict[str, float]) -> None:
            iteration_ends.append(time.perf_counter())
            history.append(rec)
            say(report.scf_line(rec))

        say("")
        say(report.SCF_HEADER)
        t_scf = time.perf_counter()
        # Exact exchange of a hybrid functional: one stage per geometry, shared by the SCF and the final energy.
        exact_exchange = build_exact_exchange(
            structure, basis, pattern, config, k_grid=self.k_grid, forces=bool(compute_forces_stress)
        )
        if exact_exchange is not None:
            spec = exact_exchange.spec
            say(
                f"jsiesta: hybrid functional: exact exchange alpha = {spec.alpha:g}, beta = {spec.beta:g}, "
                f"omega = {spec.omega:g} Bohr^-1; {config.hfx_n_gauss} Gaussians per shell, largest fit residual "
                f"{max(g.residual for sh in exact_exchange.species_shells for g in sh):.1e}"
            )
        # Warnings of the SCF driver (overlap conditioning, electron count) go to the report and to the results.
        with _warnings.catch_warnings(record=True) as scf_warnings:
            _warnings.simplefilter("always")
            state, mesh_shape = run_scf(
                structure, basis, pattern, two_center, kmesh, config, mesh_shape=mesh_shape, sym_proj=sym_proj,
                initial_dm=initial_dm, initial_h=initial_h, callback=_on_iteration, exact_exchange=exact_exchange,
                dm_correction=None if dm_correction is None else jnp.asarray(dm_correction),
                electrostatics=electrostatics,
            )
        if "raised from" in state.eigensolver_summary:
            say("jsiesta: " + state.eigensolver_summary)
        driver_messages = [str(w.message) for w in scf_warnings if str(w.message) not in all_warnings]
        for msg in driver_messages:
            say(f"jsiesta: WARNING: {msg}")
        _emit(driver_messages)
        all_warnings += driver_messages
        timings["scf"] = time.perf_counter() - t_scf
        if iteration_ends:
            timings["scf_first_iteration"] = iteration_ends[0] - t_scf
            if len(iteration_ends) > 1:
                timings["scf_later_iterations_mean"] = (iteration_ends[-1] - iteration_ends[0]) / (
                    len(iteration_ends) - 1
                )
        if state.outcome in ("numerical_breakdown", "invalid_input"):
            raise NumericalBreakdownError(
                f"SCF failed: {state.outcome} after {len(history)} iterations. Try a smaller mixing weight "
                "(SCF.Mixer.Weight), a higher ElectronicTemperature or other starting moments."
            )
        t_obs = time.perf_counter()
        obs = StaticObservableEvaluator().evaluate(
            structure, basis, pattern, two_center, kmesh, state, config, mesh_shape=mesh_shape, sym_proj=sym_proj,
            exact_exchange=exact_exchange, compute_forces_stress=bool(compute_forces_stress),
            electrostatics=electrostatics,
        )
        if sym_proj is not None:
            obs = replace(obs, active_symmetry_ops=sym_proj.n_ops, magnetic_subgroup=sym_proj.subgroup_label)
        _wait_for(obs)  # JAX dispatches asynchronously: without this the time would show up in the next stage
        timings["forces_and_stress" if compute_forces_stress else "final_energy"] = time.perf_counter() - t_obs
        # Cheap analyses of the final state: Mulliken populations (edge sums) and the frontier levels (one
        # diagonalisation at the SCF k-points).
        t_an = time.perf_counter()
        mesh_tuple = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
        analysis = self.info.get("analysis") or {}
        eig_ev = np.asarray(
            band_energies(state.h_sparse, two_center.overlap, pattern, kmesh.kpoints_frac, config.nspin)
        ) * HARTREE_TO_EV
        info: dict[str, Any] = {
            "warnings": all_warnings, "settings": self.settings_in_effect(),
            "projectors": {lbl: projector_summary(self.species[lbl], config.nspin) for lbl in structure.species_labels},
            "electrostatics": electrostatics,
            "dipole": dipole_moment(
                structure, basis, pattern, state.dm_out, mesh_tuple, config.nspin, vacuum=electrostatics.vacuum
            ),
            "mulliken": mulliken_populations(state.dm_out, two_center.overlap, pattern, basis, structure, config.nspin),
            "mulliken_level": int(analysis.get("mulliken_level", 0)),
            "eigenvalues_ev": eig_ev,
            "frontier_levels": frontier_levels(
                eig_ev, np.asarray(kmesh.kpoints_frac), float(state.fermi_level_ha) * HARTREE_TO_EV,
                config.electronic_temp_ha * HARTREE_TO_EV, occupation_function=config.occupation_function,
                mp_order=config.mp_order,
                fermi_levels_ev=None if state.fermi_levels_spin_ha is None else (
                    float(state.fermi_levels_spin_ha[0]) * HARTREE_TO_EV,
                    float(state.fermi_levels_spin_ha[1]) * HARTREE_TO_EV,
                ),
            ),
        }
        post_scf = {} if compute_forces_stress else {
            "two_center": two_center, "sym_proj": sym_proj, "exact_exchange": exact_exchange,
        }
        results = Results(
            label=self.label, structure=structure, basis=basis, pattern=pattern, kmesh=kmesh, config=config,
            mesh_shape=mesh_tuple, overlap=two_center.overlap, scf_state=state, observables=obs,
            k_grid=tuple(self.k_grid), scf_history=tuple(history), timings=timings,  # type: ignore[arg-type]
            info=info, post_scf=post_scf, provenance=provenance,
        )
        if analysis.get("hirshfeld"):
            info["hirshfeld"] = results.hirshfeld()
        if info["mulliken_level"] >= 2:
            info["overlap_populations"] = results.overlap_populations()
        timings["analysis"] = time.perf_counter() - t_an
        timings["total"] = time.perf_counter() - t_start
        for line in report.final_lines(results):
            say(line)
        if must_converge and not results.converged:
            raise SCFConvergenceError(
                f"SCF did not converge in {results.n_iterations} iterations ({results.observables.outcome}): the "
                "energies, forces and stress are not self-consistent. The partial results are in the .results "
                "attribute of this exception; run(must_converge=False) returns them instead of raising.",
                results,
            )
        return results


__all__ = [
    "EV_PER_ANG3_TO_GPA",
    "MIN_DISTANCE_ERROR_ANG",
    "MIN_DISTANCE_WARNING_ANG",
    "BandStructure",
    "Calculation",
    "CheckReport",
    "ForcesNotComputedError",
    "Results",
    "estimate_memory_bytes",
    "make_structure",
]
