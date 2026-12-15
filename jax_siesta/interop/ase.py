r"""ASE calculator and structure conversions: ASE drivers on top of jsiesta's static single points.

Theory:
    An ASE calculator maps an ``ase.Atoms`` object to the energy, the forces and the stress; ASE's optimisers,
    filters, equation-of-state fits, NEB and vibration modules only call that map. jsiesta's forces and stress
    are the derivatives of the electronic free energy ``F = E - sigma S`` (with the generalised entropy of the
    occupation function, Fermi-Dirac by default), so ASE's force-consistent energy (``free_energy``) is ``F``.
    ``energy`` is the energy extrapolated to zero smearing width ``E_0`` (``Results.energy_extrapolated_ev``:
    ``(E + F)/2`` for Fermi-Dirac, ``(E + 3F)/4`` for Methfessel-Paxton order 1, ``(E + 2F)/3`` for cold
    smearing), the meaning ``ase.Atoms.get_potential_energy`` documents ("the energy extrapolated to zero Kelvin",
    as ASE's VASP reader reports it); for an insulator ``E_0 = E = F``. The stress is
    :math:`\sigma_{ij} = (1/V)\,\partial F/\partial\varepsilon_{ij}`, negative under compression: ASE's
    definition and sign, so no conversion other than the Voigt order is needed (checked against ASE's numerical
    stress by ``tests/test_ase_interface.py``).

Algorithm:
    ``structure_from_ase`` converts the cell (rows are lattice vectors in both programs' user-facing
    conventions), the positions in Angstrom, the species labels and the initial magnetic moments.
    ``JSiesta.calculate`` builds a ``Calculation`` once (pseudopotentials and basis tables are generated at that
    point only) and reuses it with ``Calculation.with_structure`` for every later geometry with the same species.
    The density matrix of the previous converged geometry is mapped onto the sparse pattern of the new one,
    element by element (``(row orbital, column orbital, lattice shift)``), and seeds the SCF (``run_scf``
    renormalises it to the electron count). SCF failures become ``ase.calculators.calculator.SCFError`` /
    ``CalculationFailed`` so that ASE drivers stop.

Invariants:
    - Units at the ASE side are eV, Angstrom, eV/Angstrom and eV/Angstrom^3, Voigt order ``xx yy zz yz xz xy``.
    - jsiesta's mesh and Poisson solver are periodic along all three lattice vectors: every ``Atoms`` object needs
      three non-zero, linearly independent cell vectors. ``atoms.pbc`` is passed through to ``Structure.pbc``:
      ``pbc=False`` along a direction declares it vacuum, and the run stops (``InputError``) when orbitals,
      projectors or neutral-atom potentials reach across that boundary (enlarge the vacuum with
      ``atoms.center(vacuum=...)`` or set ``pbc=True``). The stress is given only for ``pbc`` true along all three.
    - ``dipole`` (e Ang) is given when the cell has vacuum along at least one lattice vector (components without
      vacuum are NaN); the slab dipole correction is applied only when ``slab_dipole_correction=True`` is given.
    - Nothing is computed for unchanged atoms (ASE's ``check_state`` protocol).

SIESTA Mapping:
    Replaces SIESTA's geometry drivers (``MD.TypeOfRun``) by ASE's; the reuse of the density matrix of the
    previous geometry step is what SIESTA does between relaxation steps (``restruct_dSpData2D`` when the
    sparsity pattern changes).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import os
from pathlib import Path
import time
from typing import Any
import warnings as _warnings

from ase import Atoms
from ase.calculators.calculator import (
    CalculationFailed,
    Calculator,
    PropertyNotImplementedError,
    SCFError,
    all_changes,
)
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import chemical_symbols
from ase.stress import full_3x3_to_voigt_6_stress
import numpy as np

from jax_siesta.app.calculation import (
    Calculation,
    Results,
    _apply_aliases,
    _check_setting_names,
    _make_config,
    make_structure,
)
from jax_siesta.app.errors import InputError, JSiestaWarning, NumericalBreakdownError, SCFConvergenceError
from jax_siesta.core.types import BOHR_TO_ANGSTROM, SparsePattern, Structure
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern

# Keywords of JSiesta besides the SCFConfig fields: those of Calculation.from_structure that the calculator passes
# through, the ASE-style aliases and the run-time options.
_STRUCTURE_KEYWORDS = ("pseudo_dir", "basis", "k_shift", "energy_shift_ry", "split_norm", "split_norm_h", "mesh_shape")
_ALIASES = ("kpts", "k_grid", "charge")
_RUNTIME_KEYWORDS = ("log", "warm_start", "write_files")
_KEYWORDS = _STRUCTURE_KEYWORDS + _ALIASES + _RUNTIME_KEYWORDS


def _cell_rows_ang(atoms: Any) -> np.ndarray:
    """Lattice vectors of ``atoms`` as rows (Angstrom); ``InputError`` for a zero or degenerate cell."""
    cell = np.asarray(atoms.cell, dtype=np.float64).reshape(3, 3)
    zero = [i + 1 for i in range(3) if np.linalg.norm(cell[i]) < 1e-8]
    hint = (
        "jsiesta's real-space mesh and Poisson solver are periodic along all three lattice vectors, so an isolated "
        "molecule needs a box: e.g. atoms.center(vacuum=4.0) (vacuum in Angstrom on each side; the orbitals of "
        "neighbouring images should not overlap)."
    )
    if zero:
        raise InputError(f"The Atoms object has no lattice vector {zero} (zero cell vector). {hint}")
    if abs(np.linalg.det(cell)) < 1e-6:
        raise InputError(f"The lattice vectors of the Atoms object are linearly dependent (zero volume). {hint}")
    return cell


def _pbc_of(atoms: Any) -> tuple[bool, bool, bool]:
    """``atoms.pbc`` as a tuple of three booleans (periodic when the object has no ``pbc``)."""
    flags = np.broadcast_to(np.asarray(getattr(atoms, "pbc", True), dtype=bool), (3,))
    return bool(flags[0]), bool(flags[1]), bool(flags[2])


def structure_from_ase(atoms: Any, labels: Sequence[str] | None = None) -> Structure:
    """Convert an ``ase.Atoms`` object into a jsiesta ``Structure``.

    Theory:
        Both programs give lattice vectors as rows to the user and Cartesian positions in Angstrom; jsiesta stores
        columns in Bohr internally (``make_structure`` converts). Initial magnetic moments are collinear scalars
        (along z) or non-collinear three-vectors in Bohr magnetons in both programs.

    Algorithm:
        Checks the cell (``InputError`` for a zero or degenerate cell vector, with the ``atoms.center(vacuum=...)``
        hint), then ``make_structure`` with ``atoms.cell``, the chemical symbols (or ``labels``),
        ``atoms.positions`` and ``atoms.get_initial_magnetic_moments()``. When ``labels`` is ``None`` and the atoms
        carry a per-atom array ``"jsiesta_labels"`` (written by ``atoms_from_structure`` for labels such as
        ``Fe_up``), those labels are used.

    Parameters:
        atoms: ASE ``Atoms`` (any object with ``cell``, ``positions``, ``get_chemical_symbols`` and
            ``get_initial_magnetic_moments`` works).
        labels: Species label of each atom (default the chemical symbols); a label is the element symbol,
            optionally followed by ``_`` and a suffix, and needs its own ``<label>.psml`` file.

    Returns:
        ``Structure`` with ``pbc`` from ``atoms.pbc``.

    Invariants:
        - ``pbc`` of the result is ``atoms.pbc`` (a non-periodic direction is a declared vacuum direction, see
          ``Structure``; the mesh stays periodic).
        - Raises ``InputError`` for a cell without volume, a label that does not start with the element symbol
          of its atom, or a wrong number of labels.

    SIESTA Mapping:
        ``LatticeVectors``, ``ChemicalSpeciesLabel`` and ``AtomicCoordinatesAndAtomicSpecies`` of an input file;
        ``DM.InitSpin`` for the moments.
    """
    cell = _cell_rows_ang(atoms)
    symbols = list(atoms.get_chemical_symbols())
    if labels is None and "jsiesta_labels" in getattr(atoms, "arrays", {}):
        labels = [str(x) for x in atoms.arrays["jsiesta_labels"]]
    if labels is None:
        labels = symbols
    labels = [str(x) for x in labels]
    if len(labels) != len(symbols):
        raise InputError(f"{len(labels)} species labels for {len(symbols)} atoms.")
    for i, (lbl, sym) in enumerate(zip(labels, symbols, strict=True)):
        if lbl.split("_")[0] != sym:
            raise InputError(f"atom {i + 1}: the species label {lbl!r} does not belong to the element {sym!r}.")
    moments = np.asarray(atoms.get_initial_magnetic_moments(), dtype=np.float64)
    try:
        return make_structure(
            cell, labels, np.asarray(atoms.positions, dtype=np.float64),
            initial_moments=moments if np.any(moments) else None,
            pbc=_pbc_of(atoms),
        )
    except ValueError as exc:
        raise InputError(str(exc)) from None


def atoms_from_structure(structure: Structure, pbc: bool | tuple[bool, bool, bool] = True) -> Atoms:
    """Convert a jsiesta ``Structure`` into an ``ase.Atoms`` object.

    Theory:
        The inverse of ``structure_from_ase``: lattice vectors as rows and positions in Angstrom, initial moments
        as ASE initial magnetic moments.

    Algorithm:
        Unit conversion from Bohr; chemical symbols from the atomic numbers. Species labels that differ from the
        element symbol (``Fe_up``) are kept in the per-atom array ``"jsiesta_labels"``; moments are set as
        scalars when they all point along z, as three-vectors otherwise, and not at all when they are zero.

    Parameters:
        structure: jsiesta geometry.
        pbc: Periodicity written to the ``Atoms`` object (default periodic, which is what jsiesta computes).

    Returns:
        ``ase.Atoms``.

    Invariants:
        ``structure_from_ase(atoms_from_structure(s))`` reproduces the cell, positions, labels and moments of
        ``s`` to rounding.

    SIESTA Mapping:
        The geometry part of ``<SystemLabel>.XV`` / ``.STRUCT_OUT``.
    """
    cell_rows = np.asarray(structure.cell, dtype=np.float64).T * BOHR_TO_ANGSTROM
    pos = np.asarray(structure.positions, dtype=np.float64) * BOHR_TO_ANGSTROM
    symbols = [chemical_symbols[int(z)] for z in structure.atomic_numbers]
    atoms = Atoms(symbols=symbols, positions=pos, cell=cell_rows, pbc=pbc)
    labels = [structure.species_labels[i] for i in structure.species_indices]
    if labels != symbols:
        atoms.new_array("jsiesta_labels", np.array(labels, dtype=str))
    moments = np.asarray(structure.initial_moments, dtype=np.float64).reshape(-1, 3)
    if np.any(moments):
        if np.any(moments[:, :2]):
            atoms.set_initial_magnetic_moments(moments)
        else:
            atoms.set_initial_magnetic_moments(moments[:, 2])
    return atoms


def _ase_properties(results: Results, periodic: bool) -> dict[str, Any]:
    """ASE property dictionary of a jsiesta ``Results`` (stress only when ``periodic``, moments only with spin)."""
    props: dict[str, Any] = {
        "energy": results.energy_extrapolated_ev,
        "free_energy": results.free_energy_ev,
    }
    if results.forces_computed:
        props["forces"] = np.array(results.forces_ev_ang, dtype=np.float64)
        if periodic:
            props["stress"] = full_3x3_to_voigt_6_stress(results.stress_ev_ang3)
    dip = results.dipole
    if dip is not None and dip.defined:
        props["dipole"] = np.array(results.dipole_e_ang, dtype=np.float64)
    nspin = results.config.nspin
    if nspin == 2:
        props["magmom"] = float(results.spin_moment[2])
        props["magmoms"] = np.array(results.atomic_spin_moments[:, 2], dtype=np.float64)
    elif nspin in (4, 8):
        props["magmom"] = np.array(results.spin_moment, dtype=np.float64)
        props["magmoms"] = np.array(results.atomic_spin_moments, dtype=np.float64)
    return props


def results_to_atoms(results: Results, pbc: bool | tuple[bool, bool, bool] = True) -> Atoms:
    """``ase.Atoms`` of a jsiesta run, with a ``SinglePointCalculator`` holding its energies, forces and stress.

    Theory:
        A finished single point exported to ASE: ``atoms.get_potential_energy()`` is the energy extrapolated to
        zero smearing (``Results.energy_extrapolated_ev``), ``get_potential_energy(force_consistent=True)`` the free
        energy, ``get_forces()`` and ``get_stress()`` are
        jsiesta's forces and stress in ASE's units and sign, and the moments are the Mulliken spin moments. Any
        ASE writer (extxyz, CIF, POSCAR, trajectories) can then store the result.

    Algorithm:
        ``atoms_from_structure`` plus the property dictionary of the calculator (``JSiesta``).

    Parameters:
        results: Outcome of ``Calculation.run``.
        pbc: Periodicity of the returned atoms; the stress is attached only when all three are periodic.

    Returns:
        ``ase.Atoms`` with ``atoms.calc`` a ``SinglePointCalculator``.

    Invariants:
        Properties of a spin-polarised run include ``magmom`` and ``magmoms`` (scalars along z for ``nspin`` 2,
        vectors for ``nspin`` 4 and 8); a run that did not converge is exported as it is (check
        ``results.converged``).

    SIESTA Mapping:
        The final energies, ``<SystemLabel>.FA`` and the stress tensor of a SIESTA output.
    """
    atoms = atoms_from_structure(results.structure, pbc=pbc)
    atoms.calc = SinglePointCalculator(atoms, **_ase_properties(results, bool(np.all(atoms.pbc))))
    return atoms


def _edge_keys(pattern: SparsePattern, half: int) -> np.ndarray:
    """Integer key ``(row orbital, column orbital, lattice shift)`` of every edge of a pattern."""
    n_orb = int(pattern.n_orb)
    src = np.asarray(pattern.src_orb, dtype=np.int64)
    dst = np.asarray(pattern.dst_unit_orb, dtype=np.int64)
    shifts = np.asarray(pattern.cell_shifts, dtype=np.int64)[np.asarray(pattern.edge_cell_idx, dtype=np.int64)]
    stride = 2 * half + 1
    t_code = ((shifts[:, 0] + half) * stride + (shifts[:, 1] + half)) * stride + (shifts[:, 2] + half)
    return (src * n_orb + dst) * stride**3 + t_code


def _max_shift(pattern: SparsePattern) -> int:
    """Largest absolute lattice shift of the edges of a pattern."""
    shifts = np.asarray(pattern.cell_shifts, dtype=np.int64)[np.asarray(pattern.edge_cell_idx, dtype=np.int64)]
    return int(np.max(np.abs(shifts))) if shifts.size else 0


def _map_density_matrix(dm: Any, old: SparsePattern, new: SparsePattern) -> tuple[np.ndarray, float] | None:
    """Matrix on ``old`` moved onto the edges of ``new`` (zero where no partner) and the matched fraction; None if the orbitals differ."""
    if int(old.n_orb) != int(new.n_orb):
        return None
    half = 1 + max(_max_shift(old), _max_shift(new))
    k_old = _edge_keys(old, half)
    k_new = _edge_keys(new, half)
    order = np.argsort(k_old, kind="stable")
    k_sorted = k_old[order]
    pos = np.clip(np.searchsorted(k_sorted, k_new), 0, max(len(k_sorted) - 1, 0))
    matched = k_sorted[pos] == k_new if len(k_sorted) else np.zeros(len(k_new), dtype=bool)
    values = np.asarray(dm)
    out = np.zeros((values.shape[0], len(k_new)), dtype=values.dtype)
    out[:, matched] = values[:, order[pos[matched]]]
    return out, float(np.count_nonzero(matched)) / max(len(k_new), 1)


def _check_kpts(kpts: Any) -> tuple[int, int, int] | None:
    """ASE-style ``kpts`` as a Monkhorst-Pack division triple; ``InputError`` for the forms that are not implemented."""
    if kpts is None:
        return None
    if isinstance(kpts, dict):
        raise InputError(
            f"kpts={kpts!r}: the dictionary form of ASE (size / density / gamma) is not implemented by JSiesta; give "
            "the divisions as a tuple, kpts=(n1, n2, n3), and k_shift=(0.5, 0.5, 0.5) for a shifted grid."
        )
    if isinstance(kpts, (int, float, np.number)):
        raise InputError(
            f"kpts={kpts!r}: a k-point density or a single number is not implemented by JSiesta; give the divisions "
            "as a tuple, kpts=(n1, n2, n3)."
        )
    arr = np.asarray(kpts)
    if arr.shape != (3,) or not np.all(np.equal(np.mod(arr, 1), 0)) or np.any(arr < 1):
        raise InputError(
            f"kpts={kpts!r}: JSiesta takes Monkhorst-Pack divisions, three positive integers (n1, n2, n3); explicit "
            "lists of k-points are not implemented."
        )
    return (int(arr[0]), int(arr[1]), int(arr[2]))


def _check_log(log: Any) -> None:
    """``InputError`` unless ``log`` is None, a path or a callable."""
    if log is None or callable(log) or isinstance(log, (str, os.PathLike)):
        return
    raise InputError(f"log={log!r}: give None, a file name (appended to) or a callable receiving each line.")


class JSiesta(Calculator):
    r"""ASE calculator running jsiesta single points: energy, free energy, forces, stress and spin moments.

    Theory:
        ASE's drivers (optimisers, cell filters, equation of state, NEB, vibrations) need the energy and its
        derivatives for a sequence of geometries. jsiesta's forces and stress are derivatives of the free energy
        ``F = E - sigma S`` (generalised entropy of the occupation function), so ``free_energy``
        (``get_potential_energy(force_consistent=True)``, what ASE's optimisers use when available) is ``F``.
        ``energy`` is the energy extrapolated to zero smearing width ``E_0`` (``Results.energy_extrapolated_ev``),
        which is what ``ase.Atoms.get_potential_energy`` documents for ``energy`` ("extrapolated to zero Kelvin");
        it is not a derivative-consistent energy (use ``free_energy`` with forces). SIESTA's ``Etot`` is
        ``Results.energy_ev``. The stress
        is :math:`(1/V)\,\partial F/\partial\varepsilon` in eV/Ang^3, negative under compression, in Voigt order
        ``xx yy zz yz xz xy``; it is given only when ``atoms.pbc`` is true along all three directions.

    Algorithm:
        The keywords are validated when the calculator is made or changed (``set``), with the did-you-mean errors
        of ``Calculation.from_structure``. ``calculate`` converts the atoms (``structure_from_ase``), builds the
        ``Calculation`` once (``from_structure``: pseudopotentials read and basis generated once) and then
        reuses it through ``with_structure`` for as long as the species and the keywords do not change. With
        ``warm_start`` the converged density matrix of the previous geometry is moved onto the new sparse
        pattern (elements matched by orbital pair and lattice shift) and passed as ``initial_dm``; this is
        skipped when the atoms or their order changed, when the initial moments changed, and with
        ``use_symmetry=True`` (the symmetry-closed pattern is only built inside ``run``). SCF non-convergence
        raises ``SCFError``, a numerical breakdown ``CalculationFailed``. A request for energies (and moments)
        only runs without forces and stress (``Calculation.run(compute_forces_stress=False)``); any request
        that includes ``forces`` or ``stress`` computes all of them. When forces or stress are asked for later
        for the same atoms, they are evaluated from the stored converged state
        (``Results.with_forces_and_stress``) without a new SCF.

    Parameters:
        label: Name of the run (``Calculation.label``, prefix of the files of ``write_files``).
        directory: Directory of the log file and of the output files (created when needed).
        atoms: Optional ``Atoms`` to attach the calculator to.
        log: ``None`` (silent), a file name (relative to ``directory``; the report of every single point is
            appended to it) or a callable receiving each line of the report (e.g. ``print``).
        warm_start: Start each SCF from the density matrix of the previous geometry (default true).
        write_files: Write the SIESTA-format files of every single point (``<label>.FA``, ``.EIG``, ``.json``,
            ``.XV``, ``.DM``) into ``directory``, overwriting those of the previous step.
        **kwargs: ``pseudo_dir`` (directory of the ``<Element>.psml`` files, default the current directory),
            ``basis``, ``energy_shift_ry``, ``split_norm``, ``split_norm_h``, ``mesh_shape``, ``k_shift``,
            ``kpts`` (Monkhorst-Pack divisions ``(n1, n2, n3)``, alias ``k_grid``; Gamma-centred unless
            ``k_shift`` says otherwise), ``charge`` (total charge in units of e, SIESTA's ``NetCharge``; alias
            ``net_charge``), and every field of ``SCFConfig`` (``xc_functional``, ``mesh_cutoff_ry``, ``nspin``,
            ``electronic_temperature_k``, tolerances...), with the defaults of ``USER_DEFAULTS``. Grid-cell
            sampling against the egg-box effect is ``grid_cell_sampling`` (displacements in units of the mesh cell
            vectors, e.g. ``[(0.5, 0.5, 0.5)]``); it is averaged inside the SCF, so the forces given to the drivers
            stay derivatives of ``free_energy`` unless ``grid_cell_sampling_scf=False``.

    Invariants:
        - An unknown keyword raises ``InputError`` (with a suggestion) at construction or in ``set``; the
          dictionary and density forms of ``kpts`` raise ``InputError``.
        - Unchanged atoms are not recomputed; a change of keyword in ``set`` discards the results and the
          reusable state (basis and density matrix).
        - ``steps`` has one record per single point: ``n_iterations``, ``warm_start`` (bool), ``matched``
          (fraction of the edges of the new pattern found in the old one) and ``time_s``.
        - ``jsiesta_results`` is the ``Results`` of the last single point (eigenvalues, band structures,
          ``to_dict``, ``write_outputs``).
        - ``steps`` records ``forces`` (whether the single point computed them); a later forces request for the
          same atoms adds a record with ``n_iterations`` 0 and ``forces_only`` true.

    SIESTA Mapping:
        Replaces ``MD.TypeOfRun`` (CG, Broyden, FIRE), ``MD.VariableCell`` and ``MD.TypeOfRun FC`` by ASE's
        drivers; the single point is ``siesta_forces``, the density-matrix reuse SIESTA's between geometry steps.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress", "magmom", "magmoms", "dipole"]
    default_parameters: dict[str, Any] = {"pseudo_dir": "."}

    def __init__(
        self,
        *,
        label: str | None = "jsiesta",
        directory: str | os.PathLike[str] = ".",
        atoms: Atoms | None = None,
        log: str | os.PathLike[str] | Callable[[str], None] | None = None,
        warm_start: bool = True,
        write_files: bool = False,
        **kwargs: Any,
    ) -> None:
        self.log: Any = None
        self.warm_start = True
        self.write_files = False
        self.steps: list[dict[str, Any]] = []
        self._calculation: Calculation | None = None
        self._previous: Results | None = None
        self._last: Results | None = None
        super().__init__(
            label=label, directory=directory, atoms=atoms, log=log, warm_start=warm_start, write_files=write_files,
            **kwargs,
        )

    def set(self, **kwargs: Any) -> dict[str, Any]:
        """Change keywords; a change of a physical keyword discards results, basis and density matrix.

        Theory:
            A calculator is defined by its keywords; results obtained with other keywords are not results of this
            calculator, and the basis generated for other basis options is not its basis.

        Algorithm:
            ``log``, ``warm_start`` and ``write_files`` are run-time options and are set directly. The other
            keywords are checked by name (``InputError`` with a suggestion), ``kpts`` / ``k_grid`` and ``charge``
            / ``net_charge`` are normalised to ``kpts`` and ``charge``, and the ``SCFConfig`` fields are
            validated by building a configuration. ``Calculator.set`` then stores them; when anything changed the
            results and the reusable state are dropped.

        Parameters:
            **kwargs: Keywords of the constructor.

        Returns:
            The physical keywords that changed (``Calculator.set``).

        Invariants:
            ``self.parameters`` holds only plain values (strings, numbers, tuples), never the log callable.

        SIESTA Mapping:
            Editing the input file between runs.
        """
        if "log" in kwargs:
            _check_log(kwargs["log"])
            self.log = kwargs.pop("log")
        if "warm_start" in kwargs:
            self.warm_start = bool(kwargs.pop("warm_start"))
        if "write_files" in kwargs:
            self.write_files = bool(kwargs.pop("write_files"))
        for name, hint in (
            ("initial_moments", "use atoms.set_initial_magnetic_moments(...)"),
            ("config", "give the SCFConfig fields as keywords"),
            ("restart", "JSiesta has no restart files of its own; it reuses the density matrix within a session"),
        ):
            if name in kwargs:
                raise InputError(f"JSiesta: the keyword {name!r} is not accepted; {hint}.")
        _check_setting_names(kwargs, _KEYWORDS, "JSiesta")
        if "k_grid" in kwargs:
            if "kpts" in kwargs:
                raise InputError("JSiesta: give kpts or k_grid, not both.")
            kwargs["kpts"] = kwargs.pop("k_grid")
        if "kpts" in kwargs:
            kwargs["kpts"] = _check_kpts(kwargs["kpts"])
        if "net_charge" in kwargs:
            if "charge" in kwargs:
                raise InputError("JSiesta: give charge or net_charge, not both.")
            kwargs["charge"] = kwargs.pop("net_charge")
        if "pseudo_dir" in kwargs:
            kwargs["pseudo_dir"] = str(kwargs["pseudo_dir"])
        for key in ("mesh_shape", "k_shift"):
            if kwargs.get(key) is not None:
                kwargs[key] = tuple(kwargs[key])
        if kwargs.get("grid_cell_sampling") is not None:
            # plain nested tuples, so that a list of lists and the same tuples compare equal in Calculator.set
            try:
                kwargs["grid_cell_sampling"] = tuple(tuple(float(x) for x in p) for p in kwargs["grid_cell_sampling"])
            except (TypeError, ValueError):
                raise InputError(
                    "JSiesta: grid_cell_sampling must be a sequence of (f1, f2, f3) fractions of the mesh cell vectors "
                    "(jax_siesta.grid.mesh.grid_cell_sampling_list((2, 2, 2)) gives SIESTA's [2 2 2])."
                ) from None
        merged = {**(self.parameters or {}), **kwargs}
        _make_config(None, _apply_aliases(self._scf_settings(merged)))
        changed: dict[str, Any] = super().set(**kwargs)
        if changed:
            self.reset()
            self._calculation = None
            self._previous = None
        return changed

    @staticmethod
    def _scf_settings(parameters: dict[str, Any]) -> dict[str, Any]:
        """The ``SCFConfig`` keywords of a parameter dictionary (``charge`` as ``net_charge``)."""
        out = {k: v for k, v in parameters.items() if k not in _KEYWORDS}
        if parameters.get("charge") is not None:
            out["net_charge"] = float(parameters["charge"])
        return out

    def todict(self, skip_default: bool = True) -> dict[str, Any]:
        """Keywords as plain values, for ASE's trajectory and database files.

        Theory:
            ASE stores the parameters of a calculator next to its results; they must be serialisable.

        Algorithm:
            ``Calculator.todict``, with values that are not numbers, strings, sequences or dictionaries of these
            (a ``SpeciesBasisSpec``) replaced by their ``repr``.

        Parameters:
            skip_default: Leave out keywords equal to their default.

        Returns:
            Dictionary of keywords.

        Invariants:
            The run-time options (``log``, ``warm_start``, ``write_files``) are not included.

        SIESTA Mapping:
            None.
        """
        def plain(value: Any) -> Any:
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            if isinstance(value, (tuple, list)):
                return [plain(v) for v in value]
            if isinstance(value, dict):
                return {str(k): plain(v) for k, v in value.items()}
            return repr(value)

        return {k: plain(v) for k, v in super().todict(skip_default=skip_default).items()}

    @property
    def jsiesta_results(self) -> Results | None:
        """``Results`` of the last single point (``None`` before the first)."""
        return self._last

    def _calculation_for(self, structure: Structure) -> Calculation:
        """The ``Calculation`` of ``structure``: the stored one with a new geometry when its species cover it."""
        label = self.prefix or "jsiesta"
        calc = self._calculation
        if calc is None or not set(structure.species_labels) <= set(calc.species):
            params = dict(self.parameters)
            calc = Calculation.from_structure(
                structure, params.get("pseudo_dir", "."), k_grid=params.get("kpts"), label=label,
                **{k: params[k] for k in _STRUCTURE_KEYWORDS if k != "pseudo_dir" and params.get(k) is not None},
                **self._scf_settings(params),
            )
            self._calculation = calc
            self._previous = None
            return calc
        if calc.label != label:
            calc = calc.with_config(label=label)
            self._calculation = calc
        return calc.with_structure(structure)

    def _log_function(self, stack: contextlib.ExitStack) -> Callable[[str], None] | None:
        """The ``log`` of ``Calculation.run``: the callable, or a writer appending to the log file (closed by ``stack``)."""
        if self.log is None or callable(self.log):
            return self.log
        path = Path(self.log)
        if not path.is_absolute():
            path = Path(self.directory) / path
        handle = stack.enter_context(path.open("a", encoding="utf-8"))
        return lambda line: print(line, file=handle)

    def _initial_dm(self, calc: Calculation, system_changes: Sequence[str]) -> tuple[Any, float]:
        """Density matrix of the previous geometry on the pattern ``calc.run`` will build, or ``(None, 0)``."""
        prev = self._previous
        st = calc.structure
        if (
            not self.warm_start
            or prev is None
            or calc.config.use_symmetry
            or "initial_magmoms" in system_changes
            or prev.config.nspin != calc.config.nspin
            or prev.structure.species_indices != st.species_indices
            or prev.structure.species_labels != st.species_labels
        ):
            return None, 0.0
        # The same two calls as Calculation.run without symmetry, so that the pattern is the one of the run.
        basis = PSMLBasisLoader().build_basis(st, calc.species, include_soc_projectors=(calc.config.nspin == 8))
        pattern = build_sparse_pattern(st, basis, orbital_range_scale=calc.config.hfx_pattern_scale)
        mapped = _map_density_matrix(prev.scf_state.dm_out, prev.pattern, pattern)
        if mapped is None:
            return None, 0.0
        return mapped

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Sequence[str] = tuple(all_changes),
    ) -> None:
        """Run a jsiesta single point for ``atoms`` and store energy, free energy, forces, stress and moments.

        Theory:
            One self-consistent calculation at fixed geometry; see the class description for the energy and
            stress conventions.

        Algorithm:
            ``Calculator.calculate`` (copies the atoms, creates ``directory``), checks (no per-atom initial
            charges; stress only for a cell periodic in three directions), ``structure_from_ase``, the reusable
            ``Calculation``, the warm-start density matrix, ``Calculation.run(must_converge=True)`` with the
            log (``compute_forces_stress`` false when only energies and moments are requested), and the
            conversion of ``Results`` to ASE's units and Voigt order. A request for forces or stress with no
            system change after an energy-only single point calls ``Results.with_forces_and_stress`` instead.

        Parameters:
            atoms: Atoms to compute (default the stored copy).
            properties: Requested properties; forces and stress are computed together when either is requested,
                and skipped when only ``energy``, ``free_energy``, ``magmom``, ``magmoms`` or ``dipole`` are.
            system_changes: What changed since the last calculation (ASE's ``check_state``).

        Invariants:
            - Raises ``SCFError`` (with the jsiesta ``SCFConvergenceError`` as ``__cause__``, whose ``results``
              holds the partial results) when the SCF does not converge, ``CalculationFailed`` for a numerical
              breakdown, ``InputError`` for an input jsiesta cannot run, ``PropertyNotImplementedError`` when the
              stress is requested for atoms that are not periodic in three directions.
            - ``magmom`` / ``magmoms`` are present only for spin-polarised runs.

        SIESTA Mapping:
            ``siesta_forces`` for one geometry.
        """
        properties = list(properties) if properties is not None else ["energy"]
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        assert atoms is not None
        periodic = bool(np.all(atoms.pbc))
        if "stress" in properties and not periodic:
            raise PropertyNotImplementedError(
                f"stress: the atoms have pbc={atoms.pbc.tolist()}; the stress of a cell with vacuum is not a "
                "property of the system, so JSiesta gives it only for pbc=True along all three directions."
            )
        if np.any(atoms.get_initial_charges()):
            raise InputError(
                "JSiesta cannot start from per-atom initial charges; give the total charge with charge=... (SIESTA's "
                "NetCharge) and leave atoms.set_initial_charges() at zero."
            )
        structure = structure_from_ase(atoms)
        moments = np.asarray(structure.initial_moments)
        nspin = int(self._scf_settings(dict(self.parameters)).get("nspin", 1))
        if nspin == 1 and np.any(moments):
            _warnings.warn(
                "JSiesta: the atoms have initial magnetic moments but nspin=1: they are ignored (give nspin=2 for a "
                "collinear spin-polarised run, 4 for a non-collinear one).",
                JSiestaWarning, stacklevel=2,
            )
        if nspin == 2 and np.any(moments[:, :2]):
            raise InputError(
                "JSiesta: non-collinear initial moments (x or y components) need nspin=4 or 8; for nspin=2 give one "
                "number per atom (the moment along z)."
            )
        want_forces = not set(properties) <= {"energy", "free_energy", "magmom", "magmoms", "dipole"}
        last = self._last
        if want_forces and not system_changes and last is not None and not last.forces_computed:
            # Same atoms, energy-only results: add forces and stress at the converged state, no new SCF.
            t0 = time.perf_counter()
            res = last.with_forces_and_stress()
            self.steps.append({
                "n_iterations": 0, "warm_start": False, "matched": 0.0, "time_s": time.perf_counter() - t0,
                "converged": True, "forces": True, "forces_only": True,
            })
            self._previous = res
            self._last = res
            self.results = _ase_properties(res, periodic)
            if self.write_files:
                from jax_siesta.app.outputs import write_outputs

                write_outputs(res, self.directory)
            return
        calc = self._calculation_for(structure)
        initial_dm, matched = self._initial_dm(calc, system_changes)
        t0 = time.perf_counter()
        with contextlib.ExitStack() as stack:
            try:
                res = calc.run(
                    log=self._log_function(stack), initial_dm=initial_dm, must_converge=True,
                    compute_forces_stress=want_forces,
                )
            except SCFConvergenceError as exc:
                self.steps.append({
                    "n_iterations": exc.results.n_iterations if exc.results is not None else 0,
                    "warm_start": initial_dm is not None, "matched": matched, "time_s": time.perf_counter() - t0,
                    "converged": False,
                })
                raise SCFError(f"jsiesta: {exc}") from exc
            except NumericalBreakdownError as exc:
                raise CalculationFailed(f"jsiesta: {exc}") from exc
        self.steps.append({
            "n_iterations": res.n_iterations, "warm_start": initial_dm is not None, "matched": matched,
            "time_s": time.perf_counter() - t0, "converged": True, "forces": want_forces,
        })
        self._previous = res
        self._last = res
        self.results = _ase_properties(res, periodic)
        if self.write_files:
            from jax_siesta.app.outputs import write_outputs

            write_outputs(res, self.directory)


__all__ = ["JSiesta", "atoms_from_structure", "results_to_atoms", "structure_from_ase"]
