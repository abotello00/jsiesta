"""ASE interface (``jax_siesta.interop.ase``): the ``JSiesta`` calculator and the structure conversions.

What is checked, and against what. Against jsiesta itself: the calculator gives the numbers of
``Calculation.run`` in ASE's units and Voigt order, the round trips Atoms -> Structure -> Atoms and Results ->
extxyz -> Atoms, the caching protocol and the error translation. Against finite differences (ASE's own
``ase.calculators.fd`` routines): the forces and the stress, which pins the sign and the definition of the stress
against ASE's (``(1/V) dF/d strain``). Against a one-dimensional scan: the bond length of a BFGS relaxation. No
external code is involved, so the feature is "self-consistent", not "validated".
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402
from ase.calculators.calculator import (  # noqa: E402
    CalculationFailed,
    PropertyNotImplementedError,
    SCFError,
)
from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress  # noqa: E402
import ase.io  # noqa: E402
from ase.optimize import BFGS  # noqa: E402

import jax_siesta as js  # noqa: E402
from jax_siesta.core.types import ANGSTROM_TO_BOHR  # noqa: E402
from jax_siesta.interop.ase import (  # noqa: E402
    JSiesta,
    _map_density_matrix,
    atoms_from_structure,
    structure_from_ase,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
# H2 in a 5 Ang box: SZ, PBE, 200 Ry (the settings of test_app_interface's force test: 1.1e-5 eV/Ang from the FD).
H2_SETTINGS = {"pseudo_dir": PSEUDOS, "basis": "SZ", "xc_functional": "PBE", "mesh_cutoff_ry": 200.0}
# Si, 2 atoms, SZ, PBE, 60 Ry, 2x2x2 (test_app_interface's si_run); the mesh is fixed so that a strained cell keeps
# its 16^3 points and the stress is the derivative of one discrete energy.
SI_SETTINGS = {
    "pseudo_dir": PSEUDOS, "basis": "SZ", "xc_functional": "PBE", "mesh_cutoff_ry": 60.0, "kpts": (2, 2, 2),
    "mesh_shape": (16, 16, 16),
}


def h2(d: float = 0.80) -> Atoms:
    """H2 along x in a periodic 5 Ang box (the H orbitals, 2.8 Ang, reach across it: pbc=False would be refused)."""
    return Atoms("H2", positions=[[2.0, 2.5, 2.5], [2.0 + d, 2.5, 2.5]], cell=np.eye(3) * 5.0, pbc=True)


def si() -> Atoms:
    """Diamond Si at 5.47 Ang with the second atom off its site: forces, and off-diagonal stress, are non-zero."""
    atoms = bulk("Si", "diamond", a=5.47)
    atoms.set_scaled_positions([[0.0, 0.0, 0.0], [0.25, 0.25, 0.26]])
    return atoms


@pytest.fixture(scope="module")
def si_pair() -> tuple[Atoms, JSiesta, js.Results]:
    """Si computed by the calculator and by ``Calculation.from_ase(...).run()`` with the same settings."""
    atoms = si()
    atoms.calc = JSiesta(**SI_SETTINGS)
    atoms.get_forces()
    settings = {k: v for k, v in SI_SETTINGS.items() if k not in ("pseudo_dir", "kpts")}
    direct = js.Calculation.from_ase(si(), PSEUDOS, k_grid=(2, 2, 2), **settings).run()
    return atoms, atoms.calc, direct


def test_importing_jax_siesta_does_not_import_ase() -> None:
    """``import jax_siesta`` (and the interop package) must work without ASE: ASE is an optional extra."""
    code = "import sys, jax_siesta, jax_siesta.interop; assert 'ase' not in sys.modules, sorted(sys.modules)"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_atoms_structure_round_trip_labels_moments_and_cell_errors(tmp_path: Path) -> None:
    """Atoms -> Structure -> Atoms keeps cell (rows), positions, labels, moments; bad cells give the vacuum hint."""
    cell = np.array([[4.0, 0.1, 0.0], [0.3, 5.0, 0.2], [0.0, -0.4, 6.0]])
    atoms = Atoms("OH2", positions=[[0.1, 0.2, 0.3], [1.0, 0.5, 0.2], [-0.4, 0.9, 0.1]], cell=cell, pbc=True)
    atoms.set_initial_magnetic_moments([0.5, -0.25, 0.0])
    st = structure_from_ase(atoms)
    assert st.pbc == (True, True, True) and st.species_labels == ("O", "H") and st.species_indices == (0, 1, 1)
    atoms.pbc = (True, False, True)
    assert structure_from_ase(atoms).pbc == (True, False, True)  # passed through (a declared vacuum direction)
    atoms.pbc = True
    np.testing.assert_allclose(np.asarray(st.cell), cell.T * ANGSTROM_TO_BOHR, rtol=1e-14)  # columns, Bohr
    np.testing.assert_allclose(np.asarray(st.initial_moments)[:, 2], [0.5, -0.25, 0.0])
    back = atoms_from_structure(st)
    np.testing.assert_allclose(back.cell[:], cell, atol=1e-12)
    np.testing.assert_allclose(back.positions, atoms.positions, atol=1e-12)
    np.testing.assert_allclose(back.get_initial_magnetic_moments(), [0.5, -0.25, 0.0], atol=1e-14)
    assert back.get_chemical_symbols() == ["O", "H", "H"] and "jsiesta_labels" not in back.arrays

    # Non-collinear moments and species labels with a suffix survive, also through an ASE file.
    st2 = structure_from_ase(atoms, labels=["O", "H_a", "H"])
    st2 = js.make_structure(
        np.asarray(st2.cell).T, ["O", "H_a", "H"], np.asarray(st2.positions), units="Bohr",
        initial_moments=[[0.0, 0.0, 1.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    back2 = atoms_from_structure(st2)
    ase.io.write(tmp_path / "x.extxyz", back2)
    again = structure_from_ase(ase.io.read(tmp_path / "x.extxyz"))
    assert again.species_labels == ("O", "H_a", "H") and again.species_indices == (0, 1, 2)
    np.testing.assert_allclose(np.asarray(again.initial_moments), np.asarray(st2.initial_moments), atol=1e-12)
    np.testing.assert_allclose(np.asarray(again.positions), np.asarray(st2.positions), atol=1e-9)

    with pytest.raises(js.InputError, match=r"center\(vacuum"):
        structure_from_ase(Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))  # ASE's default: no cell
    with pytest.raises(js.InputError, match="does not belong"):
        structure_from_ase(atoms, labels=["O", "C", "H"])


def test_keywords_are_validated_before_any_calculation() -> None:
    """Unknown keywords (with a suggestion), unsupported kpts forms and bad values raise at construction."""
    with pytest.raises(js.InputError, match="did you mean 'mesh_cutoff_ry'"):
        JSiesta(pseudo_dir=PSEUDOS, mesh_cutof_ry=100.0)
    with pytest.raises(js.InputError, match="dictionary form"):
        JSiesta(kpts={"size": (2, 2, 2), "gamma": True})
    with pytest.raises(js.InputError, match="density"):
        JSiesta(kpts=3.5)
    with pytest.raises(js.InputError, match="three positive integers"):
        JSiesta(kpts=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    with pytest.raises(js.InputError, match="not both"):
        JSiesta(kpts=(2, 2, 2), k_grid=(2, 2, 2))
    with pytest.raises(js.InputError, match="initial_magnetic_moments"):
        JSiesta(initial_moments=[1.0])
    with pytest.raises(js.InputError):
        JSiesta(nspin=3)
    with pytest.raises(js.InputError, match="log="):
        JSiesta(log=42)
    calc = JSiesta(pseudo_dir=PSEUDOS, k_grid=[2, 2, 1], net_charge=1.0, electronic_temperature_k=100.0)
    assert calc.parameters["kpts"] == (2, 2, 1) and calc.parameters["charge"] == 1.0
    assert calc.todict()["pseudo_dir"] == str(PSEUDOS)
    assert calc.set(electronic_temperature_k=100.0) == {}  # unchanged keyword: results would be kept


def test_calculator_reproduces_calculation_run_in_ase_units_and_voigt_order(si_pair, record_residuals) -> None:
    """Energy, free energy, forces and stress equal those of ``Calculation.run`` (Voigt xx yy zz yz xz xy).

    ``energy`` is the energy extrapolated to zero smearing, ``(E + F)/2`` for these Fermi-Dirac occupations (ASE's
    documented meaning of ``get_potential_energy()``); ``free_energy`` is ``F``."""
    atoms, calc, direct = si_pair
    s = direct.stress_ev_ang3
    voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    diffs = {
        "energy_ev": abs(atoms.get_potential_energy() - direct.energy_extrapolated_ev),
        "free_energy_ev": abs(atoms.get_potential_energy(force_consistent=True) - direct.free_energy_ev),
        "forces_ev_ang": float(np.max(np.abs(atoms.get_forces() - direct.forces_ev_ang))),
        "stress_ev_ang3": float(np.max(np.abs(atoms.get_stress() - voigt))),
    }
    record_residuals(diffs, dict.fromkeys(diffs, 1e-8))
    # Same inputs, same code path, no warm start for the first geometry: equal to rounding.
    assert max(diffs.values()) < 1e-8, diffs
    assert direct.energy_extrapolated_ev == pytest.approx(0.5 * (direct.energy_ev + direct.free_energy_ev), abs=1e-12)
    np.testing.assert_allclose(atoms.get_stress(voigt=False), s, atol=1e-8)
    assert abs(s[0, 1]) > 1e-4 and np.max(np.abs(direct.forces_ev_ang)) > 0.1  # non-trivial values
    assert "magmom" not in calc.results  # nspin 1
    # The warm-start map is the identity between a pattern and itself.
    dm = np.asarray(direct.scf_state.dm_out)
    mapped, fraction = _map_density_matrix(dm, direct.pattern, direct.pattern)  # type: ignore[misc]
    assert fraction == 1.0 and np.array_equal(mapped, dm)


def test_unchanged_atoms_are_not_recomputed_and_pbc_controls_the_stress(si_pair) -> None:
    """ASE's ``check_state`` protocol: no new single point for the same atoms; stress only for pbc in 3D.

    ``atoms.pbc`` reaches the structure: bulk Si declared non-periodic along a3 has bonds across that boundary, so
    the run is refused (``InputError`` naming the pair); the stress is refused before any calculation."""
    atoms, calc, _ = si_pair
    n = len(calc.steps)
    atoms.get_potential_energy()
    atoms.get_stress()
    calc.get_forces(atoms.copy())  # an equal copy is the same system
    assert len(calc.steps) == n
    slab = atoms.copy()
    slab.pbc = (True, True, False)
    slab.calc = calc
    with pytest.raises(js.InputError, match="pbc is False along a3"):
        slab.get_potential_energy()  # pbc changed: a new single point, refused
    assert len(calc.steps) == n
    with pytest.raises(PropertyNotImplementedError, match="pbc"):
        slab.get_stress()


def test_energy_only_requests_skip_forces_and_a_later_forces_request_needs_no_scf(si_pair) -> None:
    """get_potential_energy runs without forces and stress; get_forces for the same atoms then evaluates them
    at the stored converged state (no SCF iteration) and equals the full single point."""
    _, _, direct = si_pair
    atoms = si()
    atoms.calc = JSiesta(**SI_SETTINGS)
    assert atoms.get_potential_energy() == pytest.approx(direct.energy_extrapolated_ev, abs=1e-8)
    calc = atoms.calc
    assert calc.steps[-1]["forces"] is False and "forces" not in calc.results and "stress" not in calc.results
    assert not calc.jsiesta_results.forces_computed
    forces = atoms.get_forces()
    assert len(calc.steps) == 2 and calc.steps[-1]["forces_only"] and calc.steps[-1]["n_iterations"] == 0
    np.testing.assert_allclose(forces, direct.forces_ev_ang, atol=1e-6)
    s = direct.stress_ev_ang3
    np.testing.assert_allclose(atoms.get_stress(), [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]], atol=1e-7)
    assert len(calc.steps) == 2  # the stress came with the forces
    assert calc.jsiesta_results.forces_computed


def test_stress_sign_and_definition_against_ase_numerical_stress(si_pair, record_residuals) -> None:
    """Analytic stress = ASE's ``calculate_numerical_stress`` ((E(+e) - E(-e)) / 2eV of the free energy, scaled atoms).

    Strain 1e-3 in Voigt notation, mesh shape fixed (16^3), so the analytic stress is the derivative of the same
    discrete free energy: the residual is the SCF tolerance and the O(e^2) truncation, not the mesh. Measured
    1.7e-5 eV/Ang^3 (largest component). Tolerance 1e-4 eV/Ang^3 (0.016 GPa), against stresses of 0.1 eV/Ang^3; a
    sign error would give 0.2.
    """
    atoms, calc, _ = si_pair
    work = atoms.copy()
    work.calc = calc
    analytic = work.get_stress()
    numeric = calculate_numerical_stress(work, eps=1e-3, force_consistent=True)
    err = float(np.max(np.abs(analytic - numeric)))
    record_residuals({"stress_fd_ev_ang3": err}, {"stress_fd_ev_ang3": 1e-4})
    assert analytic[:3].sum() < 0  # compressed (SZ Si wants a larger cell): negative in ASE's convention
    assert np.all(np.sign(analytic[:3]) == np.sign(numeric[:3]))
    assert err < 1e-4, (analytic, numeric)


def test_forces_against_finite_differences_of_the_free_energy(record_residuals) -> None:
    """``get_forces`` = -dF/dx by ASE's central differences (5e-4 Ang), x and y of both atoms of H2 at 0.80 Ang.

    The central difference has a truncation error (h^2/6) d^3F/dx^3: measured 5.1e-4, 1.4e-4, 3.3e-5 and 8.0e-6
    eV/Ang for steps 4, 2, 1 and 0.5 mAng (it scales as h^2, so it is truncation, not SCF noise; with the SCF
    tolerances below the energy noise is ~1e-9 eV, 1e-6 eV/Ang in the difference). Tolerance 5e-5 eV/Ang.
    """
    atoms = h2(0.80)
    atoms.calc = JSiesta(**H2_SETTINGS, d_tol=1e-9, h_tol_ha=1e-9, e_tol_ha=1e-11)
    forces = atoms.get_forces()
    numeric = calculate_numerical_forces(atoms, eps=5e-4, icarts=[0, 1], force_consistent=True)
    err = float(np.max(np.abs(forces[:, :2] - numeric[:, :2])))
    record_residuals({"force_fd_ev_ang": err}, {"force_fd_ev_ang": 5e-5})
    assert abs(forces[1, 0]) > 0.5  # far from equilibrium: a real test of the value
    assert err < 5e-5, (forces, numeric)


def test_bfgs_relaxation_of_h2_reaches_the_minimum_of_a_scan(tmp_path: Path, record_residuals) -> None:
    """BFGS lowers the energy, ends below fmax, at the bond length of a parabola fitted to a 1D energy scan.

    Also: warm starts are used (and do not change the answer), the log file and a trajectory are written.
    """
    atoms = h2(0.80)
    calc = JSiesta(**H2_SETTINGS, directory=tmp_path, label="h2", log="relax.out", write_files=True)
    atoms.calc = calc
    e_start = atoms.get_potential_energy(force_consistent=True)
    opt = BFGS(atoms, logfile=None, trajectory=str(tmp_path / "h2.traj"))
    assert opt.run(fmax=0.01, steps=15)
    d_relaxed = atoms.get_distance(0, 1)
    f_end = atoms.get_potential_energy(force_consistent=True)
    assert f_end < e_start and np.max(np.abs(atoms.get_forces())) < 0.01
    # the first energy is energy-only; BFGS's first get_forces adds the forces without an SCF (forces_only)
    assert calc.steps[1].get("forces_only") and calc.steps[1]["n_iterations"] == 0
    scf_steps = [s for s in calc.steps if not s.get("forces_only")]
    assert all(s["warm_start"] and s["matched"] > 0.9 for s in scf_steps[1:])
    assert (tmp_path / "relax.out").read_text().count("SCF cycle converged after") == len(scf_steps)
    assert (tmp_path / "h2.json").is_file() and len(ase.io.read(tmp_path / "h2.traj", ":")) == opt.nsteps + 1

    # The warm start does not change the converged answer.
    cold = JSiesta(**H2_SETTINGS, warm_start=False)
    cold_atoms = atoms.copy()
    cold_atoms.calc = cold
    de = abs(cold_atoms.get_potential_energy(force_consistent=True) - f_end)
    df = float(np.max(np.abs(cold_atoms.get_forces() - atoms.get_forces())))

    scan = np.linspace(d_relaxed - 0.04, d_relaxed + 0.04, 5)
    energies = [h2_energy(cold, d) for d in scan]
    c2, c1, _ = np.polyfit(scan, energies, 2)
    d_scan = -c1 / (2.0 * c2)
    record_residuals(
        {"bond_vs_scan_ang": abs(d_relaxed - d_scan), "warm_vs_cold_ev": de, "warm_vs_cold_force": df},
        {"bond_vs_scan_ang": 3e-3, "warm_vs_cold_ev": 1e-4, "warm_vs_cold_force": 1e-3},
    )
    # fmax 0.01 eV/Ang with a bond stiffness of order 20 eV/Ang^2 leaves ~5e-4 Ang; the parabola through five
    # points +-0.04 Ang carries the cubic term of the potential (~1e-3 Ang). Tolerance 3e-3 Ang.
    assert abs(d_relaxed - d_scan) < 3e-3, (d_relaxed, d_scan)
    assert de < 1e-4 and df < 1e-3, (de, df)


def h2_energy(calc: JSiesta, d: float) -> float:
    """Free energy (eV) of H2 at bond length ``d`` with ``calc``."""
    atoms = h2(d)
    atoms.calc = calc
    return float(atoms.get_potential_energy(force_consistent=True))


def test_initial_moments_reach_the_scf_and_nspin1_ignores_them() -> None:
    """A spin-polarised H atom started at -1 Bohr magneton ends at -1 (the default seed would give +1).

    Changing the initial moment recomputes without a warm start (the old density matrix would keep -1).
    """
    atom = Atoms("H", positions=[[2.5, 2.5, 2.5]], cell=np.eye(3) * 5.0, pbc=True)
    atom.set_initial_magnetic_moments([-1.0])
    atom.calc = JSiesta(**H2_SETTINGS, nspin=2)
    assert atom.get_magnetic_moment() == pytest.approx(-1.0, abs=0.02)
    assert atom.get_magnetic_moments()[0] == pytest.approx(-1.0, abs=0.05)
    atom.set_initial_magnetic_moments([1.0])
    assert atom.get_magnetic_moment() == pytest.approx(1.0, abs=0.02)
    assert not atom.calc.steps[-1]["warm_start"]

    mol = h2(0.75)
    mol.set_initial_magnetic_moments([1.0, 1.0])
    mol.calc = JSiesta(**H2_SETTINGS)
    with pytest.warns(js.JSiestaWarning, match="nspin=1"):
        mol.get_potential_energy()
    with pytest.raises(PropertyNotImplementedError):
        mol.get_magnetic_moment()


def test_scf_non_convergence_raises_ase_scf_error() -> None:
    """``SCFConvergenceError`` becomes ASE's ``SCFError`` (a ``CalculationFailed``), with the partial results."""
    atoms = h2(0.80)
    lines: list[str] = []
    atoms.calc = JSiesta(**H2_SETTINGS, max_scf_iterations=1, log=lines.append)
    with pytest.raises(SCFError) as info:
        atoms.get_forces()
    assert isinstance(info.value, CalculationFailed)
    assert isinstance(info.value.__cause__, js.SCFConvergenceError) and not info.value.__cause__.results.converged
    assert atoms.calc.results == {} and not atoms.calc.steps[-1]["converged"]
    assert any("SCF did NOT converge" in line for line in lines)


def test_results_to_ase_and_ase_files(si_pair, tmp_path: Path) -> None:
    """``Results.to_ase`` carries the energies, forces and stress; extxyz written and read back keeps them."""
    _, _, direct = si_pair
    atoms = direct.to_ase()
    assert atoms.get_potential_energy() == pytest.approx(direct.energy_extrapolated_ev, abs=1e-10)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(direct.free_energy_ev, abs=1e-10)
    np.testing.assert_allclose(atoms.get_stress(voigt=False), direct.stress_ev_ang3, atol=1e-12)
    ase.io.write(tmp_path / "si.extxyz", atoms)
    back = ase.io.read(tmp_path / "si.extxyz")
    np.testing.assert_allclose(back.get_forces(), direct.forces_ev_ang, atol=1e-6)
    assert back.get_potential_energy() == pytest.approx(direct.energy_extrapolated_ev, abs=1e-6)
    # Any ASE reader gives a Calculation (here a CIF written and read by ASE).
    ase.io.write(tmp_path / "si.cif", si())
    calc = js.Calculation.from_ase(ase.io.read(tmp_path / "si.cif"), PSEUDOS, basis="SZ")
    # The CIF stores cell parameters, so ASE reads the cell back in its standard orientation: compare the metric.
    def metric(st: js.Structure) -> np.ndarray:
        cell = np.asarray(st.cell)
        return np.sort(np.linalg.eigvalsh(cell.T @ cell))

    np.testing.assert_allclose(metric(calc.structure), metric(direct.structure), rtol=1e-5)
    assert calc.structure.n_atoms == 2 and calc.structure.species_labels == ("Si",)
