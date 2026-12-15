"""Partial eigensolver of the SCF (``jax_siesta.scf.subset_solver``) against the full solve.

The partial solver computes the lowest states per k-point and spin channel with a LAPACK subset driver on the host.
Tested: the density and energy-density matrices, eigenvalues, Fermi level, band energy and entropy equal those of the
full compiled solve (an insulator at Gamma, k-meshes with real and complex Bloch matrices and folded k / -k pairs,
every occupation function on an electron-doped metallic cell, nspin 2 with a fixed moment, non-collinear spin, a
near-singular overlap); the guard raises the number of states when a state left out could hold charge, and the SCF
then gives the full-solve result; energies, forces and stress of whole runs agree; consumers of the spectrum (``.EIG``
eigenvalues, DOS) still get every state; the settings, the fdf keywords and the run output line; and the stored
eigenvectors shrink with the number of states (the memory the solver saves).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.app.basis import build_species
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.app.errors import InputError
from jax_siesta.core.types import KB_HARTREE_PER_KELVIN, SCFConfig
from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.io import parse_fdf
import jax_siesta.scf.driver as drv
import jax_siesta.scf.eigensolver as es
import jax_siesta.scf.subset_solver as ss
from jax_siesta.scf.occupations import signed_occupations
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent
PSEUDOS = ROOT.parent / "examples" / "pseudos"
A_SI_BOHR = 10.26


def _silicon(cells: int) -> Any:
    """Diamond Si: the primitive 2-atom cell (``cells == 0``) or the conventional 8-atom cell, atom 0 displaced."""
    if cells == 0:
        a = A_SI_BOHR / 2.0
        return make_structure(np.array([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]]), ["Si", "Si"],
                              [[0.0, 0.0, 0.0], [0.26, 0.25, 0.24]], fractional=True, units="Bohr")  # fmt: skip
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
    frac = np.concatenate([base, base + 0.25], axis=0)
    frac[0] += np.array([0.006, 0.002, -0.004])
    return make_structure(np.eye(3) * A_SI_BOHR, ["Si"] * 8, frac, fractional=True, units="Bohr")


@lru_cache(maxsize=None)
def _system(cells: int) -> tuple[Any, Any, Any, Any]:
    """Structure, DZP basis, pattern and two-centre matrices of ``_silicon(cells)`` (LDA)."""
    structure = _silicon(cells)
    species = build_species("Si", PSEUDOS / "Si.psml", basis="DZP", xc="LDA")[0]
    basis = PSMLBasisLoader().build_basis(structure, {"Si": species}, include_soc_projectors=False)
    pattern = build_sparse_pattern(structure, basis)
    config = SCFConfig(xc_functional="LDA", mesh_cutoff_ry=60.0)
    return structure, basis, pattern, TwoCenterEvaluator().evaluate(structure, basis, pattern, config)


def _hamiltonian(tc: Any, nspin: int) -> jax.Array:
    """``T + V_KB`` with a spin splitting (``nspin`` 2) or an off-diagonal spin field (``nspin`` 4) proportional to S."""
    h = drv.build_h0_sparse(tc, nspin)
    s = jnp.asarray(tc.overlap)
    if nspin == 2:
        h = h.at[1].add(0.01 * s)
    if nspin == 4:
        h = h.at[0].add(-0.004 * s).at[1].add(0.004 * s).at[2].add(0.003 * s).at[3].add(0.002 * s)
    return h


def _both(cells: int, k_grid: tuple[int, int, int], nspin: int, temp_ha: float, occupation: tuple[str, int] = ("fd", 0),
          n_electrons: float | None = None, spin_moment: float | None = None, time_reversal: bool = False,
          eigenstates: int | None = None) -> dict[str, Any]:  # fmt: skip
    """Full and partial solves of the same Hamiltonian; returns both states, D, E and the guard result."""
    _, basis, pattern, tc = _system(cells)
    kmesh = drv.build_monkhorst_pack_mesh(k_grid, time_reversal=time_reversal)
    n_el = float(basis.total_valence_electrons) if n_electrons is None else n_electrons
    h = _hamiltonian(tc, nspin)
    plan, real_k = es.bloch_assembly_plan(pattern, kmesh, nspin)
    m = pattern.n_orb * (2 if nspin == 4 else 1)
    k_batch = es.choose_k_batch_size(kmesh.n_k, pattern.n_edges, m, 2 if nspin == 2 else 1)
    signed = signed_occupations(*occupation)
    solver = es.GeneralizedEigenSolver()
    full = solver.eigen_states(h, tc.overlap, pattern, kmesh, n_el, temp_ha, nspin, k_batch_size=k_batch,
                               assembly_plan=plan, real_k=real_k, occupation=occupation,
                               spin_moment=spin_moment)  # fmt: skip
    dm_f, edm_f = solver.density_from_states(full, pattern, kmesh, nspin, real_k=real_k, assembly_plan=plan,
                                             signed=signed)  # fmt: skip
    choice = ss.choose_eigensolver("partial", eigenstates, n_el, nspin, m)
    factors = ss.host_overlap_factors(tc.overlap, pattern, kmesh, nspin, plan, real_k, k_batch)
    part = ss.host_eigen_states(h, factors, pattern, kmesh, n_el, temp_ha, nspin, plan, k_batch, choice.n_states,
                                occupation, spin_moment)  # fmt: skip
    chunk = es._chunk_count(kmesh.n_k, k_batch)[0]
    ok, x_min = ss.states_cover_occupations(part, temp_ha, occupation, es._chunked(kmesh.weights, chunk, zero_pad=True))
    dm_p, edm_p = solver.density_from_states(part, pattern, kmesh, nspin, real_k=real_k, assembly_plan=plan,
                                             signed=signed)  # fmt: skip
    return {"full": full, "part": part, "dm": (dm_f, dm_p), "edm": (edm_f, edm_p), "ok": ok, "x_min": x_min,
            "n_states": choice.n_states, "m": m, "factors": factors, "n_k": kmesh.n_k}  # fmt: skip


def _assert_same(r: dict[str, Any], tol: float = 1e-10) -> dict[str, float]:
    """Partial and full agree: eigenvalues of the computed states, Fermi level(s), band energy, entropy, D, E."""
    full, part, n = r["full"], r["part"], r["n_states"]

    def per_k(ev: Any) -> np.ndarray:  # (n_ch, n_k, bands) without the padding of the last chunk
        a = np.asarray(ev)
        return np.moveaxis(a, 1, 0).reshape(a.shape[1], -1, a.shape[-1])[:, : r["n_k"]]

    diffs = {
        "evals": float(np.max(np.abs(per_k(full.evals)[..., :n] - per_k(part.evals)))),
        "fermi": abs(float(full.fermi_ha) - float(part.fermi_ha)),
        "e_band": abs(float(full.e_band_ha) - float(part.e_band_ha)),
        "entropy": abs(float(full.entropy_ha) - float(part.entropy_ha)),
        "dm": float(np.max(np.abs(np.asarray(r["dm"][0]) - np.asarray(r["dm"][1])))),
        "edm": float(np.max(np.abs(np.asarray(r["edm"][0]) - np.asarray(r["edm"][1])))),
    }
    if full.fermi_spin_ha is not None and part.fermi_spin_ha is not None:
        diffs["fermi_spin"] = float(np.max(np.abs(np.asarray(full.fermi_spin_ha) - np.asarray(part.fermi_spin_ha))))
    assert r["ok"], f"guard failed: highest state {r['x_min']:.2f} widths above the Fermi level"
    assert all(v < tol for v in diffs.values()), diffs
    return diffs


# ---------------------------------------------------------------------------------------------------------------------
# solver level: the same Hamiltonian through both solvers
# ---------------------------------------------------------------------------------------------------------------------


def test_insulator_at_gamma_real_path() -> None:
    """Si8 DZP at Gamma (real arithmetic), 300 K: 32 of 104 states. Measured differences below 3e-14."""
    r = _both(1, (1, 1, 1), 1, 300.0 * KB_HARTREE_PER_KELVIN)
    assert r["n_states"] == 32 and r["m"] == 104
    assert np.asarray(r["part"].evecs).shape[-2:] == (104, 32)
    _assert_same(r)


@pytest.mark.parametrize(("k_grid", "time_reversal"), [((2, 2, 2), False), ((3, 3, 3), True), ((3, 3, 3), False)])
def test_k_meshes_real_complex_and_folded(k_grid: tuple[int, int, int], time_reversal: bool) -> None:
    """Si2 DZP (20 of 26 states): 2x2x2 (real Bloch matrices), 3x3x3 folded to 14 k-points and full (complex)."""
    _assert_same(_both(0, k_grid, 1, 0.005, time_reversal=time_reversal))


@pytest.mark.parametrize(("kind", "order"), [("fd", 0), ("mp", 0), ("mp", 1), ("mp", 2), ("cold", 0)])
def test_metal_with_each_occupation_function(kind: str, order: int) -> None:
    """Si8 at Gamma with 1.5 extra electrons (Fermi level in the conduction band), width 0.01 Ha: every function,
    including the signed Methfessel-Paxton weights, gives the full-solve D, E, Fermi level and entropy."""
    _, basis, _, _ = _system(1)
    r = _both(1, (1, 1, 1), 1, 0.01, (kind, order), n_electrons=float(basis.total_valence_electrons) + 1.5)
    _assert_same(r)
    assert abs(float(r["part"].entropy_ha)) > 1e-6  # partially occupied states exist


def test_spin_polarised_with_fixed_moment() -> None:
    """nspin 2 on Si2 3x3x3 (complex), a fixed moment of 0.6 and MP1: both Fermi levels and D of both channels."""
    _assert_same(_both(0, (3, 3, 3), 2, 0.01, ("mp", 1), spin_moment=0.6, time_reversal=True))


def test_non_collinear_spinor_problem() -> None:
    """nspin 4 on Si2 2x2x2 (complex 52 x 52 spinor matrices, 24 of 52 states) with an off-diagonal spin field."""
    r = _both(0, (2, 2, 2), 4, 0.005)
    assert r["m"] == 52
    _assert_same(r)


def test_explicit_number_of_states_and_full_spectrum_by_the_subset_path() -> None:
    """NumberOfEigenStates -3 (occupied + 3) and a count equal to the basis (the whole spectrum by the subset path)."""
    _assert_same(_both(0, (2, 2, 2), 1, 0.002, eigenstates=-3))
    r = _both(0, (2, 2, 2), 1, 0.002, eigenstates=26)
    assert r["n_states"] == 26
    _assert_same(r)


def test_guard_detects_occupied_states_left_out() -> None:
    """At a width of 0.05 Ha and one state above the occupied ones the highest computed state is still occupied:
    the guard reports it (and D would be wrong); with the count raised by ``grown_states`` it passes."""
    r = _both(0, (2, 2, 2), 1, 0.05, eigenstates=-1)
    assert not r["ok"] and r["x_min"] < ss.occupation_tail_x("fd", 0)
    n = r["n_states"]
    while True:
        n = ss.grown_states(n, r["m"])
        r2 = _both(0, (2, 2, 2), 1, 0.05, eigenstates=n)
        if r2["ok"] or n == r["m"]:
            break
    _assert_same(r2)


def test_canonical_branch_for_a_near_singular_overlap() -> None:
    """An overlap with one eigenvalue at 1e-10 of the largest (Si2 DZP at Gamma, S modified in its lowest
    eigen-direction) takes the canonical branch on the host as in the compiled transform: the direction is counted
    as discarded, the computed states equal those of the full solve, and states beyond the retained directions are
    placed above the spectrum with zero coefficients."""
    _, _, pattern, tc = _system(0)
    kmesh = drv.build_monkhorst_pack_mesh((1, 1, 1))
    plan, real_k = es.bloch_assembly_plan(pattern, kmesh, 1)
    ph = es._bloch_phases(kmesh.kpoints_frac, pattern, True, plan)
    s_dense = np.asarray(es._chunk_overlaps(tc.overlap, ph, pattern, 1, True, plan))[0]
    h_dense = np.asarray(es._chunk_hamiltonians(_hamiltonian(tc, 1), ph, pattern, 1, True, plan))[0, 0]
    w, v = np.linalg.eigh(s_dense)
    s_sing = s_dense - (w[0] - 1e-10 * w[-1]) * np.outer(v[:, 0], v[:, 0])
    ev_full, c_full = (np.asarray(a) for a in es._solve_generalized_eigh_single(jnp.asarray(h_dense),
                                                                               jnp.asarray(s_sing)))  # fmt: skip
    w2, v2 = np.linalg.eigh(s_sing)
    keep = w2 > es.OVERLAP_DROP_RELATIVE * w2[-1]
    assert np.count_nonzero(~keep) == 1
    x_canon = np.asfortranarray(v2[:, keep] / np.sqrt(w2[keep]))
    ev_p, c_p = ss._solve_one(h_dense, ("canon", x_canon), 20, "evr")
    assert np.max(np.abs(ev_p - ev_full[:20])) < 1e-10
    assert np.max(np.abs(c_full[:, :8] @ c_full[:, :8].T - c_p[:, :8] @ c_p[:, :8].T)) < 1e-9
    ev_all, c_all = ss._solve_one(h_dense, ("canon", x_canon), 26, "evr")
    assert ev_all[-1] > ev_full[-2] + 100.0 and np.all(c_all[:, -1] == 0.0)


def test_partial_states_store_fewer_eigenvectors() -> None:
    """The memory of the stored states scales with the number of states: Si8 DZP at Gamma keeps 32 of 104 columns
    (31 %); the dense factors are one N x N matrix per k-point, as the full solve's transform."""
    r = _both(1, (1, 1, 1), 1, 300.0 * KB_HARTREE_PER_KELVIN)
    full_bytes = np.asarray(r["full"].evecs).nbytes
    part_bytes = np.asarray(r["part"].evecs).nbytes
    assert part_bytes * r["m"] == full_bytes * r["n_states"]
    assert r["factors"].factors[0][1].shape == (104, 104)


# ---------------------------------------------------------------------------------------------------------------------
# choice, settings, keywords
# ---------------------------------------------------------------------------------------------------------------------


def test_choice_rules_and_number_of_states() -> None:
    """``auto`` is partial on a CPU from ``PARTIAL_AUTO_MIN_BASIS`` on or with a count, full on other backends;
    ``NumberOfEigenStates`` semantics of SIESTA (positive count, negative margin, clipped to occupied + 1 and N)."""
    big, small = ss.PARTIAL_AUTO_MIN_BASIS, ss.PARTIAL_AUTO_MIN_BASIS - 1
    assert ss.choose_eigensolver("auto", None, 100.0, 1, big, backend="cpu").partial
    assert not ss.choose_eigensolver("auto", None, 100.0, 1, small, backend="cpu").partial
    assert ss.choose_eigensolver("auto", 80, 100.0, 1, small, backend="cpu").partial
    assert not ss.choose_eigensolver("auto", 80, 100.0, 1, big, backend="gpu").partial
    assert ss.choose_eigensolver("partial", None, 100.0, 1, small, backend="gpu").partial
    assert ss.choose_eigensolver("full", None, 100.0, 1, big, backend="cpu").n_states == big
    assert ss.resolve_eigenstates(None, 100.0, 1, 1000) == 50 + 16
    assert ss.resolve_eigenstates(None, 400.0, 1, 1000) == 200 + 50
    assert ss.resolve_eigenstates(-5, 100.0, 1, 1000) == 55
    assert ss.resolve_eigenstates(-5, 100.0, 2, 1000) == 105
    assert ss.resolve_eigenstates(10, 100.0, 1, 1000) == 51  # at least one empty state
    assert ss.resolve_eigenstates(5000, 100.0, 1, 1000) == 1000
    assert ss.grown_states(100, 1000) == 150 and ss.grown_states(20, 1000) == 36 and ss.grown_states(990, 1000) == 1000
    with pytest.raises(ValueError, match="eigensolver"):
        ss.choose_eigensolver("lobpcg", None, 1.0, 1, 10)


def test_occupation_tails() -> None:
    """``occupation_tail_x``: ln(1e14) = 32.24 for Fermi-Dirac; every |f| beyond the tail is below 1e-14 for each
    function, also the oscillating Methfessel-Paxton ones."""
    from jax_siesta.scf.occupations import occupation

    assert abs(ss.occupation_tail_x("fd", 0) - np.log(1e14)) < 2e-3
    for kind, order in [("mp", 0), ("mp", 1), ("mp", 3), ("cold", 0)]:
        x0 = ss.occupation_tail_x(kind, order)
        x = np.linspace(x0, 60.0, 20001)
        assert np.max(np.abs(np.asarray(occupation(jnp.asarray(x), kind, order)))) <= 1e-14
        assert 3.0 < x0 < 12.0


def test_config_and_fdf_keywords(tmp_path: Path) -> None:
    """``SCFConfig.eigensolver`` / ``eigenstates``; ``Diag.Algorithm`` (with -2stage) and ``NumberOfEigenStates``."""
    assert SCFConfig().eigensolver == "auto" and SCFConfig().eigenstates is None
    assert SCFConfig(eigensolver="Partial", eigenstates=-4).eigensolver == "partial"
    with pytest.raises(ValueError, match="eigensolver"):
        SCFConfig(eigensolver="elpa")
    with pytest.raises(ValueError, match="partial eigensolver only"):
        SCFConfig(eigensolver="full", eigenstates=10)
    with pytest.raises(ValueError, match="integer"):
        SCFConfig(eigenstates=2.5)  # type: ignore[arg-type]
    assert ss.diag_algorithm_solver("MRRR-2stage") == "partial"
    assert ss.diag_algorithm_solver("Divide-and-Conquer") == "full"
    assert ss.diag_algorithm_solver("ELPA-2stage") == "partial"
    assert ss.diag_algorithm_solver("noexpert_2stage") == "full"
    base = (
        "SystemLabel si\nNumberOfAtoms 2\nNumberOfSpecies 1\nLatticeConstant 5.43 Ang\n%block LatticeVectors\n"
        "0.0 0.5 0.5\n0.5 0.0 0.5\n0.5 0.5 0.0\n%endblock LatticeVectors\n%block ChemicalSpeciesLabel\n1 14 Si\n"
        "%endblock ChemicalSpeciesLabel\nAtomicCoordinatesFormat Fractional\n%block AtomicCoordinatesAndAtomicSpecies\n"
        "0.0 0.0 0.0 1\n0.25 0.25 0.25 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
    )

    def parse(extra: str) -> Any:
        path = tmp_path / "in.fdf"
        path.write_text(base + extra)
        return parse_fdf(path)["config"]

    cfg = parse("Diag.Algorithm MRRR\nNumberOfEigenStates -5\n")
    assert cfg.eigensolver == "partial" and cfg.eigenstates == -5
    assert parse("Diag.Algorithm divide-and-conquer\n").eigensolver == "full"
    assert parse("NumberOfEigenStates 40\n").eigensolver == "auto"
    with pytest.raises(InputError, match="NumberOfEigenStates"):
        parse("Diag.Algorithm QR\nNumberOfEigenStates 40\n")
    with pytest.raises(InputError, match="Diag.Algorithm"):
        parse("Diag.Algorithm magic\n")


# ---------------------------------------------------------------------------------------------------------------------
# whole runs: energies, forces, stress; the raise in the SCF; consumers of the spectrum
# ---------------------------------------------------------------------------------------------------------------------


def _run(cells: int, k_grid: tuple[int, int, int], **settings: Any) -> Any:
    structure = _silicon(cells)
    opts = {"d_tol": 1e-7, "h_tol_ha": 1e-7, "max_scf_iterations": 60} | settings
    return Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="DZP", xc_functional="LDA_PZ",
                                      mesh_cutoff_ry=60.0, k_grid=k_grid, **opts).run()  # fmt: skip


def _compare_runs(a: Any, b: Any) -> dict[str, float]:
    return {
        "free_energy_ev": abs(a.free_energy_ev - b.free_energy_ev),
        "energy_ev": abs(a.energy_ev - b.energy_ev),
        "forces_ev_ang": float(np.max(np.abs(a.forces_ev_ang - b.forces_ev_ang))),
        "stress_ev_ang3": float(np.max(np.abs(a.stress_ev_ang3 - b.stress_ev_ang3))),
    }


def test_scf_insulator_energy_forces_stress() -> None:
    """Si8 DZP at Gamma, displaced atom: the partial and the full solver give the same SCF (same iterations), energy,
    forces and stress. Measured: energies 1e-10 eV, forces 3e-9 eV/Ang, stress 2e-10 eV/Ang^3 (SCF noise)."""
    full = _run(1, (1, 1, 1), eigensolver="full")
    part = _run(1, (1, 1, 1), eigensolver="partial")
    assert "partial" in part.scf_state.eigensolver_summary and "32 of 104" in part.scf_state.eigensolver_summary
    assert "full" in full.scf_state.eigensolver_summary
    d = _compare_runs(full, part)
    assert d["free_energy_ev"] < 1e-7 and d["forces_ev_ang"] < 1e-5 and d["stress_ev_ang3"] < 1e-6, d
    assert np.max(np.abs(full.forces_ev_ang)) > 0.05  # the forces are not zero by symmetry


def test_scf_metal_raises_states_and_matches_full() -> None:
    """Si2 DZP 2x2x2 at a width of 0.05 Ha (Methfessel-Paxton 1) with one state above the occupied ones: the guard
    raises the count during the SCF, the output says so, and energy, forces and stress equal the full solve."""
    width_k = 0.05 / KB_HARTREE_PER_KELVIN
    common = {"electronic_temperature_k": width_k, "occupation_function": "mp", "mp_order": 1}
    full = _run(0, (2, 2, 2), eigensolver="full", **common)
    part = _run(0, (2, 2, 2), eigensolver="partial", eigenstates=-1, **common)
    assert "raised from 5 to 21" in part.scf_state.eigensolver_summary
    d = _compare_runs(full, part)
    assert d["free_energy_ev"] < 1e-7 and d["forces_ev_ang"] < 1e-5 and d["stress_ev_ang3"] < 1e-6, d


def test_consumers_get_every_state() -> None:
    """With the partial solver in the SCF (20 of 26 states), the ``.EIG`` eigenvalues and the DOS use the full
    spectrum of the converged Hamiltonian: 26 bands, and the DOS integrates to 2 x 26 states over all bands."""
    res = _run(0, (2, 2, 2), eigensolver="partial")
    assert "lowest 20 of 26" in res.scf_state.eigensolver_summary
    eig = res.eigenvalues_ev()
    assert eig.shape[-1] == 26
    ef = res.fermi_level_ev  # the window is relative to the Fermi level
    dos = res.dos(k_grid=(2, 2, 2), window_ev=(float(eig.min()) - ef - 3.0, float(eig.max()) - ef + 3.0),
                  n_points=20001, broadening_ev=0.1)  # fmt: skip
    total = float(np.trapezoid(np.asarray(dos.values).sum(axis=0), np.asarray(dos.energies_ev)))
    assert abs(total - 52.0) < 1e-3, total
