"""Performance paths of the SCF solve: time-reversal folding of the k-mesh, chunked k loop, occupied-band density
matrix with fallback, energy-density matrix built once after the SCF, eigenvalue-only band energies.

Each optimisation is compared with the path it replaces (self-consistency tests: the same physics computed two ways).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.io.fdf import load_case_json
from jax_siesta.observables.bands import band_energies, band_states
from jax_siesta.observables.forces import StaticObservableEvaluator
import jax_siesta.scf.driver as drv
from jax_siesta.scf.driver import build_h0_sparse, build_monkhorst_pack_mesh, run_scf
import jax_siesta.scf.eigensolver as es
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def si2():  # type: ignore[no-untyped-def]
    """Bulk Si, 2 atoms, fixture basis, 60 Ry: ``(structure, config, basis, pattern, two_center)``."""
    case = load_case_json(ROOT / "manifests" / "cases" / "si_bulk" / "case.json")
    structure = case["structure"]
    config = replace(case["config"], mesh_cutoff_ry=60.0, xc_functional="LDA", max_scf_iterations=3)
    loader = PSMLBasisLoader()
    basis = loader.build_basis(structure, {"Si": loader.load_species("Si", str(ROOT / "fixtures" / "psml" / "Si.psml"))})
    pattern = build_sparse_pattern(structure, basis)
    tc = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    return structure, config, basis, pattern, tc


def _rel(a: object, b: object) -> float:
    x, y = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), 1e-300))


# ---------------------------------------------------------------------------------------------------------------------
# 1. k / -k folding
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("grid", "shift", "n_folded"),
    [((6, 6, 6), (0.0, 0.0, 0.0), 112), ((3, 3, 3), (0.0, 0.0, 0.0), 14), ((4, 4, 4), (0.5, 0.5, 0.5), 32),
     ((3, 2, 5), (0.5, 0.0, 0.0), 16), ((4, 4, 4), (0.25, 0.0, 0.0), 64), ((1, 1, 1), (0.0, 0.0, 0.0), 1)],
)  # fmt: skip
def test_time_reversal_mesh_covers_the_full_mesh(grid, shift, n_folded) -> None:  # type: ignore[no-untyped-def]
    full = build_monkhorst_pack_mesh(grid, shift)
    red = build_monkhorst_pack_mesh(grid, shift, time_reversal=True)
    assert not full.used_time_reversal and full.n_k == int(np.prod(grid))
    assert red.n_k == n_folded and red.used_time_reversal == (n_folded < full.n_k) and not red.is_ibz
    k_red, w_red = np.asarray(red.kpoints_frac), np.asarray(red.weights)
    assert abs(w_red.sum() - 1.0) < 1e-14
    # every point of the full mesh is +k or -k of exactly one kept point; weights count the images
    counts = np.zeros(red.n_k)
    for k in np.asarray(full.kpoints_frac):
        hits = [i for i, q in enumerate(k_red) if any(np.all(np.abs((k - s * q + 0.5) % 1.0 - 0.5) < 1e-12)
                                                     for s in (1.0, -1.0))]  # fmt: skip
        assert len(hits) == 1
        counts[hits[0]] += 1
    np.testing.assert_allclose(w_red, counts / full.n_k, rtol=0, atol=1e-15)


def _scf(si2, kmesh, nspin, temp_ha=None):  # type: ignore[no-untyped-def]
    structure, config, basis, pattern, tc = si2
    config = replace(config, nspin=nspin)
    if temp_ha is not None:
        config = replace(config, electronic_temp_ha=temp_ha)
    if nspin == 2:
        structure = replace(structure, initial_moments=jnp.asarray([[0.0, 0.0, 0.8], [0.0, 0.0, 0.4]]))
    state, mesh = run_scf(structure, basis, pattern, tc, kmesh, config)
    return structure, config, state, mesh


@pytest.mark.parametrize(("nspin", "grid", "shift"), [(1, (3, 3, 3), (0.0, 0.0, 0.0)), (2, (2, 2, 2), (0.5, 0.5, 0.5))])
def test_folded_mesh_gives_the_full_mesh_results(si2, nspin, grid, shift) -> None:  # type: ignore[no-untyped-def]
    """Odd unshifted grid (with self-image points) for nspin 1, shifted grid (only pairs) for nspin 2: D, E, Fermi
    level, energies after the same iterations, and (nspin 1) forces and stress, equal to rounding.

    The smearing (0.02 Ha) puts the Fermi level where N(mu) has a slope: for an insulator at low temperature N(mu) is
    flat to 1e-16 inside the gap and the bisection ends anywhere in it, for any change of rounding."""
    full = build_monkhorst_pack_mesh(grid, shift)
    red = build_monkhorst_pack_mesh(grid, shift, time_reversal=True)
    assert red.n_k < full.n_k
    st, cfg, s_full, mesh = _scf(si2, full, nspin, temp_ha=0.02)
    _, _, s_red, _ = _scf(si2, red, nspin, temp_ha=0.02)
    assert s_full.iteration == s_red.iteration
    for name in ("dm_out", "edm_out", "h_sparse"):
        assert _rel(getattr(s_full, name), getattr(s_red, name)) < 1e-11, name
    assert abs(float(s_full.fermi_level_ha) - float(s_red.fermi_level_ha)) < 1e-10
    assert abs(float(s_full.last_scf_free_e_ha) - float(s_red.last_scf_free_e_ha)) < 1e-11
    if nspin == 1:
        _, _, basis, pattern, tc = si2
        ev = StaticObservableEvaluator()
        o_full = ev.evaluate(st, basis, pattern, tc, full, s_full, cfg, mesh_shape=mesh)
        o_red = ev.evaluate(st, basis, pattern, tc, red, s_red, cfg, mesh_shape=mesh)
        assert abs(float(o_full.final_post_scf_free_e_ha) - float(o_red.final_post_scf_free_e_ha)) < 1e-11
        np.testing.assert_allclose(np.asarray(o_red.forces_ha_per_bohr), np.asarray(o_full.forces_ha_per_bohr),
                                   rtol=0, atol=1e-11)  # fmt: skip
        np.testing.assert_allclose(np.asarray(o_red.stress_ha_per_bohr3), np.asarray(o_full.stress_ha_per_bohr3),
                                   rtol=0, atol=1e-12)  # fmt: skip


def test_folded_mesh_is_refused_for_noncollinear_spin(si2) -> None:  # type: ignore[no-untyped-def]
    """For nspin 4 and 8 time reversal flips the spin: run_scf refuses a folded mesh before any work."""
    structure, config, basis, pattern, tc = si2
    red = build_monkhorst_pack_mesh((3, 3, 3), time_reversal=True)
    with pytest.raises(ValueError, match="time reversal"):
        run_scf(structure, basis, pattern, tc, red, replace(config, nspin=4))


# ---------------------------------------------------------------------------------------------------------------------
# 2. chunked k loop
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nspin", [1, 2, 4])
def test_chunked_solve_equals_unchunked(si2, nspin) -> None:  # type: ignore[no-untyped-def]
    """27 k-points in one chunk, in chunks of 1, 4 and 5 (padding of the last chunk) and with the default budget."""
    _, config, basis, pattern, tc = si2
    kmesh = build_monkhorst_pack_mesh((3, 3, 3))
    h0 = build_h0_sparse(tc, 1)[0]
    if nspin == 1:
        h = h0[None]
    elif nspin == 2:
        h = jnp.stack([h0, h0 + 0.02 * tc.overlap])
    else:
        rng = np.random.default_rng(0)
        pert = jnp.asarray(rng.standard_normal(pattern.n_edges)) * 1e-3
        pert = 0.5 * (pert + pert[pattern.transpose_edge_idx])
        h = jnp.stack([h0, h0 + 0.02 * tc.overlap, pert, 0.5 * pert])
    n_el = basis.total_valence_electrons
    ref = es.GeneralizedEigenSolver(0).solve(h, tc.overlap, pattern, kmesh, n_el, 0.01, nspin)
    assert abs(float(jnp.sum(jnp.real(ref[0][0] + (ref[0][1] if nspin > 1 else 0)) * tc.overlap)) - n_el) < 1e-10
    for kb in (1, 4, 5, None):
        out = es.GeneralizedEigenSolver(kb).solve(h, tc.overlap, pattern, kmesh, n_el, 0.01, nspin)
        assert out[0].dtype == ref[0].dtype and out[0].shape == ref[0].shape
        for a, b in zip(ref, out, strict=True):
            assert _rel(a, b) < 1e-12 or float(jnp.max(jnp.abs(a - b))) < 1e-15, kb


def test_k_batch_size_budget_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(es.K_BATCH_ENV, raising=False)
    assert es.choose_k_batch_size(1, 10**6, 800) == 1
    per_k = 16 * (4 * 50_000 + 4 * 26**2)
    b = es.choose_k_batch_size(216, 50_000, 26, budget_bytes=20 * per_k)
    assert b <= 20 and -(-216 // b) == -(-216 // 20)  # balanced: same number of chunks, less padding
    monkeypatch.setenv(es.K_BATCH_ENV, "7")
    assert es.choose_k_batch_size(216, 50_000, 26) == 7
    monkeypatch.setenv(es.K_BATCH_ENV, "0")
    assert es.choose_k_batch_size(216, 50_000, 26) == 216
    monkeypatch.setenv(es.K_BATCH_ENV, "many")
    with pytest.raises(ValueError, match=es.K_BATCH_ENV):
        es.choose_k_batch_size(216, 50_000, 26)


def test_assembly_plan_is_on_the_device(si2, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """The cell plan for a dense pattern (2 Si atoms), the gather tables when the blocks would be too sparse."""
    _, _, _, pattern, _ = si2
    plan, real_k = es.bloch_assembly_plan(pattern, build_monkhorst_pack_mesh((2, 2, 2)), 1)
    assert plan is not None and real_k and len(plan) == 4
    table, cells, edge_cell, pair = plan
    assert all(isinstance(p, jax.Array) and p.dtype == jnp.int32 for p in (table, edge_cell, pair))
    assert np.array_equal(np.asarray(table)[np.asarray(edge_cell), np.asarray(pair)], np.arange(pattern.n_edges))
    monkeypatch.setattr(es, "CELL_PLAN_MAX_FILL", 0.0)
    plan, _ = es.bloch_assembly_plan(pattern, build_monkhorst_pack_mesh((2, 2, 2)), 1)
    assert plan is not None and len(plan) == 2
    assert all(isinstance(p, jax.Array) and p.dtype == jnp.int32 for p in plan)


@pytest.mark.parametrize("nspin", [1, 2, 4])
@pytest.mark.parametrize(("grid", "shift"), [((2, 2, 2), (0.0, 0.0, 0.0)), ((3, 3, 3), (0.0, 0.0, 0.0))])
def test_cell_plan_equals_edge_gathers(si2, nspin, grid, shift) -> None:  # type: ignore[no-untyped-def]
    """Bloch sums as one matrix product per lattice vector equal the per-edge gathers (real and complex k)."""
    _, _, basis, pattern, tc = si2
    kmesh = build_monkhorst_pack_mesh(grid, shift)
    h0 = build_h0_sparse(tc, 1)[0]
    rng = np.random.default_rng(1)
    pert = jnp.asarray(rng.standard_normal(pattern.n_edges)) * 1e-3
    pert = 0.5 * (pert + pert[pattern.transpose_edge_idx])
    h = {1: h0[None], 2: jnp.stack([h0, h0 + pert]), 4: jnp.stack([h0, h0 + 0.02 * tc.overlap, pert, 0.5 * pert])}[nspin]
    cell_plan = es._cell_plan(pattern)
    assert cell_plan is not None
    gathers = es._assembly_plan(pattern.src_orb, pattern.dst_unit_orb, pattern.n_orb)
    n_el = basis.total_valence_electrons
    ref = es.GeneralizedEigenSolver(4).solve(h, tc.overlap, pattern, kmesh, n_el, 0.01, nspin, assembly_plan=gathers)
    out = es.GeneralizedEigenSolver(4).solve(h, tc.overlap, pattern, kmesh, n_el, 0.01, nspin, assembly_plan=cell_plan)
    for a, b in zip(ref, out, strict=True):
        assert np.asarray(a).dtype == np.asarray(b).dtype
        assert _rel(a, b) < 1e-12 or float(jnp.max(jnp.abs(a - b))) < 1e-15
    s_k = es.GeneralizedEigenSolver()._overlap_blocks(tc.overlap, pattern, kmesh, nspin, False, gathers)
    s_c = es.GeneralizedEigenSolver()._overlap_blocks(tc.overlap, pattern, kmesh, nspin, False, cell_plan)
    assert float(jnp.max(jnp.abs(s_k - s_c))) < 1e-13


# ---------------------------------------------------------------------------------------------------------------------
# 3. occupied bands only, with fallback; E once after the SCF
# ---------------------------------------------------------------------------------------------------------------------


def test_occupied_band_density_equals_all_bands_and_falls_back(si2) -> None:  # type: ignore[no-untyped-def]
    _, _, basis, pattern, tc = si2
    kmesh = build_monkhorst_pack_mesh((2, 2, 2), (0.5, 0.5, 0.5))
    h = build_h0_sparse(tc, 1)
    n_el = basis.total_valence_electrons
    n_keep = 6  # 4 occupied bands of 16; default_n_keep keeps all 16 for so small a basis
    assert es.default_n_keep(n_el, 1, pattern.n_orb) == pattern.n_orb
    solver = es.GeneralizedEigenSolver()
    st = solver.eigen_states(h, tc.overlap, pattern, kmesh, n_el, 0.001, 1)
    assert float(np.max(np.asarray(st.band_max_occ)[n_keep:])) < es.DROPPED_OCCUPATION_TOL
    assert drv._bands_to_keep(st.band_max_occ, n_keep) == n_keep
    d_all, e_all = solver.density_from_states(st, pattern, kmesh, 1)
    d_keep, e_keep = solver.density_from_states(st, pattern, kmesh, 1, n_keep=n_keep)
    assert _rel(d_all, d_keep) < 1e-13 and _rel(e_all, e_keep) < 1e-13
    # E alone equals the E of the combined call
    _, e_only = solver.density_from_states(st, pattern, kmesh, 1, n_keep=n_keep, with_dm=False)
    assert e_only is not None and _rel(e_keep, e_only) < 1e-15
    # at a very high temperature the bands above n_keep are occupied: the driver uses all of them
    hot = solver.eigen_states(h, tc.overlap, pattern, kmesh, n_el, 2.0, 1)
    assert float(np.max(np.asarray(hot.band_max_occ)[n_keep:])) > 1e-3
    assert drv._bands_to_keep(hot.band_max_occ, n_keep) == pattern.n_orb


def test_scf_with_occupied_bands_only_and_fallback(si2, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """run_scf with 5 of 16 bands equals the all-band run at room temperature; at a 1 Ha smearing the dropped bands
    are occupied, the driver falls back to all bands, and Tr[D S] = N (without the fallback charge would be lost)."""
    _, _, basis, _, tc = si2
    gamma = build_monkhorst_pack_mesh((1, 1, 1))
    n_el = basis.total_valence_electrons
    _, _, s_all, _ = _scf(si2, gamma, 1)
    monkeypatch.setattr(drv, "default_n_keep", lambda *_: 5)
    _, _, s_keep, _ = _scf(si2, gamma, 1)
    assert _rel(s_all.dm_out, s_keep.dm_out) < 1e-12 and _rel(s_all.edm_out, s_keep.edm_out) < 1e-12
    _, _, hot, _ = _scf(si2, gamma, 1, temp_ha=1.0)
    assert abs(float(jnp.sum(hot.dm_out[0] * tc.overlap)) - n_el) < 1e-9


def test_energy_density_matrix_after_the_scf_equals_the_per_iteration_one(si2) -> None:  # type: ignore[no-untyped-def]
    """The E that run_scf builds once from the last states equals the E of a full solve of the last input
    Hamiltonian (what every iteration used to compute), and so do the forces and the stress."""
    structure, config, basis, pattern, tc = si2
    kmesh = build_monkhorst_pack_mesh((2, 2, 2), (0.5, 0.5, 0.5))
    st, cfg, state, mesh = _scf(si2, kmesh, 1)
    dm_ref, edm_ref, mu_ref, _, _ = es.GeneralizedEigenSolver().solve(
        state.h_sparse, tc.overlap, pattern, kmesh, basis.total_valence_electrons, float(state.active_temp_ha), 1
    )
    assert _rel(dm_ref, state.dm_out) < 1e-12
    assert _rel(edm_ref, state.edm_out) < 1e-12
    assert abs(float(mu_ref) - float(state.fermi_level_ha)) < 1e-12
    ev = StaticObservableEvaluator()
    o_new = ev.evaluate(st, basis, pattern, tc, kmesh, state, cfg, mesh_shape=mesh)
    o_ref = ev.evaluate(st, basis, pattern, tc, kmesh, replace(state, edm_out=edm_ref), cfg, mesh_shape=mesh)
    np.testing.assert_allclose(np.asarray(o_new.forces_ha_per_bohr), np.asarray(o_ref.forces_ha_per_bohr), rtol=0,
                               atol=1e-12)  # fmt: skip
    np.testing.assert_allclose(np.asarray(o_new.stress_ha_per_bohr3), np.asarray(o_ref.stress_ha_per_bohr3), rtol=0,
                               atol=1e-13)  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# 4. band energies without eigenvectors
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nspin", [1, 2, 4])
def test_band_energies_equal_the_eigenvector_route(si2, nspin) -> None:  # type: ignore[no-untyped-def]
    _, _, _, pattern, tc = si2
    h0 = build_h0_sparse(tc, 1)[0]
    if nspin == 1:
        h = h0[None]
    elif nspin == 2:
        h = jnp.stack([h0, h0 + 0.02 * tc.overlap])
    else:
        h = jnp.stack([h0, h0, 1e-3 * tc.overlap, jnp.zeros_like(h0)])
    rng = np.random.default_rng(2)
    for kpts in (rng.uniform(-0.5, 0.5, (7, 3)), np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]])):  # complex, real batch
        e_vec, c = band_states(h, tc.overlap, pattern, kpts, nspin)
        for kb in (None, 3):
            e_val = band_energies(h, tc.overlap, pattern, kpts, nspin, k_batch_size=kb)
            assert e_val.shape == e_vec.shape == (2 if nspin == 2 else 1, len(kpts), c.shape[2])
            np.testing.assert_allclose(e_val, e_vec, rtol=0, atol=1e-10)
            assert np.all(np.diff(e_val, axis=-1) >= -1e-12)
