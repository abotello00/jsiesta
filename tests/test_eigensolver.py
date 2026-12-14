"""Generalized eigensolver: hoisted overlap transform, real Bloch path and one ``eigh`` per k-point (D-032)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_siesta.scf.eigensolver as eig_mod
from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.io.fdf import load_case_json
from jax_siesta.scf.driver import build_h0_sparse, build_monkhorst_pack_mesh
from jax_siesta.scf.eigensolver import GeneralizedEigenSolver, batched_generalized_eigh, batched_overlap_transform
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent


def _random_pencil(n_k: int, m: int, seed: int, min_s_eig: float | None = None) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_k, m, m)) + 1j * rng.standard_normal((n_k, m, m))
    h = 0.5 * (a + np.conj(np.swapaxes(a, 1, 2)))
    b = rng.standard_normal((n_k, m, m)) + 1j * rng.standard_normal((n_k, m, m))
    s = np.eye(m)[None] + 0.1 * (b @ np.conj(np.swapaxes(b, 1, 2))) / m
    if min_s_eig is not None:
        w, v = np.linalg.eigh(s)
        w[:, 0] = min_s_eig
        s = (v * w[:, None, :]) @ np.conj(np.swapaxes(v, 1, 2))
    return jnp.asarray(h), jnp.asarray(s)


def test_precomputed_transform_is_identical_and_solves_the_pencil() -> None:
    h, s = _random_pencil(3, 24, seed=1)
    e0, c0 = batched_generalized_eigh(h, s)
    x = batched_overlap_transform(s)
    e1, c1 = batched_generalized_eigh(h, s, x_k=x)
    assert np.array_equal(np.asarray(e0), np.asarray(e1)) and np.array_equal(np.asarray(c0), np.asarray(c1))
    c = np.asarray(c1)
    ch = np.conj(np.swapaxes(c, 1, 2))
    np.testing.assert_allclose(ch @ np.asarray(s) @ c, np.broadcast_to(np.eye(24), (3, 24, 24)), atol=1e-12)
    np.testing.assert_allclose(np.asarray(h) @ c, np.asarray(s) @ c * np.asarray(e1)[:, None, :], atol=1e-10)
    ref = np.stack([np.sort(np.real(np.linalg.eigvals(np.linalg.solve(s[k], h[k])))) for k in range(3)])
    np.testing.assert_allclose(np.asarray(e1), ref, atol=1e-10)


def test_canonical_branch_for_near_singular_overlap() -> None:
    """min eig(S) <= 1e-8 max eig(S): X = V diag(s^-1/2) with the column of the discarded direction exactly zero."""
    _, s = _random_pencil(2, 12, seed=2, min_s_eig=1e-9)
    x = np.asarray(batched_overlap_transform(s))
    w = np.linalg.eigvalsh(np.asarray(s))
    assert np.all(w[:, 0] <= eig_mod.OVERLAP_DROP_RELATIVE * w[:, -1])
    col = np.linalg.norm(x, axis=1)  # norms of the columns, (n_k, m)
    assert np.all(col[:, 0] == 0.0) and np.all(col[:, 1:] > 0.5)
    xsx = np.conj(np.swapaxes(x, 1, 2)) @ np.asarray(s) @ x
    np.testing.assert_allclose(xsx, np.broadcast_to(np.diag([0.0] + [1.0] * 11), (2, 12, 12)), atol=1e-12)


@pytest.mark.parametrize("k_grid", [(1, 1, 1), (2, 2, 2)])
def test_real_bloch_path_matches_complex_path(monkeypatch: pytest.MonkeyPatch, k_grid: tuple[int, int, int]) -> None:
    case = load_case_json(ROOT / "manifests" / "cases" / "si_bulk" / "case.json")
    structure, config = case["structure"], case["config"]
    loader = PSMLBasisLoader()
    basis = loader.build_basis(structure, {"Si": loader.load_species("Si", str(ROOT / "fixtures" / "psml" / "Si.psml"))})
    pattern = build_sparse_pattern(structure, basis)
    tc = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    kmesh = build_monkhorst_pack_mesh(k_grid)
    h0 = build_h0_sparse(tc, config.nspin)
    n_el = basis.total_valence_electrons
    solver = GeneralizedEigenSolver()
    assert eig_mod._real_bloch_problem(kmesh.kpoints_frac, config.nspin)

    def _run(s_x: jax.Array | None) -> list[np.ndarray]:
        out = solver.solve(h0, tc.overlap, pattern, kmesh, n_el, config.electronic_temp_ha, config.nspin, s_transform=s_x)
        return [np.asarray(o) for o in out]

    real_cached = _run(solver.overlap_transform(tc.overlap, pattern, kmesh, config.nspin))
    real_plain = _run(None)
    for a, b in zip(real_cached, real_plain, strict=True):
        assert np.array_equal(a, b)
    monkeypatch.setattr(eig_mod, "_real_bloch_problem", lambda *_: False)
    cplx = _run(None)
    for a, b in zip(real_cached, cplx, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
    # Tr[D S] = N_e
    assert abs(float(np.sum(real_cached[0][0] * np.asarray(tc.overlap))) - n_el) < 1e-9


def test_one_eigh_per_solve_with_precomputed_transform() -> None:
    h, s = _random_pencil(2, 8, seed=3)
    x = batched_overlap_transform(s)
    jaxpr = jax.make_jaxpr(lambda hh, xx: batched_generalized_eigh(hh, xx, x_k=xx))(h, x)

    def _count(jx: Any) -> int:
        # duck-typed walk over sub-jaxprs (ClosedJaxpr has `.jaxpr`, Jaxpr has `.eqns`); the
        # `jax.core.ClosedJaxpr` alias is gone in newer jax releases
        n = 0
        for eqn in jx.eqns:
            n += eqn.primitive.name == "eigh"
            for p in eqn.params.values():
                for q in p if isinstance(p, (tuple, list)) else (p,):
                    inner = getattr(q, "jaxpr", q)
                    if hasattr(inner, "eqns"):
                        n += _count(inner)
        return n

    assert _count(jaxpr.jaxpr) == 1
    full = jax.make_jaxpr(lambda hh, ss: batched_generalized_eigh(hh, ss))(h, s)
    assert _count(full.jaxpr) == 2  # eigh(S) for the branch choice, eigh(X^H H X)


def test_gather_assembly_equals_scatter_assembly() -> None:
    """The host-planned gather assembly equals the scatter-add (used when the pattern is traced)."""
    rng = np.random.default_rng(4)
    n, n_e, n_k = 17, 900, 3
    src = jnp.asarray(np.sort(rng.integers(0, n, n_e)), dtype=jnp.int32)
    dst = jnp.asarray(rng.integers(0, n, n_e), dtype=jnp.int32)
    shifts = jnp.asarray(rng.integers(-2, 3, (n_e, 3)), dtype=jnp.float64)
    kpts = jnp.asarray(rng.uniform(-0.5, 0.5, (n_k, 3)))
    vals = jnp.asarray(rng.standard_normal(n_e) + 1j * rng.standard_normal(n_e))
    planned = eig_mod._bloch_assemble(vals, src, dst, shifts, kpts, n)
    scattered = jax.jit(lambda s_, d_: eig_mod._bloch_assemble(vals, s_, d_, shifts, kpts, n))(src, dst)
    assert eig_mod._assembly_plan(src, dst, n) is not None
    np.testing.assert_allclose(np.asarray(planned), np.asarray(scattered), atol=1e-13, rtol=0)


# ---------------------------------------------------------------------------------------------------------------------
# Rank-deficient overlap: canonical orthogonalisation, discarded directions never occupied, diagnostics
# ---------------------------------------------------------------------------------------------------------------------


def _singular_pencil(m: int, tiny: tuple[float, ...], seed: int, cplx: bool) -> tuple[np.ndarray, np.ndarray]:
    """Hermitian ``H`` with a spectrum around zero and ``S`` with eigenvalues ``tiny`` and the rest in [0.4, 2]."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, m)) + (1j * rng.standard_normal((m, m)) if cplx else 0.0)
    q, _ = np.linalg.qr(a)
    s_eigs = np.concatenate([np.asarray(tiny), np.linspace(0.4, 2.0, m - len(tiny))])
    s = (q * s_eigs) @ np.conj(q.T)
    s = 0.5 * (s + np.conj(s.T))
    b = rng.standard_normal((m, m)) + (1j * rng.standard_normal((m, m)) if cplx else 0.0)
    h = 0.5 * (b + np.conj(b.T)) - 1.5 * s
    return h, s


def _projected_reference(h: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Eigenvalues of the pencil restricted to the range of ``S`` (null space projected out explicitly, SciPy)."""
    import scipy.linalg as sla

    w, v = sla.eigh(s)
    keep = w > eig_mod.OVERLAP_DROP_RELATIVE * w.max()
    p = v[:, keep] / np.sqrt(w[keep])
    return np.asarray(sla.eigh(np.conj(p.T) @ h @ p, eigvals_only=True))


def _dense_gamma_problem(m: int) -> tuple[Any, Any]:
    """A one-cell pattern holding every ``(i, j)`` pair, and the Gamma point: solve() on dense test matrices."""
    from jax_siesta.core.types import SparsePattern

    src = np.repeat(np.arange(m), m)
    dst = np.tile(np.arange(m), m)
    pattern = SparsePattern(
        n_orb=m,
        n_super_cells=1,
        nsc=(1, 1, 1),
        cell_shifts=jnp.zeros((1, 3), dtype=jnp.int32),
        src_orb=jnp.asarray(src, dtype=jnp.int32),
        dst_unit_orb=jnp.asarray(dst, dtype=jnp.int32),
        edge_cell_idx=jnp.zeros(m * m, dtype=jnp.int32),
        edge_vectors=jnp.zeros((m * m, 3)),
        row_ptr=jnp.asarray(np.arange(0, m * m + 1, m), dtype=jnp.int32),
        transpose_edge_idx=jnp.asarray(dst * m + src, dtype=jnp.int32),
    )
    return pattern, build_monkhorst_pack_mesh((1, 1, 1))


@pytest.mark.parametrize("tiny", [(1e-12,), (1e-13, 1e-12)])
@pytest.mark.parametrize("cplx", [False, True])
def test_rank_deficient_overlap_has_no_spurious_states(tiny: tuple[float, ...], cplx: bool) -> None:
    m, n_null = 10, len(tiny)
    pencils = [_singular_pencil(m, tiny, seed, cplx) for seed in (5, 6)]
    h = jnp.asarray(np.stack([p[0] for p in pencils]))
    s = jnp.asarray(np.stack([p[1] for p in pencils]))
    evals, evecs = (np.asarray(v) for v in batched_generalized_eigh(h, s))
    for k, (hk, sk) in enumerate(pencils):
        ref = _projected_reference(hk, sk)
        assert ref.shape == (m - n_null,)
        np.testing.assert_allclose(evals[k, : m - n_null], ref, atol=1e-10, rtol=0)
        # the discarded directions sort last, far above the physical spectrum, with zero coefficient vectors
        assert np.all(evals[k, m - n_null :] > ref.max() + 0.99 * eig_mod.DISCARDED_STATE_SHIFT_HA)
        assert np.max(np.abs(evecs[k][:, m - n_null :])) == 0.0
        c = evecs[k][:, : m - n_null]
        np.testing.assert_allclose(np.conj(c.T) @ sk @ c, np.eye(m - n_null), atol=1e-10)
        # Galerkin condition in the retained space: the residual H C - S C eps is orthogonal to the range of S
        w, v = np.linalg.eigh(sk)
        v_kept = v[:, w > eig_mod.OVERLAP_DROP_RELATIVE * w.max()]
        resid = hk @ c - sk @ c * evals[k, : m - n_null]
        np.testing.assert_allclose(np.conj(v_kept.T) @ resid, 0.0, atol=1e-9)


@pytest.mark.parametrize("n_el", [6.0, 16.0])
def test_rank_deficient_overlap_full_solve_conserves_the_electron_count(n_el: float) -> None:
    """Through ``solve``: Tr[D S] = N exactly and the Fermi level is that of the physical states (the former Löwdin
    transform put a state at 0 Ha with no density; with 16 electrons it was occupied and two electrons were lost)."""
    m = 10
    h, s = _singular_pencil(m, (1e-12,), seed=7, cplx=False)
    pattern, kmesh = _dense_gamma_problem(m)
    solver = GeneralizedEigenSolver()
    temp = 1e-3
    dm, edm, mu, e_band, _ = solver.solve(jnp.asarray(h.reshape(1, -1)), jnp.asarray(s.reshape(-1)), pattern, kmesh,
                                          n_el, temp, 1)  # fmt: skip
    assert abs(float(jnp.sum(dm[0] * s.reshape(-1))) - n_el) < 1e-10
    ref = _projected_reference(h, s)
    n_occ = int(n_el // 2)
    assert ref[n_occ - 1] < float(mu) < ref[n_occ]
    np.testing.assert_allclose(float(e_band), 2.0 * np.sum(ref[:n_occ]), atol=1e-9)
    np.testing.assert_allclose(float(jnp.sum(edm[0] * s.reshape(-1))), float(e_band), atol=1e-9)


def test_well_conditioned_overlap_is_unchanged_bitwise() -> None:
    """Cholesky branch: the transform is inv(L)^H and the spectrum that of eigh(X^H H X), bit for bit."""
    h, s = _random_pencil(3, 16, seed=8)

    def _old(hk: jax.Array, sk: jax.Array) -> tuple[jax.Array, jax.Array]:
        s_sym = 0.5 * (sk + sk.conj().T)
        x = jnp.linalg.inv(jnp.linalg.cholesky(s_sym)).conj().T
        h_sym = 0.5 * (hk + hk.conj().T)
        h_o = x.conj().T @ h_sym @ x
        e, u = jnp.linalg.eigh(0.5 * (h_o + h_o.conj().T))
        return e, x @ u

    e_old, c_old = jax.vmap(_old)(h, s)
    e_new, c_new = batched_generalized_eigh(h, s)
    assert np.array_equal(np.asarray(e_old), np.asarray(e_new)) and np.array_equal(np.asarray(c_old), np.asarray(c_new))


def test_overlap_conditioning_diagnostics_and_warnings() -> None:
    import warnings

    from jax_siesta.scf.driver import _overlap_transform_and_conditioning

    m = 10
    pattern, kmesh = _dense_gamma_problem(m)
    _, s_bad = _singular_pencil(m, (1e-13, 1e-12), seed=9, cplx=False)
    _, s_near = _singular_pencil(m, (3e-7,), seed=9, cplx=False)
    _, s_good = _singular_pencil(m, (0.2,), seed=9, cplx=False)
    for s_mat, n_drop, s_min in ((s_bad, 2, 1e-13), (s_near, 0, 3e-7), (s_good, 0, 0.2)):
        cond = eig_mod.overlap_conditioning(jnp.asarray(s_mat.reshape(-1)), pattern, kmesh)
        assert cond.n_discarded == (n_drop,) and cond.total_discarded == n_drop
        assert abs(cond.min_eigenvalue - s_min) < 1e-14 + 1e-10 * s_min
        assert abs(cond.max_eigenvalue - 2.0) < 1e-12 and cond.k_index_min == 0
        assert "overlap: smallest eigenvalue" in cond.summary()
        for nspin in (1, 4):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                x, cond_scf = _overlap_transform_and_conditioning(
                    jnp.asarray(s_mat.reshape(-1)), pattern, kmesh, None, nspin, nspin == 1
                )
            m_sp = 2 * m if nspin == 4 else m
            assert x.shape == (1, m_sp, m_sp)
            assert cond_scf.n_discarded == cond.n_discarded
            assert abs(cond_scf.min_eigenvalue - cond.min_eigenvalue) < 1e-14 + 1e-10 * s_min
            msgs = [str(w.message) for w in rec]
            if n_drop:
                assert len(msgs) == 1 and "2 eigen-direction(s)" in msgs[0] and "discarded" in msgs[0]
            elif s_min < 1e-6:
                assert len(msgs) == 1 and "close to linear dependence" in msgs[0]
            else:
                assert msgs == []


def test_electron_count_check() -> None:
    import warnings

    from jax_siesta.scf.driver import _check_electron_count

    overlap = jnp.asarray([1.0, 0.5, 0.5, 1.0])
    dm = jnp.asarray([[1.0, 0.0, 0.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _check_electron_count(dm, overlap, 2.0, 1) == 0.0
    with pytest.warns(RuntimeWarning, match="Tr"):
        _check_electron_count(dm, overlap, 2.0 + 1e-5, 1)
    with pytest.raises(RuntimeError, match="electron count"):
        _check_electron_count(dm, overlap, 2.01, 1)
    # nspin 2 sums the channels; nspin 4 the real parts of uu and dd
    assert _check_electron_count(jnp.stack([dm[0], dm[0]]), overlap, 4.0, 2) == 0.0
    dm4 = jnp.stack([dm[0], dm[0], 0.3 * dm[0], 0.1 * dm[0]]).astype(jnp.complex128)
    assert _check_electron_count(dm4, overlap, 4.0, 4) == 0.0
