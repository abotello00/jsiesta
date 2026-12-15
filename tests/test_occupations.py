"""Occupation functions (``jax_siesta/scf/occupations.py``): Fermi-Dirac, Gaussian, Methfessel-Paxton, cold smearing.

Analytic identities (the smeared delta integrates to one, the occupation is its integral, the entropy makes the free
energy variational, Methfessel-Paxton integrates polynomials exactly), the Fermi-level search on random, degenerate,
gapped and non-monotone spectra, the energy extrapolated to zero width on a model metal, the density matrix with
negative occupations, and two self-consistent metal calculations: forces and stress against finite differences of
the free energy, and the width dependence of the extrapolated energy.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import hermite as nph
from scipy.integrate import simpson
from scipy.special import erfc

import jax_siesta.scf.driver as drv
import jax_siesta.scf.eigensolver as es
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.io.fdf import load_case_json
from jax_siesta.scf import occupations as oc
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent
PSEUDOS = ROOT.parent / "examples" / "pseudos"
EV_PER_K = 8.617333262e-5
BOHR_TO_ANG = 0.529177210903

KINDS = [("fd", 0), ("mp", 0), ("mp", 1), ("mp", 2), ("mp", 4), ("cold", 0)]
IDS = ["fd", "gaussian", "mp1", "mp2", "mp4", "cold"]
X = np.linspace(-14.0, 14.0, 280_001)  # quadrature grid; every function is at its limit to 1e-16 beyond |x| = 9
X_FD = np.linspace(-45.0, 45.0, 900_001)  # Fermi-Dirac tails reach 1e-16 at |x| = 37


def _f(x: np.ndarray, kind: str, order: int) -> np.ndarray:
    return np.asarray(oc.occupation(jnp.asarray(x), kind, order))


def _d(x: np.ndarray, kind: str, order: int) -> np.ndarray:
    return np.asarray(oc.smeared_delta(jnp.asarray(x), kind, order))


def _s(x: np.ndarray, kind: str, order: int) -> np.ndarray:
    return np.asarray(oc.entropy(jnp.asarray(x), kind, order))


def _cumulative_from_right(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``int_x^xmax y`` by the trapezoidal rule at every grid point."""
    seg = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])


# ---------------------------------------------------------------------------------------------------------------------
# analytic identities
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "order"), KINDS, ids=IDS)
def test_delta_integrates_to_one_and_occupation_and_entropy_are_its_integrals(kind, order, record_residuals) -> None:
    """int delta = 1; f(x) = int_x^inf delta; S(x) = int_x^inf t delta(t) dt (trapezoid on a 1e-4 grid).

    Measured: the norm to 2e-16; f and S to 1.3e-9 / 8.8e-10 (MP2) and 2.2e-9 / 1.2e-9 (MP4), the trapezoidal
    error h^2/12 delta' of the cumulative integral, smaller for the other functions. Tolerance 1e-8 (1e-9 norm).
    """
    x = X_FD if kind == "fd" else X
    d = _d(x, kind, order)
    total = float(np.trapezoid(d, x))
    f_quad = _cumulative_from_right(d, x)
    s_quad = _cumulative_from_right(x * d, x)
    sel = np.abs(x) <= 8.0
    err_f = float(np.max(np.abs(_f(x, kind, order)[sel] - f_quad[sel])))
    err_s = float(np.max(np.abs(_s(x, kind, order)[sel] - s_quad[sel])))
    record_residuals({"delta_norm": abs(total - 1.0), "f_integral": err_f, "s_integral": err_s},
                     {"delta_norm": 1e-9, "f_integral": 1e-8, "s_integral": 1e-8})  # fmt: skip
    assert abs(total - 1.0) < 1e-9 and err_f < 1e-8 and err_s < 1e-8, (total, err_f, err_s)


@pytest.mark.parametrize(("kind", "order"), KINDS, ids=IDS)
def test_entropy_makes_the_free_energy_variational(kind, order, record_residuals) -> None:
    """d(sigma S)/df = eps - mu, i.e. dS/df = x (central differences, h = 1e-5), so F = E - sigma S is stationary.

    Equivalently S'(x) = -x delta(x). Points away from the zeros of delta (where df vanishes). Measured: dS/df - x
    up to 3.6e-7 (Gaussian at x = -3.1, where delta = 7e-5 and the differences lose digits), 2.3e-9 (cold),
    below 1e-9 otherwise; S' + x delta below 1e-10. Tolerances 1e-6 and 1e-8.
    """
    pts = np.array([-3.1, -2.2, -0.9, -0.35, 0.15, 0.6, 1.05, 1.8, 2.7])
    if kind == "mp" and order >= 1:  # keep |delta| > 1e-3 so df is not a difference of near-equal numbers
        pts = pts[np.abs(_d(pts, kind, order)) > 1e-3]
    h = 1e-5
    ds = _s(pts + h, kind, order) - _s(pts - h, kind, order)
    df = _f(pts + h, kind, order) - _f(pts - h, kind, order)
    err = float(np.max(np.abs(ds / df - pts)))
    slope = (_s(pts + h, kind, order) - _s(pts - h, kind, order)) / (2 * h)
    err_d = float(np.max(np.abs(slope + pts * _d(pts, kind, order))))
    record_residuals({"dS_df_minus_x": err, "dS_dx_plus_x_delta": err_d}, {"dS_df_minus_x": 1e-6})
    assert err < 1e-6 and err_d < 1e-8, (err, err_d)


@pytest.mark.parametrize("n", range(13))
def test_hermite_recurrence_equals_numpy(n: int) -> None:
    """H_n by the recurrence equals ``numpy.polynomial.hermite.hermval`` (physicists'), relative 1e-12 on [-6, 6]."""
    x = np.linspace(-6.0, 6.0, 241)
    ref = nph.hermval(x, np.eye(n + 1)[n])
    got = np.asarray(oc.hermite(jnp.asarray(x), n))
    assert np.max(np.abs(got - ref)) <= 1e-12 * max(1.0, float(np.max(np.abs(ref))))


def test_mp_coefficients_order_zero_and_limits() -> None:
    """A_n = (-1)^n/(n! 4^n sqrt(pi)); MP order 0 is the Gaussian; limits at +-inf; ranges of f quoted in the docs."""
    for n in range(6):
        assert oc.mp_coefficient(n) == pytest.approx((-1) ** n / (math.factorial(n) * 4**n * math.sqrt(math.pi)), rel=1e-15)
    x = np.linspace(-7, 7, 1401)
    np.testing.assert_allclose(_f(x, "mp", 0), 0.5 * erfc(x), rtol=0, atol=1e-15)
    np.testing.assert_allclose(_s(x, "mp", 0), 0.5 * np.exp(-x * x) / math.sqrt(math.pi), rtol=0, atol=1e-15)
    assert oc.occupation_kind("gaussian", 3) == ("mp", 0) and oc.occupation_kind("Cold", 7) == ("cold", 0)
    for kind, order in KINDS:
        f = _f(np.array([-80.0, 80.0]), kind, order)
        s = _s(np.array([-80.0, 80.0]), kind, order)
        # (the Fermi-Dirac entropy clips f to [1e-15, 1 - 1e-15], as the eigensolver always has: S = 3.6e-14 there)
        s_floor = 4e-14 if kind == "fd" else 1e-15
        assert f[0] == pytest.approx(1.0, abs=1e-15) and abs(f[1]) < 1e-15 and np.max(np.abs(s)) < s_floor
    fine = np.linspace(-5, 5, 200_001)
    assert np.min(_f(fine, "mp", 1)) == pytest.approx(-0.0354579, abs=1e-6)
    assert np.max(_f(fine, "cold", 0)) == pytest.approx(1.0833155, abs=1e-6)
    assert np.min(_f(fine, "cold", 0)) >= 0.0
    assert np.argmax(_f(fine, "cold", 0)) == np.argmin(np.abs(fine + math.sqrt(2.0)))
    # Fermi-Dirac: the arithmetic of the eigensolver, bit for bit
    eps, mu, t = jnp.linspace(-1.0, 1.0, 101), jnp.asarray(0.13), 0.01
    assert bool(jnp.all(es._fermi_dirac(eps, mu, t) == oc.occupation((eps - mu) / jnp.maximum(t, 1e-8), "fd")))
    with pytest.raises(ValueError, match="not known"):
        oc.canonical_occupation("fermi")
    with pytest.raises(ValueError, match="mp_order"):
        SCFConfig(occupation_function="mp", mp_order=-1)
    assert SCFConfig(occupation_function="MP").occupation_function == "mp"


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_methfessel_paxton_integrates_polynomials_exactly(order: int, record_residuals) -> None:
    """int P(x) delta_N(x) dx = P(0) for every degree <= 2N+1; the electron count of a polynomial density of states
    is exact (no width dependence) up to degree 2N, and the first degree beyond is not.

    Density of states D(e) = sum_j c_j (e/6)^j on [-6, 6] (in units of sigma, edges 6 sigma from mu = 0, where
    the smeared step is 1 or 0 to 2e-17), count by Simpson's rule on a 1e-4 grid. Measured residuals: moments
    1.2e-15, counts 2.1e-13 (N = 4).
    Tolerance 1e-9; D = e^(2N+1) misses by m_(2N+2)/(2N+2) (0.25, 0.19, 0.31, 0.82, 2.95 for N = 0..4).
    """
    rng = np.random.default_rng(order)
    d = _d(X, "mp", order)
    worst = 0.0
    for deg in range(2 * order + 2):
        coeff = rng.normal(size=deg + 1)
        worst = max(worst, abs(float(np.trapezoid(np.polyval(coeff, X) * d, X)) - coeff[-1]))
    lead = abs(float(np.trapezoid(X ** (2 * order + 2) * d, X)))
    e = np.linspace(-6.0, 6.0, 120_001)
    f = _f(e, "mp", order)
    worst_count = 0.0
    for deg in range(2 * order + 1):
        coeff = rng.normal(size=deg + 1)
        exact = 6.0 * float(np.polyval(np.polyint(coeff), 0.0) - np.polyval(np.polyint(coeff), -1.0))
        worst_count = max(worst_count, abs(float(simpson(np.polyval(coeff, e / 6.0) * f, x=e)) - exact))
    miss = abs(float(simpson(e ** (2 * order + 1) * f, x=e)) + 6.0 ** (2 * order + 2) / (2 * order + 2))
    assert miss == pytest.approx(abs(lead) / (2 * order + 2), rel=1e-6)
    record_residuals({"moments": worst, "count": worst_count}, {"moments": 1e-9, "count": 1e-9})
    assert worst < 1e-9 and worst_count < 1e-9 and lead > 1e-3 and miss > 1e-3, (worst, worst_count, lead, miss)


def test_cold_smearing_moments() -> None:
    """Cold smearing: first and second moments vanish, the third is 1/sqrt(2) (so the free energy error is O(sigma^3))."""
    d = _d(X, "cold", 0)
    m = [float(np.trapezoid(X**k * d, X)) for k in range(4)]
    assert abs(m[0] - 1.0) < 1e-12 and abs(m[1]) < 1e-12 and abs(m[2]) < 1e-12
    assert m[3] == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-10)


# ---------------------------------------------------------------------------------------------------------------------
# Fermi level
# ---------------------------------------------------------------------------------------------------------------------


def _count(ev: np.ndarray, w: np.ndarray, mu: float, sigma: float, g: float, kind: str, order: int) -> float:
    return float(np.sum(w[:, None] * g * _f((ev - mu) / sigma, kind, order)))


def _spectra() -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
    """(name, eigenvalues (k, n), weights, N, g): random, degenerate at E_F, gapped, a single k-point."""
    rng = np.random.default_rng(7)
    out = []
    ev = np.sort(rng.uniform(-1.0, 1.0, size=(10, 30)), axis=1)
    w = rng.uniform(0.5, 1.5, size=10)
    out.append(("random", ev, w / w.sum(), 23.4, 2.0))
    deg = np.sort(np.concatenate([rng.uniform(-1.0, -0.1, size=(6, 10)), np.full((6, 4), 0.0),
                                  rng.uniform(0.1, 1.0, size=(6, 10))], axis=1), axis=1)  # fmt: skip
    out.append(("degenerate_at_EF", deg, np.full(6, 1.0 / 6.0), 23.0, 2.0))  # 10 full bands + 1.5 of 4 degenerate
    gap = np.sort(np.concatenate([rng.uniform(-1.0, -0.4, size=(8, 6)), rng.uniform(0.4, 1.0, size=(8, 6))], axis=1), axis=1)
    out.append(("gapped", gap, np.full(8, 0.125), 6.0, 1.0))
    out.append(("one_k", np.sort(rng.uniform(-0.5, 0.5, size=(1, 12)), axis=1), np.ones(1), 7.3, 1.0))
    return out


@pytest.mark.parametrize(("kind", "order"), KINDS, ids=IDS)
@pytest.mark.parametrize("sigma", [1e-3, 0.02, 0.2])
def test_fermi_level_meets_the_electron_count(kind, order, sigma, record_residuals) -> None:
    """|N(mu) - N| <= 1e-10 N for random, degenerate-at-E_F, gapped and one-k-point spectra (and the returned
    count error is that residual). Measured worst: 2.6e-15 N (MP1, sigma = 1e-3)."""
    worst = 0.0
    for name, ev, w, n, g in _spectra():
        mu, err = oc.fermi_level(jnp.asarray(ev), jnp.asarray(w), n, sigma, g, kind, order)
        resid = _count(ev, w, float(mu), max(sigma, 1e-8), g, kind, order) - n
        assert abs(float(err) - resid) < 1e-12, name
        worst = max(worst, abs(resid) / n)
        if name == "gapped":  # the Fermi level lies in the gap
            assert float(np.max(ev[ev < 0])) < float(mu) < float(np.min(ev[ev > 0])), (name, float(mu))
        if name == "degenerate_at_EF" and sigma <= 0.02:
            assert abs(float(mu)) < 10 * sigma, (name, float(mu))
    record_residuals({"count_relative": worst}, {"count_relative": 1e-10})
    assert worst <= 1e-10, worst


def _counts(ev: np.ndarray, mus: np.ndarray, sigma: float, kind: str, order: int) -> np.ndarray:
    """Electron count (one k-point, g = 1) at every Fermi level of ``mus``, vectorised."""
    return _f((ev.reshape(-1)[None, :] - mus[:, None]) / sigma, kind, order).sum(axis=1)


def test_fermi_level_with_a_non_monotone_count_picks_the_root_nearest_the_gaussian_one(record_residuals) -> None:
    """MP order 1 with two levels at 0 and 2.8 sigma (g = 1) and N = 0.99: N(mu) is not monotone and crosses N
    three times (mu = 0.837, 1.550, 1.810 sigma; the Gaussian root is 1.337 sigma). The search returns the root
    nearest the Gaussian one (1.550), with the count met to 1e-10 N; a plain bisection over the spectrum ends at
    0.837 sigma, the root next to the lower bracket. (Two roots closer than the scan spacing, sigma/6, are not
    resolved and the next root is taken: a documented limit.)
    """
    sigma = 0.05
    ev, w, n = np.array([[0.0, 2.8 * sigma]]), np.ones(1), 0.99
    grid = np.linspace(-0.2, 0.35, 550_001)
    vals = _counts(ev, grid, sigma, "mp", 1) - n
    roots = grid[:-1][np.diff(np.sign(vals)) != 0]
    assert len(roots) == 3 and np.any(np.diff(vals) > 0) and np.any(np.diff(vals) < 0)
    mu, err = oc.fermi_level(jnp.asarray(ev), jnp.asarray(w), n, sigma, 1.0, "mp", 1)
    mu_g, _ = oc.fermi_level(jnp.asarray(ev), jnp.asarray(w), n, sigma, 1.0, "mp", 0)
    nearest = roots[np.argmin(np.abs(roots - float(mu_g)))]
    record_residuals({"count": abs(float(err)), "root_offset": abs(float(mu) - nearest)})
    assert abs(float(err)) <= 1e-10 * n and abs(float(mu) - nearest) < 2e-6, (float(mu), roots, float(mu_g))
    assert abs(nearest / sigma - 1.550) < 1e-3
    lo, hi = -21.0, 22.0  # plain bisection, as for a monotone count
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _counts(ev, np.array([mid]), sigma, "mp", 1)[0] < n else (lo, mid)
    plain = 0.5 * (lo + hi)
    record_residuals({"plain_bisection_sigma": plain / sigma})
    assert np.min(np.abs(roots - plain)) < 1e-6 and abs(plain - nearest) > 0.2 * sigma, (plain / sigma, roots / sigma)
    # cold smearing, two levels 2.8 sigma apart, N = 1.09: also several roots; the count is met
    mu_c, err_c = oc.fermi_level(jnp.asarray(ev), jnp.asarray(w), 1.09, sigma, 1.0, "cold", 0)
    assert abs(float(err_c)) <= 1e-10 * 1.09


def test_driver_warns_when_the_count_is_not_met() -> None:
    """``run_scf``'s check of the Fermi-level search: silent at 1e-12 N, a RuntimeWarning at 1e-6 N."""
    fake = es.KSStates(*([jnp.zeros(1)] * 7), fermi_spin_ha=jnp.zeros(1), count_error=jnp.asarray(1e-12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drv._check_occupation_count(fake, 8.0, ("mp", 1))
    with pytest.warns(RuntimeWarning, match="electron count off by"):
        drv._check_occupation_count(fake._replace(count_error=jnp.asarray(8e-6)), 8.0, ("mp", 1))


# ---------------------------------------------------------------------------------------------------------------------
# extrapolation to zero width on a model metal
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "order", "p"), [("fd", 0, 2), ("mp", 0, 2), ("mp", 1, 4), ("mp", 2, 6), ("cold", 0, 3)],
                         ids=["fd", "gaussian", "mp1", "mp2", "cold"])  # fmt: skip
def test_extrapolated_energy_removes_the_leading_width_dependence(kind, order, p, record_residuals) -> None:
    """One-dimensional tight-binding metal e(k) = -2 cos k, 4000 k-points, filling 0.3, exact E_0 = -2 sin(0.3 pi)/pi.

    E - E_0 and F - E_0 scale as sigma^p (p = 2 Fermi-Dirac and Gaussian, 2N+2 Methfessel-Paxton, 3 cold), with
    F - E_0 = -(E - E_0)/(p - 1); E_0 = (E + (p-1) F)/p removes that term. Measured log-log slopes between
    sigma = 0.025 and 0.05: E and F 2.00/2.00 (FD), 2.00 (Gaussian), 4.01 (MP1), 6.03 (MP2), 3.07/3.05 (cold); the
    extrapolated energy 4.09, 4.01, 6.02, 8.06, 4.13. At sigma = 0.05 |E_0 - exact| / |F - exact| is 0.0026
    (FD), 0.0027 (MP1), 0.022 (cold). Tolerances: slopes within 0.15 of p, E_0 slope above p + 0.8, the ratio
    below 0.05.
    """
    n = 4000
    eps = -2.0 * np.cos(2.0 * np.pi * (np.arange(n) + 0.5) / n)
    nu = 0.3
    exact = -2.0 * math.sin(math.pi * nu) / math.pi
    rows = []
    for sigma in (0.025, 0.05):
        mu, err = oc.fermi_level(jnp.asarray(eps[None, :]), jnp.asarray([1.0 / n]), nu, sigma, 1.0, kind, order)
        assert abs(float(err)) < 1e-12
        x = (eps - float(mu)) / sigma
        e_band = float(np.sum(_f(x, kind, order) * eps)) / n
        free = e_band - sigma * float(np.sum(_s(x, kind, order))) / n
        rows.append((sigma, e_band - exact, free - exact, oc.extrapolated_energy(e_band, free, kind, order) - exact))
    r = np.array(rows)
    slope = [float(np.log(abs(r[1, c]) / abs(r[0, c])) / np.log(2.0)) for c in (1, 2, 3)]
    ratio = abs(r[1, 3]) / abs(r[1, 2])
    record_residuals({"slope_E": slope[0], "slope_F": slope[1], "slope_E0": slope[2], "ratio_E0_F": ratio},
                     {"ratio_E0_F": 0.05})  # fmt: skip
    assert abs(slope[0] - p) < 0.15 and abs(slope[1] - p) < 0.15, slope
    assert slope[2] > p + 0.8 and ratio < 0.05, (slope, ratio)
    assert oc.extrapolation_weights(kind, order) == pytest.approx((1.0 / p, (p - 1.0) / p))


# ---------------------------------------------------------------------------------------------------------------------
# density matrix with negative occupations
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def si2():  # type: ignore[no-untyped-def]
    """Bulk Si, 2 atoms, fixture basis, 60 Ry: ``(config, basis, pattern, two_center)``."""
    case = load_case_json(ROOT / "manifests" / "cases" / "si_bulk" / "case.json")
    structure = case["structure"]
    config = replace(case["config"], mesh_cutoff_ry=60.0, xc_functional="LDA")
    loader = PSMLBasisLoader()
    basis = loader.build_basis(structure, {"Si": loader.load_species("Si", str(ROOT / "fixtures" / "psml" / "Si.psml"))})
    pattern = build_sparse_pattern(structure, basis)
    tc = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    return config, basis, pattern, tc


def test_density_matrix_with_negative_occupations_equals_numpy(si2, record_residuals) -> None:
    """MP order 1 at sigma = 0.05 Ha on bulk Si at Gamma: some w f are negative; the sparse D and E equal NumPy's
    sum_n w f c c^T and sum_n w f e c c^T gathered on the edges, Tr[D S] = N, and the band subset with fallback
    keeps every band with |f| > 1e-14 (negative ones included).

    Measured: D and E agree to 1.2e-16 and 1.3e-16 (relative), Tr[D S] - N = 3.6e-15. Tolerances 1e-12 and 1e-10.
    """
    _, basis, pattern, tc = si2
    kmesh = drv.build_monkhorst_pack_mesh((1, 1, 1))
    h = drv.build_h0_sparse(tc, 1)
    n_el = float(basis.total_valence_electrons)
    solver = es.GeneralizedEigenSolver()
    st = solver.eigen_states(h, tc.overlap, pattern, kmesh, n_el, 0.05, 1, occupation=("mp", 1))
    w = np.asarray(st.w_occ)[0, 0, 0]
    c = np.asarray(st.evecs)[0, 0, 0]
    assert np.min(w) < -1e-4  # negative occupations present
    dm, edm = solver.density_from_states(st, pattern, kmesh, 1, signed=True)
    ev = np.asarray(st.evals)[0, 0, 0]
    d_dense = np.real((c * w) @ c.conj().T)
    e_dense = np.real((c * (w * ev)) @ c.conj().T)
    rows, cols = np.asarray(pattern.src_orb), np.asarray(pattern.dst_unit_orb)
    err_d = float(np.max(np.abs(np.asarray(dm)[0] - d_dense[rows, cols])) / np.max(np.abs(d_dense)))
    err_e = float(np.max(np.abs(np.asarray(edm)[0] - e_dense[rows, cols])) / np.max(np.abs(e_dense)))
    trace = float(jnp.sum(dm[0] * tc.overlap)) - n_el
    record_residuals({"dm_rel": err_d, "edm_rel": err_e, "trace": abs(trace)}, {"dm_rel": 1e-12, "trace": 1e-10})
    assert err_d < 1e-12 and err_e < 1e-12 and abs(trace) < 1e-10, (err_d, err_e, trace)
    assert abs(float(st.count_error)) < 1e-10 * n_el
    # band_max_occ is |f|: the fallback keeps negative occupations
    occ = np.abs(w / np.asarray(kmesh.weights)[0] / 2.0)
    np.testing.assert_allclose(np.asarray(st.band_max_occ), occ, rtol=0, atol=1e-15)
    first_negative = int(np.argmax(w < 0))
    assert drv._bands_to_keep(st.band_max_occ, first_negative) == pattern.n_orb
    # the square-root path on the same states would be wrong (NaN) - the solve chooses the signed one for MP >= 1
    dm_sqrt, _ = solver.density_from_states(st, pattern, kmesh, 1, signed=False)
    assert not np.all(np.isfinite(np.asarray(dm_sqrt)))
    dm_solve, _, mu, _, _ = solver.solve(h, tc.overlap, pattern, kmesh, n_el, 0.05, 1, occupation=("mp", 1))
    assert float(jnp.max(jnp.abs(dm_solve - dm))) < 1e-14 and abs(float(mu) - float(st.fermi_ha)) == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# self-consistent metals
# ---------------------------------------------------------------------------------------------------------------------


def _h2_cell(cell: np.ndarray, pos: np.ndarray):  # type: ignore[no-untyped-def]
    return make_structure(cell, ["H", "H"], pos)  # Angstrom


H2_CELL = np.diag([2.4, 2.4, 4.8])  # Angstrom
H2_POS = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 2.6]])


@pytest.mark.parametrize("occ", ["mp", "cold"])
def test_forces_and_stress_are_derivatives_of_the_free_energy(occ: str, record_residuals) -> None:
    """Two H atoms in a 2.4 x 2.4 x 4.8 Ang cell (a metal), SZ, LDA, k 4 x 4 x 2, smearing 0.2 eV, mesh fixed at the
    one of the first run: the z force on atom 2 equals -dF/dz (central difference, 1e-3 Ang) and sigma_zz equals
    (1/V) dF/de_zz (strain +-1e-3), F = E - sigma S with the generalised entropy.

    Measured: force residual 6.7e-7 eV/Ang (MP1) and 7.3e-6 (cold) against a force of about 0.3 eV/Ang; stress
    residual 3.7e-6 and 1.8e-6 eV/Ang^3. The derivative of the entropy term itself, d(sigma S)/dz, is checked to
    be far larger than the residual, so an entropy of the wrong sign (as SIESTA's for cold smearing) would fail.
    Tolerances 3e-5 eV/Ang and 5e-5 eV/Ang^3.
    """
    base = Calculation.from_structure(
        _h2_cell(H2_CELL, H2_POS), pseudo_dir=PSEUDOS, basis="SZ", k_grid=(4, 4, 2), xc_functional="LDA_PZ",
        mesh_cutoff_ry=80.0, electronic_temperature_k=0.2 / EV_PER_K, occupation_function=occ, mp_order=1,
        d_tol=1e-10, h_tol_ha=1e-10, e_tol_ha=1e-12,
    )
    res = base.run()
    base = base.with_config(mesh_shape=tuple(int(n) for n in res.mesh_shape))
    assert res.converged and res.frontier_levels().metallic
    assert abs(res.energies_ev["entropy_term"]) > 1e-4  # the entropy term is part of F
    h = 1e-3
    dz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, h]])
    r_p = base.with_structure(_h2_cell(H2_CELL, H2_POS + dz)).run(compute_forces_stress=False)
    r_m = base.with_structure(_h2_cell(H2_CELL, H2_POS - dz)).run(compute_forces_stress=False)
    force_fd = -(r_p.free_energy_ev - r_m.free_energy_ev) / (2.0 * h)
    d_ts = (r_p.energies_ev["entropy_term"] - r_m.energies_ev["entropy_term"]) / (2.0 * h)
    eps = 1e-3
    strain = np.diag([1.0, 1.0, 1.0 + eps])
    s_p = base.with_structure(_h2_cell(H2_CELL @ strain, H2_POS @ strain)).run(compute_forces_stress=False).free_energy_ev
    strain = np.diag([1.0, 1.0, 1.0 - eps])
    s_m = base.with_structure(_h2_cell(H2_CELL @ strain, H2_POS @ strain)).run(compute_forces_stress=False).free_energy_ev
    stress_fd = (s_p - s_m) / (2.0 * eps) / float(np.linalg.det(H2_CELL))
    err_f = abs(float(res.forces_ev_ang[1, 2]) - force_fd)
    err_s = abs(float(res.stress_ev_ang3[2, 2]) - stress_fd)
    record_residuals({"force_fd_ev_ang": err_f, "stress_fd_ev_ang3": err_s, "d_entropy_term_dz": abs(d_ts)},
                     {"force_fd_ev_ang": 3e-5, "stress_fd_ev_ang3": 5e-5})  # fmt: skip
    assert abs(force_fd) > 0.1 and err_f < 3e-5, (res.forces_ev_ang[1], force_fd)
    assert err_s < 5e-5, (res.stress_ev_ang3[2, 2], stress_fd)
    assert abs(2.0 * d_ts) > 10.0 * max(err_f, 1e-6), (d_ts, err_f)


def test_extrapolated_energy_depends_less_on_the_width_than_the_free_energy(record_residuals) -> None:
    """Simple cubic H (a = 2.4 Ang, one band, a metal), SZ, LDA, k 20^3, widths 0.05, 0.1, 0.2, 0.3 eV.

    Spread (max - min over the four widths) measured: Fermi-Dirac F 5.62e-2 eV, E 5.43e-2, E_0 9.9e-4;
    MP1 E_0 1.30e-4 (F 1.07e-4, E 3.23e-4); cold E_0 2.97e-4 (F 1.77e-4, E 5.36e-4); Gaussian E_0 1.08e-4.
    At this k-mesh the residual spread of the MP and cold energies is set by the k-sampling (it does not
    fall monotonically with the width). Test: E_0 of MP1 and of cold smearing vary less than 0.02 of the
    Fermi-Dirac free energy, and all E_0 agree with each other to 1e-3 eV at 0.1 eV.
    """
    base = Calculation.from_structure(
        make_structure(np.eye(3) * 2.4, ["H"], [[0.0, 0.0, 0.0]]), pseudo_dir=PSEUDOS, basis="SZ",
        k_grid=(20, 20, 20), xc_functional="LDA_PZ", mesh_cutoff_ry=80.0, d_tol=1e-9, h_tol_ha=1e-9,
    )
    widths = (0.05, 0.1, 0.2, 0.3)
    table: dict[str, list[tuple[float, float, float]]] = {}
    for occ in ("fd", "mp", "cold"):
        for s in widths:
            r = base.with_config(electronic_temperature_k=s / EV_PER_K, occupation_function=occ).run(compute_forces_stress=False)
            assert r.converged
            table.setdefault(occ, []).append((r.energy_ev, r.free_energy_ev, r.energy_extrapolated_ev))
    spread = {occ: np.ptp(np.array(rows), axis=0) for occ, rows in table.items()}
    record_residuals({"fd_F": spread["fd"][1], "fd_E0": spread["fd"][2], "mp1_E0": spread["mp"][2], "cold_E0": spread["cold"][2]})
    assert spread["mp"][2] < 0.02 * spread["fd"][1] and spread["cold"][2] < 0.02 * spread["fd"][1], spread
    at_01 = [table[occ][1][2] for occ in ("fd", "mp", "cold")]
    assert np.ptp(at_01) < 1e-3, at_01


# ---------------------------------------------------------------------------------------------------------------------
# SIESTA
# ---------------------------------------------------------------------------------------------------------------------

_SC_H_FDF = """SystemLabel h
%block ChemicalSpeciesLabel
  1 1 H
%endblock ChemicalSpeciesLabel
LatticeConstant 2.4 Ang
%block LatticeVectors
  1.0 0.0 0.0
  0.0 1.0 0.0
  0.0 0.0 1.0
%endblock LatticeVectors
AtomicCoordinatesFormat Fractional
%block AtomicCoordinatesAndAtomicSpecies
  0.0 0.0 0.0 1
%endblock AtomicCoordinatesAndAtomicSpecies
PAO.BasisSize SZ
XC.Functional LDA
XC.Authors PZ
MeshCutoff 80 Ry
ElectronicTemperature 0.2 eV
%block kgrid.MonkhorstPack
 12 0 0 0.0
 0 12 0 0.0
 0 0 12 0.0
%endblock kgrid.MonkhorstPack
SCF.DM.Tolerance 1e-7
SCF.H.Tolerance 1e-6 eV
"""


@pytest.mark.frozen_reference("h_sc_occupations")
@pytest.mark.parametrize("occ", ["FD", "MP", "Cold"])
def test_occupation_functions_against_siesta(occ: str, tmp_path: Path, record_residuals) -> None:
    """Simple cubic H (2.4 Ang, SZ, LDA, k 12^3, 0.2 eV, ``OccupationFunction`` FD / MP / Cold) in SIESTA 5.4.2 and in
    jsiesta with SIESTA's basis (``User.Basis T`` with the ``H.ion.xml`` SIESTA wrote) on the same 16^3 mesh.

    Measured: Total differs by 1.8e-5 eV and the Fermi level by 1.5e-5 eV for all three; FreeEng - Total agrees to
    2.5e-7 eV (FD) and 9.0e-7 eV (MP, -5.1e-4 eV); for Cold SIESTA's FreeEng - Total is +3.16e-4 eV and jsiesta's
    -3.16e-4 eV: SIESTA's ``enpy`` has the opposite sign of the variational cold entropy (see
    ``jax_siesta.scf.occupations``), so the test checks that the two are opposite (measured 2.1e-7 eV). Tolerances: 1e-4 eV
    for Total and the Fermi level, 1e-5 eV for the entropy term.
    """
    import re

    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    fdf = _SC_H_FDF + f"OccupationFunction {occ}\n"
    (tmp_path / "h.fdf").write_text(fdf)
    (tmp_path / "H.psml").write_bytes((PSEUDOS / "H.psml").read_bytes())
    out = run_siesta_directory(tmp_path, "h.fdf", timeout=600, reference=f"h_sc_occupations/{occ}").read_text()
    num = r"([-+0-9.eE]+)"
    e_s = float(re.findall(r"siesta:\s+Total =\s+" + num, out)[-1])
    f_s = float(re.findall(r"siesta: FreeEng =\s+" + num, out)[-1])
    mu_s = float(re.findall(r"siesta:\s+Fermi =\s+" + num, out)[-1])
    run = tmp_path / "js"
    run.mkdir()
    (run / "h.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [16 16 16]\n")
    for name in ("H.psml", "H.ion.xml"):
        (run / name).write_bytes((tmp_path / name).read_bytes())
    res = Calculation.from_fdf(run / "h.fdf").run(compute_forces_stress=False)
    ts_js, ts_s = res.free_energy_ev - res.energy_ev, f_s - e_s
    sign = -1.0 if occ == "Cold" else 1.0
    resid = {"total_ev": abs(res.energy_ev - e_s), "fermi_ev": abs(res.fermi_level_ev - mu_s),
             "entropy_term_ev": abs(ts_js - sign * ts_s)}  # fmt: skip
    tol = {"total_ev": 1e-4, "fermi_ev": 1e-4, "entropy_term_ev": 1e-5}
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
    assert abs(ts_s) > 1e-4  # a metal: the entropy term is resolved
