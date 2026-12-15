"""On-site kinetic matrix elements by radial quadrature (D-088): exact cases, SIESTA's tables, and the basis gradient.

A function confined to a sphere has a kink at its radius, so the Fourier-Bessel integrand of the kinetic energy decays
only as :math:`k^{-2}` and the C++ sum, which stops at :math:`k = 60` inverse Bohr, missed up to 0.32 meV of an on-site
element (V 3s). The on-site elements are now :math:`\\tfrac12\\int (R_a' R_b' r^2 + l(l+1) R_a R_b)\\,dr` plus the term of
a function that does not vanish at its radius (a tangent of the basis gradient). Checked here: closed forms of the
particle in a sphere (exact), SIESTA's own tables against an independent quadrature on SIESTA's grids (external data,
own quadrature), and the tangent elements against central differences of the on-site element (self-consistency).
"""

from __future__ import annotations

import lzma
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from jax_siesta.core.types import HARTREE_TO_EV
from jax_siesta.integrals.two_center import _eval_st_subset, onsite_kinetic_radial
from jax_siesta.species.basis_grad import ContinuousShell, atom_reference, continuous_species
from jax_siesta.species.psml import PSMLBasisLoader

_ROOT = Path(__file__).resolve().parents[1]
_BASIS = _ROOT / "tests" / "fixtures" / "references" / "siesta" / "basis"
_ZEROS = {0: np.pi, 1: 4.493409457909064, 2: 5.763459196894550}  # first zeros of j0, j1, j2


def _sphere_table(l_val: int, rc: float, r: np.ndarray) -> np.ndarray:
    """Ground state of angular momentum ``l_val`` in a hard sphere of radius ``rc`` (zero outside), normalised."""
    x = _ZEROS[l_val] * r / rc
    xs = np.maximum(x, 1e-3)
    j = {0: np.sin(xs) / xs, 1: np.sin(xs) / xs**2 - np.cos(xs) / xs, 2: (3 / xs**2 - 1) * np.sin(xs) / xs - 3 * np.cos(xs) / xs**2}[l_val]
    series = {0: 1 - x**2 / 6, 1: x / 3 - x**3 / 30, 2: x**2 / 15 - x**4 / 210}[l_val]
    f = np.where(r < rc, np.where(x < 1e-3, series, j), 0.0)
    fine = np.linspace(0.0, rc, 200001)
    xf = np.maximum(_ZEROS[l_val] * fine / rc, 1e-12)
    jf = {0: np.sin(xf) / xf, 1: np.sin(xf) / xf**2 - np.cos(xf) / xf, 2: (3 / xf**2 - 1) * np.sin(xf) / xf - 3 * np.cos(xf) / xf**2}[l_val]
    return f / np.sqrt(np.trapezoid(jf**2 * fine**2, fine))


def _onsite(r_max: float, rcut: np.ndarray, l_arr: np.ndarray, vals: np.ndarray, pairs: list[tuple[int, int]], vec: np.ndarray | None = None):  # type: ignore[no-untyped-def]
    """S and T of the given pairs of radial functions (m = 0) through the production entry ``_eval_st_subset``."""
    sh1 = np.array([a for a, _ in pairs], dtype=np.int32)
    sh2 = np.array([b for _, b in pairs], dtype=np.int32)
    m0 = np.zeros(len(pairs), dtype=np.int32)
    vec = np.zeros((len(pairs), 3)) if vec is None else vec
    s, t, _, _ = _eval_st_subset(
        vals.shape[1], np.full(vals.shape[0], r_max), np.asarray(rcut, dtype=np.float64), np.asarray(l_arr, dtype=np.int32),
        np.ascontiguousarray(vals, dtype=np.float64), sh1, m0, sh2, m0, vec,
    )  # fmt: skip
    return s, t


def test_particle_in_a_sphere_closed_form() -> None:
    """s, p, d ground states of a hard sphere (radius between table nodes): T = (x_l / r_c)^2 / 2 to 1e-10 relative.

    The hard wall is the largest kink a confined function can have; the Fourier-Bessel sum (``vec`` 1e-3 Bohr off the
    centre, still the C++ route) misses 2.7e-3, 5.5e-3 and 9.0e-3 Ha of it. Measured with the radial quadrature: 2e-14
    relative. The overlap (Fourier-Bessel, unchanged) is 1 to 1.7e-6 (trapezoid rule across the wall).
    """
    rc, r_max, n = 2.7003, 3.0, 3001  # nodes 0.001 Bohr apart, radius 0.0003 Bohr past a node
    r = np.linspace(0.0, r_max, n)
    vals = np.stack([_sphere_table(l_val, rc, r) for l_val in (0, 1, 2)])
    exact = np.array([0.5 * (_ZEROS[l_val] / rc) ** 2 for l_val in (0, 1, 2)])
    s, t = _onsite(r_max, np.full(3, rc), np.arange(3), vals, [(0, 0), (1, 1), (2, 2)])
    np.testing.assert_allclose(t, exact, rtol=1e-10)
    np.testing.assert_allclose(s, 1.0, atol=5e-6)
    _, t_fb = _onsite(r_max, np.full(3, rc), np.arange(3), vals, [(0, 0), (1, 1), (2, 2)], vec=np.array([[0.0, 0.0, 1e-3]] * 3))
    assert np.all(exact - t_fb > 1e-3), exact - t_fb


def test_onsite_elements_are_diagonal_in_m_and_offsite_ones_unchanged() -> None:
    """On-site elements between different m of one l are zero; an element 1e-3 Bohr off-site keeps the Fourier-Bessel value."""
    rc, r_max, n = 2.7, 3.0, 3001
    r = np.linspace(0.0, r_max, n)
    vals = np.ascontiguousarray(np.stack([_sphere_table(0, rc, r), _sphere_table(1, rc, r)]))
    sh = np.array([1, 1], dtype=np.int32)
    _, t, _, _ = _eval_st_subset(
        n, np.full(2, r_max), np.full(2, rc), np.array([0, 1], dtype=np.int32), vals, sh, np.array([-1, -1], dtype=np.int32),
        sh, np.array([0, -1], dtype=np.int32), np.zeros((2, 3)),
    )  # fmt: skip
    assert t[0] == 0.0
    assert abs(t[1] - 0.5 * (_ZEROS[1] / rc) ** 2) < 1e-9


def _raw_orbitals(path: Path) -> list[tuple[int, int, int, np.ndarray, np.ndarray]]:
    """``(n, l, zeta, r, R)`` of every orbital of a SIESTA ``.ion.xml``, on SIESTA's own grid (R, not R / r^l)."""
    root = ET.fromstring(path.read_bytes())
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    out = []
    for orb in root.findall("paos/orbital"):
        data = np.fromstring(orb.findtext("radfunc/data") or "", sep=" ").reshape(-1, 2)
        l_val = int(orb.attrib["l"])
        out.append((int(orb.attrib["n"]), l_val, int(orb.attrib["z"]), data[:, 0], data[:, 1] * data[:, 0] ** l_val))
    return out


def _reference_kinetic(ra: np.ndarray, fa: np.ndarray, rb: np.ndarray, fb: np.ndarray, l_val: int) -> float:
    """Independent quadrature: quintic splines on SIESTA's own grids, 12-point Gauss-Legendre on the shorter grid."""
    if ra[-1] > rb[-1]:
        ra, fa, rb, fb = rb, fb, ra, fa
    sa, sb = make_interp_spline(ra, fa, k=5), make_interp_spline(rb, fb, k=5)
    x, w = np.polynomial.legendre.leggauss(12)
    half = 0.5 * np.diff(ra)
    q = (0.5 * (ra[1:] + ra[:-1]))[:, None] + half[:, None] * x[None, :]
    ww = half[:, None] * w[None, :]
    return 0.5 * float(np.sum(ww * (sa(q, 1) * sb(q, 1) * q**2 + l_val * (l_val + 1) * sa(q) * sb(q))))


# (label, psml in examples/pseudos, frozen table of the SIESTA parity cases)
_SIESTA_TABLES = [
    ("V", "V.afe71a5797d4cc92"),  # 3s 3p semicore, SZP (v_bcc_szp)
    ("Sr", "Sr.721175566cbaeb27"),  # 4s 4p semicore, DZP (sro_rocksalt_dzp)
    ("O", "O.4c794796e46b71c5"),  # DZP (o2_triplet_dzp)
    ("C", "C.9595eef03d9e0881"),  # DZP (c_diamond_dzp)
]


@pytest.mark.parametrize(("element", "table"), _SIESTA_TABLES)
def test_siesta_tables_against_an_independent_quadrature(element: str, table: str, tmp_path: Path) -> None:
    """Every on-site element of equal l (first and second zeta included) of SIESTA's tables, through the species loader.

    The reference integrates SIESTA's tables on SIESTA's grids with quintic splines; the loader resamples them with cubic
    splines on a common grid. SIESTA's tables bend to zero before their last node (V 3s: the inner points extrapolate to
    -7e-5 at r_c), so the interpolant matters at the 0.01 meV level: the bound is 0.04 meV per element. Measured
    (largest per species, meV): V 0.017 (3s), Sr 0.010 (4s), O 1e-4, C 0.004. The Fourier-Bessel route missed 0.315
    (V 3s), 0.202 (V 3p), 0.136 (Sr 4s), 0.113 (Sr 5s second zeta), 0.267 (O 3d), 0.083 (C 3d); between
    different zetas or shells it was already within 0.004 meV (new: 1e-4).
    """
    (tmp_path / f"{element}.psml").write_bytes((_ROOT / "examples" / "pseudos" / f"{element}.psml").read_bytes())
    (tmp_path / f"{element}.ion.xml").write_bytes(lzma.decompress((_BASIS / f"{table}.ion.xml.xz").read_bytes()))
    sp = PSMLBasisLoader().load_species(element, str(tmp_path / f"{element}.psml"))
    raw = _raw_orbitals(tmp_path / f"{element}.ion.xml")
    assert [(n, l_val) for n, l_val, *_ in raw] == list(zip(sp.pao_n, sp.pao_l, strict=True))
    pairs = [(a, b) for a in range(len(raw)) for b in range(a, len(raw)) if raw[a][1] == raw[b][1]]
    _, t = _onsite(float(sp.pao_r[-1]), np.asarray(sp.pao_rcut), np.asarray(sp.pao_l), np.asarray(sp.pao_values), pairs)
    for (a, b), t_ab in zip(pairs, t, strict=True):
        ref = _reference_kinetic(raw[a][3], raw[a][4], raw[b][3], raw[b][4], raw[a][1])
        assert abs(t_ab - ref) * HARTREE_TO_EV < 4e-5, (element, a, b, (t_ab - ref) * HARTREE_TO_EV)


def test_tangent_elements_are_the_derivative_of_the_onsite_kinetic_energy() -> None:
    """Si DZP of the continuous generator: T(dR_a, R_b) + T(R_a, dR_b) against central differences of T_ab, all parameters.

    The energy uses the orbitals splined through the zero at their radius. A tangent along a cut-off radius does not
    vanish there (dR/dr_c = -R'(r_c)); taken with its end open (``vanishes=False``), the end term of
    :func:`onsite_kinetic_radial` supplies the derivative of the upper limit, 0.5 R'(r_c)^2 r_c^2 (4.5e-5 Ha for 3s,
    1.6e-5 Ha for the 3d polarisation orbital). A tangent forced to zero at the radius, as in the first fix of D-088
    (whose basis gradient missed by 1 %), gets the 3s element wrong by that amount: asserted as well. Measured, h = 1e-3:
    3.2e-7 Ha (3s r_c1), 2.9e-6 Ha (3s r_c2, an element of 0.95 Ha/Bohr), <= 1.5e-7 otherwise, nine times more at
    h = 3e-3 (the error of the difference); the bound is 1e-5 of the largest derivative of each parameter.
    """
    atom = atom_reference(
        _ROOT / "tests" / "fixtures" / "psml" / "Si.psml", (ContinuousShell(3, 0, 2), ContinuousShell(3, 1, 2, n_polarization=1)), xc="PBE"
    )
    theta = np.array([5.406, 3.795, 10.0, 2.5, 6.693, 4.808, 10.0, 3.0])
    sp0, tan = continuous_species(atom, theta, with_tangents=True)
    assert tan is not None
    l_arr, rcut, r_max = np.asarray(sp0.pao_l), np.asarray(sp0.pao_rcut), float(sp0.pao_r[-1])
    n_rad = l_arr.size
    pairs = [(a, b) for a in range(n_rad) for b in range(n_rad) if l_arr[a] == l_arr[b]]

    def t_pairs(sp) -> np.ndarray:  # type: ignore[no-untyped-def]
        vals = np.asarray(sp.pao_values)
        return np.array([onsite_kinetic_radial(r_max, sp.pao_rcut[a], sp.pao_rcut[b], int(l_arr[a]), vals[a], vals[b]) for a, b in pairs])

    vals0 = np.asarray(sp0.pao_values)
    for k, name in enumerate(atom.param_names):
        h = 5e-3 if name.endswith("v0") else 1e-3
        t_p, t_m = theta.copy(), theta.copy()
        t_p[k] += h
        t_m[k] -= h
        fd = (t_pairs(continuous_species(atom, t_p)[0]) - t_pairs(continuous_species(atom, t_m)[0])) / (2.0 * h)
        d = tan["pao"][:, :, k]
        an = np.array([
            onsite_kinetic_radial(r_max, rcut[a], rcut[b], int(l_arr[a]), d[a], vals0[b], vanishes_a=False)  # type: ignore[operator]
            + onsite_kinetic_radial(r_max, rcut[a], rcut[b], int(l_arr[a]), vals0[a], d[b], vanishes_b=False)
            for a, b in pairs
        ])  # fmt: skip
        assert float(np.max(np.abs(an - fd))) < 1e-5 * float(np.max(np.abs(fd))) + 1e-9, (name, float(np.max(np.abs(an - fd))))
        if name == "3s_rc_z1":  # the tangent closed at the radius: 0.5 R'^2 r_c^2 too much on the 3s diagonal (4.5e-5 Ha)
            closed = onsite_kinetic_radial(r_max, rcut[0], rcut[0], 0, d[0], vals0[0])
            assert 3e-5 < 2.0 * closed - fd[pairs.index((0, 0))] < 6e-5  # type: ignore[operator]
