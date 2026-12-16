r"""1D radial Confined Numerical Atomic Orbital (NAO / PAO) and pseudopotential generator.

Theory:
    Constructs first-principles Sankey-Niklewski / Junquera-Artacho Pseudo-Atomic Orbitals
    (PAOs) :math:`\phi_{nl\zeta}(r)` directly from a ``.psml`` pseudopotential without
    invoking external ``siesta`` executables or reading pre-generated ``.ion`` files:

    1. **1D Radial Confined Kohn-Sham Solver:** For a species with ionic net charge
       :math:`q` (adjusting valence occupations :math:`f_{nl}` from the highest occupied shell),
       solves the self-consistent spherical atomic Kohn-Sham equations on a logarithmic radial
       grid :math:`r_i = b(e^{a i} - 1)` using exact variational Sturm-Liouville
       discretization of

       .. math::
           \left[ -\frac{1}{2}\frac{d^2}{dr^2} + \frac{l(l+1)}{2r^2} + V_l^{\text{ps}}(r)
           + V_H[\rho](r) + v_{\text{xc}}[\rho + \rho^{\text{core}}](r)
           + V_{\text{conf}}(r; r_i, r_c, V_0) \right] u_{nl}(r) = \varepsilon_{nl} u_{nl}(r),

       with :math:`u_{nl}(0) = u_{nl}(r_c) = 0` and Junquera soft-confinement potential

       .. math::
           V_{\text{conf}}(r; r_i, r_c, V_0) =
           \begin{cases}
               0, & r \le r_i, \\
               V_0 \dfrac{\exp\!\left(-\dfrac{r_c - r_i}{r - r_i}\right)}{r_c - r}, & r_i < r < r_c.
           \end{cases}

    2. **Multiple-\zeta Parabolic Splitting (Explicit :math:`r_c^{(z)}` or ``split_norm``):**
       Given outer orbital :math:`R_{1\zeta}(r) = u_{nl}(r)/r` and explicit inner cutoff
       :math:`r_m = r_c^{(z)} < r_c^{(z-1)}`, subtracts a regular polynomial
       :math:`(c_1 r^2 + c_2) r^l` matched in value and slope at :math:`r_m` (`fit_parabola`
       in SIESTA) so :math:`R_{z\zeta}(r) = 0` smoothly for :math:`r \ge r_m`.

    3. **Polarization Shells:** Supports both SIESTA perturbative electric-field linear
       response :math:`(H_{l+1} + V_{\text{conf}} - \varepsilon_{nl}) u_{\text{pol}} = -r u_{nl} / (dr/di)^{3/2}` on
       SIESTA's logarithmic grid (the source term SIESTA's ``polarization`` routine effectively uses), with the cut-off
       of the parent's first zeta and the parent's soft confinement (SIESTA ``POLgen``, the ``P`` flag of
       ``PAO.Basis``), and explicit soft-confined :math:`(n, l+1)` shells.

    4. **Semilocal PSML Support:** When a PSML contains ``<semilocal-potentials>`` without
       pre-split ``<local-potential>`` / ``<nonlocal-projectors>``, builds smooth
       :math:`V_{\text{loc}}(r)` and normalized Kleinman-Bylander projectors matching SIESTA.

Algorithm:
    Discretizes the 1D radial Sturm-Liouville kinetic operator as a symmetric positive-definite
    tridiagonal matrix :math:`T = B^T B` in Euclidean measure :math:`\sum_i \psi_i^2 = \int u^2 dr`,
    supporting both semilocal :math:`V_l(r)` and rank-:math:`k` separable KB projectors cleanly.
    Discrete radial XC potentials are obtained by exact autodiff of spherical quadrature
    :math:`E_{\text{xc}} = 4\pi \sum_i w_i r_i^2 e_{\text{xc}}(\rho_i, |\rho'_i|^2)`.

Invariants:
    - Every radial PAO vanishes identically at and beyond its explicit ``rcut`` and satisfies
      :math:`\int_0^{r_c} r^2 R_{nl\zeta}(r)^2 \, dr = 1`.
    - Neutral-atom density :math:`\rho^{\text{NA}}(r)` and screening :math:`V^{\text{NA}}(r)` are
      recomputed consistently from the generated :math:`1\zeta` occupied orbitals.
    - Explicit inner-zeta cutoffs satisfy strict ordering :math:`r_c^{(1)} > r_c^{(2)} > \dots > r_i`.

SIESTA Mapping:
    Replaces SIESTA ``Src/atom.F`` (``SPLIT``, ``build_vsoft``, ``fit_parabola``, ``POLgen``)
    and ``Src/psoplib`` (``compute_vlocal_chlocal``, ``kbgen``) inside pure Python/JAX.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
import warnings
from collections.abc import Callable
from typing import Any, Literal
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

from jax_siesta.core.types import HARTREE_TO_EV, RY_TO_HARTREE, SpeciesData
from jax_siesta.species.psml import select_psml_set

_L_MAP = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_BOHR_PER_UNIT = {
    "bohr": 1.0,
    "a0": 1.0,
    "angstrom": 1.0 / 0.529177210903,
    "ang": 1.0 / 0.529177210903,
}
_HA_PER_UNIT = {
    "hartree": 1.0,
    "ha": 1.0,
    "rydberg": 0.5,
    "ry": 0.5,
    "ev": 1.0 / HARTREE_TO_EV,
}


#: Soft confinement SIESTA 5 gives a shell that has none (``PAO.SoftPotential`` 40 Ry, ``PAO.SoftInnerRadius`` 0.9).
SOFT_DEFAULT_V0_HA = 20.0
SOFT_DEFAULT_RI = -0.9

#: Largest spacing (Bohr) of the uniform output tables of the orbitals and of the neutral-atom tables (``V_NA``,
#: ``rho_NA``, ``V_loc``, core charge); the Kleinman-Bylander tables keep 201 points (D-083). Bcc V, SZP, 200 Ry,
#: errors of the total energy against tables four times finer: orbitals at 0.018 Bohr 0.7 meV per atom, at 0.009
#: 0.2; neutral-atom tables at 0.02 Bohr 0.3 meV per atom, at 0.01 0.07. Si, H2O: below 0.01 meV per atom.
PAO_TABLE_SPACING_BOHR = 0.005
NA_TABLE_SPACING_BOHR = 0.01


@dataclass(frozen=True)
class ShellBasisSpec:
    r"""Radial PAO configuration for a single :math:`(n, l)` angular-momentum shell.

    Theory:
        Specifies explicit per-:math:`\zeta` cutoff radii :math:`r_c^{(1)} > r_c^{(2)} > \dots`
        and Junquera soft-confinement parameters :math:`(V_0, r_i)` for either a valence
        shell or a polarization shell.

    Algorithm:
        When ``rc_list`` is explicitly supplied, uses ``rc_list[0]`` for :math:`1\zeta`
        confinement and ``rc_list[z-1]`` directly as the SIESTA ``fit_parabola`` split
        cutoff for :math:`z \ge 2`. When omitted, determines ``rc_z1`` from ``energy_shift_ha``
        and inner zetas from ``split_norm`` (for reproducing default SIESTA presets). Entries of ``rc_list`` follow
        ``PAO.Basis``: 0 is automatic (the energy shift for the first zeta, the split norm for the others), a
        negative entry of a higher zeta is minus a fraction of the first zeta's radius (after it moved to the grid).
        ``q_charge``, ``q_yukawa`` and ``q_width`` are the charge confinement (``Q``,
        :func:`charge_confinement_potential`), added to the soft confinement of the first zeta and of a
        perturbative polarisation orbital of this shell. ``n = 0`` means the ground-state ``n`` of ``l`` (SIESTA's
        default when ``n=`` is not written; refused when the pseudopotential has semicore states).

    Invariants:
        - Explicit radii decrease with the zeta, ``rc_list[0] >= 0``.
        - Soft confinement inner radius satisfies ``0 <= ri < rc_list[-1]``; a negative ``ri_bohr`` is minus the
          fraction of the first cut-off radius (SIESTA's convention, ``-0.9`` is 0.9 ``rc``).
        - A perturbative polarisation shell carries no radii, soft or charge confinement of its own: it takes its
          parent's.

    SIESTA Mapping:
        Mirrors one shell block in SIESTA ``%block PAO.Basis``
        (``n=n l nzeta [P [nzeta_pol]] [E V0 ri] [Q Z [lambda [delta]]] [S split_norm]``).
    """

    n: int
    l: int  # noqa: E741
    n_zeta: int = 2
    rc_list: tuple[float, ...] | None = None
    v0_ha: float = 0.0
    ri_bohr: float = 0.0
    is_polarization: bool = False
    polarization_mode: Literal["perturbative", "eigenstate"] = "perturbative"
    parent_l: int | None = None
    energy_shift_ha: float | None = None
    split_norm: float | None = None
    #: Charge confinement ``Q Z lambda delta`` of ``PAO.Basis``: charge Z (e), screening (1/Bohr), width (Bohr).
    q_charge: float = 0.0
    q_yukawa: float = 0.0
    q_width: float = 0.01


@dataclass(frozen=True)
class SpeciesBasisSpec:
    r"""Complete PAO generation specification for one chemical species.

    Theory:
        Bundles per-shell :class:`ShellBasisSpec` entries with the atomic net ionic charge
        :math:`q` (`deltaQ` adjusting reference valence occupations) and reference XC
        functional used during radial Kohn-Sham orbital generation.

    Algorithm:
        Passed directly to :func:`generate_species_from_psml` to construct an immutable
        ``SpeciesData`` PyTree in memory without intermediate files.

    Invariants:
        - ``len(shells) >= 1``.
        - ``valence_charge - ionic_charge > 0``.

    SIESTA Mapping:
        Mirrors one species block inside ``%block PAO.Basis`` plus ``XC.functional``.
    """

    symbol: str
    shells: tuple[ShellBasisSpec, ...]
    ionic_charge: float = 0.0
    xc: str = "PBE"
    energy_shift_ha: float = 0.01 * RY_TO_HARTREE
    split_norm: float = 0.15
    #: Step ``a`` of the logarithmic grid r_i = b (e^{a i} - 1). The defaults of ``a`` and ``b`` are those
    #: SIESTA uses for a PSML file (``NewAParameter`` 0.001, ``NewBParameter`` 0.01 Bohr), so that a cut-off radius
    #: moves to the same grid point in both codes (0.005 Bohr apart at 5 Bohr). A coarser grid changes the energy:
    #: Si with a = 0.022 is 73 to 125 meV per cell lower (D-080).
    log_grid_step: float = 0.001
    #: Scale ``b`` of the logarithmic grid, in Bohr.
    log_grid_b: float = 0.01
    #: Rule for a second-zeta radius that is not given. True: sqrt of the norm of the tail equals ``split_norm``
    #: (``PAO.SplitTailNorm``, the default of SIESTA 5). False: norm of the tail plus the parabola (SIESTA 4).
    split_tail_norm: bool = True
    #: ``PAO.SplitNormH``: split norm used instead of ``split_norm`` when the pseudopotential is hydrogen's (shells
    #: without their own ``split_norm``); ``None`` keeps ``split_norm``.
    split_norm_h: float | None = None


# ---------------------------------------------------------------------------
# 1D Radial XC (unpolarized spin-averaged LDA CA/PZ81 + PW92 + GGA PBE96)
# ---------------------------------------------------------------------------


def _exc_pz81(rho: jax.Array) -> jax.Array:
    """Spin-unpolarized Perdew-Zunger 81 LDA correlation + Slater exchange energy per particle."""
    rho_c = jnp.maximum(rho, 1e-24)
    rs = jnp.cbrt(3.0 / (4.0 * jnp.pi * rho_c))
    ex = -0.75 * jnp.cbrt(3.0 * rho_c / jnp.pi)

    gamma = -0.1423
    beta1 = 1.0529
    beta2 = 0.3334
    a_c = 0.0311
    b_c = -0.0480
    c_c = 0.0020
    d_c = -0.0116
    ec_high = a_c * jnp.log(rs) + b_c + c_c * rs * jnp.log(rs) + d_c * rs
    ec_low = gamma / (1.0 + beta1 * jnp.sqrt(rs + 1e-30) + beta2 * rs)
    ec = jnp.where(rs < 1.0, ec_high, ec_low)
    return jnp.where(rho > 1e-22, ex + ec, 0.0)


def _exc_pw92(rho: jax.Array) -> jax.Array:
    """Spin-unpolarized PW92 LDA correlation + Slater exchange energy per particle."""
    rho_c = jnp.maximum(rho, 1e-24)
    rs = jnp.cbrt(3.0 / (4.0 * jnp.pi * rho_c))
    ex = -0.75 * jnp.cbrt(3.0 * rho_c / jnp.pi)

    a, a1 = 0.0310907, 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
    s_rs = jnp.sqrt(rs + 1e-30)
    q0 = -2.0 * a * (1.0 + a1 * rs)
    q1 = 2.0 * a * (b1 * s_rs + b2 * rs + b3 * rs * s_rs + b4 * rs * rs)
    ec = q0 * jnp.log1p(1.0 / jnp.maximum(q1, 1e-30))
    return jnp.where(rho > 1e-22, ex + ec, 0.0)


def _exc_pbe96(rho: jax.Array, sigma: jax.Array) -> jax.Array:
    """Spin-unpolarized PBE96 GGA exchange-correlation energy per particle."""
    rho_c = jnp.maximum(rho, 1e-24)
    kf = jnp.cbrt(3.0 * (jnp.pi**2) * rho_c)
    ex_unif = -0.75 * kf / jnp.pi
    g_norm = jnp.sqrt(sigma + 1e-50)
    s = g_norm / (2.0 * kf * rho_c)
    kappa = 0.804
    mu = 0.2195149727645171
    fx = 1.0 + kappa - kappa / (1.0 + (mu / kappa) * (s * s))
    ex = ex_unif * fx

    rs = jnp.cbrt(3.0 / (4.0 * jnp.pi * rho_c))
    a, a1 = 0.0310907, 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
    s_rs = jnp.sqrt(rs + 1e-30)
    q0 = -2.0 * a * (1.0 + a1 * rs)
    q1 = 2.0 * a * (b1 * s_rs + b2 * rs + b3 * rs * s_rs + b4 * rs * rs)
    ec_unif = q0 * jnp.log1p(1.0 / jnp.maximum(q1, 1e-30))

    ks = jnp.sqrt(4.0 * kf / jnp.pi + 1e-30)
    t = g_norm / (2.0 * ks * rho_c)
    gamma_pbe = (1.0 - jnp.log(2.0)) / (jnp.pi**2)
    beta_pbe = 0.06672455060314922
    arg = jnp.clip(-ec_unif / gamma_pbe, 1e-12, 50.0)
    a_t = (beta_pbe / gamma_pbe) / jnp.expm1(arg)
    t2 = t * t
    at2 = a_t * t2
    num = 1.0 + at2
    den = 1.0 + at2 + at2 * at2
    h_pbe = gamma_pbe * jnp.log1p((beta_pbe / gamma_pbe) * t2 * (num / jnp.maximum(den, 1e-30)))
    return jnp.where(rho > 1e-22, ex + ec_unif + h_pbe, 0.0)


@jax.jit
def _radial_xc_jit(
    r: jax.Array,
    drdi: jax.Array,
    rho_tot: jax.Array,
    xc_code: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Jitted discrete spherical XC energy and raw gradient ``dE_xc/d_rho``."""

    def _energy_fn(rho_arr: jax.Array) -> jax.Array:
        rho_pos = jnp.maximum(rho_arr, 0.0)
        drho = jnp.zeros_like(rho_pos)
        dr = r[2:] - r[:-2]
        drho = drho.at[1:-1].set((rho_pos[2:] - rho_pos[:-2]) / jnp.maximum(dr, 1e-18))
        sigma = drho * drho
        e_pz = _exc_pz81(rho_pos)
        e_pw = _exc_pw92(rho_pos)
        e_pbe = _exc_pbe96(rho_pos, sigma)
        exc = jnp.where(xc_code == 0, e_pz, jnp.where(xc_code == 1, e_pw, e_pbe))
        vol_w = 4.0 * np.pi * (r**2) * drdi
        vol_w = vol_w.at[0].set(0.0)
        vol_w = vol_w.at[-1].multiply(0.5)
        return jnp.sum(vol_w * rho_pos * exc)

    return jax.value_and_grad(_energy_fn)(jnp.maximum(rho_tot, 0.0))


def _radial_xc_potential(
    r: np.ndarray,
    drdi: np.ndarray,
    rho_tot: np.ndarray,
    xc: str,
) -> tuple[float, np.ndarray]:
    """Compute exact discrete spherical XC energy and variational potential :math:`v_{xc}(r)`."""
    xc_key = xc.strip().upper().replace("-", "_")
    if xc_key in ("LDA", "LDA_PZ", "CA", "PZ"):
        xc_code = 0
    elif xc_key in ("LDA_PW92", "PW92"):
        xc_code = 1
    else:
        xc_code = 2
    e_xc, d_e = _radial_xc_jit(
        jnp.asarray(r, dtype=jnp.float64),
        jnp.asarray(drdi, dtype=jnp.float64),
        jnp.asarray(rho_tot, dtype=jnp.float64),
        jnp.asarray(xc_code, dtype=jnp.int32),
    )
    vol_w = 4.0 * np.pi * (r**2) * drdi
    vol_w[0] = 1.0
    vol_w[-1] *= 0.5
    v_xc = np.asarray(d_e, dtype=np.float64) / np.maximum(vol_w, 1e-30)
    v_xc[0] = v_xc[1]
    return float(e_xc), v_xc


# ---------------------------------------------------------------------------
# Radial Grid, Hartree, Soft Confinement, Split-Parabola, and Eigen-Solver
# ---------------------------------------------------------------------------


def _make_siesta_log_grid(
    r_max: float = 20.0, a: float = 0.001, b: float = 0.01
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """SIESTA's exponential grid :math:`r_i = b (e^{a i} - 1)`, up to the first point at or beyond ``r_max``."""
    n_pts = int(np.ceil(np.log(r_max / b + 1.0) / a)) + 1
    idx = np.arange(n_pts, dtype=np.float64)
    r = b * (np.exp(a * idx) - 1.0)
    drdi = a * (r + b)
    return r, drdi, a, b


def _grid_index(r: np.ndarray, rc: float, restricted: bool = True) -> int:
    """Index of the grid point a cut-off radius moves to, as in SIESTA's ``atom.F``.

    The nearest point; with ``restricted`` (``Restricted.Radial.Grid``, SIESTA's default) the next one if its
    1-based number is even. A radius found from the split norm is not restricted.
    """
    idx = int(np.argmin(np.abs(r - rc)))
    if restricted and idx % 2 == 1:
        idx += 1
    return min(idx, len(r) - 1)


def _resample_psml(
    r_new: np.ndarray, r_src: np.ndarray, f_src: np.ndarray, beyond: float | None = None
) -> np.ndarray:
    """Cubic-spline resampling of a PSML radial table; ``beyond`` replaces the values past the last tabulated point.

    A PSML table is coarse (290 points for the Si file of the examples, up to 0.07 Bohr apart); linear interpolation
    of it costs 21 to 23 meV per cell for Si (D-080).
    """
    r_src = np.asarray(r_src, dtype=np.float64)
    f_src = np.asarray(f_src, dtype=np.float64)
    keep = np.concatenate([[True], np.diff(r_src) > 1e-12])
    out = np.asarray(
        CubicSpline(r_src[keep], f_src[keep])(np.clip(r_new, r_src[0], r_src[-1])), dtype=np.float64
    )
    if beyond is not None:
        out = np.where(np.asarray(r_new) > r_src[-1], beyond, out)
    return out


def _uniform_table_grid(r_end: float, spacing: float, min_points: int) -> np.ndarray:
    """Uniform grid on ``[0, r_end]`` with at most ``spacing`` between points and at least ``min_points`` points."""
    n_pts = max(int(min_points), int(np.ceil(r_end / spacing - 1e-9)) + 1)
    return np.linspace(0.0, r_end, n_pts, dtype=np.float64)


def _spline_on_support(r: np.ndarray, f: np.ndarray, x: np.ndarray, rc: float | None = None) -> np.ndarray:
    """Cubic spline of a log-grid function evaluated at ``x``; with ``rc`` the spline spans ``[0, rc]`` only and is zero beyond.

    Linear interpolation from the logarithmic grid is biased by ``h^2 f'' / 8`` with one sign over whole ranges (the
    local potential, the projectors); it cost 0.23 meV per cell for Si and 5 meV for V (D-083).
    """
    end = len(r) if rc is None else min(len(r), int(np.searchsorted(r, rc + 1e-12)) + 1)
    vals = CubicSpline(r[:end], f[:end])(np.clip(x, r[0], r[end - 1]))
    inside = x <= (r[end - 1] if rc is None else rc)
    return np.asarray(np.where(inside, vals, 0.0), dtype=np.float64)


def _radial_hartree_log(r: np.ndarray, drdi: np.ndarray, rho: np.ndarray) -> np.ndarray:
    r"""1D spherical Hartree potential :math:`V_H(r)` integrated with grid weights ``drdi``."""
    f_in = 4.0 * np.pi * (r**2) * rho * drdi
    f_out = 4.0 * np.pi * r * rho * drdi

    q_in = np.zeros_like(r)
    q_in[1:] = np.cumsum(0.5 * (f_in[:-1] + f_in[1:]))

    tail_out = np.zeros_like(r)
    seg_out = 0.5 * (f_out[:-1] + f_out[1:])
    tail_out[:-1] = np.cumsum(seg_out[::-1])[::-1]

    vh = np.empty_like(r)
    vh[1:] = q_in[1:] / r[1:] + tail_out[1:]
    vh[0] = tail_out[0]
    return vh


def _build_vsoft(r: np.ndarray, ri: float, rc: float, v0_ha: float) -> np.ndarray:
    """SIESTA ``build_vsoft`` soft-confinement potential (Hartree); ``rc`` is the singular radius (``rcsan``)."""
    vsoft = np.zeros_like(r)
    if v0_ha == 0.0:
        return vsoft
    mask = (r > ri) & (r < rc - 1e-8)
    exponent = -(rc - ri) / np.maximum(r[mask] - ri, 1e-12)
    safe = np.abs(exponent) <= 500.0
    out = np.zeros_like(r[mask])
    out[safe] = v0_ha / (rc - r[mask][safe]) * np.exp(exponent[safe])
    vsoft[mask] = out
    return vsoft


def _soft_singular_radius(r: np.ndarray, rc: float) -> float:
    """Radius where SIESTA's soft confinement diverges for a shell of cut-off ``rc`` (``rcsan`` of ``build_vsoft``).

    SIESTA takes the grid point after the one nearest to ``rc`` (the radius as given or found, before it moves to an
    odd-numbered point) plus 1e-6 Bohr, and a negative inner radius is a fraction of this radius. With the moved
    radius as the singular one instead, the orbitals of Si and O DZP differed from SIESTA's by 1e-4 (largest
    difference of R); with this rule by 1e-6 (2 to 14e-6 for first zetas, D-092).
    """
    idx = int(np.argmin(np.abs(r - rc)))
    return float(r[min(idx + 1, len(r) - 1)]) + 1e-6


#: SIESTA applies the charge confinement only for 0 < Z < 100 e (``build_vsoft``); outside it is silently dropped.
Q_CHARGE_MAX = 100.0


def charge_confinement_potential(r: np.ndarray, q_charge: float, q_yukawa: float, q_width: float) -> np.ndarray:
    r"""Charge-confinement potential of a shell (``Q`` option of ``PAO.Basis``), in Hartree.

    Theory:
        An attractive screened Coulomb potential added to the soft confinement of one shell, which gives empty
        (unbound or very diffuse) states such as polarisation orbitals of anions a compact shape:

        .. math::
            V_Q(r) = -\frac{Z\, e^{-\lambda r}}{\sqrt{r^2 + \delta^2}}\ \text{Ry}
                   = -\frac{Z\, e^{-\lambda r}}{2\sqrt{r^2 + \delta^2}}\ \text{Ha},

        with :math:`Z` in e, :math:`\lambda` in 1/Bohr and :math:`\delta` in Bohr. SIESTA's code subtracts
        :math:`Z e^{-\lambda r}/\sqrt{r^2+\delta^2}` from a potential in Rydberg, so a charge :math:`Z` acts as
        :math:`Z/2` of a point charge (whose potential would be :math:`-2Z/r` Ry); the manual writes the formula
        without the sign. This function reproduces the code.

    Algorithm:
        Evaluated on every point of ``r``; zero for :math:`Z \le 0`. A :math:`\delta` of zero leaves the point
        ``r = 0`` at the value of the next point (the radial solvers do not use it).

    Parameters:
        r: Radial grid in Bohr.
        q_charge: :math:`Z` in e, with :math:`0 \le Z <` ``Q_CHARGE_MAX``.
        q_yukawa: Screening :math:`\lambda` in 1/Bohr, at least 0.
        q_width: Regularisation :math:`\delta` in Bohr, at least 0 (SIESTA's default 0.01).

    Returns:
        :math:`V_Q(r)` in Hartree, same shape as ``r``.

    Invariants:
        - Raises ``ValueError`` for :math:`Z < 0`, :math:`Z \ge 100`, :math:`\lambda < 0` or :math:`\delta < 0`:
          SIESTA ignores the first two without a message.
        - Linear in :math:`Z`; :math:`V_Q \to -Z/(2r)` for :math:`\lambda = 0` and :math:`r \gg \delta`.

    SIESTA Mapping:
        ``build_vsoft`` in ``atom.F`` (``qcoe``, ``qyuk``, ``qwid``; defaults 0, 0 and 0.01 from ``basis_specs.f``).
    """
    if not 0.0 <= q_charge < Q_CHARGE_MAX:
        raise ValueError(
            f"Charge confinement Q {q_charge}: the charge must be in [0, {Q_CHARGE_MAX:g}) e (SIESTA ignores other values "
            "without a message)."
        )
    if q_yukawa < 0.0 or q_width < 0.0:
        raise ValueError(f"Charge confinement: screening {q_yukawa} and width {q_width} must not be negative.")
    r = np.asarray(r, dtype=np.float64)
    if q_charge == 0.0:
        return np.zeros_like(r)
    den = np.sqrt(r**2 + q_width**2)
    with np.errstate(divide="ignore"):
        v = np.where(den > 0.0, -0.5 * q_charge * np.exp(-q_yukawa * r) / np.where(den > 0.0, den, 1.0), 0.0)
    if q_width == 0.0 and r.size > 1 and r[0] == 0.0:
        v[0] = v[1]
    return np.asarray(v, dtype=np.float64)


# Principal quantum number of the valence shell of each l in the ground state, from the atomic number: SIESTA's
# cnfig (periodic_table.f). Atomic numbers at which the n of an l increases by one, and that l.
_CNFIG_Z = (3, 11, 11, 19, 19, 31, 37, 37, 49, 55, 55, 72, 81, 87, 87, 104, 113)
_CNFIG_L = (0, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 3, 2, 0, 1, 3, 2)


def _ground_state_n(z: int) -> list[int]:
    """Valence principal quantum number for l = 0..4 of element ``z`` (SIESTA's ``cnfig``)."""
    nval = [l_q + 1 for l_q in range(5)]
    for z_c, l_c in zip(_CNFIG_Z, _CNFIG_L, strict=True):
        if z_c > z:
            break
        nval[l_c] += 1
    return nval


def _resolve_shell_n(
    spec: SpeciesBasisSpec, atomic_number: int, shells_occ: list[tuple[int, int, float]]
) -> SpeciesBasisSpec:
    """Fill in ``n = 0`` (not given in ``PAO.Basis``) with the ground-state ``n`` of the shell's ``l``.

    SIESTA (``repaobasis``) takes ``n`` from the periodic table and stops when the pseudopotential has semicore
    states, i.e. a valence shell below the ground-state one of its ``l``; so does this function (``ValueError``). A
    polarisation shell with ``n = 0`` takes the ``n`` of its parent.
    """
    if all(sh.n != 0 for sh in spec.shells):
        return spec
    gs = _ground_state_n(atomic_number)
    semicore = sorted({(n_q, l_q) for n_q, l_q, _ in shells_occ if l_q < 5 and n_q < gs[l_q]})
    if semicore:
        names = ", ".join(_shell_name(n_q, l_q) for n_q, l_q in semicore)
        raise ValueError(
            f"Species {spec.symbol}: the pseudopotential has semicore states ({names}); give the principal quantum "
            "number of every shell of PAO.Basis ('n=<n> <l> <n_zeta>'), as SIESTA requires."
        )
    out: list[ShellBasisSpec] = []
    for sh in spec.shells:
        if sh.n == 0 and not sh.is_polarization:
            sh = replace(sh, n=gs[sh.l] if sh.l < 5 else sh.l + 1)
        out.append(sh)
    for i, sh in enumerate(out):
        if sh.n == 0:
            par_l = sh.parent_l if sh.parent_l is not None else sh.l - 1
            parents = [p.n for p in out if p.l == par_l and not p.is_polarization]
            out[i] = replace(sh, n=parents[-1] if parents else gs[min(par_l, 4)])
    return replace(spec, shells=tuple(out))


def _radial_tridiag(
    r: np.ndarray,
    drdi: np.ndarray,
    a: float,
    l_qn: int,
    v_eff: np.ndarray,
    n_active: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build vectorized symmetric tridiagonal ``(diag, off_diag)`` Sturm-Liouville radial H."""
    _ = a
    w = drdi[: n_active + 1]
    r_act = r[1:n_active]
    inv_sqrt_w = 1.0 / np.sqrt(w)
    dr = np.diff(r[: n_active + 1])
    c = 1.0 / (2.0 * np.maximum(dr, 1e-18))

    diag = 0.5 * l_qn * (l_qn + 1) / (r_act**2) + v_eff[1:n_active]
    diag += c[:-1] * (inv_sqrt_w[1:n_active] ** 2)
    diag += c[1:] * (inv_sqrt_w[1:n_active] ** 2)
    off = -c[1:-1] * inv_sqrt_w[1 : n_active - 1] * inv_sqrt_w[2:n_active]
    return diag, off


def _tridiagonal_lowrank_solver(
    diag: np.ndarray, off: np.ndarray, u_mat: np.ndarray, e_kb: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Solver of ``(T + U diag(e) U^T) x = b`` for a symmetric tridiagonal ``T`` (Woodbury formula)."""
    m = len(diag)
    ab = np.zeros((3, m), dtype=np.float64)
    ab[0, 1:] = off
    ab[1, :] = diag
    ab[2, :-1] = off
    z = solve_banded((1, 1), ab, u_mat)
    cap = np.linalg.inv(np.diag(1.0 / e_kb) + u_mat.T @ z)

    def solve(rhs: np.ndarray) -> np.ndarray:
        y = solve_banded((1, 1), ab, rhs)
        return np.asarray(y - z @ (cap @ (u_mat.T @ y)), dtype=np.float64)

    return solve


def _solve_radial_state(
    r: np.ndarray,
    drdi: np.ndarray,
    a: float,
    l_qn: int,
    n_radial_nodes: int,
    v_eff: np.ndarray,
    rc_idx: int,
    kb_projs: list[tuple[np.ndarray, float]] | None = None,
) -> tuple[float, np.ndarray]:
    """Solve for the ``n_radial_nodes``-th radial eigenstate (0=nodeless) with ``R(r>=r[rc_idx])=0``."""
    diag, off = _radial_tridiag(r, drdi, a, l_qn, v_eff, rc_idx)
    m = len(diag)
    idx = min(max(n_radial_nodes, 0), m - 1)
    has_kb = bool(kb_projs and any(ekb != 0.0 for _, ekb in kb_projs))
    if not has_kb:
        evals, evecs = eigh_tridiagonal(diag, off, select="i", select_range=(idx, idx))
        eps = float(evals[0])
        psi = evecs[:, 0]
    else:
        # tridiagonal plus a few projectors: the lowest states by shift-invert Lanczos, every solve a banded one
        # with the Woodbury formula (a dense diagonalisation of the 7600 points of SIESTA's grid takes minutes)
        r_act = r[1:rc_idx]
        sqrt_w_act = np.sqrt(drdi[1:rc_idx])
        kept = [(chi, ekb) for chi, ekb in kb_projs or [] if ekb != 0.0]
        u_mat = np.stack([r_act * chi[1:rc_idx] * sqrt_w_act for chi, _ in kept], axis=1)
        e_kb = np.array([ekb for _, ekb in kept], dtype=np.float64)
        # lower bound of the spectrum: the kinetic part is positive, so the potential and the attractive projectors
        sigma = (
            float(np.min(v_eff[1:rc_idx]))
            + float(np.sum(np.minimum(e_kb, 0.0) * np.sum(u_mat**2, axis=0)))
            - 0.5
        )
        solve = _tridiagonal_lowrank_solver(diag - sigma, off, u_mat, e_kb)
        if m <= idx + 3:
            h_mat = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1) + (u_mat * e_kb) @ u_mat.T
            evals, evecs = np.linalg.eigh(h_mat)
        else:
            op = LinearOperator((m, m), matvec=lambda x: diag * x + np.concatenate([off * x[1:], [0.0]])
                                + np.concatenate([[0.0], off * x[:-1]]) + u_mat @ (e_kb * (u_mat.T @ x)), dtype=np.float64)  # fmt: skip
            evals, evecs = eigsh(
                op, k=idx + 1, sigma=sigma, which="LM", OPinv=LinearOperator((m, m), matvec=solve, dtype=np.float64),
                v0=np.ones(m), tol=1e-13,
            )  # fmt: skip
            order = np.argsort(evals)
            evals, evecs = evals[order], evecs[:, order]
        eps = float(evals[idx])
        psi = evecs[:, idx]

    w = drdi[: rc_idx + 1]
    u_full = np.zeros_like(r)
    u_full[1:rc_idx] = psi / np.sqrt(w[1:rc_idx])
    rad = np.zeros_like(r)
    rad[1:rc_idx] = u_full[1:rc_idx] / r[1:rc_idx]
    if l_qn == 0:
        r1sq, r2sq = r[1] ** 2, r[2] ** 2
        rad[0] = (r2sq * rad[1] - r1sq * rad[2]) / max(r2sq - r1sq, 1e-18)
    peak = int(np.argmax(np.abs(u_full)))
    if rad[peak] < 0.0:
        rad = -rad
    norm = float(np.sqrt(np.sum((u_full[1:rc_idx] ** 2) * drdi[1:rc_idx])))
    if norm > 0.0:
        rad /= norm
    return eps, rad


def _split_parabola_explicit_rc(
    r: np.ndarray,
    drdi: np.ndarray,
    rad_1z: np.ndarray,
    l_qn: int,
    rc_z: float,
    restricted: bool = True,
) -> tuple[np.ndarray, float]:
    r"""Construct inner-zeta radial orbital matching SIESTA ``fit_parabola`` at explicit ``rc_z``."""
    nrc = _grid_index(r, rc_z, restricted)
    nrc = max(3, min(nrc, len(r) - 2))
    rsp = float(r[nrc])
    # Fit c1, c2 so (c1 r^2 + c2) r^l matches R_{1z}(r) in value & slope at r = rsp
    r_m1, r_p1 = float(r[nrc - 1]), float(r[nrc + 1])
    frsp = float(rad_1z[nrc])
    dfrsp = float((rad_1z[nrc + 1] - rad_1z[nrc - 1]) / (r_p1 - r_m1))
    c1 = 0.5 * (dfrsp * rsp - l_qn * frsp) / (rsp ** (l_qn + 2))
    c2 = frsp / (rsp**l_qn) - c1 * (rsp**2)

    rad_z = np.zeros_like(r)
    mask = np.arange(len(r)) < nrc
    rm = r[mask]
    rad_z[mask] = rad_1z[mask] - (c1 * (rm**2) + c2) * (rm**l_qn)
    rad_z[nrc] = 0.0
    norm2 = float(np.sum((rad_z[1:nrc] ** 2) * (r[1:nrc] ** 2) * drdi[1:nrc]))
    if norm2 > 1e-24:
        rad_z /= np.sqrt(norm2)
    return rad_z, rsp


#: Width (Bohr) of the circular tail SIESTA gives an inner shell before a split zeta is orthogonalised to it
_SEMICORE_SMOOTH_DLT = 0.60


def _orthogonalise_split_to_inner(
    r: np.ndarray,
    drdi: np.ndarray,
    log_a: float,
    log_b: float,
    l_qn: int,
    rad_z: np.ndarray,
    nrc_z: int,
    inner: list[tuple[float, np.ndarray]],
) -> tuple[np.ndarray, int]:
    r"""Orthogonalise a split zeta to the first zetas of the inner shells of the same ``l``, as SIESTA's ``SPLIT``.

    Theory:
        A valence shell with a semicore shell of the same angular momentum below it (Sr 5s over 4s) has a
        first zeta with a node; the parabolic split of its tail is not orthogonal to the semicore orbital, and
        SIESTA projects that orbital out of each split zeta. The semicore orbital is first given a smooth tail
        when the split zeta reaches beyond it, so that the projected zeta stays continuous.

    Algorithm:
        With :math:`u = r R` on the logarithmic grid: for every inner shell of cut-off :math:`r_c`, let
        :math:`i_3` be the point nearest :math:`r_c - \delta` (:math:`\delta = 0.6` Bohr),
        :math:`c_1 = u(r_{i_3})`, :math:`r_2` the point nearest :math:`r_{i_3} + \sqrt{c_1^2 + \delta^2} +
        \delta`, :math:`d = r_2 - r_{i_3}` and :math:`c_2 = (c_1^2 + d^2) / (2 c_1)`. If the split zeta's
        radius is beyond :math:`r_c`, the inner orbital beyond :math:`i_3` becomes the circular arc
        :math:`h = c_2 - \mathrm{sign}(c_1) \sqrt{c_2^2 - (r - r_2)^2}` up to :math:`r_2`. All overlaps
        :math:`\langle h|g\rangle` and norms are computed first (by the plain sum over ``drdi`` of SIESTA) and
        then subtracted; the zeta's radius grows to :math:`r_2` when the inner shell is shorter than the zeta.
        The result is normalised by the sum over points 2 to ``nrc - 1`` (1-based), as SIESTA.

    Parameters:
        r: Logarithmic grid (Bohr).
        drdi: Its derivative with respect to the index.
        log_a: Grid parameter :math:`a` of :math:`r_i = b (e^{a i} - 1)`.
        log_b: Grid parameter :math:`b` (Bohr).
        l_qn: Angular momentum.
        rad_z: Split zeta :math:`R(r)` (any normalisation), zero from ``nrc_z`` on.
        nrc_z: Grid index of its cut-off radius.
        inner: ``(cut-off radius, R(r) of the first zeta)`` of each inner shell of the same ``l``.

    Returns:
        ``(R, nrc)``: the orthogonalised normalised orbital and the index of its (possibly larger) radius.

    Invariants:
        With no inner shell the input is returned unchanged. The overlap with the unsmoothed inner orbital is not
        zero when the smoothing applies (SIESTA's construction, measured for Sr 5s, D-092).

    SIESTA Mapping:
        ``SPLIT`` in ``atom.F`` (SIESTA 5.4.2, lines 4146-4224, parameter ``dlt``).
    """
    if not inner:
        return rad_z, nrc_z
    dlt = _SEMICORE_SMOOTH_DLT
    g = rad_z * r
    n_pts = len(r)

    def _idx(rc: float) -> int:
        return min(int(round(np.log(rc / log_b + 1.0) / log_a)), n_pts - 1)

    smoothed: list[tuple[np.ndarray, int, int]] = []
    for rc_in, rad_in in inner:
        u_in = rad_in * r
        nrc4 = _idx(rc_in)
        nrc3 = _idx(rc_in - dlt)
        c1 = float(u_in[nrc3])
        nrc2 = _idx(float(r[nrc3]) + np.sqrt(c1**2 + dlt**2) + dlt)
        d = float(r[nrc2] - r[nrc3])
        rc2 = float(r[nrc2])
        c2 = 0.5 * (c1**2 + d**2) / c1
        h = u_in[: nrc2 + 1].copy()
        if nrc_z > nrc4:
            tail = np.arange(nrc3 + 1, nrc2 + 1)
            h[tail] = c2 - c1 * np.sqrt(np.maximum(c2**2 - (r[tail] - rc2) ** 2, 0.0)) / abs(c1)
        smoothed.append((h, nrc2, nrc4))
    overlaps = [
        (float(np.sum(drdi[: n2 + 1] * h * g[: n2 + 1])), float(np.sum(drdi[: n2 + 1] * h * h)))
        for h, n2, _ in smoothed
    ]
    nrc = nrc_z
    for (h, n2, n4), (ovl, nrm) in zip(smoothed, overlaps, strict=True):
        if n4 < nrc_z:
            nrc = max(nrc, n2)
        g[: n2 + 1] -= ovl * h / (nrm + 1e-20)
    g[nrc:] = 0.0
    out = np.zeros_like(r)
    out[1:] = g[1:] / r[1:]
    out[0] = out[1]
    norm2 = float(np.sum(drdi[1:nrc] * g[1:nrc] ** 2))
    if norm2 > 1e-24:
        out /= np.sqrt(norm2)
    return out, nrc


def _find_split_norm_rc(
    r: np.ndarray,
    drdi: np.ndarray,
    rad_1z: np.ndarray,
    rc_1z: float,
    l_qn: int,
    split_norm: float,
    tail_norm_rule: bool = True,
) -> float:
    """Matching radius of an inner zeta from the split norm.

    ``tail_norm_rule`` True is SIESTA 5 (``PAO.SplitTailNorm``, ``find_split_location`` of ``atom.F``): the grid
    point where sqrt(norm of the orbital beyond it) is closest to ``split_norm``. False is the earlier rule, the
    norm of the tail plus that of the parabola.
    """
    nrc1 = int(np.argmin(np.abs(r - rc_1z)))
    integrand = (rad_1z**2) * (r**2) * drdi
    cum = np.zeros_like(r)
    cum[1:] = np.cumsum(integrand[1:])
    tot = max(float(cum[nrc1]), 1e-12)
    tail_norm = 1.0 - cum / tot
    if tail_norm_rule:
        table = np.sqrt(np.maximum(tail_norm[: nrc1 + 1], 0.0))
        above = np.nonzero(table > split_norm)[0]
        if above.size == 0 or above[-1] >= nrc1:
            raise ValueError(
                f"Split norm {split_norm} is too small or too large for an orbital with cut-off {rc_1z:.3f} Bohr."
            )
        ir = int(
            above[-1]
        )  # last point whose tail is above the split norm; take the closer of it and the next
        nsp = ir + 1 if (table[ir] - split_norm) > (split_norm - table[ir + 1]) else ir
        return float(r[nsp])
    best_r = 0.72 * rc_1z
    best_err = 1e9
    for idx in range(10, nrc1 - 2):
        rsp = float(r[idx])
        if rsp < 0.35 * rc_1z:
            continue
        r_m1, r_p1 = float(r[idx - 1]), float(r[idx + 1])
        frsp = float(rad_1z[idx])
        dfrsp = float((rad_1z[idx + 1] - rad_1z[idx - 1]) / (r_p1 - r_m1))
        c1 = 0.5 * (dfrsp * rsp - l_qn * frsp) / (rsp ** (l_qn + 2))
        c2 = frsp / (rsp**l_qn) - c1 * (rsp**2)
        p_norm = (
            (c1 * c1) / (2 * l_qn + 7) * (rsp ** (2 * l_qn + 7))
            + (2.0 * c1 * c2) / (2 * l_qn + 5) * (rsp ** (2 * l_qn + 5))
            + (c2 * c2) / (2 * l_qn + 3) * (rsp ** (2 * l_qn + 3))
        )
        # Note SIESTA split_table compares total remainder norm vs split_norm
        diff_sq = tail_norm[idx] + p_norm
        err = abs(diff_sq - split_norm)
        if err < best_err:
            best_err = err
            best_r = rsp
    if best_err == 1e9:  # no grid point between 0.35 rc and rc was tried: no default radius
        raise ValueError(
            f"Split norm {split_norm}: no matching radius for an orbital with cut-off {rc_1z:.3f} Bohr "
            "(too few grid points inside it)."
        )
    return best_r


# ---------------------------------------------------------------------------
# PSML Semilocal -> Local + KB Projector Converter
# ---------------------------------------------------------------------------


#: First bracket of the search for the radius of an energy shift, Bohr. A root inside it is found exactly as
#: before the search could widen, so the radii of such shells do not change.
_RC_BRACKET_BOHR = (2.0, 12.0)
#: Smallest radius the widened search tries, Bohr.
_RC_SCAN_MIN_BOHR = 0.5
#: The widened search stops this far before the end of the radial grid, Bohr: the free eigenvalue is that of a hard
#: wall at the end of the grid, and an explicit radius gets the same margin (the grid ends at max(20, rc + 4) Bohr).
_RC_GRID_MARGIN_BOHR = 4.0


def _shell_name(n: int, l_qn: int) -> str:
    """Spectroscopic label of a shell, e.g. ``3p (n=3, l=1)``."""
    return f"{n}{'spdfghi'[l_qn] if l_qn < 7 else f'[l={l_qn}]'} (n={n}, l={l_qn})"


def _energy_shift_radius(
    r: np.ndarray,
    shift_err: Callable[[float], float],
    eps_free: float,
    e_shift: float,
    symbol: str,
    n: int,
    l_qn: int,
) -> float:
    """Radius where the hard-wall eigenvalue lies ``e_shift`` above the free one (``shift_err(rc) = 0``), in Bohr.

    ``shift_err`` decreases with the radius (the confined eigenvalue of a growing box cannot rise), so a sign change
    brackets the only root. It is looked for in ``_RC_BRACKET_BOHR`` first; outside it the search scans downwards to
    ``_RC_SCAN_MIN_BOHR`` or outwards to the end of the grid minus ``_RC_GRID_MARGIN_BOHR``, then ``brentq`` refines.
    An unbound free state, or a root outside the scanned range, raises ``ValueError`` (SIESTA's ``atom.F`` also stops
    when the state is not bound and asks for an explicit radius); there is no default radius.
    """
    label = f"Species {symbol}, shell {_shell_name(n, l_qn)}"
    shift_txt = f"PAO.EnergyShift {2.0 * e_shift:.6g} Ry ({e_shift:.6g} Ha)"

    def _between_points(root: float) -> float:
        # shift_err is a step function (the wall sits on a grid point), so brentq ends at a step; SIESTA's rc_vs_e
        # gives the node of the free solution between two points. Interpolate the eigenvalue linearly between the two
        # points around the step: that radius decides the grid point the radius moves to and where the soft
        # confinement diverges (_soft_singular_radius).
        k = min(max(int(np.searchsorted(r, root)) - 1, 0), len(r) - 2)
        f0, f1 = shift_err(float(r[k])), shift_err(float(r[k + 1]))
        if f0 >= 0.0 >= f1 and f0 > f1:
            return float(r[k] + (r[k + 1] - r[k]) * f0 / (f0 - f1))
        return root

    if not eps_free < 0.0:
        raise ValueError(
            f"{label}: the free-atom state is not bound (eigenvalue {eps_free:+.6f} Ha with a hard wall at "
            f"{float(r[-1]):.2f} Bohr), so {shift_txt} does not define its cut-off radius. Give the radius explicitly "
            "in PAO.Basis (or a ShellBasisSpec rc_list); SIESTA also requires an explicit radius for such a shell."
        )
    lo, hi = _RC_BRACKET_BOHR
    f_lo, f_hi = shift_err(lo), shift_err(hi)
    if f_lo * f_hi < 0.0:
        return _between_points(float(brentq(shift_err, lo, hi, xtol=1e-4)))
    r_top = float(r[-1]) - _RC_GRID_MARGIN_BOHR
    if f_hi > 0.0:
        # the root lies beyond the first bracket: scan outwards in steps of 1 Bohr
        prev = hi
        for rc_try in [*np.arange(hi + 1.0, r_top, 1.0), r_top]:
            if shift_err(float(rc_try)) < 0.0:
                return _between_points(float(brentq(shift_err, prev, float(rc_try), xtol=1e-4)))
            prev = float(rc_try)
        raise ValueError(
            f"{label}: {shift_txt} gives no cut-off radius up to {r_top:.2f} Bohr (scanned {lo:.1f} to {r_top:.2f} "
            f"Bohr; free eigenvalue {eps_free:+.6f} Ha, grid end {float(r[-1]):.2f} Bohr). The orbital is too diffuse "
            "for this energy shift: give the radius explicitly in PAO.Basis, or use a larger energy shift."
        )
    # f_lo < 0: the root lies below the first bracket (a tight semicore shell): scan downwards
    prev = lo
    for rc_try in [*np.geomspace(lo / 1.25, _RC_SCAN_MIN_BOHR, 7)]:
        if shift_err(float(rc_try)) > 0.0:
            return _between_points(float(brentq(shift_err, float(rc_try), prev, xtol=1e-4)))
        prev = float(rc_try)
    raise ValueError(
        f"{label}: {shift_txt} gives a cut-off radius below {_RC_SCAN_MIN_BOHR} Bohr (scanned {lo:.1f} down to "
        f"{_RC_SCAN_MIN_BOHR} Bohr; free eigenvalue {eps_free:+.6f} Ha). Give the radius explicitly in PAO.Basis, or "
        "use a smaller energy shift."
    )


def orbital_radii_lines(species: SpeciesData) -> list[str]:
    r"""One line per shell with the cut-off radii of its zetas, for the output of a run.

    Theory:
        A radius found from ``PAO.EnergyShift`` depends on the pseudopotential and on the shift; printing it
        makes a basis reproducible and shows a shell whose radius is unusually small or large.

    Algorithm:
        Groups the radial functions of ``species`` by ``(n, l)`` in table order and formats their
        ``pao_rcut`` in Bohr and Angstrom.

    Parameters:
        species: Species tables, from ``generate_species_from_psml`` or any loader.

    Returns:
        Lines without trailing newlines, for example ``Si 3s: rc = 5.3923 4.1018 Bohr (2.8535 2.1706 Ang)``.

    Invariants:
        One line per distinct ``(n, l)``; the radii of a line are in the order of the zetas.

    SIESTA Mapping:
        The ``rc`` column of the ``PAO.Basis`` block SIESTA writes into its output (``atom.F``).
    """
    order: list[tuple[int, int]] = []
    radii: dict[tuple[int, int], list[float]] = {}
    for n_o, l_o, rc_o in zip(species.pao_n, species.pao_l, species.pao_rcut, strict=True):
        key = (int(n_o), int(l_o))
        if key not in radii:
            order.append(key)
            radii[key] = []
        radii[key].append(float(rc_o))
    bohr_to_ang = 0.529177210903
    lines = []
    for n_o, l_o in order:
        rcs = radii[(n_o, l_o)]
        lines.append(
            f"{species.symbol} {n_o}{'spdfghi'[l_o] if l_o < 7 else l_o}: rc = "
            + " ".join(f"{x:.4f}" for x in rcs)
            + " Bohr ("
            + " ".join(f"{x * bohr_to_ang:.4f}" for x in rcs)
            + " Ang)"
        )
    return lines


def _vander(a: float, x: np.ndarray) -> np.ndarray:
    """Vanderbilt generalized Gaussian used by SIESTA ``vlocal_from_chlocal``."""
    s = np.sinh(a * x) / np.sinh(a)
    gexp = s * s
    return np.where(gexp < 700.0, np.exp(-gexp), 0.0)


def _build_vlocal_and_kbs_from_semilocal(
    r: np.ndarray,
    drdi: np.ndarray,
    a: float,
    z_val: float,
    v_sl_map: dict[int, np.ndarray],
    pswf_map: dict[int, tuple[int, np.ndarray]],
    rho_val_psml: np.ndarray,
    rho_core: np.ndarray,
    occ_shells: list[tuple[int, int, float]],
    atom_xc: str,
) -> tuple[np.ndarray, list[np.ndarray], list[int], list[float], list[float]]:
    """Construct smooth :math:`V_{\text{loc}}(r)` and normalized KB projectors from semilocal PSML."""
    # Determine rgauss where semilocal potentials coincide and reach -z_val/r (Ha)
    l_keys = sorted(v_sl_map.keys())
    v_s = v_sl_map[l_keys[0]]
    asympt = -z_val / np.maximum(r, 1e-12)
    rgauss2_idx = np.where((r > 0.5) & (np.abs(v_s - asympt) > 1e-4))[0]
    rgauss2 = float(r[min(int(rgauss2_idx[-1]) + 1, len(r) - 1)]) if len(rgauss2_idx) else 2.5

    if len(l_keys) > 1:
        max_diff = np.max(np.stack([np.abs(v_sl_map[lk] - v_s) for lk in l_keys[1:]], axis=0), axis=0)
        rg_idx = np.where((r > 0.5) & (max_diff > 1e-4))[0]
        rgauss = float(r[min(int(rg_idx[-1]) + 1, len(r) - 1)]) if len(rg_idx) else rgauss2
    else:
        rgauss = rgauss2

    if rgauss2 > 1.3 * rgauss and rgauss > 0.4:
        # Large-core smooth C2 fit matching SIESTA vlocal_as_fit (ndevfit=2)
        nr_g = min(int(np.argmin(np.abs(r - rgauss))) + 2, len(r) - 3)
        rg = float(r[nr_g])
        rv_arr = r * v_s
        dev = (rv_arr[nr_g + 1] - rv_arr[nr_g - 1]) * 0.5
        dev2 = rv_arr[nr_g + 1] + rv_arr[nr_g - 1] - 2.0 * rv_arr[nr_g]
        dev2 = (dev2 - a * dev) / (drdi[nr_g] ** 2)
        dev = dev / drdi[nr_g]
        vlc = float(rv_arr[nr_g])
        var1 = dev / vlc - 1.0 / rg
        var2 = dev2 / vlc - 2.0 * var1 / rg - var1 * var1
        v1 = (6.0 * rg * var1 - 3.0 * rg * rg * var2) / (6.0 * rg * rg)
        v2 = (2.0 * rg * var2 - 2.0 * var1) / (6.0 * rg * rg)
        v3 = vlc / (rg * np.exp((v1 + v2 * rg) * rg * rg))
        v_loc = np.where(r <= rg, v3 * np.exp((v1 + v2 * r) * r * r), v_s)
    else:
        # Small-core Vanderbilt smooth local charge potential (vlocal_from_chlocal)
        alp = 1.815 / max(rgauss, 0.5)
        rho_ch = _vander(1.0, alp * r)
        q_ch = float(np.sum(4.0 * np.pi * (r[1:] ** 2) * rho_ch[1:] * drdi[1:]))
        rho_ch = -z_val * rho_ch / max(q_ch, 1e-12)
        v_loc = _radial_hartree_log(r, drdi, rho_ch)

    # Atomic self-consistent density screening for KB reference wavefunctions
    occ_l = {l_q: occ for _, l_q, occ in occ_shells if occ > 0.0}
    vh = _radial_hartree_log(r, drdi, np.maximum(rho_val_psml, 0.0))
    _, vxc = _radial_xc_potential(r, drdi, np.maximum(rho_val_psml, 0.0) + rho_core, atom_xc)
    v_scr = vh + vxc

    # Short SCF refresh of free-atom screening density using semilocal v_l
    if occ_l:
        rho_cur = np.maximum(rho_val_psml.copy(), 0.0)
        for _ in range(25):
            vh_c = _radial_hartree_log(r, drdi, rho_cur)
            _, vxc_c = _radial_xc_potential(r, drdi, rho_cur + rho_core, atom_xc)
            v_scr_c = vh_c + vxc_c
            rho_new = np.zeros_like(r)
            for l_q, occ in occ_l.items():
                vp = v_sl_map.get(l_q, v_loc)
                _, r_orb = _solve_radial_state(r, drdi, a, l_q, 0, vp + v_scr_c, len(r) - 1)
                rho_new += (occ / (4.0 * np.pi)) * (r_orb**2)
            q_n = float(np.sum(4.0 * np.pi * (r[1:] ** 2) * rho_new[1:] * drdi[1:]))
            if q_n > 1e-12:
                rho_new *= z_val / q_n
            if float(np.max(np.abs(rho_new - rho_cur))) < 1e-6:
                rho_cur = rho_new
                v_scr = vh_c + vxc_c
                break
            rho_cur = 0.4 * rho_new + 0.6 * rho_cur
        else:
            v_scr = (
                _radial_hartree_log(r, drdi, rho_cur)
                + _radial_xc_potential(r, drdi, rho_cur + rho_core, atom_xc)[1]
            )

    kb_projs: list[np.ndarray] = []
    kb_l: list[int] = []
    kb_energies: list[float] = []
    kb_rcut: list[float] = []
    for l_q in sorted(v_sl_map.keys()):
        vp = v_sl_map[l_q]
        dv = vp - v_loc
        # Reference orbital for l_q in semilocal V_l + atomic screening
        _, r_ref = _solve_radial_state(r, drdi, a, l_q, 0, vp + v_scr, len(r) - 1)
        if np.max(np.abs(dv)) < 1e-7:
            continue
        chi_raw = dv * r_ref
        # Clip cleanly where chi_raw vanishes
        nz = np.where((r > 0.2) & (np.abs(chi_raw) > 1e-7))[0]
        if len(nz) == 0:
            continue
        nrc = min(int(nz[-1]) + 2, len(r) - 1)
        rc_kb = float(r[nrc])
        chi_raw[nrc:] = 0.0
        nrm2 = float(np.sum((chi_raw[1:nrc] ** 2) * (r[1:nrc] ** 2) * drdi[1:nrc]))
        denom = float(np.sum((r_ref[1:nrc] * chi_raw[1:nrc]) * (r[1:nrc] ** 2) * drdi[1:nrc]))
        if nrm2 <= 1e-14 or abs(denom) <= 1e-14:
            continue
        chi_norm = chi_raw / np.sqrt(nrm2)
        ekb = nrm2 / denom
        kb_projs.append(chi_norm)
        kb_l.append(l_q)
        kb_energies.append(ekb)
        kb_rcut.append(rc_kb)
    return v_loc, kb_projs, kb_l, kb_energies, kb_rcut


# ---------------------------------------------------------------------------
# High-Level PAO Generator API
# ---------------------------------------------------------------------------


def _parse_psml_for_atom(psml_path: str | Path, spin_orbit: bool = False) -> dict[str, Any]:
    """Parse raw PSML XML fields on its native grid for 1D atomic PAO generation (projector set for ``spin_orbit``)."""
    p = Path(psml_path)
    if p.suffix.lower() == ".psf":
        raise ValueError(f"Legacy .psf format is unsupported ({p}); provide a .psml file.")
    raw = p.read_bytes()
    root = ET.fromstring(raw)
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]

    e_scale = _HA_PER_UNIT.get(root.get("energy_unit", "hartree").lower(), 1.0)
    l_scale = _BOHR_PER_UNIT.get(root.get("length_unit", "bohr").lower(), 1.0)
    spec = root.find("pseudo-atom-spec")
    symbol = spec.get("atomic-label", "X").strip() if spec is not None else "X"
    atomic_number = int(spec.get("atomic-number", "1")) if spec is not None else 1
    z_val = float(spec.get("z-pseudo", "1.0")) if spec is not None else 1.0
    mass = float(spec.get("atomic-mass", "28.085")) if spec is not None else 28.085

    atom_xc = "PBE"
    xc_ann = root.find("pseudo-atom-spec/exchange-correlation/annotation")
    if xc_ann is not None:
        stype = xc_ann.get("siesta-xc-type", "").upper()
        sauth = xc_ann.get("siesta-xc-authors", "").upper()
        if stype == "LDA":
            atom_xc = "LDA_PW92" if "PW" in sauth else "LDA_PZ"

    shells_occ: list[tuple[int, int, float]] = []
    vc = root.find("pseudo-atom-spec/valence-configuration")
    if vc is not None:
        for sh in vc.findall("shell"):
            nq = int(sh.get("n", "1"))
            lq_raw = sh.get("l", "s").lower()
            lq = _L_MAP[lq_raw] if lq_raw in _L_MAP else int(lq_raw)
            occ = float(sh.get("occupation", "0.0"))
            shells_occ.append((nq, lq, occ))
    if not shells_occ:
        shells_occ = [(1, 0, z_val)]

    r_raw = np.fromstring(root.findtext("grid/grid-data", "").strip(), sep=" ", dtype=np.float64) * l_scale

    rho_el = root.find("valence-charge/radfunc/data")
    if rho_el is not None and rho_el.text:
        rho_na_raw = np.fromstring(rho_el.text.strip(), sep=" ", dtype=np.float64) / (l_scale**3)
        # Official PSML 1.1 valence-charge stores 4*pi*r^2*rho or 4*pi*rho? Wait: integrate to verify!
        r_rho = r_raw[: len(rho_na_raw)]
        q_4pi = float(np.trapezoid(rho_na_raw * (r_rho**2), r_rho))  # if 4*pi*rho
        q_plain = float(np.trapezoid(4.0 * np.pi * rho_na_raw * (r_rho**2), r_rho))
        if abs(q_4pi - z_val) < abs(q_plain - z_val):
            rho_na_raw = rho_na_raw / (4.0 * np.pi)
    else:
        sigma = 1.2
        r_rho = r_raw
        rho_na_raw = (z_val / (np.pi**1.5 * sigma**3)) * np.exp(-((r_raw / sigma) ** 2))

    # Pseudo-core charge
    pc_el = root.find("pseudocore-charge/radfunc/data")
    pc_div_4pi = True
    if pc_el is None:
        pc_el = root.find("pseudo-core-charge/radfunc/data")
        pc_div_4pi = False
    if pc_el is not None and pc_el.text:
        rho_core_raw = np.fromstring(pc_el.text.strip(), sep=" ", dtype=np.float64) / (l_scale**3)
        if pc_div_4pi:
            rho_core_raw = rho_core_raw / (4.0 * np.pi)
        r_core = r_raw[: len(rho_core_raw)]
    else:
        rho_core_raw = np.zeros_like(r_raw)
        r_core = r_raw

    # Semilocal potentials (if present): always a set without j dependence, which is what the atomic solver of the
    # orbitals needs. A file with only the lj set gives V_l = [(l+1) V_{l+1/2} + l V_{l-1/2}] / (2l+1), as SIESTA's
    # m_ncps_translators does (before, the first block was read and, for an lj block, the last j of each l won).
    v_sl_raw: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    sl_block, sl_kind = select_psml_set(root, "semilocal-potentials", spin_orbit=False)
    if sl_block is not None:
        for sl in sl_block.findall("slps"):
            lr = sl.get("l", "s").lower()
            lq = _L_MAP[lr] if lr in _L_MAP else int(lr)
            vals = (
                np.fromstring((sl.findtext("radfunc/data") or "").strip(), sep=" ", dtype=np.float64)
                * e_scale
            )
            j_attr = sl.get("j")
            if sl_kind == "lj" and j_attr is not None and lq > 0:
                weight = (2.0 * float(j_attr) + 1.0) / (2.0 * (2 * lq + 1))
                if lq in v_sl_raw:
                    r_prev, v_prev = v_sl_raw[lq]
                    n = min(len(v_prev), len(vals))
                    v_sl_raw[lq] = (r_raw[:n], v_prev[:n] + weight * vals[:n])
                else:
                    v_sl_raw[lq] = (r_raw[: len(vals)], weight * vals)
            else:
                v_sl_raw[lq] = (r_raw[: len(vals)], vals)

    # Local potential & KB projectors (if already split)
    v_loc_raw: tuple[np.ndarray, np.ndarray] | None = None
    vl_el = root.find("local-potential/radfunc/data")
    if vl_el is not None and vl_el.text:
        vals = np.fromstring(vl_el.text.strip(), sep=" ", dtype=np.float64) * e_scale
        v_loc_raw = (r_raw[: len(vals)], vals)

    # Kleinman-Bylander projectors: the lj set for spin-orbit, a set without j otherwise, whatever the order of the
    # blocks in the file (select_psml_set). Before, the first block was taken, so a fully relativistic file listing
    # its scalar-relativistic set first gave no spin-orbit coupling with nspin 8, and without a message.
    # The orbitals are always solved with the set chosen without spin-orbit ("kb_raw_scalar"), so that a spin-orbit
    # species differs from the other only by its projectors.
    def read_kb_block(blk: ET.Element | None, kind: str) -> list[tuple[int, int, float, float, np.ndarray, np.ndarray]]:
        out: list[tuple[int, int, float, float, np.ndarray, np.ndarray]] = []
        for pr in blk.findall("proj") if blk is not None else []:
            lr = pr.get("l", "s").lower()
            lq = _L_MAP[lr] if lr in _L_MAP else int(lr)
            ekb = float(pr.get("ekb", "0.0")) * e_scale
            j_attr = pr.get("j")
            j2 = int(round(2.0 * float(j_attr))) if (kind == "lj" and j_attr is not None) else 0
            pdata = np.fromstring((pr.findtext("radfunc/data") or "").strip(), sep=" ", dtype=np.float64)
            if pr.get("rcut") is not None:
                rc_kb = float(pr.get("rcut", "0")) * l_scale
            else:
                # ONCVPSP files give no rcut: the extent of the table (as PSMLBasisLoader), at least 2.0 Bohr. It was
                # a fixed 2.0 Bohr, which cut the projectors of heavier atoms (Bi: 86 % of the norm of the worst one
                # lies beyond 2 Bohr; a Bi atom was 10.4 eV too low). The floor keeps the files whose projectors end
                # before 2 Bohr (all of examples/pseudos) exactly as before.
                nz = np.nonzero(np.abs(pdata) > 1e-10)[0]
                rc_idx = min(int(nz[-1]) + 2, len(pdata) - 1) if len(nz) else 0
                rc_kb = max(float(r_raw[rc_idx]), 2.0 * l_scale)
            out.append((lq, j2, ekb, rc_kb, r_raw[: len(pdata)], pdata))
        return out

    blk, kb_kind = select_psml_set(root, "nonlocal-projectors", spin_orbit=spin_orbit)
    kb_raw = read_kb_block(blk, kb_kind)
    blk_s, kind_s = select_psml_set(root, "nonlocal-projectors", spin_orbit=False)
    kb_raw_scalar = kb_raw if blk_s is blk else read_kb_block(blk_s, kind_s)

    return {
        "kb_raw_scalar": kb_raw_scalar,
        "projector_set": kb_kind,
        "semilocal_set": sl_kind,
        "symbol": symbol,
        "atomic_number": atomic_number,
        "z_val": z_val,
        "mass": mass,
        "atom_xc": atom_xc,
        "shells_occ": shells_occ,
        "r_raw": r_raw,
        "rho_na": (r_rho, rho_na_raw),
        "rho_core": (r_core, rho_core_raw),
        "v_sl_raw": v_sl_raw,
        "v_loc_raw": v_loc_raw,
        "kb_raw": kb_raw,
    }


def _adjust_occupations_for_charge(
    shells_occ: list[tuple[int, int, float]],
    ionic_charge: float,
) -> list[tuple[int, int, float]]:
    """Adjust valence occupations for species net charge ``ionic_charge`` (``deltaQ = Zval - Nel``)."""
    total_occ = sum(o for _, _, o in shells_occ)
    target_nel = max(total_occ - ionic_charge, 0.2)
    delta = target_nel - total_occ
    # Sort shells from highest (n, l) downwards so electrons are removed/added on frontier shell first
    ordered = sorted(
        range(len(shells_occ)), key=lambda idx: (shells_occ[idx][0], shells_occ[idx][1]), reverse=True
    )
    occ_out = [o for _, _, o in shells_occ]
    rem = delta
    for idx in ordered:
        n_q, l_q, o_cur = shells_occ[idx]
        cap = 2.0 * (2 * l_q + 1)
        if rem < 0.0:
            take = min(o_cur, -rem)
            occ_out[idx] = o_cur - take
            rem += take
        elif rem > 0.0:
            add = min(cap - o_cur, rem)
            occ_out[idx] = o_cur + add
            rem -= add
        _ = n_q
    return [(n_q, l_q, float(occ_out[i])) for i, (n_q, l_q, _) in enumerate(shells_occ)]


def default_basis_spec(
    symbol: str,
    shells_occ: list[tuple[int, int, float]],
    basis_size: str = "DZP",
    xc: str = "PBE",
    energy_shift_ha: float = 0.01 * RY_TO_HARTREE,
    split_norm: float = 0.15,
    soft_default: bool = True,
) -> SpeciesBasisSpec:
    """Build a standard SIESTA-like :class:`SpeciesBasisSpec` from a basis-size name (``SZ`` ... ``QZ2P``).

    Theory:
        Maps SIESTA standard basis sizes (``SZ``, ``DZ``, ``TZ``, ``QZ``, optionally followed by ``P`` or
        ``<n>P`` for polarisation, e.g. ``SZP``, ``DZP``, ``TZP``, ``TZ2P``) onto explicit per-shell
        specifications using ``PAO.EnergyShift`` and perturbative polarization of the highest angular momentum
        occupied valence shell.

    Algorithm:
        Constructs valence shells with ``n_zeta`` = 1, 2, 3 or 4 and, for the ``P`` sizes, appends a perturbative
        polarization shell ``l_pol = max(l) + 1`` with as many zetas as the number before ``P`` (default 1).

    Parameters:
        symbol: Element symbol.
        shells_occ: Occupied valence ``(n, l, occ)`` tuples.
        basis_size: Preset tier: ``"SZ"``, ``"DZ"``, ``"TZ"`` or ``"QZ"``, plus ``"P"`` or ``"2P"``...; SIESTA's
            aliases ``MINIMAL`` (= ``SZ``) and ``STANDARD`` (= ``DZP``) are accepted.
        xc: XC functional identifier for atomic screening.
        energy_shift_ha: Confinement energy shift (default ``0.005 Ha = 0.01 Ry``).
        split_norm: Tail-norm parameter for default inner-zeta determination.
        soft_default: Soft confinement of every shell with SIESTA 5's defaults (``PAO.SoftDefault``: 40 Ry,
            inner radius 0.9 of the cut-off radius). False gives hard-wall orbitals (SIESTA 4).

    Returns:
        Configured :class:`SpeciesBasisSpec`.

    Invariants:
        - A ``P`` size adds one perturbative polarization shell with ``l = max(l) + 1``.

    SIESTA Mapping:
        Mirrors ``PAO.BasisSize SZ/DZ/DZP`` defaults in SIESTA ``basis_specs.f``.
    """
    size = {"MINIMAL": "SZ", "STANDARD": "DZP"}.get(basis_size.upper(), basis_size.upper())
    m_size = re.fullmatch(r"([SDTQ])Z(?:(\d?)P)?", size)
    if m_size is None:
        raise ValueError(
            f"Unknown basis size {basis_size!r}; expected SZ, DZ, TZ or QZ, optionally with P or <n>P."
        )
    n_z = "SDTQ".index(m_size.group(1)) + 1
    n_pol = 0 if m_size.group(2) is None else int(m_size.group(2) or 1)
    shell_specs = [
        ShellBasisSpec(
            n=n_q,
            l=l_q,
            n_zeta=n_z,
            rc_list=None,
            v0_ha=SOFT_DEFAULT_V0_HA if soft_default else 0.0,
            ri_bohr=SOFT_DEFAULT_RI if soft_default else 0.0,
            energy_shift_ha=energy_shift_ha,
            split_norm=split_norm,
        )
        for n_q, l_q, occ in shells_occ
        if occ > 0.0 or (n_q, l_q) in [(s[0], s[1]) for s in shells_occ]
    ]
    if n_pol > 0:
        parent = max(shell_specs, key=lambda s: (s.l, s.n))
        if all(s.l != parent.l + 1 for s in shell_specs):
            shell_specs.append(
                ShellBasisSpec(
                    n=parent.n,
                    l=parent.l + 1,
                    n_zeta=n_pol,
                    rc_list=None,
                    is_polarization=True,
                    polarization_mode="perturbative",
                    parent_l=parent.l,
                )
            )
    return SpeciesBasisSpec(
        symbol=symbol,
        shells=tuple(shell_specs),
        ionic_charge=0.0,
        xc=xc,
        energy_shift_ha=energy_shift_ha,
        split_norm=split_norm,
    )


def generate_species_from_psml(
    psml_path: str | Path,
    basis_spec: SpeciesBasisSpec | str = "DZP",
    xc: str = "PBE",
    n_pao_grid: int = 401,
    energy_shift_ha: float = 0.01 * RY_TO_HARTREE,
    split_norm: float = 0.15,
    pao_table_spacing_bohr: float = PAO_TABLE_SPACING_BOHR,
    na_table_spacing_bohr: float = NA_TABLE_SPACING_BOHR,
    spin_orbit: bool = False,
) -> tuple[SpeciesData, dict[str, Any]]:
    r"""Generate complete confined NAO ``SpeciesData`` directly from a ``.psml`` file.

    Theory:
        Follows ``atom.F`` of SIESTA 5 so that a basis specification gives the same orbitals in both codes. The
        valence shells are eigenstates of the semilocal pseudopotential screened by the valence density of the
        file, scaled to the ionic charge :math:`q` (the ion is not solved self-consistently), within the cut-off
        :math:`r_c^{(1)}` (explicit, or from ``energy_shift_ha`` of the hard-wall orbital) and the soft confinement
        :math:`V_{\text{conf}}(r; r_i, r_c, V_0)`. Higher zetas are split-valence functions (``fit_parabola``) at
        explicit radii or at the radius of the split norm; polarisation orbitals follow by perturbation or as
        eigenstates. :math:`\rho^{\text{NA}}(r)` and :math:`V^{\text{NA}}(r)` are built from the first zetas.

    Algorithm:
        Resamples the PSML tables with cubic splines onto SIESTA's logarithmic grid
        (:math:`r_i = b (e^{a i} - 1)`, a = 0.001, b = 0.01 Bohr), moves every explicit radius to the grid point
        SIESTA takes (nearest, then the next odd-numbered one), solves the tridiagonal radial eigenproblem per
        shell (with projectors, by shift-invert with a low-rank correction). The neutral-atom density and
        :math:`V^{\text{NA}} = V_{\text{loc}} + V_H[\rho^{\text{NA}}]` are built on the logarithmic grid, as in
        SIESTA. Every output table is a cubic spline of its log-grid function on its own support, on uniform grids
        with at most ``pao_table_spacing_bohr`` (orbitals) and ``na_table_spacing_bohr`` (neutral-atom, local and
        core tables) between points (D-083). Returns ``(species_data, diagnostics)``. Si default DZP, 6x6x6
        k-points, 200 Ry: the energy is 5.35 meV per cell below SIESTA 5.4.2 (D-092); with SIESTA's own tables 5.2 meV,
        from SIESTA's neutral-atom terms (its local charge and its ``V_NA`` table are not consistent, D-083).

        The radius of an energy shift is the root of :math:`\varepsilon(r_c) - \varepsilon_{\text{free}} = \delta E`
        for the hard-wall orbital, :math:`\varepsilon_{\text{free}}` being that of a wall at the end of the grid.
        The root is bracketed in [2, 12] Bohr, and when it lies outside by a scan down to 0.5 Bohr or up to 4 Bohr
        before the end of the grid, then refined by Brent's method and moved to a grid point like an explicit
        radius. There is no default radius: a free state that is not bound (eigenvalue at or above zero) or a root
        outside the scanned range raises ``ValueError`` naming the species and the shell. ``diagnostics["shells"]``
        records for every first zeta where its radius came from (``rc_source``: ``explicit``, ``energy_shift`` or
        ``parent``); ``orbital_radii_lines`` formats the radii of the result.

        As SIESTA's ``build_vsoft`` and ``SPLIT`` (D-092): the soft confinement diverges at the grid point after
        the one nearest to the radius as given or found (before it moves to the grid), plus 1e-6 Bohr, and a
        negative inner radius is a fraction of that radius; the charge confinement
        (:func:`charge_confinement_potential`) is added to the first-zeta problem, which the split zetas inherit;
        the energy-shift radius is interpolated between the two grid points around the root; a split zeta of a
        shell with an inner shell of the same ``l`` is orthogonalised to its smoothed first zeta
        (:func:`_orthogonalise_split_to_inner`); a perturbative polarisation orbital takes its parent's soft and
        charge confinement and is solved at ``ePAO``, the parent's eigenvalue without the confinement energy and,
        for an anion, with the screening of the file's own configuration. With these rules the Si, O, H and Sr
        orbitals measured differ from SIESTA's by at most 4e-5 in R(r) (1.4e-4 for the semicore Sr 4p), against
        1.4e-4 (s, p) and 2.7e-4 (O 3d) before.

        The projector set is chosen by ``select_psml_set``, independently of the order of the blocks in the file.
        With ``spin_orbit`` it is the ``lj`` set (``has_spin_orbit`` true), else a set without ``j`` dependence,
        the ``lj`` set only when the file has no other (``build_basis`` then averages it over ``j``). The orbitals
        are solved with the semilocal potentials of a set without ``j`` (from a file with only ``lj`` potentials,
        :math:`V_l = [(l+1)V_{l+1/2} + l V_{l-1/2}]/(2l+1)`) and, for an ``l`` without one, with the projectors
        chosen without spin-orbit, so they are the same for both values of ``spin_orbit``. A file with ``lj``
        semilocal potentials but no projectors gets projectors without ``j`` (built here), so no spin-orbit
        coupling; ``diagnostics["projector_set"]`` (``"lj"``, ``"scalar_relativistic"``, ...,
        ``"semilocal"``) records what the species holds, for the caller to refuse a spin-orbit run.

    Parameters:
        psml_path: Path to ``.psml`` XML file.
        basis_spec: Either a full :class:`SpeciesBasisSpec` (explicit ``rc``, ``V0``, ``ri``, ``q``)
            or a preset size accepted by :func:`default_basis_spec` (``"SZ"``, ``"DZP"``, ``"TZ2P"``...).
        xc: Reference XC functional (used when ``basis_spec`` is a preset string).
        n_pao_grid: Smallest number of points of the orbital table ``SpeciesData.pao_r``.
        energy_shift_ha: ``PAO.EnergyShift`` of a preset size, in Hartree (default 0.01 Ry).
        split_norm: ``PAO.SplitNorm`` of a preset size.
        pao_table_spacing_bohr: Largest spacing of the orbital table (default ``PAO_TABLE_SPACING_BOHR``).
        na_table_spacing_bohr: Largest spacing of the table of ``V_NA``, ``rho_NA``, ``V_loc`` and the core
            charge (default ``NA_TABLE_SPACING_BOHR``).
        spin_orbit: Take the ``j``-dependent (``lj``) projectors, for a run with spin-orbit coupling (``nspin``
            8). SIESTA's ``lj_projs`` (``spin%SO_offsite``).

    Returns:
        Tuple ``(species_data, diagnostics)`` with orbital eigenvalues and cutoff metadata.

    Invariants:
        - Every generated orbital is normalized and strictly zero for :math:`r \ge r_c`.
        - Recomputed :math:`4\pi \int r^2 \rho^{\text{NA}}(r) dr = Z_{\text{val}}`.

    SIESTA Mapping:
        Replaces external ``siesta`` execution of ``atom.F`` during basis generation and
        optimization, feeding ``SpeciesData`` directly into ``TwoCenterEvaluator`` and ``GridOps``.
        SIESTA finds the radius of an energy shift on its radial grid (``rc_vs_e``) and stops when the state is
        not bound in the free atom, asking for an explicit radius; the error raised here is that behaviour.
        A perturbative polarisation shell takes the radius of its parent, as SIESTA's ``P`` flag.
        SIESTA (``atom.F``, ``comBasis``) tabulates each function on 500 points up to its own radius by polynomial
        interpolation and does not renormalise; here one table per species is shared by its orbitals, hence the
        fixed largest spacing. The projector set follows ``get_psml_kbprojs`` (``atom.F``) with
        ``lj_projs = spin%SO_offsite`` (``initatom.f``); the semilocal potentials of a file with only the ``lj``
        set are averaged as in ``m_ncps_translators``.
    """
    parsed = _parse_psml_for_atom(psml_path, spin_orbit=spin_orbit)
    z_val = float(parsed["z_val"])
    shells_occ = parsed["shells_occ"]
    if isinstance(basis_spec, str):
        spec = default_basis_spec(
            parsed["symbol"],
            shells_occ,
            basis_size=basis_spec,
            xc=xc,
            energy_shift_ha=energy_shift_ha,
            split_norm=split_norm,
        )
    else:
        spec = _resolve_shell_n(basis_spec, int(parsed["atomic_number"]), shells_occ)
    for sh in spec.shells:
        charge_confinement_potential(np.zeros(1), sh.q_charge, sh.q_yukawa, sh.q_width)  # range checks
        if sh.is_polarization and sh.polarization_mode == "perturbative" and sh.q_charge != 0.0:
            raise ValueError(
                f"Species {spec.symbol}: a perturbative polarisation shell takes the charge confinement of its parent "
                "(SIESTA's 'P'); give Q on the parent shell."
            )
    # split norm of shells without their own: PAO.SplitNormH for hydrogen (SIESTA's global_splnorm_H)
    species_split = (
        float(spec.split_norm_h) if spec.split_norm_h is not None and int(parsed["atomic_number"]) == 1
        else float(spec.split_norm)
    )  # fmt: skip

    # Determine max radial span
    explicit_rcs = [rc for sh in spec.shells if sh.rc_list for rc in sh.rc_list]
    r_max = max([20.0] + [rc + 4.0 for rc in explicit_rcs])
    r, drdi, a, _ = _make_siesta_log_grid(r_max=r_max, a=float(spec.log_grid_step), b=float(spec.log_grid_b))

    r_rho, rho_na_raw = parsed["rho_na"]
    rho_psml = np.maximum(_resample_psml(r, r_rho, rho_na_raw, beyond=0.0), 0.0)
    r_core, rho_core_raw = parsed["rho_core"]
    rho_core = np.maximum(_resample_psml(r, r_core, rho_core_raw, beyond=0.0), 0.0)
    has_nlcc = bool(np.max(rho_core) > 1e-12)

    # Semilocal channels or Local + KB
    v_sl_map: dict[int, np.ndarray] = {}
    for lq, (r_sl, vals_sl) in parsed["v_sl_raw"].items():
        v_sl_map[lq] = np.where(
            r <= float(r_sl[-1]),
            _resample_psml(r, r_sl, vals_sl),
            -z_val / np.maximum(r, 1e-12),
        )

    if parsed["v_loc_raw"] is not None:
        r_vl, vals_vl = parsed["v_loc_raw"]
        v_loc_r = np.where(
            r <= float(r_vl[-1]),
            _resample_psml(r, r_vl, vals_vl),
            -z_val / np.maximum(r, 1e-12),
        )
        kb_projs_r: list[np.ndarray] = []
        kb_l: list[int] = []
        kb_j2: list[int] = []
        kb_energies: list[float] = []
        kb_rcut: list[float] = []
        for lq, j2, ekb, rc_kb, r_p, pdata in parsed["kb_raw"]:
            chi = np.where(r <= rc_kb, _resample_psml(r, r_p, pdata, beyond=0.0), 0.0)
            kb_projs_r.append(chi)
            kb_l.append(lq)
            kb_j2.append(j2)
            kb_energies.append(ekb)
            kb_rcut.append(rc_kb)
    elif v_sl_map:
        v_loc_r, kb_projs_r, kb_l, kb_energies, kb_rcut = _build_vlocal_and_kbs_from_semilocal(
            r,
            drdi,
            a,
            z_val,
            v_sl_map,
            {},
            rho_psml,
            rho_core,
            shells_occ,
            parsed["atom_xc"],
        )
        kb_j2 = [0] * len(kb_l)
    else:
        raise ValueError(f"PSML {psml_path} contains neither <local-potential> nor <semilocal-potentials>.")

    # Build lookup of per-l radial potentials for the atomic KS solver (used for an l without a semilocal potential).
    # The orbitals are those of the scalar operator, the projector set chosen without spin-orbit whatever the spin
    # mode, so that a spin-orbit species differs from the other by its projectors only; lj projectors (a file without
    # a scalar set) enter with the weights (2j+1)/(2(2l+1)) of their j-average, the operator build_basis uses
    # without spin-orbit (before, all lj projectors entered with weight 1).
    kb_by_l: dict[int, list[tuple[np.ndarray, float]]] = {}
    if parsed["v_loc_raw"] is not None:
        solver_kbs = [
            (np.where(r <= rc_kb, _resample_psml(r, r_p, pdata, beyond=0.0), 0.0), lq, ekb, j2)
            for lq, j2, ekb, rc_kb, r_p, pdata in parsed["kb_raw_scalar"]
        ] if parsed["kb_raw_scalar"] is not parsed["kb_raw"] else list(zip(kb_projs_r, kb_l, kb_energies, kb_j2, strict=True))
    else:
        solver_kbs = list(zip(kb_projs_r, kb_l, kb_energies, kb_j2, strict=True))
    for chi, lq, ekb, j2 in solver_kbs:
        weight = (j2 + 1.0) / (2.0 * (2 * lq + 1)) if (j2 > 0 and lq > 0) else 1.0
        kb_by_l.setdefault(lq, []).append((chi, ekb * weight))

    def _channel_pot(lq: int) -> tuple[np.ndarray, list[tuple[np.ndarray, float]] | None]:
        if lq in v_sl_map:
            return v_sl_map[lq], None
        return v_loc_r, kb_by_l.get(lq)

    # Free-atom (ionic_charge q) SCF radial screening potential
    q_occ_shells = _adjust_occupations_for_charge(shells_occ, spec.ionic_charge)
    nel_atom = sum(occ for _, _, occ in q_occ_shells)
    # Screening as in SIESTA's atom.F: the valence density of the pseudopotential file scaled to the charge of the
    # ion, rho = (Z - q) rho_file / int(rho_file). The ion is not solved self-consistently (with a self-consistent
    # ion Si with q = 0.065 is 4.7 meV per cell away from SIESTA, D-080).
    q_file = float(np.sum(4.0 * np.pi * (r[1:] ** 2) * rho_psml[1:] * drdi[1:]))
    file_density = q_file > 1e-6
    rho_cur = rho_psml * (nel_atom / q_file) if file_density else rho_psml
    v_scr = (
        _radial_hartree_log(r, drdi, rho_cur) + _radial_xc_potential(r, drdi, rho_cur + rho_core, spec.xc)[1]
    )
    # SIESTA's atom.F passes the screening of the file's own configuration ('ve', not 'vePAO') to SPLIT for an anion
    # (charge < 0; for charge 0 the two are equal): it sets the energy-shift radius and the energy of the first zeta
    # at which a perturbative polarisation orbital is solved. The orbitals themselves see the ion's screening.
    v_ref = v_scr
    if file_density and spec.ionic_charge < 0.0:
        rho_ref = rho_psml * (sum(occ for _, _, occ in shells_occ) / q_file)
        v_ref = _radial_hartree_log(r, drdi, rho_ref) + _radial_xc_potential(r, drdi, rho_ref + rho_core, spec.xc)[1]

    # Determine minimum radial node order (usually 0 in pseudopotential valence; 1 if semicore shares l)
    l_min_n: dict[int, int] = {}
    for n_q, l_q, _ in sorted(q_occ_shells, key=lambda x: (x[1], x[0])):
        l_min_n.setdefault(l_q, n_q)

    free_energies: dict[tuple[int, int], float] = {}
    if file_density:
        for n_q, l_q, _occ in q_occ_shells:
            vp, kbl = _channel_pot(l_q)
            n_node = max(n_q - l_min_n.get(l_q, n_q), 0)
            free_energies[(n_q, l_q)] = _solve_radial_state(
                r, drdi, a, l_q, n_node, vp + v_ref, len(r) - 1, kb_projs=kbl
            )[0]
    # a file without a valence density: self-consistent atom
    atom_converged = file_density
    for it in range(0 if file_density else 45):
        vh_c = _radial_hartree_log(r, drdi, rho_cur)
        _, vxc_c = _radial_xc_potential(r, drdi, rho_cur + rho_core, spec.xc)
        v_scr = vh_c + vxc_c
        rho_new = np.zeros_like(r)
        for n_q, l_q, occ in q_occ_shells:
            vp, kbl = _channel_pot(l_q)
            n_node = max(n_q - l_min_n.get(l_q, n_q), 0)
            eps_nl, rad_nl = _solve_radial_state(
                r, drdi, a, l_q, n_node, vp + v_scr, len(r) - 1, kb_projs=kbl
            )
            free_energies[(n_q, l_q)] = eps_nl
            if occ > 0.0:
                rho_new += (occ / (4.0 * np.pi)) * (rad_nl**2)
        q_sum = float(np.sum(4.0 * np.pi * (r[1:] ** 2) * rho_new[1:] * drdi[1:]))
        if q_sum > 1e-12:
            rho_new *= nel_atom / q_sum
        if float(np.max(np.abs(rho_new - rho_cur))) < 1e-7 and it >= 3:
            rho_cur = rho_new
            vh_f = _radial_hartree_log(r, drdi, rho_cur)
            _, vxc_f = _radial_xc_potential(r, drdi, rho_cur + rho_core, spec.xc)
            v_scr = vh_f + vxc_f
            atom_converged = True
            break
        rho_cur = 0.4 * rho_new + 0.6 * rho_cur
    if not atom_converged:
        warnings.warn(
            f"Species {spec.symbol}: the self-consistent free atom (PSML file without a valence density) did not "
            "converge in 45 iterations; its screening potential, eigenvalues and energy-shift radii are those of the "
            "last iteration.",
            RuntimeWarning,
            stacklevel=2,
        )

    if not file_density:
        v_ref = v_scr

    # Generate confined 1zeta, split higher-zeta, and polarization orbitals
    orb_records: list[tuple[int, int, int, float, np.ndarray]] = []
    diag_shells: list[dict[str, Any]] = []
    # per solved shell: eigenvalue, radius, orbital and SIESTA's ePAO (atom.F SPLIT): the energy of the first zeta
    # without the soft and charge confinement and with the screening 've' (v_ref), at which POLgen solves the
    # perturbative polarisation orbital
    first_zeta_by_l: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}
    e_pao_by_shell: dict[tuple[int, int], float] = {}
    # (V0, resolved ri, Q, lambda, delta) of every solved shell, inherited by its perturbative polarisation orbital
    soft_by_shell: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    valence_specs = [
        sh for sh in spec.shells if not (sh.is_polarization and sh.polarization_mode == "perturbative")
    ]
    pol_pert_specs = [
        sh for sh in spec.shells if sh.is_polarization and sh.polarization_mode == "perturbative"
    ]

    for sh in valence_specs:
        vp, kbl = _channel_pot(sh.l)
        n_node = max(sh.n - l_min_n.get(sh.l, sh.n), 0)
        rc_given = [float(x) for x in sh.rc_list] if sh.rc_list else []
        rc_source = "explicit"
        if rc_given and rc_given[0] < 0.0:
            raise ValueError(f"Species {spec.symbol}, shell {_shell_name(sh.n, sh.l)}: negative first cut-off radius.")
        if rc_given and rc_given[0] > 0.0:
            rc_1 = rc_given[0]
        else:
            rc_source = "energy_shift"
            e_shift = sh.energy_shift_ha if sh.energy_shift_ha is not None else spec.energy_shift_ha
            if (sh.n, sh.l) in free_energies:
                eps_free = free_energies[(sh.n, sh.l)]
            else:
                eps_free, _ = _solve_radial_state(
                    r, drdi, a, sh.l, n_node, vp + v_ref, len(r) - 1, kb_projs=kbl
                )

            def _shift_err(rc_try: float) -> float:
                # without the soft confinement, as SIESTA's rc_vs_e: the radius follows from the energy shift of the
                # hard-wall orbital and the soft potential is added afterwards
                idx = int(np.argmin(np.abs(r - rc_try)))
                e_c, _ = _solve_radial_state(r, drdi, a, sh.l, n_node, vp + v_ref, idx, kb_projs=kbl)
                return (e_c - eps_free) - e_shift

            # no default radius: an unbound state or a root outside the grid raises (it was 6.0 Bohr silently)
            rc_1 = _energy_shift_radius(r, _shift_err, eps_free, e_shift, spec.symbol, sh.n, sh.l)

        nrc1 = max(_grid_index(r, rc_1), 5)
        rc_1_eff = float(r[nrc1])
        # SIESTA's build_vsoft: singular at the point after the one nearest to the radius as found or given; a
        # negative inner radius is a fraction of that radius (D-092)
        r_sing = _soft_singular_radius(r, rc_1)
        ri_1 = float(sh.ri_bohr) if sh.ri_bohr >= 0.0 else -float(sh.ri_bohr) * r_sing
        v_conf = _build_vsoft(r, ri_1, r_sing, sh.v0_ha) + charge_confinement_potential(
            r, sh.q_charge, sh.q_yukawa, sh.q_width
        )
        soft_by_shell[(sh.n, sh.l)] = (sh.v0_ha, ri_1, sh.q_charge, sh.q_yukawa, sh.q_width)
        eps_1z, rad_1z = _solve_radial_state(
            r, drdi, a, sh.l, n_node, vp + v_scr + v_conf, nrc1, kb_projs=kbl
        )
        weight_1z = (rad_1z * r) ** 2 * drdi
        e_conf = float(np.sum(weight_1z[1:nrc1] * (v_conf + v_scr - v_ref)[1:nrc1]))
        e_pao_by_shell[(sh.n, sh.l)] = eps_1z - e_conf
        orb_records.append((sh.n, sh.l, 1, rc_1_eff, rad_1z))
        first_zeta_by_l[(sh.n, sh.l)] = (eps_1z, rc_1_eff, rad_1z)
        diag_shells.append(
            {
                "n": sh.n,
                "l": sh.l,
                "zeta": 1,
                "rc_bohr": rc_1_eff,
                "rc_source": rc_source,
                "energy_ha": eps_1z,
                "energy_ry": 2.0 * eps_1z,
                "v0_ha": sh.v0_ha,
                "ri_bohr": ri_1,
                "q_charge": sh.q_charge,
                "q_yukawa": sh.q_yukawa,
                "q_width": sh.q_width,
                "polarization": sh.is_polarization,
            }
        )

        # Split zetas z >= 2: an explicit radius, a fraction of the first (negative entry) or the split norm (0),
        # orthogonalised to the inner shells of the same l (SIESTA's SPLIT, semicore states)
        inner_same_l = [
            (rc_k, rad_k) for (n_k, l_k), (_, rc_k, rad_k) in first_zeta_by_l.items() if l_k == sh.l and n_k < sh.n
        ]
        if sh.n_zeta > 1 and any(
            o.l == sh.l and 0 < o.n < sh.n and (o.n, o.l) not in first_zeta_by_l for o in valence_specs
        ):
            raise ValueError(
                f"Species {spec.symbol}: list the inner shells of l={sh.l} before shell {_shell_name(sh.n, sh.l)} "
                "(its split zetas are orthogonalised to them)."
            )
        for z_idx in range(2, sh.n_zeta + 1):
            rc_entry = rc_given[z_idx - 1] if len(rc_given) >= z_idx else 0.0
            explicit_z = rc_entry != 0.0
            if rc_entry > 0.0:
                rc_z_target = rc_entry
            elif rc_entry < 0.0:
                rc_z_target = -rc_entry * rc_1_eff  # SIESTA: fraction of the first radius after it moved to the grid
            else:
                sp_n = sh.split_norm if sh.split_norm is not None else species_split
                if z_idx > 2:
                    sp_n = sp_n / (2.0 * (z_idx - 2))
                rc_z_target = _find_split_norm_rc(r, drdi, rad_1z, rc_1_eff, sh.l, sp_n, spec.split_tail_norm)
            if explicit_z and float(r[_grid_index(r, rc_z_target)]) > rc_1_eff + 1e-9:
                raise ValueError(
                    f"Species {spec.symbol}, shell {_shell_name(sh.n, sh.l)}: the radius of zeta {z_idx} "
                    f"({rc_z_target:.4f} Bohr) exceeds that of the first zeta ({rc_1_eff:.4f} Bohr); SIESTA stops too."
                )
            rad_z, rc_z_eff = _split_parabola_explicit_rc(
                r, drdi, rad_1z, sh.l, rc_z_target, restricted=explicit_z
            )
            if inner_same_l:
                rad_z, nrc_z = _orthogonalise_split_to_inner(
                    r, drdi, a, float(spec.log_grid_b), sh.l, rad_z, _grid_index(r, rc_z_eff, False), inner_same_l
                )
                rc_z_eff = float(r[nrc_z])
            if explicit_z and any(
                abs(d["rc_bohr"] - rc_z_eff) < 1e-5 for d in diag_shells if (d["n"], d["l"]) == (sh.n, sh.l)
            ):
                raise ValueError(
                    f"Species {spec.symbol}, shell {_shell_name(sh.n, sh.l)}: zeta {z_idx} has the radius of another "
                    f"zeta ({rc_z_eff:.4f} Bohr after moving to the grid); SIESTA stops too."
                )
            orb_records.append((sh.n, sh.l, z_idx, rc_z_eff, rad_z))
            diag_shells.append(
                {
                    "n": sh.n,
                    "l": sh.l,
                    "zeta": z_idx,
                    "rc_bohr": rc_z_eff,
                    "polarization": sh.is_polarization,
                }
            )

    # Perturbative polarization orbitals (SIESTA POLgen default for DZP)
    for sh in pol_pert_specs:
        par_l = sh.parent_l if sh.parent_l is not None else sh.l - 1
        par_key = (sh.n, par_l)
        if par_key not in first_zeta_by_l:
            candidates = [k for k in first_zeta_by_l if k[1] == par_l]
            par_key = candidates[-1]
        _eps_par, rc_par, rad_par = first_zeta_by_l[par_key]
        # label n as SIESTA (repaobasis): the ground-state n of l + 1, one more if that shell is occupied, at least
        # the parent's n (O 2p -> 3d, Sr 5s -> 5p)
        gs_n = _ground_state_n(int(parsed["atomic_number"]))
        n_pol = gs_n[sh.l] if sh.l < 5 else sh.l + 1
        if any(n_o == n_pol and l_o == sh.l and occ > 0.0 for n_o, l_o, occ in shells_occ):
            n_pol += 1
        sh = replace(sh, n=max(n_pol, par_key[0]))
        # SIESTA's ePAO, not the eigenvalue: the confinement and the difference of screenings are taken out (with the
        # eigenvalue the polarisation orbitals of Si and O DZP differed from SIESTA's by 1.4e-4 and 2.7e-4, D-092)
        eps_par = e_pao_by_shell[par_key]
        # SIESTA convention (atom.F, POLgen; PAO.Basis "P" flag): the polarisation orbital takes the cut-off of the
        # parent's first zeta and the parent's soft and charge confinement; it has no cut-off or confinement of its own.
        par_v0, par_ri, par_q, par_qy, par_qw = soft_by_shell.get(par_key, (0.0, 0.0, 0.0, 0.0, 0.01))
        if sh.rc_list and abs(float(sh.rc_list[0]) - rc_par) > 0.05:
            raise ValueError(
                f"Perturbative polarisation shell n={sh.n} l={sh.l}: rc {sh.rc_list[0]} differs from the parent's first "
                f"zeta ({rc_par:.4f} Bohr); it takes the parent's cut-off (SIESTA 'P'). Use polarization_mode="
                "'eigenstate' for an independent cut-off."
            )
        if (sh.v0_ha, sh.ri_bohr) != (0.0, 0.0) and (sh.v0_ha, sh.ri_bohr) != (par_v0, par_ri):
            raise ValueError(
                f"Perturbative polarisation shell n={sh.n} l={sh.l}: soft confinement ({sh.v0_ha}, {sh.ri_bohr}) differs "
                f"from the parent's ({par_v0}, {par_ri}); it takes the parent's (SIESTA 'P')."
            )
        nrc_p = max(int(np.argmin(np.abs(r - rc_par))), 5)  # the parent's radius is a grid point already
        rc_1_eff = float(r[nrc_p])

        vp_pol, kbl_pol = _channel_pot(sh.l)
        # POLgen calls build_vsoft again with the parent's radius, now on the grid, and the inner radius in Bohr
        v_conf_pol = _build_vsoft(r, par_ri, _soft_singular_radius(r, rc_1_eff), par_v0)
        v_conf_pol = v_conf_pol + charge_confinement_potential(r, par_q, par_qy, par_qw)
        diag_p, off_p = _radial_tridiag(r, drdi, a, sh.l, vp_pol + v_scr + v_conf_pol, nrc_p)
        m = nrc_p - 1
        # Source term as in SIESTA's `polarization` (atom.F): its Numerov recursion for g = u / sqrt(dr/di) on the
        # logarithmic grid takes -r u_parent as the source of g, which in r is r u_parent / (dr/di)^(3/2), not the
        # textbook r u_parent. In the symmetric form used here (psi = sqrt(dr/di) u) that is -r u_parent / (dr/di).
        # With the textbook source the polarisation orbital overlaps SIESTA's by only 0.95-0.98 (D-050).
        rhs = -r[1:nrc_p] * (r[1:nrc_p] * rad_par[1:nrc_p]) / drdi[1:nrc_p]
        has_kb_p = bool(kbl_pol and any(ekb != 0.0 for _, ekb in kbl_pol))
        if not has_kb_p:
            ab = np.zeros((3, m), dtype=np.float64)
            ab[0, 1:] = off_p
            ab[1, :] = diag_p - eps_par
            ab[2, :-1] = off_p
            psi_pol = solve_banded((1, 1), ab, rhs)
        else:
            r_act = r[1:nrc_p]
            sqrt_w_act = np.sqrt(drdi[1:nrc_p])
            kept_p = [(chi, ekb) for chi, ekb in kbl_pol or [] if ekb != 0.0]
            u_pol = np.stack([r_act * chi[1:nrc_p] * sqrt_w_act for chi, _ in kept_p], axis=1)
            psi_pol = _tridiagonal_lowrank_solver(
                diag_p - eps_par, off_p, u_pol, np.array([ekb for _, ekb in kept_p], dtype=np.float64)
            )(rhs)
        rad_pol = np.zeros_like(r)
        rad_pol[1:nrc_p] = psi_pol / (r[1:nrc_p] * np.sqrt(drdi[1:nrc_p]))
        peak = int(np.argmax(np.abs(rad_pol)))
        if rad_pol[peak] < 0.0:
            rad_pol = -rad_pol
        norm2 = float(np.sum((rad_pol[1:nrc_p] ** 2) * (r[1:nrc_p] ** 2) * drdi[1:nrc_p]))
        if norm2 > 1e-24:
            rad_pol /= np.sqrt(norm2)
        orb_records.append((sh.n, sh.l, 1, rc_1_eff, rad_pol))
        diag_shells.append(
            {
                "n": sh.n,
                "l": sh.l,
                "zeta": 1,
                "rc_bohr": rc_1_eff,
                "rc_source": "parent",
                "v0_ha": par_v0,
                "ri_bohr": par_ri,
                "q_charge": par_q,
                "q_yukawa": par_qy,
                "q_width": par_qw,
                "polarization": True,
                "polarization_mode": "perturbative",
            }
        )
        for z_idx in range(2, sh.n_zeta + 1):
            explicit_z = sh.rc_list is not None and len(sh.rc_list) >= z_idx
            if sh.rc_list is not None and len(sh.rc_list) >= z_idx:
                rc_z_t = float(sh.rc_list[z_idx - 1])
            else:
                # POLgen: the split norm of the parent shell, divided by 2 (z - 2) from the third zeta on
                sp_n = sh.split_norm if sh.split_norm is not None else species_split
                if z_idx > 2:
                    sp_n = sp_n / (2.0 * (z_idx - 2))
                rc_z_t = _find_split_norm_rc(r, drdi, rad_pol, rc_1_eff, sh.l, sp_n, spec.split_tail_norm)
            rad_z, rc_z_eff = _split_parabola_explicit_rc(
                r, drdi, rad_pol, sh.l, rc_z_t, restricted=explicit_z
            )
            orb_records.append((sh.n, sh.l, z_idx, rc_z_eff, rad_z))
            diag_shells.append(
                {
                    "n": sh.n,
                    "l": sh.l,
                    "zeta": z_idx,
                    "rc_bohr": rc_z_eff,
                    "polarization": True,
                    "polarization_mode": "perturbative",
                }
            )

    # Uniform tables for the kernels (D-083). Every table is a cubic spline of its log-grid function on its own
    # support (linear interpolation was biased); the orbitals get at most PAO_TABLE_SPACING_BOHR between points (one
    # grid per species, so its spacing used to follow the most diffuse orbital, 0.018 Bohr for V with its 3s and 3p
    # semicore orbitals of 2.7 and 3.0 Bohr).
    max_rc = max(rec[3] for rec in orb_records)
    pao_r = _uniform_table_grid(max_rc, pao_table_spacing_bohr, n_pao_grid)
    pao_vals_list: list[np.ndarray] = []
    pao_l_list: list[int] = []
    pao_n_list: list[int] = []
    pao_zeta_list: list[int] = []
    pao_rcut_list: list[float] = []
    for n_o, l_o, z_o, rc_o, rad_o in orb_records:
        pao_vals_list.append(_spline_on_support(r, rad_o, pao_r, rc_o))
        pao_l_list.append(l_o)
        pao_n_list.append(n_o)
        pao_zeta_list.append(z_o)
        pao_rcut_list.append(rc_o)

    iz_counter: dict[int, int] = {}
    pao_iz_list: list[int] = []
    for l_val in pao_l_list:
        cnt = iz_counter.get(l_val, 0)
        pao_iz_list.append(cnt)
        iz_counter[l_val] = cnt + 1

    # Neutral-atom density of the first zetas with the occupations of the neutral atom, and V_NA = V_loc + V_H[rho_NA],
    # built on the logarithmic grid as SIESTA's atom.F (vna, vhrtre) does and then resampled. Built on the uniform
    # table with the trapezoid rule, V_H carried an error of order h^2 that cost 21 meV for H2O and 190 meV per cell
    # for bcc V (D-083).
    rcut_na = max(max_rc, max(kb_rcut, default=4.0))
    r_unif = _uniform_table_grid(max(rcut_na + 0.5, 8.0), na_table_spacing_bohr, 401)
    occ_of = {(int(s[0]), int(s[1])): float(s[2]) for s in shells_occ}
    rho_log = np.zeros_like(r)
    rc_rho = 0.0
    for n_o, l_o, z_o, rc_o, rad_o in orb_records:
        occ = occ_of.get((n_o, l_o), 0.0)
        if z_o == 1 and occ > 0.0:
            rho_log += (occ / (4.0 * np.pi)) * (rad_o**2)
            rc_rho = max(rc_rho, rc_o)
    if rc_rho == 0.0:  # no occupied shell in the basis: the valence density of the file
        rho_log = rho_psml.copy()
        rc_rho = float(r[-1])
    q_log = float(np.sum(4.0 * np.pi * (r[1:] ** 2) * rho_log[1:] * drdi[1:]))
    if q_log > 1e-12:
        rho_log = rho_log * (z_val / q_log)
    v_na_log = v_loc_r + _radial_hartree_log(r, drdi, rho_log)
    rho_na = np.maximum(_spline_on_support(r, rho_log, r_unif, rc_rho), 0.0)
    # charge Z exactly under the trapezoid rule of the table (the transforms of the two-centre kernels use it)
    q_atm = float(np.trapezoid(4.0 * np.pi * (r_unif**2) * rho_na, r_unif))
    if q_atm > 1e-12:
        rho_na = rho_na * (z_val / q_atm)
    v_loc_u = np.where(r_unif <= r[-1], _spline_on_support(r, v_loc_r, r_unif), -z_val / np.maximum(r_unif, 1e-12))
    # V_NA ends at the largest cut-off radius (the kernels cut it there too); beyond it it is V_loc + Z / r
    v_na_u = np.where(r_unif < max_rc, _spline_on_support(r, v_na_log, r_unif), 0.0)
    rho_core_u = np.maximum(_spline_on_support(r, rho_core, r_unif), 0.0)

    max_kb_rc = max(kb_rcut, default=4.0)
    kb_r_u = np.linspace(0.0, max_kb_rc, 201, dtype=np.float64)
    kb_projs_u = [
        _spline_on_support(r, chi_k, kb_r_u, rc_k) for chi_k, rc_k in zip(kb_projs_r, kb_rcut, strict=True)
    ]
    if not kb_projs_u:
        kb_r_u = np.linspace(0.0, 4.0, 161, dtype=np.float64)
        kb_projs_u = [np.zeros_like(kb_r_u)]
        kb_l = [0]
        kb_j2 = [0]
        kb_energies = [0.0]
        kb_rcut = [1.0]

    sp_data = SpeciesData(
        symbol=spec.symbol,
        atomic_number=int(parsed["atomic_number"]),
        valence_charge=z_val,
        mass_amu=float(parsed["mass"]),
        r_grid=jnp.asarray(r_unif, dtype=jnp.float64),
        v_local=jnp.asarray(v_loc_u, dtype=jnp.float64),
        v_na=jnp.asarray(v_na_u, dtype=jnp.float64),
        rho_na=jnp.asarray(rho_na, dtype=jnp.float64),
        rho_core=jnp.asarray(rho_core_u, dtype=jnp.float64),
        pao_r=jnp.asarray(pao_r, dtype=jnp.float64),
        pao_values=jnp.asarray(np.stack(pao_vals_list, axis=0), dtype=jnp.float64),
        pao_l=tuple(pao_l_list),
        pao_n=tuple(pao_n_list),
        pao_zeta=tuple(pao_zeta_list),
        pao_iz=tuple(pao_iz_list),
        pao_rcut=tuple(pao_rcut_list),
        kb_r=jnp.asarray(kb_r_u, dtype=jnp.float64),
        kb_projectors=jnp.asarray(np.stack(kb_projs_u, axis=0), dtype=jnp.float64),
        kb_l=tuple(kb_l),
        kb_j2=tuple(kb_j2),
        kb_energies=jnp.asarray(kb_energies, dtype=jnp.float64),
        kb_rcut=tuple(kb_rcut),
        has_nlcc=has_nlcc,
        has_spin_orbit=any(j2 > 0 for j2 in kb_j2),
        rcut_na=float(max_rc),
        psml_sha256="",
        tau_core=jnp.zeros_like(jnp.asarray(r_unif, dtype=jnp.float64)),
        has_tau_core=False,
    )
    diagnostics = {
        "free_energies_ha": free_energies,
        "shells": diag_shells,
        "ionic_charge": spec.ionic_charge,
        "kb_energies_ha": kb_energies,
        "kb_rcut_bohr": kb_rcut,
        # Which <nonlocal-projectors> set the species holds ("lj", "scalar_relativistic"..., "semilocal" when built
        # here from the semilocal potentials, "none") and which semilocal set the orbitals were solved with.
        "projector_set": parsed["projector_set"] if parsed["v_loc_raw"] is not None else "semilocal",
        "semilocal_set": parsed["semilocal_set"],
        # Free-atom quantities on the logarithmic grid, for generators that solve the radial equation themselves
        # (jax_siesta.species.basis_grad): they depend on the pseudopotential and on the ionic charge only.
        "atom_tables": {
            "r": r,
            "v_scr": v_scr,
            "v_scr_ref": v_ref,
            "v_loc": v_loc_r,
            "v_semilocal": v_sl_map,
            "kb_by_l": kb_by_l,
            "l_min_n": l_min_n,
            "shells_occ": tuple(shells_occ),
            "z_val": z_val,
            "rho_core": rho_core,
        },
    }
    return sp_data, diagnostics


__all__ = [
    "ShellBasisSpec",
    "SpeciesBasisSpec",
    "default_basis_spec",
    "generate_species_from_psml",
    "orbital_radii_lines",
]
