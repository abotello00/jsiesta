r"""Occupation functions for the Kohn-Sham states: Fermi-Dirac, Gaussian, Methfessel-Paxton and cold smearing.

Theory:
    The occupation of a state of energy :math:`\varepsilon` is :math:`f(x)` with :math:`x = (\varepsilon - \mu)/\sigma`,
    :math:`\mu` the Fermi level and :math:`\sigma` the smearing width. As in SIESTA (``fermid.F``), the width of
    every function is the electronic temperature, :math:`\sigma = k_B T` (``ElectronicTemperature``), so an input
    keeps its meaning when only ``OccupationFunction`` changes. Each function is the integral of a smeared delta
    function :math:`\tilde\delta(x)` with :math:`\int\tilde\delta = 1`:

    .. math::
        f(x) = \int_x^\infty \tilde\delta(t)\,dt, \qquad
        S(x) = -\int_{-\infty}^x t\,\tilde\delta(t)\,dt = \int_x^\infty t\,\tilde\delta(t)\,dt,

    and the free energy :math:`F = E - \sigma \sum_i w_i S(x_i)` is variational in the occupations: with the
    constraint :math:`\sum_i w_i f_i = N` and its multiplier :math:`\mu`,
    :math:`\partial(\varepsilon_i f_i - \sigma S_i)/\partial f_i = \varepsilon_i - \sigma\,S'(x_i)/f'(x_i) = \mu`
    because :math:`S'(x) = -x\tilde\delta(x)` and :math:`f'(x) = -\tilde\delta(x)`. Forces and stress, which are
    built from :math:`D = \sum f\,c c^\dagger` and :math:`E = \sum f \varepsilon\, c c^\dagger`, are therefore
    derivatives of :math:`F` for every function here.

    - Fermi-Dirac: :math:`f = 1/(1 + e^x)`, :math:`S = -f\ln f - (1-f)\ln(1-f)` (Mermin), :math:`f\in(0,1)`.
    - Methfessel-Paxton of order :math:`N` (PRB 40, 3616 (1989)); order 0 is Gaussian smearing:
      :math:`\tilde\delta_N = \sum_{n=0}^{N} A_n H_{2n}(x) e^{-x^2}`,
      :math:`f_N = \tfrac12\mathrm{erfc}(x) + \sum_{n=1}^{N} A_n H_{2n-1}(x) e^{-x^2}`,
      :math:`S_N = \tfrac12 A_N H_{2N}(x) e^{-x^2}`, :math:`A_n = (-1)^n/(n!\,4^n\sqrt\pi)`, :math:`H_n` the
      physicists' Hermite polynomials. :math:`\tilde\delta_N` has vanishing moments of order 1 to :math:`2N+1`,
      so a smooth density of states is integrated exactly up to polynomial degree :math:`2N+1`; for
      :math:`N \ge 1` the occupations leave :math:`[0, 1]` (order 1: from -0.0354 to 1.0354 at
      :math:`x = \pm\sqrt{3/2}`).
    - Cold smearing (Marzari and Vanderbilt, PRL 82, 3296 (1999)), with :math:`u = x + 1/\sqrt2`:
      :math:`\tilde\delta = (1 + \sqrt2 u) e^{-u^2}/\sqrt\pi`,
      :math:`f = \tfrac12\mathrm{erfc}(u) + e^{-u^2}/\sqrt{2\pi}`,
      :math:`S = u\,e^{-u^2}/\sqrt{2\pi}`. The second moment of :math:`\tilde\delta` vanishes, the first odd moment
      does not (:math:`\int x^3\tilde\delta = 1/\sqrt2`). The occupations are never negative but exceed one for
      states below the Fermi level: the largest is :math:`1.0833` at :math:`x = -\sqrt2`.

    Energy extrapolated to zero width. For fixed eigenvalues :math:`dF/d\sigma = -S_{\text{tot}}` exactly (the
    occupations are stationary). If the leading term of :math:`S_{\text{tot}}` for a smooth density of states is
    :math:`c\,\sigma^{p-1}`, then :math:`F = E_0 - c\sigma^p/p` and :math:`E = F + \sigma S_{\text{tot}} = E_0 +
    (1 - 1/p)\,c\sigma^p`, so :math:`E_0 = (E + (p-1)F)/p` up to the next order. With
    :math:`\int x^k S\,dx = m_{k+2}/(k+1)` (:math:`m_j` the moments of :math:`\tilde\delta`), :math:`p` is the
    order of the first non-vanishing moment: :math:`p = 2` for Fermi-Dirac and Gaussian (:math:`E_0 = (E+F)/2`),
    :math:`p = 2N + 2` for Methfessel-Paxton of order :math:`N` (:math:`E_0 = (E + (2N+1)F)/(2N+2)`), :math:`p = 3`
    for cold smearing (:math:`E_0 = (E + 2F)/3`). The formulas assume a smooth density of states on the scale of
    :math:`\sigma`; with a coarse k-mesh the remainder is set by the sampling, not by these terms.

Algorithm:
    Element-wise ``jax.numpy`` functions of :math:`x` (they also accept NumPy arrays); the Hermite polynomials by
    the recurrence :math:`H_{k+1} = 2x H_k - 2k H_{k-1}` (static order, unrolled). The argument is clipped to
    :math:`|x| \le 60`, where every function has reached its limit to double precision. ``fermi_level`` finds
    :math:`\mu` for a set of eigenvalues: bisection for the monotone functions (Fermi-Dirac, Gaussian); for
    Methfessel-Paxton and cold smearing, whose electron count is not monotone in :math:`\mu`, the Gaussian root
    first, then a scan of the true count on a window around it and a bisection in the sign change nearest to the
    Gaussian root (a bisection over the whole spectrum if the window holds none).

Invariants:
    - :math:`f(-\infty) = 1`, :math:`f(+\infty) = 0`, :math:`S(\pm\infty) = 0`, :math:`f' = -\tilde\delta`,
      :math:`S' = -x\tilde\delta` (checked by quadrature and finite differences in ``tests/test_occupations.py``).
    - Methfessel-Paxton of order 0 is Gaussian smearing.
    - The Fermi-Dirac path is the arithmetic the eigensolver used before this module (bit for bit).

SIESTA Mapping:
    ``stepf`` (occupations) and ``enpy`` / ``whg`` / ``hp`` (entropy, Hermite polynomials) of ``fermid.F``
    (``OccupationFunction FD | MP | Cold``, ``OccupationMPOrder``, default 1). SIESTA 5.4.2's ``enpy`` for
    ``Cold`` returns :math:`-u e^{-u^2}/\sqrt{2\pi}`, the opposite sign of the variational :math:`S` above (it is
    Quantum ESPRESSO's ``w1gauss``, which is :math:`-S`); jsiesta uses :math:`+u e^{-u^2}/\sqrt{2\pi}`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.scipy.special import erfc

from jax_siesta.core.types import MAX_MP_ORDER, OCCUPATION_ALIASES

#: Canonical names of the occupation functions (``SCFConfig.occupation_function``).
OCCUPATION_FUNCTIONS: tuple[str, ...] = ("fd", "gaussian", "mp", "cold")
#: Clip of the reduced energy ``x``; every function has reached its limit to double precision there.
X_CLIP = 60.0
#: Half width, in units of the smearing width, of the window scanned around the Gaussian Fermi level.
SCAN_HALF_WIDTH = 8.0
#: Points of that scan.
SCAN_POINTS = 97
#: Electron count of the Fermi level relative to the target above which a run warns (``fermi_level``).
COUNT_TOLERANCE_RELATIVE = 1.0e-10
_SQRT_PI = math.sqrt(math.pi)
_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def canonical_occupation(name: str) -> str:
    """Canonical name of an occupation function (``fd``, ``gaussian``, ``mp``, ``cold``).

    Theory:
        One spelling per function, so that settings, reports and files agree; SIESTA's ``FD``, ``MP`` and
        ``Cold`` are among the accepted spellings.

    Algorithm:
        Case-insensitive lookup in ``OCCUPATION_ALIASES``.

    Parameters:
        name: Spelling of the function.

    Returns:
        The canonical name.

    Invariants:
        Raises ``ValueError`` naming the accepted names for an unknown one.

    SIESTA Mapping:
        ``fdf_string('OccupationFunction', 'FD')`` compared with ``leqi`` in ``fermid.F``.
    """
    key = str(name).strip().lower()
    if key not in OCCUPATION_ALIASES:
        raise ValueError(
            f"occupation function {name!r} is not known; use one of FD (Fermi-Dirac), MP (Methfessel-Paxton, with "
            "mp_order / OccupationMPOrder), Cold (Marzari-Vanderbilt) or Gaussian."
        )
    return OCCUPATION_ALIASES[key]


def occupation_kind(name: str, mp_order: int) -> tuple[str, int]:
    """Internal ``(kind, order)`` of a function: ``("fd", 0)``, ``("mp", N)`` (Gaussian is ``("mp", 0)``), ``("cold", 0)``.

    Theory:
        Gaussian smearing is Methfessel-Paxton of order 0; one code path serves both.

    Algorithm:
        ``canonical_occupation``, then the order (only used by ``mp``).

    Parameters:
        name: Occupation function (any accepted spelling).
        mp_order: Methfessel-Paxton order, used for ``mp`` only.

    Returns:
        ``(kind, order)``, hashable (a static argument of compiled functions).

    Invariants:
        Raises ``ValueError`` for an order outside ``0..MAX_MP_ORDER`` with ``mp``.

    SIESTA Mapping:
        ``ocupfnct`` and ``nh`` of ``fermid.F``.
    """
    canon = canonical_occupation(name)
    if canon == "fd":
        return "fd", 0
    if canon == "cold":
        return "cold", 0
    if canon == "gaussian":
        return "mp", 0
    order = int(mp_order)
    if order < 0 or order > MAX_MP_ORDER:
        raise ValueError(f"Methfessel-Paxton order {mp_order} is outside 0..{MAX_MP_ORDER} (0 is Gaussian smearing).")
    return "mp", order


def occupation_label(name: str, mp_order: int) -> str:
    """Human-readable name, e.g. ``Methfessel-Paxton (order 1)``.

    Theory:
        For reports and the options in effect.

    Algorithm:
        From ``occupation_kind``.

    Parameters:
        name: Occupation function.
        mp_order: Methfessel-Paxton order.

    Returns:
        The label.

    Invariants:
        Pure function of its arguments.

    SIESTA Mapping:
        The ``stepf:`` line of a SIESTA output.
    """
    kind, order = occupation_kind(name, mp_order)
    if kind == "fd":
        return "Fermi-Dirac"
    if kind == "cold":
        return "cold smearing (Marzari-Vanderbilt)"
    return "Gaussian" if order == 0 else f"Methfessel-Paxton (order {order})"


def signed_occupations(kind: str, order: int) -> bool:
    """Whether occupations can be negative (Methfessel-Paxton of order 1 or more).

    Theory:
        Fermi-Dirac and Gaussian occupations lie in :math:`[0, 1]`, cold smearing in :math:`[0, 1.0833]`;
        Methfessel-Paxton of order :math:`N \\ge 1` has negative occupations above the Fermi level.

    Algorithm:
        A table.

    Parameters:
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        ``True`` when a weight :math:`w f` can be negative.

    Invariants:
        The density matrix may be built as :math:`A A^\\dagger` with :math:`A = C\\sqrt{wf}` only when this is
        false.

    SIESTA Mapping:
        None (SIESTA forms :math:`D` as a weighted sum).
    """
    return kind == "mp" and int(order) >= 1


def hermite(x: jax.Array, n: int) -> jax.Array:
    r"""Physicists' Hermite polynomial :math:`H_n(x)` by the three-term recurrence.

    Theory:
        :math:`H_0 = 1`, :math:`H_1 = 2x`, :math:`H_{k+1} = 2xH_k - 2kH_{k-1}`; :math:`\frac{d}{dx}(H_k e^{-x^2})
        = -H_{k+1}e^{-x^2}`.

    Algorithm:
        The recurrence, unrolled for the static degree ``n``; stable for the degrees used here (the polynomials
        are evaluated where :math:`e^{-x^2}` makes them matter, :math:`|x| \lesssim 6`).

    Parameters:
        x: Points (any shape).
        n: Degree, a non-negative Python integer.

    Returns:
        :math:`H_n(x)`, same shape as ``x``.

    Invariants:
        Equals ``numpy.polynomial.hermite.hermval(x, e_n)`` to rounding.

    SIESTA Mapping:
        ``hp`` of ``fermid.F``.
    """
    x = jnp.asarray(x)
    h_prev = jnp.zeros_like(x)
    h = jnp.ones_like(x)
    for k in range(int(n)):
        h, h_prev = 2.0 * (x * h - k * h_prev), h
    return h


def mp_coefficient(n: int) -> float:
    r"""Coefficient :math:`A_n = (-1)^n / (n!\,4^n\sqrt\pi)` of the Methfessel-Paxton expansion.

    Theory:
        The expansion of the delta function in Hermite functions, :math:`\delta(x) = \sum_n A_n H_{2n}(x)e^{-x^2}`.

    Algorithm:
        Closed form.

    Parameters:
        n: Index, non-negative.

    Returns:
        :math:`A_n`.

    Invariants:
        :math:`A_n = -A_{n-1}/(4n)`.

    SIESTA Mapping:
        ``A = -A / (I * 4)`` in ``stepf`` and ``whg``.
    """
    return (-1.0) ** n / (math.factorial(n) * 4.0**n * _SQRT_PI)


def _clip(x: jax.Array) -> jax.Array:
    """``x`` clipped to ``[-X_CLIP, X_CLIP]``."""
    return jnp.clip(jnp.asarray(x, dtype=jnp.float64), -X_CLIP, X_CLIP)


def occupation(x: jax.Array, kind: str, order: int = 0) -> jax.Array:
    r"""Occupation :math:`f(x)`, :math:`x = (\varepsilon - \mu)/\sigma`.

    Theory:
        See the module docstring for each function.

    Algorithm:
        Fermi-Dirac exactly as the eigensolver evaluates it (``1 / (1 + exp(x))`` after the clip at 60);
        Methfessel-Paxton as ``erfc(x)/2`` plus the Hermite terms; cold smearing in closed form.

    Parameters:
        x: Reduced energies.
        kind: ``"fd"``, ``"mp"`` or ``"cold"`` (see ``occupation_kind``).
        order: Methfessel-Paxton order.

    Returns:
        :math:`f(x)`, same shape as ``x``.

    Invariants:
        :math:`f(-\infty) = 1`, :math:`f(\infty) = 0`.

    SIESTA Mapping:
        ``stepf``.
    """
    x = _clip(x)
    if kind == "fd":
        return 1.0 / (1.0 + jnp.exp(x))
    if kind == "cold":
        u = x + 1.0 / _SQRT2
        return 0.5 * erfc(u) + jnp.exp(-u * u) / _SQRT_2PI
    if kind != "mp":
        raise ValueError(f"unknown occupation kind {kind!r}")
    f = 0.5 * erfc(x)
    gauss = jnp.exp(-x * x)
    for n in range(1, int(order) + 1):
        f = f + mp_coefficient(n) * hermite(x, 2 * n - 1) * gauss
    return f


def smeared_delta(x: jax.Array, kind: str, order: int = 0) -> jax.Array:
    r"""Smeared delta function :math:`\tilde\delta(x) = -f'(x)`.

    Theory:
        :math:`\int\tilde\delta = 1`; Fermi-Dirac :math:`f(1-f)`; Methfessel-Paxton
        :math:`\sum_{n\le N} A_n H_{2n} e^{-x^2}`; cold :math:`(1+\sqrt2 u)e^{-u^2}/\sqrt\pi`.

    Algorithm:
        Closed forms.

    Parameters:
        x: Reduced energies.
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        :math:`\tilde\delta(x)`.

    Invariants:
        Integrates to one; even for Fermi-Dirac and Methfessel-Paxton.

    SIESTA Mapping:
        None (SIESTA needs only the occupation and the entropy).
    """
    x = _clip(x)
    if kind == "fd":
        f = 1.0 / (1.0 + jnp.exp(x))
        return f * (1.0 - f)
    if kind == "cold":
        u = x + 1.0 / _SQRT2
        return (1.0 + _SQRT2 * u) * jnp.exp(-u * u) / _SQRT_PI
    gauss = jnp.exp(-x * x)
    out = jnp.zeros_like(x)
    for n in range(int(order) + 1):
        out = out + mp_coefficient(n) * hermite(x, 2 * n) * gauss
    return out


def entropy(x: jax.Array, kind: str, order: int = 0) -> jax.Array:
    r"""Generalised entropy :math:`S(x)` of one state (dimensionless; the free energy has :math:`-\sigma S`).

    Theory:
        :math:`S(x) = -\int_{-\infty}^x t\tilde\delta(t)\,dt`, so that :math:`S' = -x\tilde\delta`. Fermi-Dirac
        :math:`-f\ln f - (1-f)\ln(1-f)`; Methfessel-Paxton :math:`\tfrac12 A_N H_{2N} e^{-x^2}`; cold
        :math:`u e^{-u^2}/\sqrt{2\pi}`. Only the Fermi-Dirac entropy is non-negative everywhere.

    Algorithm:
        Closed forms; the Fermi-Dirac one from the occupation clipped to ``[1e-15, 1 - 1e-15]`` as in the
        eigensolver.

    Parameters:
        x: Reduced energies.
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        :math:`S(x)`.

    Invariants:
        :math:`S(\pm\infty) = 0`; :math:`-\partial(\sigma S)/\partial f = \varepsilon - \mu` (variational free
        energy).

    SIESTA Mapping:
        ``enpy`` (Fermi-Dirac, ``whg`` for Methfessel-Paxton; for ``Cold`` SIESTA has the opposite sign, see the
        module docstring).
    """
    x = _clip(x)
    if kind == "fd":
        occ = jnp.clip(1.0 / (1.0 + jnp.exp(x)), 1e-15, 1.0 - 1e-15)
        return -(occ * jnp.log(occ) + (1.0 - occ) * jnp.log(1.0 - occ))
    if kind == "cold":
        u = x + 1.0 / _SQRT2
        return u * jnp.exp(-u * u) / _SQRT_2PI
    return 0.5 * mp_coefficient(int(order)) * hermite(x, 2 * int(order)) * jnp.exp(-x * x)


def extrapolation_weights(kind: str, order: int = 0) -> tuple[float, float]:
    r"""Weights :math:`(a_E, a_F)` of the energy extrapolated to zero width, :math:`E_0 = a_E E + a_F F`.

    Theory:
        From :math:`dF/d\sigma = -S_{\text{tot}}` and the leading power :math:`p` of :math:`F - E_0`
        (module docstring): :math:`E_0 = (E + (p-1)F)/p` with :math:`p = 2` (Fermi-Dirac, Gaussian),
        :math:`2N+2` (Methfessel-Paxton of order :math:`N`), 3 (cold smearing).

    Algorithm:
        ``(1/p, (p-1)/p)``.

    Parameters:
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        ``(a_E, a_F)`` with ``a_E + a_F == 1``.

    Invariants:
        Removes the leading :math:`\sigma` dependence for a smooth density of states (measured on a model metal in
        ``tests/test_occupations.py``).

    SIESTA Mapping:
        None: SIESTA prints ``Etot`` and ``FreeEng`` only.
    """
    if kind == "fd":
        p = 2
    elif kind == "cold":
        p = 3
    else:
        p = 2 * int(order) + 2
    return 1.0 / p, (p - 1.0) / p


def extrapolated_energy(energy: float, free_energy: float, kind: str, order: int = 0) -> float:
    """Energy extrapolated to zero smearing width, :math:`a_E E + a_F F` (``extrapolation_weights``).

    Theory:
        See ``extrapolation_weights``.

    Algorithm:
        The weighted sum.

    Parameters:
        energy: :math:`E` (without the entropy term).
        free_energy: :math:`F = E - \\sigma S`.
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        :math:`E_0`, in the units of the arguments.

    Invariants:
        Equals ``energy`` when ``energy == free_energy`` (no partially occupied state).

    SIESTA Mapping:
        None.
    """
    a_e, a_f = extrapolation_weights(kind, order)
    return a_e * energy + a_f * free_energy


def _electron_count(evals: jax.Array, weights: jax.Array, mu: jax.Array, width: jax.Array, g: float,
                    kind: str, order: int) -> jax.Array:  # fmt: skip
    """``sum_k w_k g sum_n f((e_kn - mu)/width)``."""
    return jnp.sum(weights[:, None] * g * occupation((evals - mu) / width, kind, order))


def _bisect(fn: object, lo: jax.Array, hi: jax.Array, g_lo_negative: jax.Array, steps: int) -> jax.Array:
    """Bisection of a sign change of ``fn`` in ``[lo, hi]`` (``fn(lo) < 0`` when ``g_lo_negative``)."""

    def _body(_: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        a, b = bounds
        mid = 0.5 * (a + b)
        below = fn(mid) < 0.0  # type: ignore[operator]
        go_up = jnp.where(g_lo_negative, below, ~below)
        return jnp.where(go_up, mid, a), jnp.where(go_up, b, mid)

    a, b = jax.lax.fori_loop(0, steps, _body, (lo, hi))
    return 0.5 * (a + b)


def fermi_level(
    evals: jax.Array,
    weights: jax.Array,
    n_electrons: float | jax.Array,
    width: float | jax.Array,
    g: float,
    kind: str,
    order: int = 0,
) -> tuple[jax.Array, jax.Array]:
    r"""Fermi level :math:`\mu` with :math:`\sum_k w_k g \sum_n f((\varepsilon_{kn}-\mu)/\sigma) = N`, and the count error.

    Theory:
        The count :math:`N(\mu)` is continuous, :math:`0` far below the spectrum and the number of states far
        above it, so a root exists. It is monotone for Fermi-Dirac and Gaussian occupations. For
        Methfessel-Paxton and cold smearing :math:`\tilde\delta` changes sign, :math:`N(\mu)` can decrease
        locally and have several roots; plain bisection over the spectrum may then end in a root far from the
        physical one. The physical root is taken to be the one closest to the Gaussian Fermi level.

    Algorithm:
        Fermi-Dirac: the eigensolver's 64-step bisection on
        :math:`[\varepsilon_{\min} - 20T - 1, \varepsilon_{\max} + 20T + 1]` (width clipped at 1e-3 Ha for the
        bracket and 1e-8 Ha in :math:`x`), unchanged. Gaussian: the same bisection with the Gaussian count.
        Methfessel-Paxton (:math:`N \ge 1`) and cold: (1) Gaussian root :math:`\mu_G`; (2) the true count at
        ``SCAN_POINTS`` points of :math:`[\mu_G - 8\sigma, \mu_G + 8\sigma]` (``lax.map``, one count at a time,
        no array of size points x states); (3) of the intervals with a sign change of :math:`N(\mu) - N` the one
        nearest :math:`\mu_G`, refined by 64 bisection steps; if no interval changes sign (e.g. a gap much wider
        than :math:`\sigma`, where the count equals :math:`N` to rounding), the scan point with the smallest
        :math:`|N(\mu) - N|` when it is within ``COUNT_TOLERANCE_RELATIVE`` N, else a bisection of the true count
        over the whole spectrum (always bracketed). Finally the count error :math:`N(\mu) - N` is returned.

    Parameters:
        evals: Eigenvalues ``(n_k, n_states)`` (Hartree); padded k-points carry zero weight.
        weights: k-point weights ``(n_k,)``.
        n_electrons: Target count.
        width: :math:`\sigma = k_B T` (Hartree).
        g: Electrons per state (2 for ``nspin`` 1, else 1).
        kind: ``"fd"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.

    Returns:
        ``(mu, count_error)``, Hartree and electrons.

    Invariants:
        ``|count_error| <= COUNT_TOLERANCE_RELATIVE * N`` for every spectrum tested (random, degenerate levels at
        the Fermi level, gapped, non-monotone count); the caller warns otherwise.

    SIESTA Mapping:
        ``fermid`` (bisection to 1e-10 electrons with ``stepf``; SIESTA bisects the non-monotone count too).
    """
    t_eff = jnp.maximum(width, 1e-8)
    e_min = jnp.min(evals) - 20.0 * jnp.maximum(width, 1e-3) - 1.0
    e_max = jnp.max(evals) + 20.0 * jnp.maximum(width, 1e-3) + 1.0
    n_target = jnp.asarray(n_electrons, dtype=jnp.float64)
    if kind == "fd":
        mu = _fermi_dirac_bisection(evals, weights, n_target, width, g, e_min, e_max)
        return mu, _electron_count(evals, weights, mu, t_eff, g, kind, order) - n_target

    def gauss_residual(mu: jax.Array) -> jax.Array:
        return _electron_count(evals, weights, mu, t_eff, g, "mp", 0) - n_target

    mu_g = _bisect(gauss_residual, e_min, e_max, jnp.asarray(True), 64)
    if kind == "mp" and int(order) == 0:
        return mu_g, gauss_residual(mu_g)

    def residual(mu: jax.Array) -> jax.Array:
        return _electron_count(evals, weights, mu, t_eff, g, kind, order) - n_target

    grid = mu_g + t_eff * jnp.linspace(-SCAN_HALF_WIDTH, SCAN_HALF_WIDTH, SCAN_POINTS)
    vals = jax.lax.map(residual, grid)
    change = (vals[:-1] < 0.0) != (vals[1:] < 0.0)
    centre = 0.5 * (grid[:-1] + grid[1:])
    dist = jnp.where(change, jnp.abs(centre - mu_g), jnp.inf)
    j = jnp.argmin(dist)
    best = jnp.argmin(jnp.abs(vals))
    flat_ok = jnp.abs(vals[best]) <= COUNT_TOLERANCE_RELATIVE * jnp.maximum(jnp.abs(n_target), 1.0)
    branch = jnp.where(jnp.isfinite(dist[j]), 0, jnp.where(flat_ok, 1, 2))
    mu = jax.lax.switch(
        branch,
        (
            lambda: _bisect(residual, grid[j], grid[j + 1], vals[j] < 0.0, 64),
            lambda: grid[best],
            lambda: _bisect(residual, e_min, e_max, jnp.asarray(True), 128),
        ),
    )
    return mu, residual(mu)


def _fermi_dirac_bisection(
    evals: jax.Array, weights: jax.Array, n_electrons: jax.Array, temp_ha: float | jax.Array, g_spin: float,
    e_min: jax.Array, e_max: jax.Array,
) -> jax.Array:  # fmt: skip
    """The eigensolver's 64-step Fermi-Dirac bisection (the arithmetic of ``_fermi_dirac``, bit for bit)."""
    t_eff = jnp.maximum(temp_ha, 1e-8)

    def _body(_: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        x = jnp.clip((evals - mid) / t_eff, -60.0, 60.0)
        occ = 1.0 / (1.0 + jnp.exp(x))
        n_est = jnp.sum(weights[:, None] * g_spin * occ)
        lo_next = jnp.where(n_est < n_electrons, mid, lo)
        hi_next = jnp.where(n_est < n_electrons, hi, mid)
        return (lo_next, hi_next)

    lo_f, hi_f = jax.lax.fori_loop(0, 64, _body, (e_min, e_max))
    return 0.5 * (lo_f + hi_f)


__all__ = [
    "COUNT_TOLERANCE_RELATIVE",
    "MAX_MP_ORDER",
    "OCCUPATION_ALIASES",
    "OCCUPATION_FUNCTIONS",
    "canonical_occupation",
    "entropy",
    "extrapolated_energy",
    "extrapolation_weights",
    "fermi_level",
    "hermite",
    "mp_coefficient",
    "occupation",
    "occupation_kind",
    "occupation_label",
    "signed_occupations",
    "smeared_delta",
]
