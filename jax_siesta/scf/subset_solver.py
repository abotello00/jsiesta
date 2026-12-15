r"""Partial generalised eigensolver for the SCF: the lowest states only, with LAPACK subset drivers on the host.

Theory:
    The density and energy-density matrices of an SCF iteration need only the states with a non-negligible
    occupation, :math:`D = \sum_n f_n C_n C_n^\dagger`. With :math:`N_e` electrons and :math:`M` basis functions
    these are about :math:`N_e/2` states per k-point and spin channel plus the smearing tail; for silicon with a
    DZP basis (13 orbitals, 4 electrons per atom) that is 15 % of the spectrum. A subset driver computes the
    eigenvectors of those states only: the reduction to tridiagonal form (:math:`\tfrac43 M^3` flops, half of them
    in matrix-vector products) is the same as for the full spectrum, the eigenvectors of the tridiagonal matrix
    and their back-transformation cost :math:`O(M^2 n_b)` instead of :math:`O(M^3)` for :math:`n_b` states.

    The problem :math:`H C = S C \varepsilon` is reduced with the Cholesky factor :math:`S = L L^\dagger` of the
    overlap, :math:`A = L^{-1} H L^{-\dagger}` (LAPACK ``sygst``/``hegst``, :math:`M^3` flops instead of the
    :math:`4 M^3` of two products with :math:`X = L^{-\dagger}`), :math:`A U = U \varepsilon` for the lowest
    :math:`n_b` eigenpairs (``syevr``/``heevr``, the MRRR algorithm), and :math:`C = L^{-\dagger} U` by a triangular
    solve. For a (near-)singular overlap the canonical transform :math:`X = V s^{-1/2}` of the retained directions
    (as in ``jax_siesta.scf.eigensolver``) replaces the Cholesky factor.

    Guard against truncation. The states left out must be empty. Eigenvalues are sorted, so it is enough that the
    highest computed state of every k-point and channel lies at least :math:`x_{\mathrm{tail}}\sigma` above the
    Fermi level of its channel, where :math:`x_{\mathrm{tail}}` is the smallest :math:`x` with
    :math:`\sup_{y \ge x}|f(y)| \le` ``DROPPED_OCCUPATION_TOL`` for the occupation function in use (about 32.2 for
    Fermi-Dirac; the oscillating Methfessel-Paxton tails are covered by the supremum). When it is not, the number
    of states is raised and the iteration solved again; it is never truncated silently.

Algorithm:
    ``choose_eigensolver`` turns the settings (``SCFConfig.eigensolver``, ``SCFConfig.eigenstates``; fdf
    ``Diag.Algorithm`` and ``NumberOfEigenStates``) into an ``EigensolverChoice``. ``host_overlap_factors``
    assembles :math:`S(\mathbf{k})` chunk by chunk with the compiled Bloch sums of the eigensolver, takes its
    eigenvalues (``eigvalsh``, for the conditioning report and the choice between Cholesky and canonical
    orthogonalisation) and keeps one factor per k-point on the host. ``host_eigen_states`` assembles
    :math:`H(\mathbf{k})` chunk by chunk (compiled), solves each k-point and channel with SciPy's LAPACK and returns
    ``KSStates`` with ``n_b`` bands, whose occupations come from the compiled ``_occupy_states`` of the eigensolver
    (the same Fermi-level search as the full solve). ``states_cover_occupations`` is the guard above.

Invariants:
    - :math:`C^\dagger S C = I` for the computed states; their eigenvalues equal those of the full solve to
      rounding (measured 9e-16 Ha for Si216 DZP).
    - The density and energy-density matrices equal those of the full solve when the guard holds, up to the
      occupations of the states left out (each below ``DROPPED_OCCUPATION_TOL``) and rounding.

SIESTA Mapping:
    ``Diag.Algorithm MRRR`` / ``Expert`` with ``NumberOfEigenStates`` (``diag``, ``rdiag``/``cdiag`` with
    ``dsyevr``/``dsyevx``; ``siesta_init.F`` for the count). SIESTA does not check that the states it leaves out
    are empty; jsiesta raises the count when they are not.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack

from jax_siesta.core.types import KPointMesh, SparsePattern
from jax_siesta.scf.eigensolver import (
    DISCARDED_STATE_SHIFT_HA,
    DROPPED_OCCUPATION_TOL,
    OVERLAP_DROP_RELATIVE,
    AssemblyPlan,
    CellPlan,
    KSStates,
    _bloch_phases,
    _chunk_count,
    _chunk_hamiltonians,
    _chunk_overlaps,
    _chunked,
    _occupy_states,
    default_n_keep,
)
from jax_siesta.scf.occupations import occupation as occupation_values

#: Accepted values of ``SCFConfig.eigensolver``.
EIGENSOLVER_CHOICES: tuple[str, ...] = ("auto", "full", "partial")
#: With ``eigensolver="auto"`` the partial solver is used on a CPU when the dense problem has at least this many
#: basis functions (``n_orb``, or ``2 n_orb`` for spinors). Below it the compiled full solve of all k-points at once
#: is as fast or faster (see ``docs/user_guide/performance.rst``).
PARTIAL_AUTO_MIN_BASIS = 1000
#: When the guard fails the number of states grows by this factor (and at least ``PARTIAL_GROWTH_MIN`` states).
PARTIAL_GROWTH_FACTOR = 1.5
PARTIAL_GROWTH_MIN = 16
#: LAPACK subset driver of SciPy's ``eigh``: ``"evr"`` (MRRR, ``syevr``/``heevr``) or ``"evx"`` (bisection and
#: inverse iteration, ``syevx``/``heevx``).
PARTIAL_LAPACK_DRIVERS: tuple[str, ...] = ("evr", "evx")
#: ``Diag.Algorithm`` values of SIESTA (lower case, without ``-``, ``_`` and a ``2stage`` suffix) and the jsiesta
#: solver for each: the full-spectrum algorithms give ``"full"``; MRRR, expert and ELPA, which compute a subset with
#: ``NumberOfEigenStates``, give ``"partial"`` (always the MRRR driver); ``"auto"`` is jsiesta's own default.
DIAG_ALGORITHMS: dict[str, str] = {
    "divideandconquer": "full",
    "noexpert": "full",
    "qr": "full",
    "mrrr": "partial",
    "expert": "partial",
    "elpa": "partial",
    "elpa1stage": "partial",
    "auto": "auto",
    "full": "full",
    "partial": "partial",
}


def diag_algorithm_solver(name: str) -> str:
    """The ``SCFConfig.eigensolver`` value of a SIESTA ``Diag.Algorithm`` name.

    Theory:
        SIESTA's algorithms differ in speed, not in results; the distinction that matters here is whether every
        state is computed or only the lowest ones (``NumberOfEigenStates``).

    Algorithm:
        Lower case, ``-`` and ``_`` removed, a trailing ``2stage`` (or ``2-stage``) removed, then ``DIAG_ALGORITHMS``.

    Parameters:
        name: The value of ``Diag.Algorithm``.

    Returns:
        ``"auto"``, ``"full"`` or ``"partial"``.

    Invariants:
        ``ValueError`` naming the accepted values for an unknown name.

    SIESTA Mapping:
        ``Diag.Algorithm`` of ``m_diag_option``.
    """
    key = str(name).strip().lower().replace("-", "").replace("_", "")
    if key.endswith("2stage") and key != "elpa2stage":
        key = key[: -len("2stage")]
    if key == "elpa2stage":
        key = "elpa"
    if key not in DIAG_ALGORITHMS:
        raise ValueError(
            f"{name!r} is not a known algorithm; use divide-and-Conquer, noexpert, QR (every state), MRRR, expert, "
            "ELPA (the lowest NumberOfEigenStates states, jsiesta's LAPACK subset solver) or auto."
        )
    return DIAG_ALGORITHMS[key]


@lru_cache(maxsize=None)
def occupation_tail_x(kind: str, order: int = 0, tol: float = DROPPED_OCCUPATION_TOL) -> float:
    r"""Smallest reduced energy above which every occupation is below ``tol`` in magnitude.

    Theory:
        :math:`x_{\mathrm{tail}} = \min\{x : \sup_{y \ge x} |f(y)| \le \mathrm{tol}\}` for the occupation function
        :math:`f` of ``jax_siesta.scf.occupations``. A state at :math:`x \ge x_{\mathrm{tail}}` above the Fermi
        level, and every state above it, holds less than ``tol``. The supremum matters for Methfessel-Paxton,
        whose tail changes sign.

    Algorithm:
        :math:`|f|` on a grid of step 1e-3 over :math:`[0, 60]` (``X_CLIP``), reverse running maximum, first grid
        point below ``tol``; cached per function.

    Parameters:
        kind: ``"fd"``, ``"gaussian"``, ``"mp"`` or ``"cold"``.
        order: Methfessel-Paxton order.
        tol: Occupation threshold (default ``DROPPED_OCCUPATION_TOL``).

    Returns:
        :math:`x_{\mathrm{tail}}` (dimensionless; about 32.2 for Fermi-Dirac and 1e-14).

    Invariants:
        :math:`|f(x)| \le` ``tol`` for every :math:`x \ge x_{\mathrm{tail}}` on the grid.

    SIESTA Mapping:
        None (SIESTA's ``NumberOfEigenStates`` is not checked).
    """
    x = np.arange(0.0, 60.0 + 1e-9, 1e-3)
    f = np.abs(np.asarray(occupation_values(jnp.asarray(x), kind, int(order))))
    tail_max = np.maximum.accumulate(f[::-1])[::-1]
    below = np.nonzero(tail_max <= tol)[0]
    return float(x[below[0]]) if below.size else 60.0


def resolve_eigenstates(setting: int | None, n_electrons: float, nspin: int, n_basis: int) -> int:
    r"""Number of states per k-point and channel that a partial solve computes.

    Theory:
        As SIESTA's ``NumberOfEigenStates``: a positive value is the number of states, a negative value
        :math:`-n` means :math:`n` states above the occupied ones. jsiesta's default (``None``) is the occupied
        states plus a margin of a quarter of them, at least 16 (``default_n_keep``), which also bounds the
        smearing tail for the usual temperatures; the guard of ``states_cover_occupations`` raises it when not.

    Algorithm:
        Occupied states :math:`\lceil N_e/g \rceil` (:math:`g = 2` for ``nspin`` 1, else 1, which also covers any
        fixed spin moment); the count is clipped to ``[occupied + 1, n_basis]`` (SIESTA likewise needs at least
        one empty state to place the Fermi level).

    Parameters:
        setting: ``SCFConfig.eigenstates`` (``None``, a positive count or a negative margin).
        n_electrons: Electron count.
        nspin: Spin mode ``1, 2, 4, 8``.
        n_basis: Dimension of the dense problem (``n_orb``, or ``2 n_orb`` for ``nspin`` 4 and 8).

    Returns:
        States per k-point and channel, in ``[1, n_basis]``.

    Invariants:
        Pure function of its arguments (a static shape).

    SIESTA Mapping:
        ``neigwanted`` of ``siesta_init.F`` (there the minimum is the occupied states plus one per 200 K).
    """
    g = 2.0 if nspin == 1 else 1.0
    n_occ = int(math.ceil(float(n_electrons) / g - 1e-9))
    if setting is None:
        n = default_n_keep(n_electrons, nspin, n_basis)
    elif int(setting) < 0:
        n = n_occ + abs(int(setting))
    else:
        n = int(setting)
    return int(max(1, min(int(n_basis), max(n, n_occ + 1))))


@dataclass(frozen=True)
class EigensolverChoice:
    r"""The eigensolver of an SCF run and the number of states it computes.

    Theory:
        ``"full"``: all :math:`M` eigenpairs per k-point and channel, compiled (``jnp.linalg.eigh``; any device).
        ``"partial"``: the lowest ``n_states`` with a LAPACK subset driver on the host (CPU), guarded against
        truncating occupied states (module docstring).

    Algorithm:
        Plain record made by ``choose_eigensolver``; ``summary`` formats the line of the run output.

    Parameters:
        name: ``"full"`` or ``"partial"``.
        n_states: States per k-point and channel (``n_basis`` for the full solve).
        n_basis: Dimension of the dense problem.
        n_occupied: Occupied states per channel, :math:`\lceil N_e/g\rceil`.
        lapack_driver: SciPy ``eigh`` driver of the partial solve (``"evr"`` or ``"evx"``).
        reason: Why this solver (the setting or the automatic rule).

    Invariants:
        ``n_states == n_basis`` for ``"full"``; ``n_occupied < n_states <= n_basis`` or ``n_states == n_basis``.

    SIESTA Mapping:
        ``Diag.Algorithm`` and ``NumberOfEigenStates``.
    """

    name: str
    n_states: int
    n_basis: int
    n_occupied: int
    lapack_driver: str = "evr"
    reason: str = ""

    @property
    def partial(self) -> bool:
        """True for the partial (host LAPACK subset) solver."""
        return self.name == "partial"

    def summary(self, n_states: int | None = None) -> str:
        """One line for the output of a run.

        Theory:
            Which solver, how many states of how many, and why.

        Algorithm:
            Formats the record; ``n_states`` overrides the count (the count after the guard raised it).

        Parameters:
            n_states: Count to print instead of ``self.n_states``.

        Returns:
            The line, without a prefix.

        Invariants:
            Pure function of the record.

        SIESTA Mapping:
            None.
        """
        if not self.partial:
            return f"eigensolver: full (all {self.n_basis} states per k-point and spin channel, jnp.linalg.eigh); {self.reason}"
        n = self.n_states if n_states is None else int(n_states)
        algo = "MRRR, ?syevr/?heevr" if self.lapack_driver == "evr" else "expert, ?syevx/?heevx"
        return (
            f"eigensolver: partial (LAPACK subset, {algo}): lowest {n} of {self.n_basis} states per k-point and "
            f"spin channel ({self.n_occupied} occupied), raised automatically if a state left out could hold "
            f"charge; {self.reason}"
        )


def choose_eigensolver(
    eigensolver: str,
    eigenstates: int | None,
    n_electrons: float,
    nspin: int,
    n_basis: int,
    backend: str | None = None,
    lapack_driver: str = "evr",
) -> EigensolverChoice:
    r"""Resolve the eigensolver settings of a run into the solver used and the number of states.

    Theory:
        The partial solver saves the eigenvectors of the empty states; it pays off for large dense problems
        (measured crossover near ``PARTIAL_AUTO_MIN_BASIS`` basis functions on a 4-core laptop). It runs on the
        host CPU with SciPy's LAPACK, so on an accelerator the compiled full solve stays the default.

    Algorithm:
        ``"full"`` and ``"partial"`` are taken as given (``"partial"`` with ``eigenstates`` covering the whole
        basis is the full spectrum computed by the subset path). ``"auto"``: partial when the default JAX backend
        is the CPU and ``n_basis >= PARTIAL_AUTO_MIN_BASIS``, or when ``eigenstates`` is given on a CPU; full
        otherwise.

    Parameters:
        eigensolver: ``"auto"``, ``"full"`` or ``"partial"`` (``SCFConfig.eigensolver``).
        eigenstates: ``SCFConfig.eigenstates`` (see ``resolve_eigenstates``).
        n_electrons: Electron count.
        nspin: Spin mode ``1, 2, 4, 8``.
        n_basis: Dimension of the dense problem.
        backend: JAX backend name (default ``jax.default_backend()``).
        lapack_driver: ``"evr"`` or ``"evx"``.

    Returns:
        ``EigensolverChoice``.

    Invariants:
        Raises ``ValueError`` for an unknown solver or driver.

    SIESTA Mapping:
        ``Diag.Algorithm`` (default divide-and-conquer, all states) and ``NumberOfEigenStates``.
    """
    if eigensolver not in EIGENSOLVER_CHOICES:
        raise ValueError(f"eigensolver={eigensolver!r}; expected one of {EIGENSOLVER_CHOICES}.")
    if lapack_driver not in PARTIAL_LAPACK_DRIVERS:
        raise ValueError(f"lapack_driver={lapack_driver!r}; expected one of {PARTIAL_LAPACK_DRIVERS}.")
    backend = jax.default_backend() if backend is None else backend
    g = 2.0 if nspin == 1 else 1.0
    n_occ = int(math.ceil(float(n_electrons) / g - 1e-9))
    name = eigensolver
    if eigensolver == "auto":
        if backend != "cpu":
            name, reason = "full", f"automatic choice on the {backend} backend"
        elif eigenstates is not None:
            name, reason = "partial", "automatic choice: a number of states was given"
        elif n_basis >= PARTIAL_AUTO_MIN_BASIS:
            name, reason = "partial", f"automatic choice on the CPU for {n_basis} >= {PARTIAL_AUTO_MIN_BASIS} basis functions"
        else:
            name, reason = "full", f"automatic choice on the CPU for {n_basis} < {PARTIAL_AUTO_MIN_BASIS} basis functions"
    else:
        reason = f"requested ({eigensolver})"
    if name == "full":
        return EigensolverChoice("full", int(n_basis), int(n_basis), n_occ, lapack_driver, reason)
    n_states = resolve_eigenstates(eigenstates, n_electrons, nspin, n_basis)
    return EigensolverChoice("partial", n_states, int(n_basis), n_occ, lapack_driver, reason)


def grown_states(n_states: int, n_basis: int) -> int:
    """Next count after a failed guard: ``max(1.5 n, n + 16)``, at most ``n_basis``.

    Theory:
        Geometric growth bounds the number of repeated solves by a logarithm of ``n_basis``.

    Algorithm:
        ``min(n_basis, max(ceil(PARTIAL_GROWTH_FACTOR n), n + PARTIAL_GROWTH_MIN))``.

    Parameters:
        n_states: Current count.
        n_basis: Dimension of the problem.

    Returns:
        New count, ``> n_states`` unless already ``n_basis``.

    Invariants:
        Monotone in ``n_states``.

    SIESTA Mapping:
        None.
    """
    return int(min(int(n_basis), max(int(math.ceil(PARTIAL_GROWTH_FACTOR * n_states)), n_states + PARTIAL_GROWTH_MIN)))


def states_cover_occupations(
    states: KSStates, temp_ha: float, occupation: tuple[str, int], weights_chunked: jax.Array | np.ndarray
) -> tuple[bool, float]:
    r"""Whether the states left out by a partial solve are empty (the guard of the module docstring).

    Theory:
        With eigenvalues sorted per k-point and channel, every state left out lies above the highest computed one.
        If that is :math:`x_{\mathrm{tail}}\sigma` or more above the Fermi level of its channel, every state left
        out has :math:`|f| \le` ``DROPPED_OCCUPATION_TOL``.

    Algorithm:
        :math:`x_{\min} = \min_{\mathbf{k}, s} (\varepsilon_{\mathbf{k}s,\mathrm{last}} - \mu_s)/\sigma` over the
        k-points with non-zero weight, compared with ``occupation_tail_x``; :math:`\sigma` is clipped at 1e-8 Ha as
        in the occupations.

    Parameters:
        states: ``KSStates`` of a partial solve.
        temp_ha: Smearing width :math:`\sigma` (Hartree) of the solve.
        occupation: ``(kind, order)``.
        weights_chunked: k-point weights in the chunk layout ``(n_chunks, chunk)``.

    Returns:
        ``(ok, x_min)``.

    Invariants:
        ``ok`` implies that ``D`` and ``E`` of the partial solve equal those of the full solve up to the
        occupations below the tolerance.

    SIESTA Mapping:
        None.
    """
    ev_last = np.asarray(states.evals)[..., -1]  # (n_chunks, n_ch, chunk)
    mu = np.asarray(states.fermi_spin_ha if states.fermi_spin_ha is not None else
                    np.full((ev_last.shape[1],), float(states.fermi_ha)))  # fmt: skip
    w = np.asarray(weights_chunked)[:, None, :]
    x = (ev_last - mu[None, :, None]) / max(float(temp_ha), 1e-8)
    x_min = float(np.min(np.where(w > 0.0, x, np.inf)))
    return x_min >= occupation_tail_x(*occupation), x_min


@dataclass
class HostOverlapFactors:
    r"""Per-k-point factors of the overlap for the partial solve, kept on the host.

    Theory:
        :math:`S(\mathbf{k}) = L L^\dagger` (Cholesky) when the smallest eigenvalue exceeds
        ``OVERLAP_DROP_RELATIVE`` times the largest; otherwise the canonical transform :math:`X = V s^{-1/2}` of
        the retained directions (as ``eigensolver.batched_overlap_transform``, without the zero columns).

    Algorithm:
        Built by ``host_overlap_factors``; ``factors[i]`` is ``("chol", L)`` (Fortran order) or ``("canon", X)``
        for k-point ``i`` of the mesh.

    Parameters:
        factors: One entry per k-point.
        min_s: Smallest eigenvalue of :math:`S(\mathbf{k})` per k-point.
        max_s: Largest eigenvalue per k-point.
        n_drop: Discarded directions per k-point (of the spinor overlap for ``nspin`` 4 and 8).
        nspin: Spin mode.
        real_k: Real arithmetic.

    Invariants:
        ``len(factors) == n_k``.

    SIESTA Mapping:
        The Cholesky factorisation of ``rdiag``/``cdiag``, kept across the SCF iterations.
    """

    factors: list[tuple[str, np.ndarray]]
    min_s: np.ndarray
    max_s: np.ndarray
    n_drop: np.ndarray
    nspin: int
    real_k: bool


@partial(jax.jit, static_argnames=("nspin", "real_k"))
def _overlap_chunk(
    s_sparse: jax.Array, kp: jax.Array, pattern: SparsePattern, plan: Any, nspin: int, real_k: bool
) -> jax.Array:
    """Bloch overlaps of a chunk of k-points ``(c, M, M)`` (compiled once per shape)."""
    return _chunk_overlaps(s_sparse, _bloch_phases(kp, pattern, real_k, plan), pattern, nspin, real_k, plan)


@partial(jax.jit, static_argnames=("nspin", "real_k"))
def _hamiltonian_chunk(
    h_sparse: jax.Array, kp: jax.Array, pattern: SparsePattern, plan: Any, nspin: int, real_k: bool
) -> jax.Array:
    """Bloch Hamiltonians of a chunk of k-points ``(n_ch, c, M, M)`` (compiled once per shape)."""
    return _chunk_hamiltonians(h_sparse, _bloch_phases(kp, pattern, real_k, plan), pattern, nspin, real_k, plan)


_occupy_compiled = jax.jit(_occupy_states, static_argnames=("nspin", "kind", "order"))


def host_overlap_factors(
    s_sparse: jax.Array,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    nspin: int,
    plan: AssemblyPlan | CellPlan | None,
    real_k: bool,
    k_batch: int,
) -> HostOverlapFactors:
    r"""Cholesky factor (or canonical transform) of :math:`S(\mathbf{k})` at every k-point, on the host.

    Theory:
        See ``HostOverlapFactors``; :math:`S` is fixed during an SCF, so the factors are computed once.

    Algorithm:
        Per chunk of ``k_batch`` k-points the compiled Bloch sums of the eigensolver; per k-point
        ``scipy.linalg.eigh(..., eigvals_only=True)`` (for the conditioning and the branch) and
        ``scipy.linalg.cholesky``, or ``eigh`` with vectors for the canonical branch. For ``nspin`` 4 and 8 the
        overlap is ``diag(S, S)`` and so is its factor.

    Parameters:
        s_sparse: Sparse overlap ``(n_edges,)``.
        pattern: Sparse pattern.
        kmesh: k-point mesh.
        nspin: Spin mode.
        plan: Assembly plan of ``bloch_assembly_plan``.
        real_k: Real arithmetic (every ``2k`` integer, ``nspin`` 1 or 2).
        k_batch: k-points per chunk.

    Returns:
        ``HostOverlapFactors``.

    Invariants:
        ``L L^dagger = S(k)`` to rounding on the Cholesky branch; ``X^dagger S X = I`` on the canonical one.

    SIESTA Mapping:
        ``rdiag``/``cdiag`` factorise :math:`S` on every call; here once per SCF.
    """
    kpts = jnp.asarray(kmesh.kpoints_frac, dtype=jnp.float64)
    n_k = int(kpts.shape[0])
    chunk, _ = _chunk_count(n_k, k_batch)
    factors: list[tuple[str, np.ndarray]] = []
    mins, maxs, drops = [], [], []
    for start in range(0, n_k, chunk):
        kp = _chunked(kpts[start : start + chunk], chunk)[0]
        s_c = np.asarray(_overlap_chunk(s_sparse, kp, pattern, plan, nspin=nspin, real_k=real_k))
        for i in range(min(chunk, n_k - start)):
            s_k = s_c[i]
            w = sla.eigh(s_k, eigvals_only=True, check_finite=False)
            tol = OVERLAP_DROP_RELATIVE * w[-1]
            mins.append(w[0])
            maxs.append(w[-1])
            drops.append(int(np.sum(w <= tol)))
            if w[0] > tol:
                factors.append(("chol", np.asfortranarray(sla.cholesky(s_k, lower=True, check_finite=False))))
            else:
                w_v, v = sla.eigh(s_k, check_finite=False)
                keep = w_v > tol
                factors.append(("canon", np.asfortranarray(v[:, keep] / np.sqrt(w_v[keep])[None, :])))
    return HostOverlapFactors(factors, np.asarray(mins), np.asarray(maxs), np.asarray(drops), nspin, real_k)


def _solve_one(h_k: np.ndarray, factor: tuple[str, np.ndarray], n_states: int, driver: str) -> tuple[np.ndarray, np.ndarray]:
    """Lowest ``n_states`` eigenpairs of ``H C = S C eps`` with the factor of ``S``; ``(eps, C)``, ``C`` ``(M, n)``.

    On the canonical branch with fewer retained directions than ``n_states`` the missing states are placed above
    the spectrum with zero coefficients (as in the full solve).
    """
    kind, f = factor
    m = h_k.shape[0]
    if kind == "chol":
        gst = lapack.zhegst if np.iscomplexobj(h_k) else lapack.dsygst
        a, info = gst(h_k, f, itype=1, lower=1)
        if info != 0:
            raise RuntimeError(f"LAPACK ?sygst/?hegst failed with info = {info}.")
        n_avail = m
    else:
        a = f.conj().T @ (0.5 * (h_k + h_k.conj().T)) @ f
        n_avail = f.shape[1]
    n_take = min(n_states, n_avail)
    eps, u = sla.eigh(a, lower=True, driver=driver, subset_by_index=[0, n_take - 1], overwrite_a=True,
                      check_finite=False)  # fmt: skip
    if kind == "chol":
        c = sla.solve_triangular(f, u, lower=True, trans="C" if np.iscomplexobj(u) else "T", overwrite_b=True,
                                 check_finite=False)  # fmt: skip
    else:
        c = f @ u
    if n_take < n_states:
        bound = float(np.max(np.sum(np.abs(a), axis=1))) if a.size else 0.0
        eps = np.concatenate([eps, np.full(n_states - n_take, bound + DISCARDED_STATE_SHIFT_HA)])
        c = np.concatenate([c, np.zeros((m, n_states - n_take), dtype=c.dtype)], axis=1)
    return eps, c


def host_eigen_states(
    h_sparse: jax.Array,
    factors: HostOverlapFactors,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    n_electrons: float | jax.Array,
    temp_ha: float | jax.Array,
    nspin: int,
    plan: AssemblyPlan | CellPlan | None,
    k_batch: int,
    n_states: int,
    occupation: tuple[str, int] = ("fd", 0),
    spin_moment: float | jax.Array | None = None,
    lapack_driver: str = "evr",
) -> KSStates:
    r"""Lowest ``n_states`` Kohn-Sham states at every k-point and channel, occupations and Fermi level(s).

    Theory:
        :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` for the lowest ``n_states`` eigenpairs (module
        docstring); occupations, band energy and entropy as in ``GeneralizedEigenSolver.eigen_states`` from the
        computed states. The caller checks with ``states_cover_occupations`` that the states left out are empty.

    Algorithm:
        Per chunk of ``k_batch`` k-points the compiled Bloch sums of :math:`H(\mathbf{k})` for every channel; per
        k-point and channel ``?sygst``/``?hegst`` with the Cholesky factor, ``scipy.linalg.eigh(...,
        subset_by_index=[0, n_states - 1], driver=lapack_driver)`` and a triangular solve. Padded k-points of the
        last chunk (zero weight) repeat the first k-point of the chunk. Then the compiled ``_occupy_states``.

    Parameters:
        h_sparse: Sparse Hamiltonian ``(n_spin_mat, n_edges)``.
        factors: ``host_overlap_factors`` of the same pattern and mesh.
        pattern: Sparse pattern.
        kmesh: k-point mesh.
        n_electrons: Electron count.
        temp_ha: Smearing width (Hartree).
        nspin: Spin mode.
        plan: Assembly plan.
        k_batch: k-points per chunk (the chunk layout of the returned states).
        n_states: States per k-point and channel.
        occupation: ``(kind, order)`` of the occupation function.
        spin_moment: Fixed spin moment (``nspin`` 2) or ``None``.
        lapack_driver: ``"evr"`` (MRRR) or ``"evx"`` (expert).

    Returns:
        ``KSStates`` with ``n_states`` bands: ``evals (n_chunks, n_ch, chunk, n_states)``, ``evecs (n_chunks,
        n_ch, chunk, M, n_states)``.

    Invariants:
        Same chunk layout as ``GeneralizedEigenSolver.eigen_states`` for the same ``k_batch``, so
        ``density_from_states`` accepts the result.

    SIESTA Mapping:
        The diagonalisation pass of ``diagk``/``diagg`` with ``Diag.Algorithm MRRR`` and ``NumberOfEigenStates``.
    """
    kpts = jnp.asarray(kmesh.kpoints_frac, dtype=jnp.float64)
    n_k = int(kpts.shape[0])
    chunk, n_chunks = _chunk_count(n_k, k_batch)
    real_k = factors.real_k
    kp_c = _chunked(kpts, chunk)
    ev_all: np.ndarray | None = None
    vec_all: np.ndarray | None = None
    for ic in range(n_chunks):
        h_c = np.asarray(_hamiltonian_chunk(h_sparse, kp_c[ic], pattern, plan, nspin=nspin, real_k=real_k))
        n_ch, _, m, _ = h_c.shape
        if ev_all is None:
            ev_all = np.empty((n_chunks, n_ch, chunk, n_states), dtype=np.float64)
            vec_all = np.empty((n_chunks, n_ch, chunk, m, n_states), dtype=h_c.dtype)
        assert vec_all is not None
        for i in range(chunk):
            ik = ic * chunk + i
            for ch in range(n_ch):
                if ik < n_k:
                    ev_all[ic, ch, i], vec_all[ic, ch, i] = _solve_one(h_c[ch, i], factors.factors[ik], n_states,
                                                                       lapack_driver)  # fmt: skip
                else:  # zero-weight padding: a copy of the first k-point of the chunk
                    ev_all[ic, ch, i], vec_all[ic, ch, i] = ev_all[ic, ch, 0], vec_all[ic, ch, 0]
        del h_c
    assert ev_all is not None and vec_all is not None
    w_c = _chunked(jnp.asarray(kmesh.weights, dtype=jnp.float64), chunk, zero_pad=True)
    return _occupy_compiled(  # type: ignore[no-any-return]
        jnp.asarray(ev_all), jnp.asarray(vec_all), w_c, jnp.asarray(n_electrons, dtype=jnp.float64),
        jnp.asarray(temp_ha, dtype=jnp.float64), nspin=nspin, kind=occupation[0], order=int(occupation[1]),
        spin_moment=None if spin_moment is None else jnp.asarray(spin_moment, dtype=jnp.float64),
    )  # fmt: skip


__all__ = [
    "DIAG_ALGORITHMS",
    "diag_algorithm_solver",
    "EIGENSOLVER_CHOICES",
    "PARTIAL_AUTO_MIN_BASIS",
    "EigensolverChoice",
    "HostOverlapFactors",
    "choose_eigensolver",
    "grown_states",
    "host_eigen_states",
    "host_overlap_factors",
    "occupation_tail_x",
    "resolve_eigenstates",
    "states_cover_occupations",
]
