r"""Batched generalized Kohn-Sham eigensolver and density/energy-density matrix assembly.

Theory:
    Solves the generalized eigenvalue problem at each Brillouin-zone wavevector
    :math:`\mathbf{k}_q`:

    .. math::
        H(\mathbf{k}_q) C(\mathbf{k}_q) = S(\mathbf{k}_q) C(\mathbf{k}_q) \varepsilon(\mathbf{k}_q),

    across all four spin modes (``nspin = 1, 2, 4, 8``), determines the chemical
    potential :math:`\mu_F` so that the total electron count
    :math:`\sum_{q,n} w_q g_s f((\varepsilon_{qn} - \mu_F)/\sigma) = N_e` with one of the occupation functions of
    ``jax_siesta.scf.occupations`` (Fermi-Dirac, Gaussian, Methfessel-Paxton, cold smearing), or one Fermi level per
    collinear channel at a fixed spin moment, and transforms
    back to real-space sparse density matrix :math:`D` and energy-density matrix :math:`E`:

    .. math::
        D_{\mu\nu}(\mathbf{T}) = \sum_q w_q e^{-i\mathbf{k}_q\cdot\mathbf{T}} \sum_n g_s f_{qn} C_{\mu n}(\mathbf{k}_q) C_{\nu n}^*(\mathbf{k}_q),
        \qquad
        E_{\mu\nu}(\mathbf{T}) = \sum_q w_q e^{-i\mathbf{k}_q\cdot\mathbf{T}} \sum_n g_s f_{qn} \varepsilon_{qn} C_{\mu n}(\mathbf{k}_q) C_{\nu n}^*(\mathbf{k}_q).

Algorithm:
    Uses ``jax.vmap`` over the k-points of a chunk, Cholesky orthogonalization :math:`S = L L^\dagger`
    with canonical orthogonalisation for a (near-)singular overlap (computed once per SCF,
    ``overlap_transform``), ``jnp.linalg.eigh`` of :math:`L^{-1} H L^{-\dagger}` (real arithmetic when all
    ``2k`` are integer and ``nspin`` is 1 or 2), and the Fermi-level search of ``occupations.fermi_level``
    (64-step bisection for the monotone functions).
    Directions of the overlap that canonical orthogonalisation discards keep their place in the
    (static-shape) spectrum as states far above the physical ones, with zero coefficients; they are never occupied.

    The k-points are processed in chunks of static size (``choose_k_batch_size``: from ``K_BATCH_MEMORY_BYTES``
    or the environment variable ``JSIESTA_K_BATCH``), the last chunk padded with zero-weight copies of the first
    k-point, in two passes: ``eigen_states`` assembles and diagonalises chunk by chunk and finds the Fermi level from all
    eigenvalues; ``density_from_states`` accumulates :math:`D` (and, on request, :math:`E`) chunk by chunk from
    the stored states, using only the first ``n_keep`` bands as :math:`D = A A^\dagger`,
    :math:`A = C\,\mathrm{diag}(\sqrt{w f})`, or :math:`D = (C\,\mathrm{diag}(w f)) C^\dagger` when occupations
    can be negative (Methfessel-Paxton of order 1 or more). Arrays of size (k-points x edges) exist for one chunk
    at a time.

Invariants:
    - :math:`C(\mathbf{k})^\dagger S(\mathbf{k}) C(\mathbf{k}) = I`.
    - :math:`\mathrm{Tr}[D S] = N_e` and :math:`\mathrm{Tr}[E S] = E_{\text{band}}`.

SIESTA Mapping:
    Implements ``EigenSolver`` replacing ``diagon.F`` and ``compute_dm.F``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_siesta.core.types import KPointMesh, SparsePattern
from jax_siesta.scf.occupations import entropy as occupation_entropy
from jax_siesta.scf.occupations import fermi_level as occupation_fermi_level
from jax_siesta.scf.occupations import occupation as occupation_values

#: Gather tables of the Bloch assembly, ``(groups, dense)`` (see ``bloch_assembly_plan``).
AssemblyPlan = tuple[np.ndarray | jax.Array, np.ndarray | jax.Array]
#: Per-lattice-vector blocks of the Bloch assembly, ``(table, cells, edge_cell, edge_pair)`` (see ``_cell_plan``).
CellPlan = tuple[jax.Array, jax.Array, jax.Array, jax.Array]
#: Largest ratio of the entries of the dense per-lattice-vector blocks (``n_cells x n_orb^2``) to the number of
#: edges for which the Bloch sums are done as one matrix product per chunk (``_cell_plan``). Si with a DZP basis:
#: 1.27 for 2 atoms (assembly 0.13 s -> 0.002 s for 216 k-points), 3.4 for 8 atoms; above it (sparse blocks, large
#: cells) the edge gathers of ``_assembly_plan`` are used.
CELL_PLAN_MAX_FILL = 4.0

#: Relative threshold on the eigenvalues of S(k). The Cholesky factorisation is used when the smallest eigenvalue
#: exceeds this fraction of the largest (condition number below 1e8); otherwise canonical orthogonalisation drops
#: the eigen-directions at or below it. Cholesky of S with condition number kappa loses about log10(kappa) digits,
#: so at 1e8 about half of the double-precision digits remain. Scale-free (relative), unlike the former absolute
#: switch (1e-8) and floor (1e-10).
OVERLAP_DROP_RELATIVE = 1.0e-8
#: Ratio of smallest to largest eigenvalue of S(k) below which a run warns that the basis is close to linear
#: dependence (the energy then depends on digits that the overlap carries only to about 1e-10).
OVERLAP_WARN_RELATIVE = 1.0e-6
#: Margin, in Hartree, above a Gershgorin bound of the physical spectrum at which a discarded direction is placed.
#: The bound makes the discarded states sort last whatever the Hamiltonian; the margin is small enough that the
#: backward error of ``eigh`` (about 2e-16 times the largest eigenvalue) stays near 1e-13 Ha for the physical states.
DISCARDED_STATE_SHIFT_HA = 1.0e3
#: Memory budget, in bytes, of the temporaries of one chunk of k-points in the solve and the overlap transform
#: (Bloch phases and weighted edges of size k-points x edges, dense matrices of the chunk). ``choose_k_batch_size``
#: derives the number of k-points per chunk from it; the environment variable ``JSIESTA_K_BATCH`` overrides it.
K_BATCH_MEMORY_BYTES = 64 * 2**20
#: Environment variable: number of k-points per chunk of the solve (a positive integer), or ``0`` for all k-points
#: in one chunk. Unset: derived from ``K_BATCH_MEMORY_BYTES``.
K_BATCH_ENV = "JSIESTA_K_BATCH"
#: A band may be left out of the density and energy-density matrices when the magnitude of its occupation (the
#: occupation function, before weights; Methfessel-Paxton occupations can be negative) is below this at every
#: k-point; otherwise the solve falls back to all bands.
DROPPED_OCCUPATION_TOL = 1.0e-14


def choose_k_batch_size(
    n_k: int, n_edges: int, n_basis: int, n_channels: int = 1, budget_bytes: int | None = None
) -> int:
    r"""Number of k-points per chunk of the solve for a memory budget.

    Theory:
        The Bloch sums :math:`M(\mathbf{k}) = \sum_{\mathbf{T}} M(\mathbf{T}) e^{2\pi i\mathbf{k}\cdot\mathbf{T}}`
        and the back-transformation of the density matrix need, per k-point, arrays over the edges of the
        pattern (phases, weighted values, gathered dense entries) and a few dense :math:`M \times M` matrices.
        Processing the k-points in chunks bounds that memory independently of the number of k-points.

    Algorithm:
        ``JSIESTA_K_BATCH`` (an integer; ``0`` means all k-points) when set; otherwise the budget divided by an
        estimate of the bytes per k-point, ``n_channels * 16 * (4 n_edges + 4 n_basis^2)``, at least 1. The chunk
        is then balanced (``ceil(n_k / n_chunks)``) so that the padding of the last chunk is small.

    Parameters:
        n_k: Number of k-points.
        n_edges: Number of edges of the sparse pattern.
        n_basis: Dimension of the dense problem (``n_orb``, or ``2 n_orb`` for ``nspin`` 4 and 8).
        n_channels: Spin channels solved per k-point (2 for ``nspin`` 2, else 1).
        budget_bytes: Budget in bytes (default ``K_BATCH_MEMORY_BYTES``).

    Returns:
        Chunk size in ``[1, n_k]``.

    Invariants:
        Pure function of the shapes and the environment, so a compiled solve is reused for every geometry with
        the same shapes.

    SIESTA Mapping:
        None (SIESTA distributes k-points over MPI ranks and loops over them one at a time).
    """
    n_k = max(int(n_k), 1)
    env = os.environ.get(K_BATCH_ENV, "").strip()
    if env:
        try:
            value = int(env)
        except ValueError as exc:
            raise ValueError(f"{K_BATCH_ENV}={env!r}: expected an integer number of k-points (0 = all).") from exc
        batch = n_k if value <= 0 else min(value, n_k)
    else:
        budget = K_BATCH_MEMORY_BYTES if budget_bytes is None else int(budget_bytes)
        per_k = max(int(n_channels), 1) * 16 * (4 * int(n_edges) + 4 * int(n_basis) ** 2)
        batch = max(1, min(n_k, budget // max(per_k, 1)))
    n_chunks = -(-n_k // batch)
    return -(-n_k // n_chunks)


def default_n_keep(n_electrons: float, nspin: int, n_basis: int) -> int:
    r"""Number of bands kept in the density matrix: the occupied ones and a margin for the smearing tail.

    Theory:
        Only states with a non-negligible occupation contribute to :math:`D = \sum_n f_n C_n C_n^\dagger`. With
        :math:`N_e` electrons at most :math:`\lceil N_e/g\rceil` bands are fully occupied per channel (:math:`g = 2`
        for ``nspin`` 1, else 1; a collinear channel can hold up to :math:`N_e` electrons, which also covers any
        fixed spin moment). The tail above the Fermi level reaches :math:`|f| = 10^{-14}` at about :math:`32\sigma`
        for Fermi-Dirac and at about :math:`6\sigma` for the Gaussian, Methfessel-Paxton (whose tail oscillates
        through negative values) and cold occupations; in bands the margin depends on :math:`\sigma` and the
        density of states, which a static shape cannot know.

    Algorithm:
        ``ceil(N_e / g) + max(16, ceil(n_occ / 4))``, at most ``n_basis``. The solve checks at run time that every
        band left out has :math:`|f|` below ``DROPPED_OCCUPATION_TOL`` at every k-point and otherwise uses all
        bands, so the margin only decides how often that fallback is taken.

    Parameters:
        n_electrons: Electron count :math:`N_e`.
        nspin: Spin mode ``1, 2, 4, 8``.
        n_basis: Number of bands (``n_orb``, or ``2 n_orb`` for ``nspin`` 4 and 8).

    Returns:
        ``n_keep`` in ``[1, n_basis]``.

    Invariants:
        Pure function of its arguments (a static shape).

    SIESTA Mapping:
        SIESTA's ``compute_dm`` likewise skips states whose occupation is below a threshold (``occtol``).
    """
    g = 2.0 if nspin == 1 else 1.0
    n_occ = int(math.ceil(float(n_electrons) / g - 1e-9))
    margin = max(16, int(math.ceil(n_occ / 4)))
    return int(max(1, min(int(n_basis), n_occ + margin)))


def _assembly_plan(src_orb: jax.Array, dst_orb: jax.Array, n_orb: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Host index tables that turn the edge-to-dense scatter-add into two gathers; ``None`` for traced patterns.

    ``groups[u, j]`` lists the edges of the ``u``-th distinct ``(src, dst)`` pair in edge order (padded with
    ``n_edges``, a zero slot); ``dense[mu * n_orb + nu]`` is that pair's ``u`` (or ``n_pairs``, a zero slot).
    """
    try:
        src = np.asarray(src_orb, dtype=np.int64)
        dst = np.asarray(dst_orb, dtype=np.int64)
    except (TypeError, jax.errors.TracerArrayConversionError):
        return None
    n_edges = int(src.shape[0])
    flat = src * n_orb + dst
    order = np.argsort(flat, kind="stable")
    uniq, start, counts = np.unique(flat[order], return_index=True, return_counts=True)
    m_max = int(counts.max()) if counts.size else 1
    groups = np.full((uniq.shape[0], m_max), n_edges, dtype=np.int64)
    rows = np.repeat(np.arange(uniq.shape[0], dtype=np.int64), counts)
    cols = np.arange(n_edges, dtype=np.int64) - np.repeat(start, counts)
    groups[rows, cols] = order
    dense = np.full(n_orb * n_orb, uniq.shape[0], dtype=np.int64)
    dense[uniq] = np.arange(uniq.shape[0], dtype=np.int64)
    return groups, dense


def bloch_assembly_plan(
    pattern: SparsePattern, kmesh: KPointMesh, nspin: int
) -> tuple[AssemblyPlan | CellPlan | None, bool]:
    r"""Host-side data the eigensolver derives from a concrete pattern and k-mesh, computed once.

    Theory:
        The Bloch sums :math:`H_{\mu\nu}(\mathbf{k}) = \sum_{\mathbf{T}} H_{\mu\nu}(\mathbf{T})
        e^{2\pi i \mathbf{k}\cdot\mathbf{T}}` group the edges of each orbital pair; when every
        :math:`2\mathbf{k}` is integer and ``nspin`` is 1 or 2 the Bloch matrices are real.

    Algorithm:
        Builds the assembly plan and the real-arithmetic flag from the concrete arrays. The plan is
        ``_cell_plan`` when the dense blocks of the lattice vectors with edges hold at most
        ``CELL_PLAN_MAX_FILL`` times ``n_edges`` entries: the Bloch sums (and the fold of D and E back to the
        edges) are then one matrix product ``(k, T) x (T, N^2)`` per chunk. Otherwise it is the gather tables of
        ``_assembly_plan``.
        Passing them to ``solve``/``overlap_transform`` lets a caller compile those methods with the pattern and
        k-mesh as traced arguments (one compilation for every geometry with the same shapes) without losing the
        gather assembly or the real path. The tables are placed on the device once, as ``int32`` when the
        indices fit, so that a compiled solve called every SCF iteration does not convert host arrays each time
        (for 64 Si atoms with a DZP basis they are 27 MB of ``int64``).

    Parameters:
        pattern: Concrete ``SparsePattern``.
        kmesh: Concrete ``KPointMesh``.
        nspin: Spin mode ``1, 2, 4, 8``.

    Returns:
        ``(assembly_plan, real_k)``: the cell plan or the ``(groups, dense)`` index tables as device arrays
        (``None`` if the pattern is traced) and whether the Bloch problem is real.

    Invariants:
        Pure function of the pattern indices, the k-points and ``nspin``.

    SIESTA Mapping:
        The index bookkeeping of ``diagon``/``cdiag`` for the Bloch sums, done once per pattern.
    """
    return _device_assembly_plan(pattern), _real_bloch_problem(kmesh.kpoints_frac, nspin)


def _cell_plan(pattern: SparsePattern) -> CellPlan | None:
    """Per-lattice-vector blocks of a concrete pattern, or ``None`` when the dense blocks would be too large.

    ``table[c, mu * n_orb + nu]`` is the edge of pair ``(mu, nu)`` in the ``c``-th lattice vector that has edges
    (``n_edges``, a zero slot, where there is none); ``cells`` are those vectors; ``edge_cell[e]`` and
    ``edge_pair[e]`` place edge ``e`` back. ``None`` for a traced pattern, when two edges share a pair and a lattice
    vector, or when the blocks hold more than ``CELL_PLAN_MAX_FILL`` times ``n_edges`` entries.
    """
    try:
        src = np.asarray(pattern.src_orb, dtype=np.int64)
        dst = np.asarray(pattern.dst_unit_orb, dtype=np.int64)
        cell_idx = np.asarray(pattern.edge_cell_idx, dtype=np.int64)
        shifts = np.asarray(pattern.cell_shifts, dtype=np.float64)
    except (TypeError, jax.errors.TracerArrayConversionError):
        return None
    n_orb, n_edges = int(pattern.n_orb), int(src.shape[0])
    if n_edges == 0:
        return None
    used, edge_cell = np.unique(cell_idx, return_inverse=True)
    if used.shape[0] * n_orb * n_orb > CELL_PLAN_MAX_FILL * n_edges:
        return None
    pair = src * n_orb + dst
    key = edge_cell * (n_orb * n_orb) + pair
    if np.unique(key).shape[0] != n_edges:
        return None
    table = np.full((used.shape[0], n_orb * n_orb), n_edges, dtype=np.int64)
    table[edge_cell, pair] = np.arange(n_edges, dtype=np.int64)
    dtype = jnp.int32 if max(n_edges, n_orb * n_orb) < 2**31 - 1 else jnp.int64
    return (jnp.asarray(table, dtype=dtype), jnp.asarray(shifts[used]), jnp.asarray(edge_cell, dtype=dtype),
            jnp.asarray(pair, dtype=dtype))  # fmt: skip


def _device_assembly_plan(pattern: SparsePattern) -> AssemblyPlan | CellPlan | None:
    """Assembly plan of a concrete pattern as device arrays: ``_cell_plan`` when it applies, else the gather
    tables of ``_assembly_plan`` (``int32`` when the indices fit); ``None`` for a traced pattern."""
    cells = _cell_plan(pattern)
    if cells is not None:
        return cells
    plan = _assembly_plan(pattern.src_orb, pattern.dst_unit_orb, pattern.n_orb)
    if plan is None:
        return None
    top = max(int(plan[0].max(initial=0)), int(plan[1].max(initial=0)))
    dtype = jnp.int32 if top < 2**31 - 1 else jnp.int64
    return jnp.asarray(plan[0], dtype=dtype), jnp.asarray(plan[1], dtype=dtype)


def _bloch_phases(
    kpts: jax.Array, pattern: SparsePattern, real: bool, plan: AssemblyPlan | CellPlan | None
) -> jax.Array:
    """Phases for ``_assemble_with_phases`` with ``plan``: per lattice vector ``(n_k, n_cells)`` for a cell plan,
    else per edge ``(n_k, n_edges)`` (``_edge_phases``)."""
    if plan is not None and len(plan) == 4:
        arg = 2.0 * jnp.pi * (kpts @ plan[1].T)
        return jnp.cos(arg) if real else jnp.exp(1j * arg)
    return _edge_phases(kpts, pattern.cell_shifts, pattern.edge_cell_idx, real)


def _bloch_assemble(
    edge_vals: jax.Array,
    src_orb: jax.Array,
    dst_orb: jax.Array,
    edge_shifts: jax.Array,
    kpoints_frac: jax.Array,
    n_orb: int,
    plan: AssemblyPlan | None = None,
) -> jax.Array:
    """Assemble ``(n_k, n_orb, n_orb)`` complex matrices from sparse real/complex edges.

    With a concrete pattern the periodic images of each ``(mu, nu)`` pair are summed through a padded gather and placed
    by a second gather (``_assembly_plan``); the XLA CPU scatter-add with repeated indices costs microseconds per edge.
    """
    phases = jnp.exp(2j * jnp.pi * (kpoints_frac @ edge_shifts.T))  # (n_k, n_edges)
    weighted = phases * edge_vals[None, :]  # (n_k, n_edges)
    n_k = kpoints_frac.shape[0]
    if plan is None:
        plan = _assembly_plan(src_orb, dst_orb, n_orb)
    if plan is None:
        mats = jnp.zeros((n_k, n_orb, n_orb), dtype=jnp.complex128)
        return mats.at[:, src_orb, dst_orb].add(weighted)
    groups, dense = plan
    zero = jnp.zeros((n_k, 1), dtype=weighted.dtype)
    pair_sums = jnp.sum(jnp.concatenate([weighted, zero], axis=1)[:, groups], axis=2)  # (n_k, n_pairs)
    return jnp.concatenate([pair_sums, zero], axis=1)[:, dense].reshape(n_k, n_orb, n_orb).astype(jnp.complex128)


def _edge_phases(kpts: jax.Array, cell_shifts: jax.Array, edge_cell_idx: jax.Array, real: bool) -> jax.Array:
    """Bloch phases ``exp(2 pi i k.T)`` per (k, edge), ``(n_k, n_edges)``: one per lattice vector, then gathered.

    ``real`` (every ``2k`` integer) gives ``cos(2 pi k.T)``, the real part, in real arithmetic.
    """
    arg = 2.0 * jnp.pi * (kpts @ cell_shifts.astype(jnp.float64).T)  # (n_k, n_cells)
    ph = jnp.cos(arg) if real else jnp.exp(1j * arg)
    return ph[:, edge_cell_idx]


def _assemble_with_phases(
    phases: jax.Array,
    edge_vals: jax.Array,
    src: jax.Array,
    dst: jax.Array,
    n_orb: int,
    plan: AssemblyPlan | CellPlan | None,
) -> jax.Array:
    """Dense ``(n_k, n_orb, n_orb)`` Bloch matrices from edge values and the phases of ``_bloch_phases``.

    With a cell plan the blocks of each lattice vector are filled by one gather and summed with a matrix product,
    ``H(k) = sum_T e^{2 pi i k.T} H(T)``; otherwise the phase-weighted edges are summed per pair (``_bloch_assemble``).
    """
    n_k = phases.shape[0]
    if plan is not None and len(plan) == 4:
        dtype = jnp.result_type(phases.dtype, edge_vals.dtype)
        blocks = jnp.concatenate([edge_vals, jnp.zeros((1,), edge_vals.dtype)])[plan[0]].astype(dtype)
        return (phases.astype(dtype) @ blocks).reshape(n_k, n_orb, n_orb)
    weighted = phases * edge_vals[None, :]
    if plan is None:
        mats = jnp.zeros((n_k, n_orb, n_orb), dtype=weighted.dtype)
        return mats.at[:, src, dst].add(weighted)
    groups, dense = plan
    zero = jnp.zeros((n_k, 1), dtype=weighted.dtype)
    pair_sums = jnp.sum(jnp.concatenate([weighted, zero], axis=1)[:, groups], axis=2)
    return jnp.concatenate([pair_sums, zero], axis=1)[:, dense].reshape(n_k, n_orb, n_orb)


def _block_diag2(m: jax.Array) -> jax.Array:
    """``diag(M, M)`` for a batch ``(..., n, n)``."""
    z = jnp.zeros_like(m)
    return jnp.concatenate([jnp.concatenate([m, z], axis=-1), jnp.concatenate([z, m], axis=-1)], axis=-2)


def _chunk_overlaps(
    s_sparse: jax.Array,
    phases: jax.Array,
    pattern: SparsePattern,
    nspin: int,
    real_k: bool,
    plan: AssemblyPlan | CellPlan | None,
) -> jax.Array:
    """Bloch overlaps of a chunk ``(c, M, M)``: ``S(k)``, or ``diag(S, S)`` for ``nspin`` 4 and 8."""
    vals = jnp.real(s_sparse) if real_k else s_sparse.astype(jnp.complex128)
    s_k = _assemble_with_phases(phases, vals, pattern.src_orb, pattern.dst_unit_orb, pattern.n_orb, plan)
    if not real_k:
        s_k = s_k.astype(jnp.complex128)
    return _block_diag2(s_k) if nspin in (4, 8) else s_k


def _chunk_hamiltonians(
    h_sparse: jax.Array,
    phases: jax.Array,
    pattern: SparsePattern,
    nspin: int,
    real_k: bool,
    plan: AssemblyPlan | CellPlan | None,
) -> jax.Array:
    """Bloch Hamiltonians of a chunk ``(n_ch, c, M, M)``: one per collinear channel, or the 2N spinor matrix."""
    src, dst, n_orb = pattern.src_orb, pattern.dst_unit_orb, pattern.n_orb

    def _asm(edges: jax.Array, real: bool) -> jax.Array:
        vals = jnp.real(edges) if real else edges.astype(jnp.complex128)
        mat = _assemble_with_phases(phases, vals, src, dst, n_orb, plan)
        return mat if real else mat.astype(jnp.complex128)

    if nspin in (1, 2):
        return jnp.stack([_asm(h_sparse[ch], real_k) for ch in range(nspin)], axis=0)
    h_uu = _asm(h_sparse[0], False)
    h_dd = _asm(h_sparse[1], False)
    h_ud = _asm((h_sparse[2] + 1j * h_sparse[3]).astype(jnp.complex128), False)
    h_du = jnp.swapaxes(jnp.conj(h_ud), -1, -2)
    top = jnp.concatenate([h_uu, h_ud], axis=2)
    bot = jnp.concatenate([h_du, h_dd], axis=2)
    return jnp.concatenate([top, bot], axis=1)[None]


def _chunk_count(n_k: int, k_batch: int | None) -> tuple[int, int]:
    """``(chunk, n_chunks)`` for ``n_k`` k-points; ``None`` or ``<= 0`` means one chunk."""
    chunk = n_k if (k_batch is None or int(k_batch) <= 0) else min(int(k_batch), n_k)
    chunk = max(chunk, 1)
    return chunk, -(-n_k // chunk)


def _chunked(x: jax.Array, chunk: int, zero_pad: bool = False) -> jax.Array:
    """Reshape the leading axis into ``(n_chunks, chunk)``, padding with copies of entry 0 (or zeros)."""
    n = int(x.shape[0])
    n_chunks = -(-n // chunk)
    pad = n_chunks * chunk - n
    if pad:
        fill = jnp.zeros((pad,) + x.shape[1:], dtype=x.dtype) if zero_pad else jnp.repeat(x[:1], pad, axis=0)
        x = jnp.concatenate([x, fill], axis=0)
    return x.reshape((n_chunks, chunk) + x.shape[1:])


def _overlap_transform_chunked(
    s_sparse: jax.Array,
    pattern: SparsePattern,
    kpts: jax.Array,
    nspin: int,
    real_k: bool,
    plan: AssemblyPlan | CellPlan | None,
    k_batch: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(X, min eig S, max eig S, n discarded)`` per k-point, assembling and factorising S(k) chunk by chunk."""
    n_k = int(kpts.shape[0])
    chunk, n_chunks = _chunk_count(n_k, k_batch)

    def _one(kp: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        ph = _bloch_phases(kp, pattern, real_k, plan)
        return jax.vmap(_overlap_transform_and_eigenvalues)(_chunk_overlaps(s_sparse, ph, pattern, nspin, real_k, plan))

    if n_chunks == 1:
        return _one(kpts)
    out = jax.lax.map(_one, _chunked(kpts, chunk))
    return tuple(o.reshape((n_chunks * chunk,) + o.shape[2:])[:n_k] for o in out)  # type: ignore[return-value]


class KSStates(NamedTuple):
    r"""Kohn-Sham states of one solve, stored chunk by chunk, with the Fermi level and the band energy.

    Theory:
        Eigenvalues :math:`\varepsilon_{n\mathbf{k}}`, coefficients :math:`C_{\mu n}(\mathbf{k})` and the weighted
        occupations :math:`g\,w_{\mathbf{k}} f(\varepsilon_{n\mathbf{k}} - \mu_F)` from which the density and
        energy-density matrices follow.

    Algorithm:
        Produced by ``GeneralizedEigenSolver.eigen_states`` (all ``M`` bands) or by the partial solver of
        ``jax_siesta.scf.subset_solver`` (the lowest ``nb <= M`` bands); consumed by ``density_from_states``.
        Arrays are laid out ``(n_chunks, n_channels, chunk, ...)``; padded k-points (last chunk) have zero weight.

    Parameters:
        evals: Eigenvalues, Hartree, ``(n_chunks, n_ch, chunk, nb)``.
        evecs: Coefficients ``(n_chunks, n_ch, chunk, M, nb)`` (bands as columns, ``M`` basis functions).
        w_occ: :math:`g\,w_{\mathbf{k}} f_{n\mathbf{k}}`, ``(n_chunks, n_ch, chunk, nb)``; negative entries
            occur with Methfessel-Paxton occupations of order 1 or more.
        fermi_ha: Fermi level, Hartree (the mean of the two channel levels with a fixed spin moment).
        e_band_ha: Band energy :math:`\sum g w f \varepsilon`, Hartree.
        entropy_ha: :math:`-\sigma \sum g w S`, Hartree, with the generalised entropy of the occupation function.
        band_max_occ: Largest :math:`|f|` of each band over the channels and k-points ``(nb,)``.
        fermi_spin_ha: Fermi level of each channel ``(n_ch,)`` (all equal without a fixed spin moment).
        count_error: Electron count at the Fermi level(s) minus the target (the larger channel error with a
            fixed spin moment).

    Invariants:
        ``sum(w_occ) == N_e`` to the precision of the Fermi-level search (``count_error``); eigenvalues ascending
        per k-point.

    SIESTA Mapping:
        The eigenvalues and eigenvectors ``diagon`` keeps between its two passes over the k-points (with
        ``Diag.Memory`` the eigenvectors are stored, otherwise recomputed).
    """

    evals: jax.Array
    evecs: jax.Array
    w_occ: jax.Array
    fermi_ha: jax.Array
    e_band_ha: jax.Array
    entropy_ha: jax.Array
    band_max_occ: jax.Array
    fermi_spin_ha: jax.Array | None = None
    count_error: jax.Array | None = None


def _eigen_states(
    h_sparse: jax.Array,
    x_k: jax.Array,
    pattern: SparsePattern,
    kpts: jax.Array,
    weights: jax.Array,
    n_electrons: float | jax.Array,
    temp_ha: float | jax.Array,
    nspin: int,
    real_k: bool,
    plan: AssemblyPlan | CellPlan | None,
    k_batch: int | None,
    kind: str = "fd",
    order: int = 0,
    spin_moment: float | jax.Array | None = None,
) -> KSStates:
    """First pass: per chunk the Bloch Hamiltonians and ``eigh(X^H H X)``; then the Fermi level(s) from all bands.

    ``kind``/``order`` select the occupation function (``jax_siesta.scf.occupations``); the Fermi-Dirac path without
    a fixed moment is the arithmetic of the code before the other functions existed (bit for bit). With
    ``spin_moment`` (``nspin`` 2 only) each channel has its own Fermi level, with ``(N + m)/2`` and ``(N - m)/2``
    electrons.
    """
    n_k = int(kpts.shape[0])
    chunk, n_chunks = _chunk_count(n_k, k_batch)

    def _one(args: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        kp, x = args
        ph = _bloch_phases(kp, pattern, real_k, plan)
        h_k = _chunk_hamiltonians(h_sparse, ph, pattern, nspin, real_k, plan)  # (n_ch, c, M, M)
        return jax.vmap(jax.vmap(_solve_with_transform_single), in_axes=(0, None))(h_k, x)

    kp_c = _chunked(kpts, chunk)
    x_c = _chunked(x_k, chunk)
    w_c = _chunked(weights, chunk, zero_pad=True)  # (n_chunks, chunk)
    if n_chunks == 1:
        ev, vec = _one((kp_c[0], x_c[0]))
        ev, vec = ev[None], vec[None]
    else:
        ev, vec = jax.lax.map(_one, (kp_c, x_c))
    return _occupy_states(ev, vec, w_c, n_electrons, temp_ha, nspin, kind, order, spin_moment)


def _occupy_states(
    ev: jax.Array,
    vec: jax.Array,
    w_c: jax.Array,
    n_electrons: float | jax.Array,
    temp_ha: float | jax.Array,
    nspin: int,
    kind: str = "fd",
    order: int = 0,
    spin_moment: float | jax.Array | None = None,
) -> KSStates:
    """Fermi level(s), occupations, band energy and entropy of eigenstates laid out ``(n_chunks, n_ch, chunk, nb)``.

    ``w_c`` are the k-point weights ``(n_chunks, chunk)`` (zero for padding). ``nb`` may be fewer bands than basis
    functions (a partial solve); the caller then checks that the bands left out are empty.
    """
    n_chunks, n_ch, chunk, m = (int(x) for x in ev.shape)
    g = 2.0 if nspin == 1 else 1.0
    wk = w_c[:, None, :, None]
    w_flat = w_c.reshape(-1)
    if spin_moment is None and kind == "fd":
        ev_flat = jnp.moveaxis(ev, 1, 2).reshape(n_chunks * chunk, n_ch * m)  # (k, channel-major bands)
        mu = _solve_fermi_level(ev_flat, w_flat, n_electrons, temp_ha, g_spin=g)
        occ = _fermi_dirac(ev, mu, temp_ha)
        occ_clip = jnp.clip(occ, 1e-15, 1.0 - 1e-15)
        s_state = -(occ_clip * jnp.log(occ_clip) + (1.0 - occ_clip) * jnp.log(1.0 - occ_clip))
        count_error = jnp.sum(wk * g * occ) - n_electrons
        mu_spin = jnp.full((n_ch,), mu)
    else:
        t_eff = jnp.maximum(temp_ha, 1e-8)
        if spin_moment is None:
            ev_flat = jnp.moveaxis(ev, 1, 2).reshape(n_chunks * chunk, n_ch * m)
            mu, count_error = occupation_fermi_level(ev_flat, w_flat, n_electrons, temp_ha, g, kind, order)
            mu_spin = jnp.full((n_ch,), mu)
        else:
            if nspin != 2:
                raise ValueError("a fixed spin moment needs nspin = 2 (two collinear channels)")
            n_tot = jnp.asarray(n_electrons, dtype=jnp.float64)
            targets = (0.5 * (n_tot + spin_moment), 0.5 * (n_tot - spin_moment))
            found = [
                occupation_fermi_level(ev[:, ch].reshape(n_chunks * chunk, m), w_flat, targets[ch], temp_ha, 1.0,
                                       kind, order)  # fmt: skip
                for ch in range(2)
            ]
            mu_spin = jnp.stack([found[0][0], found[1][0]])
            mu = 0.5 * (mu_spin[0] + mu_spin[1])
            count_error = jnp.where(jnp.abs(found[0][1]) > jnp.abs(found[1][1]), found[0][1], found[1][1])
        x = (ev - mu_spin[None, :, None, None]) / t_eff
        occ = occupation_values(x, kind, order)
        s_state = occupation_entropy(x, kind, order)
    e_band = jnp.sum(wk * g * occ * ev)
    entropy = -temp_ha * jnp.sum(wk * g * s_state)
    band_max = jnp.max(jnp.where(wk > 0.0, jnp.abs(occ), 0.0), axis=(0, 1, 2))
    return KSStates(ev, vec, g * wk * occ, mu, e_band, entropy, band_max, mu_spin, count_error)


def _density_from_states(
    states: KSStates,
    pattern: SparsePattern,
    kpts: jax.Array,
    nspin: int,
    real_k: bool,
    n_keep: int | None,
    with_edm: bool,
    with_dm: bool = True,
    plan: AssemblyPlan | CellPlan | None = None,
    signed: bool = False,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Second pass: per chunk ``A = C sqrt(w f)`` on the first ``n_keep`` bands, ``D = A A^H`` and/or
    ``E = A eps A^H``, folded back with the conjugate phases and accumulated over the chunks.

    With ``signed`` (weights that can be negative, Methfessel-Paxton of order 1 or more) the square root is not
    defined: ``D = (C w) C^H`` and ``E = (C w eps) C^H`` instead, one matrix product each as before.

    With a cell plan the fold is one matrix product per chunk into the blocks of each lattice vector,
    ``D(T) = sum_k e^{-2 pi i k.T} D(k)``, accumulated over the chunks and gathered to the edges once; otherwise
    each chunk is gathered to the edges and multiplied by the phase of each edge.
    """
    n_chunks, _, chunk, n_bands = (int(s) for s in states.evals.shape)
    m = int(states.evecs.shape[-2])  # basis dimension (a partial solve stores fewer bands than this)
    keep = n_bands if n_keep is None else max(1, min(int(n_keep), n_bands))
    n_orb = pattern.n_orb
    cells = plan is not None and len(plan) == 4
    if cells:
        _, _, edge_cell, pair = plan  # type: ignore[misc]
        src, dst = pair // n_orb, pair % n_orb
    else:
        src, dst = pattern.src_orb, pattern.dst_unit_orb
    if nspin in (1, 2):
        idx = [src * m + dst]
    else:
        idx = [src * m + dst, (src + n_orb) * m + dst + n_orb, src * m + dst + n_orb]

    def _fold(mat: jax.Array, ph_conj: jax.Array) -> jax.Array:
        """Chunk ``(n_ch, c, M, M)`` -> per lattice vector ``(n_ch, n_cells, M^2)`` or per edge."""
        flat = mat.reshape(mat.shape[0], mat.shape[1], m * m)
        if cells:
            return jnp.einsum("kc,nkp->ncp", ph_conj.astype(flat.dtype), flat)
        if nspin in (1, 2):
            return jnp.sum(ph_conj[None] * flat[:, :, idx[0]], axis=1)
        return jnp.stack([jnp.sum(ph_conj * flat[0][:, i], axis=0) for i in idx], axis=0)

    def _finish(acc: jax.Array | None) -> jax.Array | None:
        """Accumulated fold -> ``(n_ch, n_edges)`` real, or the four spinor channels (complex dtype)."""
        if acc is None:
            return None
        if nspin in (1, 2):
            s = acc[:, edge_cell, idx[0]] if cells else acc
            return jnp.real(s) if jnp.iscomplexobj(s) else s
        m_uu, m_dd, m_ud = ((acc[0][edge_cell, i] for i in idx) if cells else (acc[0], acc[1], acc[2]))
        return jnp.stack(
            [m_uu.astype(jnp.complex128), m_dd.astype(jnp.complex128),
             jnp.real(m_ud).astype(jnp.complex128), jnp.imag(m_ud).astype(jnp.complex128)], axis=0,
        )  # fmt: skip

    def _one(kp: jax.Array, vec: jax.Array, w: jax.Array, ev: jax.Array) -> tuple[jax.Array | None, jax.Array | None]:
        ph = _bloch_phases(kp, pattern, real_k, plan)
        ph_conj = ph if real_k else jnp.conj(ph)
        if signed:
            a = vec[..., :keep] * w[..., :keep][..., None, :].astype(vec.dtype)
            a_h = jnp.conj(jnp.swapaxes(vec[..., :keep], -1, -2))
        else:
            a = vec[..., :keep] * jnp.sqrt(w[..., :keep])[..., None, :].astype(vec.dtype)
            a_h = jnp.conj(jnp.swapaxes(a, -1, -2))
        dm = _fold(a @ a_h, ph_conj) if with_dm else None
        edm = _fold((a * ev[..., :keep][..., None, :].astype(vec.dtype)) @ a_h, ph_conj) if with_edm else None
        return dm, edm

    kp_c = _chunked(kpts, chunk)
    first = _one(kp_c[0], states.evecs[0], states.w_occ[0], states.evals[0])
    if n_chunks > 1:

        def _body(carry: tuple[jax.Array | None, jax.Array | None], xs: tuple[jax.Array, ...]) -> tuple[Any, None]:
            dm_c, edm_c = _one(*xs)
            dm_acc = None if dm_c is None or carry[0] is None else carry[0] + dm_c
            edm_acc = None if edm_c is None or carry[1] is None else carry[1] + edm_c
            return (dm_acc, edm_acc), None

        rest = (kp_c[1:], states.evecs[1:], states.w_occ[1:], states.evals[1:])
        first, _ = jax.lax.scan(_body, first, rest)
    return _finish(first[0]), _finish(first[1])


def _overlap_transform_and_eigenvalues(s_k: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(X, min eig S, max eig S, number of discarded directions)`` for one overlap.

    ``X = L^-dagger`` (Cholesky) when ``min eig(S) > OVERLAP_DROP_RELATIVE * max eig(S)``, else the canonical
    ``X = V diag(s^-1/2)`` with the columns of the directions at or below that threshold set exactly to zero.
    """
    s_sym = 0.5 * (s_k + s_k.conj().T)
    s_eigs, s_vecs = jnp.linalg.eigh(s_sym)
    min_s = jnp.min(s_eigs)
    max_s = jnp.max(s_eigs)
    tol = OVERLAP_DROP_RELATIVE * max_s
    kept = s_eigs > tol

    def _cholesky_path() -> jax.Array:
        l_mat = jnp.linalg.cholesky(s_sym)
        l_inv = jnp.linalg.inv(l_mat)
        return l_inv.conj().T

    def _canonical_path() -> jax.Array:
        inv_sqrt = jnp.where(kept, 1.0 / jnp.sqrt(jnp.where(kept, s_eigs, 1.0)), 0.0)
        return s_vecs * inv_sqrt[None, :].astype(s_vecs.dtype)

    x_k = jax.lax.cond(min_s > tol, _cholesky_path, _canonical_path)
    return x_k, min_s, max_s, jnp.sum(~kept)


def _overlap_transform_single(s_k: jax.Array) -> jax.Array:
    """Orthogonalising transform ``X`` of one overlap (see ``_overlap_transform_and_eigenvalues``)."""
    return _overlap_transform_and_eigenvalues(s_k)[0]


def _solve_with_transform_single(h_k: jax.Array, x_k: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Solve ``H C = S C eps`` given the orthogonalising transform ``X`` of ``S``: ``eigh(X^dagger H X)``, ``C = X U``.

    A zero column of ``X`` (a direction the canonical transform discarded) gives a zero row and column of
    ``X^dagger H X``; its diagonal element is set to a Gershgorin bound of the matrix plus
    ``DISCARDED_STATE_SHIFT_HA``, so that state sorts above every physical one and has ``C = 0``. For a Cholesky
    transform no column is zero and the matrix is passed to ``eigh`` unchanged (bit for bit).
    """
    eps, u = jnp.linalg.eigh(_orthogonal_hamiltonian(h_k, x_k))
    return eps, x_k @ u


def _orthogonal_hamiltonian(h_k: jax.Array, x_k: jax.Array) -> jax.Array:
    """``X^dagger H X`` (Hermitian part), with the discarded directions moved above the spectrum (see above)."""
    h_sym = 0.5 * (h_k + h_k.conj().T)
    h_ortho = x_k.conj().T @ h_sym @ x_k
    h_ortho = 0.5 * (h_ortho + h_ortho.conj().T)
    discarded = jnp.all(x_k == 0, axis=0)
    bound = jnp.max(jnp.sum(jnp.abs(h_ortho), axis=1))
    return jnp.where(jnp.diag(discarded), (bound + DISCARDED_STATE_SHIFT_HA).astype(h_ortho.dtype), h_ortho)


def _solve_generalized_eigh_single(h_k: jax.Array, s_k: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Solve ``H C = S C eps`` via Cholesky orthogonalization (with Löwdin eigendecomp fallback)."""
    return _solve_with_transform_single(h_k, _overlap_transform_single(s_k))


def _map_k(fn, args: tuple[jax.Array, ...], k_batch_size: int | None):  # type: ignore[no-untyped-def]
    n_k = int(args[0].shape[0])
    if k_batch_size is None or k_batch_size <= 0 or n_k <= k_batch_size:
        return jax.vmap(fn)(*args)
    return jax.lax.map(lambda a: fn(*a), args, batch_size=int(k_batch_size))


def batched_overlap_transform(s_k: jax.Array, k_batch_size: int | None = None) -> jax.Array:
    r"""Orthogonalising transforms :math:`X(\mathbf{k})` with :math:`X^\dagger S X = I` for a batch of overlaps.

    Theory:
        For a Hermitian positive-definite :math:`S`, :math:`X = L^{-\dagger}` with :math:`S = L L^\dagger` turns
        :math:`H C = S C \varepsilon` into the standard problem :math:`(X^\dagger H X) U = U \varepsilon`,
        :math:`C = X U`. For a (near-)singular :math:`S = V s V^\dagger` canonical orthogonalisation is used,
        :math:`X = V s^{-1/2}` restricted to the eigen-directions with :math:`s_i > \tau s_{\max}`
        (:math:`\tau` = ``OVERLAP_DROP_RELATIVE`` = 1e-8): the variational space is the range of :math:`S`, and
        a direction the basis cannot represent to working precision is removed instead of amplified by
        :math:`s_i^{-1/2}`.

    Algorithm:
        Per k-point: ``eigh(S)``, then the Cholesky branch when :math:`s_{\min} > \tau s_{\max}` and the canonical
        branch otherwise (``jax.lax.cond``). The canonical :math:`X` keeps the shape :math:`m \times m` with the
        columns of the discarded directions exactly zero, which the solve recognises (see
        ``batched_generalized_eigh``). ``S`` does not change during an SCF, so the driver computes this once and
        passes it to every ``GeneralizedEigenSolver.solve`` call.

    Parameters:
        s_k: Hermitian overlaps of shape ``(n_k, m, m)`` (real symmetric or complex Hermitian).
        k_batch_size: Optional maximum k-points per vectorized batch.

    Returns:
        ``X`` of shape ``(n_k, m, m)`` and the dtype of ``s_k``.

    Invariants:
        - :math:`X^\dagger S X = I` on the Cholesky branch; on the canonical branch :math:`X^\dagger S X` is the
          diagonal 0/1 mask of the retained eigen-directions.
        - The result equals the transform built inside ``batched_generalized_eigh`` for the same ``s_k``.
        - Changing branch, or the number of discarded directions, as the geometry moves changes the variational
          space, so the energy is not a smooth function of the positions across such a point.

    SIESTA Mapping:
        Corresponds to the overlap factorisation step of ``rdiag``/``cdiag`` (``Src/diag``), done there on every call.
        SIESTA has no fallback: its Cholesky factorisation stops the run when :math:`S` is not positive definite.
    """
    return _map_k(_overlap_transform_single, (s_k,), k_batch_size)


def _fermi_dirac(eps: jax.Array, mu: jax.Array, temp_ha: float | jax.Array) -> jax.Array:
    """Numerically stable Fermi-Dirac occupation in ``[0, 1]``."""
    t_eff = jnp.maximum(temp_ha, 1e-8)
    x = jnp.clip((eps - mu) / t_eff, -60.0, 60.0)
    return 1.0 / (1.0 + jnp.exp(x))


def _solve_fermi_level(
    evals: jax.Array,
    weights: jax.Array,
    n_electrons: float | jax.Array,
    temp_ha: float | jax.Array,
    g_spin: float,
) -> jax.Array:
    """Determine chemical potential ``mu_F`` via 64-step bisection."""
    e_min = jnp.min(evals) - 20.0 * jnp.maximum(temp_ha, 1e-3) - 1.0
    e_max = jnp.max(evals) + 20.0 * jnp.maximum(temp_ha, 1e-3) + 1.0

    def _body(_: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        occ = _fermi_dirac(evals, mid, temp_ha)
        n_est = jnp.sum(weights[:, None] * g_spin * occ)
        lo_next = jnp.where(n_est < n_electrons, mid, lo)
        hi_next = jnp.where(n_est < n_electrons, hi, mid)
        return (lo_next, hi_next)

    lo_f, hi_f = jax.lax.fori_loop(0, 64, _body, (e_min, e_max))
    return 0.5 * (lo_f + hi_f)


def _entropy_term(occ: jax.Array, weights: jax.Array, temp_ha: float | jax.Array, g_spin: float) -> jax.Array:
    """Compute electronic entropy contribution ``-T * S_el`` (Hartree, negative)."""
    occ_clip = jnp.clip(occ, 1e-15, 1.0 - 1e-15)
    s_per_state = -(occ_clip * jnp.log(occ_clip) + (1.0 - occ_clip) * jnp.log(1.0 - occ_clip))
    return -temp_ha * jnp.sum(weights[:, None] * g_spin * s_per_state)


def batched_generalized_eigh(
    h_k: jax.Array,
    s_k: jax.Array,
    k_batch_size: int | None = None,
    x_k: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    r"""Solve batched :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` with configurable k-batching.

    Theory:
        Diagonalizes independent Hermitian pencils across Brillouin-zone wavevectors
        :math:`\mathbf{k}_1, \dots, \mathbf{k}_{N_k}`.

    Algorithm:
        Executes full ``jax.vmap`` when ``k_batch_size is None`` or ``n_k <= k_batch_size``,
        otherwise dispatches bounded batches via ``jax.lax.map(..., batch_size=k_batch_size)``
        to cap peak workspace memory on GPU/CPU. The orthogonalising transform of ``S`` is
        ``x_k`` when given (``batched_overlap_transform``), otherwise it is computed here; either way
        one ``eigh`` of :math:`X^\dagger H X` follows per k-point. A direction discarded by the canonical
        transform (a zero column of ``X``) gets the eigenvalue :math:`b + 10^3` Ha, :math:`b` the largest absolute
        row sum of :math:`X^\dagger H X` (a bound of its spectrum), and a zero coefficient vector.

    Parameters:
        h_k: Complex Hermitian Hamiltonians of shape ``(n_k, m, m)``.
        s_k: Complex Hermitian positive-definite overlaps of shape ``(n_k, m, m)``.
        k_batch_size: Optional maximum k-points per vectorized batch.
        x_k: Optional precomputed ``batched_overlap_transform(s_k)``; ``s_k`` is then not used.

    Returns:
        Tuple ``(eigenvalues, eigenvectors)`` of shapes ``(n_k, m)`` and ``(n_k, m, m)``.

    Invariants:
        - Output eigenvalues and eigenvectors agree across batch sizes to machine precision.
        - Preserves :math:`C(\mathbf{k})^\dagger S(\mathbf{k}) C(\mathbf{k}) = I` on the physical states; the
          :math:`m_{\text{drop}}` discarded directions are the last eigenvalues, above every physical one by more
          than 1e3 Ha, with :math:`C = 0`, so they never carry charge.

    SIESTA Mapping:
        Batched k-point diagonalization driver replacing ``diagon.F`` k-point loops.
    """
    if x_k is None:
        x_k = batched_overlap_transform(s_k, k_batch_size)
    return _map_k(_solve_with_transform_single, (h_k, x_k), k_batch_size)  # type: ignore[no-any-return]


def _real_bloch_problem(kpts: jax.Array, nspin: int) -> bool:
    """True when every k-point has ``2k`` integer and ``nspin`` is 1 or 2: then ``H(k)`` and ``S(k)`` are real.

    Needs concrete k-points (a closed-over mesh); for traced k-points the complex path is kept.
    """
    if nspin not in (1, 2):
        return False
    try:
        k_np = np.asarray(kpts, dtype=np.float64)
    except (TypeError, jax.errors.TracerArrayConversionError):
        return False
    return bool(np.all(2.0 * k_np == np.round(2.0 * k_np)))


@dataclass(frozen=True)
class OverlapConditioning:
    r"""How close the overlap matrices :math:`S(\mathbf{k})` of a basis are to singular.

    Theory:
        A basis of atomic orbitals becomes linearly dependent when orbitals of near atoms (or many diffuse
        zetas) span nearly the same functions; the smallest eigenvalue :math:`s_{\min}` of :math:`S(\mathbf{k})`
        then approaches zero. Below ``drop_relative`` times the largest eigenvalue the eigensolver discards the
        direction (canonical orthogonalisation), which makes the variational space smaller than the basis.

    Algorithm:
        Plain record built by ``overlap_conditioning`` or by the SCF driver from the eigenvalues its transform
        computes; ``summary`` and ``warning`` format it.

    Parameters:
        min_eigenvalue: Smallest eigenvalue of :math:`S(\mathbf{k})` over the k-points (dimensionless).
        max_eigenvalue: Largest eigenvalue of :math:`S(\mathbf{k})` over the k-points.
        k_index_min: Index of the k-point of ``min_eigenvalue``.
        kpoint_min: That k-point, fractional reciprocal coordinates.
        n_discarded: Discarded eigen-directions per k-point, counted in orbital space (for ``nspin`` 4 and 8
            the spinor problem discards twice as many).
        drop_relative: The relative threshold that was applied (``OVERLAP_DROP_RELATIVE``).

    Invariants:
        ``total_discarded == 0`` exactly when every k-point used the Cholesky factorisation.

    SIESTA Mapping:
        None: SIESTA stops in its Cholesky factorisation when :math:`S` is not positive definite and prints no
        such diagnostic.
    """

    min_eigenvalue: float
    max_eigenvalue: float
    k_index_min: int
    kpoint_min: tuple[float, float, float]
    n_discarded: tuple[int, ...]
    drop_relative: float = OVERLAP_DROP_RELATIVE

    @property
    def total_discarded(self) -> int:
        """Discarded directions summed over the k-points."""
        return int(sum(self.n_discarded))

    @property
    def ratio(self) -> float:
        """Smallest over largest eigenvalue (an inverse condition number)."""
        return self.min_eigenvalue / self.max_eigenvalue if self.max_eigenvalue > 0.0 else float("nan")

    def _k_text(self) -> str:
        k = self.kpoint_min
        return f"k-point {self.k_index_min} = ({k[0]:.4f}, {k[1]:.4f}, {k[2]:.4f})"

    def summary(self) -> str:
        """One line for the output header of a run.

        Theory:
            The smallest eigenvalue of the overlap, its ratio to the largest and the number of discarded
            directions say how close the basis is to linear dependence.

        Algorithm:
            Formats the fields, for example ``overlap: smallest eigenvalue 3.100e-02 (largest 4.2000, ratio
            7.38e-03) at k-point 0 = (0.0000, 0.0000, 0.0000); 0 direction(s) discarded``.

        Returns:
            The line, without a prefix or trailing newline.

        Invariants:
            Pure function of the record.

        SIESTA Mapping:
            None.
        """
        return (
            f"overlap: smallest eigenvalue {self.min_eigenvalue:.3e} (largest {self.max_eigenvalue:.4f}, ratio "
            f"{self.ratio:.2e}) at {self._k_text()}; {self.total_discarded} direction(s) discarded"
        )

    def warning(self) -> str | None:
        """Warning text when directions were discarded or the basis is close to linear dependence.

        Theory:
            Discarded directions shrink the variational space; a ratio below ``OVERLAP_WARN_RELATIVE`` means the
            energy depends on digits of the overlap near the round-off level.

        Algorithm:
            The discard message takes precedence; otherwise the near-dependence message when
            ``ratio < OVERLAP_WARN_RELATIVE``.

        Returns:
            The message, or ``None`` for a well-conditioned overlap.

        Invariants:
            ``None`` exactly when ``total_discarded == 0`` and ``ratio >= OVERLAP_WARN_RELATIVE``.

        SIESTA Mapping:
            None.
        """
        if self.total_discarded > 0:
            bad = [i for i, n in enumerate(self.n_discarded) if n > 0]
            return (
                f"The overlap matrix is singular to working precision: {self.total_discarded} eigen-direction(s) of "
                f"S(k) at or below {self.drop_relative:g} times its largest eigenvalue were discarded (canonical "
                f"orthogonalisation) at {len(bad)} of {len(self.n_discarded)} k-point(s) (first: k-point {bad[0]}, "
                f"{self.n_discarded[bad[0]]} direction(s)); smallest eigenvalue {self.min_eigenvalue:.3e} at "
                f"{self._k_text()}. The variational space is smaller than the basis and the energy is not smooth "
                "in the positions here. Check for atoms too close together or reduce the basis (zetas, radii)."
            )
        if self.ratio < OVERLAP_WARN_RELATIVE:
            return (
                f"Basis close to linear dependence: smallest eigenvalue of S(k) {self.min_eigenvalue:.3e} = "
                f"{self.ratio:.2e} times the largest at {self._k_text()}."
            )
        return None


def conditioning_from_eigenvalues(
    min_s: np.ndarray | jax.Array,
    max_s: np.ndarray | jax.Array,
    n_drop: np.ndarray | jax.Array,
    kpoints_frac: np.ndarray | jax.Array,
    spinor: bool = False,
) -> OverlapConditioning:
    r"""Build an ``OverlapConditioning`` from per-k extreme eigenvalues and discarded counts.

    Theory:
        See ``OverlapConditioning``.

    Algorithm:
        Minimum and maximum over the k-points on the host; for the spinor overlap ``diag(S, S)`` of ``nspin``
        4 and 8 the discarded count is halved to the orbital space.

    Parameters:
        min_s: Smallest eigenvalue of :math:`S(\mathbf{k})` per k-point ``(n_k,)``.
        max_s: Largest eigenvalue per k-point ``(n_k,)``.
        n_drop: Discarded directions per k-point ``(n_k,)``.
        kpoints_frac: k-points ``(n_k, 3)``.
        spinor: The counts are those of the :math:`2N \times 2N` spinor overlap.

    Returns:
        The record.

    Invariants:
        Concrete (host) arrays only; not traceable.

    SIESTA Mapping:
        None.
    """
    mn = np.asarray(min_s, dtype=np.float64).reshape(-1)
    mx = np.asarray(max_s, dtype=np.float64).reshape(-1)
    nd = np.asarray(n_drop, dtype=np.int64).reshape(-1)
    kp = np.asarray(kpoints_frac, dtype=np.float64).reshape(-1, 3)
    i_min = int(np.argmin(mn))
    return OverlapConditioning(
        min_eigenvalue=float(mn[i_min]),
        max_eigenvalue=float(np.max(mx)),
        k_index_min=i_min,
        kpoint_min=(float(kp[i_min, 0]), float(kp[i_min, 1]), float(kp[i_min, 2])),
        n_discarded=tuple(int(n) // 2 if spinor else int(n) for n in nd),
    )


def overlap_conditioning(
    s_sparse: jax.Array,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    assembly_plan: AssemblyPlan | CellPlan | None = None,
) -> OverlapConditioning:
    r"""Smallest and largest eigenvalue of the Bloch overlaps and the directions the eigensolver would discard.

    Theory:
        :math:`S(\mathbf{k}) = \sum_{\mathbf{T}} S(\mathbf{T}) e^{2\pi i \mathbf{k}\cdot\mathbf{T}}` is
        Hermitian positive semi-definite; its smallest eigenvalue measures how close the basis is to linear
        dependence at :math:`\mathbf{k}`. Directions with :math:`s_i \le` ``OVERLAP_DROP_RELATIVE``
        :math:`s_{\max}` are discarded by the eigensolver.

    Algorithm:
        Bloch assembly of the :math:`N \times N` overlaps and ``eigvalsh`` per k-point (one extra diagonalisation
        of :math:`S` per k-point, independent of the spin mode), in chunks of ``choose_k_batch_size`` k-points
        and with NumPy's eigenvalue-only LAPACK routine on the host (2 to 2.6x faster than ``jnp`` ``eigh`` on the
        laptop CPU, which computes the vectors too). For the report of a run; the SCF driver gets the same numbers
        from its own transform without this extra cost.

    Parameters:
        s_sparse: Sparse overlap ``(n_edges,)``.
        pattern: ``SparsePattern`` of the overlap.
        kmesh: ``KPointMesh`` of the run.
        assembly_plan: Optional gather tables from ``bloch_assembly_plan``.

    Returns:
        ``OverlapConditioning`` (``summary()`` gives the line of the output header).

    Invariants:
        ``n_discarded`` equals the number of zero columns of ``overlap_transform`` for ``nspin`` 1 and 2.

    SIESTA Mapping:
        None (SIESTA has no such diagnostic).
    """
    if assembly_plan is None:
        assembly_plan = _device_assembly_plan(pattern)
    kpts = jnp.asarray(kmesh.kpoints_frac, dtype=jnp.float64)
    n_k = int(kpts.shape[0])
    chunk = choose_k_batch_size(n_k, pattern.n_edges, pattern.n_orb)
    s_vals = jnp.asarray(s_sparse).astype(jnp.complex128)
    parts = []
    for start in range(0, n_k, chunk):
        ph = _bloch_phases(kpts[start : start + chunk], pattern, False, assembly_plan)
        s_k = np.asarray(_assemble_with_phases(ph, s_vals, pattern.src_orb, pattern.dst_unit_orb, pattern.n_orb,
                                               assembly_plan))  # fmt: skip
        parts.append(np.linalg.eigvalsh(0.5 * (s_k + np.conj(np.swapaxes(s_k, -1, -2)))))
    w = np.concatenate(parts, axis=0)
    mn, mx = w[:, 0], w[:, -1]
    return conditioning_from_eigenvalues(mn, mx, np.sum(w <= OVERLAP_DROP_RELATIVE * mx[:, None], axis=1),
                                         kmesh.kpoints_frac)  # fmt: skip


class GeneralizedEigenSolver:
    r"""Batched JAX generalized Kohn-Sham eigensolver implementing ``EigenSolver``.

    Theory:
        Solves :math:`H(\mathbf{k})C = S(\mathbf{k})C\varepsilon` across all
        ``nspin in (1, 2, 4, 8)`` sectors using exact Bloch phases and one of the occupation functions of
        ``jax_siesta.scf.occupations`` (Fermi-Dirac by default), optionally at a fixed spin moment.

    Algorithm:
        Processes the k-points in chunks (``jax.vmap`` inside a chunk, ``lax.map``/``lax.scan`` over chunks),
        builds spin-1/2 or 2-spinor matrices, diagonalizes, solves for :math:`\mu_F`, and contracts the occupied
        eigenstates back onto the sparse real-space edge list (``eigen_states`` then ``density_from_states``;
        ``solve`` does both).

    Invariants:
        - :math:`C^\dagger S C = I` and :math:`\mathrm{Tr}[D S] = N_e`.
        - Output ``dm_out`` and ``edm_out`` preserve exact Hermitian symmetry.
        - Results are independent of the chunk size up to rounding.

    SIESTA Mapping:
        Implements ``EigenSolver`` replacing ``diagon.F`` and ``compute_dm.F``.
    """

    def __init__(self, k_batch_size: int | None = None) -> None:
        self.k_batch_size = k_batch_size

    def _batch(self, k_batch_size: int | None, n_k: int, n_edges: int, n_basis: int, n_channels: int) -> int:
        """Chunk size: the argument, else the constructor's, else ``choose_k_batch_size``; ``<= 0`` means all."""
        eff = self.k_batch_size if k_batch_size is None else k_batch_size
        if eff is None:
            return choose_k_batch_size(n_k, n_edges, n_basis, n_channels)
        return n_k if int(eff) <= 0 else min(int(eff), n_k)

    def _overlap_blocks(
        self,
        s_sparse: jax.Array,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        nspin: int,
        real_k: bool,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
    ) -> jax.Array:
        """Bloch overlaps ``S(k)`` (``(n_k, N, N)``), or ``diag(S, S)`` (``(n_k, 2N, 2N)``) for ``nspin = 4, 8``."""
        if assembly_plan is None:
            assembly_plan = _device_assembly_plan(pattern)
        ph = _bloch_phases(kmesh.kpoints_frac, pattern, real_k, assembly_plan)
        return _chunk_overlaps(s_sparse, ph, pattern, nspin, real_k, assembly_plan)

    def overlap_transform(
        self,
        s_sparse: jax.Array,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        nspin: int,
        k_batch_size: int | None = None,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
        real_k: bool | None = None,
    ) -> jax.Array:
        r"""Orthogonalising transforms of the Bloch overlaps, for reuse across the calls of ``solve``.

        Theory:
            :math:`X(\mathbf{k})` with :math:`X^\dagger S(\mathbf{k}) X = I` (see ``batched_overlap_transform``);
            :math:`S` is fixed during an SCF, so :math:`X` is too.

        Algorithm:
            Assembles :math:`S(\mathbf{k})` (block-diagonal :math:`2N \times 2N` for ``nspin = 4, 8``; real when
            every ``2k`` is integer and ``nspin`` is 1 or 2, as in ``solve``) and factorises it, chunk by chunk.

        Parameters:
            s_sparse: Sparse overlap ``(n_edges,)``.
            pattern: Static ``SparsePattern``.
            kmesh: ``KPointMesh`` PyTree.
            nspin: Spin mode ``1, 2, 4, 8``.
            k_batch_size: Optional k-points per chunk (default ``choose_k_batch_size``; ``<= 0`` all at once).
            assembly_plan: Optional gather tables from ``bloch_assembly_plan`` (needed for a traced pattern).
            real_k: Optional real-arithmetic flag from ``bloch_assembly_plan`` (needed for traced k-points).

        Returns:
            ``(n_k, M, M)`` transforms, ``M = N`` or ``2N``.

        Invariants:
            - ``solve(..., s_transform=overlap_transform(...))`` equals ``solve(...)`` without it.

        SIESTA Mapping:
            The overlap factorisation of ``rdiag``/``cdiag``, hoisted out of the SCF loop.
        """
        return self.overlap_transform_and_conditioning(
            s_sparse, pattern, kmesh, nspin, k_batch_size, assembly_plan, real_k
        )[0]

    def overlap_transform_and_conditioning(
        self,
        s_sparse: jax.Array,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        nspin: int,
        k_batch_size: int | None = None,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
        real_k: bool | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        r"""``overlap_transform`` together with the extreme eigenvalues of :math:`S(\mathbf{k})` it computes.

        Theory:
            As ``overlap_transform``; the eigenvalues of :math:`S` decide the branch and are returned for
            ``conditioning_from_eigenvalues``.

        Algorithm:
            One ``eigh(S)`` per k-point inside the transform; no extra diagonalisation. Chunks of k-points as in
            ``solve``, so the Bloch phases of all k-points and edges are never held at once.

        Parameters:
            s_sparse: Sparse overlap ``(n_edges,)``.
            pattern: Static ``SparsePattern``.
            kmesh: ``KPointMesh`` PyTree.
            nspin: Spin mode ``1, 2, 4, 8``.
            k_batch_size: Optional k-points per chunk (default ``choose_k_batch_size``; ``<= 0`` all at once).
            assembly_plan: Optional gather tables from ``bloch_assembly_plan``.
            real_k: Optional real-arithmetic flag from ``bloch_assembly_plan``.

        Returns:
            ``(X, min_s, max_s, n_drop)``: transforms ``(n_k, M, M)``, smallest and largest eigenvalue of
            :math:`S(\mathbf{k})` and number of discarded directions ``(n_k,)`` (of the :math:`2N` spinor
            overlap for ``nspin`` 4 and 8).

        Invariants:
            ``X`` equals ``overlap_transform(...)`` for the same arguments.

        SIESTA Mapping:
            The overlap factorisation of ``rdiag``/``cdiag``, hoisted out of the SCF loop.
        """
        if real_k is None:
            real_k = _real_bloch_problem(kmesh.kpoints_frac, nspin)
        if assembly_plan is None:
            assembly_plan = _device_assembly_plan(pattern)
        m = pattern.n_orb * (2 if nspin in (4, 8) else 1)
        batch = self._batch(k_batch_size, kmesh.n_k, pattern.n_edges, m, 1)
        return _overlap_transform_chunked(s_sparse, pattern, kmesh.kpoints_frac, nspin, real_k, assembly_plan, batch)

    def eigen_states(
        self,
        h_sparse: jax.Array,
        s_sparse: jax.Array | None,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        n_electrons: float | jax.Array,
        electronic_temp_ha: float | jax.Array,
        nspin: int,
        k_batch_size: int | None = None,
        s_transform: jax.Array | None = None,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
        real_k: bool | None = None,
        occupation: tuple[str, int] = ("fd", 0),
        spin_moment: float | jax.Array | None = None,
    ) -> KSStates:
        r"""First pass of the solve: eigenstates at every k-point, Fermi level, band energy and entropy.

        Theory:
            :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` for every k-point and channel; :math:`\mu_F`
            from :math:`\sum_{\mathbf{k}n} w_{\mathbf{k}} g f((\varepsilon_{n\mathbf{k}} - \mu_F)/\sigma) = N_e`.
            With a fixed spin moment :math:`m` (``nspin`` 2) one level per channel, :math:`N_\uparrow = (N+m)/2`,
            :math:`N_\downarrow = (N-m)/2`; the occupations and the entropy are those of each channel.

        Algorithm:
            Per chunk of k-points: Bloch phases (one per lattice vector, gathered to the edges; real cosines
            when every ``2k`` is integer and ``nspin`` is 1 or 2), gather assembly of :math:`H(\mathbf{k})` and
            ``eigh`` of :math:`X^\dagger H X` with the precomputed transform. Then the Fermi-level search of
            ``jax_siesta.scf.occupations.fermi_level`` over all eigenvalues (per channel with a fixed moment).

        Parameters:
            h_sparse: Sparse Hamiltonian ``(n_spin_mat, n_edges)`` (channels as in ``solve``).
            s_sparse: Sparse overlap ``(n_edges,)``; used (and needed) only when ``s_transform`` is not given.
            pattern: ``SparsePattern``.
            kmesh: ``KPointMesh``.
            n_electrons: Target electron count.
            electronic_temp_ha: Smearing temperature :math:`k_B T` (Hartree).
            nspin: Spin mode ``1, 2, 4, 8``.
            k_batch_size: Optional k-points per chunk (default ``choose_k_batch_size``; ``<= 0`` all at once).
            s_transform: Optional ``overlap_transform(...)``.
            assembly_plan: Optional gather tables from ``bloch_assembly_plan``.
            real_k: Optional real-arithmetic flag from ``bloch_assembly_plan``.
            occupation: ``(kind, order)`` from ``jax_siesta.scf.occupations.occupation_kind`` (default
                Fermi-Dirac).
            spin_moment: Fixed total moment :math:`N_\uparrow - N_\downarrow` (Bohr magnetons), ``nspin`` 2
                only; ``None`` for one common Fermi level.

        Returns:
            ``KSStates``.

        Invariants:
            Eigenvalues and Fermi level independent of the chunk size up to rounding.

        SIESTA Mapping:
            The diagonalisation pass of ``diagk``/``diag2k`` and the Fermi level of ``fermid``.
        """
        if real_k is None:
            real_k = _real_bloch_problem(kmesh.kpoints_frac, nspin)
        if assembly_plan is None:
            assembly_plan = _device_assembly_plan(pattern)
        m = pattern.n_orb * (2 if nspin in (4, 8) else 1)
        n_ch = 2 if nspin == 2 else 1
        batch = self._batch(k_batch_size, kmesh.n_k, pattern.n_edges, m, n_ch)
        x_k = s_transform
        if x_k is None:
            if s_sparse is None:
                raise ValueError("eigen_states needs s_sparse or s_transform.")
            x_k = _overlap_transform_chunked(s_sparse, pattern, kmesh.kpoints_frac, nspin, real_k, assembly_plan,
                                             batch)[0]  # fmt: skip
        return _eigen_states(h_sparse, x_k, pattern, kmesh.kpoints_frac, kmesh.weights, n_electrons,
                             electronic_temp_ha, nspin, real_k, assembly_plan, batch, occupation[0],
                             int(occupation[1]), spin_moment)  # fmt: skip

    def density_from_states(
        self,
        states: KSStates,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        nspin: int,
        n_keep: int | None = None,
        with_edm: bool = True,
        real_k: bool | None = None,
        with_dm: bool = True,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
        signed: bool = False,
    ) -> tuple[jax.Array | None, jax.Array | None]:
        r"""Second pass of the solve: sparse density matrix and, optionally, energy-density matrix.

        Theory:
            :math:`D(\mathbf{T}) = \mathrm{Re}\sum_{\mathbf{k}} e^{-2\pi i\mathbf{k}\cdot\mathbf{T}}
            \sum_n g w_{\mathbf{k}} f_n C_n C_n^\dagger` and :math:`E` with an extra factor
            :math:`\varepsilon_n`. Bands with :math:`f_n \approx 0` do not contribute.

        Algorithm:
            Per chunk (the chunks of ``states``): :math:`A = C_{:, :n_{\text{keep}}}\,\mathrm{diag}(\sqrt{g w f})`,
            :math:`D_{\mathbf{k}} = A A^\dagger` (and :math:`E_{\mathbf{k}} = A\,\mathrm{diag}(\varepsilon)
            A^\dagger`), folded back with the conjugate phases and accumulated over the chunks (``lax.scan``):
            with a cell plan one matrix product per chunk into the blocks of each lattice vector, gathered to the
            edges at the end; otherwise the entries of the pattern gathered and multiplied by the phase per edge.
            With ``signed`` the weights enter linearly, :math:`D_{\mathbf{k}} = (C\,\mathrm{diag}(gwf))C^\dagger`
            (same cost), because the square root of a negative occupation is not defined.

        Parameters:
            states: ``KSStates`` from ``eigen_states`` (same pattern and k-mesh).
            pattern: ``SparsePattern``.
            kmesh: ``KPointMesh``.
            nspin: Spin mode ``1, 2, 4, 8``.
            n_keep: Number of lowest bands used (``None``: all). The caller is responsible for the bands left out
                being empty (``states.band_max_occ[n_keep:]``).
            with_edm: Build the energy-density matrix.
            real_k: Optional real-arithmetic flag (default from the k-points).
            with_dm: Build the density matrix (``False`` when only :math:`E` is wanted, e.g. after the SCF).
            assembly_plan: Optional plan from ``bloch_assembly_plan`` (default: from the concrete pattern).
            signed: Weights can be negative (``occupations.signed_occupations``); required then.

        Returns:
            ``(dm, edm)``; each is ``None`` when not requested.

        Invariants:
            ``Tr[D S] = sum(states.w_occ)`` when the bands left out are empty.

        SIESTA Mapping:
            The density-matrix pass of ``diagk``/``diag2k`` (``Dnew``, ``Enew``).
        """
        if real_k is None:
            real_k = _real_bloch_problem(kmesh.kpoints_frac, nspin)
        if assembly_plan is None:
            assembly_plan = _device_assembly_plan(pattern)
        return _density_from_states(states, pattern, kmesh.kpoints_frac, nspin, real_k, n_keep, with_edm, with_dm,
                                    assembly_plan, signed)  # fmt: skip

    def solve(
        self,
        h_sparse: jax.Array,
        s_sparse: jax.Array,
        pattern: SparsePattern,
        kmesh: KPointMesh,
        n_electrons: float | jax.Array,
        electronic_temp_ha: float | jax.Array,
        nspin: int,
        k_batch_size: int | None = None,
        s_transform: jax.Array | None = None,
        assembly_plan: AssemblyPlan | CellPlan | None = None,
        real_k: bool | None = None,
        occupation: tuple[str, int] = ("fd", 0),
        spin_moment: float | jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        r"""Solve generalized KS equations and return ``(dm_out, edm_out, fermi_ha, e_band_ha, entropy_ha)``.

        Theory:
            Constructs :math:`H(\mathbf{k}), S(\mathbf{k})` for ``nspin = 1, 2, 4, 8``,
            finds occupations at ``electronic_temp_ha``, and evaluates sparse real-space
            density and energy-density matrices.

        Algorithm:
            ``eigen_states`` followed by ``density_from_states`` with all bands and the energy-density matrix.
            With ``s_transform`` (from ``overlap_transform``, computed once per SCF) each call costs one ``eigh``
            per k-point and spin; without it the transform of ``S`` is rebuilt here. When every ``2k`` is
            integer and ``nspin`` is 1 or 2, :math:`H(\mathbf{k})` and :math:`S(\mathbf{k})` are real and the
            problem is solved in real arithmetic.

        Parameters:
            h_sparse: Sparse Hamiltonian ``(n_spin_mat, n_edges)`` (for ``nspin=8``,
                contains real/imag blocks ``[Re H_uu, Re H_dd, Re H_ud, Im H_ud]`` or
                with explicit imaginary diagonal handled via ``h_so_imag``).
            s_sparse: Sparse overlap matrix ``(n_edges,)``.
            pattern: Static ``SparsePattern``.
            kmesh: ``KPointMesh`` PyTree.
            n_electrons: Target total electron count :math:`N_e`.
            electronic_temp_ha: Electronic smearing temperature :math:`k_B T_e` (Hartree).
            nspin: Spin mode ``1, 2, 4, 8``.
            k_batch_size: Optional k-points per chunk (default ``choose_k_batch_size``; ``<= 0`` all at once).
            s_transform: Optional ``overlap_transform(s_sparse, pattern, kmesh, nspin)``.
            assembly_plan: Optional gather tables from ``bloch_assembly_plan`` (needed for a traced pattern).
            real_k: Optional real-arithmetic flag from ``bloch_assembly_plan`` (needed for traced k-points).
            occupation: ``(kind, order)`` of the occupation function (default Fermi-Dirac).
            spin_moment: Fixed total spin moment (``nspin`` 2), or ``None``.

        Returns:
            Tuple ``(dm_out, edm_out, fermi_level_ha, e_band_ha, entropy_ha)``; with a fixed moment the Fermi level
            is the mean of the two channel levels (``eigen_states`` gives both).

        Invariants:
            - ``dm_out.shape == h_sparse.shape``.
            - ``Tr[dm_out S] == n_electrons``.

        SIESTA Mapping:
            Replaces ``diagon.F`` and ``compute_dm.F``.
        """
        if real_k is None:
            real_k = _real_bloch_problem(kmesh.kpoints_frac, nspin)
        if assembly_plan is None:
            assembly_plan = _device_assembly_plan(pattern)
        states = self.eigen_states(h_sparse, s_sparse, pattern, kmesh, n_electrons, electronic_temp_ha, nspin,
                                   k_batch_size, s_transform, assembly_plan, real_k, occupation,
                                   spin_moment)  # fmt: skip
        signed = occupation[0] == "mp" and int(occupation[1]) >= 1
        dm, edm = _density_from_states(states, pattern, kmesh.kpoints_frac, nspin, real_k, None, True, True,
                                       assembly_plan, signed)  # fmt: skip
        assert dm is not None and edm is not None
        return dm, edm, states.fermi_ha, states.e_band_ha, states.entropy_ha
