r"""Band energies of a converged Hamiltonian at arbitrary k-points.

Theory:
    With the self-consistent sparse Hamiltonian :math:`H_{\mu\nu}(\mathbf{T})` and overlap
    :math:`S_{\mu\nu}(\mathbf{T})` fixed, the Kohn-Sham eigenvalues at any wavevector follow from the
    generalised eigenproblem :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` of the Bloch sums
    :math:`M(\mathbf{k}) = \sum_{\mathbf{T}} M(\mathbf{T}) e^{2\pi i \mathbf{k}\cdot\mathbf{T}}`.
    No new self-consistency is needed: this is how band structures along symmetry lines are obtained.

Algorithm:
    Bloch assembly and batched diagonalisation shared with the SCF eigensolver
    (``jax_siesta.scf.eigensolver``), in batches of k-points to bound memory (one compiled function per batch
    shape; the last batch is padded). The orthogonalising transform of :math:`S(\mathbf{k})` is computed once per
    batch and shared by the spin channels. When only energies are wanted the transformed matrices
    :math:`X^\dagger H X` are diagonalised by an eigenvalue-only LAPACK routine (NumPy) instead of ``eigh``
    with vectors, and the problem is real when every ``2k`` of the batch is integer (``nspin`` 1 and 2).

Invariants:
    - Eigenvalues are real and sorted in ascending order for every k-point and spin channel.
    - At the k-points of the SCF mesh, Fermi-Dirac occupation at the SCF Fermi level sums to the electron count.

SIESTA Mapping:
    Replaces ``bands.F`` (``BandLines`` / ``BandPoints``) and the eigenvalue output of ``diagon``.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_siesta.core.types import SparsePattern
from jax_siesta.scf.eigensolver import (
    AssemblyPlan,
    CellPlan,
    _bloch_phases,
    _chunk_hamiltonians,
    _chunk_overlaps,
    _device_assembly_plan,
    _orthogonal_hamiltonian,
    _overlap_transform_single,
    _solve_with_transform_single,
    choose_k_batch_size,
)


def band_energies(
    h_sparse: Any,
    overlap: Any,
    pattern: SparsePattern,
    kpoints_frac: Any,
    nspin: int,
    k_batch_size: int | None = None,
) -> np.ndarray:
    r"""Kohn-Sham eigenvalues of a sparse Hamiltonian at the given k-points.

    Theory:
        Solves :math:`H^\sigma(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` for each k-point. For ``nspin`` 1 and
        2 there is one :math:`N \times N` problem per spin channel; for ``nspin`` 4 and 8 the
        :math:`2N \times 2N` spinor Hamiltonian built from the channels ``[uu, dd, Re(ud), Im(ud)]`` has a single
        set of :math:`2N` bands.

    Algorithm:
        Per batch of ``k_batch_size`` k-points (compiled): Bloch assembly of :math:`H(\mathbf{k})` and
        :math:`S(\mathbf{k})`, one orthogonalising transform :math:`X` for all channels and
        :math:`X^\dagger H X` with the discarded directions of a singular overlap moved above the spectrum, as
        in the SCF; then eigenvalue-only ``numpy.linalg.eigvalsh``. Real arithmetic when every ``2k`` of the
        batch is integer and ``nspin`` is 1 or 2.

    Parameters:
        h_sparse: Hamiltonian ``(n_spin_mat, n_edges)`` in Hartree (e.g. ``SCFState.h_sparse``).
        overlap: Overlap ``(n_edges,)`` on the same pattern.
        pattern: ``SparsePattern`` of both matrices.
        kpoints_frac: k-points ``(n_k, 3)`` in fractional reciprocal coordinates.
        nspin: Spin mode ``1, 2, 4, 8``.
        k_batch_size: Number of k-points diagonalised at once (default: ``choose_k_batch_size``, from the memory
            budget of the SCF solve and ``JSIESTA_K_BATCH``).

    Returns:
        Eigenvalues in Hartree, shape ``(n_channels, n_k, n_bands)``: ``n_channels`` is 2 for ``nspin`` 2 and 1
        otherwise; ``n_bands`` is ``n_orb``, or ``2 n_orb`` for ``nspin`` 4 and 8.

    Invariants:
        - Ascending eigenvalues for each k-point and channel.
        - Independent of ``k_batch_size``.
        - When :math:`S(\mathbf{k})` is singular to working precision, the directions the eigensolver discards
          are the last bands of that k-point, more than 1e3 Ha above the physical ones (see
          ``scf.eigensolver.batched_generalized_eigh``).

    SIESTA Mapping:
        The diagonalisation part of ``bands.F``.
    """
    return _solve_bands(h_sparse, overlap, pattern, kpoints_frac, nspin, k_batch_size, False)[0]


def band_states(
    h_sparse: Any,
    overlap: Any,
    pattern: SparsePattern,
    kpoints_frac: Any,
    nspin: int,
    k_batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Kohn-Sham eigenvalues and eigenvectors of a sparse Hamiltonian at the given k-points.

    Theory:
        Same eigenproblem as :func:`band_energies`. The eigenvectors are the coefficients of the Bloch states in
        the convention of the sparse matrices,
        :math:`\psi_{n\mathbf{k}}(\mathbf{r}) = \sum_{\mathbf{T}} e^{2\pi i\mathbf{k}\cdot\mathbf{T}}
        \sum_\nu C_{\nu n}(\mathbf{k})\, \phi_\nu(\mathbf{r} - \boldsymbol{\tau}_\nu - \mathbf{A}\mathbf{T})`
        (phase of the lattice vector only, none for the position inside the cell), normalised to
        :math:`C^\dagger S(\mathbf{k}) C = 1`.

    Algorithm:
        As :func:`band_energies`, but ``eigh`` with vectors (always in complex arithmetic, so the gauge of the
        coefficients does not depend on the k-points of the batch), :math:`C = X U`.

    Parameters:
        h_sparse: Hamiltonian ``(n_spin_mat, n_edges)`` in Hartree (e.g. ``SCFState.h_sparse``).
        overlap: Overlap ``(n_edges,)`` on the same pattern.
        pattern: ``SparsePattern`` of both matrices.
        kpoints_frac: k-points ``(n_k, 3)`` in fractional reciprocal coordinates.
        nspin: Spin mode ``1, 2, 4, 8``.
        k_batch_size: Number of k-points diagonalised at once (default: ``choose_k_batch_size``).

    Returns:
        ``(energies, coefficients)``. Energies in Hartree, ``(n_channels, n_k, n_bands)`` as in
        :func:`band_energies`. Coefficients, complex, ``(n_channels, n_k, n_basis, n_bands)`` with bands as
        columns; ``n_basis`` is ``n_orb``, or ``2 n_orb`` (up block, then down block) for ``nspin`` 4 and 8.

    Invariants:
        - :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` and :math:`C^\dagger S(\mathbf{k}) C = 1`.
        - The phase of each eigenvector, and the basis inside a degenerate subspace, are arbitrary.

    SIESTA Mapping:
        The eigenvectors of ``diagk`` (``WFS.Write.For.Bands`` output), in SIESTA's phase convention for the
        lattice vectors; the coefficient of an orbital with odd m has the opposite sign of SIESTA's (factor
        ``(-1)^m`` of its real harmonics, see ``io.siesta_files``).
    """
    energies, coeffs = _solve_bands(h_sparse, overlap, pattern, kpoints_frac, nspin, k_batch_size, True)
    assert coeffs is not None
    return energies, coeffs


@partial(jax.jit, static_argnames=("nspin", "real", "want_vectors"))
def _bands_batch(
    h_edges: jax.Array,
    s_edges: jax.Array,
    kpts: jax.Array,
    pattern: SparsePattern,
    plan: AssemblyPlan | CellPlan | None,
    nspin: int,
    real: bool,
    want_vectors: bool,
) -> tuple[jax.Array, jax.Array]:
    """One batch: ``(eps, C)`` with vectors, else ``(X^H H X, 0)`` for a host eigenvalue-only solve."""
    ph = _bloch_phases(kpts, pattern, real, plan)
    x = jax.vmap(_overlap_transform_single)(_chunk_overlaps(s_edges, ph, pattern, nspin, real, plan))
    h_k = _chunk_hamiltonians(h_edges, ph, pattern, nspin, real, plan)  # (n_ch, c, M, M)
    if want_vectors:
        return jax.vmap(jax.vmap(_solve_with_transform_single), in_axes=(0, None))(h_k, x)  # type: ignore[no-any-return]
    return jax.vmap(jax.vmap(_orthogonal_hamiltonian), in_axes=(0, None))(h_k, x), jnp.zeros(())


def _solve_bands(
    h_sparse: Any,
    overlap: Any,
    pattern: SparsePattern,
    kpoints_frac: Any,
    nspin: int,
    k_batch_size: int | None,
    want_vectors: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bloch assembly and diagonalisation in batches of k-points; eigenvectors only when asked for."""
    kpts = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
    n_k = int(kpts.shape[0])
    n_basis = pattern.n_orb * (2 if nspin in (4, 8) else 1)
    n_ch = 2 if nspin == 2 else 1
    batch = (choose_k_batch_size(n_k, pattern.n_edges, n_basis, n_ch) if k_batch_size is None
             else max(1, min(int(k_batch_size), n_k)))  # fmt: skip
    plan = _device_assembly_plan(pattern)
    h_edges = jnp.asarray(h_sparse)
    s_edges = jnp.asarray(overlap)
    out: list[np.ndarray] = []
    vecs: list[np.ndarray] = []
    for start in range(0, n_k, batch):
        block = kpts[start : start + batch]
        n_real = block.shape[0]
        if n_real < batch:  # pad the last batch so that every batch has the same compiled shape
            block = np.concatenate([block, np.repeat(block[:1], batch - n_real, axis=0)], axis=0)
        real = (not want_vectors) and nspin in (1, 2) and bool(np.all(2.0 * block == np.round(2.0 * block)))
        a, b = _bands_batch(h_edges, s_edges, jnp.asarray(block), pattern, plan, nspin=nspin, real=real,
                            want_vectors=want_vectors)  # fmt: skip
        if want_vectors:
            out.append(np.asarray(a, dtype=np.float64)[:, :n_real])
            vecs.append(np.asarray(b, dtype=np.complex128)[:, :n_real])
        else:
            out.append(np.linalg.eigvalsh(np.asarray(a)[:, :n_real]).astype(np.float64))
    return np.concatenate(out, axis=1), (np.concatenate(vecs, axis=1) if want_vectors else None)


__all__ = ["band_energies", "band_states"]
