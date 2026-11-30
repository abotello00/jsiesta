r"""Plane-wave matrix elements between Bloch states of the numerical-orbital basis.

Theory:
    The independent-particle polarisation in a plane-wave product basis is built from
    :math:`M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G}) = \langle\psi_{n\mathbf{k}}|
    e^{-i(\mathbf{q}+\mathbf{G})\cdot\mathbf{r}}|\psi_{m\mathbf{k}+\mathbf{q}}\rangle` (integral over one cell).
    With the Bloch states of :func:`jax_siesta.observables.bands.band_states`,

    .. math::

        M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G}) = C_n(\mathbf{k})^\dagger\, A(\mathbf{k}+\mathbf{q}; \mathbf{q}+\mathbf{G})\, C_m(\mathbf{k}+\mathbf{q}), \qquad A_{\mu\nu}(\mathbf{k}'; \mathbf{Q}) = \sum_{\mathbf{R}} e^{i\mathbf{k}'\cdot\mathbf{R}}\, a_{\mu,\nu\mathbf{R}}(\mathbf{Q}),

    where :math:`a_{\mu,\nu\mathbf{R}}(\mathbf{Q}) = \int \phi_\mu(\mathbf{r})\, e^{-i\mathbf{Q}\cdot\mathbf{r}}\,
    \phi_\nu(\mathbf{r}-\mathbf{R})\, d\mathbf{r}` is a sparse matrix on the pattern of the overlap, and
    :math:`a(0) = S`.

Algorithm:
    :math:`a(\mathbf{Q})` is integrated on the real-space mesh of the SCF by the C++ kernel
    ``jsiesta_planewave_gather`` (a potential-to-matrix gather with a phase for each periodic image), its Bloch sum
    uses the gather tables of the eigensolver, and the contraction with the eigenvectors is dense algebra. A second
    route, used as a test, evaluates the Bloch states on the mesh (``jsiesta_bloch_states_on_mesh``) and takes the
    Fourier transform of their product; both are the same quadrature.

Invariants:
    - :math:`a_{\nu,\mu(-\mathbf{R})}(\mathbf{Q}) = e^{i\mathbf{Q}\cdot\mathbf{R}}\, a_{\mu,\nu\mathbf{R}}(\mathbf{Q})`,
      hence :math:`M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G})^* = M_{mn}(\mathbf{k}+\mathbf{q},-\mathbf{q},-\mathbf{G})`.
    - The two routes agree to rounding.

SIESTA Mapping:
    None in SIESTA. The matrix elements of plane-wave codes (``rho_tw_g`` in ABINIT) are the same quantity.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

import jax.numpy as jnp
import numpy as np
import scipy.fft

from jax_siesta.core.ffi import load_ffi_library
from jax_siesta.core.types import BasisData, SparsePattern, Structure
from jax_siesta.grid.mesh import _pack_basis_grid_buffers
from jax_siesta.scf.eigensolver import _assembly_plan

__all__ = [
    "PlaneWaveMatrices",
    "pair_matrix_elements",
    "pair_matrix_elements_from_mesh",
    "plane_wave_vectors",
    "uniform_kmesh",
]

_FFT_THREADS = int(os.environ.get("JSIESTA_FFT_THREADS", "-1"))
_DPTR = ctypes.POINTER(ctypes.c_double)
_IPTR = ctypes.POINTER(ctypes.c_int32)
_PLAN_ARGTYPES: list[Any] = [
    _DPTR, _DPTR, _DPTR, _DPTR, _IPTR, _DPTR, _IPTR, _IPTR, _IPTR, _DPTR, _IPTR, _IPTR, _IPTR, _IPTR,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
]  # fmt: skip


def uniform_kmesh(divisions: tuple[int, int, int]) -> np.ndarray:
    r"""Gamma-centred uniform mesh of the full Brillouin zone.

    Theory:
        The points :math:`\mathbf{k} = (i_1/n_1, i_2/n_2, i_3/n_3)` in fractional reciprocal coordinates, with
        :math:`0 \le i_a < n_a`. The mesh is closed under addition modulo reciprocal lattice vectors, so
        :math:`\mathbf{k}+\mathbf{q}` of two mesh points is a mesh point.

    Algorithm:
        Index order ``(i1 * n2 + i2) * n3 + i3``.

    Parameters:
        divisions: Number of points along each reciprocal axis.

    Returns:
        Array ``(n1 n2 n3, 3)``.

    Invariants:
        The first point is Gamma; no symmetry reduction.

    SIESTA Mapping:
        ``kgrid.MonkhorstPack`` with zero displacement, without the reduction by time reversal.
    """
    axes = [np.arange(n, dtype=np.float64) / n for n in divisions]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def plane_wave_vectors(cell: Any, q_frac: Any, cutoff_ha: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Reciprocal lattice vectors with :math:`|\mathbf{q}+\mathbf{G}|^2/2` below a cut-off.

    Theory:
        The plane-wave product basis at wavevector :math:`\mathbf{q}` is the set of
        :math:`e^{i(\mathbf{q}+\mathbf{G})\cdot\mathbf{r}}` with kinetic energy up to the cut-off.

    Algorithm:
        Enumerates integer triples in a box that contains the sphere and sorts them by :math:`|\mathbf{q}+\mathbf{G}|`
        (ties in a fixed order of the integers).

    Parameters:
        cell: Lattice vectors as columns ``(3, 3)``, Bohr.
        q_frac: Wavevector in fractional reciprocal coordinates.
        cutoff_ha: Cut-off in Hartree.

    Returns:
        ``(g_int, qg_cart)``: integer coordinates ``(n_g, 3)`` and the Cartesian vectors
        :math:`\mathbf{q}+\mathbf{G}` in Bohr\ :sup:`-1`, ``(n_g, 3)``.

    Invariants:
        For :math:`\mathbf{q} = 0` the first vector is :math:`\mathbf{G} = 0`.

    SIESTA Mapping:
        None.
    """
    recip = 2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T  # columns b_j
    q = np.asarray(q_frac, dtype=np.float64)
    g_max = np.sqrt(2.0 * cutoff_ha) + float(np.linalg.norm(recip @ q))
    # |G . a_j| <= |G| |a_j| bounds the integer coordinate along axis j
    bound = np.ceil(g_max * np.linalg.norm(np.asarray(cell, dtype=np.float64), axis=0) / (2.0 * np.pi)).astype(int)
    grids = np.meshgrid(*[np.arange(-b, b + 1) for b in bound], indexing="ij")
    g_int = np.stack(grids, axis=-1).reshape(-1, 3)
    qg = (g_int + q[None, :]) @ recip.T
    norm2 = np.sum(qg * qg, axis=1)
    keep = norm2 <= 2.0 * cutoff_ha + 1e-12
    g_int, qg, norm2 = g_int[keep], qg[keep], norm2[keep]
    order = np.lexsort((g_int[:, 2], g_int[:, 1], g_int[:, 0], np.round(norm2, 10)))
    return g_int[order].astype(np.int64), qg[order]


class PlaneWaveMatrices:
    r"""Mesh kernels for the plane-wave matrix elements of one structure, basis and mesh.

    Theory:
        See the module docstring: the sparse matrices :math:`a_{\mu,\nu\mathbf{R}}(\mathbf{q}+\mathbf{G})`, their
        Bloch sums, and the Bloch states on the mesh.

    Algorithm:
        Holds the packed basis tables and calls the C++ kernels through ``ctypes``. The kernels use the cached grid
        plan of the SCF when the arrays are those of the SCF (same structure, basis, pattern and mesh); otherwise
        the plan is built on the first call.

    Parameters:
        structure: Atomic structure.
        basis: Orbital basis.
        pattern: Sparse pattern of the overlap.
        mesh_shape: Real-space mesh ``(n1, n2, n3)``.

    Invariants:
        The object is immutable; every method is a pure function of its arguments.

    SIESTA Mapping:
        None in SIESTA.
    """

    def __init__(
        self, structure: Structure, basis: BasisData, pattern: SparsePattern, mesh_shape: tuple[int, int, int]
    ) -> None:
        self._lib = load_ffi_library()
        if not hasattr(self._lib, "jsiesta_planewave_gather"):
            raise RuntimeError("the jsiesta FFI library has no plane-wave kernels; rebuild it with `make ffi`")
        self._lib.jsiesta_planewave_gather.restype = ctypes.c_int32
        self._lib.jsiesta_planewave_gather.argtypes = [*_PLAN_ARGTYPES, _DPTR, ctypes.c_int32, _DPTR, _DPTR, _DPTR, _DPTR]
        self._lib.jsiesta_bloch_states_on_mesh.restype = ctypes.c_int32
        self._lib.jsiesta_bloch_states_on_mesh.argtypes = [*_PLAN_ARGTYPES, _DPTR, ctypes.c_int32, _DPTR, _DPTR, _DPTR, _DPTR]

        packed = _pack_basis_grid_buffers(basis, pattern)
        f64 = [np.ascontiguousarray(np.asarray(structure.positions), dtype=np.float64),
               np.ascontiguousarray(np.asarray(structure.cell), dtype=np.float64)]  # fmt: skip
        names = ("pao_r_max", "pao_rcut", "pao_l", "pao_values", "orb_atom", "orb_g_shell", "orb_m", "orb_rcut",
                 "row_ptr", "dst_unit_orb", "edge_cell_idx", "cell_shifts")  # fmt: skip
        arrays = f64 + [np.ascontiguousarray(np.asarray(packed[name])) for name in names]
        self._arrays = arrays  # keeps the buffers alive
        self.mesh_shape = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
        self.n_grid = self.mesh_shape[0] * self.mesh_shape[1] * self.mesh_shape[2]
        self.n_orb = int(basis.n_orb)
        self.n_edges = int(np.asarray(pattern.src_orb).shape[0])
        self.dvol = float(abs(np.linalg.det(f64[1]))) / self.n_grid
        pointers = [a.ctypes.data_as(_DPTR if a.dtype == np.float64 else _IPTR) for a in arrays]
        counts = (int(f64[0].shape[0]), self.n_orb, int(arrays[4].shape[0]), int(arrays[5].shape[1]), self.n_edges,
                  int(arrays[13].shape[0]))  # fmt: skip
        self._plan_args = (*pointers, *counts, *self.mesh_shape)

        self._shifts = np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)].astype(np.float64)
        plan = _assembly_plan(pattern.src_orb, pattern.dst_unit_orb, self.n_orb)
        assert plan is not None
        self._groups, self._dense = plan
        frac = [np.arange(n, dtype=np.float64) / n for n in self.mesh_shape]
        self._point_frac = np.stack(np.meshgrid(*frac, indexing="ij"), axis=-1).reshape(-1, 3)

    def sparse(self, q_frac: Any, g_int: Any, batch: int = 16) -> np.ndarray:
        r"""Sparse matrices :math:`a_{\mu,\nu\mathbf{R}}(\mathbf{q}+\mathbf{G})` for a list of :math:`\mathbf{G}`.

        Theory:
            :math:`a_{\mu,\nu\mathbf{R}}(\mathbf{Q}) = \int \phi_\mu(\mathbf{r}) e^{-i\mathbf{Q}\cdot\mathbf{r}}
            \phi_\nu(\mathbf{r}-\mathbf{R}) d\mathbf{r}` with :math:`\mathbf{Q} = \mathbf{q}+\mathbf{G}`.

        Algorithm:
            The weights :math:`e^{-i\mathbf{Q}\cdot\mathbf{r}_p}` on the mesh points of the cell are passed to
            ``jsiesta_planewave_gather``, ``batch`` vectors at a time; the kernel adds the phase
            :math:`e^{2\pi i\mathbf{q}\cdot\mathbf{T}}` of each periodic image of the row orbital.

        Parameters:
            q_frac: Wavevector in fractional reciprocal coordinates (any real vector).
            g_int: Integer reciprocal vectors ``(n_g, 3)``.
            batch: Number of plane waves per kernel call (bounds the memory of the kernel).

        Returns:
            Complex array ``(n_g, n_edges)`` on the edges of the pattern.

        Invariants:
            ``sparse(0, [0])`` is the mesh quadrature of the overlap.

        SIESTA Mapping:
            None.
        """
        q = np.ascontiguousarray(np.asarray(q_frac, dtype=np.float64).reshape(3))
        g = np.atleast_2d(np.asarray(g_int, dtype=np.float64))
        out = np.empty((g.shape[0], self.n_edges), dtype=np.complex128)
        for start in range(0, g.shape[0], max(int(batch), 1)):
            block = g[start : start + max(int(batch), 1)]
            angle = -2.0 * np.pi * ((block + q[None, :]) @ self._point_frac.T)  # (n_w, n_grid)
            w_re, w_im = np.ascontiguousarray(np.cos(angle)), np.ascontiguousarray(np.sin(angle))
            o_re = np.empty((block.shape[0], self.n_edges))
            o_im = np.empty_like(o_re)
            status = self._lib.jsiesta_planewave_gather(
                *self._plan_args, q.ctypes.data_as(_DPTR), block.shape[0],
                w_re.ctypes.data_as(_DPTR), w_im.ctypes.data_as(_DPTR),
                o_re.ctypes.data_as(_DPTR), o_im.ctypes.data_as(_DPTR),
            )  # fmt: skip
            if status != 0:
                raise RuntimeError("plane-wave gather needs the atom-block grid plan (pattern too large)")
            out[start : start + block.shape[0]] = o_re + 1j * o_im
        return out

    def bloch(self, a_sparse: Any, k_frac: Any) -> Any:
        r"""Bloch sums :math:`A_{\mu\nu}(\mathbf{k}') = \sum_{\mathbf{R}} e^{i\mathbf{k}'\cdot\mathbf{R}} a_{\mu,\nu\mathbf{R}}`.

        Theory:
            The sum over lattice vectors of a sparse matrix, in the convention of the Hamiltonian and overlap. For
            the matrix elements between :math:`\mathbf{k}` and :math:`\mathbf{k}+\mathbf{q}` the wavevector is
            :math:`\mathbf{k}' = \mathbf{k}+\mathbf{q}`.

        Algorithm:
            The gather tables of the eigensolver (``_assembly_plan``), applied to every row of ``a_sparse``.

        Parameters:
            a_sparse: Complex array ``(n_g, n_edges)``.
            k_frac: Wavevector :math:`\mathbf{k}'` in fractional reciprocal coordinates.

        Returns:
            Complex array ``(n_g, n_orb, n_orb)``.

        Invariants:
            Linear in ``a_sparse``; for the overlap it equals :math:`S(\mathbf{k}')`.

        SIESTA Mapping:
            The Bloch sum of ``diagk``.
        """
        vals = jnp.atleast_2d(jnp.asarray(a_sparse, dtype=jnp.complex128))
        phase = jnp.exp(2j * jnp.pi * (jnp.asarray(self._shifts) @ jnp.asarray(k_frac, dtype=jnp.float64)))
        weighted = vals * phase[None, :]
        zero = jnp.zeros((weighted.shape[0], 1), dtype=weighted.dtype)
        pair_sums = jnp.sum(jnp.concatenate([weighted, zero], axis=1)[:, self._groups], axis=2)
        dense = jnp.concatenate([pair_sums, zero], axis=1)[:, self._dense]
        return dense.reshape(weighted.shape[0], self.n_orb, self.n_orb)

    def states_on_mesh(self, k_frac: Any, coefficients: Any) -> np.ndarray:
        r"""Bloch states on the mesh points of the unit cell.

        Theory:
            :math:`\psi_n(\mathbf{r}_p) = \sum_{\mathbf{T}} e^{2\pi i\mathbf{k}\cdot\mathbf{T}} \sum_\nu C_{\nu n}
            \phi_\nu(\mathbf{r}_p - \boldsymbol{\tau}_\nu - \mathbf{A}\mathbf{T})`.

        Algorithm:
            ``jsiesta_bloch_states_on_mesh``: one pass over the mesh points and their atom images.

        Parameters:
            k_frac: Wavevector in fractional reciprocal coordinates.
            coefficients: Complex array ``(n_orb, n_states)``, states as columns.

        Returns:
            Complex array ``(n_states, n_grid)`` in the index order of the SCF mesh.

        Invariants:
            Linear in the coefficients.

        SIESTA Mapping:
            The wave functions on the mesh written by Denchar.
        """
        c = np.asarray(coefficients, dtype=np.complex128).T  # (n_states, n_orb)
        k = np.ascontiguousarray(np.asarray(k_frac, dtype=np.float64).reshape(3))
        c_re, c_im = np.ascontiguousarray(c.real), np.ascontiguousarray(c.imag)
        o_re = np.empty((c.shape[0], self.n_grid))
        o_im = np.empty_like(o_re)
        status = self._lib.jsiesta_bloch_states_on_mesh(
            *self._plan_args, k.ctypes.data_as(_DPTR), c.shape[0],
            c_re.ctypes.data_as(_DPTR), c_im.ctypes.data_as(_DPTR),
            o_re.ctypes.data_as(_DPTR), o_im.ctypes.data_as(_DPTR),
        )  # fmt: skip
        if status != 0:
            raise RuntimeError("states on the mesh need the atom-block grid plan (pattern too large)")
        return o_re + 1j * o_im


def pair_matrix_elements(a_bloch: Any, coeff_k: Any, coeff_kq: Any) -> Any:
    r"""Matrix elements :math:`M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G})` from the Bloch sums of :math:`a`.

    Theory:
        :math:`M_{nm} = C_n(\mathbf{k})^\dagger A(\mathbf{k}+\mathbf{q}; \mathbf{q}+\mathbf{G}) C_m(\mathbf{k}+\mathbf{q})`.

    Algorithm:
        One ``einsum`` over the orbital indices for all plane waves.

    Parameters:
        a_bloch: ``(n_g, n_orb, n_orb)`` from :meth:`PlaneWaveMatrices.bloch` at :math:`\mathbf{k}+\mathbf{q}`.
        coeff_k: Eigenvectors at :math:`\mathbf{k}`, ``(n_orb, n_bands)``.
        coeff_kq: Eigenvectors at :math:`\mathbf{k}+\mathbf{q}`, ``(n_orb, n_bands')``.

    Returns:
        Complex array ``(n_g, n_bands, n_bands')``.

    Invariants:
        For :math:`\mathbf{q}+\mathbf{G} = 0` and exact integration, the identity matrix.

    SIESTA Mapping:
        None.
    """
    return jnp.einsum("an,gab,bm->gnm", jnp.conj(jnp.asarray(coeff_k)), jnp.asarray(a_bloch), jnp.asarray(coeff_kq))


def pair_matrix_elements_from_mesh(
    psi_k: Any, psi_kq: Any, q_frac: Any, g_int: Any, mesh_shape: tuple[int, int, int], dvol: float
) -> np.ndarray:
    r"""The same matrix elements from Bloch states on the mesh (second route, used as a check).

    Theory:
        :math:`M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G}) = \Delta V \sum_p \psi_{n\mathbf{k}}(\mathbf{r}_p)^*
        \psi_{m\mathbf{k}+\mathbf{q}}(\mathbf{r}_p) e^{-i(\mathbf{q}+\mathbf{G})\cdot\mathbf{r}_p}`; the product
        times :math:`e^{-i\mathbf{q}\cdot\mathbf{r}}` is periodic, and its discrete Fourier transform gives all
        :math:`\mathbf{G}` at once.

    Algorithm:
        One FFT per pair of states, in batches over the second state. The transforms of a batch run on the
        number of threads given by the environment variable ``JSIESTA_FFT_THREADS`` (default: all cores).

    Parameters:
        psi_k: States at :math:`\mathbf{k}` on the mesh, ``(n_bands, n_grid)``.
        psi_kq: States at :math:`\mathbf{k}+\mathbf{q}` on the mesh, ``(n_bands', n_grid)``.
        q_frac: Wavevector :math:`\mathbf{q}` in fractional reciprocal coordinates.
        g_int: Integer reciprocal vectors ``(n_g, 3)``, inside the mesh.
        mesh_shape: Mesh ``(n1, n2, n3)``.
        dvol: Volume per mesh point, Bohr\ :sup:`3`.

    Returns:
        Complex array ``(n_g, n_bands, n_bands')``.

    Invariants:
        Equal to :func:`pair_matrix_elements` to rounding when the same mesh is used.

    SIESTA Mapping:
        None.
    """
    a = np.asarray(psi_k, dtype=np.complex128)
    b = np.asarray(psi_kq, dtype=np.complex128)
    frac = [np.arange(n, dtype=np.float64) / n for n in mesh_shape]
    points = np.stack(np.meshgrid(*frac, indexing="ij"), axis=-1).reshape(-1, 3)
    b_periodic = b * np.exp(-2j * np.pi * (points @ np.asarray(q_frac, dtype=np.float64)))[None, :]
    g = np.atleast_2d(np.asarray(g_int, dtype=np.int64))
    idx = tuple(np.mod(g[:, ax], mesh_shape[ax]) for ax in range(3))
    out = np.empty((g.shape[0], a.shape[0], b.shape[0]), dtype=np.complex128)
    for n in range(a.shape[0]):
        prod = (np.conj(a[n])[None, :] * b_periodic).reshape(b.shape[0], *mesh_shape)
        out[:, n, :] = dvol * scipy.fft.fftn(prod, axes=(1, 2, 3), workers=_FFT_THREADS)[:, idx[0], idx[1], idx[2]].T
    return out
