r"""Exact exchange through a local resolution of the identity (pair-atomic density fitting, RI-LVL).

Theory:
    The product of two orbitals on atoms :math:`A` and :math:`B` is expanded in auxiliary functions centred on
    :math:`A` and :math:`B` only,

    .. math:: \phi_a\phi_b \approx \sum_{\alpha \in A \cup B} C^{\alpha}_{ab}\,\chi_\alpha, \qquad
        C_{ab} = M_{AB}^{-1}\,(ab|\cdot)_m ,

    where :math:`M_{AB}` is the metric of the auxiliary functions of the two atoms and :math:`(ab|\alpha)_m` the
    three-centre integrals in that metric (the kernel of the functional by default, or :math:`1/r`; the kernel
    metric is the more accurate one for a screened kernel, measured). The four-centre integral is
    then :math:`(ab|cd)_w \approx \sum_{\alpha\beta} C^{\alpha}_{ab} V_{\alpha\beta} C^{\beta}_{cd}` with the
    two-centre integrals :math:`V_{\alpha\beta} = (\alpha|\beta)_w` of the kernel of the functional
    (:math:`w = \alpha_x/r + \beta_x\,\mathrm{erfc}(\omega r)/r`). This is the "LVL" approximation of Ihrig et al.,
    New J. Phys. 17, 093020 (2015) and the LRI of ABACUS (Lin, Ren, He, J. Chem. Phys. 152, 044108 (2020)). The
    error is controlled by the auxiliary basis.

    The exchange matrix :math:`K_{ac} = \sum_{bd} P_{bd}(ab|cd)` splits into four terms by the atoms that carry
    :math:`\alpha` (atom of :math:`a` or of :math:`b`) and :math:`\beta` (atom of :math:`c` or of :math:`d`). With
    :math:`L^{A}_{ab\alpha} = C^{\alpha \in A}_{ab}` (auxiliary function on the atom of the first orbital):

    - :math:`T_1 = \sum L^A_{ab\alpha} P_{bd} V^{AC}_{\alpha\beta} L^C_{cd\beta}`,
    - :math:`T_2 = \sum L^A_{ab\alpha} P_{bd} V^{AD}_{\alpha\beta} L^D_{dc\beta}`,
    - :math:`T_3(P) = T_2(P^\mathsf{T})^\mathsf{T}`,
    - :math:`T_4 = \sum L^B_{ba\alpha} P_{bd} V^{BD}_{\alpha\beta} L^D_{dc\beta}`.

    All objects are lattice periodic; the density matrix and the result live on the sparse pattern, and the pairs
    :math:`(a, b)` are those of the four-centre route (shells whose orbitals overlap within the cut-off radii), so
    that the only difference between the two routes is the factorisation of the integrals. The Gaussian fits of
    the orbitals (``nao2gto``) are shared with the four-centre route.

    The on-site pair :math:`A = B` appears in :math:`L^A` both as first and as second atom, so its coefficients are
    stored with the weight 1/2.

    **Auxiliary basis.** For each species and each :math:`L \le \min(2 l_{max} + l_{extra}, 4)` the candidate
    primitives are
    :math:`r^L Y_{LM} e^{-e r^2}` with the exponents :math:`e = a_i + a_j` of the products of the fitted orbital
    Gaussians. A pivoted Cholesky decomposition of their one-centre Coulomb matrix keeps a well-conditioned subset.
    The on-site products of orbital shells, projected on that subset in the Coulomb metric, are the candidates of
    the auxiliary functions ("OBS" of FHI-aims); a second pivoted Cholesky decomposition with the relative
    threshold ``threshold`` selects among them, and they are orthonormalised in the Coulomb metric. With
    ``extra_threshold`` the remaining primitive directions above that threshold are added as well ("OBS+"),
    including the channels above :math:`2 l_{max}` (``l_extra``).

Algorithm:
    Set-up (once per geometry): auxiliary basis per species; overlap atom pairs and their three-centre integrals
    and metric (C++ ``lri.cpp``); coefficients by a Cholesky solve per atom pair; two-centre integrals of the
    kernel for every atom pair the contraction needs; index maps of all blocks. Coefficient and kernel blocks
    depend only on the two species and their displacement and are stored once per distinct displacement
    (periodic images, supercells). Build (per density matrix): the four terms in C++
    (``jsiesta_lri_contract``), atom by atom, accumulated on the pattern blocks.

Invariants:
    The exchange matrix is linear in the density matrix and symmetric for a symmetric one; with a complete
    auxiliary basis it tends to that of ``Nao2GtoExchange`` with the same fits and no screening.

SIESTA Mapping:
    None in SIESTA (neither SIESTA nor HONPAS has it).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from jax_siesta.core.ffi import load_ffi_library
from jax_siesta.core.types import BasisData, SparsePattern, Structure
from jax_siesta.hfx.exchange import SpinExchangeMixin
from jax_siesta.hfx.nao2gto import GaussianShell, fit_species
from jax_siesta.xc.functional import ExactExchangeSpec

__all__ = ["AuxShell", "LocalRIExchange", "auxiliary_basis"]

_DPTR = ctypes.POINTER(ctypes.c_double)
_IPTR = ctypes.POINTER(ctypes.c_int32)
_LPTR = ctypes.POINTER(ctypes.c_int64)
_MAX_L = 4  # eri::kMaxL


@dataclass(frozen=True)
class AuxShell:
    r"""Auxiliary shell :math:`r^L Y_{LM} \sum_k d_k e^{-e_k r^2}` of one species.

    Theory:
        See the module description.

    Algorithm:
        Plain record produced by ``auxiliary_basis``.

    Parameters:
        l: Angular momentum :math:`L`.
        exponents: Exponents :math:`e_k` in Bohr^-2.
        coefficients: Coefficients of :math:`C_{LM}(\mathbf{r}) e^{-e_k r^2}` (solid harmonics of ``eri.hpp``).
        origin: ``"product"`` (projected on-site product of two orbital shells) or ``"primitive"`` (extra).

    Invariants:
        The shells of one species and one :math:`L` are orthonormal in the Coulomb metric.

    SIESTA Mapping:
        None in SIESTA.
    """

    l: int  # noqa: E741
    exponents: np.ndarray
    coefficients: np.ndarray
    origin: str = "product"


def _bind(lib: ctypes.CDLL) -> None:
    lib.jsiesta_lri_three_center.restype = ctypes.c_int32
    lib.jsiesta_lri_three_center.argtypes = [
        ctypes.c_int32, _IPTR, _IPTR, _DPTR, _DPTR, ctypes.c_int32, _IPTR, _IPTR, _DPTR, _DPTR,
        ctypes.c_int64, _IPTR, _DPTR, _LPTR, _LPTR, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, _DPTR,
    ]  # fmt: skip
    lib.jsiesta_lri_contract.restype = ctypes.c_int32
    lib.jsiesta_lri_contract.argtypes = [
        ctypes.c_int32, _IPTR, _IPTR, _IPTR, _LPTR, _DPTR, _LPTR, _IPTR, _LPTR, _IPTR, _LPTR, _LPTR, _DPTR,
        _LPTR, _IPTR, _IPTR, _LPTR, _LPTR, _LPTR, _IPTR, _IPTR, _LPTR, _IPTR, _LPTR, _IPTR,
        _LPTR, _IPTR, _LPTR, _LPTR, _LPTR, _IPTR, _IPTR, _LPTR, _IPTR, _IPTR, _IPTR, ctypes.c_int64, _DPTR, _DPTR, _DPTR,
    ]  # fmt: skip
    lib.jsiesta_lri_two_center.restype = ctypes.c_int32
    lib.jsiesta_lri_two_center.argtypes = [
        ctypes.c_int32, _IPTR, _IPTR, _DPTR, _DPTR, ctypes.c_int64, _IPTR, _DPTR, _LPTR,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, _DPTR,
    ]  # fmt: skip


def _library() -> ctypes.CDLL:
    lib = load_ffi_library()
    if not hasattr(lib, "jsiesta_lri_contract"):
        raise RuntimeError("libjsiesta_ffi is too old for the local RI exchange; rebuild it (make ffi).")
    _bind(lib)
    return lib


def _c(a: Any, dtype: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=dtype))


class _ShellTable:
    """Flat arrays of a list of contracted shells (``l``, primitive offsets, exponents, coefficients)."""

    def __init__(self, shells: list[tuple[int, np.ndarray, np.ndarray]]) -> None:
        self.l = _c([s[0] for s in shells], np.int32)
        ptr = np.zeros(len(shells) + 1, dtype=np.int32)
        ptr[1:] = np.cumsum([len(s[1]) for s in shells])
        self.ptr = ptr
        self.exps = _c(np.concatenate([np.asarray(s[1], dtype=float) for s in shells]) if shells else [], np.float64)
        self.coefs = _c(np.concatenate([np.asarray(s[2], dtype=float) for s in shells]) if shells else [], np.float64)
        self.n = len(shells)
        self.n_fn = 2 * self.l + 1
        self.fn_ptr = np.concatenate([[0], np.cumsum(self.n_fn)]).astype(np.int64)

    def args(self) -> tuple[Any, ...]:
        return (self.n, self.l.ctypes.data_as(_IPTR), self.ptr.ctypes.data_as(_IPTR), self.exps.ctypes.data_as(_DPTR),
                self.coefs.ctypes.data_as(_DPTR))  # fmt: skip


def _two_center(lib: ctypes.CDLL, aux: _ShellTable, tasks: np.ndarray, disp: np.ndarray, sizes: np.ndarray,
                kernel: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Blocks of two-centre integrals; ``tasks`` rows (first, count, first, count), ``sizes`` rows (n1, n2)."""
    n_task = int(tasks.shape[0])
    blk = sizes[:, 0].astype(np.int64) * sizes[:, 1].astype(np.int64)
    offset = np.zeros(n_task + 1, dtype=np.int64)
    offset[1:] = np.cumsum(blk)
    out = np.zeros(int(offset[-1]))
    t_int, t_disp = _c(tasks, np.int32), _c(disp, np.float64)
    rc = lib.jsiesta_lri_two_center(*aux.args(), n_task, t_int.ctypes.data_as(_IPTR), t_disp.ctypes.data_as(_DPTR),
                                    offset.ctypes.data_as(_LPTR), *kernel, out.ctypes.data_as(_DPTR))  # fmt: skip
    if rc != 0:
        raise RuntimeError(f"jsiesta_lri_two_center failed with code {rc}.")
    return out, offset


def _pivoted_cholesky(gram: np.ndarray, tol: float) -> list[int]:
    """Pivots of a pivoted Cholesky decomposition of a positive semidefinite matrix, stopped at ``tol``."""
    n = gram.shape[0]
    d = np.array(np.diag(gram), dtype=float)
    rows = np.zeros((0, n))
    piv: list[int] = []
    while len(piv) < n:
        j = int(np.argmax(d))
        if d[j] <= tol:
            break
        row = (gram[j] - rows[:, j] @ rows) / np.sqrt(d[j])
        rows = np.vstack([rows, row])
        d = d - row * row
        d[piv + [j]] = -np.inf
        piv.append(j)
    return piv


def _one_centre_coulomb(lib: ctypes.CDLL, l: int, exps: np.ndarray) -> np.ndarray:  # noqa: E741
    """Coulomb matrix (component M = 0) of the primitives :math:`C_{LM} e^{-e r^2}` on one centre."""
    shells = [(l, np.array([e]), np.array([1.0])) for e in exps]
    aux = _ShellTable(shells)
    n = len(exps)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    tasks = np.stack([ii.ravel(), np.ones(n * n), jj.ravel(), np.ones(n * n)], axis=1).astype(np.int32)
    sizes = np.full((n * n, 2), 2 * l + 1)
    out, offset = _two_center(lib, aux, tasks, np.zeros((n * n, 3)), sizes, (1.0, 0.0, 0.0))
    m = 2 * l + 1
    vals = out.reshape(n * n, m, m)[:, l, l]
    return vals.reshape(n, n)


def auxiliary_basis(
    shells: tuple[GaussianShell, ...],
    threshold: float = 1e-4,
    extra_threshold: float | None = None,
    l_max: int | None = None,
    prim_threshold: float = 1e-8,
    n_diffuse: int = 0,
) -> tuple[AuxShell, ...]:
    r"""Auxiliary basis of one species from the on-site products of its fitted orbital shells.

    Theory:
        See the module description ("Auxiliary basis"). In the channel :math:`L` the on-site product of shells
        :math:`s` and :math:`t` (:math:`|l_s - l_t| \le L \le l_s + l_t`, :math:`l_s + l_t - L` even) has the radial
        function :math:`\tilde R_s \tilde R_t`. Its Coulomb projection on the primitives of the channel is a
        contracted Gaussian of angular momentum :math:`L`.

    Algorithm:
        Per :math:`L`: candidate exponents from the products of primitives; pivoted Cholesky of their normalised
        one-centre Coulomb matrix with ``prim_threshold``; projection of each product (three-centre integrals with
        all centres equal, the radial factor taken from the largest component); pivoted Cholesky of the normalised
        Gram matrix of the projections with ``threshold``; Gram-Schmidt in the Coulomb metric. With
        ``extra_threshold``, the primitives whose residual norm after the products exceeds it are added.

    Parameters:
        shells: Fitted orbital shells of the species (``fit_species``).
        threshold: Relative pivot threshold among the products (smaller keeps more functions).
        extra_threshold: Relative pivot threshold of the extra primitives; ``None`` adds none.
        l_max: Highest :math:`L` (default :math:`\min(2 l_{max}, 4)`).
        prim_threshold: Relative pivot threshold of the primitive set.

    Returns:
        Auxiliary shells, ordered by :math:`L`, orthonormal per :math:`L` in the Coulomb metric.

    Invariants:
        Deterministic for given shells and thresholds.

    SIESTA Mapping:
        None in SIESTA; FHI-aims ``prodbas`` (OBS) and ABACUS ABFs, here with Gaussians.
    """
    lib = _library()
    lmax_orb = max(int(s.l) for s in shells)
    l_top = min(2 * lmax_orb, _MAX_L) if l_max is None else min(int(l_max), _MAX_L)
    out: list[AuxShell] = []
    orb = _ShellTable([(int(s.l), s.exponents, s.coefficients) for s in shells])
    for big_l in range(l_top + 1):
        pairs = [(i, j) for i in range(len(shells)) for j in range(i, len(shells))
                 if abs(shells[i].l - shells[j].l) <= big_l <= shells[i].l + shells[j].l
                 and (shells[i].l + shells[j].l - big_l) % 2 == 0]  # fmt: skip
        if not pairs and big_l > 2 * lmax_orb:
            # Channels above the products (l_max given): one shell pair's exponents of the highest products.
            pairs_top = [(i, j) for i in range(len(shells)) for j in range(i, len(shells))
                         if shells[i].l + shells[j].l == 2 * lmax_orb]  # fmt: skip
            cand = np.unique(np.concatenate([np.add.outer(shells[i].exponents, shells[j].exponents).ravel()
                                             for i, j in pairs_top]))  # fmt: skip
            if n_diffuse:
                cand = np.unique(np.concatenate([cand, cand.min() / 2.0 ** np.arange(1, n_diffuse + 1)]))
            v = _one_centre_coulomb(lib, big_l, cand)
            norm = np.sqrt(np.diag(v))
            keep = sorted(_pivoted_cholesky(v / np.outer(norm, norm), prim_threshold))
            exps, v = cand[keep], v[np.ix_(keep, keep)]
            if extra_threshold is None:
                continue
            basis_top = _extra_primitives(v, np.zeros((len(exps), 0)), extra_threshold)
            for y in _gram_schmidt(v, basis_top):
                out.append(AuxShell(l=big_l, exponents=exps.copy(), coefficients=y, origin="primitive"))
            continue
        if not pairs:
            continue
        cand = np.unique(np.concatenate([np.add.outer(shells[i].exponents, shells[j].exponents).ravel() for i, j in pairs]))
        if n_diffuse:
            cand = np.unique(np.concatenate([cand, cand.min() / 2.0 ** np.arange(1, n_diffuse + 1)]))
        v = _one_centre_coulomb(lib, big_l, cand)
        norm = np.sqrt(np.diag(v))
        keep = sorted(_pivoted_cholesky(v / np.outer(norm, norm), prim_threshold))
        exps = cand[keep]
        v = v[np.ix_(keep, keep)]
        # Projections: (s t | g_k) with all three on one centre, through the batched three-centre kernel.
        aux = _ShellTable([(big_l, np.array([e]), np.array([1.0])) for e in exps])
        m = 2 * big_l + 1
        proj = []
        for i, j in pairs:
            na, nb = 2 * shells[i].l + 1, 2 * shells[j].l + 1
            n_x = len(exps) * m
            stride = np.array([[nb * n_x, n_x]], dtype=np.int64)
            t_int = np.array([[i, j, 0, len(exps)]], dtype=np.int32)
            vals = _three_center_raw(lib, orb, aux, t_int, np.zeros((1, 9)), np.zeros(1, dtype=np.int64), stride,
                                     na * nb * n_x, (1.0, 0.0, 0.0))  # fmt: skip
            blk = vals.reshape(na, nb, len(exps), m)
            # The angular factor is common to all k: take the (ma, mb, M) of largest weight.
            w = np.sum(blk * blk, axis=2)
            ia, ib, im = np.unravel_index(int(np.argmax(w)), w.shape)
            b = blk[ia, ib, :, im]
            if np.max(np.abs(b)) == 0.0:
                continue
            proj.append(np.linalg.solve(v, b))
        if not proj:
            continue
        c = np.stack(proj, axis=1)  # (n_prim, n_cand)
        gram = c.T @ v @ c
        gn = np.sqrt(np.diag(gram))
        c = c / gn
        chosen = [c[:, k] for k in _pivoted_cholesky(c.T @ v @ c, threshold)]
        prods = np.stack(chosen, axis=1) if chosen else np.zeros((len(exps), 0))
        extra = _extra_primitives(v, prods, extra_threshold) if extra_threshold is not None else []
        for k, y in enumerate(_gram_schmidt(v, chosen + extra)):
            out.append(AuxShell(l=big_l, exponents=exps.copy(), coefficients=y,
                                origin="product" if k < len(chosen) else "primitive"))  # fmt: skip
    return tuple(out)


def _extra_primitives(v: np.ndarray, current: np.ndarray, tol: float) -> list[np.ndarray]:
    """Primitives (normalised) whose Coulomb norm outside the span of ``current`` exceeds ``tol``, greedily."""
    n = v.shape[0]
    unit = np.eye(n) / np.sqrt(np.diag(v))[None, :]
    chosen: list[np.ndarray] = []
    for _ in range(n):
        cur = np.concatenate([current, np.stack(chosen, axis=1)], axis=1) if chosen else current
        if cur.shape[1]:
            g = cur.T @ v @ cur
            proj = cur @ np.linalg.solve(g, cur.T @ v @ unit)
            resid = unit - proj
        else:
            resid = unit
        rn = np.einsum("ik,ij,jk->k", resid, v, resid)
        k = int(np.argmax(rn))
        if rn[k] <= tol:
            break
        chosen.append(unit[:, k])
    return chosen


def _gram_schmidt(v: np.ndarray, vecs: list[np.ndarray]) -> list[np.ndarray]:
    """Gram-Schmidt in the metric ``v``, in the given order; nearly dependent vectors are dropped."""
    ortho: list[np.ndarray] = []
    for x in vecs:
        y = np.array(x, dtype=float)
        for _ in range(2):
            for z in ortho:
                y = y - (z @ v @ y) * z
        nrm = float(np.sqrt(max(y @ v @ y, 0.0)))
        if nrm < 1e-6:
            continue
        ortho.append(y / nrm)
    return ortho


def _three_center_raw(lib: ctypes.CDLL, orb: _ShellTable, aux: _ShellTable, t_int: np.ndarray, t_pos: np.ndarray,
                      t_off: np.ndarray, t_stride: np.ndarray, size: int, kernel: tuple[float, float, float],
                      prim_tol: float = 0.0, out: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Call ``jsiesta_lri_three_center`` for a task list (offsets and strides into ``out``)."""
    if out is None:
        out = np.zeros(size)
    t_int, t_pos = _c(t_int, np.int32), _c(t_pos, np.float64)
    t_off, t_stride = _c(t_off, np.int64), _c(t_stride, np.int64)
    rc = lib.jsiesta_lri_three_center(
        *orb.args(), *aux.args(), int(t_int.shape[0]), t_int.ctypes.data_as(_IPTR), t_pos.ctypes.data_as(_DPTR),
        t_off.ctypes.data_as(_LPTR), t_stride.ctypes.data_as(_LPTR), *kernel, float(prim_tol), out.ctypes.data_as(_DPTR),
    )  # fmt: skip
    if rc != 0:
        raise RuntimeError(f"jsiesta_lri_three_center failed with code {rc}.")
    return out


_CHUNK_VALUES = 16_000_000  # doubles of primitive integrals held at a time in the set-up (128 MiB)


def _primitive_channels(aux: tuple[AuxShell, ...]) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], np.ndarray]:
    """Primitive shells of a species' auxiliary basis and the matrix from their functions to the contracted ones.

    The shells of one channel share their exponents; primitive functions are ordered (channel, exponent, M) and
    contracted ones (channel, shell, M), as in the shell list.
    """
    prims: list[tuple[int, np.ndarray, np.ndarray]] = []
    chans: list[tuple[int, np.ndarray, np.ndarray]] = []
    i = 0
    while i < len(aux):
        j = i
        while j < len(aux) and aux[j].l == aux[i].l:
            j += 1
        exps = aux[i].exponents
        if any(not np.array_equal(aux[k].exponents, exps) for k in range(i, j)):
            raise ValueError("The auxiliary shells of one channel must share their exponents.")
        chans.append((aux[i].l, exps, np.stack([aux[k].coefficients for k in range(i, j)], axis=1)))
        i = j
    n_p = sum((2 * ll + 1) * len(e) for ll, e, _ in chans)
    n_x = sum((2 * ll + 1) * d.shape[1] for ll, _, d in chans)
    tr = np.zeros((n_p, n_x))
    r0 = c0 = 0
    for ll, exps, d in chans:
        m = 2 * ll + 1
        prims += [(ll, np.array([e]), np.array([1.0])) for e in exps]
        for mm in range(m):
            tr[np.ix_(r0 + np.arange(len(exps)) * m + mm, c0 + np.arange(d.shape[1]) * m + mm)] = d
        r0 += m * len(exps)
        c0 += m * d.shape[1]
    return prims, tr


_AUX_CACHE: dict[tuple[int, float, float | None, int, int], tuple[AuxShell, ...]] = {}


class LocalRIExchange(SpinExchangeMixin):
    r"""Exact exchange of one geometry through the local resolution of the identity.

    Theory:
        See the module description.

    Algorithm:
        The constructor does the set-up (auxiliary basis, coefficients, two-centre matrices, index maps);
        ``exchange_matrices`` evaluates the four terms for each density matrix. ``matrix_and_energy`` (spin
        factors and energy) is shared with ``Nao2GtoExchange``.

    Parameters:
        structure: Geometry (Bohr).
        basis: Orbital basis.
        pattern: Sparse pattern on which the density matrix and the result live.
        spec: Exact-exchange parameters of the functional.
        n_gauss: Gaussians per orbital shell of the fit (shared with the four-centre route).
        threshold: Pivot threshold of the auxiliary products (``auxiliary_basis``).
        extra_threshold: Pivot threshold of extra primitive auxiliary functions; ``None`` adds none.
        metric: ``"kernel"`` (the kernel of the functional, default) or ``"coulomb"`` (bare :math:`1/r`) for the
            fitting coefficients.
        shells: Optional explicit Gaussian shells per species (replaces the fit; used by tests).
        prim_tol: Primitive pairs of an orbital pair with a prefactor below this are dropped.
        l_extra: Channels of the auxiliary basis up to :math:`2 l_{max} + l_{extra}` (at most 4); the channels
            above the products get primitives only (needs ``extra_threshold``).
        n_diffuse: Even-tempered primitives added below the smallest product exponent of each channel.

    Invariants:
        The object is tied to the geometry and pattern it was built for. ``sizes`` records the dimensions and the
        set-up times. The default thresholds are the setting measured on water clusters and Si (hybrids page).

    SIESTA Mapping:
        None in SIESTA.
    """

    def __init__(
        self,
        structure: Structure,
        basis: BasisData,
        pattern: SparsePattern,
        spec: ExactExchangeSpec,
        n_gauss: int = 5,
        threshold: float = 1e-4,
        extra_threshold: float | None = 1e-2,
        metric: str = "kernel",
        shells: tuple[tuple[GaussianShell, ...], ...] | None = None,
        prim_tol: float = 1e-12,
        l_extra: int = 2,
        n_diffuse: int = 0,
    ) -> None:
        if not spec.is_hybrid:
            raise ValueError("The functional has no exact exchange.")
        if metric not in ("coulomb", "kernel"):
            raise ValueError(f"Unknown metric {metric!r}; use 'coulomb' or 'kernel'.")
        t_start = time.perf_counter()
        self.spec = spec
        self.threshold = float(threshold)
        self.extra_threshold = extra_threshold
        self.metric = metric
        self.l_extra = int(l_extra)
        self.n_diffuse = int(n_diffuse)
        self.n_edges = int(pattern.src_orb.shape[0])
        self.n_atoms = int(structure.n_atoms)
        self._transpose = np.asarray(pattern.transpose_edge_idx, dtype=np.int64)
        self.last_stats: dict[str, int] = {}
        self.sizes: dict[str, Any] = {}
        self.species_shells = shells if shells is not None else tuple(fit_species(sp, n_gauss) for sp in basis.species)
        self._lib = _library()
        t0 = time.perf_counter()
        self.species_aux = tuple(self._aux_of(sh) for sh in self.species_shells)
        self.sizes["time_aux_basis_s"] = time.perf_counter() - t0
        self._setup(structure, basis, pattern, float(prim_tol))
        self.sizes["time_setup_s"] = time.perf_counter() - t_start

    def _aux_of(self, shells: tuple[GaussianShell, ...]) -> tuple[AuxShell, ...]:
        l_max = 2 * max(int(s.l) for s in shells) + self.l_extra
        key = (hash(tuple((s.l, s.exponents.tobytes(), s.coefficients.tobytes()) for s in shells)), self.threshold,
               self.extra_threshold, l_max, self.n_diffuse)  # fmt: skip
        if key not in _AUX_CACHE:
            _AUX_CACHE[key] = auxiliary_basis(shells, self.threshold, self.extra_threshold, l_max=l_max,
                                              n_diffuse=self.n_diffuse)  # fmt: skip
        return _AUX_CACHE[key]

    # ------------------------------------------------------------------------------------------------ set-up
    def _setup(self, structure: Structure, basis: BasisData, pattern: SparsePattern, prim_tol: float) -> None:
        lib = self._lib
        spec = self.spec
        n_at = self.n_atoms
        pos = np.asarray(structure.positions, dtype=np.float64)
        cell = np.asarray(structure.cell, dtype=np.float64)
        sp_of = np.asarray(structure.species_indices, dtype=np.int64)
        n_sp = len(self.species_shells)

        # Global shell tables (by species) and per-species layouts. The integrals are computed over the primitive
        # auxiliary shells (one exponent each) and transformed to the contracted functions, which share them.
        orb_list: list[tuple[int, np.ndarray, np.ndarray]] = []
        prim_list: list[tuple[int, np.ndarray, np.ndarray]] = []
        orb_first: list[int] = []
        prim_first: list[int] = []
        self._sp_orb_shell_l, self._sp_orb_shell_off, self._sp_rc = [], [], []
        tr_sp: list[np.ndarray] = []
        for s in range(n_sp):
            orb_first.append(len(orb_list))
            ls = [int(g.l) for g in self.species_shells[s]]
            orb_list += [(int(g.l), g.exponents, g.coefficients) for g in self.species_shells[s]]
            self._sp_orb_shell_l.append(np.array(ls))
            self._sp_orb_shell_off.append(np.concatenate([[0], np.cumsum([2 * x + 1 for x in ls])]))
            self._sp_rc.append(np.array([float(g.rcut) for g in self.species_shells[s]]))
            prim_first.append(len(prim_list))
            prims, tr = _primitive_channels(self.species_aux[s])
            prim_list += prims
            tr_sp.append(tr)
        orb_tab, prim_tab = _ShellTable(orb_list), _ShellTable(prim_list)
        n_o_sp = np.array([int(self._sp_orb_shell_off[s][-1]) for s in range(n_sp)])
        n_x_sp = np.array([tr_sp[s].shape[1] for s in range(n_sp)])
        n_px_sp = np.array([tr_sp[s].shape[0] for s in range(n_sp)])
        n_psh_sp = np.array([prim_first[s + 1] - prim_first[s] if s + 1 < n_sp else len(prim_list) - prim_first[s]
                             for s in range(n_sp)])  # fmt: skip
        self.n_o = n_o_sp[sp_of]
        self.n_x = n_x_sp[sp_of]
        off = np.asarray(basis.atom_orb_offsets, dtype=np.int64)
        for a in range(n_at):
            if int(off[a + 1] if a + 1 < len(off) else basis.n_orb) - int(off[a]) != int(self.n_o[a]):
                raise ValueError("Orbital count of an atom does not match its fitted shells.")
        self.sizes["n_aux_per_species"] = [int(x) for x in n_x_sp]
        self.sizes["n_aux_primitive_functions_per_species"] = [int(x) for x in n_px_sp]
        self.sizes["n_orb_per_species"] = [int(x) for x in n_o_sp]

        def two_centre_blocks(items: list[tuple[int, int, np.ndarray]], kernel: tuple[float, float, float]) -> list[np.ndarray]:
            """Contracted two-centre blocks for (species, species, displacement) items, in chunks."""
            res: list[np.ndarray] = []
            chunk = max(1, int(_CHUNK_VALUES // max(1, int(n_px_sp.max()) ** 2)))
            for c0 in range(0, len(items), chunk):
                part = items[c0: c0 + chunk]
                tasks = np.array([(prim_first[x], n_psh_sp[x], prim_first[y], n_psh_sp[y]) for x, y, _ in part], dtype=np.int32)
                sizes = np.array([(n_px_sp[x], n_px_sp[y]) for x, y, _ in part])
                vals, voff = _two_center(lib, prim_tab, tasks, np.array([d for _, _, d in part]).reshape(-1, 3), sizes, kernel)
                for k, (x, y, _) in enumerate(part):
                    blk = vals[voff[k]: voff[k + 1]].reshape(int(n_px_sp[x]), int(n_px_sp[y]))
                    res.append(np.ascontiguousarray(tr_sp[x].T @ blk @ tr_sp[y]))
            return res

        # ---- pattern atom-pair blocks
        src = np.asarray(pattern.src_orb, dtype=np.int64)
        dst = np.asarray(pattern.dst_unit_orb, dtype=np.int64)
        ecell = np.asarray(pattern.edge_cell_idx, dtype=np.int64)
        shifts_all = np.rint(np.asarray(pattern.cell_shifts)).astype(np.int64)
        orb_atom = np.asarray(basis.orb_atom, dtype=np.int64)
        e_a, e_d = orb_atom[src], orb_atom[dst]
        e_s = shifts_all[ecell]
        key = np.stack([e_a, e_d, e_s[:, 0], e_s[:, 1], e_s[:, 2]], axis=1)
        pkeys, pinv = np.unique(key, axis=0, return_inverse=True)
        pinv = pinv.ravel()
        n_pp = pkeys.shape[0]
        self.pp_a, self.pp_d, self.pp_s = pkeys[:, 0], pkeys[:, 1], pkeys[:, 2:5]
        pp_size = self.n_o[self.pp_a] * self.n_o[self.pp_d]
        self.pp_off = np.concatenate([[0], np.cumsum(pp_size)]).astype(np.int64)
        self.edge_pos = self.pp_off[pinv] + (src - off[e_a]) * self.n_o[e_d] + (dst - off[e_d])
        self.n_block_values = int(self.pp_off[-1])
        self.pp_lookup: dict[tuple[int, ...], int] = {
            (int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])): i for i, r in enumerate(pkeys)
        }
        self.pp_by_first = [np.nonzero(self.pp_a == a)[0] for a in range(n_at)]

        # ---- overlap atom pairs (ordered), over all translations within the largest sum of radii
        rc_atom = np.array([float(np.max(self._sp_rc[sp_of[a]])) for a in range(n_at)])
        pbc = tuple(bool(x) for x in getattr(structure, "pbc", (True, True, True)))
        b_norms = np.linalg.norm(np.linalg.inv(cell), axis=1)
        reach = [int(np.ceil(2.0 * rc_atom.max() * b_norms[d])) + 1 if pbc[d] else 0 for d in range(3)]
        grid = np.array(np.meshgrid(*[np.arange(-r, r + 1) for r in reach], indexing="ij")).reshape(3, -1).T
        tvec = grid @ cell.T  # Cartesian translations, (n_t, 3)
        o_a, o_b, o_s = [], [], []
        for a in range(n_at):
            dist = np.linalg.norm(pos[None, :, :] + tvec[:, None, :] - pos[a][None, None, :], axis=2)  # (n_t, n_at)
            it, ib = np.nonzero(dist < (rc_atom[a] + rc_atom[None, :]))
            o_a.append(np.full(len(it), a))
            o_b.append(ib)
            o_s.append(grid[it])
        o_a_arr = np.concatenate(o_a).astype(np.int64)
        o_b_arr = np.concatenate(o_b).astype(np.int64)
        o_s_arr = np.concatenate(o_s).astype(np.int64).reshape(-1, 3)
        o_lookup = {(int(o_a_arr[i]), int(o_b_arr[i]), *map(int, o_s_arr[i])): i for i in range(len(o_a_arr))}
        n_op = len(o_a_arr)
        self.op_a, self.op_b, self.op_s = o_a_arr, o_b_arr, o_s_arr

        # ---- three-centre integrals and metric per unordered pair, in chunks; coefficients t M^-1
        kern_w = (float(spec.alpha), float(spec.beta), float(spec.omega))
        kern_m = (1.0, 0.0, 0.0) if self.metric == "coulomb" else kern_w
        sp_list = sorted(set(int(x) for x in sp_of))
        one = dict(zip(sp_list, two_centre_blocks([(x, x, np.zeros(3)) for x in sp_list], kern_m), strict=True))
        # The coefficients of a pair depend only on the two species and the displacement: pairs with equal keys
        # (periodic images, supercells of a crystal) share one block, computed once.
        pair_key = [(int(sp_of[o_a_arr[i]]), int(sp_of[o_b_arr[i]]),
                     *np.round(pos[o_b_arr[i]] + cell @ o_s_arr[i] - pos[o_a_arr[i]], 9).tolist()) for i in range(n_op)]  # fmt: skip
        canon = []
        planned: set[tuple[Any, ...]] = set()
        for i in range(n_op):
            j = o_lookup[(int(o_b_arr[i]), int(o_a_arr[i]), *map(int, -o_s_arr[i]))]
            if i <= j and pair_key[i] not in planned:
                canon.append((i, j))
                planned.update((pair_key[i], pair_key[j]))
        la_store: dict[tuple[Any, ...], np.ndarray] = {}  # (n_oA, n_oB, n_xA): auxiliary functions on A
        min_eig = np.inf
        t_three = t_metric = t_coef = 0.0
        n_tasks = 0
        k0 = 0
        while k0 < len(canon):
            # A chunk of pairs whose primitive three-centre values fit in _CHUNK_VALUES.
            t_int, t_pos, t_off, t_str = [], [], [], []
            store = [0]
            shapes = []
            k1 = k0
            while k1 < len(canon) and (k1 == k0 or store[-1] < _CHUNK_VALUES):
                i, j = canon[k1]
                a, b = int(o_a_arr[i]), int(o_b_arr[i])
                sa, sb = int(sp_of[a]), int(sp_of[b])
                same = i == j and a == b and not np.any(o_s_arr[i])
                ra, rb = pos[a], pos[b] + cell @ o_s_arr[i]
                pxa, pxb = int(n_px_sp[sa]), 0 if same else int(n_px_sp[sb])
                pxt = pxa + pxb
                noa, nob = int(n_o_sp[sa]), int(n_o_sp[sb])
                base = store[-1]
                dist = float(np.linalg.norm(rb - ra))
                for p in range(len(self._sp_orb_shell_l[sa])):
                    for q in range(len(self._sp_orb_shell_l[sb])):
                        if dist >= self._sp_rc[sa][p] + self._sp_rc[sb][q]:
                            continue  # the shell pairs of the four-centre route: orbitals that overlap
                        o0 = base + (int(self._sp_orb_shell_off[sa][p]) * nob + int(self._sp_orb_shell_off[sb][q])) * pxt
                        t_int.append((orb_first[sa] + p, orb_first[sb] + q, prim_first[sa], int(n_psh_sp[sa])))
                        t_pos.append((*ra, *rb, *ra))
                        t_off.append(o0)
                        t_str.append((nob * pxt, pxt))
                        if pxb:
                            t_int.append((orb_first[sa] + p, orb_first[sb] + q, prim_first[sb], int(n_psh_sp[sb])))
                            t_pos.append((*ra, *rb, *rb))
                            t_off.append(o0 + pxa)
                            t_str.append((nob * pxt, pxt))
                shapes.append((a, b, sa, sb, noa, nob, pxa, pxb, rb - ra))
                store.append(base + noa * nob * pxt)
                k1 += 1
            t0 = time.perf_counter()
            three = _three_center_raw(lib, orb_tab, prim_tab, np.array(t_int, dtype=np.int32).reshape(-1, 4),
                                      np.array(t_pos).reshape(-1, 9), np.array(t_off, dtype=np.int64),
                                      np.array(t_str, dtype=np.int64).reshape(-1, 2), store[-1], kern_m, prim_tol)  # fmt: skip
            n_tasks += len(t_int)
            tm1 = time.perf_counter()
            cross_items = [(sh[2], sh[3], sh[8]) for sh in shapes if sh[7]]
            cross = iter(two_centre_blocks(cross_items, kern_m))
            tm2 = time.perf_counter()
            for k in range(k1 - k0):
                i, j = canon[k0 + k]
                a, b, sa, sb, noa, nob, pxa, pxb, _ = shapes[k]
                tp = three[store[k]: store[k + 1]].reshape(noa * nob, pxa + pxb)
                if pxb == 0:
                    t = tp @ tr_sp[sa]
                    met = one[sa]
                else:
                    t = np.concatenate([tp[:, :pxa] @ tr_sp[sa], tp[:, pxa:] @ tr_sp[sb]], axis=1)
                    met = np.block([[one[sa], (cr := next(cross))], [cr.T, one[sb]]])
                try:
                    chol = np.linalg.cholesky(met)
                except np.linalg.LinAlgError as exc:
                    raise RuntimeError(
                        f"The auxiliary metric of atoms {a} and {b} is not positive definite (auxiliary functions of "
                        "the two atoms nearly linearly dependent); use a larger HFX.RI.Threshold."
                    ) from exc
                min_eig = min(min_eig, float(np.min(np.diag(chol)) ** 2))
                nxa = int(n_x_sp[sa])
                coef = np.linalg.solve(chol.T, np.linalg.solve(chol, t.T)).T.reshape(noa, nob, -1)  # t M^-1
                # An on-site pair has one auxiliary set, on the atom of both orbitals; the four terms count it once
                # as "on the first atom" and once (transposed) as "on the second", so each gets half.
                la_store[pair_key[i]] = np.ascontiguousarray(coef[:, :, :nxa] * (0.5 if pxb == 0 else 1.0))
                if i != j:
                    la_store[pair_key[j]] = np.ascontiguousarray(coef[:, :, nxa:].transpose(1, 0, 2))
            del three
            t_three += tm1 - t0
            t_metric += tm2 - tm1
            t_coef += time.perf_counter() - tm2
            k0 = k1
        self.sizes["time_three_center_s"] = t_three
        self.sizes["time_metric_s"] = t_metric
        self.sizes["time_coefficients_s"] = t_coef
        self.sizes["n_three_center_tasks"] = n_tasks
        self.sizes["metric_min_pivot"] = min_eig
        self.sizes["n_overlap_pairs"] = n_op
        self.sizes["n_pattern_pairs"] = n_pp

        # ---- index lists of the contraction (block level; see jsiesta_lri_contract)
        t0 = time.perf_counter()
        i32, i64 = np.int32, np.int64
        self.op_ptr = np.searchsorted(o_a_arr, np.arange(n_at + 1)).astype(i64)
        self.pp_ptr = np.searchsorted(self.pp_a, np.arange(n_at + 1)).astype(i64)
        if np.any(np.diff(o_a_arr) < 0) or np.any(np.diff(self.pp_a) < 0):
            raise RuntimeError("Pair lists are not grouped by their first atom.")
        store_keys = list(la_store.keys())
        store_off = np.concatenate([[0], np.cumsum([la_store[k].size for k in store_keys])[:-1]]).astype(i64)
        where = {k: int(store_off[n]) for n, k in enumerate(store_keys)}
        self.la_off = np.array([where[pair_key[i]] for i in range(n_op)], dtype=i64)
        self.la_flat = np.concatenate([la_store[k].ravel() for k in store_keys]) if store_keys else np.zeros(0)
        del la_store
        self.sizes["n_coefficient_blocks"] = len(store_keys)
        o_key = [(int(o_b_arr[i]), *map(int, o_s_arr[i])) for i in range(n_op)]
        pp_key = [(int(self.pp_d[q]), *map(int, self.pp_s[q])) for q in range(n_pp)]

        def shifted(key: tuple[int, ...], t: tuple[int, ...]) -> tuple[int, ...]:
            return (key[0], key[1] + t[0], key[2] + t[1], key[3] + t[2])

        v_keys: dict[tuple[int, ...], int] = {}

        def v_index(a: int, key: tuple[int, ...]) -> int:
            return v_keys.setdefault((a, *key), len(v_keys))

        pp_v = np.array([v_index(int(self.pp_a[q]), pp_key[q]) for q in range(n_pp)], dtype=i32)
        xs_atom: list[int] = []
        xs_v: list[int] = []
        xs_col: list[int] = []
        xs_ptr = [0]
        xs_ncol: list[int] = []
        xinv: list[list[tuple[int, int]]] = []  # per entry of X^A: (overlap pair, pattern pair) products
        t1: list[int] = []
        t1_ptr = [0]
        t2: list[int] = []
        t2_ptr = [0]
        for a in range(n_at):
            sup: dict[tuple[int, ...], int] = {}
            first = len(xs_atom)
            ncol = 0
            for p in range(int(self.op_ptr[a]), int(self.op_ptr[a + 1])):
                b, sh = o_key[p][0], o_key[p][1:]
                for q in range(int(self.pp_ptr[b]), int(self.pp_ptr[b + 1])):
                    kk = shifted(pp_key[q], sh)
                    if kk not in sup:
                        sup[kk] = len(sup)
                        xs_atom.append(kk[0])
                        xs_col.append(ncol)
                        xinv.append([])
                        ncol += int(self.n_o[kk[0]])
                    xinv[first + sup[kk]].append((p, q))
            for q in range(int(self.pp_ptr[a]), int(self.pp_ptr[a + 1])):  # T1 gathers
                c, sh = pp_key[q][0], pp_key[q][1:]
                for p2 in range(int(self.op_ptr[c]), int(self.op_ptr[c + 1])):
                    t1.append(sup.get(shifted(o_key[p2], sh), -1))
                t1_ptr.append(len(t1))
            for kk in sup:  # T2 targets: (A, C, S'' + T) for p'' = (D, C, S'')
                d, tt = kk[0], kk[1:]
                hit = False
                for p2 in range(int(self.op_ptr[d]), int(self.op_ptr[d + 1])):
                    q2 = self.pp_lookup.get((a, *shifted(o_key[p2], tt)), -1)
                    hit = hit or q2 >= 0
                    t2.append(q2)
                t2_ptr.append(len(t2))
                xs_v.append(v_index(a, kk) if hit else -1)
            xs_ptr.append(len(xs_atom))
            xs_ncol.append(ncol)
        zs_atom: list[int] = []
        zs_col: list[int] = []
        zs_ptr = [0]
        zs_ncol: list[int] = []
        zinv: list[list[tuple[int, int]]] = []  # per entry of Z^B: (pattern pair, overlap pair) products
        t4_p: list[int] = []
        t4_k: list[int] = []
        t4_q: list[int] = []
        t4_ptr = [0]
        for b in range(n_at):
            sup = {}
            first = len(zs_atom)
            ncol = 0
            for q in range(int(self.pp_ptr[b]), int(self.pp_ptr[b + 1])):
                d, sh = pp_key[q][0], pp_key[q][1:]
                for p2 in range(int(self.op_ptr[d]), int(self.op_ptr[d + 1])):
                    kk = shifted(o_key[p2], sh)
                    if kk not in sup:
                        sup[kk] = len(sup)
                        zs_atom.append(kk[0])
                        zs_col.append(ncol)
                        zinv.append([])
                        ncol += int(self.n_o[kk[0]])
                    zinv[first + sup[kk]].append((q, p2))
            zs_ptr.append(len(zs_atom))
            zs_ncol.append(ncol)
            for p in range(int(self.op_ptr[b]), int(self.op_ptr[b + 1])):  # (B, A, R_A): K block (A, C, S - R_A)
                a, r_a = o_key[p][0], o_key[p][1:]
                neg = (-r_a[0], -r_a[1], -r_a[2])
                for kk, k in sup.items():
                    q4 = self.pp_lookup.get((a, *shifted(kk, neg)), -1)
                    if q4 >= 0:
                        t4_p.append(p)
                        t4_k.append(k)
                        t4_q.append(q4)
            t4_ptr.append(len(t4_p))

        def flat(lists: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(i64)
            pairs = np.array([pq for x in lists for pq in x], dtype=i32).reshape(-1, 2)
            return ptr, np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])

        xinv_ptr, xinv_p, xinv_q = flat(xinv)
        zinv_ptr, zinv_q, zinv_p = flat(zinv)
        self._idx: dict[str, np.ndarray] = {
            "pp_v": pp_v, "xs_ptr": np.array(xs_ptr, i64), "xs_atom": np.array(xs_atom, i32), "xs_v": np.array(xs_v, i32),
            "xs_col": np.array(xs_col, i64), "xs_ncol": np.array(xs_ncol, i64), "xinv_ptr": xinv_ptr,
            "xinv_p": xinv_p, "xinv_q": xinv_q, "t1_ptr": np.array(t1_ptr, i64), "t1": np.array(t1, i32),
            "t2_ptr": np.array(t2_ptr, i64), "t2": np.array(t2, i32), "zs_ptr": np.array(zs_ptr, i64),
            "zs_atom": np.array(zs_atom, i32), "zs_col": np.array(zs_col, i64), "zs_ncol": np.array(zs_ncol, i64),
            "zinv_ptr": zinv_ptr, "zinv_q": zinv_q, "zinv_p": zinv_p, "t4_ptr": np.array(t4_ptr, i64),
            "t4_p": np.array(t4_p, i32), "t4_k": np.array(t4_k, i32), "t4_q": np.array(t4_q, i32),
        }  # fmt: skip
        self.sizes["time_index_maps_s"] = time.perf_counter() - t0
        self.sizes["n_x_support"] = len(xs_atom)

        # ---- two-centre integrals of the kernel for every pair the contraction uses
        t0 = time.perf_counter()
        keys = list(v_keys.keys())
        # A block depends only on the two species and the displacement: equal displacements (periodic images,
        # supercells) share one block.
        items: list[tuple[int, int, np.ndarray]] = []
        uniq: dict[tuple[Any, ...], int] = {}
        to_uniq = np.empty(len(keys), dtype=i32)
        for n, (a, d, s0, s1, s2) in enumerate(keys):
            disp = pos[d] + cell @ np.array([s0, s1, s2]) - pos[a]
            ukey = (int(sp_of[a]), int(sp_of[d]), *np.round(disp, 9).tolist())
            if ukey not in uniq:
                uniq[ukey] = len(items)
                items.append((int(sp_of[a]), int(sp_of[d]), disp))
            to_uniq[n] = uniq[ukey]
        self._idx["pp_v"] = np.ascontiguousarray(to_uniq[self._idx["pp_v"]])
        xs_v_arr = self._idx["xs_v"]
        self._idx["xs_v"] = np.ascontiguousarray(np.where(xs_v_arr >= 0, to_uniq[np.maximum(xs_v_arr, 0)], -1).astype(i32))
        blocks = two_centre_blocks(items, kern_w)
        self.sizes["n_v_blocks"] = len(items)
        self.v_off = np.concatenate([[0], np.cumsum([x.size for x in blocks])[:-1]]).astype(i64)
        self.v_flat = np.concatenate([x.ravel() for x in blocks]) if blocks else np.zeros(0)
        del blocks
        self.sizes["time_two_center_kernel_s"] = time.perf_counter() - t0
        self.sizes["n_v_pairs"] = len(keys)
        self.sizes["stored_mib"] = (self.la_flat.nbytes + self.v_flat.nbytes) / 2**20
        self._n_o32 = self.n_o.astype(i32)
        self._n_x32 = self.n_x.astype(i32)
        self._op_b32 = o_b_arr.astype(i32)
        self._pp_d32 = self.pp_d.astype(i32)

    # ------------------------------------------------------------------------------------------------ build
    def _apply(self, p_edges: np.ndarray, symmetric: bool) -> np.ndarray:
        """Exchange matrix on the edges for one real density matrix; ``symmetric`` selects the sign of T3."""
        pflat = np.zeros(self.n_block_values)
        pflat[self.edge_pos] = p_edges
        k_main = np.zeros(self.n_block_values)
        k_t2 = np.zeros(self.n_block_values)
        ix = self._idx
        ptr = {k: v.ctypes.data_as(_LPTR if v.dtype == np.int64 else _IPTR) for k, v in ix.items()}
        rc = self._lib.jsiesta_lri_contract(
            self.n_atoms, self._n_o32.ctypes.data_as(_IPTR), self._n_x32.ctypes.data_as(_IPTR),
            self._op_b32.ctypes.data_as(_IPTR), self.la_off.ctypes.data_as(_LPTR), self.la_flat.ctypes.data_as(_DPTR),
            self.op_ptr.ctypes.data_as(_LPTR), self._pp_d32.ctypes.data_as(_IPTR), self.pp_off.ctypes.data_as(_LPTR),
            ptr["pp_v"], self.pp_ptr.ctypes.data_as(_LPTR), self.v_off.ctypes.data_as(_LPTR),
            self.v_flat.ctypes.data_as(_DPTR), ptr["xs_ptr"], ptr["xs_atom"], ptr["xs_v"], ptr["xs_col"], ptr["xs_ncol"],
            ptr["xinv_ptr"], ptr["xinv_p"], ptr["xinv_q"], ptr["t1_ptr"], ptr["t1"], ptr["t2_ptr"], ptr["t2"],
            ptr["zs_ptr"], ptr["zs_atom"], ptr["zs_col"], ptr["zs_ncol"], ptr["zinv_ptr"], ptr["zinv_q"],
            ptr["zinv_p"], ptr["t4_ptr"], ptr["t4_p"], ptr["t4_k"], ptr["t4_q"],
            self.n_block_values, pflat.ctypes.data_as(_DPTR), k_main.ctypes.data_as(_DPTR), k_t2.ctypes.data_as(_DPTR),
        )  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"jsiesta_lri_contract failed with code {rc}.")
        k2e = k_t2[self.edge_pos]
        return k_main[self.edge_pos] + k2e + (k2e[self._transpose] if symmetric else -k2e[self._transpose])

    def exchange_matrices(self, dm: np.ndarray) -> np.ndarray:
        r"""Bare exchange matrices :math:`K[P]` of density matrices, without sign or spin factor.

        Theory:
            :math:`K_{\mu\lambda} = \sum_{\nu\sigma} P_{\nu\sigma}(\mu\nu|\lambda\sigma)` with the factorised
            integrals of the module description; one result per row of ``dm``.

        Algorithm:
            Each matrix is split into its parts symmetric and antisymmetric under edge transposition (the third
            term is the transpose of the second for the first and minus it for the second); each part goes through
            ``_apply``. A part that is zero is skipped.

        Parameters:
            dm: Real density matrices on the edges, shape ``(n, n_edges)``.

        Returns:
            Array of the same shape.

        Invariants:
            Linear in ``dm``; symmetric under edge transposition for a symmetric ``dm``.

        SIESTA Mapping:
            None in SIESTA.
        """
        p = np.asarray(dm, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != self.n_edges:
            raise ValueError(f"Density matrix of shape {p.shape}; expected (n, {self.n_edges}).")
        out = np.zeros_like(p)
        t0 = time.perf_counter()
        for i, row in enumerate(p):
            sym = 0.5 * (row + row[self._transpose])
            anti = row - sym
            scale = float(np.max(np.abs(row))) if row.size else 0.0
            if scale == 0.0:
                continue
            if np.max(np.abs(sym)) > 1e-15 * scale:
                out[i] += self._apply(sym, True)
            if np.max(np.abs(anti)) > 1e-15 * scale:
                out[i] += self._apply(anti, False)
        self.last_stats = {"build_ms": int(1e3 * (time.perf_counter() - t0))}
        return out

    def forces_and_strain_derivative(self, dm: np.ndarray, nspin: int) -> tuple[np.ndarray, np.ndarray]:
        r"""Not available for the local RI route: raises ``InputError``.

        Theory:
            The derivative of the fitted integrals needs the derivatives of the three-centre integrals and of the
            metric (coefficients depend on the positions); not implemented.

        Algorithm:
            Raises.

        Parameters:
            dm: Density matrix (unused).
            nspin: Spin mode (unused).

        Returns:
            Never returns.

        Invariants:
            Always raises ``InputError``.

        SIESTA Mapping:
            None in SIESTA.
        """
        from jax_siesta.app.errors import InputError

        raise InputError(
            "Forces and stress are not implemented for the local RI exchange (HFX.Method LocalRI); run without "
            "forces (compute_forces_stress=False) or use the four-centre route (HFX.Method FourCentre)."
        )
