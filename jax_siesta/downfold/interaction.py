r"""Bare and screened Coulomb integrals between the localised orbitals of a target space.

Theory:
    With the pair densities :math:`\rho_{ij}(\mathbf{r}) = w_{i\mathbf{0}}(\mathbf{r})^* w_{j\mathbf{0}}(\mathbf{r})`
    of the localised orbitals of the home cell and an interaction :math:`W(\mathbf{r},\mathbf{r}')` (the bare
    :math:`v`, or the static screened one), the integrals in charge-density order are

    .. math::

        (ij|W|kl)(\mathbf{R}) = \int\!\!\int w_{i\mathbf{0}}(\mathbf{r})^* w_{j\mathbf{0}}(\mathbf{r})\, W(\mathbf{r},\mathbf{r}')\, w_{k\mathbf{R}}(\mathbf{r}')^* w_{l\mathbf{R}}(\mathbf{r}')\, d\mathbf{r}\, d\mathbf{r}' = \frac{1}{N_q V} \sum_{\mathbf{q}} e^{-i\mathbf{q}\cdot\mathbf{R}} \sum_{\mathbf{G}\mathbf{G}'} \rho_{ji}(\mathbf{q}+\mathbf{G})^*\, W_{\mathbf{G}\mathbf{G}'}(\mathbf{q})\, \rho_{kl}(\mathbf{q}+\mathbf{G}'),

    with :math:`\rho_{ij}(\mathbf{Q}) = \int \rho_{ij}(\mathbf{r}) e^{-i\mathbf{Q}\cdot\mathbf{r}} d\mathbf{r}`,
    :math:`W_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) = 4\pi\, \tilde\epsilon^{-1}_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) /
    (|\mathbf{q}+\mathbf{G}||\mathbf{q}+\mathbf{G}'|)`, cell volume :math:`V` and the :math:`N_q` wavevectors of
    the k-mesh. With the dielectric matrix of the constrained polarisation :math:`P_r` (all transitions except
    those inside the target bands) this is the interaction :math:`U` of the down-folded model (constrained random
    phase approximation); with the identity it is the bare interaction. The on-site parameters of the usual
    model Hamiltonians are :math:`U = (ii|ii)`, :math:`U' = (ii|jj)` and :math:`J = (ij|ji)`.

    The term :math:`\mathbf{q}+\mathbf{G} = 0` is an integrable singularity. It is replaced by the difference
    between the integral and the sum over the mesh of an auxiliary function with the same singularity (Gygi and
    Baldereschi, Phys. Rev. B 34, 4405 (1986)), :math:`e^{-\alpha Q^2}/Q^2`:

    .. math::

        D = \frac{1}{(2\pi)^3} \int \frac{e^{-\alpha Q^2}}{Q^2} d\mathbf{Q} - \frac{1}{N_q V} \Big[ \sum_{\mathbf{Q} \ne 0} \frac{e^{-\alpha Q^2}}{Q^2} - \alpha \Big], \qquad \text{singular term} = 4\pi\, D\, \tilde\epsilon^{-1}_{\mathbf{00}}(\mathbf{q}\to 0)\, \rho_{ji}(0)^* \rho_{kl}(0) .

Algorithm:
    The orbitals on the real-space mesh of the supercell of the k-mesh give every :math:`\rho_{ij}(\mathbf{q}+\mathbf{G})`
    by one Fourier transform of the product of two orbitals. The bare sum runs over all plane waves below a high
    cut-off; the screening :math:`\tilde\epsilon^{-1} - 1` is added in the smaller product basis in which the
    dielectric matrix is computed. The dielectric matrices are computed for the wavevectors that are not related
    by a space-group operation or time reversal, and mapped to the others.

Invariants:
    - :math:`(ij|W|kl)(\mathbf{R})^* = (ji|W|lk)(\mathbf{R})`; the bare :math:`(ii|ii)` is positive.
    - With the identity as inverse dielectric matrix the screened integrals equal the bare ones.

SIESTA Mapping:
    None in SIESTA. The same integrals as the ``Wannier`` matrix elements of RESPACK and the cRPA of VASP and
    ABINIT.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from jax_siesta.downfold.planewaves import PlaneWaveMatrices, plane_wave_vectors
from jax_siesta.downfold.polarisation import StaticResponse, coulomb_kernel, inverse_dielectric_matrix, layer_geometry
from jax_siesta.downfold.target import TargetSpace

__all__ = [
    "PairDensities",
    "ScreeningMatrix",
    "coulomb_integrals",
    "kanamori_parameters",
    "map_screening_matrix",
    "pair_densities",
    "reduce_wavevectors",
    "screening_matrix",
    "singular_term_weight",
]


@dataclass(frozen=True)
class PairDensities:
    r"""Fourier coefficients of the products of two localised orbitals of the home cell.

    Theory:
        :math:`\rho_{ij}(\mathbf{Q}) = \int w_{i\mathbf{0}}(\mathbf{r})^* w_{j\mathbf{0}}(\mathbf{r})
        e^{-i\mathbf{Q}\cdot\mathbf{r}} d\mathbf{r}` at the wavevectors of the supercell of the k-mesh,
        :math:`\mathbf{Q} = \sum_a (m_a/N_a)\, \mathbf{b}_a`, which are all :math:`\mathbf{q}+\mathbf{G}` with
        :math:`\mathbf{q}` on the mesh.

    Algorithm:
        Built by ``pair_densities``.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        k_divisions: Divisions of the k-mesh.
        m_int: Integer coordinates ``(n_m, 3)`` of the wavevectors, sorted by length; the first is zero.
        values: ``(n_w, n_w, n_m)``, element ``[i, j]`` is :math:`\rho_{ij}`.

    Invariants:
        ``values[i, j, 0]`` is :math:`\delta_{ij}` up to the mesh error of the overlap.

    SIESTA Mapping:
        None.
    """

    cell: np.ndarray
    k_divisions: tuple[int, int, int]
    m_int: np.ndarray
    values: np.ndarray

    def wavevectors(self) -> np.ndarray:
        r"""Cartesian wavevectors of the stored coefficients.

        Theory:
            :math:`\mathbf{Q} = \sum_c (m_c / N_c)\, \mathbf{b}_c` with the reciprocal vectors of the primitive
            cell and the divisions :math:`N_c` of the k-mesh.

        Algorithm:
            One matrix product.

        Returns:
            Real array ``(n_m, 3)``, Bohr^-1.

        Invariants:
            The entry with ``m_int = 0`` is the zero vector.

        SIESTA Mapping:
            None.
        """
        recip = 2.0 * np.pi * np.linalg.inv(self.cell).T
        return np.asarray((self.m_int / np.asarray(self.k_divisions)[None, :]) @ recip.T)

    def lookup(self, q_int: Any, g_int: Any) -> np.ndarray:
        r"""Positions of the plane waves :math:`\mathbf{q}+\mathbf{G}` in the stored list.

        Theory:
            In units of the reciprocal vectors of the supercell, :math:`m_c = q_c + N_c G_c`.

        Algorithm:
            The integer triples are mapped to one integer key each and searched in the sorted keys of ``m_int``.

        Parameters:
            q_int: Wavevector in units of the spacing of the k-mesh, three integers.
            g_int: Reciprocal lattice vectors, integer array ``(n_g, 3)``.

        Returns:
            Integer array ``(n_g,)`` of positions in ``m_int``, -1 where the plane wave is not stored.

        Invariants:
            ``m_int[result]`` equals ``q_int + N * g_int`` wherever the result is not -1.

        SIESTA Mapping:
            None.
        """
        n = np.asarray(self.k_divisions, dtype=np.int64)
        m = np.asarray(q_int, dtype=np.int64)[None, :] + np.atleast_2d(np.asarray(g_int, dtype=np.int64)) * n[None, :]
        span = 2 * int(np.abs(self.m_int).max()) + 3
        offset = span // 2

        def key(v: np.ndarray) -> np.ndarray:
            return np.asarray(((v[:, 0] + offset) * span + (v[:, 1] + offset)) * span + (v[:, 2] + offset))

        inside = np.all(np.abs(m) <= offset - 1, axis=1)
        keys = key(self.m_int)
        order = np.argsort(keys)
        wanted = key(np.where(inside[:, None], m, 0))
        pos = np.searchsorted(keys[order], wanted)
        pos = np.clip(pos, 0, len(keys) - 1)
        found = inside & (keys[order][pos] == wanted)
        return np.asarray(np.where(found, order[pos], -1))


def pair_densities(target: TargetSpace, planewaves: PlaneWaveMatrices, cutoff_ha: float) -> PairDensities:
    r"""Fourier coefficients of all orbital products up to a plane-wave cut-off.

    Theory:
        The localised orbital is periodic in the supercell of the k-mesh, so the Fourier coefficients of
        :math:`w_i^* w_j` on the mesh of the supercell are the :math:`\rho_{ij}(\mathbf{q}+\mathbf{G})` of every
        mesh wavevector at once; they equal :math:`N_k^{-1} \sum_{\mathbf{k}} \langle \tilde\psi_{i\mathbf{k}} |
        e^{-i(\mathbf{q}+\mathbf{G})\cdot\mathbf{r}} | \tilde\psi_{j\mathbf{k}+\mathbf{q}} \rangle`.

    Algorithm:
        ``TargetSpace.orbitals_on_mesh`` for every orbital, re-ordered to the mesh of the supercell; one
        three-dimensional Fourier transform per pair with :math:`i \le j`, the other from
        :math:`\rho_{ji}(\mathbf{Q}) = \rho_{ij}(-\mathbf{Q})^*`.

    Parameters:
        target: The target space.
        planewaves: Mesh kernels of the structure.
        cutoff_ha: Cut-off :math:`|\mathbf{Q}|^2/2` in Hartree; it must fit in the real-space mesh.

    Returns:
        The ``PairDensities``.

    Invariants:
        The quadrature is that of the real-space mesh; the coefficients near the highest wavevectors of the
        mesh carry its aliasing error.

    SIESTA Mapping:
        None.
    """
    n_k = np.asarray(target.k_divisions)
    n_r = np.asarray(planewaves.mesh_shape)
    shape = tuple(int(x) for x in n_k * n_r)
    supercell = target.cell * n_k[None, :]
    m_int, _ = plane_wave_vectors(supercell, [0.0, 0.0, 0.0], cutoff_ha)
    if np.any(np.abs(m_int).max(axis=0) >= np.asarray(shape) // 2):
        raise ValueError("the cut-off of the pair densities exceeds the wavevectors of the real-space mesh")
    n_w = target.n_orbitals

    def on_supercell(j: int) -> np.ndarray:
        w = target.orbitals_on_mesh(planewaves, j).reshape(*n_k, *n_r)
        return np.ascontiguousarray(w.transpose(0, 3, 1, 4, 2, 5).reshape(shape))

    orbitals = [on_supercell(j) for j in range(n_w)]
    idx = tuple(np.mod(m_int[:, ax], shape[ax]) for ax in range(3))
    idx_minus = tuple(np.mod(-m_int[:, ax], shape[ax]) for ax in range(3))
    values = np.empty((n_w, n_w, m_int.shape[0]), dtype=np.complex128)
    for i in range(n_w):
        for j in range(i, n_w):
            coefficients = np.fft.fftn(np.conj(orbitals[i]) * orbitals[j]) * planewaves.dvol
            values[i, j] = coefficients[idx]
            if j != i:
                values[j, i] = np.conj(coefficients[idx_minus])
    return PairDensities(
        cell=np.asarray(target.cell), k_divisions=target.k_divisions, m_int=m_int, values=values
    )


def singular_term_weight(
    cell: Any, k_divisions: tuple[int, int, int], alpha: float | None = None, truncation: int | None = None
) -> float:
    r"""Weight :math:`D` that replaces :math:`1/(N_q V Q^2)` at :math:`\mathbf{Q} = 0` in a Coulomb sum.

    Theory:
        See the module docstring: the integral over all wavevectors of :math:`e^{-\alpha Q^2}/Q^2` is
        :math:`2\pi\sqrt{\pi/\alpha}`, and the sum runs over the non-zero wavevectors of the supercell of the
        k-mesh; :math:`-\alpha` is the limit of :math:`(e^{-\alpha Q^2} - 1)/Q^2`.

        For a layer with the truncated interaction of ``coulomb_kernel`` the singularity is
        :math:`2\pi L/Q_\parallel` in the plane :math:`Q_z = 0`. The auxiliary function is
        :math:`2\pi L\, e^{-\alpha Q^2}/Q`, whose integral per unit of :math:`N_q V` is
        :math:`\tfrac12\sqrt{\pi/\alpha}`, and the limit of the difference between the interaction and the
        auxiliary function at zero wavevector is :math:`-\pi L^2/2`. The returned weight is divided by
        :math:`4\pi` so that the singular term is :math:`4\pi D` times the pair densities in both cases.

    Algorithm:
        Direct sum over the wavevectors with :math:`\alpha Q^2 < 36`.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        k_divisions: Divisions of the k-mesh.
        alpha: Width of the auxiliary function in Bohr^2; by default the square of the longest lattice vector
            of the unit cell divided by :math:`(2\pi)^2` (for a layer the longest in-plane vector).
        truncation: Lattice vector normal to a layer, for the truncated interaction; the k-mesh must have one
            division along it.

    Returns:
        :math:`D` in Bohr^-1.

    Invariants:
        Tends to zero as :math:`N_q^{-1/3}` (for a layer as :math:`N_q^{-1/2}`); for a large supercell it does
        not depend on ``alpha``.

    SIESTA Mapping:
        None; the treatment of the exchange singularity of plane-wave hybrid-functional codes.
    """
    a = np.asarray(cell, dtype=np.float64)
    n = np.asarray(k_divisions)
    supercell = a * n[None, :]
    if truncation is not None:
        if n[truncation] != 1:
            raise ValueError("the k-mesh must have one division along the normal of the layer")
        height, _ = layer_geometry(a, truncation)
        in_plane = [c for c in range(3) if c != truncation]
        if alpha is None:
            alpha = float(np.linalg.norm(a[:, in_plane], axis=0).max() / (2.0 * np.pi)) ** 2
        m_int, vectors = plane_wave_vectors(supercell, [0.0, 0.0, 0.0], 18.0 / alpha)
        vectors = vectors[m_int[:, truncation] == 0]
        q = np.linalg.norm(vectors[1:], axis=1)
        volume = float(abs(np.linalg.det(supercell)))
        lattice_sum = np.sum(2.0 * np.pi * height * np.exp(-alpha * q * q) / q) + 0.5 * np.pi * height**2
        return float((0.5 * np.sqrt(np.pi / alpha) - lattice_sum / volume) / (4.0 * np.pi))
    if alpha is None:
        alpha = float(np.linalg.norm(a, axis=0).max() / (2.0 * np.pi)) ** 2
    _, vectors = plane_wave_vectors(supercell, [0.0, 0.0, 0.0], 18.0 / alpha)
    q2 = np.sum(vectors[1:] ** 2, axis=1)
    volume = float(abs(np.linalg.det(supercell)))
    integral = 2.0 * np.pi * np.sqrt(np.pi / alpha) / (2.0 * np.pi) ** 3
    return float(integral - (np.sum(np.exp(-alpha * q2) / q2) - alpha) / volume)


@dataclass(frozen=True)
class ScreeningMatrix:
    r"""Screening part :math:`\tilde\epsilon^{-1} - 1` of the inverse dielectric matrix at one wavevector.

    Theory:
        See the module docstring. For :math:`\mathbf{q} = 0` the matrix is that of a small wavevector: the head
        is :math:`\tilde\epsilon^{-1}_{\mathbf{00}}(\mathbf{q}\to 0) - 1`, and the wings, which are odd in the
        direction of :math:`\mathbf{q}`, are not used.

    Algorithm:
        Built by ``screening_matrix`` or ``map_screening_matrix``.

    Parameters:
        q_int: Wavevector in units of the mesh spacing, integers ``(3,)``.
        g_int: Reciprocal vectors of the product basis ``(n_g, 3)``.
        matrix: ``(n_g, n_g)``, index order ``(G, G')``.
        small_q: Length in Bohr^-1 of the small wavevector at which the matrix of :math:`\mathbf{q} = 0` was
            computed; zero for the other wavevectors.

    Invariants:
        Hermitian.

    SIESTA Mapping:
        None.
    """

    q_int: np.ndarray
    g_int: np.ndarray
    matrix: np.ndarray
    small_q: float = 0.0


def screening_matrix(
    response: StaticResponse | Sequence[StaticResponse],
    q_int: Any,
    cutoff_ha: float,
    exclude_bands: Any | None = None,
    closure: bool = True,
    small_q_direction: Any = (1.0, 2.0, 3.0),
    small_q_length: float = 1e-3,
    exclude_probability: Any | None = None,
    truncation: int | None = None,
    frequency_ha: float = 0.0,
) -> ScreeningMatrix:
    r"""Screening matrix :math:`\tilde\epsilon^{-1} - 1` at a wavevector of the k-mesh.

    Theory:
        The inverse of :math:`\delta - 4\pi P/(|\mathbf{q}+\mathbf{G}||\mathbf{q}+\mathbf{G}'|)` minus the
        identity, with the full polarisation or the constrained one. For a spin-polarised calculation the
        polarisation is the sum of those of the two spin channels: the screening acts on the charge and is the
        same for both spins.

    Algorithm:
        ``StaticResponse.polarisation`` and a dense inversion. At :math:`\mathbf{q} = 0` the polarisation is
        computed at a small wavevector along ``small_q_direction`` with the plane waves of :math:`\mathbf{q} = 0`.

    Parameters:
        response: Static response of the converged Hamiltonian on the k-mesh, or one response per spin channel
            (each built with ``spin_degeneracy=1`` from the Hamiltonian of its channel). With several responses
            ``exclude_bands`` and ``exclude_probability`` are sequences with one entry per response.
        q_int: Wavevector in units of the mesh spacing (integers, component ``a`` between 0 and ``N_a - 1``).
        cutoff_ha: Cut-off of the product basis, :math:`|\mathbf{q}+\mathbf{G}|^2/2` in Hartree.
        exclude_bands: Target bands whose mutual transitions are left out (constrained polarisation); ``None``
            for the full polarisation.
        closure: Add the completeness correction for the states outside the orbital basis.
        small_q_direction: Direction of the small wavevector, fractional reciprocal coordinates.
        small_q_length: Its length in Bohr^-1.
        exclude_probability: Band probabilities of the weighted method, passed to
            ``StaticResponse.polarisation``.
        truncation: Lattice vector normal to a layer, for the truncated interaction of ``coulomb_kernel``. The
            small wavevector is then taken in the plane of the layer.
        frequency_ha: Imaginary frequency in Hartree; zero for the static screening.

    Returns:
        The ``ScreeningMatrix``.

    Invariants:
        Zero when the polarisation vanishes.

    SIESTA Mapping:
        None.
    """
    if isinstance(response, StaticResponse):
        responses: list[StaticResponse] = [response]
        excluded_sets: list[Any] = [exclude_bands]
        probabilities: list[Any] = [exclude_probability]
    else:
        responses = list(response)
        excluded_sets = [None] * len(responses) if exclude_bands is None else list(exclude_bands)
        probabilities = [None] * len(responses) if exclude_probability is None else list(exclude_probability)
        if len(excluded_sets) != len(responses) or len(probabilities) != len(responses):
            raise ValueError("one set of excluded bands (or probabilities) per response is needed")
        if any(r.k_divisions != responses[0].k_divisions for r in responses):
            raise ValueError("the responses must share the k-mesh")
    response = responses[0]
    q_i = np.asarray(q_int, dtype=np.int64).reshape(3)
    q = q_i / np.asarray(response.k_divisions)
    g_int, _ = plane_wave_vectors(response.cell, q, cutoff_ha)
    small_q = 0.0
    if truncation is not None and (q_i[truncation] != 0 or response.k_divisions[truncation] != 1):
        raise ValueError("the wavevector must lie in the plane of the layer and the k-mesh have one division along its normal")
    if np.all(q_i == 0):
        d = np.array(small_q_direction, dtype=np.float64)
        if truncation is not None:
            d[truncation] = 0.0
        q = d * (small_q_length / np.linalg.norm(response.recip @ d))
        small_q = float(small_q_length)
    p = np.zeros((g_int.shape[0],) * 2, dtype=np.complex128)
    for item, bands, probability in zip(responses, excluded_sets, probabilities, strict=True):
        p += item.polarisation(
            q, g_int, closure=closure, exclude_bands=bands, exclude_probability=probability, frequency_ha=frequency_ha
        )
    inverse = inverse_dielectric_matrix(p, response.cell, q, g_int, truncation)
    return ScreeningMatrix(q_int=q_i, g_int=g_int, matrix=inverse - np.eye(g_int.shape[0]), small_q=small_q)


def reduce_wavevectors(
    k_divisions: tuple[int, int, int], rotations_frac: Any | None = None, time_reversal: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Wavevectors of the mesh that are not related by symmetry, and the operation that gives each of the others.

    Theory:
        A space-group operation :math:`\mathbf{r} \to \mathbf{W}\mathbf{r} + \mathbf{t}` (fractional
        coordinates) takes the wavevector :math:`\mathbf{q}` to :math:`\mathbf{W}^{-T}\mathbf{q}`; time reversal
        takes it to :math:`-\mathbf{q}`.

    Algorithm:
        The wavevectors are visited in mesh order; the first of each orbit is kept.

    Parameters:
        k_divisions: Divisions of the Gamma-centred mesh.
        rotations_frac: Rotation matrices ``(n_ops, 3, 3)`` in fractional coordinates; ``None`` for the identity.
        time_reversal: Also use :math:`\mathbf{q} \to -\mathbf{q}`.

    Returns:
        ``(q_int, source, operation, reversed)``: all wavevectors in units of the mesh spacing ``(n_q, 3)`` in
        mesh order; for each, the position of its representative in the same list, the index of the operation
        and whether time reversal is applied after it.

    Invariants:
        A representative maps to itself by the first operation that does so; the mesh must be invariant under
        the operations.

    SIESTA Mapping:
        The reduction of the k-points in ``kgridinit``, applied to the wavevectors of the response.
    """
    n = np.asarray(k_divisions, dtype=np.int64)
    rotations = np.eye(3, dtype=np.int64)[None] if rotations_frac is None else np.asarray(rotations_frac, dtype=np.int64)
    grids = np.meshgrid(*[np.arange(d) for d in n], indexing="ij")
    q_int = np.stack(grids, axis=-1).reshape(-1, 3)
    flat = {tuple(v): i for i, v in enumerate(q_int.tolist())}
    source = np.full(len(q_int), -1, dtype=np.int64)
    operation = np.zeros(len(q_int), dtype=np.int64)
    reverse = np.zeros(len(q_int), dtype=bool)
    recip_rot = [np.rint(np.linalg.inv(w.astype(np.float64)).T).astype(np.int64) for w in rotations]
    for i, q in enumerate(q_int):
        if source[i] >= 0:
            continue
        for sign in (1, -1) if time_reversal else (1,):
            for op, w in enumerate(recip_rot):
                image = sign * (w @ q)
                scaled = image  # still in units of the mesh spacing when the mesh is invariant
                j = flat[tuple(np.mod(scaled, n).tolist())]
                if source[j] < 0:
                    source[j], operation[j], reverse[j] = i, op, sign < 0
    return q_int, source, operation, reverse


def map_screening_matrix(
    matrix: ScreeningMatrix,
    q_int_target: Any,
    k_divisions: tuple[int, int, int],
    cell: Any,
    cutoff_ha: float,
    rotation_frac: Any,
    translation_frac: Any,
    time_reversed: bool,
) -> ScreeningMatrix:
    r"""Screening matrix at a wavevector related by symmetry to one where it is known.

    Theory:
        For an operation :math:`\{\mathbf{W}|\mathbf{t}\}` of the space group and plane waves
        :math:`\mathbf{Q}' = \mathbf{W}^{-T}\mathbf{Q}` (fractional reciprocal coordinates),

        .. math::

            X(\mathbf{Q}'_1, \mathbf{Q}'_2) = e^{2\pi i\mathbf{Q}'_1\cdot\mathbf{t}}\, X(\mathbf{Q}_1, \mathbf{Q}_2)\, e^{-2\pi i\mathbf{Q}'_2\cdot\mathbf{t}},

        and time reversal gives :math:`X(-\mathbf{Q}_1, -\mathbf{Q}_2) = X(\mathbf{Q}_1, \mathbf{Q}_2)^*`. The matrices follow
        the convention of the polarisation, :math:`X(\mathbf{Q}_1, \mathbf{Q}_2) = V^{-1}\int\!\!\int
        e^{i\mathbf{Q}_1\cdot\mathbf{r}} X(\mathbf{r},\mathbf{r}') e^{-i\mathbf{Q}_2\cdot\mathbf{r}'}`.

    Algorithm:
        The plane waves of the target wavevector are taken back to those of the source and looked up.

    Parameters:
        matrix: Known matrix at the source wavevector.
        q_int_target: Target wavevector in units of the mesh spacing.
        k_divisions: Divisions of the mesh.
        cell: Lattice vectors as columns, Bohr.
        cutoff_ha: Cut-off of the product basis (the one used for ``matrix``).
        rotation_frac: :math:`\mathbf{W}`, integer ``(3, 3)``.
        translation_frac: :math:`\mathbf{t}`, ``(3,)``.
        time_reversed: Apply time reversal after the spatial operation.

    Returns:
        The ``ScreeningMatrix`` at the target wavevector, on its own list of plane waves.

    Invariants:
        The identity operation returns the input.

    SIESTA Mapping:
        None.
    """
    n = np.asarray(k_divisions, dtype=np.int64)
    q_t = np.asarray(q_int_target, dtype=np.int64).reshape(3)
    w = np.asarray(rotation_frac, dtype=np.int64)
    t = np.asarray(translation_frac, dtype=np.float64)
    g_target, _ = plane_wave_vectors(cell, q_t / n, cutoff_ha)
    # plane waves in units of the mesh spacing: m = q + N G
    m_target = q_t[None, :] + g_target * n[None, :]
    m_spatial = -m_target if time_reversed else m_target  # image under the spatial operation alone
    m_source = m_spatial @ w  # W^T m, row-vector form
    g_source = m_source - matrix.q_int[None, :]
    if np.any(np.mod(g_source, n) != 0):
        raise ValueError("the operation does not take the source wavevector to the target wavevector")
    g_source = g_source // n
    index = {tuple(v): i for i, v in enumerate(matrix.g_int.tolist())}
    try:
        pos = np.array([index[tuple(v)] for v in g_source.tolist()])
    except KeyError as exc:
        raise ValueError("the plane waves of the two wavevectors do not correspond (different cut-offs?)") from exc
    phase = np.exp(2j * np.pi * ((m_spatial / n[None, :]) @ t))
    mapped = phase[:, None] * matrix.matrix[np.ix_(pos, pos)] * np.conj(phase)[None, :]
    if time_reversed:
        mapped = np.conj(mapped)
    return ScreeningMatrix(q_int=q_t, g_int=g_target, matrix=mapped, small_q=matrix.small_q)


def coulomb_integrals(
    densities: PairDensities,
    r_int: Any,
    screening: Sequence[ScreeningMatrix] | None = None,
    alpha: float | None = None,
    truncation: int | None = None,
    densities_right: PairDensities | None = None,
) -> np.ndarray:
    r"""Coulomb integrals :math:`(ij|W|kl)(\mathbf{R})` between localised orbitals.

    Theory:
        The formula of the module docstring. Without ``screening`` the interaction is the bare one; with it,
        :math:`W = v + v^{1/2}(\tilde\epsilon^{-1} - 1)v^{1/2}` and the second term is added in the product basis
        of the screening matrices. In the index convention of the stored matrices the second term is
        :math:`(N_q V)^{-1} \sum_{\mathbf{q}} e^{i\mathbf{q}\cdot\mathbf{R}} \sum_{\mathbf{G}\mathbf{G}'}
        \rho_{ij}(\mathbf{q}+\mathbf{G})\, [W - v]_{\mathbf{G}\mathbf{G}'}(\mathbf{q})\,
        \rho_{lk}(\mathbf{q}+\mathbf{G}')^*`.

        For a layer (``truncation``) the interaction is that of ``coulomb_kernel``. The head of the screening
        matrix then tends to zero linearly, :math:`\tilde\epsilon^{-1}_{\mathbf{00}}(\mathbf{q}) \approx
        1/(1 + a q)` with :math:`a = 2\pi\alpha_{2D}`, while the interaction diverges as :math:`2\pi L/q`, so
        the screening part of the head has the finite limit :math:`-2\pi L a`. Its mean over the region of
        the Brillouin zone that belongs to :math:`\mathbf{q} = 0`, taken as a disc of radius :math:`r` and the
        same area, is :math:`-2\pi L a \cdot 2[a r - \ln(1 + a r)]/(a r)^2`; :math:`a` comes from the head at the
        small wavevector.

    Algorithm:
        The bare sum over all stored wavevectors is a matrix product over the plane waves for each lattice
        vector. The screening part needs one screening matrix for every wavevector of the mesh. The singular
        term uses ``singular_term_weight``; at :math:`\mathbf{q} = 0` the wings of the screening matrix are left
        out.

    Parameters:
        densities: Pair densities of the localised orbitals.
        r_int: Lattice vectors ``(n_r, 3)`` of the second pair of orbitals.
        screening: Screening matrices of all wavevectors of the mesh, or ``None`` for the bare interaction.
        alpha: Width of the auxiliary function of the singular term, Bohr^2.
        truncation: Lattice vector normal to a layer, for the truncated interaction; the screening matrices
            must have been computed with the same value.
        densities_right: Pair densities of the second pair of orbitals ``(k, l)`` when they differ from those of
            the first pair, for example the orbitals of the other spin channel. Same cell, mesh and cut-off.

    Returns:
        Complex array ``(n_r, n_w, n_w, n_w', n_w')`` in Hartree, element ``[r, i, j, k, l]``.

    Invariants:
        With screening matrices equal to zero the result is the bare one.

    SIESTA Mapping:
        None.
    """
    n = np.asarray(densities.k_divisions, dtype=np.int64)
    n_q = int(np.prod(n))
    volume = float(abs(np.linalg.det(densities.cell)))
    r = np.atleast_2d(np.asarray(r_int, dtype=np.int64))
    n_w = densities.values.shape[0]
    other = densities if densities_right is None else densities_right
    if other is not densities and (
        other.k_divisions != densities.k_divisions
        or other.m_int.shape != densities.m_int.shape
        or np.any(other.m_int != densities.m_int)
        or np.abs(other.cell - densities.cell).max() > 1e-10
    ):
        raise ValueError("the two sets of pair densities must share the cell, the k-mesh and the wavevectors")
    n_x = other.values.shape[0]
    # index [ij, m]. rho_left carries the first pair (i, j), rho_right the second pair (k, l), both as they enter the
    # bare sum; the screening part uses the complex conjugates rho_ij and conj(rho_lk) (see below).
    rho_left = np.conj(densities.values.transpose(1, 0, 2)).reshape(n_w * n_w, -1)  # conj(rho_ji)
    rho_right = other.values.reshape(n_x * n_x, -1)  # rho_kl
    rho_first = densities.values.reshape(n_w * n_w, -1)  # rho_ij
    rho_second = np.conj(other.values.transpose(1, 0, 2)).reshape(n_x * n_x, -1)  # conj(rho_lk)
    vectors = densities.wavevectors()
    if np.sum(vectors[0] ** 2) > 1e-14:
        raise ValueError("the first stored wavevector must be zero")
    kernel = coulomb_kernel(densities.cell, vectors, truncation)
    weight = singular_term_weight(densities.cell, densities.k_divisions, alpha, truncation)
    head = 4.0 * np.pi * weight * np.outer(rho_left[:, 0], rho_right[:, 0])

    out = np.empty((r.shape[0], n_w * n_w, n_x * n_x), dtype=np.complex128)
    reduced = densities.m_int / n[None, :]
    for ir, vec in enumerate(r):
        phase = np.exp(-2j * np.pi * (reduced @ vec))
        out[ir] = (rho_left * (kernel * phase)[None, :]) @ rho_right.T / (n_q * volume) + head

    if screening is not None:
        if len(screening) != n_q:
            raise ValueError(f"one screening matrix per wavevector of the mesh is needed ({n_q}), not {len(screening)}")
        recip = 2.0 * np.pi * np.linalg.inv(densities.cell).T
        for item in screening:
            pos = densities.lookup(item.q_int, item.g_int)
            if np.any(pos < 0):
                raise ValueError("the pair densities do not contain the plane waves of the screening matrices")
            x = np.array(item.matrix, dtype=np.complex128)
            root = np.sqrt(coulomb_kernel(densities.cell, (item.g_int + (item.q_int / n)[None, :]) @ recip.T, truncation))
            at_zero = bool(np.all(item.q_int == 0))
            head_screening = 0.0
            if at_zero:
                zero = int(np.flatnonzero(np.all(item.g_int == 0, axis=1))[0])
                head_screening = x[zero, zero]
                x[zero, :] = 0.0
                x[:, zero] = 0.0
            scaled = x * root[:, None] * root[None, :]
            # the matrices are stored as X(G, G') = int int e^{+i(q+G).r} X(r, r') e^{-i(q+G').r'} / V (the convention
            # of the polarisation), hence rho_ij on the left and conj(rho_lk) on the right, with e^{+iq.R}
            term = (rho_first[:, pos] @ scaled) @ rho_second[:, pos].T / (n_q * volume)
            q_phase = np.exp(2j * np.pi * (r @ (item.q_int / n)))
            out += q_phase[:, None, None] * term[None]
            if at_zero and truncation is None:
                out += (head_screening * head)[None]
            elif at_zero and truncation is not None:
                if item.small_q <= 0.0:
                    raise ValueError("the screening matrix of q = 0 does not carry the length of its small wavevector")
                height, _ = layer_geometry(densities.cell, truncation)
                slope = (1.0 / (1.0 + head_screening.real) - 1.0) / item.small_q
                radius = np.sqrt(4.0 * np.pi * height / (n_q * volume))  # disc with the area of one mesh wavevector
                x_r = slope * radius
                mean = 1.0 - 2.0 * x_r / 3.0 if abs(x_r) < 1e-4 else 2.0 * (x_r - np.log1p(x_r)) / x_r**2
                value = -2.0 * np.pi * height * slope * mean / (n_q * volume)
                out += (value * np.outer(rho_left[:, 0], rho_right[:, 0]))[None]
    return out.reshape(r.shape[0], n_w, n_w, n_x, n_x)


def kanamori_parameters(integrals: Any) -> tuple[float, float, float]:
    r"""Orbital averages :math:`U`, :math:`U'` and :math:`J` of the on-site integrals.

    Theory:
        :math:`U = \overline{(ii|ii)}`, :math:`U' = \overline{(ii|jj)}` and :math:`J = \overline{(ij|ji)}` with
        the averages over the orbitals and over the pairs :math:`i \ne j`.

    Algorithm:
        Sums over the tensor of one lattice vector.

    Parameters:
        integrals: ``(n_w, n_w, n_w, n_w)`` in charge-density order, for :math:`\mathbf{R} = 0`.

    Returns:
        ``(U, U', J)`` in the units of the input (real parts).

    Invariants:
        For orbitals related by cubic symmetry :math:`U' = U - 2J` holds for a spherically symmetric
        interaction, and approximately otherwise.

    SIESTA Mapping:
        None.
    """
    u = np.asarray(integrals)
    n_w = u.shape[0]
    direct = np.einsum("iijj->ij", u).real
    exchange = np.einsum("ijji->ij", u).real
    off = ~np.eye(n_w, dtype=bool)
    u_inter = float(direct[off].mean()) if n_w > 1 else 0.0
    j_hund = float(exchange[off].mean()) if n_w > 1 else 0.0
    return float(np.diag(direct).mean()), u_inter, j_hund
