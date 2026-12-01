r"""Target space of entangled bands: disentanglement and band probabilities for the constrained polarisation.

Theory:
    When the bands of the model cross other bands, no set of band indices defines the target space. With
    :math:`N_w` trial orbitals and, at each k-point, the :math:`N_b(\mathbf{k}) \ge N_w` bands of an outer set
    (band indices, optionally restricted to an energy window), the projections
    :math:`A = C^\dagger S g` (restricted to these bands) define an :math:`N_w`-dimensional subspace with the
    orthonormal basis :math:`T = A (A^\dagger A)^{-1/2}`, a rectangular matrix :math:`N_b \times N_w`. Bands
    inside a frozen window are kept exactly: they are part of the subspace, and the trial orbitals supply only the
    remaining directions, from their projection on the other bands.

    Two constrained polarisations follow.

    - Disentanglement (Miyake, Aryasetiawan and Imada, Phys. Rev. B 80, 155134 (2009)): the Hamiltonian is
      diagonalised inside the subspace, :math:`T^\dagger \varepsilon T`, and inside its orthogonal complement
      within the outer bands; the coupling between the two is dropped. The result is a band structure in which
      the model bands are separated from the rest by construction, and the constrained polarisation is the one of
      separated bands, computed with these states: all transitions except those between two model states.
    - Weighted method (Şaşıoğlu, Friedrich and Blügel, Phys. Rev. B 83, 121101 (2011)): the Kohn-Sham states are
      kept, and the transition :math:`n\mathbf{k} \to m\mathbf{k}+\mathbf{q}` is weighted with
      :math:`1 - p_n(\mathbf{k})\, p_m(\mathbf{k}+\mathbf{q})`, where
      :math:`p_n = \sum_{j} |T_{nj}|^2` is the probability of the band to be in the (correlated part of the)
      target space.

    For separated bands (:math:`N_b = N_w`) :math:`T` is unitary, the disentangled states span the same bands
    with the same energies and :math:`p_n = 1`, so both reduce to the exclusion of the target bands.

Algorithm:
    Singular value decompositions of :math:`N_b \times N_w` matrices and two Hermitian diagonalisations per
    k-point. The functions take the states of one k-point, so they apply to the k-mesh and to the displaced
    points :math:`\mathbf{k}+\mathbf{q}` of the long wavelength limit alike.

Invariants:
    - :math:`T^\dagger T = 1`; the subspace does not depend on the phases of the eigenvectors.
    - The disentangled states are a unitary rotation of the outer bands, so the space spanned by all states, and
      with it the completeness used by the closure term, is unchanged.
    - :math:`0 \le p_n \le 1` and :math:`\sum_n p_n` is the number of correlated orbitals.

SIESTA Mapping:
    None in SIESTA. Wannier90 performs the corresponding subspace selection with an additional minimisation of
    the gauge-invariant spread, which is not done here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from jax_siesta.core.types import BasisData, Structure
from jax_siesta.downfold.planewaves import PlaneWaveMatrices, uniform_kmesh
from jax_siesta.downfold.target import TargetSpace, TrialTerm, _trial_bloch, _trial_centres, _trial_terms


class Disentanglement:
    r"""Subspace of projected orbitals inside a set of entangled bands.

    Theory:
        See the module docstring.

    Algorithm:
        ``subspace`` builds :math:`T(\mathbf{k})` for the states of one k-point; ``states`` and ``probabilities``
        derive the disentangled band structure and the band probabilities from it; ``target_space`` collects
        :math:`T` on the k-mesh into a ``TargetSpace`` (hopping integrals, orbitals on the mesh, pair densities).

    Parameters:
        structure: Atomic structure.
        basis: Orbital basis.
        planewaves: Mesh kernels of the structure (used for the Bloch sum of the overlap).
        overlap: Overlap on the sparse pattern ``(n_edges,)``.
        outer_bands: Indices of the bands from which the subspace is taken (the same at every k-point), at
            least as many as trial orbitals.
        trial: One entry per localised orbital, a basis orbital index or a list of terms
            ``(orbital index, lattice shift, coefficient)``, as in ``project_target_space``.
        window: Optional energy window ``(e_min, e_max)`` in Hartree; outer bands outside it do not contribute
            at that k-point.
        frozen_window: Optional energy window in Hartree; outer bands inside it belong to the subspace exactly.
        correlated: Indices of the localised orbitals whose weight defines the band probabilities and the
            default excluded transitions (all orbitals when ``None``).
        min_singular_value: Smallest accepted singular value of the projections.
        min_projection: Outer bands whose summed squared projection on the trial orbitals is below this value
            are left out at that k-point, also from the frozen bands. Zero (the default) keeps all. A small
            positive value selects bands by symmetry, for example the bands that are odd under the mirror
            plane of a layer when the trial orbitals are ``pz`` orbitals.

    Invariants:
        Raises ``ValueError`` at a k-point with fewer usable bands than orbitals, with more frozen bands than
        orbitals, or where the trial orbitals do not span the required directions.

    SIESTA Mapping:
        None.
    """

    def __init__(
        self,
        structure: Structure,
        basis: BasisData,
        planewaves: PlaneWaveMatrices,
        overlap: Any,
        outer_bands: Sequence[int],
        trial: Sequence[int | Sequence[TrialTerm]],
        window: tuple[float, float] | None = None,
        frozen_window: tuple[float, float] | None = None,
        correlated: Sequence[int] | None = None,
        min_singular_value: float = 1e-3,
        min_projection: float = 0.0,
    ) -> None:
        self.cell = np.asarray(structure.cell, dtype=np.float64)
        self.planewaves = planewaves
        self.outer_bands = tuple(int(b) for b in outer_bands)
        self.terms = _trial_terms(trial)
        self.n_orbitals = len(self.terms)
        if len(self.outer_bands) < self.n_orbitals:
            raise ValueError(f"{self.n_orbitals} trial orbitals need at least as many outer bands, not {len(self.outer_bands)}")
        self.window = window
        self.frozen_window = frozen_window
        self.correlated = tuple(range(self.n_orbitals)) if correlated is None else tuple(int(j) for j in correlated)
        self.min_singular_value = float(min_singular_value)
        self.min_projection = float(min_projection)
        self._s = np.asarray(overlap, dtype=np.float64).reshape(1, -1)
        self.centres_guess = _trial_centres(
            self.terms, self.cell, np.asarray(structure.positions, dtype=np.float64), np.asarray(basis.orb_atom)
        )

    @property
    def model_bands(self) -> tuple[int, ...]:
        """Positions of the model states in the arrays returned by ``states``, in ascending order of energy."""
        return self.outer_bands[: self.n_orbitals]

    def subspace(self, k_frac: Any, energies: Any, coefficients: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""Orthonormal basis :math:`T(\mathbf{k})` of the subspace in the gauge of the trial orbitals.

        Theory:
            Without frozen bands :math:`T = X Y^\dagger` for the projections :math:`A = X \sigma Y^\dagger` on the
            usable outer bands. With :math:`N_f` frozen bands the subspace is spanned by these bands and by the
            :math:`N_w - N_f` leading left singular vectors of the projections on the other bands; the gauge is
            then fixed by the projection of the trial orbitals on this subspace.

        Algorithm:
            One or two singular value decompositions.

        Parameters:
            k_frac: Fractional wavevector.
            energies: Band energies at this wavevector ``(n_bands,)``, Hartree.
            coefficients: Eigenvectors ``(n_orb, n_bands)``.

        Returns:
            ``T`` as a complex array ``(n_outer, n_w)`` (rows in the order of ``outer_bands``) and the singular
            values that were tested against ``min_singular_value``.

        Invariants:
            ``T`` has orthonormal columns; rows of bands outside the window vanish.

        SIESTA Mapping:
            None.
        """
        k = np.asarray(k_frac, dtype=np.float64).reshape(3)
        e = np.asarray(energies, dtype=np.float64)[list(self.outer_bands)]
        c = np.asarray(coefficients)[:, list(self.outer_bands)]
        n_w = self.n_orbitals
        usable: np.ndarray = np.ones(e.shape[0], dtype=bool)
        if self.window is not None:
            usable = (e >= self.window[0]) & (e <= self.window[1])
        s_k = np.asarray(self.planewaves.bloch(self._s, k))[0]
        a = c.conj().T @ s_k @ _trial_bloch(self.terms, c.shape[0], k)
        if self.min_projection > 0.0:
            usable = usable & (np.sum(np.abs(a) ** 2, axis=1) > self.min_projection)
        frozen: np.ndarray = np.zeros(e.shape[0], dtype=bool)
        if self.frozen_window is not None:
            frozen = usable & (e >= self.frozen_window[0]) & (e <= self.frozen_window[1])
        n_f = int(frozen.sum())
        if int(usable.sum()) < n_w:
            raise ValueError(f"only {int(usable.sum())} usable bands for {n_w} orbitals at k = {k.tolist()}")
        if n_f > n_w:
            raise ValueError(f"{n_f} frozen bands for {n_w} orbitals at k = {k.tolist()}")
        a[~usable] = 0.0
        if n_f == 0:
            x, sigma, yh = np.linalg.svd(a, full_matrices=False)
            tested = sigma
            t = x @ yh
        else:
            q = np.zeros((e.shape[0], n_w), dtype=np.complex128)
            q[np.flatnonzero(frozen), np.arange(n_f)] = 1.0
            tested = np.ones(1)
            if n_f < n_w:
                rest = a.copy()
                rest[frozen] = 0.0
                x, sigma, _ = np.linalg.svd(rest, full_matrices=False)
                q[:, n_f:] = x[:, : n_w - n_f]
                tested = sigma[: n_w - n_f]
            x2, sigma2, yh2 = np.linalg.svd(q.conj().T @ a)
            tested = np.concatenate([tested, sigma2])
            t = q @ (x2 @ yh2)
        if tested.min() < self.min_singular_value:
            raise ValueError(
                f"the trial orbitals do not span the subspace at k = {k.tolist()} "
                f"(smallest singular value {tested.min():.2e})"
            )
        return t, np.asarray(tested)

    def states(self, k_frac: Any, energies: Any, coefficients: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""Disentangled band structure at one k-point.

        Theory:
            The outer bands are rotated to the eigenstates of :math:`T^\dagger \varepsilon T` (model states) and
            of the Hamiltonian in the orthogonal complement (remaining states); the coupling between the two
            blocks is dropped.

        Algorithm:
            The complement is taken from the full singular value decomposition of :math:`T`; two Hermitian
            diagonalisations.

        Parameters:
            k_frac: Fractional wavevector.
            energies: Band energies ``(n_bands,)``, Hartree.
            coefficients: Eigenvectors ``(n_orb, n_bands)``.

        Returns:
            Energies ``(n_bands,)`` and coefficients ``(n_orb, n_bands)`` with the outer bands replaced. The model
            states are at the positions ``model_bands``, the remaining states at the other outer positions, each
            group in ascending order of energy. This is the signature of ``StaticResponse(state_transform=...)``.

        Invariants:
            The coefficients are a unitary rotation of the input within the outer bands. For as many outer bands
            as orbitals the energies are unchanged.

        SIESTA Mapping:
            None.
        """
        outer = list(self.outer_bands)
        e_all = np.array(energies, dtype=np.float64)
        c_all = np.array(coefficients, dtype=np.complex128)
        e = e_all[outer]
        t, _ = self.subspace(k_frac, e_all, c_all)
        n_w = self.n_orbitals
        h_model = (t.conj().T * e[None, :]) @ t
        w_model, v_model = np.linalg.eigh(0.5 * (h_model + h_model.conj().T))
        block = np.empty((len(outer), len(outer)), dtype=np.complex128)
        block[:, :n_w] = t @ v_model
        e_new = np.empty(len(outer))
        e_new[:n_w] = w_model
        if len(outer) > n_w:
            u_full, _, _ = np.linalg.svd(t, full_matrices=True)
            comp = u_full[:, n_w:]
            h_rest = (comp.conj().T * e[None, :]) @ comp
            w_rest, v_rest = np.linalg.eigh(0.5 * (h_rest + h_rest.conj().T))
            block[:, n_w:] = comp @ v_rest
            e_new[n_w:] = w_rest
        e_all[outer] = e_new
        c_all[:, outer] = c_all[:, outer] @ block
        return e_all, c_all

    def probabilities(self, k_frac: Any, energies: Any, coefficients: Any) -> np.ndarray:
        r"""Probability of every band to belong to the correlated part of the target space.

        Theory:
            :math:`p_n(\mathbf{k}) = \sum_{j \in \mathrm{correlated}} |T_{nj}(\mathbf{k})|^2` for the outer bands
            and zero for the others.

        Algorithm:
            ``subspace`` and a sum of squares.

        Parameters:
            k_frac: Fractional wavevector.
            energies: Kohn-Sham band energies ``(n_bands,)``, Hartree.
            coefficients: Kohn-Sham eigenvectors ``(n_orb, n_bands)``.

        Returns:
            Real array ``(n_bands,)``. This is the signature of ``exclude_probability`` in
            ``StaticResponse.polarisation``; it is meant for a response without ``state_transform``.

        Invariants:
            Between 0 and 1; the sum over the bands is the number of correlated orbitals.

        SIESTA Mapping:
            None.
        """
        t, _ = self.subspace(k_frac, energies, coefficients)
        p = np.zeros(np.asarray(energies).shape[0])
        p[list(self.outer_bands)] = np.sum(np.abs(t[:, list(self.correlated)]) ** 2, axis=1)
        return p

    def target_space(self, k_divisions: tuple[int, int, int], energies: Any, coefficients: Any) -> TargetSpace:
        r"""The target space on a uniform k-mesh.

        Theory:
            The rotated states :math:`\tilde\psi_{j\mathbf{k}} = \sum_n \psi_{n\mathbf{k}} T_{nj}(\mathbf{k})` and
            the Hamiltonian :math:`T^\dagger \varepsilon T` of the model, as for separated bands but with a
            rectangular :math:`T`.

        Algorithm:
            ``subspace`` at every k-point.

        Parameters:
            k_divisions: Divisions of the Gamma-centred k-mesh.
            energies: Kohn-Sham band energies on the mesh ``(n_k, n_bands)``, Hartree, in the order of
                ``uniform_kmesh``.
            coefficients: Kohn-Sham eigenvectors ``(n_k, n_orb, n_bands)``.

        Returns:
            A ``TargetSpace`` whose ``bands`` are the outer bands. With frozen bands ``singular_values`` holds the
            smallest tested singular value of each k-point.

        Invariants:
            The model bands lie inside the range of the outer bands; frozen bands are reproduced exactly.

        SIESTA Mapping:
            None.
        """
        kpoints = uniform_kmesh(k_divisions)
        e_all = np.asarray(energies, dtype=np.float64)
        c_all = np.asarray(coefficients)
        outer = list(self.outer_bands)
        n_k, n_w = kpoints.shape[0], self.n_orbitals
        rotation = np.empty((n_k, len(outer), n_w), dtype=np.complex128)
        rotated = np.empty((n_k, c_all.shape[1], n_w), dtype=np.complex128)
        singular = np.empty((n_k, n_w))
        for ik, k in enumerate(kpoints):
            t, tested = self.subspace(k, e_all[ik], c_all[ik])
            rotation[ik] = t
            rotated[ik] = c_all[ik][:, outer] @ t
            singular[ik] = tested if tested.size == n_w else np.full(n_w, tested.min())
        return TargetSpace(
            cell=self.cell,
            k_divisions=(int(k_divisions[0]), int(k_divisions[1]), int(k_divisions[2])),
            kpoints=kpoints,
            bands=self.outer_bands,
            energies=e_all[:, outer],
            rotation=rotation,
            coefficients=rotated,
            singular_values=singular,
            centres_guess=self.centres_guess,
        )
