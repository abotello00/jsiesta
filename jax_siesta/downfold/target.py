r"""Target space of a down-folded model: projected localised orbitals and their hopping integrals.

Theory:
    For a set of :math:`N_w` bands that is separated from all other bands (the target space) and :math:`N_w` trial
    orbitals :math:`g_j`, linear combinations of basis orbitals, the projections and their symmetric
    orthonormalisation are

    .. math::

        A_{nj}(\mathbf{k}) = \langle \psi_{n\mathbf{k}} | g_{j\mathbf{k}} \rangle = \big[C(\mathbf{k})^\dagger S(\mathbf{k})\, g(\mathbf{k})\big]_{nj}, \qquad T(\mathbf{k}) = A (A^\dagger A)^{-1/2},

    with :math:`g_{j\mathbf{k}}` the Bloch sum of the trial orbital. The rotated states
    :math:`\tilde\psi_{j\mathbf{k}} = \sum_n \psi_{n\mathbf{k}} T_{nj}(\mathbf{k})` are smooth in :math:`\mathbf{k}`
    and define the localised orbitals and the one-body part of the model,

    .. math::

        w_{j\mathbf{R}}(\mathbf{r}) = \frac{1}{N_k} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}}\, \tilde\psi_{j\mathbf{k}}(\mathbf{r}), \qquad t_{ij}(\mathbf{R}) = \langle w_{i\mathbf{0}} | H | w_{j\mathbf{R}} \rangle = \frac{1}{N_k} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}} \big[T^\dagger \varepsilon\, T\big]_{ij}(\mathbf{k}) .

    These are the projected Wannier functions used as the starting point of Wannier90 and as projectors in
    DFT+DMFT. They are not maximally localised.

Algorithm:
    One singular value decomposition of :math:`A(\mathbf{k})` per k-point (:math:`T = X Y^\dagger` for
    :math:`A = X \sigma Y^\dagger`); Fourier sums over the uniform mesh for :math:`t(\mathbf{R})`; the localised
    orbitals on the real-space mesh of the supercell of the k-mesh by one inverse Fourier transform over
    :math:`\mathbf{k}` of the rotated Bloch states.

Invariants:
    - :math:`T(\mathbf{k})` is unitary, and does not depend on the phases of the eigenvectors nor on the basis
      inside a degenerate subspace of the target bands (it depends only on the projector on the target space).
    - :math:`\sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}} t(\mathbf{R})` has the target bands as eigenvalues at
      every k-point of the mesh.
    - :math:`t(-\mathbf{R}) = t(\mathbf{R})^\dagger`; with real trial orbitals and time-reversal symmetry
      :math:`t(\mathbf{R})` is real.

SIESTA Mapping:
    None in SIESTA itself. The ``Siesta2Wannier90`` interface writes the same projections (``.amn``) for
    Wannier90.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from jax_siesta.core.types import BasisData, Structure
from jax_siesta.downfold.planewaves import PlaneWaveMatrices, uniform_kmesh

__all__ = ["TargetSpace", "bands_in_window", "orbital_index", "project_target_space", "wigner_seitz_vectors"]

TrialTerm = tuple[int, tuple[int, int, int], float]


def orbital_index(basis: BasisData, atom: int, l: int, m: int, zeta: int = 1, shell_occurrence: int = 0) -> int:  # noqa: E741
    r"""Index of the basis orbital of an atom with given angular momentum and zeta.

    Theory:
        The basis orbitals are real spherical harmonics times radial functions; ``m`` follows the SIESTA
        convention (for :math:`l = 1`: -1, 0, 1 are y, z, x; for :math:`l = 2`: -2 to 2 are xy, yz,
        :math:`3z^2 - r^2`, xz, :math:`x^2 - y^2`).

    Algorithm:
        Search of the orbital tables. Shells of the same ``l`` on one atom (for example a semicore and a valence
        shell) are told apart by ``shell_occurrence``, counted in the order of the basis.

    Parameters:
        basis: Orbital basis.
        atom: Atom index (0-based).
        l: Angular momentum.
        m: Magnetic index of the real harmonic, between ``-l`` and ``l``.
        zeta: Radial function within the shell, 1-based.
        shell_occurrence: Which shell of this ``l`` on the atom, 0-based.

    Returns:
        The orbital index.

    Invariants:
        Raises ``ValueError`` when there is no such orbital.

    SIESTA Mapping:
        The orbital labels of ``ORB_INDX``.
    """
    orb_atom, orb_l, orb_m = np.asarray(basis.orb_atom), np.asarray(basis.orb_l), np.asarray(basis.orb_m)
    orb_shell, orb_iz = np.asarray(basis.orb_shell), np.asarray(basis.orb_iz)
    on_atom = np.flatnonzero((orb_atom == atom) & (orb_l == l))
    shells = list(dict.fromkeys(orb_shell[on_atom].tolist()))
    if shell_occurrence >= len(shells):
        raise ValueError(f"atom {atom} has no shell number {shell_occurrence} with l = {l}")
    in_shell = on_atom[(orb_shell[on_atom] == shells[shell_occurrence]) & (orb_m[on_atom] == m)]
    zetas = np.sort(np.unique(orb_iz[in_shell]))
    if zeta < 1 or zeta > len(zetas):
        raise ValueError(f"atom {atom}, l = {l}, m = {m} has no zeta {zeta}")
    found = in_shell[orb_iz[in_shell] == zetas[zeta - 1]]
    return int(found[0])


def bands_in_window(energies: Any, e_min: float, e_max: float) -> tuple[int, ...]:
    r"""Band indices inside an energy window, when the same bands are inside at every k-point.

    Theory:
        A target space of separated bands is a fixed set of band indices; an energy window defines one only when
        no other band enters the window anywhere in the Brillouin zone.

    Algorithm:
        The set of indices with :math:`e_{\min} < \varepsilon_{n\mathbf{k}} < e_{\max}` is computed per k-point
        and compared.

    Parameters:
        energies: Band energies ``(n_k, n_bands)``.
        e_min: Lower edge of the window, in the units of ``energies``.
        e_max: Upper edge of the window.

    Returns:
        The band indices, ascending.

    Invariants:
        Raises ``ValueError`` when the bands in the window change with the k-point (entangled bands).

    SIESTA Mapping:
        None.
    """
    e = np.asarray(energies)
    inside = (e > e_min) & (e < e_max)
    if not np.all(inside == inside[0][None, :]):
        raise ValueError("the bands inside the window change with the k-point: the target bands are entangled")
    return tuple(int(i) for i in np.flatnonzero(inside[0]))


def wigner_seitz_vectors(cell: Any, divisions: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    r"""Lattice vectors of the Wigner-Seitz cell of the supercell of a k-mesh, with their degeneracies.

    Theory:
        A uniform mesh of :math:`N_1 N_2 N_3` k-points resolves lattice vectors modulo the supercell
        :math:`(N_1\mathbf{a}_1, N_2\mathbf{a}_2, N_3\mathbf{a}_3)`. The shortest representative of each is the one
        inside the Wigner-Seitz cell of the supercell lattice; a vector on its surface has several equivalent
        representatives, each kept with weight one over their number.

    Algorithm:
        For each candidate :math:`\mathbf{R}` with components up to :math:`\pm N_i` the distances of
        :math:`\mathbf{R} + \mathbf{L}` for the 125 nearest supercell vectors :math:`\mathbf{L}` are compared.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        divisions: Divisions of the k-mesh.

    Returns:
        ``(r_int, degeneracy)``: integer lattice vectors ``(n_r, 3)`` and the number of equivalent
        representatives of each ``(n_r,)``.

    Invariants:
        ``sum(1 / degeneracy)`` is the number of k-points; the set is symmetric under inversion.

    SIESTA Mapping:
        None. The same construction as the ``hr.dat`` file of Wannier90.
    """
    a = np.asarray(cell, dtype=np.float64)
    n = np.asarray(divisions, dtype=np.int64)
    ranges = [np.arange(-int(d), int(d) + 1) for d in n]
    cand = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    span = np.arange(-2, 3)
    sup = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3) * n[None, :]
    dist = np.linalg.norm((cand[:, None, :] + sup[None, :, :]) @ a.T, axis=2)  # (n_cand, 125)
    own = np.linalg.norm(cand @ a.T, axis=1)
    shortest = dist.min(axis=1)
    tol = 1e-7 * max(float(np.linalg.norm(a, axis=0).max()), 1.0)
    keep = own <= shortest + tol
    degeneracy = np.sum(dist[keep] <= shortest[keep, None] + tol, axis=1)
    return cand[keep], degeneracy.astype(np.int64)


@dataclass(frozen=True)
class TargetSpace:
    r"""Target bands rotated to the gauge of the projected localised orbitals.

    Theory:
        See the module docstring: ``rotation`` is :math:`T(\mathbf{k})`, ``coefficients`` are the rotated Bloch
        states :math:`C(\mathbf{k}) T(\mathbf{k})` in the orbital basis, and the Hamiltonian in this gauge is
        :math:`T^\dagger \varepsilon T`.

    Algorithm:
        Built by ``project_target_space``; the methods are Fourier sums over the k-mesh.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        k_divisions: Divisions of the Gamma-centred k-mesh.
        kpoints: Fractional k-points ``(n_k, 3)`` in the order of ``uniform_kmesh``.
        bands: Indices of the bands that carry the target space (the target bands, or the outer bands of a
            disentangled space).
        energies: Energies of these bands ``(n_k, n_b)``, Hartree.
        rotation: :math:`T(\mathbf{k})`, ``(n_k, n_b, n_w)`` (band index first); square for separated bands.
        coefficients: Rotated states in the orbital basis ``(n_k, n_orb, n_w)``.
        singular_values: Singular values of the projections ``(n_k, n_w)``.
        centres_guess: Centres of the trial orbitals ``(n_w, 3)``, Bohr.

    Invariants:
        ``rotation`` has orthonormal columns at every k-point (it is unitary for separated bands).

    SIESTA Mapping:
        None.
    """

    cell: np.ndarray
    k_divisions: tuple[int, int, int]
    kpoints: np.ndarray
    bands: tuple[int, ...]
    energies: np.ndarray
    rotation: np.ndarray
    coefficients: np.ndarray
    singular_values: np.ndarray
    centres_guess: np.ndarray

    @property
    def n_orbitals(self) -> int:
        """Number of localised orbitals per cell."""
        return int(self.rotation.shape[2])

    def select(self, orbitals: Sequence[int]) -> TargetSpace:
        r"""The same target space restricted to some of its localised orbitals.

        Theory:
            The columns of :math:`T(\mathbf{k})` of the chosen orbitals. The orbitals themselves are unchanged, so
            their interaction integrals are those of the full set; the Hamiltonian of the restricted set is the
            corresponding block of :math:`T^\dagger \varepsilon T`.

        Algorithm:
            Slices of the stored arrays.

        Parameters:
            orbitals: Indices of the orbitals to keep, in the order wanted.

        Returns:
            A ``TargetSpace`` with a rectangular ``rotation``.

        Invariants:
            ``orbitals_on_mesh`` of the result equals that of the corresponding orbital of the full set.

        SIESTA Mapping:
            None.
        """
        keep = [int(j) for j in orbitals]
        return TargetSpace(
            cell=self.cell,
            k_divisions=self.k_divisions,
            kpoints=self.kpoints,
            bands=self.bands,
            energies=self.energies,
            rotation=self.rotation[:, :, keep],
            coefficients=self.coefficients[:, :, keep],
            singular_values=self.singular_values,
            centres_guess=self.centres_guess[keep],
        )

    def hamiltonian_k(self) -> np.ndarray:
        r"""Hamiltonian in the gauge of the localised orbitals on the k-mesh.

        Theory:
            :math:`H^w(\mathbf{k}) = T(\mathbf{k})^\dagger\, \varepsilon(\mathbf{k})\, T(\mathbf{k})`.

        Algorithm:
            One matrix product per k-point.

        Returns:
            Complex array ``(n_k, n_w, n_w)``, Hartree.

        Invariants:
            Hermitian; its eigenvalues are the target bands.

        SIESTA Mapping:
            None.
        """
        t = self.rotation
        return np.einsum("kni,kn,knj->kij", t.conj(), self.energies, t)

    def hopping(self, r_int: Any | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Hopping integrals :math:`t_{ij}(\mathbf{R}) = \langle w_{i\mathbf{0}} | H | w_{j\mathbf{R}} \rangle`.

        Theory:
            :math:`t(\mathbf{R}) = N_k^{-1} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}} H^w(\mathbf{k})`. The
            on-site energies are the diagonal of :math:`t(\mathbf{0})`.

        Algorithm:
            Direct Fourier sum for the requested lattice vectors (default: the Wigner-Seitz set of the supercell
            of the k-mesh).

        Parameters:
            r_int: Integer lattice vectors ``(n_r, 3)``; ``None`` for ``wigner_seitz_vectors``.

        Returns:
            ``(r_int, degeneracy, t)`` with ``t`` of shape ``(n_r, n_w, n_w)`` in Hartree. The degeneracies are
            those of the Wigner-Seitz set (ones for a user list); a sum over lattice vectors uses
            ``t / degeneracy``.

        Invariants:
            ``t(-R)`` is the Hermitian conjugate of ``t(R)``.

        SIESTA Mapping:
            None. The content of the ``hr.dat`` file of Wannier90.
        """
        if r_int is None:
            r, degeneracy = wigner_seitz_vectors(self.cell, self.k_divisions)
        else:
            r = np.atleast_2d(np.asarray(r_int, dtype=np.int64))
            degeneracy = np.ones(r.shape[0], dtype=np.int64)
        phase = np.exp(-2j * np.pi * (r @ self.kpoints.T))  # (n_r, n_k)
        t = np.einsum("rk,kij->rij", phase, self.hamiltonian_k()) / self.kpoints.shape[0]
        return r, degeneracy, t

    def interpolate(self, kpoints_frac: Any) -> np.ndarray:
        r"""Bands of the model at arbitrary k-points.

        Theory:
            :math:`H(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}}\, t(\mathbf{R}) / d(\mathbf{R})`
            over the Wigner-Seitz set with degeneracies :math:`d`. At the points of the mesh this is exact;
            between them it is an interpolation whose error is set by the decay of :math:`t(\mathbf{R})`.

        Algorithm:
            Fourier sum and one Hermitian diagonalisation per k-point.

        Parameters:
            kpoints_frac: Fractional k-points ``(n, 3)``.

        Returns:
            Eigenvalues ``(n, n_w)`` in Hartree, ascending.

        Invariants:
            At the k-points of the mesh the eigenvalues are the target bands.

        SIESTA Mapping:
            None.
        """
        k = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
        r, degeneracy, t = self.hopping()
        phase = np.exp(2j * np.pi * (k @ r.T)) / degeneracy[None, :]
        h = np.einsum("kr,rij->kij", phase, t)
        return np.linalg.eigvalsh(0.5 * (h + np.swapaxes(h.conj(), 1, 2)))

    def occupations(self, band_occupations: Any, spin_degeneracy: float = 2.0) -> np.ndarray:
        r"""Occupation matrix of the localised orbitals of one cell.

        Theory:
            :math:`n_{ij} = \frac{g_s}{N_k} \sum_{\mathbf{k}} \big[T^\dagger f\, T\big]_{ij}` with the occupations
            :math:`f` of the target bands (per spin, between 0 and 1) and the spin degeneracy :math:`g_s`.

        Algorithm:
            One matrix product per k-point.

        Parameters:
            band_occupations: Occupations of all bands ``(n_k, n_bands)`` or of the target bands ``(n_k, n_w)``.
            spin_degeneracy: 2 for a spin-unpolarised calculation.

        Returns:
            Hermitian matrix ``(n_w, n_w)``; its trace is the number of electrons in the target bands per cell.

        Invariants:
            The eigenvalues lie between 0 and ``spin_degeneracy``.

        SIESTA Mapping:
            None.
        """
        f = np.asarray(band_occupations, dtype=np.float64)
        if f.shape[1] != len(self.bands):
            f = f[:, list(self.bands)]
        t = self.rotation
        return np.asarray(spin_degeneracy * np.einsum("kni,kn,knj->ij", t.conj(), f, t) / self.kpoints.shape[0])

    def orbitals_on_mesh(self, planewaves: PlaneWaveMatrices, orbital: int) -> np.ndarray:
        r"""One localised orbital on the real-space mesh of the supercell of the k-mesh.

        Theory:
            With :math:`\tilde\psi_{j\mathbf{k}}(\mathbf{r}+\mathbf{T}) = e^{i\mathbf{k}\cdot\mathbf{T}}
            \tilde\psi_{j\mathbf{k}}(\mathbf{r})`, the orbital of the home cell is
            :math:`w_{j\mathbf{0}}(\mathbf{r}_p+\mathbf{T}) = N_k^{-1} \sum_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{T}}
            \tilde\psi_{j\mathbf{k}}(\mathbf{r}_p)` for the mesh points :math:`\mathbf{r}_p` of the unit cell and
            the lattice vectors :math:`\mathbf{T}` of the supercell. It is periodic in the supercell.

        Algorithm:
            The rotated Bloch states on the mesh of the unit cell, then an inverse discrete Fourier transform over
            the three indices of the k-mesh.

        Parameters:
            planewaves: Mesh kernels of the structure.
            orbital: Index of the localised orbital.

        Returns:
            Complex array ``(N1, N2, N3, n_grid)``: lattice vector indices (0 to ``N_i - 1``, to be read modulo
            ``N_i``) and mesh point of the unit cell.

        Invariants:
            The sum of ``abs(w)**2`` times the volume per mesh point is one up to the mesh error of the overlap.

        SIESTA Mapping:
            None.
        """
        psi = np.stack([
            planewaves.states_on_mesh(k, self.coefficients[ik][:, orbital : orbital + 1])[0]
            for ik, k in enumerate(self.kpoints)
        ])  # fmt: skip
        return np.asarray(np.fft.ifftn(psi.reshape(*self.k_divisions, -1), axes=(0, 1, 2)))

    def centres_and_spreads(self, planewaves: PlaneWaveMatrices) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Centres and quadratic spreads of the localised orbitals, by integration on the mesh.

        Theory:
            :math:`\bar{\mathbf{r}}_j = \langle w_j | \mathbf{r} | w_j \rangle` and
            :math:`\Omega_j = \langle w_j | r^2 | w_j \rangle - \bar{r}_j^2`, with the position measured from the
            centre of the trial orbital by the minimum image in the supercell of the k-mesh. The orbital is
            periodic in that supercell, so the spread is meaningful when the orbital has decayed inside it; the
            value grows with the k-mesh when it has not.

        Algorithm:
            ``orbitals_on_mesh`` for one orbital at a time and sums over the mesh points of the supercell.

        Parameters:
            planewaves: Mesh kernels of the structure.

        Returns:
            ``(centres, spreads, norms)``: Cartesian centres ``(n_w, 3)`` in Bohr, spreads ``(n_w,)`` in
            Bohr^2, and the mesh norms ``(n_w,)`` (one up to the mesh error; the moments are divided by them).

        Invariants:
            Translating the trial centre by a supercell vector does not change the spread.

        SIESTA Mapping:
            None. Wannier90 reports the same two quantities.
        """
        n = np.asarray(self.k_divisions)
        t_idx = np.stack(np.meshgrid(*[np.arange(d) for d in n], indexing="ij"), axis=-1).reshape(-1, 3)
        frac = (t_idx[:, None, :] + planewaves._point_frac[None, :, :]) / n[None, None, :]  # supercell fractions
        supercell = self.cell * n[None, :]
        span = np.arange(-1, 2)
        images = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3) @ supercell.T
        images = images[np.abs(images).sum(axis=1) > 0]
        centres, spreads, norms = [], [], []
        for j in range(self.n_orbitals):
            density = np.abs(self.orbitals_on_mesh(planewaves, j).reshape(t_idx.shape[0], -1)) ** 2 * planewaves.dvol
            guess = np.linalg.solve(supercell, self.centres_guess[j])
            delta = frac - guess[None, None, :]
            delta -= np.round(delta)
            rel = delta @ supercell.T
            # the nearest image in Cartesian distance (the rounding above is exact only for orthogonal cells)
            best = np.einsum("tpc,tpc->tp", rel, rel)
            for image in images:
                trial_rel = rel + image[None, None, :]
                dist = np.einsum("tpc,tpc->tp", trial_rel, trial_rel)
                closer = dist < best
                rel[closer] = trial_rel[closer]
                best = np.minimum(best, dist)
            norm = float(density.sum())
            mean = np.einsum("tp,tpc->c", density, rel) / norm
            second = float(np.einsum("tp,tpc,tpc->", density, rel, rel)) / norm
            centres.append(self.centres_guess[j] + mean)
            spreads.append(second - float(mean @ mean))
            norms.append(norm)
        return np.array(centres), np.array(spreads), np.array(norms)


def _trial_terms(trial: Sequence[int | Sequence[TrialTerm]]) -> list[list[TrialTerm]]:
    """Trial orbitals as lists of ``(orbital, lattice shift, coefficient)`` terms."""
    return [
        [(int(entry), (0, 0, 0), 1.0)] if isinstance(entry, (int, np.integer)) else [(int(o), (int(s[0]), int(s[1]), int(s[2])), float(c)) for o, s, c in entry]
        for entry in trial
    ]  # fmt: skip


def _trial_centres(terms: list[list[TrialTerm]], cell: np.ndarray, positions: np.ndarray, orb_atom: np.ndarray) -> np.ndarray:
    """Centres of the trial orbitals ``(n_w, 3)`` in Bohr, weighted with the squared coefficients."""
    centres = np.zeros((len(terms), 3))
    for j, orbital_terms in enumerate(terms):
        weights = np.array([c * c for _, _, c in orbital_terms])
        where = np.array([positions[orb_atom[o]] + cell @ np.asarray(s, dtype=np.float64) for o, s, _ in orbital_terms])
        centres[j] = weights @ where / weights.sum()
    return centres


def _trial_bloch(terms: list[list[TrialTerm]], n_orb: int, k: np.ndarray) -> np.ndarray:
    """Bloch sums of the trial orbitals in the orbital basis ``(n_orb, n_w)`` at the fractional wavevector ``k``."""
    g = np.zeros((n_orb, len(terms)), dtype=np.complex128)
    for j, orbital_terms in enumerate(terms):
        for o, s, c in orbital_terms:
            g[o, j] += c * np.exp(-2j * np.pi * float(k @ np.asarray(s, dtype=np.float64)))
    return g


def project_target_space(
    structure: Structure,
    basis: BasisData,
    planewaves: PlaneWaveMatrices,
    overlap: Any,
    k_divisions: tuple[int, int, int],
    energies: Any,
    coefficients: Any,
    bands: Sequence[int],
    trial: Sequence[int | Sequence[TrialTerm]],
    min_singular_value: float = 1e-3,
) -> TargetSpace:
    r"""Rotate a set of separated bands to the gauge of projected localised orbitals.

    Theory:
        See the module docstring. A trial orbital is :math:`g_j(\mathbf{r}) = \sum_t c_t\,
        \phi_{\nu_t}(\mathbf{r} - \boldsymbol\tau_{\nu_t} - \mathbf{T}_t)`; in the Bloch convention of the code
        (phase of the lattice vector only) its Bloch sum has the coefficients
        :math:`g_{\nu j}(\mathbf{k}) = \sum_t c_t\, e^{-i\mathbf{k}\cdot\mathbf{T}_t}\, \delta_{\nu\nu_t}`.

    Algorithm:
        Per k-point the overlap :math:`S(\mathbf{k})` is assembled from the sparse overlap, the projections
        :math:`A = C^\dagger S g` are decomposed, and :math:`T = X Y^\dagger`.

    Parameters:
        structure: Atomic structure.
        basis: Orbital basis.
        planewaves: Mesh kernels of the structure (used here for the Bloch sum of the overlap).
        overlap: Overlap on the sparse pattern ``(n_edges,)``.
        k_divisions: Divisions of the Gamma-centred k-mesh.
        energies: Band energies on the mesh ``(n_k, n_bands)``, Hartree, k-points in the order of ``uniform_kmesh``.
        coefficients: Eigenvectors ``(n_k, n_orb, n_bands)``.
        bands: Indices of the target bands (the same at every k-point).
        trial: One entry per localised orbital, either a basis orbital index or a list of terms
            ``(orbital index, lattice shift, coefficient)``.
        min_singular_value: Smallest accepted singular value of the projections.

    Returns:
        The ``TargetSpace``.

    Invariants:
        Raises ``ValueError`` when the numbers of bands and trial orbitals differ, or when a singular value falls
        below ``min_singular_value`` (the trial orbitals do not span the target bands at that k-point).

    SIESTA Mapping:
        None.
    """
    band_list = tuple(int(b) for b in bands)
    terms = _trial_terms(trial)
    if len(terms) != len(band_list):
        raise ValueError(f"{len(band_list)} target bands need as many trial orbitals, not {len(terms)}")
    cell = np.asarray(structure.cell, dtype=np.float64)
    positions = np.asarray(structure.positions, dtype=np.float64)
    orb_atom = np.asarray(basis.orb_atom)
    kpoints = uniform_kmesh(k_divisions)
    e_all = np.asarray(energies, dtype=np.float64)
    c_all = np.asarray(coefficients)
    s_sparse = np.asarray(overlap, dtype=np.float64).reshape(1, -1)
    n_orb, n_w = c_all.shape[1], len(band_list)

    centres = _trial_centres(terms, cell, positions, orb_atom)

    rotation = np.empty((kpoints.shape[0], n_w, n_w), dtype=np.complex128)
    rotated = np.empty((kpoints.shape[0], n_orb, n_w), dtype=np.complex128)
    singular = np.empty((kpoints.shape[0], n_w))
    for ik, k in enumerate(kpoints):
        g = _trial_bloch(terms, n_orb, k)
        s_k = np.asarray(planewaves.bloch(s_sparse, k))[0]
        c_t = c_all[ik][:, list(band_list)]
        x, sigma, yh = np.linalg.svd(c_t.conj().T @ s_k @ g)
        if sigma.min() < min_singular_value:
            raise ValueError(
                f"the trial orbitals do not span the target bands at k = {k.tolist()} "
                f"(smallest singular value of the projections {sigma.min():.2e})"
            )
        rotation[ik] = x @ yh
        rotated[ik] = c_t @ rotation[ik]
        singular[ik] = sigma
    return TargetSpace(
        cell=cell,
        k_divisions=(int(k_divisions[0]), int(k_divisions[1]), int(k_divisions[2])),
        kpoints=kpoints,
        bands=band_list,
        energies=e_all[:, list(band_list)],
        rotation=rotation,
        coefficients=rotated,
        singular_values=singular,
        centres_guess=centres,
    )
