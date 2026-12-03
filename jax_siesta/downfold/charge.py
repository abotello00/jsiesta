r"""Charge self-consistency with a many-body solver: the correlated subspace on the k-mesh and the density correction.

Theory:
    A many-body treatment of the down-folded model (dynamical mean-field theory) changes the occupations of the
    target bands. In the gauge of the localised orbitals the Kohn-Sham occupation matrix of one spin at a k-point
    is :math:`N^{KS}(\mathbf{k}) = T^\dagger(\mathbf{k}) f(\mathbf{k}) T(\mathbf{k})`; the solver returns another
    matrix :math:`N(\mathbf{k})` with the same number of electrons. The electron density of the crystal then
    changes by the density matrix

    .. math::

        \Delta D_{\mu,\nu\mathbf{R}} = \frac{g_s}{N_k} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}} \big[ A(\mathbf{k})\, \Delta N(\mathbf{k})\, A^\dagger(\mathbf{k}) \big]_{\mu\nu}, \qquad \Delta N = N - N^{KS}, \quad A = C\,T ,

    with the coefficients :math:`A` of the rotated Bloch states in the orbital basis. The Kohn-Sham potential is
    converged for the density of :math:`D^{KS} + \Delta D` (``Calculation.run(dm_correction=...)``), which gives
    new bands, a new model and a new :math:`\Delta N`; the fixed point of this cycle is the charge
    self-consistent solution.

Algorithm:
    ``correlated_subspace`` builds the target space of separated bands on a Gamma-centred mesh and keeps what the
    two sides of the cycle need. ``CorrelatedSubspace.write`` stores the model Hamiltonian and the Kohn-Sham
    occupations on the k-mesh for the solver; ``read_occupation_change`` reads its answer; and
    ``CorrelatedSubspace.density_matrix_correction`` turns it into a matrix on the sparsity pattern.

Invariants:
    The trace of :math:`\Delta D` with the overlap is :math:`g_s N_k^{-1}\sum_{\mathbf{k}} \mathrm{tr}\,\Delta N`:
    a solver that conserves the electrons of the subspace conserves the charge of the crystal.

SIESTA Mapping:
    None in SIESTA. The same density correction as in the charge self-consistent interfaces of other codes to
    dynamical mean-field solvers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jax_siesta.core.types import HARTREE_TO_EV, SparsePattern
from jax_siesta.downfold.planewaves import PlaneWaveMatrices
from jax_siesta.downfold.polarisation import StaticResponse
from jax_siesta.downfold.target import TargetSpace, project_target_space

__all__ = ["CorrelatedSubspace", "correlated_subspace", "read_occupation_change", "sparse_from_bloch"]


def sparse_from_bloch(matrices_k: Any, kpoints_frac: Any, pattern: SparsePattern) -> np.ndarray:
    r"""Matrix elements on the sparsity pattern from matrices on a uniform k-mesh.

    Theory:
        The inverse of the Bloch sum :math:`M(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}}
        M_{\mu,\nu\mathbf{R}}` on a mesh of :math:`N_k` points,
        :math:`M_{\mu,\nu\mathbf{R}} = N_k^{-1} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}} M_{\mu\nu}(\mathbf{k})`.
        For :math:`M(\mathbf{k}) = C f C^\dagger` it is the density matrix of one spin.

    Algorithm:
        One phase per edge and k-point.

    Parameters:
        matrices_k: ``(n_k, n_orb, n_orb)``.
        kpoints_frac: Fractional k-points ``(n_k, 3)``.
        pattern: Sparsity pattern.

    Returns:
        Complex array ``(n_edges,)``.

    Invariants:
        For Hermitian matrices on a mesh that contains ``-k`` with every ``k`` and has time-reversal symmetry the
        result is real.

    SIESTA Mapping:
        The k-sum of the density matrix in ``diagk``.
    """
    m = np.asarray(matrices_k)
    k = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
    shifts = np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)].astype(np.float64)
    src, dst = np.asarray(pattern.src_orb), np.asarray(pattern.dst_unit_orb)
    out = np.zeros(len(src), dtype=np.complex128)
    for ik in range(k.shape[0]):
        out += np.exp(-2j * np.pi * (shifts @ k[ik])) * m[ik][src, dst]
    return out / k.shape[0]


@dataclass(frozen=True)
class CorrelatedSubspace:
    r"""Target bands of a calculation on a k-mesh, for a cycle with a many-body solver.

    Theory:
        See the module docstring.

    Algorithm:
        Built by ``correlated_subspace``.

    Parameters:
        target: Target space (rotation and rotated coefficients on the k-mesh).
        pattern: Sparsity pattern of the calculation.
        occupations_k: Kohn-Sham occupation matrices of one spin in the gauge of the localised orbitals,
            ``(n_k, n_w, n_w)``.
        fermi_level_ha: Fermi level of the calculation, Hartree.
        temperature_ha: Electronic temperature of the calculation, Hartree.
        spin_degeneracy: Two for a calculation without spin polarisation.

    Invariants:
        ``occupations_k`` is Hermitian with eigenvalues between zero and one.

    SIESTA Mapping:
        None.
    """

    target: TargetSpace
    pattern: SparsePattern
    occupations_k: np.ndarray
    fermi_level_ha: float
    temperature_ha: float
    spin_degeneracy: float = 2.0

    @property
    def n_electrons(self) -> float:
        """Electrons of the subspace per cell (all spins) in the Kohn-Sham calculation."""
        return float(self.spin_degeneracy * np.einsum("kii->", self.occupations_k).real / self.occupations_k.shape[0])

    def density_matrix_correction(self, delta_n_k: Any) -> np.ndarray:
        r"""Change of the density matrix for a change of the occupations of the subspace.

        Theory:
            :math:`\Delta D = g_s N_k^{-1} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}} A\, \Delta N\, A^\dagger`
            (module docstring).

        Algorithm:
            ``sparse_from_bloch`` of the rotated matrices; the real part is taken.

        Parameters:
            delta_n_k: Change of the occupation matrix of one spin in the gauge of the localised orbitals,
                ``(n_k, n_w, n_w)``, on the k-points of ``target``.

        Returns:
            Real array ``(1, n_edges)`` for ``Calculation.run(dm_correction=...)``.

        Invariants:
            Raises ``ValueError`` when the imaginary part is not negligible, which means that the change does
            not have the time-reversal symmetry of the mesh.

        SIESTA Mapping:
            None.
        """
        dn = np.asarray(delta_n_k)
        a = self.target.coefficients
        if dn.shape != (a.shape[0], a.shape[2], a.shape[2]):
            raise ValueError(f"the occupation change must have the shape {(a.shape[0], a.shape[2], a.shape[2])}, not {dn.shape}")
        d_k = np.einsum("kmi,kij,knj->kmn", a, dn, a.conj())
        sparse = self.spin_degeneracy * sparse_from_bloch(d_k, self.target.kpoints, self.pattern)
        scale = max(float(np.abs(sparse.real).max()), 1e-300)
        if np.abs(sparse.imag).max() > 1e-6 * scale + 1e-12:
            raise ValueError("the density correction is not real: the occupation change breaks time-reversal symmetry")
        return np.asarray(sparse.real[None, :])

    def write(self, path: str | Path) -> None:
        """Write the subspace on the k-mesh for a many-body solver, in eV.

        Theory:
            The solver needs the one-body Hamiltonian of the model at every k-point, the Kohn-Sham occupations
            in the same gauge (to form the change), the number of electrons and the temperature.

        Algorithm:
            HDF5 through ``h5py`` in the layout of the TRIQS archive (complex arrays as real ones with a last
            axis of length two and the attribute ``__complex__``). Datasets ``kpoints`` (fractional),
            ``k_divisions``, ``h_k`` (eV), ``occupations_k`` (one spin), ``fermi_level`` (eV), ``temperature``
            (eV), ``n_electrons`` (all spins) and ``spin_degeneracy``.

        Parameters:
            path: File to write.

        Invariants:
            ``h_k`` at each k-point has the energies of the target bands as eigenvalues.

        SIESTA Mapping:
            None.
        """
        import h5py

        from jax_siesta.downfold.model import _put_complex

        with h5py.File(path, "w") as f:
            f.attrs["format"] = "jsiesta-correlated-subspace"
            f.attrs["energy_unit"] = "eV"
            f["kpoints"] = self.target.kpoints
            f["k_divisions"] = np.asarray(self.target.k_divisions, dtype=np.int64)
            _put_complex(f, "h_k", self.target.hamiltonian_k() * HARTREE_TO_EV)
            _put_complex(f, "occupations_k", self.occupations_k)
            f["fermi_level"] = self.fermi_level_ha * HARTREE_TO_EV
            f["temperature"] = self.temperature_ha * HARTREE_TO_EV
            f["n_electrons"] = self.n_electrons
            f["spin_degeneracy"] = self.spin_degeneracy


def correlated_subspace(
    results: Any, orbitals: Sequence[Any], bands: Sequence[int], k_divisions: tuple[int, int, int] | None = None
) -> CorrelatedSubspace:
    r"""Target space of separated bands on a k-mesh, with its Kohn-Sham occupations.

    Theory:
        See the module docstring. The bands must be separated from the others in band index, and all other
        bands must be full or empty, so that the electrons of the subspace are the only ones a solver moves.

    Algorithm:
        States on the mesh (``StaticResponse``), ``project_target_space``, and
        :math:`N^{KS} = T^\dagger f T`.

    Parameters:
        results: ``Results`` of a calculation without spin polarisation.
        orbitals: Trial orbitals as in ``downfold_model``.
        bands: Indices of the target bands, from zero.
        k_divisions: Divisions of the Gamma-centred mesh (default: the k-grid of the calculation, with which the
            density correction is consistent with the density matrix of the calculation).

    Returns:
        ``CorrelatedSubspace``.

    Invariants:
        Raises ``NotImplementedError`` for a spin-polarised or spinor calculation.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.downfold.model import _trial_orbitals

    if results.config.nspin != 1:
        raise NotImplementedError("the correlated subspace is implemented for calculations without spin polarisation")
    divisions = tuple(int(n) for n in (results.k_grid if k_divisions is None else k_divisions))
    structure, basis, pattern = results.structure, results.basis, results.pattern
    overlap = np.asarray(results.overlap)
    pw = PlaneWaveMatrices(structure, basis, pattern, results.mesh_shape)
    temperature = float(results.config.electronic_temp_ha)
    fermi = float(results.scf_state.fermi_level_ha)
    response = StaticResponse(
        structure, pw, pattern, np.asarray(results.scf_state.h_sparse)[0], overlap, divisions, fermi,  # type: ignore[arg-type]
        temperature_ha=temperature,
    )
    trial, _ = _trial_orbitals(basis, orbitals)
    chosen = tuple(int(b) for b in bands)
    target = project_target_space(structure, basis, pw, overlap, divisions, response.energies, response.coefficients, chosen, trial)  # type: ignore[arg-type]
    f = response.occupations[:, list(chosen)]
    t = target.rotation
    occupations_k = np.einsum("kni,kn,knj->kij", t.conj(), f, t)
    return CorrelatedSubspace(
        target=target, pattern=pattern, occupations_k=occupations_k, fermi_level_ha=fermi, temperature_ha=temperature
    )


def read_occupation_change(path: str | Path) -> np.ndarray:
    """Read the change of the occupation matrices written by a many-body solver.

    Theory:
        The answer of the solver to ``CorrelatedSubspace.write`` is the dataset ``delta_n_k``: the occupation
        matrix of one spin of the interacting model minus the Kohn-Sham one, at the same k-points and in the
        same gauge.

    Algorithm:
        ``h5py``; a complex dataset in the layout of the TRIQS archive or a native one.

    Parameters:
        path: HDF5 file with the dataset ``delta_n_k`` of shape ``(n_k, n_w, n_w)``.

    Returns:
        Complex array ``(n_k, n_w, n_w)``.

    Invariants:
        The array is returned as stored; ``density_matrix_correction`` checks its shape.

    SIESTA Mapping:
        None.
    """
    import h5py

    from jax_siesta.downfold.model import _get_complex

    with h5py.File(path, "r") as f:
        return np.asarray(_get_complex(f["delta_n_k"]), dtype=np.complex128)
