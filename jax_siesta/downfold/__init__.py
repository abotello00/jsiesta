r"""Down-folding to an effective Hamiltonian of a subset of bands (constrained RPA).

Theory:
    The target is a lattice model :math:`H = \sum t_{ij}(\mathbf{R}) c^\dagger_{i0} c_{j\mathbf{R}} + \frac{1}{2}\sum
    U_{ijkl}(\mathbf{R}) c^\dagger c^\dagger c c` for a chosen set of bands, with the interaction screened by all
    transitions outside that set (constrained random phase approximation). Plan, stages and references:
    ``docs/design/RPA_DOWNFOLDING_PLAN.md``.

Algorithm:
    ``planewaves`` gives the plane-wave matrix elements between Bloch states, ``polarisation`` the static
    polarisation and the RPA dielectric matrix, ``target`` the localised orbitals and hopping integrals of
    separated bands, ``entangled`` the same for bands that cross others, ``interaction`` the bare and
    screened Coulomb integrals, and ``model`` the driver, the container of the result and its files, and ``charge`` the density correction for a
    charge self-consistent cycle with a many-body solver.

Invariants:
    Nothing here changes the self-consistent calculation; every function is a post-processing step on a converged
    Hamiltonian.

SIESTA Mapping:
    None in SIESTA.
"""

from jax_siesta.downfold.charge import CorrelatedSubspace, correlated_subspace, read_occupation_change, sparse_from_bloch
from jax_siesta.downfold.entangled import Disentanglement
from jax_siesta.downfold.polarisation import (
    StaticResponse,
    coulomb_kernel,
    inverse_dielectric_matrix,
    symmetrised_dielectric_matrix,
)
from jax_siesta.downfold.interaction import (
    PairDensities,
    ScreeningMatrix,
    coulomb_integrals,
    kanamori_parameters,
    map_screening_matrix,
    pair_densities,
    reduce_wavevectors,
    screening_matrix,
    singular_term_weight,
)
from jax_siesta.downfold.model import DownfoldedModel, downfold_model, read_downfolded_model, read_hr
from jax_siesta.downfold.planewaves import (
    PlaneWaveMatrices,
    pair_matrix_elements,
    pair_matrix_elements_from_mesh,
    plane_wave_vectors,
    uniform_kmesh,
)
from jax_siesta.downfold.target import (
    TargetSpace,
    bands_in_window,
    orbital_index,
    project_target_space,
    wigner_seitz_vectors,
)

__all__ = [
    "CorrelatedSubspace",
    "Disentanglement",
    "DownfoldedModel",
    "PairDensities",
    "PlaneWaveMatrices",
    "ScreeningMatrix",
    "StaticResponse",
    "TargetSpace",
    "bands_in_window",
    "coulomb_integrals",
    "correlated_subspace",
    "coulomb_kernel",
    "downfold_model",
    "inverse_dielectric_matrix",
    "kanamori_parameters",
    "map_screening_matrix",
    "orbital_index",
    "pair_densities",
    "pair_matrix_elements",
    "pair_matrix_elements_from_mesh",
    "plane_wave_vectors",
    "project_target_space",
    "read_downfolded_model",
    "read_hr",
    "read_occupation_change",
    "reduce_wavevectors",
    "screening_matrix",
    "singular_term_weight",
    "sparse_from_bloch",
    "symmetrised_dielectric_matrix",
    "uniform_kmesh",
    "wigner_seitz_vectors",
]
