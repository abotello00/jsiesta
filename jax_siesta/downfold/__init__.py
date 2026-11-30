r"""Down-folding to an effective Hamiltonian of a subset of bands (constrained RPA).

Theory:
    The target is a lattice model :math:`H = \sum t_{ij}(\mathbf{R}) c^\dagger_{i0} c_{j\mathbf{R}} + \frac{1}{2}\sum
    U_{ijkl}(\mathbf{R}) c^\dagger c^\dagger c c` for a chosen set of bands, with the interaction screened by all
    transitions outside that set (constrained random phase approximation). Plan, stages and references:
    ``docs/design/RPA_DOWNFOLDING_PLAN.md``.

Algorithm:
    ``planewaves`` gives the plane-wave matrix elements between Bloch states, ``polarisation`` the static
    polarisation and the RPA dielectric matrix. The localised orbitals and the screened interaction follow in
    later stages.

Invariants:
    Nothing here changes the self-consistent calculation; every function is a post-processing step on a converged
    Hamiltonian.

SIESTA Mapping:
    None in SIESTA.
"""

from jax_siesta.downfold.polarisation import (
    StaticResponse,
    inverse_dielectric_matrix,
    symmetrised_dielectric_matrix,
)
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
    "PlaneWaveMatrices",
    "StaticResponse",
    "TargetSpace",
    "bands_in_window",
    "inverse_dielectric_matrix",
    "orbital_index",
    "pair_matrix_elements",
    "pair_matrix_elements_from_mesh",
    "plane_wave_vectors",
    "project_target_space",
    "symmetrised_dielectric_matrix",
    "uniform_kmesh",
    "wigner_seitz_vectors",
]
