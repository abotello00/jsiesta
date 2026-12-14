r"""Post-SCF ``DM_out`` evaluation, total energies, and fixed-(D,E) variational forces/stress.

Theory:
    Enforces the explicit post-SCF ``DM_out`` contract and computes atomic forces
    :math:`\mathbf{F}_I = -\partial E_{\text{KS}}/\partial \mathbf{R}_I` and stress tensor
    :math:`\sigma_{\alpha\beta} = \Omega^{-1} \partial E_{\text{KS}}/\partial \epsilon_{\alpha\beta}`
    at fixed converged :math:`(D, E)` via variational stationarity, including
    Pulay terms (:math:`-\mathrm{Tr}[E\,\partial S/\partial \mathbf{R}_I]`) and discrete
    ``dfscf`` orbital-grid eggbox derivatives.

Algorithm:
    Executes one fresh non-mixed density/potential pass from ``DM_out`` and
    accumulates analytical two-center, reciprocal Hartree, XC, dispersion, and
    custom-VJP grid force/stress terms.

    ``populations`` (Mulliken and Hirshfeld charges), ``dos`` (DOS, PDOS, frontier levels) and ``volumetric``
    (densities and potentials on the mesh) are analyses of the converged state.

Invariants:
    - ``dm_out_recomputed == True`` for converged runs; no silent fallback to
      in-flight ``last_scf_free_e``.
    - Acoustic sum rule :math:`\sum_I \mathbf{F}_I = \mathbf{0}`.

SIESTA Mapping:
    Replaces ``post_scf_work.F``, ``compute_energies.F90``, ``dfscf.F``, and ``siesta_forces.F``.
"""

from jax_siesta.observables.bands import band_energies, band_states
from jax_siesta.observables.dos import (
    DensityOfStates,
    FrontierLevels,
    ProjectedDensityOfStates,
    density_of_states,
    frontier_levels,
)
from jax_siesta.observables.forces import StaticObservableEvaluator
from jax_siesta.observables.populations import (
    HirshfeldPopulations,
    MullikenPopulations,
    hirshfeld_populations,
    mulliken_populations,
    overlap_populations,
)
from jax_siesta.observables.volumetric import GRID_FUNCTIONS, GridFunction, grid_functions

__all__ = [
    "GRID_FUNCTIONS",
    "DensityOfStates",
    "FrontierLevels",
    "GridFunction",
    "HirshfeldPopulations",
    "MullikenPopulations",
    "ProjectedDensityOfStates",
    "StaticObservableEvaluator",
    "band_energies",
    "band_states",
    "density_of_states",
    "frontier_levels",
    "grid_functions",
    "hirshfeld_populations",
    "mulliken_populations",
    "overlap_populations",
]
