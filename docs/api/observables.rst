Energies, forces, stress, bands and analyses
============================================

What is computed after the SCF. ``StaticObservableEvaluator`` evaluates the energy once more at the output
density matrix (no mixing involved) and returns an ``Observables`` object with the energy terms, the forces and
the stress tensor. Forces and stress are derivatives of the discrete energy at fixed density and energy-density
matrices: analytic derivatives of the two-centre terms plus automatic differentiation of the mesh terms.

``band_energies`` gives the eigenvalues of the converged Hamiltonian at arbitrary k-points, the basis of band
structures and densities of states.

Analyses of the converged state (user-level description: :doc:`../user_guide/analysis`): ``populations``
(Mulliken populations per orbital and atom, bond overlap populations, Hirshfeld charges), ``dos`` (density of
states and Mulliken-projected DOS with SIESTA's Gaussian broadening, computed k-batch by k-batch, and the
frontier levels) and ``volumetric`` (density, ``rho - rho_atoms``, Hartree, neutral-atom, electrostatic and
total local potentials on the mesh, as ``GridFunction`` objects).

.. include:: ../_generated/api/observables.inc
