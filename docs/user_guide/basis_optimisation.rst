Optimising a basis
==================

A numerical atomic orbital basis is defined by a handful of numbers per shell: cut-off radii of the zetas, soft
confinement (``V0``, ``ri``) and the charge of the free atom. jsiesta chooses them by minimising the **basis
enthalpy** of Anglada, Soler, Junquera and Artacho,

.. math::

   H_\text{basis} = E_\text{KS} + P\,V_\text{basis},

the total energy plus a pressure times the volume of the spheres of all orbitals, averaged over a set of
training structures. The pressure sets the price of range: a higher pressure gives shorter orbitals, sparser
matrices and cheaper calculations, at a higher energy. The result is a ``PAO.Basis`` block that both jsiesta and
SIESTA read. This page is the reference; :doc:`../tutorials/12_basis_optimisation` (Si) and
:doc:`../tutorials/13_basis_optimisation_two_species` (SiC) walk through a complete optimisation and its
assessment. The functions are in :doc:`../api/species`.

There is no input-file route: the optimisation is a Python loop over calculations.

The pieces
----------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Object
     - Role
   * - :class:`~jax_siesta.species.basis_opt.BasisTrainingStructure`
     - A structure with its k-grid, k-shift and weight in the average
   * - :func:`~jax_siesta.species.basis_opt.default_opt_space_from_psml`
     - The parameter space: a basis size (``SZ``, ``DZ``, ``DZP``) generated from the pseudopotential, soft
       confinement on every shell, bounds that keep the radii ordered; ``optimize_q`` frees the charge
   * - :class:`~jax_siesta.species.basis_opt.BasisEnthalpyObjective`
     - The enthalpy as a function of the parameters, for the derivative-free methods; any parameter (species
       charge, explicit polarisation shells), symmetry allowed
   * - ``BasisEnthalpyGradientObjective`` (in ``jax_siesta.species``)
     - The enthalpy and its analytic gradient (tangent orbitals at the converged density matrix), for L-BFGS;
       ``nspin`` 1, no symmetry, species charge fixed, soft confinement on every shell, perturbative
       single-zeta polarisation
   * - :func:`~jax_siesta.species.basis_opt.optimize_basis_enthalpy`
     - The optimiser: ``method`` ``"lbfgs"`` (gradient objective only), ``"bobyqa"`` (Py-BOBYQA, either
       objective), ``"nm"``, ``"powell"``, ``"de"``, ``"de+nm"`` (SciPy, either objective)
   * - :func:`~jax_siesta.species.basis_opt.format_pao_basis_block`
     - The ``%block PAO.Basis`` of the result, for jsiesta or SIESTA

A minimal run
-------------

Silicon DZP, two lattice constants, 0.2 GPa:

.. code-block:: python

   from pathlib import Path
   import numpy as np
   import jax_siesta as js
   from jax_siesta.core.types import SCFConfig
   from jax_siesta.species import (BasisEnthalpyGradientObjective, BasisEnthalpyObjective, BasisTrainingStructure,
                                   default_opt_space_from_psml, format_pao_basis_block, optimize_basis_enthalpy)

   def silicon(a):
       cell = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
       return js.make_structure(cell, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)

   targets = [BasisTrainingStructure(silicon(a), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5)) for a in (5.30, 5.47)]
   scf = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=80.0, d_tol=1e-7, h_tol_ha=1e-7,
                   max_scf_iterations=200, use_symmetry=False)
   psml = {"Si": Path("examples/pseudos/Si.psml")}
   space = default_opt_space_from_psml(psml, basis_size="DZP", xc="PBE", optimize_q=False)

   objective = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=0.2)
   result = optimize_basis_enthalpy(objective, method="lbfgs", enthalpy_tol_ev=5e-3, max_evaluations=None)
   # or, without derivatives:
   # result = optimize_basis_enthalpy(BasisEnthalpyObjective(space, psml, targets, scf, pressure_gpa=0.2),
   #                                  method="bobyqa", max_evaluations=100)
   print(result.n_evaluations, result.best_enthalpy_ev)
   print(format_pao_basis_block(result.best_species_specs))

The space has eight parameters here (radius of each zeta, ``V0`` and ``ri`` of the 3s and 3p shells; the
polarisation shell follows its parent). With a budget instead of a stopping rule, a run for this page on a
laptop (8 threads, other jobs running) gave:

.. list-table::
   :header-rows: 1
   :widths: 30 20 15 35

   * - Method
     - Evaluations
     - Time (s)
     - Enthalpy, start to best (eV)
   * - ``bobyqa``, ``BasisEnthalpyObjective``
     - 12 (budget 12)
     - 96
     - -227.9319 to -228.0539
   * - ``lbfgs``, ``BasisEnthalpyGradientObjective``
     - 7 (budget 6)
     - 137
     - -227.9302 to -228.5195

and the block

.. code-block:: text

   %block PAO.Basis
     Si  2  0.00000
     n=3  0  2  E 14.044 3.1328
       5.9925 4.2681
       1.0000 1.0000
     n=3  1  2  P 1  E 6.972 2.7027
       5.6801 4.0806
       1.0000 1.0000
   %endblock PAO.Basis

Neither run is converged: the budgets are far below the 40 to 60 evaluations a converged run needs (below).
The two objectives start 1.7 meV apart: they generate the orbitals differently (the gradient objective with the
continuous generator of D-075; D-080 measured 0.46 meV between the two at one set of radii). ``max_evaluations`` is a budget, not an exact count: L-BFGS finishes its line search (D-077).

Choices
-------

**Method.** With the gradient, L-BFGS needs fewer evaluations; each costs two to three times one without the
gradient. Si DZP, 0.05 GPa, 6x6x6 k, 200 Ry on a laptop (D-079): L-BFGS 28 evaluations in 611 s, BOBYQA on the
same 8 parameters 132 evaluations in 692 s, reaching -229.9167 and -229.9150 eV. BOBYQA is the method of
SIESTA's ``siesta-opt`` driver and covers parameters the gradient does not (species charge, explicit
polarisation shells) and runs with symmetry. The SciPy simplex (``nm``) recovered 0.24 eV of the 0.91 eV that L-BFGS found in 35
evaluations in tutorial 12 (D-077, older generator).

**Stopping.** ``enthalpy_tol_ev`` with ``tol_iterations`` stops L-BFGS when the best enthalpy has fallen by less
than the threshold over that many iterations; ``initial_u`` restarts from a point. The production runs restarted
L-BFGS from the best point until a restart gained less than 5 meV: 40 to 44 evaluations for Si and SiC at 0.05 and
0.2 GPa; a tighter threshold then gained 0.3 to 0.4 meV in three cases and 24 meV in one (SiC at 0.2 GPa), where the
enthalpy is flat in one direction (D-078). BOBYQA ends at ``rhoend`` (``method_options``) or at the budget.

**Pressure.** 0.2 GPa is the value often used with this method; it shortens the orbitals strongly. In the
production runs (D-078, measured before the generator change of D-080) the bases optimised at 0.05 GPa were 34
(Si) and 75 (SiC) meV/atom below the default TZ2P, with band errors near the gap smaller than the default DZP's;
at 0.2 GPa only the range of the orbitals improved (Si +55.9 meV/atom against +51.2 for the default DZP; SiC
+38.1 against +83.5, but a band error of 95 meV against 46).

**Training set and settings.** Several lattice constants (the production runs used 0.96, 1.00 and 1.04 of the
equilibrium), modest k-meshes and mesh cut-offs (the optimum depends little on them), and an SCF tolerance tighter
than usual: the gradient is taken at the converged density matrix and its error is proportional to the error of
the density matrix.

Using and checking the result
-----------------------------

Put the block into an input file (``%block PAO.Basis``) or pass the specifications to a calculation:
``Calculation.from_structure(..., basis=result.best_species_specs)``. Bases optimised in jsiesta keep their energy
in SIESTA to within 5.5 to 6.4 meV per cell for Si (D-080: three optimised bases, the constant offset between the
two codes included), so a block can be optimised with jsiesta and used with SIESTA.

The enthalpy is not the quality of a basis. :mod:`jax_siesta.app.assessment` provides
:func:`~jax_siesta.app.assessment.equation_of_state` (Birch-Murnaghan fit over a uniform scaling),
:func:`~jax_siesta.app.assessment.band_energies_on` and :func:`~jax_siesta.app.assessment.compare_bands` (band
energies against a reference within a window, aligned at the valence-band maximum). Tutorials 12 and 13 compare the
optimised bases with ABINIT plane-wave references computed with the same PSML files
(``examples/basis_optimisation/reference``).

Cost
----

One evaluation is one SCF per training structure (plus the gradient). Measured: Si DZP, two structures, 80 Ry,
2x2x2 k on a laptop, 7.2 s with the gradient and 2.9 s without (D-077); the same 12-parameter BOBYQA optimisation
as ``siesta-opt`` with SIESTA 5.4.2 on 4 MPI ranks, 85 evaluations in 275 s against 97 in 292 s (D-079); SiC DZP,
three structures, 1.32 s per evaluation on one A100 against 23.8 s for SIESTA with the same ``PAO.Basis``
(D-049, D-050). The symmetry set-up and radial tables are reused between evaluations; a new set of neighbours
costs a recompilation.

Limitations
-----------

* **The objective has no stress or energy differences.** Optimised bases are lower in energy but have a worse
  equation of state than the default DZP: shorter lattice constant and larger bulk modulus, growing with the
  pressure (SiC ``B0`` +6 % at 0.05 GPa, +18 % at 0.2 GPa against ABINIT; D-078). For Si the lowest valence band at
  Γ came out 0.50 eV too high with both production bases (not explained).
* **Older numbers.** The numbers of D-073 to D-078, of tutorials 12 and 13 and of ``examples/basis_optimisation``
  (other than ``siesta_opt_comparison``) were measured with the orbital generator before D-080 and were not
  repeated; energies of generated bases moved since then.
* **Scope.** Used and tested with ``nspin`` 1. The gradient objective needs LDA or GGA and has no symmetry, no dispersion, no species charge and
  one perturbative polarisation orbital per shell, and always uses soft confinement (D-074).
* **Optional package.** ``method="bobyqa"`` needs Py-BOBYQA (``pip install .[bobyqa]``).
* **Only Si and SiC** were optimised and assessed; no metal or magnetic system.

How it is validated
-------------------

The gradient against central differences of the SCF enthalpy: 1.6e-4 (Si DZ), 2e-5 (Si DZP), 3e-3 in the mapped
coordinates (SiC, 16 parameters) (``tests/test_basis_grad.py``); L-BFGS and BOBYQA lower the enthalpy of Si; the
pressure unit against CODATA and SIESTA (``tests/test_basis_enthalpy.py``); the assessment helpers on constructed
data and against the stress tensor (``tests/test_basis_assessment.py``). Against SIESTA by hand: the
derivative-free optimiser with the same ``PAO.Basis`` in both codes (Si DZ: line minima within 0.05 Bohr,
curvatures within 3 %; D-040) and the ``siesta-opt`` comparison (D-079, D-080). These are self-consistency tests
and hand comparisons; the Features page lists the optimiser as *self-consistent*.
