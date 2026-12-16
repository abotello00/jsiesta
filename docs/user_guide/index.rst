User guide
==========

This section is the reference for running calculations. A calculation is defined by three things:

* the **structure** (lattice vectors, atoms),
* the **species**: for each one a PSML pseudopotential and a basis of numerical atomic orbitals,
* the **settings**: functional, spin, real-space mesh, k-points, electronic temperature, SCF options.

They can come from a SIESTA input file or from Python objects; both routes build the same
:class:`~jax_siesta.app.calculation.Calculation` and return the same
:class:`~jax_siesta.app.calculation.Results`.

.. list-table::
   :widths: 30 70

   * - :doc:`running`
     - The ``jsiesta`` command, its output and the files it writes
   * - :doc:`fdf_reference`
     - Input keywords that are understood, their defaults, and what happens with the rest
   * - :doc:`python_interface`
     - ``Calculation``, ``Results``, band structures, loops over structures and settings
   * - :doc:`analysis`
     - Mulliken and Hirshfeld charges, DOS and PDOS, densities and potentials as cube files, band gaps
   * - :doc:`ase`
     - The ASE calculator: relaxations, cell filters, equations of state, ASE file formats
   * - :doc:`slabs_molecules_charged`
     - Vacuum directions, dipole moments, the slab dipole correction, external fields, charged cells
   * - :doc:`pseudos_and_basis`
     - Pseudopotential files, basis sizes, ``PAO.Basis``, using SIESTA's basis, optimisation
   * - :doc:`spin`
     - Collinear and non-collinear magnetism, spin-orbit coupling, starting moments, magnetic symmetry
   * - :doc:`hybrid_functionals`
     - HSE06, PBE0 and B3LYP: input, the four-centre and local RI methods, cost and accuracy settings
   * - :doc:`effective_models`
     - Down-folded models: Wannier orbitals, the screened interaction, files for TRIQS, the DFT+DMFT cycle
   * - :doc:`basis_optimisation`
     - Optimising a basis by its enthalpy: objectives, methods, stopping, cost, assessment
   * - :doc:`restart_files`
     - Exchanging ``.XV``, ``.DM`` and ``.nc`` files with SIESTA
   * - :doc:`performance`
     - Symmetry, threads, GPU, compilation time, memory
   * - :doc:`siesta_differences`
     - What is not implemented and where defaults or numbers differ from SIESTA
   * - :doc:`troubleshooting`
     - Common errors and their fixes

Units: inputs follow SIESTA (units are written in the ``.fdf`` file); the text output and ``Results`` use eV and
Angstrom; the internal objects of the :doc:`../api/index` use Hartree atomic units (Bohr, Hartree).

.. toctree::
   :maxdepth: 1

   running
   fdf_reference
   python_interface
   analysis
   ase
   slabs_molecules_charged
   pseudos_and_basis
   spin
   hybrid_functionals
   effective_models
   basis_optimisation
   restart_files
   performance
   siesta_differences
   troubleshooting
