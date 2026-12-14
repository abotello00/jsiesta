jsiesta
=======

**jsiesta** is an implementation of the SIESTA method for Kohn-Sham density-functional theory, written in
JAX with C++ and CUDA kernels. It computes total energies, atomic forces and the stress tensor of molecules and
solids with numerical atomic orbitals and norm-conserving pseudopotentials, on CPUs and GPUs.

You can use it in two ways:

.. code-block:: bash

   jsiesta si.fdf > si.out          # like SIESTA: an .fdf input file and <Label>.psml pseudopotentials

.. code-block:: python

   import jax_siesta as js          # or from Python, in scripts and notebooks

   results = js.Calculation.from_fdf("si.fdf").run()
   print(results.energy_ev, results.forces_ev_ang, results.pressure_gpa)

Where to start
--------------

.. list-table::
   :widths: 28 72

   * - :doc:`getting_started/index`
     - Install the package, build the compiled library, run a first calculation in five minutes.
   * - :doc:`features/index`
     - What the code does and how each item is validated (reference, tolerance, test); what is missing, with
       workarounds and the roadmap.
   * - :doc:`user_guide/index`
     - How to run calculations: the ``jsiesta`` command and its input keywords, the Python interface,
       pseudopotentials and basis sets, restart files, performance, differences from SIESTA.
   * - :doc:`tutorials/index`
     - Worked examples with exercises, as notebooks and Python scripts: convergence, lattice constants, band
       structures, molecular geometry, magnetism, basis sets and their optimisation, the internals of a
       calculation, down-folding to a lattice model and charge self-consistent DFT+DMFT.
   * - :doc:`api/index`
     - Reference of every public function and class, organised by the stage of the calculation it belongs to.
   * - :doc:`theory/index`
     - The equations that are implemented, with the conventions and units used in the code.
   * - :doc:`development/index`
     - Architecture, validation status against SIESTA, decision log and how to contribute.

What it can do
--------------

.. include:: _generated/features_summary.inc

Each item, with the code or published values it was compared with, the tolerance and the test, is on the
:doc:`features/index` page. jsiesta does **not** do geometry relaxation or molecular dynamics by itself, reads
PSML pseudopotentials only and runs on one node (threads and a GPU, no MPI); the full list of what is missing,
with workarounds and the roadmap, is in the same page (see also :doc:`user_guide/siesta_differences`).

.. toctree::
   :hidden:

   getting_started/index
   features/index
   user_guide/index
   tutorials/index
   api/index
   theory/index
   development/index
