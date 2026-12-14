User interface
==============

The entry points most users need. :class:`~jax_siesta.app.calculation.Calculation` gathers the inputs of a
single-point calculation (from an ``.fdf`` file or from Python objects), its ``run`` method executes the stages
documented in the other sections, and :class:`~jax_siesta.app.calculation.Results` exposes the outcome in eV and
Angstrom. The same package contains the ``jsiesta`` command, the text report, the writers of SIESTA-format
output files, and the helpers that find pseudopotentials and build basis sets.

``Calculation``, ``Results``, ``BandStructure`` and ``make_structure`` are also importable from the top-level
package: ``import jax_siesta as js; js.Calculation``.

.. code-block:: python

   import jax_siesta as js

   calc = js.Calculation.from_fdf("si.fdf")
   results = calc.run(log=print)

``jax_siesta.app.assessment`` judges a basis set by results: ``equation_of_state`` scans the volume and fits the
Birch-Murnaghan form, ``band_energies_on`` and ``compare_bands`` give the deviation of the bands from a reference
(for example plane-wave bands with the same pseudopotentials) in a window around the Fermi level. See
:doc:`../tutorials/12_basis_optimisation` and ``examples/basis_optimisation``.

``jax_siesta.interop.ase`` is the ASE calculator ``JSiesta`` and the conversions between ``ase.Atoms`` and
``Structure`` (optional: it needs ASE, which ``import jax_siesta`` does not import).

Usage is described in :doc:`../user_guide/python_interface`, :doc:`../user_guide/ase` and
:doc:`../user_guide/running`.

.. include:: ../_generated/api/interface.inc
