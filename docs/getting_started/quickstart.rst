Quick start
===========

The repository ships ready-to-run inputs in ``examples/`` and six PseudoDojo pseudopotentials (H, C, O, Si, Sr, V)
in ``examples/pseudos``.

The SIESTA way
--------------

A calculation needs an ``.fdf`` input file and one ``<Label>.psml`` pseudopotential per species.
``examples/si_bulk/si.fdf`` is bulk silicon:

.. literalinclude:: ../../examples/si_bulk/si.fdf
   :language: text

Run it:

.. code-block:: bash

   cd examples/si_bulk
   jsiesta si.fdf --pseudo-dir ../pseudos > si.out

``jsiesta < si.fdf > si.out`` works too, as with SIESTA, if ``Si.psml`` is in the same directory or in
``SIESTA_PS_PATH``. The output starts with the provenance of the run and the options in effect, lists the basis,
the SCF iterations and the results (excerpt):

.. code-block:: text

   jsiesta: k-grid                     : 4 x 4 x 4, 36 k-points (time-reversal pairs folded)
   jsiesta: mesh                       : 24 x 24 x 24, cutoff 159.61 Ry (requested 150.00 Ry)
   ...
           iscf     Eharris(eV)        E_KS(eV)     FreeEng(eV)     dDmax    dHmax(eV)    Ef(eV)
      scf:    1     -229.758758     -229.758510     -229.758510  0.006080    0.028079  -3.383434
      ...
      scf:    5     -229.758552     -229.758552     -229.758552  0.000000    0.000029  -3.398980

   SCF cycle converged after 5 iterations

   jsiesta: Final energy (eV):
   ...
   jsiesta:         Total =        -229.758552
   ...
   jsiesta: Atomic forces (eV/Ang):
   jsiesta: Stress tensor (static) (eV/Ang**3):
   jsiesta: Pressure (static):      -0.997018 kBar  = -0.099702 GPa

   jsiesta: Frontier levels (36 SCF k-points): HOMO -3.7690 eV, LUMO -3.0110 eV, gap 0.7581 eV (indirect)
   ...
   jsiesta: Peak resident memory: 526.8 MiB

   Job completed

and the directory now holds ``si.XV``, ``si.DM`` (restart), ``si.FA`` (forces), ``si.EIG`` (eigenvalues),
``si.bands`` (band structure, because the input has a ``BandLines`` block) and ``si.json`` (all results, machine
readable). Details: :doc:`../user_guide/running`.

The Python way
--------------

The same calculation from a script or notebook:

.. code-block:: python

   import jax_siesta as js

   calc = js.Calculation.from_fdf("examples/si_bulk/si.fdf", pseudo_dir="examples/pseudos")
   results = calc.run(log=print)          # log=print shows the SIESTA-style output

   print(results.energy_ev)               # total energy, eV
   print(results.forces_ev_ang)           # (n_atoms, 3), eV/Ang
   print(results.stress_ev_ang3)          # (3, 3), eV/Ang^3
   print(results.pressure_gpa)

   bands = results.band_structure([("L", (0.5, 0.5, 0.5)), ("Γ", (0, 0, 0)), ("X", (0.5, 0, 0.5))])
   print(bands.band_gap_ev)
   bands.plot()

No input file is needed either:

.. code-block:: python

   import numpy as np
   import jax_siesta as js

   a = 5.47
   silicon = js.make_structure(
       cell=a * np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]),
       symbols=["Si", "Si"],
       positions=[[0, 0, 0], [.25, .25, .25]],
       fractional=True,
   )
   calc = js.Calculation.from_structure(
       silicon, pseudo_dir="examples/pseudos", basis="DZP", k_grid=(4, 4, 4),
       xc_functional="PBE", mesh_cutoff_ry=150, use_symmetry=True,
   )
   results = calc.run()

Variations reuse the calculation: ``calc.with_config(mesh_cutoff_ry=250).run()`` or
``calc.with_structure(other).run()``. Details: :doc:`../user_guide/python_interface`.

Next steps
----------

* :doc:`../tutorials/index`: worked examples with exercises.
* :doc:`../user_guide/fdf_reference`: which input keywords are understood.
* :doc:`../user_guide/siesta_differences`: what differs from SIESTA.
