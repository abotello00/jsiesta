Using jsiesta from ASE
======================

jsiesta computes static single points: the energy, the forces and the stress of one geometry. The
`Atomic Simulation Environment <https://wiki.fysik.dtu.dk/ase/>`__ (ASE) has the drivers that turn single points
into relaxations, equations of state, nudged elastic bands and vibrational analyses. The calculator
:class:`~jax_siesta.interop.ase.JSiesta` connects the two: jsiesta keeps doing single points only, and every ASE
driver works with it.

Installation
------------

ASE is an optional dependency:

.. code-block:: bash

   pip install jsiesta[ase]        # or: pip install ase

``import jax_siesta`` does not import ASE; only ``jax_siesta.interop.ase`` needs it. The tests were run with
ASE 3.30.0.

A single point
--------------

.. code-block:: python

   from ase.build import bulk
   from jax_siesta.interop.ase import JSiesta

   si = bulk("Si", "diamond", a=5.43)
   si.calc = JSiesta(pseudo_dir="examples/pseudos", basis="DZP", xc_functional="PBE",
                     mesh_cutoff_ry=100.0, kpts=(4, 4, 4))
   print(si.get_potential_energy())   # eV
   print(si.get_forces())             # eV/Ang
   print(si.get_stress())             # eV/Ang^3, Voigt order xx yy zz yz xz xy

The keywords are those of :meth:`Calculation.from_structure <jax_siesta.app.calculation.Calculation.from_structure>`
(see :doc:`python_interface`), with the same defaults (``USER_DEFAULTS``: LDA, 300 Ry, DZP, 300 K) and the same
errors: a misspelt keyword raises :class:`~jax_siesta.app.errors.InputError` with a suggestion when the
calculator is made, not at the first step. ``calc.jsiesta_results`` is the full
:class:`~jax_siesta.app.calculation.Results` of the last single point (eigenvalues, band structure, energy terms,
``to_dict``).

Properties and conventions
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ASE property
     - jsiesta quantity
   * - ``energy``
     - The energy extrapolated to zero smearing width :math:`E_0` (``Results.energy_extrapolated_ev``):
       :math:`(E + F)/2` for Fermi-Dirac and Gaussian occupations, :math:`(E + 3F)/4` for Methfessel-Paxton of
       order 1, :math:`(E + 2F)/3` for cold smearing (:ref:`metals-smearing`). This is what
       ``ase.Atoms.get_potential_energy()`` documents ("the energy extrapolated to zero Kelvin"), and what ASE's
       VASP reader returns (``energy`` = VASP's "energy(sigma->0)"). For an insulator :math:`E_0 = E = F`. SIESTA's ``Etot`` (:math:`E`) is
       ``Results.energy_ev``; earlier jsiesta versions returned :math:`E` here.
   * - ``free_energy``
     - Electronic free energy :math:`F = E - \sigma S` (``Results.free_energy_ev``), with the generalised entropy of
       the occupation function. Forces and stress are derivatives of ``F``: this is the energy of
       ``get_potential_energy(force_consistent=True)``, which ASE's optimisers use. Do not mix :math:`E_0` with
       the forces: an optimiser or an equation-of-state fit against the stress needs ``free_energy``.
   * - ``forces``
     - ``-dF/dR`` in eV/Ang.
   * - ``stress``
     - :math:`\sigma_{ij} = (1/V)\,\partial F/\partial\varepsilon_{ij}` in eV/Ang^3, negative under compression:
       ASE's definition and sign, which are also jsiesta's (``Results.stress_ev_ang3``), in Voigt order. Given only
       when ``atoms.pbc`` is true in all three directions; otherwise ``get_stress`` raises
       ``PropertyNotImplementedError``.
   * - ``magmom``, ``magmoms``
     - Total and Mulliken atomic spin moments (Bohr magnetons) of spin-polarised runs only: numbers (along z) for
       ``nspin=2``, three-vectors for ``nspin`` 4 and 8. Absent for ``nspin=1``.
   * - ``dipole``
     - Electric dipole of the cell in e Ang (``Results.dipole_e_ang``), for cells with vacuum along at least one
       lattice vector; NaN along the periodic directions. Absent for a bulk cell (see **Dipole** below).

The stress convention is not assumed: the tests compare the stress with ASE's own
``ase.calculators.fd.calculate_numerical_stress`` for a strained Si cell (agreement 1.7e-5 eV/Ang^3 for stresses
of 0.1 eV/Ang^3; a sign error would give 0.2), and the forces with ASE's numerical forces (8e-6 eV/Ang at a step of
0.5 mAng, the difference being the truncation of the central difference). jsiesta has no atomic charges output in
ASE's sense, so ``charges`` is not available (Mulliken and Hirshfeld charges are in ``calc.jsiesta_results``).

Keywords
--------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Keyword
     - Meaning
   * - ``pseudo_dir``
     - Directory of the ``<Element>.psml`` files (default the current directory; ``SIESTA_PS_PATH`` is searched
       too).
   * - ``basis``, ``energy_shift_ry``, ``split_norm``, ``split_norm_h``
     - Basis options of ``from_structure``.
   * - ``kpts``
     - Monkhorst-Pack divisions ``(n1, n2, n3)`` (alias ``k_grid``), Gamma-centred as in SIESTA (``k_shift=(0.5,
       0.5, 0.5)`` for a shifted grid). Note that ASE's ``monkhorst_pack`` does not contain Gamma for even ``n``.
       ASE's dictionary (``size``, ``density``, ``gamma``) and density forms and explicit k-point lists are not
       implemented and raise ``InputError``.
   * - ``k_shift``, ``mesh_shape``
     - As in ``from_structure``; ``mesh_shape`` keeps the mesh fixed when the cell changes.
   * - ``charge``
     - Total charge in units of e (SIESTA's ``NetCharge``; alias ``net_charge``). Per-atom initial charges of the
       ``Atoms`` are refused.
   * - any ``SCFConfig`` field
     - ``xc_functional``, ``mesh_cutoff_ry``, ``nspin``, ``electronic_temperature_k``, ``d_tol``, ``h_tol_ha``,
       ``max_scf_iterations``, ``use_symmetry``, ``dispersion``...
   * - ``label``, ``directory``
     - Name of the run and directory of its files (created when needed).
   * - ``log``
     - ``None`` (silent, the default), a file name (relative to ``directory``; the jsiesta report of every single
       point is appended to it) or a callable receiving each line (``log=print``).
   * - ``write_files``
     - Write the SIESTA-format files of every single point (``<label>.FA``, ``.EIG``, ``.json``, ``.XV``, ``.DM``)
       into ``directory``; each step overwrites the previous one.
   * - ``warm_start``
     - Start each SCF from the density matrix of the previous geometry (default true; see below).

``calc.set(...)`` changes keywords; a change of a physical keyword discards the results, the basis and the stored
density matrix.

Structures
----------

**Cells and periodicity.** jsiesta's real-space mesh and Poisson solver are periodic along all three lattice
vectors. Every ``Atoms`` object therefore needs three non-zero cell vectors; a molecule without a cell (ASE's
default) raises ``InputError`` with the hint ``atoms.center(vacuum=...)``. ``atoms.pbc`` is passed to the
structure: ``pbc=False`` along a direction declares it a vacuum direction. The mesh stays periodic, so the
molecule or slab is computed in its periodic box, as in SIESTA, and the run is refused (``InputError`` naming the
closest pair) when orbitals, projectors or neutral-atom potentials of neighbouring images overlap across that
boundary: the vacuum must be at least about the largest orbital radius (the report, ``log=print``, lists the
cut-off radius of every orbital; for H with the default basis 2.8 Ang). ``atoms.center(vacuum=3.5)`` is enough for
water. Set ``pbc=True`` to compute a small periodic box on purpose. With ``pbc=False`` in any direction the stress
is not given.

**Dipole.** ``atoms.get_dipole_moment()`` (ASE's ``dipole`` property, e Ang) is given when the cell has vacuum
along at least one lattice vector; components along periodic directions are NaN, and a bulk cell has no dipole
(``PropertyNotImplementedError``). The slab dipole correction is applied only when asked for
(``slab_dipole_correction=True``), whatever ``atoms.pbc`` says (:doc:`slabs_molecules_charged`).

**Species.** One species label per element (``Fe`` uses ``Fe.psml``). For two species of one element, give the
labels to :func:`~jax_siesta.interop.ase.structure_from_ase` (``labels=["Fe_up", "Fe_dn", ...]``) or set the
per-atom array ``atoms.arrays["jsiesta_labels"]``, which ``atoms_from_structure`` writes and the calculator reads;
each label needs its own ``<label>.psml`` file.

**Magnetic moments.** ``atoms.set_initial_magnetic_moments(...)`` gives the starting moments: numbers (along z)
for ``nspin=2``, three-vectors for ``nspin`` 4 and 8. Without moments a spin-polarised run starts from one Bohr
magneton per atom, as ``from_structure``. With ``nspin=1`` the moments are ignored with a ``JSiestaWarning``.

**Constraints** (``FixAtoms``, ``FixBondLength``, ``FixSymmetry``...) are applied by ASE's optimisers and need
nothing from the calculator.

Relaxing a molecule
-------------------

``examples/ase/relax_molecule.py`` (run for this page):

.. code-block:: python

   from ase.build import molecule
   from ase.optimize import BFGS
   from jax_siesta.interop.ase import JSiesta

   atoms = molecule("H2O")           # the script first stretches both bonds by 0.05 Ang
   atoms.center(vacuum=3.5)          # a box: jsiesta is periodic
   atoms.calc = JSiesta(pseudo_dir="examples/pseudos", basis="DZP", split_norm_h=0.5,
                        xc_functional="PBE", mesh_cutoff_ry=200.0,
                        directory="relax_h2o", label="h2o", log="h2o.out")
   BFGS(atoms, trajectory="relax_h2o/h2o.traj").run(fmax=0.02)

Output (laptop, Intel i7-10510U, 8 threads, with another test run in parallel; whole script 19 s):

.. code-block:: text

   [warm] converged=True after 3 BFGS steps, 4 single points, 4.2 s
   [warm] SCF iterations per single point: [12, 9, 7, 7] (total 35)
   [warm] E - E(start) = -0.1234 eV, max force 0.0182 eV/Ang, O-H 0.9661 Ang, H-O-H 103.86 deg
   [cold] converged=True after 3 BFGS steps, 4 single points, 3.6 s
   [cold] SCF iterations per single point: [12, 10, 10, 10] (total 42)
   [cold] E - E(start) = -0.1234 eV, max force 0.0182 eV/Ang, O-H 0.9661 Ang, H-O-H 103.86 deg

**Which fmax.** The mesh breaks the translation invariance (the egg-box effect, see
:doc:`../tutorials/02_convergence`): the forces are exact derivatives of the energy on the mesh, but that energy
ripples as an atom moves with respect to the mesh points. The ripple is of order 0.01 eV/Ang in the forces at
moderate cutoffs (the water tutorial finds a sum of forces of 0.01 eV/Ang at 250 Ry with the PseudoDojo oxygen
pseudopotential). An ``fmax`` well below the size of the ripple at the cutoff in use makes the optimiser chase the
mesh; 0.01 to 0.02 eV/Ang is sensible at 200 to 300 Ry, and below that raise ``mesh_cutoff_ry`` first. The
residual sum of the forces, ``abs(atoms.get_forces().sum(axis=0)).max()``, is a direct measure of the ripple.
``JSiesta(..., grid_cell_sampling=((0.5, 0.5, 0.5),))`` averages it away inside the SCF, so the forces stay
derivatives of the energy the optimiser sees (:ref:`egg-box`).

Relaxing a cell
---------------

The stress passes ASE's finite-difference check, so cell filters work. From ``examples/ase/eos_si.py`` (run):

.. code-block:: python

   from ase.build import bulk
   from ase.filters import FrechetCellFilter
   from ase.optimize import BFGS

   atoms = bulk("Si", "diamond", a=5.30)
   atoms.calc = JSiesta(pseudo_dir="examples/pseudos", basis="DZP", xc_functional="PBE",
                        mesh_cutoff_ry=100.0, kpts=(4, 4, 4))
   BFGS(FrechetCellFilter(atoms)).run(fmax=0.01)

.. code-block:: text

   FrechetCellFilter + BFGS from a = 5.30: converged=True in 4 steps, a = 5.4898 Ang, remaining pressure -0.004 GPa (6.5 s)

The number of mesh points is fixed by ``mesh_cutoff_ry`` and the cell, so it can jump during a large change of the
cell; that makes the energy discontinuous. Give ``mesh_shape=(n1, n2, n3)`` to keep the mesh fixed (the run above
kept 20 x 20 x 20 throughout). With ``fmax=0.002`` the same relaxation reached the same lattice constant after
4 steps but then cycled between two small shears until the limit of 60 steps, energies 2e-6 eV apart, with shear
stresses below 0.002 GPa (2026-12-15; before the changes of D-083 to D-092 the shears were +-0.008 GPa); the
stress of such a sheared cell agrees with finite differences of the energy to 4e-6 eV/Ang^3, so this is the
optimiser on a very flat surface, not an inconsistent stress. Use ``fmax`` of about 0.01 for cells at these
settings.

Equation of state
-----------------

The same script fits ASE's Birch-Murnaghan form to seven volumes; the pressure from the stress at each volume
(last column) changes sign at the minimum of the fit, a check that energy and stress agree:

.. code-block:: python

   from ase.eos import EquationOfState

   volumes, energies = [], []
   for scale in np.linspace(0.94, 1.06, 7) ** (1 / 3):
       atoms = bulk("Si", "diamond", a=5.43 * scale)
       atoms.calc = calc
       volumes.append(atoms.get_volume())
       energies.append(atoms.get_potential_energy(force_consistent=True))
   v0, e0, b0 = EquationOfState(volumes, energies, eos="birchmurnaghan").fit()

.. code-block:: text

    a (Ang)   V (Ang^3/cell)   F (eV)        pressure from stress (GPa)
    5.3192     37.624       -229.74567     10.484
    5.3566     38.425       -229.79125      7.807
    5.3936     39.225       -229.82417      5.410
    5.4300     40.026       -229.84553      3.182
    5.4660     40.826       -229.85637      1.190
    5.5015     41.627       -229.85784     -0.565
    5.5365     42.427       -229.85099     -2.141
   Birch-Murnaghan: a0 = 5.4897 Ang, B0 = 90.5 GPa (18.5 s)

The whole script (equation of state and cell relaxation) took 26 s and 0.9 GB (laptop, Intel i7-10510U, 8 threads,
2026-12-15). The settings are small, not
converged (DZP, 100 Ry, 4 x 4 x 4 k-points). ``jax_siesta.app.assessment.equation_of_state`` does the same scan
without ASE.

Reading and writing structures
------------------------------

Every ASE reader gives a calculation, and every ASE writer takes a result:

.. code-block:: python

   import ase.io
   import jax_siesta as js

   atoms = ase.io.read("structure.cif")          # or POSCAR, .xyz, .extxyz, a trajectory...
   calc = js.Calculation.from_ase(atoms, "examples/pseudos", basis="DZP", k_grid=(4, 4, 4))
   results = calc.run()
   ase.io.write("result.extxyz", results.to_ase())   # energies, forces, stress, moments

:meth:`Calculation.from_ase <jax_siesta.app.calculation.Calculation.from_ase>` takes the keywords of
``from_structure``; :meth:`Results.to_ase <jax_siesta.app.calculation.Results.to_ase>` returns ``Atoms`` with a
``SinglePointCalculator``. Without a calculation,
:func:`~jax_siesta.interop.ase.structure_from_ase` and :func:`~jax_siesta.interop.ase.atoms_from_structure`
convert geometries. The tests read a CIF written by ASE and write and read back an extxyz file of a result. A CIF
stores cell parameters, so ASE reads the cell back in its standard orientation (the same lattice, rotated).

What is reused between steps
----------------------------

* **Pseudopotentials and basis** are read and generated once, at the first single point, and reused for every
  later geometry with the same species (``Calculation.with_structure``). The per-atom orbital tables
  (``build_basis``, index bookkeeping only) and the sparse pattern are rebuilt for each geometry, as they depend
  on it.
* **Forces and stress on demand.** A request for the energy or the moments alone runs without forces and stress
  (``compute_forces_stress=False``). A later request for the forces or the stress of the same atoms evaluates them
  from the stored self-consistent state, without a new SCF (``Results.with_forces_and_stress``).
* **Compiled functions** are reused when the array shapes do not change (the number of orbital pairs in the sparse
  pattern and the mesh); a step that changes them compiles again.
* **The density matrix** (``warm_start=True``, the default): the converged density matrix of the previous geometry
  is moved onto the sparse pattern of the new one, element by element (row orbital, column orbital, lattice
  shift; pairs that are new get zero) and seeds the SCF, which renormalises it to the electron count. It is not
  used when the atoms or their order changed, when the initial magnetic moments changed (a new moment must not be
  overridden by the old density), and with ``use_symmetry=True`` (the symmetry-adapted pattern is only built
  inside ``Calculation.run``). The answer does not depend on it: the tests find 2e-12 eV and 2e-9 eV/Ang between a
  warm-started and a cold single point at the end of a relaxation.

Measured SCF iterations per single point, BFGS relaxations (laptop as above; the first row repeated on
2026-12-15 with the same counts, the others measured before the basis changes of D-080 to D-094):

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - System
     - cold start
     - warm start
   * - H2O, DZP, PBE, 200 Ry, fmax 0.02 (``relax_molecule.py``)
     - 12, 10, 10, 10 (42)
     - 12, 9, 7, 7 (35)
   * - H2O, DZP, 200 Ry, 6 Ang box, 5 steps at fmax 0.001
     - 12 x 6 (72)
     - 12, 9, 7, 6, 7, 6 (47)
   * - Si (2 atoms, rattled), DZP, 100 Ry, 2 x 2 x 2, 5 steps
     - 9, 7, 5, 5, 5, 5 (36)
     - 9, 7, 7, 2, 2, 2 (29)
   * - Si (2 atoms, rattled), SZ, 60 Ry, 2 x 2 x 2, 3 steps
     - 4, 4, 4, 4 (16)
     - 4, 7, 7, 4 (22)
   * - H2, SZ, 200 Ry
     - 2 per step
     - 2 per step

The last three rows were measured with scripts outside the repository. The saving grows with the basis and as the
steps become small near convergence; for Si with a single-zeta basis the atomic starting density is already so good
that the density matrix of the previous geometry is a worse start. Pass ``warm_start=False`` if that is the case
for your system.

Errors
------

An SCF that does not converge raises ASE's ``SCFError`` (a ``CalculationFailed``), so that ASE drivers stop instead
of using forces that are not self-consistent; its ``__cause__`` is jsiesta's
:class:`~jax_siesta.app.errors.SCFConvergenceError`, whose ``results`` attribute holds the partial results. A
numerical breakdown of the SCF raises ``CalculationFailed``. Input errors stay jsiesta's ``InputError`` (a
``ValueError``). ``calc.steps`` lists, per single point, the SCF iterations, whether it was warm-started, the
fraction of the pattern matched and the time.

Not supported
-------------

* ``kpts`` as a dictionary, a density or a list of k-points.
* Per-atom initial charges (``atoms.set_initial_charges``); use ``charge`` for the total charge.
* ``charges`` and per-atom energies or stresses.
* Restart files of the calculator (``JSiesta(restart=...)``); within a session the density matrix is reused, and
  ``write_files=True`` writes the ``.DM`` file that ``DM.UseSaveDM`` reads.
* Non-periodic boundary conditions in the electrostatics: a non-periodic direction is a periodic box with vacuum
  (``pbc=False`` is checked for overlapping images; the slab dipole correction and the Madelung correction of
  ions are the corrections of :doc:`slabs_molecules_charged`).
* The warm start with ``use_symmetry=True``.
* MD, NEB and vibrations are ASE's drivers and were not run for this page; they only need energies and forces, which
  are tested.
