The Python interface
====================

Everything the command does is available as three objects in the top-level package:

.. code-block:: python

   import jax_siesta as js

   js.make_structure(...)     # geometry from cell, symbols, positions
   js.Calculation             # inputs: structure, species, settings, k-grid
   js.Results                 # outputs: energies, forces, stress, bands

Building a calculation
----------------------

From an input file (all keywords of :doc:`fdf_reference`):

.. code-block:: python

   calc = js.Calculation.from_fdf("si.fdf", pseudo_dir="pseudos")
   calc = js.Calculation.from_fdf("si.fdf", pseudo_dir="pseudos", run_dir="work", ignore_unsupported=True)

``run_dir`` (default: the current directory) is where ``DM.UseSaveDM`` and ``MD.UseSaveXV`` look for their
files, as for the command. Options jsiesta does not implement raise ``UnsupportedFeatureError`` unless
``ignore_unsupported=True`` (see :doc:`fdf_reference`).

From a structure:

.. code-block:: python

   import numpy as np

   water = js.make_structure(
       cell=np.eye(3) * 8.0,                      # rows are lattice vectors, Angstrom
       symbols=["O", "H", "H"],
       positions=[[4.0, 4.0, 4.0], [4.757, 4.586, 4.0], [3.243, 4.586, 4.0]],
   )
   calc = js.Calculation.from_structure(
       water, pseudo_dir="pseudos", basis="DZP",
       xc_functional="PBE", mesh_cutoff_ry=150.0,
   )

Keyword arguments after the basis are fields of :class:`~jax_siesta.core.types.SCFConfig`: ``xc_functional``,
``nspin`` (1, 2, 4, 8), ``mesh_cutoff_ry``, ``electronic_temp_ha`` (or ``electronic_temperature_k`` in Kelvin),
``use_symmetry``, ``max_scf_iterations``, ``d_tol``, ``h_tol_ha``, ``dispersion``, ``net_charge``,
``slab_dipole_correction``, ``external_field_v_ang``, ``mix_target``, ``mixer_variant``... A misspelt name raises ``InputError`` with a suggestion
(``unknown setting 'mesh_cutof_ry'; did you mean 'mesh_cutoff_ry'?``); ``with_config`` checks its names in the
same way. The functional is checked when the calculation is built, not when it runs.

Defaults
--------

``from_structure`` and ``from_fdf`` take the settings you do not give from one table,
``jax_siesta.app.USER_DEFAULTS``, so that a script and an input file with the same explicit settings describe the
same calculation. The values are SIESTA's where the setting has the same meaning:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Setting
     - Default
     - FDF keyword
   * - ``basis``
     - ``DZP``
     - ``PAO.BasisSize``
   * - ``energy_shift_ry``
     - 0.01 Ry
     - ``PAO.EnergyShift``
   * - ``split_norm``, ``split_norm_h``
     - 0.15, same as ``split_norm``
     - ``PAO.SplitNorm``, ``PAO.SplitNormH``
   * - ``xc_functional``
     - ``LDA_PZ`` (LDA, Ceperley-Alder as parametrised by Perdew-Zunger)
     - ``XC.Functional`` / ``XC.Authors``
   * - ``mesh_cutoff_ry``, ``mesh_subdivisions``
     - 300 Ry, 2
     - ``MeshCutoff``, ``Mesh.SubDivisions``
   * - ``grid_cell_sampling``, ``grid_cell_sampling_scf``
     - ``()`` (no sampling); ``True`` (averaged in every SCF iteration)
     - ``%block Grid.CellSampling``, ``JSiesta.Grid.CellSampling.SCF`` (points as ``((0.5, 0.5, 0.5),)``, in
       fractions of the mesh cell; :ref:`egg-box`)
   * - ``k_grid``, ``k_shift``
     - Gamma point, no shift
     - ``kgrid.MonkhorstPack``
   * - ``nspin``
     - 1
     - ``Spin``
   * - ``initial_moment_mub``
     - 1 Bohr magneton per atom along z, for ``nspin`` 2, 4, 8 when no atom has a moment
     - ``DM.InitSpin``
   * - ``net_charge``
     - 0
     - ``NetCharge``
   * - ``slab_dipole_correction``, ``external_field_v_ang``
     - off; ``None`` (no field). In an input file the correction is on by default when a field is given, as in
       SIESTA
     - ``Slab.DipoleCorrection``, ``%block ExternalElectricField``
   * - ``electronic_temperature_k``, ``occupation_function``, ``mp_order``
     - 300 K, Fermi-Dirac (``"fd"``); order 1 (used with ``"mp"`` only)
     - ``ElectronicTemperature``, ``OccupationFunction``, ``OccupationMPOrder``
   * - ``fixed_spin_moment``
     - ``None`` (the moment is free)
     - ``Spin.Fix`` with ``Spin.Total``
   * - ``mixer_variant``, ``mix_target``, ``mix_weight``, ``mix_history``
     - ``tikhonov`` on the ``Hamiltonian``; weight and history chosen from the system
     - ``SCF.Mixer.Method``, ``SCF.Mix``, ``SCF.Mixer.Weight``, ``SCF.Mixer.History``
   * - ``kerker_q0sq_ry``, ``kerker_floor``
     - 0 (no preconditioner), 0
     - ``JSiesta.Mix.Kerker.q0sq``, ``JSiesta.Mix.Kerker.Floor`` (Kerker preconditioner of Hamiltonian mixing for
       metals and slabs in long cells, :doc:`troubleshooting`)
   * - ``eigensolver``, ``eigenstates``
     - ``"auto"`` (the lowest states only, LAPACK subset solver, on a CPU from 1000 basis functions; every state
       otherwise), ``None`` (occupied states plus a quarter, at least 16)
     - ``Diag.Algorithm``, ``NumberOfEigenStates`` (:ref:`eigensolver-performance`)
   * - ``d_tol``, ``h_tol_ha``, ``e_tol_ha``
     - 1e-5, 1e-5 Ha, 1e-6 Ha
     - ``SCF.DM.Tolerance``, ``SCF.H.Tolerance``, ``SCF.FreeE.Tolerance``
   * - ``max_scf_iterations``
     - 100
     - ``MaxSCFIterations``
   * - ``use_symmetry``, ``dispersion``
     - off, ``none``
     - ``JSiesta.UseSymmetry``, ``JSiesta.Dispersion``
   * - ``must_converge``
     - true
     - ``SCF.MustConverge``

A spin-polarised run (``nspin`` 2, 4 or 8) of a structure without moments therefore starts from one Bohr
magneton per atom, as SIESTA does without ``DM.InitSpin`` (the options in effect say ``default seed``); all-zero
moments of ``make_structure`` count as not given. To start from zero moments on purpose pass
``initial_moments=0`` to ``from_structure``; that gives a warning, because such a run usually converges to the
non-magnetic solution.

``SCFConfig`` itself keeps lower-level defaults (150 Ry, PBE) used by the developer API and its tests; a
``config=SCFConfig(...)`` passed to ``from_structure`` is used as it is. Before this table existed,
``from_structure`` used those values (150 Ry, PBE, zero moments): give ``mesh_cutoff_ry=150.0,
xc_functional="PBE"`` to reproduce older scripts.

``calc.settings_in_effect()`` returns every option with its value and its source (``input`` or ``default``);
``calc.run(log=print)`` prints it in the header (defaults marked ``*``) and ``<label>.json`` stores it under
``"settings"``.

``basis`` is a size name for all species or a dictionary per label; a value may also be a
:class:`~jax_siesta.species.pao_generator.SpeciesBasisSpec` with explicit radii.

.. _metals-smearing:

Metals: occupations and smearing
--------------------------------

Every state is occupied with :math:`f((\varepsilon - \mu)/\sigma)`, and the width is the electronic temperature,
:math:`\sigma = k_B T` (``electronic_temperature_k``), as in SIESTA. ``occupation_function`` selects
:math:`f`:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Setting
     - Function
     - :math:`E_0` (``energy_extrapolated_ev``)
   * - ``"fd"`` (default)
     - Fermi-Dirac; :math:`T` is a physical temperature, :math:`F` the Mermin free energy
     - :math:`(E + F)/2`
   * - ``"gaussian"``
     - Gaussian smearing (Methfessel-Paxton of order 0)
     - :math:`(E + F)/2`
   * - ``"mp"``, ``mp_order=N``
     - Methfessel-Paxton of order :math:`N` (default 1); occupations below zero and above one
     - :math:`(E + (2N+1)F)/(2N+2)`, e.g. :math:`(E + 3F)/4`
   * - ``"cold"``
     - Cold smearing (Marzari-Vanderbilt); occupations never negative, up to 1.083
     - :math:`(E + 2F)/3`

For each function the generalised entropy :math:`S` makes :math:`F = E - \sigma S` stationary in the
occupations, so the forces and the stress are derivatives of :math:`F` (``free_energy_ev``) for all of them,
and the term :math:`-\sigma S` (``energies_ev["entropy_term"]``) can be positive for Methfessel-Paxton and cold
smearing. :math:`E_0` follows from :math:`dF/d\sigma = -S`: if :math:`F - E_0` grows as :math:`\sigma^p`, then
:math:`E_0 = (E + (p-1)F)/p`, with :math:`p = 2` for Fermi-Dirac and Gaussian, :math:`2N+2` for
Methfessel-Paxton and 3 for cold smearing. The formula and the exponents are checked on a model metal in
``tests/test_occupations.py``. :math:`E_0` is an estimate of the energy at zero width, not a variational
energy: compare :math:`E_0` between structures for energy differences, but use :math:`F` with the forces (a
relaxation, a fit of :math:`E(V)` against the stress). In the report :math:`E_0` is the line ``E(sigma->0)``.

Guidance (the numbers are from ``tests/test_occupations.py``, simple cubic H with a 20^3 k-mesh, widths from
0.05 to 0.3 eV): the Fermi-Dirac free energy moved by 56 meV over that range and its :math:`E_0` by 1.0 meV;
:math:`E_0` with Methfessel-Paxton order 1 moved by 0.13 meV and with cold smearing by 0.30 meV, both below
the k-sampling error of that mesh. So for a metal

* use ``"mp"`` (order 1) or ``"cold"`` with a width of 0.1 to 0.3 eV and report :math:`E_0`; the width only
  makes the Brillouin-zone sum converge with fewer k-points, it is not a temperature;
* converge the k-mesh at that width: the width does not remove the k-sampling error, it makes it smaller and
  smoother; check :math:`E_0` at two widths;
* Methfessel-Paxton occupations are not physical (negative ones are normal); its density of states near a gap
  can be odd, so for semiconductors and insulators keep ``"fd"`` or ``"cold"``, whose occupations are never
  negative;
* use ``"fd"`` when the electronic temperature is meant physically.

Fixed spin moment
-----------------

``fixed_spin_moment=m`` (``nspin=2`` only; SIESTA's ``Spin.Fix T`` with ``Spin.Total m``) fixes
:math:`m = N_\uparrow - N_\downarrow` in Bohr magnetons: each channel gets its own Fermi level, with
:math:`(N + m)/2` and :math:`(N - m)/2` electrons, and occupations and entropy per channel (any occupation
function). ``fermi_levels_ev`` gives both levels; ``fermi_level_ev`` (and the Fermi level of the ``.EIG``,
``.nc`` and band files) is their mean. With :math:`F(m)` the free energy at fixed moment,

.. math::

   \frac{dF}{dm} = \frac{\mu_\uparrow - \mu_\downarrow}{2},

and :math:`\mu_\uparrow - \mu_\downarrow = 2B` is the field (as an energy) that would hold the moment without
the constraint; the report prints both levels and their difference. A scan of :math:`F(m)` finds the moments of
the stable and metastable states, including states that an unconstrained SCF does not reach (the test case,
simple cubic H at 2.85 Ang, converges to the non-magnetic maximum of :math:`F(m)` from the default seed). An
input with ``Spin.Fix`` for another spin mode, a moment the electrons and orbitals cannot hold, or a magnetic
group with time-reversal operations (antiferromagnetic starting moments with symmetry on) is refused.

Running and reading results
---------------------------

.. code-block:: python

   results = calc.run()             # silent; calc.run(log=print) shows the same report as the command

``calc.run(log=print)`` prints what the ``jsiesta`` command prints: header with warnings and options in
effect, species and basis, SCF table, results, and the warnings again at the end.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Attribute
     - Meaning
   * - ``converged``, ``n_iterations``
     - SCF outcome
   * - ``energy_ev``, ``free_energy_ev``, ``energy_extrapolated_ev``
     - Kohn-Sham total energy :math:`E`, electronic free energy :math:`F = E - \sigma S` (forces and stress are
       its derivatives) and the estimate :math:`E_0` of the energy at zero smearing (see :ref:`metals-smearing`)
   * - ``energies_ev``
     - Dictionary of energy terms; with the slab dipole correction or a field also ``dipole_correction``, with a
       net charge ``madelung_correction`` and ``total_uncorrected`` (:doc:`slabs_molecules_charged`)
   * - ``dipole_e_ang``, ``dipole_debye``, ``dipole``
     - Electric dipole of the cell (Cartesian, e Ang and Debye); NaN in the components without vacuum (all NaN in
       a bulk cell). ``dipole`` is the :class:`~jax_siesta.observables.multipoles.DipoleMoment` with the vacuum
       directions and cut planes
   * - ``electrostatics``
     - The :class:`~jax_siesta.grid.electrostatics.ElectrostaticSetup` of the run: vacuum directions, slab normal
       and cut, field, net charge, Madelung correction
   * - ``forces_ev_ang``
     - ``(n_atoms, 3)`` array
   * - ``stress_ev_ang3``, ``pressure_gpa``
     - Stress tensor with SIESTA's sign; pressure is ``-trace/3``
   * - ``forces_computed``, ``with_forces_and_stress()``
     - Whether the run evaluated forces and stress; adds them to results of a run without (no new SCF)
   * - ``mulliken()``, ``overlap_populations()``, ``hirshfeld()``
     - Populations, net charges and moments per orbital, shell and atom (:doc:`analysis`)
   * - ``dos(...)``, ``pdos(...)``
     - Density of states and Mulliken-projected DOS on any Monkhorst-Pack grid (:doc:`analysis`)
   * - ``density()``, ``grid_function(name)``
     - Densities and potentials on the mesh, with ``write_cube`` and ``write_xsf`` (:doc:`analysis`)
   * - ``frontier_levels()``
     - HOMO, LUMO and gap on the SCF k-points
   * - ``fermi_level_ev``, ``fermi_levels_ev``
     - Fermi level (eV); at a fixed spin moment the mean of the two channel levels, which ``fermi_levels_ev``
       gives as ``(up, down)`` (``None`` otherwise)
   * - ``spin_moment``, ``atomic_spin_moments``
     - Bohr magnetons
   * - ``eigenvalues_ev(kpoints_frac=None)``
     - Eigenvalues at the SCF k-points or at any k-points
   * - ``band_structure(path, n)``
     - :class:`~jax_siesta.app.calculation.BandStructure` with ``plot()`` and ``band_gap_ev``
   * - ``scf_history``, ``timings``
     - Per-iteration records and wall times
   * - ``to_dict()``
     - Plain numbers for JSON
   * - ``observables``, ``scf_state``, ``basis``, ``pattern``, ``overlap``
     - The underlying objects in atomic units, for use with the :doc:`../api/index`

``run`` raises :class:`~jax_siesta.app.errors.SCFConvergenceError` when the SCF does not converge, so that a
loop (an optimiser, a scan) cannot consume forces that are not self-consistent by accident. The partial results
are attached:

.. code-block:: python

   try:
       results = calc.run()
   except js.SCFConvergenceError as err:
       partial = err.results            # Results with converged == False
   results = calc.run(must_converge=False)   # return non-converged results instead of raising

``must_converge=None`` (the default) takes ``SCF.MustConverge`` of the input file, true otherwise.

``calc.run(compute_forces_stress=False)`` stops after the energy (and the cheap analyses: Mulliken charges and
frontier levels). ``forces_ev_ang``, ``stress_ev_ang3`` and ``pressure_gpa`` then raise
``ForcesNotComputedError`` (a ``JSiestaError`` and ``RuntimeError``, importable from
``jax_siesta.app.calculation``) rather than returning ``None``, so that a script cannot use missing forces by
accident; ``to_dict()`` writes them as ``None`` with ``"forces_computed": False`` and ``write_outputs`` skips
the ``.FA`` file. ``results.with_forces_and_stress()`` evaluates them later at the converged density matrix
without a new SCF. ``None`` (the default) takes ``JSiesta.ForcesAndStress`` of the input file, true otherwise.
The forces cost a fraction of an SCF (for Si with 2 atoms, DZP, 4x4x4 k-points about 1 s of 5-6 s; see
:doc:`analysis`).
``write_outputs`` writes the forces, eigenvalues and bands of such results as ``<label>.FA.unconverged``,
``.EIG.unconverged`` and ``.bands.unconverged``.

Checking before running
-----------------------

``calc.check()`` does the set-up of a run without the SCF (compiled library, functional, closest atoms, basis,
sparse pattern, k-points, mesh) and returns a :class:`~jax_siesta.app.calculation.CheckReport` with the cell
and volume, the closest pair of atoms, orbitals, electrons, edges of the sparse pattern, k-points, mesh and
actual cutoff, Libxc and CUDA availability and a rough memory estimate (``memory_bytes``, with its formula; see
:doc:`running`). It is what ``jsiesta --check`` prints.

Errors and warnings
-------------------

All errors the interface raises on purpose derive from ``js.JSiestaError``:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Exception
     - Raised for
   * - ``InputError`` (also a ``ValueError``)
     - an input that cannot be run as written: unknown unit, malformed block, missing lattice, unknown setting
       name or functional, atoms closer than 0.2 Ang
   * - ``UnsupportedFeatureError`` (an ``InputError``)
     - SIESTA options jsiesta does not implement and likely misspelt labels; ``.labels`` lists them all
   * - ``InstallationError`` (also a ``FileNotFoundError``)
     - the compiled library is missing or cannot be loaded (also an invalid ``JSIESTA_FFI_LIB``)
   * - ``SCFConvergenceError`` (also a ``RuntimeError``)
     - ``run`` with ``must_converge``; ``.results`` holds the partial results
   * - ``NumericalBreakdownError`` (also a ``RuntimeError``)
     - the SCF broke down numerically

Warnings (labels not used, outputs not produced, close atoms, zero starting moments, missing restart files) are
emitted with ``warnings.warn`` in the category ``js.JSiestaWarning``, so they show up without ``log=print``, and
are kept in ``calc.info["warnings"]`` and in ``results.info["warnings"]`` (``results.to_dict()["warnings"]``).
Silence them with ``warnings.simplefilter("ignore", js.JSiestaWarning)``.

Writing SIESTA files from Python:

.. code-block:: python

   from jax_siesta.app import write_outputs

   write_outputs(results, "out_dir")        # .XV .DM .FA .EIG .json

Series of calculations
----------------------

``Calculation`` is immutable. ``with_config`` and ``with_structure`` return modified copies, which keeps loops
short:

.. code-block:: python

   for cutoff in (100, 150, 200, 300):
       r = calc.with_config(mesh_cutoff_ry=cutoff).run()
       print(cutoff, r.energy_ev)

   for scale in np.linspace(0.96, 1.04, 7):
       s = js.make_structure(cell0 * scale, symbols, frac, fractional=True)
       print(scale, calc.with_structure(s).run().energy_ev)

Within one Python process, functions are compiled once per set of array shapes. Changing the geometry without
changing the number of neighbours, or changing tolerances, reuses compiled code; changing the mesh, the basis
or the k-grid compiles again (a few seconds for small systems).

For relaxations, cell optimisation, equations of state, NEB or vibrations, use ASE's drivers with the
:class:`~jax_siesta.interop.ase.JSiesta` calculator (:doc:`ase`); ``Calculation.from_ase`` and ``Results.to_ase``
convert to and from ``ase.Atoms``, which also gives every structure format ASE reads and writes.

Going below the interface
-------------------------

``Calculation.run`` is a short function that chains the stages of the :doc:`../api/index` (basis, sparsity
pattern, two-centre integrals, SCF, observables). When you need access between the stages, for example to
modify the Hamiltonian or to differentiate through a stage, call them directly; the last tutorial shows how.
