Analysis of a converged calculation
===================================

After the SCF, jsiesta can analyse the converged density matrix and Hamiltonian: populations and charges,
the band gap, the density of states and its projections, and fields on the real-space mesh. The cheap
analyses are always done; the others only when asked for.

.. list-table::
   :header-rows: 1
   :widths: 24 30 22 24

   * - Analysis
     - Python
     - Input file
     - Files
   * - Mulliken charges of the atoms, frontier levels
     - ``results.mulliken()``, ``results.frontier_levels()``
     - always (report, ``.json``)
     - ``<label>.json``
   * - Mulliken per orbital, bond overlap populations
     - ``results.mulliken()``, ``results.overlap_populations()``
     - ``WriteMullikenPop 1`` / ``2``
     - report
   * - Hirshfeld charges
     - ``results.hirshfeld()``
     - ``WriteHirshfeldPop T``
     - report, ``.json``
   * - DOS and projected DOS
     - ``results.dos(...)``, ``results.pdos(...)``
     - ``%block ProjectedDensityOfStates``
     - ``.DOS``, ``.PDOS``, ``.pdos.json``
   * - Densities and potentials on the mesh
     - ``results.density()``, ``results.grid_function(name)``
     - ``SaveRho``, ``SaveDeltaRho``, ``SaveElectrostaticPotential``, ``SaveNeutralAtomPotential``,
       ``SaveTotalPotential``
     - ``.RHO.cube``, ``.DRHO.cube``, ``.VH.cube``, ``.VNA.cube``, ``.VT.cube``

All of them use the output density matrix of the last SCF iteration (``results.scf_state.dm_out``, the one
of the final energy and the forces) and the Hamiltonian of the last iteration. They are checked by identities
within jsiesta (``tests/test_populations.py``, ``tests/test_dos.py``, ``tests/test_cube.py``), not against
numbers printed by SIESTA.

Mulliken populations
--------------------

The population of orbital :math:`\mu` is

.. math::

   q_\mu = \sum_{\nu} \sum_{\mathbf{T}} \mathrm{Re}\,[D_{\mu\nu}(\mathbf{T})\, S_{\nu\mu}(-\mathbf{T})],

summed over the orbital pairs of the sparse pattern with their periodic images; it is the charge of the
occupied states projected on :math:`\mu` with the overlap, :math:`\sum_{n\mathbf{k}} w_\mathbf{k} f_{n\mathbf{k}}
\mathrm{Re}[c^*_{\mu n}(S(\mathbf{k})c_n)_\mu]` (the test compares the two to 1e-6 electrons). The populations
add up to :math:`\mathrm{Tr}[DS]`, the number of electrons. The **net charge** of an atom is its valence
charge minus its population (positive for an atom that gave electrons away). With spin, the moments use the
same weights on the spin components: :math:`m_z = q^\uparrow - q^\downarrow` for ``nspin`` 2, and the moment
vector for ``nspin`` 4 and 8 with the convention of ``results.atomic_spin_moments``, which equals the atomic
moments of ``mulliken()`` exactly.

.. code-block:: python

   pop = results.mulliken()
   pop.atom_charges          # (n_atoms,) e
   pop.atom_populations      # (n_atoms,) electrons
   pop.atom_moments          # (n_atoms, 3) Bohr magnetons
   pop.orbital_populations   # (n_orbitals,), labels in pop.orbital_names(): "2p(m=-1) z1", ...
   pop.orbital_spin_populations   # (n_orbitals, 2): up and down
   pop.shells()              # per atom and shell (n, l, zeta)
   pop.to_dict()             # plain numbers for JSON

Every report ends with a table of the populations and net charges of the atoms (and the moments for
``nspin`` 2), and ``<label>.json`` holds them under ``"mulliken"``. SIESTA's ``WriteMullikenPop`` (or
``Charge.Mulliken.Format``) adds:

.. list-table::
   :header-rows: 1
   :widths: 12 88

   * - Level
     - Printed
   * - 0
     - the table of the atoms (always)
   * - 1
     - also the population of every orbital (with up, down or the moment vector for spin)
   * - 2
     - also the Mulliken overlap populations of pairs of atoms, per lattice vector of the pair, with the distance
       (``results.overlap_populations()``; values below 1e-4 are not printed). SIESTA prints them as a matrix
       over orbitals; the numbers are the same sums grouped by atom.
   * - 3
     - as 2, and a line saying that the orbital overlap populations of SIESTA's level 3 are not produced

``MullikenInSCF`` (populations at every SCF step) is not produced.

Hirshfeld charges
-----------------

With ``WriteHirshfeldPop T`` (``Charge.Hirshfeld``) or ``results.hirshfeld()`` the density on the mesh is
divided between the atoms in proportion to their free-atom densities,

.. math::

   Q_I = \int \rho(\mathbf{r})\, \frac{\rho^0_I(\mathbf{r})}{\sum_J \rho^0_J(\mathbf{r})}\, d\mathbf{r},

and the moments with the magnetisation density in place of :math:`\rho`. The free-atom densities
:math:`\rho^0_I` are the valence densities of the pseudopotential files, the ones behind the neutral-atom
potential, evaluated one atom at a time on the mesh. SIESTA builds them from the basis orbitals with the free
atom's occupations, so its Hirshfeld charges differ slightly from jsiesta's. The populations add up to the mesh
integral of the density (the electron count to mesh accuracy).

Frontier levels
---------------

Every report has one line with the highest occupied and lowest unoccupied levels on the **SCF k-points**, the
gap and whether it is direct (both at one k-point), with the k-points in fractions of the reciprocal lattice
vectors:

.. code-block:: text

   jsiesta: Frontier levels (8 SCF k-points): HOMO -4.4065 eV, LUMO -2.2288 eV, gap 2.1777 eV (indirect)
   jsiesta:   HOMO at k = (0.0000, 0.0000, 0.0000), LUMO at k = (0.0000, 0.0000, 0.5000); smallest direct gap 2.8538 eV at k = (0.0000, 0.0000, 0.0000)

(bulk Si with a single-zeta basis on a 2x2x2 grid, which is why the gap is large).

A state is occupied when its occupation is above one half (for Methfessel-Paxton and cold smearing, whose
occupations leave [0, 1]: when it lies below the Fermi level of its spin channel). When some state has an
occupation farther than 0.001 from both 0 and 1 the line says ``metallic or fractionally occupied`` and gives no
gap. Only the SCF
k-points are searched, so a band extremum between them is missed: use ``results.band_structure`` or a
denser ``results.dos`` for the true gap. ``results.frontier_levels()`` returns the numbers and
``<label>.json`` has them under ``"frontier_levels"``.

Density of states and projected DOS
-----------------------------------

.. math::

   g(E) = s \sum_{\mathbf{k}} w_\mathbf{k} \sum_n \delta_\sigma(E - \varepsilon_{n\mathbf{k}}), \qquad
   \delta_\sigma(x) = \frac{e^{-x^2/\sigma^2}}{\sigma\sqrt{\pi}},

with SIESTA's broadening parameter :math:`\sigma` (``broadening_ev``; the standard deviation of the Gaussian is
:math:`\sigma/\sqrt{2}`) and weights :math:`w_\mathbf{k}` that sum to one. The DOS is per cell and counts
states: :math:`s = 2` for ``nspin`` 1 (both spins in one curve, two states per band), one curve per spin with
one state per band for ``nspin`` 2, and one state per spinor band for ``nspin`` 4 and 8. Its integral over all
energies is the number of states, and up to the Fermi level the number of electrons (within the broadening).

The **projected DOS** distributes every state over the orbitals with its Mulliken weights
:math:`w_{n\mathbf{k},\mu} = \mathrm{Re}[c^*_{\mu n}(S(\mathbf{k}) c_n)_\mu]`, which add up to one, so the
PDOS summed over the orbitals is the DOS at every energy, and the PDOS of an orbital integrated up to the
Fermi level on the SCF k-points is its Mulliken population. For ``nspin`` 4 and 8 the PDOS has four
components: the charge and the projections of the magnetisation :math:`m_x, m_y, m_z` (the expectation values
of the Pauli matrices, resolved by orbital); integrated up to the Fermi level they give the Mulliken moment
of each atom.

The k-points are a full Monkhorst-Pack grid (no symmetry reduction), by default the SCF grid; a denser grid is
a non-self-consistent calculation with the converged Hamiltonian. The eigenvectors are computed
``k_batch_size`` k-points at a time, so only one batch is held in memory; the results do not depend on the
batch size.

.. code-block:: python

   dos = results.dos(k_grid=(12, 12, 12), broadening_ev=0.1)          # window E_F - 25 ... E_F + 10 eV
   dos.energies_ev, dos.values, dos.fermi_level_ev                     # absolute energies, states/eV
   dos.states_below()                                                  # electrons below E_F
   dos.plot()                                                          # needs matplotlib

   pdos = results.pdos(k_grid=(8, 8, 8), energies=np.linspace(-15, 10, 1001))
   pdos.values                              # (n_components, n_orbitals, n_energies)
   pdos.by_species()["Si"], pdos.by_l(atoms=0)["p"], pdos.select(species="O", l=1, m=0)
   pdos.to_dict()

From an input file:

.. code-block:: text

   %block ProjectedDensityOfStates
     -20.0  10.0  0.10  3001  eV          # E1 E2 sigma npoints unit (absolute energies)
   %endblock ProjectedDensityOfStates
   # or: EF -10.0 5.0 0.1 1501 eV  for energies relative to the Fermi level
   %block PDOS.kgrid.MonkhorstPack
     8 0 0 0.0
     0 8 0 0.0
     0 0 8 0.0
   %endblock PDOS.kgrid.MonkhorstPack

writes, after the run:

* ``<label>.DOS``: energy (eV) and the DOS in states/eV, SIESTA's layout: two columns for ``nspin`` 1, where
  SIESTA's DOS is **per spin** (half of ``results.dos().values``), three (up, down) for ``nspin`` 2 and five
  (``UU``, ``DD``, ``X``, ``Y``) for ``nspin`` 4 and 8, where ``UU + DD`` is the DOS, ``UU - DD`` the
  :math:`m_z` projection and ``X``, ``Y`` the :math:`m_x`, :math:`m_y` projections;
* ``<label>.PDOS``: SIESTA's XML text with ``<nspin>``, ``<norbitals>``, ``<fermi_energy>``,
  ``<energy_values>`` and one ``<orbital>`` element per orbital (``index``, ``atom_index``, ``species``,
  ``Z``, ``position`` in Bohr, ``n``, ``l``, ``m``, ``z``, ``P``) with its data columns in the same spin layout
  as ``.DOS``, the file SIESTA's ``fmpdos`` utility and ``sisl`` read (not tried with them);
* ``<label>.pdos.json``: the PDOS of ``results.pdos()`` (the jsiesta normalisation: both spins for ``nspin`` 1).

Both SIESTA layouts were written from the SIESTA 5.4.2 sources (``pdos.F90``) and are tested against their own
content (the file parses as XML and the orbitals add up to the ``.DOS`` column), not against files written by
SIESTA. ``P`` is always ``false`` because jsiesta does not record which shells are polarisation orbitals, and
SIESTA's ``<label>.PDOS.xml`` is not written. ``DOS.kgrid.MonkhorstPack`` is used when
``PDOS.kgrid.MonkhorstPack`` is absent; ``PDOS.kgrid.Cutoff`` and non-diagonal grids are not supported.

Densities and potentials on the mesh
------------------------------------

``results.grid_function(name)`` evaluates one of these functions at the mesh points
:math:`\mathbf{r} = (i_1/N_1)\,\mathbf{a}_1 + (i_2/N_2)\,\mathbf{a}_2 + (i_3/N_3)\,\mathbf{a}_3` of the run
(``results.grid_functions(*names)`` several at once, sharing the work):

.. list-table::
   :header-rows: 1
   :widths: 18 52 16 14

   * - Name
     - Definition
     - Units
     - Input label
   * - ``rho``
     - valence density :math:`\sum D_{\mu\nu}\phi_\mu\phi_\nu`; components ``up``, ``down`` for ``nspin`` 2 and
       ``total``, ``mx``, ``my``, ``mz`` for ``nspin`` 4 and 8
     - e/Bohr³
     - ``SaveRho``
   * - ``rho_atoms``
     - superposition of the free-atom valence densities (the neutral-atom density)
     - e/Bohr³
     -
   * - ``delta_rho``
     - ``rho - rho_atoms`` (total density)
     - e/Bohr³
     - ``SaveDeltaRho``
   * - ``v_hartree``
     - Hartree potential of ``delta_rho``: :math:`\nabla^2 V = -4\pi\,\delta\rho` solved by FFT with the
       :math:`\mathbf{G} = 0` term removed (mean zero). With the slab dipole correction or an external field it
       includes their saw-tooth potential (mean zero, step at the cut plane in the vacuum), as SIESTA's ``.VH``
     - Hartree
     -
   * - ``v_na``
     - neutral-atom potential: local pseudopotential plus Hartree potential of the free-atom densities, summed
       over the atoms (short ranged)
     - Hartree
     - ``SaveNeutralAtomPotential``
   * - ``v_electrostatic``
     - ``v_na + v_hartree``: the electrostatic potential of electrons and ions with the local pseudopotential
       :math:`\sum_I V^{\mathrm{loc}}_I + V_H[\rho]`, up to a constant (SIESTA's ``.VH``)
     - Hartree
     - ``SaveElectrostaticPotential``
   * - ``v_total``
     - ``v_electrostatic + v_xc``: the total local potential (SIESTA's ``.VT``); components ``up``, ``down`` for
       ``nspin`` 2, and ``scalar``, ``bx``, ``by``, ``bz`` for ``nspin`` 4 and 8 (the spinor potential is
       ``scalar + b.sigma``, with ``b`` the derivative of the exchange-correlation energy with respect to the
       magnetisation)
     - Hartree
     - ``SaveTotalPotential``

What is exported as the electrostatic potential is therefore exactly the potential SIESTA writes to ``.VH``:
not the Hartree potential of the full density alone (which jsiesta never forms, because the ions are not
point charges on the mesh) but the sum of the neutral-atom potential and the Hartree potential of
:math:`\delta\rho`. Its zero is the one of the periodic solution (the mean of ``v_hartree`` is zero); for a
work function, compare with the vacuum level of the same array. ``v_total`` contains the semilocal
exchange-correlation potential with the core density of non-linear core corrections and the rVV10 potential;
the exact exchange of hybrids and the kinetic-energy potential of a meta-GGA are not local potentials and are
not included. The arrays are not symmetrised.

For a slab with ``Slab.DipoleCorrection T`` (``slab_dipole_correction=True``) the saw-tooth potential of the
correction is part of ``v_hartree``, ``v_electrostatic`` and ``v_total``: the planar average of
``v_electrostatic`` is then flat in the vacuum on both sides of the slab and steps by :math:`4\pi p/A` at the
cut plane (``results.electrostatics.vacuum.cuts``), so the two vacuum levels give the work functions of the two
surfaces. Without the correction the vacuum potential of a polar slab has the slope :math:`4\pi p/\Omega` of
the periodic images. ``jax_siesta.grid.electrostatics.planar_average(values, axis)`` gives the planar average
(:doc:`slabs_molecules_charged`).

Dipole moment
-------------

``results.dipole_e_ang`` and ``results.dipole_debye`` give the electric dipole of the cell, computed from the
density on the mesh (:math:`\mathbf p = -\int \mathbf r\,(\rho - \rho_{\mathrm{atoms}})\,dV`, which equals
:math:`\sum_I Z_I\mathbf R_I - \int\mathbf r\rho\,dV` because every neutral atom has no dipole), along the
lattice directions with vacuum only: all three components for a molecule, the one along the normal for a slab;
NaN otherwise (in a solid the dipole of a cell depends on where it is cut). The report prints it for cells with
vacuum, ``<label>.json`` stores it under ``"dipole"`` (``null`` for undefined components) and the ASE calculator
gives the ``dipole`` property (e Ang). Water with the default DZP basis gives 1.43 D (SIESTA 5.4.2: 1.430 D for
the same input), against 1.80 D for PBE in a complete basis; see :doc:`slabs_molecules_charged`.

Each ``GridFunction`` carries its ``values`` (``(n_components, N1, N2, N3)``), ``components``, ``units``, the
cell (``cell_rows_bohr``) and the atoms, and has ``integral()``, ``write_cube(path)`` and ``write_xsf(path)``:

.. code-block:: python

   rho = results.density()
   rho.integral()                       # electrons per component
   rho.write_cube("si.RHO.cube")        # si.RHO.cube, or si.RHO.up.cube and si.RHO.down.cube for nspin 2

``write_cube`` writes Gaussian cube files in atomic units: lengths in Bohr, the voxel vectors
:math:`\mathbf{a}_i/N_i` (any non-orthogonal cell), the atoms with their atomic number and valence charge, and the
values with :math:`i_1` in the outer loop and :math:`i_3` in the inner one (one record per :math:`(i_1, i_2)`).
They are read back by ``jax_siesta.io.read_cube``, by ASE (``ase.io.cube.read_cube``) and by VESTA, VMD and
XCrySDen. ``write_xsf`` writes XCrySDen's XSF (Angstrom, the periodic grid of :math:`N+1` points per axis).

From an input file, ``SaveRho T``, ``SaveDeltaRho T``, ``SaveElectrostaticPotential T``,
``SaveNeutralAtomPotential T`` and ``SaveTotalPotential T`` write ``<label>.RHO.cube``, ``.DRHO.cube``,
``.VH.cube``, ``.VNA.cube`` and ``.VT.cube`` after the run, one file per spin component, and the report says
so, e.g. ``SaveRho: written as si.RHO.cube (cube format; SIESTA's binary .RHO is not written)``. SIESTA's
binary grid files are not written; ``SaveRhoXC``, ``SaveTotalCharge``, ``SaveIonicCharge`` and
``SaveBaderCharge`` are not produced.

Energy without forces
---------------------

When only the energy is needed (a scan, an equation of state without the stress, a screening), the forces and
stress can be skipped: ``calc.run(compute_forces_stress=False)`` or ``JSiesta.ForcesAndStress F`` in the input
file (not a SIESTA keyword). ``results.forces_ev_ang``, ``stress_ev_ang3`` and ``pressure_gpa`` then raise
``ForcesNotComputedError``; the report says ``Forces and stress were not computed``, no ``.FA`` is written and
``<label>.json`` has ``"forces_computed": false`` with ``null`` forces, stress and pressure.
``results.with_forces_and_stress()`` adds them later at the converged state, without an SCF. The ASE calculator
does this by itself: ``get_potential_energy()`` alone runs without forces, and a later ``get_forces()`` or
``get_stress()`` for the same atoms evaluates them from the stored state (a step with ``n_iterations`` 0 in
``calc.steps``).

The forces and stress are an extra pass over the mesh with automatic differentiation, so the saving is
moderate. Wall times of ``run()`` in one process after a first run of each kind (compilation done), median of
four runs on a laptop shared with other jobs (ranges in brackets):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - System
     - ``run()``
     - ``compute_forces_stress=False``
     - ``with_forces_and_stress()``
   * - Si, 2 atoms, DZP, PBE, 200 Ry, 4x4x4 (64 k-points)
     - 6.5 s (4.1-6.9); forces stage 1.4 s
     - 5.1 s (4.2-6.1); final-energy stage 0.4 s
     - 1.3 s
   * - H2O, DZP, PBE, 200 Ry, 8 Ang box, Gamma
     - 2.7 s (2.5-2.9); forces stage 0.6 s
     - 2.4 s (2.2-2.6); final-energy stage 0.14 s
     - 0.7 s

In a fresh process the first ``run()`` also compiles the force code: its force stage took 3-5 s for Si and
2-2.6 s for H2O, against 0.9 s and 0.4-0.6 s for the energy alone (two fresh processes each; see
:doc:`performance` for compilation times).
