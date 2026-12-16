Hybrid functionals
==================

Hybrid functionals mix a fraction of exact (Hartree-Fock) exchange into a GGA. jsiesta computes the exact
exchange with the method of HONPAS: every radial orbital is fitted with a few Gaussians and the four-centre
integrals of the fits are evaluated analytically. SIESTA 5.4.2 has no hybrid functionals. The equations are on
the theory page :doc:`../_generated/theory_hybrid_functionals`; this page is about using them.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - Four-centre route (default)
     - Local RI (``HFX.Method LocalRI``)
   * - Functionals
     - ``HSE06``, ``PBE0``, ``B3LYP`` or a Libxc hybrid id
     - ``HSE06``, ``PBE0``
   * - Spin
     - ``Spin`` none, polarized, non-collinear, spin-orbit
     - none and polarized (non-collinear and spin-orbit go through the same code but are not tested)
   * - Results
     - energies, eigenvalues, forces, stress
     - energies and eigenvalues; forces and stress are an input error
   * - Accuracy
     - the reference; against HONPAS (Si HSE06) exchange energy 0.28 meV, forces 2e-4 eV/Å (D-059)
     - molecules within 0.2 meV/atom of the four-centre route, bulk Si 4.7 meV/atom (D-094)
   * - Cost
     - grows with the number of significant integral quartets
     - 8 to 60 times faster per exchange build in the cases measured (D-094)

Input
-----

In an input file the functional is chosen with ``XC.Authors``; the options of the exact exchange are jsiesta
labels (:doc:`fdf_reference`, section *Hamiltonian*):

.. code-block:: text

   XC.Functional   GGA
   XC.Authors      HSE06            # or PBE0, B3LYP
   HFX.NumberOfGaussians   5        # Gaussians fitted to each radial orbital
   HFX.ScreeningTolerance  1e-7     # Ha: integrals whose bound times the density matrix is smaller are skipped
   HFX.PatternScale        1        # range of the density and exchange matrices, in units of the orbital overlap
   HFX.Method              FourCentre   # or LocalRI (then also JSiesta.ForcesAndStress F)

In Python the same settings are fields of :class:`~jax_siesta.core.types.SCFConfig`:

.. code-block:: python

   calc = js.Calculation.from_structure(
       structure, "pseudos", basis="DZP", xc_functional="HSE06",
       hfx_n_gauss=5, hfx_screen_tol=1e-7, hfx_pattern_scale=1.0,
   )
   results = calc.run()

   ri = calc.with_config(hfx_method="local_ri", hfx_ri_threshold=1e-4, hfx_ri_extra_threshold=1e-2)
   results_ri = ri.run(compute_forces_stress=False)

The library must be built with Libxc (``jsiesta --info`` says whether it is); the description of the functional
(fraction of exact exchange, range separation) comes from Libxc.

What the output shows
---------------------

Taking ``examples/h2o/h2o.fdf`` (water, DZP, 150 Ry, Γ) and changing ``XC.Authors`` to ``HSE06``, the report
gains one line before the first SCF iteration and one energy component:

.. code-block:: text

   jsiesta: hybrid functional: exact exchange alpha = 0, beta = 0.25, omega = 0.11 Bohr^-1; 5 Gaussians per shell, largest fit residual 2.3e-02
   ...
   jsiesta:  Exact exch. =         -23.570330

``Exact exch.`` is part of the total energy (the semilocal part of the hybrid is in ``Exch.-corr``). The fit
residual is the largest relative error of a fitted orbital; the fit is not converged with the number of Gaussians
(next section). Measured on the laptop of the performance pages (8 threads), the three runs of this input:

.. list-table::
   :header-rows: 1
   :widths: 25 18 15 14 14 14

   * - Run
     - Total energy (eV)
     - HOMO-LUMO gap (eV)
     - SCF (s)
     - Whole run (s)
     - Peak memory
   * - PBE
     - -480.980470
     - 7.940
     - 2.4
     - 8.8
     - 557 MiB
   * - HSE06, four-centre
     - -476.786144
     - 10.168
     - 20.9
     - 27.9
     - 624 MiB
   * - HSE06, local RI, no forces
     - -476.786107
     - 10.168
     - 18.0
     - 21.7
     - 455 MiB

The first SCF iteration of the hybrid runs (17.8 s four-centre, 16.9 s local RI) contains the Gaussian fit,
about 10 s for water DZP in both routes (D-094), and compilation; the other iterations took 0.33 s (four-centre)
and 0.12 s (local RI) against 0.06 s for PBE. For water the two routes agree to 0.04 meV in the total energy.

Cost
----

Exact exchange is the expensive part of a hybrid calculation, and its cost grows much faster with the system
than the rest. Time of one build of the exchange matrix, HSE06, 8 threads, laptop (D-094; the full table with
set-up time and memory is in :doc:`performance`, *Hybrid functionals: exact exchange*):

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - System
     - Four-centre build (s)
     - Local RI build (s)
   * - H\ :sub:`2`\ O DZP
     - 0.12
     - 0.014
   * - (H\ :sub:`2`\ O)\ :sub:`8` DZP
     - 104
     - 1.9
   * - Si 2 SZ, 3x3x3 k-points
     - 38.8
     - 1.3
   * - Si 8 SZ, Γ
     - 231
     - 7.8
   * - Si 2 DZP, 3x3x3 k-points, 3 Gaussians
     - 688 (screening 1e-8)
     - 11.1
   * - Si 64 SZ, Γ
     - not run
     - 63 (2.1 GB)

The SCF builds the exchange incrementally (from the change of the density matrix, in full every 8 steps; D-060),
so an iteration costs less than a full build. A complete four-centre run of a displaced Si\ :sub:`2` cell (SZ,
3x3x3 k-points, 3 Gaussians, forces and stress) took 50 s on the same laptop (D-060). Practical consequences:

* Converge the structure and the settings with the GGA first, then run the hybrid at the final geometry, starting
  from the GGA density matrix (``DM.UseSaveDM``, or ``initial_dm=`` in Python).
* For a molecule or a large cell where forces are not needed, try ``HFX.Method LocalRI`` and check the energy
  difference you care about against the four-centre route on a smaller case.
* ``python -m jax_siesta.testing.bench_hfx`` times one exchange build of a system for both routes before you
  commit to a long run (:doc:`performance`).

Accuracy settings
-----------------

``HFX.NumberOfGaussians``
   The fit is the largest approximation of the method and it is *not* converged with the number of Gaussians:
   for Si DZP the exchange energy per two-atom cell moves by +69 meV with 3 Gaussians and -25 meV with 5,
   relative to 4 (fit residual 1 to 2.5 % of the orbital norm; D-056). Compare energy differences, not absolute
   energies, between calculations with the same number of Gaussians.
``HFX.ScreeningTolerance``
   Bulk Si SZ: 1e-6 instead of 1e-12 changes the exchange energy by 0.7 meV per cell and the exchange matrix by at
   most 0.3 meV; 1e-5 by 4 and 7 meV (D-056).
``HFX.PatternScale``
   The density and exchange matrices are kept on orbital pairs that overlap (scale 1, as HONPAS). The error of
   this truncation, measured as the change of the exchange energy per cell when the range is doubled (SZ, PBE
   density matrix, 8x8x8 k-points; D-058): Si 0.14 meV (HSE06) and 2.1 meV (PBE0), diamond 1.5 and 8.3 meV.
   A larger scale helps only when the k-point mesh spans the longer range: Si HSE06 changes by 0.03 meV at 6x6x6
   k-points from scale 1 to 2, but by 14 meV and without converging at 3x3x3, where the density matrix repeats
   within the pattern (D-061). In that case a scale of 1.5 cost 1.6 times and 2 cost 3.6 times the run of scale 1
   (49, 80, 177 s, before the distance bound of D-061).
``HFX.RI.Threshold``, ``HFX.RI.ExtraThreshold``
   Pivot thresholds of the auxiliary functions of the local RI route. Tighter values do not bring the exchange
   energy of bulk Si below 2.8 meV/atom off the four-centre value (D-094).

Crystals and full-range hybrids
-------------------------------

HSE06 (screened exchange) is not restricted: the error of a coarse k-point mesh is the usual finite-size error
(D-058). PBE0 and B3LYP have full-range exchange; in a crystal the lattice sum over the density matrix on the sparse pattern is used as it is, which is
valid for insulators, and the run is refused when the density matrix repeats within the pattern, that is when the
k-point mesh is coarser than the range of the orbitals along some direction (the error message gives the
divisions needed; D-058). Small-gap systems and metals with a full-range hybrid have not been tried.

Limitations
-----------

* **Host only.** The exchange kernels run on the CPU between the compiled SCF steps, also in the GPU build.
* **Not with grid-cell sampling** (input error); symmetry-reduced runs with a hybrid are possible but not tested
  (D-056, D-061).
* **Non-collinear spin.** With a hybrid the Hamiltonian of ``Spin non-collinear`` is complex; SIESTA-format
  ``.DM`` and ``.nc`` files of ``nspin`` 4 hold four real components, so the imaginary part of the diagonal spin
  blocks is not written or read back (D-058). A Co atom with spin-orbit coupling and HSE06 at 0.005 Ha electronic
  temperature does not converge in the Hamiltonian; it does at 0.02 Ha (D-058).
* **Local RI**: no forces or stress; auxiliary functions limited to ``L = 4``; memory of the stored blocks grows
  with the number of distinct atom-pair displacements (Si 8 SZ: 475 MB; D-094).
* **Not checked against another code**: ``nspin`` 4 and 8, periodic PBE0, B3LYP in crystals, systems with ``d``
  shells. The band energies differ from HONPAS by 4 meV for Si (not explained); HONPAS prints a hybrid stress
  without the exchange term, so the stress is checked by finite differences of the energy only (D-059).

How it is validated
-------------------

* Four-centre integrals against PySCF/libcint to 1e-10 for all shell types to ``l = 3`` and two with ``l = 4``
  (``tests/test_eri.py``); the exchange matrix of water against PySCF to 1e-9 (``tests/test_hfx.py``). PySCF is a
  development dependency (``requirements-dev.txt``); without it these tests skip.
* Identities: a cell against its supercell, k-points against the supercell, Kohn-Sham against Harris energy;
  forces and stress against finite differences of the exchange energy at fixed density matrix (1e-7) and of the
  total energy (``tests/test_hfx_scf.py``).
* The hybrid SCF against HONPAS for Si HSE06 with the same orbitals and Gaussians
  (``test_hse06_silicon_against_honpas``, and the local RI route in ``tests/test_hfx_local_ri.py``). These need a
  HONPAS binary (key ``honpas_bin``) and take several minutes; see :doc:`../development/validation_runs`.
