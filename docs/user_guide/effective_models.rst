Effective models and DFT+DMFT
=============================

jsiesta can turn a converged Kohn-Sham calculation into a lattice model of a few localised orbitals per cell:
hopping integrals :math:`t(\mathbf R)` and a screened Coulomb interaction (``U``, ``U'``, ``J`` and the full
four-index integrals) from the constrained random phase approximation (cRPA). The model is written in the
formats that model solvers read, and the occupations a many-body solver finds can be fed back into the
Kohn-Sham calculation, which gives a charge self-consistent DFT+DMFT cycle with TRIQS. None of this exists in
SIESTA; the input labels are jsiesta's own.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Task
     - Input file
     - Python
   * - Hopping integrals only
     - ``%block Downfold.Orbitals``, ``Downfold.Bands``, ``Downfold.Interaction F``
     - ``results.downfold(orbitals, bands=..., interaction=False)``
   * - Hopping integrals and cRPA interaction
     - ``%block Downfold.Orbitals`` and ``Downfold.*`` (:doc:`fdf_reference`)
     - ``results.downfold(orbitals, bands=..., cutoff_ha=...)``
   * - Files for a model solver
     - written by the command: ``<label>_hr.dat``, ``<label>.downfold.h5``
     - ``model.write_hr(path)``, ``model.write_hdf5(path)``
   * - Charge self-consistent cycle with a solver
     - not available from the input file
     - ``correlated_subspace``, ``read_occupation_change``, ``calc.run(dm_correction=...)``

The method and its equations are on the theory page :doc:`../_generated/theory_rpa_downfolding`; the worked
examples are :doc:`../tutorials/10_effective_model` (SrVO\ :sub:`3`, a few minutes on a laptop) and
:doc:`../tutorials/11_charge_self_consistent_dmft` (SrVO\ :sub:`3` with TRIQS, a recorded cluster run). The
building blocks are in :doc:`../api/downfold`.

Choosing the target space
-------------------------

A model is defined by its **trial orbitals** and its **target bands**.

*Trial orbitals* are basis orbitals of the calculation, given as ``(atom, l, m)`` or ``(atom, l, m, zeta)``
with ``m`` in SIESTA's convention for real harmonics (``l = 2``: ``m = -2, -1, 0, 1, 2`` are ``xy``, ``yz``,
``z2``, ``xz``, ``x2-y2``). Atoms count from zero in Python and from one in the input file. The orbitals of the
model are the target Bloch states projected on them and orthonormalised (projected localised orbitals).

*Target bands* are chosen in one of three ways, exactly one of which must be given:

``bands`` (``Downfold.Bands``)
   Band indices of a group that is separated from all other bands *in index* at every k-point. The ``t2g`` bands
   of SrVO\ :sub:`3` overlap the ``eg`` bands in energy but are bands 21 to 23 everywhere, so they qualify.
``window_ev`` (``Downfold.Window``)
   An energy window relative to the Fermi level that contains a separated group.
``outer_bands`` (``Downfold.OuterBands``) with ``frozen_window_ev`` (``Downfold.FrozenWindow``)
   Entangled bands: the model subspace is projected out of the outer bands, and the bands inside the frozen
   window are reproduced exactly. ``method`` (``Downfold.Method``) selects how the constrained screening is
   defined for entangled bands, ``disentanglement`` (default) or ``weighted``; ``correlated``
   (``Downfold.Correlated``) restricts the interaction to some of the orbitals, for example the ``d`` orbitals of
   a ``d``-``p`` model. ``min_projection`` (``Downfold.MinProjection``) drops outer bands that do not project on
   the trial orbitals, which selects bands by symmetry (the ``pz`` bands of a layer).

What to check in the summary that both routes print: the **smallest singular value** of the projection (near
zero means a trial orbital is missing from the bands at some k-point), the **occupations** (for SrVO\ :sub:`3`
``t2g``, one electron in three orbitals), the **spreads** (small compared with the cell) and the largest hopping
integral. ``model.bands(kpoints_frac)`` diagonalises the Fourier sum of the hopping integrals: on the k-mesh of
the down-folding it gives the Kohn-Sham target bands exactly; between mesh points it interpolates.

From an input file
------------------

The ``jsiesta`` command down-folds after the SCF when the input has a ``%block Downfold.Orbitals``. A minimal
input, silicon with the four ``sp`` orbitals of the first atom spanning the four valence bands:

.. code-block:: text

   SystemLabel si
   ...                               # structure, as in examples/si_bulk
   PAO.BasisSize SZP
   XC.Functional GGA
   XC.Authors PBE
   MeshCutoff 60 Ry
   %block kgrid.MonkhorstPack
     4 0 0 0.0
     0 4 0 0.0
     0 0 4 0.0
   %endblock kgrid.MonkhorstPack
   %block Downfold.Orbitals          # atom, l, m (counted from one: atom 1)
     1 0 0
     1 1 -1
     1 1 0
     1 1 1
   %endblock Downfold.Orbitals
   Downfold.Bands   1 4
   Downfold.kgrid   2 2 2
   Downfold.Cutoff  5 Ry

The report then ends with the model (this run: 12 s and 505 MiB on a laptop with eight threads; the numbers are
not converged, they show the layout):

.. code-block:: text

   downfold: screening at 3 of 8 wavevectors (space group 227)
   downfold: 4 orbitals, k-mesh (2, 2, 2), bands 1 to 4 (separated)
   downfold: smallest singular value of the projection 0.577
   downfold:  orbital            E - E_F (eV)  occupation  spread (Ang^2)  centre (Ang)
   downfold:   1 atom1_s             -9.3270      2.0000          2.2105    0.0025   0.0033  -0.0034
   downfold:   2 atom1_py            -3.7195      2.0000          2.9559    0.0018   0.0046  -0.0048
   ...
   downfold: bare     U =   9.4021  U' =   9.0209  J =   1.5287 eV (orbital averages)
   downfold: screened U =   1.4935  U' =   1.3024  J =   0.6661 eV (orbital averages)

and writes ``si_hr.dat`` and ``si.downfold.h5`` next to the other output files. A down-folding error (for
example a band range whose size differs from the number of trial orbitals) stops the command with exit status 2. The labels,
units and defaults are in the *Down-folding* section of :doc:`fdf_reference`.

From Python
-----------

.. code-block:: python

   import jax_siesta as js

   results = js.Calculation.from_fdf("srvo3.fdf", pseudo_dir="pseudos").run()
   model = results.downfold(
       [(1, 2, -2), (1, 2, -1), (1, 2, 1)],   # V xy, yz, xz (atom 1 counted from zero)
       bands=(20, 21, 22),                     # from zero
       k_divisions=(4, 4, 4),                  # k-mesh = mesh of wavevectors of the screening
       cutoff_ha=2.0,                          # plane waves of the dielectric matrix
       interaction_vectors=[[1, 0, 0]],        # also the interaction with the neighbouring cell
   )
   print("\n".join(model.summary_lines()))
   u, u_prime, j = model.kanamori()            # Hartree; model.kanamori(False) for the bare values
   model.write_hr("srvo3_hr.dat")
   model.write_hdf5("srvo3.downfold.h5")       # needs h5py

``model`` is a :class:`~jax_siesta.downfold.model.DownfoldedModel` in Hartree and Bohr: ``hamiltonian(k)``,
``bands(k)``, ``kanamori()``, ``density_density()``, ``triqs_u_matrix()``, ``mean_field()``. Further options of
``downfold`` (all with an input-file label): ``truncation`` (the lattice vector normal to a layer, for a Coulomb
interaction cut off between periodic images), ``frequency_ha`` (screening at an imaginary frequency),
``interaction_range_bohr``, ``density_cutoff_ha``, ``closure`` (correction for the transitions a finite basis
cannot represent, on by default) and ``spreads``.

Output files
------------

``<label>_hr.dat``
   Hopping integrals in the Wannier90 format (eV; first orbital index fastest; degeneracies not divided out),
   read by many model codes. The TRIQS parser ``parse_hopping_from_wannier90_hr_dat`` takes the slower index as
   the row, so it returns the transposed matrices (the same bands).
``<label>.downfold.h5``
   Everything, in eV and Angstrom, in the layout of the TRIQS archive (complex arrays as real arrays with a last
   axis of two): cell, orbital centres and occupations, hopping integrals, the bare and screened integrals
   ``interaction/bare`` and ``interaction/screened`` in charge-density order ``[R, i, j, k, l]``, the home-cell
   array in the operator order of the TRIQS interaction Hamiltonians ``interaction/triqs/U`` (``U_ijkl = (ik|jl)``
   for :math:`c^\dagger_i c^\dagger_j c_l c_k`) with its two-index reductions, and ``mean_field`` (the Hartree
   and exchange potentials of the model, from which a solver chooses its double counting).
   :func:`~jax_siesta.downfold.model.read_downfolded_model` reads it back. Needs ``h5py``.

Both files were read with TRIQS 3.3.1 (D-071): hopping integrals to 4e-11 eV, bands of a ``TBLattice`` to
6e-10 eV, the two-index reductions to 2e-16 eV, the coefficients of ``h_int_slater`` equal to the stored direct
and exchange integrals. ``tests/fixtures/triqs/check_model_files.py`` repeats that check in any TRIQS
environment (it does not import jsiesta).

Cost and convergence
--------------------

The screening is the expensive part: one dielectric matrix per wavevector not related to another by symmetry.
Measured: tutorial 10 (SrVO\ :sub:`3`, SZP, 4x4x4, 2 Ha) about four minutes and 1.3 GB on a laptop (D-070); the
SrVO\ :sub:`3` interaction at 6x6x6 and 10 Ha with a 92-orbital basis took 2 h on 24 cores, about 6 min per
wavevector (D-072). The quantities to converge are the k-mesh, ``cutoff_ha`` and the basis, in that order for a
metal. Converged values against published ones (hand runs on a cluster, not tests):

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Case
     - jsiesta
     - Published
   * - SrVO\ :sub:`3` ``t2g`` hoppings (D-065)
     - -0.270, -0.023, -0.080 eV
     - -0.259, -0.026, -0.086 eV
   * - SrVO\ :sub:`3` ``t2g`` cRPA ``U``, ``U'``, ``J``, 8x8x8 (D-066)
     - 3.53, 2.53, 0.47 eV
     - 3.50, 2.43, 0.51 eV
   * - SrVO\ :sub:`3` ``d``-``dp``, ``U_diag``, ``t2g`` ``U_mm``, ``J_m`` (D-067)
     - 4.40, 4.21, 0.64 eV
     - 4.3, 4.0, 0.60 eV
   * - Graphene ``pz`` cRPA ``U00``, ``U01`` (D-068)
     - 9.92, 5.54 eV
     - 9.3 to 9.7, 5.3 to 5.5 eV
   * - Si dielectric constant, DZP (D-064)
     - 21.29 (21.81 with an f shell)
     - ABINIT 22.08, same pseudopotential

The automatic basis polarises V 3d and Sr 4p instead of V 4s and Sr 5s; SrVO\ :sub:`3` needs an explicit
``PAO.Basis`` block (``examples/dmft/srvo3/srvo3.fdf`` has one).

Charge self-consistent DFT+DMFT
-------------------------------

A many-body solver of the model (DMFT with TRIQS/CTHYB in the example) changes the occupations of the target
bands, and with them the electron density. The cycle feeds that change back: jsiesta converges the Kohn-Sham
potential for the corrected density, which gives new bands and a new model, until nothing changes. The two codes
only exchange files, so they can live in different environments.

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - File
     - Written by
     - Content (eV)
   * - ``<label>.subspace.h5``
     - jsiesta, each step
     - ``h_k`` (model Hamiltonian per k-point), ``occupations_k`` (Kohn-Sham occupation matrices of one spin in
       the gauge of the localised orbitals), ``kpoints``, ``k_divisions``, ``fermi_level``, ``temperature``,
       ``n_electrons``, ``spin_degeneracy``
   * - ``<label>.dmft_out.h5``
     - the solver, each step
     - ``delta_n_k``: occupation matrices of one spin of the interacting model minus the Kohn-Sham ones, shape
       ``(n_k, n_orbitals, n_orbitals)``, native complex or the TRIQS layout

The jsiesta side is three calls:

.. code-block:: python

   from jax_siesta.downfold import correlated_subspace, read_occupation_change

   sub = correlated_subspace(results, orbitals, bands)        # on the k-grid of the SCF
   sub.write("srvo3.subspace.h5")
   # ... the solver reads srvo3.subspace.h5 (and the interaction) and writes srvo3.dmft_out.h5 ...
   correction = sub.density_matrix_correction(read_occupation_change("srvo3.dmft_out.h5"))
   results = calc.run(dm_correction=correction)

``dm_correction`` is added to the output density matrix of every SCF iteration and its band-energy term to the
band energy; the energy-weighted density matrix is not corrected (D-072). ``initial_dm=`` starts the SCF from
the density matrix of the previous step (SrVO\ :sub:`3`: 10 SCF iterations in the first cycle, 2 to 4 at
the end, D-072). A solver that keeps the number of
electrons of the subspace keeps the charge of the crystal; ``density_matrix_correction`` refuses a change that
is not symmetric under :math:`\mathbf k \to -\mathbf k` or has the wrong shape.

A cycle with a "solver" whose answer is known shows the mechanics without TRIQS. Simple-cubic hydrogen (one
band) is run at 0.01 Ha; the "solver" returns Fermi occupations of the model bands at 0.04 Ha, so the fixed
point must be the ordinary calculation at 0.04 Ha (this is ``tests/test_downfold_charge.py`` in short):

.. code-block:: python

   import h5py, numpy as np
   from scipy.optimize import brentq
   import jax_siesta as js
   from jax_siesta.downfold import correlated_subspace, read_occupation_change

   def hydrogen(t_ha):
       s = js.make_structure(np.eye(3) * 2.4, ["H"], [[0.0, 0.0, 0.0]])
       return js.Calculation.from_structure(s, "examples/pseudos", basis="SZ", k_grid=(4, 4, 4),
           xc_functional="PBE", mesh_cutoff_ry=80.0, electronic_temp_ha=t_ha, d_tol=1e-8, h_tol_ha=1e-8)

   calc = hydrogen(0.01)
   results, target = calc.run(), hydrogen(0.04).run()
   for cycle in range(4):
       sub = correlated_subspace(results, [(0, 0, 0)], bands=(0,))
       e = np.linalg.eigvalsh(sub.target.hamiltonian_k())                 # model bands, Hartree
       occ = lambda mu: 1 / (1 + np.exp((e - mu) / 0.04))
       mu = brentq(lambda m: occ(m).mean() * e.shape[1] - 0.5, e.min() - 1, e.max() + 1, xtol=1e-14)
       with h5py.File("h.dmft_out.h5", "w") as f:
           f["delta_n_k"] = (occ(mu)[:, :, None] - sub.occupations_k).astype(complex)
       correction = sub.density_matrix_correction(read_occupation_change("h.dmft_out.h5"))
       results = calc.run(dm_correction=correction, initial_dm=np.asarray(results.scf_state.dm_out))
       diff = np.abs(np.asarray(results.scf_state.dm_out) - np.asarray(target.scf_state.dm_out)).max()
       print(cycle + 1, diff)

Measured (laptop, 8 s in all): the largest difference from the density matrix at 0.04 Ha is 1.3e-4 after one
cycle and 1.1e-7 after two, and the energies agree to 1e-6 eV.

With TRIQS, ``examples/dmft`` has the two steps as scripts (``csc_dft_step.py`` in the jsiesta environment,
``triqs_dmft_step.py`` in the TRIQS one) and ``run_cycle.sh``, which alternates them;
:doc:`../tutorials/11_charge_self_consistent_dmft` runs it for SrVO\ :sub:`3` and explains the settings. Two
conditions must hold: the electronic temperature of the input is ``1/beta`` of the DMFT step, and the k-mesh of
the model is the k-grid of the SCF. ``triqs_dmft_step.py --solver none`` checks both: with a zero self-energy the
occupation change must vanish (measured 9.8e-13 for SrVO\ :sub:`3`, D-072).

Recorded result (SrVO\ :sub:`3` ``t2g``, 8x8x8, 0.025 eV, TRIQS 3.3.1, 24 cores, 2 h 56 min of which 2 h for the
interaction; D-072): cRPA ``U``, ``U'``, ``J`` 3.59, 2.60, 0.47 eV; quasiparticle weight ``Z`` 0.584 one-shot
and 0.582 (scatter 0.005) charge self-consistent; ``t2g`` band width 2.5500 eV to 2.5536 eV. The change of the
density correction between cycles falls from 4.8e-2 to 1.8e-4 in five cycles and then stays between 2e-4 and
1.4e-3, taken to be Monte Carlo noise (not tested by changing the number of cycles). For a model of equivalent
orbitals the effect of charge self-consistency is small, as expected.

Limitations
-----------

* **Spin.** The driver, ``correlated_subspace`` and the cycle refuse spin-polarised and spinor calculations
  (``NotImplementedError``). Spin-resolved screening exists in the building blocks (one response per spin,
  D-069), not in the driver.
* **Occupations.** Down-folding needs Fermi-Dirac occupations.
* **Separated bands for the cycle.** ``correlated_subspace`` takes separated bands only; entangled bands work for
  the one-shot model but not in the charge cycle.
* **No total energy of DFT+DMFT.** The energy of a Kohn-Sham step with a correction is the Kohn-Sham functional
  of the corrected density; the interaction energy of the model and its double counting are not added. Forces and
  stress of such a step are not derivatives of an energy.
* **No double counting.** With all orbitals correlated and equivalent, an orbital-independent double counting
  only shifts the chemical potential; a ``d``-``p`` model would need one, which is not implemented.
* **Long-wavelength term.** The :math:`\mathbf q \to 0` term of the interaction is for cubic cells only (one
  direction, no wings, D-066). The weighted method does not converge with the mesh for the SrVO\ :sub:`3`
  ``d``-``dp`` model (D-067).
* **Command line.** The charge cycle has no input-file route: it is driven from Python or by the scripts of
  ``examples/dmft``. ``h5py`` is needed for the HDF5 files (``pip install .[hdf5]``).
* **GPU.** The plane-wave kernels run on the host; the down-folding is not measured on a GPU.

How it is validated
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part
     - Check
   * - Polarisation, dielectric matrix
     - Against ABINIT for Si, frozen in ``tests/fixtures/abinit_rpa`` (runs everywhere):
       ``tests/test_downfold_polarisation.py``, ``tests/test_downfold_spin_frequency.py``
   * - Target space, interaction
     - Identities in ``tests/test_downfold_target.py``, ``test_downfold_entangled.py``,
       ``test_downfold_interaction.py``, ``test_downfold_layer.py``; published SrVO\ :sub:`3` and graphene values
       by hand on a cluster (table above)
   * - Driver and files
     - ``tests/test_downfold_model.py`` (driver against its building blocks, files read back by independent
       readers, TRIQS index order through a mean-field energy); needs ``h5py``
   * - Files read by TRIQS
     - ``test_triqs_reads_the_files`` is skipped unless TRIQS is importable in the same environment as jsiesta,
       which has not happened yet; the same check was run by hand with TRIQS 3.3.1 (D-071)
   * - Charge self-consistency
     - ``tests/test_downfold_charge.py::test_cycle_with_a_known_answer`` (above; needs ``h5py``); the SrVO\ :sub:`3`
       cycle with TRIQS by hand (D-072). No comparison with another charge self-consistent code.

What each of these proves, and how to repeat the runs that need TRIQS or a cluster, is described in
:doc:`../development/validation_runs`.
