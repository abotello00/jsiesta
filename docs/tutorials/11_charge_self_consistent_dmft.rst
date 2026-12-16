11. Charge self-consistent DFT + DMFT with TRIQS
================================================

This is a worked example, not a notebook: it needs `TRIQS <https://triqs.github.io>`_ with its CTHYB solver, MPI
and a few hours on a compute node, so the numbers and figures below come from one recorded run. Everything needed
to repeat it is in ``examples/dmft`` of the repository.

.. note::

   The recorded run was made on 2026-12-03 (commit c7c6c6a) and has not been repeated since. The generated
   bases changed afterwards (decisions D-080 to D-094; total energies of generated bases moved, H\ :sub:`2`\ O by
   about +22 meV and V by about +100 meV per atom), and the ``PAO.Basis`` block of ``srvo3.fdf`` was rewritten
   for the stricter parser of D-092 (explicit Sr 5p and V 4p shells instead of ``P`` on the s shells). The
   Kohn-Sham step 0 alone (``csc_dft_step.py`` without ``--interaction``, laptop, 2026-12-15, commit 190a2a9)
   now gives a ``t2g`` band width of 2.5471 eV (recorded: 2.5500 eV) and a Fermi level of -4.4550 eV
   (recorded: -4.9327 eV; the absolute levels moved for every system, by -0.41 eV for the silicon of tutorial 4).

:doc:`Tutorial 10 <10_effective_model>` derived a lattice model of SrVO\ :sub:`3` from a Kohn-Sham calculation:
three ``t2g`` orbitals, their hopping integrals and their screened interaction. Here the model is solved with
dynamical mean-field theory (DMFT), and the result is fed back into the Kohn-Sham calculation until both agree.
No parameter of the model is chosen by hand: the interaction comes from the constrained random phase
approximation (cRPA).

**You will learn** what the two codes exchange, how to run the cycle, which checks tell you that it is set up
correctly, and how to read its convergence.

Why a cycle
-----------

The interaction moves electrons between the Bloch states of the target bands. That changes the electron density,
and the Kohn-Sham potential was built from the old density. A *one-shot* calculation ignores this: it solves the
model of the Kohn-Sham bands once. A *charge self-consistent* calculation repeats the Kohn-Sham step with the
density of the interacting model, which gives new bands, a new model and a new density, until nothing changes.
The equations are in :doc:`../_generated/theory_rpa_downfolding` (section *theory.charge_self_consistency*).

.. list-table::
   :header-rows: 1
   :widths: 6 20 74

   * - Step
     - Code
     - What happens
   * - 0
     - jsiesta
     - Kohn-Sham calculation. The target bands are rotated to localised orbitals; the model Hamiltonian
       ``h_k`` and the Kohn-Sham occupation matrices are written on the k-mesh of the SCF cycle. Once: the cRPA
       interaction.
   * - 1
     - TRIQS
     - DMFT iterations on the fixed Kohn-Sham bands until the self-energy is converged. This is the one-shot
       result. The step writes ``delta_n_k``: the occupation matrices of the interacting model minus the
       Kohn-Sham ones.
   * - 2
     - jsiesta
     - ``delta_n_k`` is turned into a correction of the density matrix, which is added to the density matrix
       of every SCF iteration. The Kohn-Sham potential is converged for the corrected density, and the new model
       is written.
   * - 3
     - TRIQS
     - One DMFT iteration on the new bands, starting from the last self-energy; a new ``delta_n_k``.
   * -
     -
     - Steps 2 and 3 are repeated until the correction stops changing.

The two codes run in different environments and only exchange files, so neither needs the other installed.

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - File
     - Written by
     - Content (eV)
   * - ``srvo3.downfold.h5``
     - jsiesta, once
     - Interaction of the model, in the index order of TRIQS (tutorial 10)
   * - ``srvo3.subspace.h5``
     - jsiesta, each step
     - ``h_k``, ``occupations_k`` (one spin), ``fermi_level``, ``temperature``, ``n_electrons``
   * - ``srvo3.dmft_out.h5``
     - TRIQS, each step
     - ``delta_n_k``, and for inspection ``sigma_iw``, ``mu``, ``quasiparticle_weight``, ...
   * - ``dmft_state.h5``
     - TRIQS
     - Self-energy and chemical potential, kept between steps
   * - ``csc_history.dat``
     - jsiesta
     - One line per Kohn-Sham step: energy, Fermi level, band width, changes since the last step

The input
---------

``examples/dmft/srvo3/srvo3.fdf`` is an ordinary input file with a down-folding block. The lines that matter for
the cycle are

.. code-block:: text

   ElectronicTemperature 0.025 eV    # must be 1/beta of the DMFT step
   %block kgrid.MonkhorstPack        # the DMFT step uses this mesh
     8  0  0  0.0
     0  8  0  0.0
     0  0  8  0.0
   %endblock kgrid.MonkhorstPack

   %block Downfold.Orbitals          # atom, l, m: the xy, yz and xz orbitals of vanadium
     2  2 -2
     2  2 -1
     2  2  1
   %endblock Downfold.Orbitals
   Downfold.Bands          21 23     # the three t2g bands
   Downfold.kgrid          6 6 6     # mesh of the cRPA interaction
   Downfold.Cutoff         20 Ry
   Downfold.DensityCutoff  120 Ry

The basis is an explicit ``PAO.Basis`` block (92 orbitals) and the functional is PBE.

Running it
----------

Each environment is described by a small shell file that the driver script sources:

.. code-block:: bash

   cat > env_jsiesta.sh <<'EOF'
   source /path/to/jsiesta-venv/bin/activate      # jsiesta with h5py
   export OMP_NUM_THREADS=24
   EOF
   cat > env_triqs.sh <<'EOF'
   source /path/to/triqs/share/triqs/triqsvars.sh  # TRIQS 3.3 with CTHYB
   export OMP_NUM_THREADS=1
   EOF

   MPIRUN="mpirun -np 24" examples/dmft/run_cycle.sh \
       examples/dmft/srvo3/srvo3.fdf examples/pseudos 12 10 run1

The arguments are the input file, the directory of the pseudopotentials, the number of DMFT iterations on the fixed
Kohn-Sham bands, the number of charge cycles, and the working directory. Settings are passed as environment
variables: ``BETA`` (40 per eV), ``CYCLES`` (Monte Carlo cycles per MPI rank, 200000), ``MIX`` (fraction of the
new density correction, 0.7), ``DMFT_PER_CSC`` (DMFT iterations per charge cycle, 1) and ``INTERACTION=0`` to reuse
an existing ``srvo3.downfold.h5``. The script can be started again in the same directory and continues where it
stopped.

.. note::

   Start the DMFT step with ``mpirun``. Under ``srun`` TRIQS does not detect MPI and every rank runs its own
   serial calculation.

The two steps can also be run by hand, which is the way to adapt the cycle to another solver:

.. code-block:: bash

   python examples/dmft/csc_dft_step.py srvo3.fdf --pseudo-dir examples/pseudos --workdir run1 --interaction
   mpirun -np 24 python examples/dmft/triqs_dmft_step.py --model run1/srvo3.downfold.h5 \
       --subspace run1/srvo3.subspace.h5 --state run1/dmft_state.h5 --out run1/srvo3.dmft_out.h5 \
       --beta 40 --iterations 12
   python examples/dmft/csc_dft_step.py srvo3.fdf --pseudo-dir examples/pseudos --workdir run1

In Python the Kohn-Sham step is three calls:

.. code-block:: python

   from jax_siesta.downfold import correlated_subspace, read_occupation_change

   subspace = correlated_subspace(results, orbitals, bands)       # results of the previous step
   subspace.write("srvo3.subspace.h5")                             # ... the solver runs ...
   correction = subspace.density_matrix_correction(read_occupation_change("srvo3.dmft_out.h5"))
   results = calc.run(dm_correction=correction)

Check the set-up first
----------------------

With a zero self-energy and the same temperature on both sides, the model has the Kohn-Sham occupations and the
occupation change must vanish. ``--solver none`` does this without a Monte Carlo run:

.. code-block:: bash

   python examples/dmft/triqs_dmft_step.py --solver none --model ... --subspace ... --state s.h5 --out o.h5

It prints the largest ``|delta n(k)|`` and the chemical potential. For SrVO\ :sub:`3` we measured 9.8e-13 and a
chemical potential equal to the Kohn-Sham Fermi level. A value far from rounding level means that the
temperatures differ or that the files do not belong together.

The recorded run
----------------

One node with 24 cores, TRIQS 3.3.1, 2 h 56 min in total. Of this, 2 h is the cRPA interaction of step 0, about
20 s each DMFT iteration and 45 to 80 s each Kohn-Sham step of the cycle.

**Step 0.** The model on the 6 x 6 x 6 mesh has a largest hopping integral of -0.263 eV and orbital spreads of
1.98 Å\ :sup:`2`. The cRPA interaction is ``U`` = 3.59, ``U'`` = 2.60 and ``J`` = 0.47 eV (bare: 15.85, 14.56
and 0.61 eV). The solver uses the Kanamori Hamiltonian with these three numbers.

**Step 1.** The first figure shows the DMFT iterations. The number of electrons on the impurity starts at 0.42
and approaches the one electron of the model; the quasiparticle weight ``Z`` settles near 0.58. The average sign
of the Monte Carlo sampling is 1. The static part of the self-energy is 2.147 eV, and the Hartree-Fock expression
with the measured occupation gives 2.151 eV, which checks that the interaction enters the solver as intended.

.. figure:: figures/dmft_iterations.png
   :width: 85%
   :alt: Impurity occupation and quasiparticle weight at each of the 22 DMFT iterations.

   Impurity occupation and quasiparticle weight at every DMFT iteration. Iterations 1 to 12 use the Kohn-Sham
   bands; from iteration 13 on, each one follows a Kohn-Sham step with the corrected density.

**Steps 2 and 3.** The occupation change of the first DMFT result is large for single k-points (up to 0.25) and
carries no net charge. The second figure shows what the Kohn-Sham calculation makes of it.

.. figure:: figures/charge_cycle.png
   :width: 85%
   :alt: Change of the density-matrix correction and of the model Hamiltonian, and band width, at each charge cycle.

   Convergence of the charge cycle, from ``csc_history.dat``.

The change of the density-matrix correction between cycles falls from 4.8e-2 to 1.8e-4 in five cycles and then
stays between 2e-4 and 1.4e-3. The model Hamiltonian changes by about 0.1 meV per cycle at the end. We take this
floor to be the statistical noise of the Monte Carlo solver; it was not tested by changing the number of Monte
Carlo cycles. The SCF of each step starts from the last density matrix and needs 10 iterations in the first cycle
and 3 at the end.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - Kohn-Sham
     - One-shot
     - Charge self-consistent
   * - Width of the ``t2g`` bands (eV)
     - 2.5500
     - 2.5500
     - 2.5536
   * - Fermi level of the Kohn-Sham step (eV)
     - -4.9327
     - -4.9327
     - -4.9293
   * - Quasiparticle weight ``Z``
     - 1
     - 0.584
     - 0.582 (scatter 0.005 over the cycles)
   * - Electrons on the impurity
     -
     - 0.988
     - 0.995 to 1.003

.. figure:: figures/self_energy.png
   :width: 85%
   :alt: Imaginary part of the self-energy on the Matsubara axis for the one-shot and the charge self-consistent result.

   Imaginary part of the self-energy at the lowest Matsubara frequencies. The scatter above about 3 eV is Monte
   Carlo noise.

For this model the effect of charge self-consistency is small: the bands widen by 3.6 meV and the self-energy does
not change within its noise. That is the expected kind of result when the model contains only one set of
equivalent orbitals, because the interaction then moves electrons between k-points of the same bands but not
between different kinds of orbitals. The example shows that the machinery works; a material where the
correction matters needs the items of the next section.

What this example does not do
-----------------------------

* **No total energy.** The energy in ``csc_history.dat`` is the Kohn-Sham functional of the corrected density.
  The interaction energy of the model and its double counting are not added.
* **No double counting.** With all orbitals of the model correlated and equivalent, an orbital-independent
  double-counting potential only shifts the chemical potential. A model with inequivalent orbitals, such as a
  ``d``-``p`` model, needs a double-counting term, which is not implemented.
* **Separated bands, no spin polarisation.** The target bands must be separate from all others in band index.
* **Forces and stress** of a Kohn-Sham step with a density correction are not derivatives of its energy.
* **No reference.** The cycle was checked by identities (the zero self-energy check above, and a test with a
  "solver" whose fixed point is known, ``tests/test_downfold_charge.py``), not against another charge
  self-consistent code. The DMFT loop is converged to the Monte Carlo noise, not beyond.

Figures
-------

``examples/dmft/plot_cycle.py run1 srvo3 figures`` makes the three figures of this page from the files of a run.

Exercises
---------

1. Run the zero self-energy check with ``--beta 20``. How large is the occupation change, and why is it not zero?
2. Repeat the cycle with ``MIX=1.0``. Does it still converge, and in how many cycles?
3. Scale the interaction with ``--u-scale 1.5`` in the DMFT step. How do ``Z`` and the change of the band width
   respond?
4. Increase ``CYCLES`` by a factor of four. By how much should the floor of the first panel of the second figure
   drop if it is Monte Carlo noise?
