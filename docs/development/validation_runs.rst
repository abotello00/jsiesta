Validation outside the default test run
=======================================

``make test`` on a workstation, and the continuous integration, run the tests whose references are in the
repository. Some comparisons need more: a program that is not a dependency (SIESTA builds, HONPAS, TRIQS, ABINIT,
Quantum ESPRESSO), an optional Python package, a GPU, or hours on a cluster. This page lists them, says what each
one proves, and how to repeat it. The status of every feature with the test that supports it is on the Features
page and in :doc:`../_generated/dev_status`.

Routes of validation
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Route
     - Meaning
     - Where it runs
   * - Live external reference
     - The test runs the other program
     - Where the program is configured (``tests/external_refs.local.toml`` or ``JSIESTA_<KEY>``); skipped
       otherwise, fatal with ``make test-refs``
   * - Frozen reference
     - The other program's run is stored in the repository and replayed (``@pytest.mark.frozen_reference``,
       :doc:`contributing`); also ABINIT and Quantum ESPRESSO data under ``tests/fixtures``
     - Everywhere, CI included
   * - By hand
     - A recorded run outside the test suite, usually on a cluster; the numbers are in ``logs/DECISIONS.md``
     - Not repeated automatically
   * - Self-consistency
     - Identities, finite differences, round trips within jsiesta
     - Everywhere
   * - Optional package
     - The test skips when the package is missing (``pytest.importorskip``)
     - Where the package is installed

A green run with skipped references has not validated the physics those references cover: read the skip list at
the end of the pytest summary.

Optional Python packages
------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Package
     - Tests that skip without it
     - Installed by
   * - ``h5py``
     - ``test_downfold_model.py``, ``test_downfold_charge.py`` (whole files)
     - ``pip install .[hdf5]``; in ``requirements-dev.txt``
   * - ``triqs``
     - ``test_downfold_model.py::test_triqs_reads_the_files``
     - not installable with pip; see *TRIQS* below
   * - ``pyscf``
     - the PySCF comparisons of ``test_eri.py`` and ``test_hfx.py`` (integrals and exchange matrix)
     - ``requirements-dev.txt``
   * - ``dftd3``
     - ``test_dispersion.py`` (the whole file, the rVV10 tests included)
     - ``pip install .[dispersion]``; in ``requirements-dev.txt``
   * - ``ase``
     - ``test_ase_interface.py``, two tests of ``test_dipole.py``
     - ``pip install .[ase]``; in ``requirements-dev.txt``
   * - ``pybobyqa``
     - ``test_basis_grad.py::test_bobyqa_lowers_the_basis_enthalpy_of_silicon``
     - ``pip install .[bobyqa]`` (not in ``requirements-dev.txt``)
   * - ``netCDF4``
     - the ``.nc`` tests of ``test_siesta_files.py``
     - ``pip install .[netcdf]``; in ``requirements-dev.txt``

The CI job installs ``.[ase]`` only and runs a few test files plus every test marked ``frozen_reference``, so the
down-folding and hybrid-functional tests, and most of the self-consistency tests, run only in a local ``make test``
with ``requirements-dev.txt``.

External programs
-----------------

Keys of ``tests/external_refs.toml``; set them in ``tests/external_refs.local.toml`` (git-ignored) or as
``JSIESTA_<KEY>``.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Key
     - What it is and which tests use it
     - Without it
   * - ``siesta_bin``
     - SIESTA 5.4.x: ``test_siesta_parity.py``, ``test_siesta_parity_cases.py``, ``test_na_pair_exact.py``,
       ``test_dispersion.py::test_d3_matches_siesta``, ``test_siesta_files.py``, ``test_basis_enthalpy.py``,
       the frozen cases of ``test_charged_cells.py``, ``test_dipole.py``, ``test_occupations.py`` and others
     - frozen replay where a run is stored; skip otherwise
   * - ``siesta_sym_bin``
     - SIESTA of the ``siesta_spglib_full_impl`` branch (native symmetry): symmetry parity tests
     - reference cache (``make refs-cache``) or skip
   * - ``siesta_mgga_bin``, ``pr_mgga_tests_dir``
     - SIESTA of the ``pr_mgga`` branch and its test inputs: meta-GGA, non-collinear and spin-orbit parity
       (``test_mgga_soc.py::test_pr_mgga_si_bulk_noncol_and_soc_parity``)
     - reference cache or skip
   * - ``siesta_pseudos_dir``, ``pseudodojo_sr_pbe_dir``, ``pseudodojo_fr_pbe_dir``, ``co_pilot_dir``
     - pseudopotential sets and the Co pilot run used by the parity tests (the fully relativistic set by
       ``test_fully_relativistic_psml_below_nspin8_matches_siesta``)
     - skip
   * - ``honpas_bin``
     - HONPAS: ``test_hfx_scf.py::test_hse06_silicon_against_honpas``,
       ``test_hfx_local_ri.py::test_hse06_silicon_with_local_ri_against_honpas``
     - skip
   * - ``siesta_doc_index``
     - index of a SIESTA source tree for the knowledge graph (``test_phase0.py``)
     - skip

**HONPAS (hybrid functionals, D-059).** Build HONPAS (SIESTA 5 based, PSML and Libxc 7 in the build used), set
``honpas_bin`` and run

.. code-block:: bash

   .venv/bin/python -m pytest -q -rfEs tests/test_hfx_scf.py::test_hse06_silicon_against_honpas \
       tests/test_hfx_local_ri.py::test_hse06_silicon_with_local_ri_against_honpas

The test makes both codes evaluate the same functional: jsiesta reads the orbitals HONPAS writes, HONPAS reads
jsiesta's Gaussian fit (``%block NAO2GTO``) and keeps the numerical orbitals outside the exchange. Expected (Si\
:sub:`2` with a displaced atom, SZ, 3x3x3 k, 100 Ry, 3 Gaussians): exact-exchange energy 0.28 meV apart, hybrid
part of the total energy 0.24 meV, of the largest force 2e-4 eV/Å, band extrema 4 meV (gap 1.967 against 1.971
eV); local RI 9.8 meV in the exchange energy (D-094). About 400 s, most of it in HONPAS on one core. HONPAS's
printed hybrid stress lacks the exchange term, so the stress is checked by finite differences instead.

**SIESTA branches.** ``siesta_spglib_full_impl`` and ``pr_mgga`` are SIESTA development branches. Their runs can be replayed on a machine without them from a reference cache
(``make refs-cache`` on a machine with the binaries, then ``JSIESTA_SIESTA_REF_CACHE``); the cache is not in the
repository. The tests have not been replayed on the GPU against such a cache.

GPU
---

``tests/test_phase3_cuda.py`` compares the CUDA kernels (orbital-grid operations and their adjoints, device
LDA/GGA exchange-correlation, plans resident, streamed and streamed without pinning) with the CPU path of jsiesta,
not with another code. It skips unless the library was built with CUDA and a GPU is visible.

Last run: commit ``190a2a9`` on one NVIDIA A100 (Snellius jobs 30625541, 30625542 and 30633810; D-096).

- The CUDA build, including the grid and local-RI sources, gives no warnings. ``test_phase3_cuda.py`` and the
  profiling tests: 28 of 28. The tests of the device paths (with the partial-spectrum solver): 85 of 85.
- Seven complete calculations run on the CPU and on the GPU of the same node (Si with k-points, H\ :sub:`2`\ O,
  spin-polarised O\ :sub:`2`, bcc V with smearing and with the Kerker preconditioner, grid-cell sampling, a water
  layer with the slab dipole correction) agree to 3e-12 eV and 3e-11 eV/Å, except the slab, whose forces agree
  to 5e-7 eV/Å, the level of its convergence (13 against 18 iterations).
- The frozen SIESTA references pass on the GPU (26 tests).
- Of the rest of the suite, eight tests failed on the GPU and pass on the CPU of the same node: six compare two
  runs bit for bit, which the CUDA mesh kernels do not guarantee (they accumulate with atomics); one calls an FFI
  test function that has no CUDA registration; one starts a subprocess that could not import the package.

To repeat on Snellius (partition ``gpu_a100``). Load the modules one per line; several names in one
``module load`` fail without a message on the login nodes:

.. code-block:: bash

   module load 2024
   module load CUDA/12.6.0
   module load Python/3.12.3-GCCcore-13.3.0
   module load libxc/6.2.2-GCC-13.3.0
   python -m venv .venv
   .venv/bin/pip install "jax[cuda12]==0.12.1" jaxlib==0.12.1 numpy==2.2.6 scipy==1.15.3 spglib==2.8.0 \
       lxml pytest h5py pyscf ase netCDF4 psutil jaxtyping Py-BOBYQA matplotlib scikit-build-core mcp

Build inside the job, with the CUDA module loaded (it supplies ``nvcc``):

.. code-block:: bash

   LIBXC_ROOT=$EBROOTLIBXC cmake -S cpp -B cpp/build -DJSIESTA_ENABLE_CUDA=ON -DJSIESTA_USE_LIBXC=ON \
       -DPython3_EXECUTABLE=$PWD/.venv/bin/python
   cmake --build cpp/build -j 18

Then take the CUDA module out of the library path before running anything. jaxlib must load the CUDA libraries of
its pip packages only; with the module's libraries on ``LD_LIBRARY_PATH`` every dense diagonalisation fails with
``gpusolverDnCreate failed: cuSolver internal error``:

.. code-block:: bash

   export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/software/CUDA/' | paste -sd: -)
   export JAX_ENABLE_X64=True XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 OMP_NUM_THREADS=18
   .venv/bin/python -m jax_siesta --info
   .venv/bin/python -m pytest -q -rfEs tests/test_phase3_cuda.py

Tests that start subprocesses which also use the GPU need ``XLA_PYTHON_CLIENT_PREALLOCATE=false``.

The A100 timings against SIESTA (``measured-sizes`` on the Features page) are hand runs on Snellius recorded in
``docs/design/known_bottlenecks.md`` (section 9) and in the decisions D-036 to D-048. They were taken with jax
0.12.1, the version of ``requirements-dev.txt`` since D-097. With jax 0.4.38 the first force call of a run compiles about twice as slowly (64 Si atoms:
first-geometry forces and stress 2.0 times the recorded time, cold total 1.25 to 1.3 times); with jax 0.12.1 commit
``190a2a9`` is faster than the tree the numbers were recorded with (cold total 16.0 against 18.2 s at 64 atoms,
63.2 against 98.4 s at 512).

Hand runs on a cluster
----------------------

These are recorded in ``logs/DECISIONS.md``; their scripts and outputs were kept in the developer's ``reports/``
directory, which is not part of the repository (``reports/`` is ignored by git). What is needed to repeat them is
given here or in ``examples/``.

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Comparison
     - Result
     - Decision, inputs
   * - SrVO\ :sub:`3` ``t2g`` hoppings against published values
     - -0.270, -0.023, -0.080 eV (published -0.259, -0.026, -0.086)
     - D-065
   * - SrVO\ :sub:`3` ``t2g`` cRPA, 8x8x8, automatic DZP
     - ``U`` 3.53, ``U'`` 2.53, ``J`` 0.47, ``V`` 0.76 eV (published 3.50, 2.43, 0.51, 0.65); explicit basis
       3.38, 2.39, 0.47, 0.70
     - D-066; explicit basis as in ``examples/dmft/srvo3/srvo3.fdf``
   * - SrVO\ :sub:`3` ``d``-``dp`` model, 6x6x6, disentanglement
     - ``F0`` 3.35, ``U_diag`` 4.40, ``t2g`` ``U_mm`` 4.21, ``J_m`` 0.64 eV (published 3.2 to 3.3, 4.3, 4.0,
       0.60); the weighted method does not converge with the mesh
     - D-067
   * - Graphene ``pz``, DZP, 16x16x1
     - bare ``U00`` 16.83, ``U01`` 8.77 eV (published 17.0, 8.5); cRPA 9.92, 5.54, 3.82, 3.41 eV (published 9.3
       to 9.7, 5.3 to 5.5, 3.8 to 4.1, 3.5 to 3.6)
     - D-068
   * - Model files read with TRIQS 3.3.1
     - see *TRIQS* below
     - D-071
   * - Charge self-consistent DFT+DMFT, SrVO\ :sub:`3`
     - see *TRIQS* below
     - D-072
   * - Optimised Si and SiC bases against ABINIT
     - equation of state and bands (tutorials 12 and 13, ``examples/basis_optimisation/README.md``)
     - D-078; measured before the generator change of D-080
   * - Basis optimisation timed against ``siesta-opt`` with SIESTA
     - ``examples/basis_optimisation/siesta_opt_comparison``
     - D-079, D-080
   * - Methfessel-Paxton, cold smearing and fixed spin moment against SIESTA 5.4.2
     - now frozen references (``test_occupations.py``, ``test_fixed_spin.py``)
     - D-082

TRIQS: the down-folded model and the DFT+DMFT cycle
---------------------------------------------------

**What the test suite proves without TRIQS.**
``tests/test_downfold_charge.py::test_cycle_with_a_known_answer`` (needs ``h5py``; seconds) runs the cycle of
:doc:`../user_guide/effective_models` on simple-cubic hydrogen (one band, SZ, 4x4x4 k, PBE) with a "solver" that
returns Fermi-Dirac occupations of the model bands at 0.04 Ha while the Kohn-Sham calculation runs at 0.01 Ha. The
fixed point must be the ordinary calculation at 0.04 Ha. It checks:

* the sparse density matrix rebuilt from the Bloch states of the subspace equals the SCF density matrix (1e-10),
  the subspace holds one electron, and the file written for the solver has ``h_k`` and ``temperature`` in eV and
  ``n_electrons``;
* a change of the occupations with zero trace conserves the charge of the crystal (1e-10);
* the cycle converges to the density matrix of the calculation at 0.04 Ha to 1e-6 (largest element), with the same
  Hamiltonian (1e-5 Ha) and the same Kohn-Sham energy (1e-4 eV). Recorded in the test: 0.097 at the start,
  1.1e-4 after one cycle and 5.6e-8 after two (D-072); a run of the same cycle for the user guide gave 1.3e-4 and
  1.1e-7;
* malformed corrections (wrong shape, not symmetric under :math:`\mathbf k \to -\mathbf k`) are refused.

It does **not** prove: anything about a correlated solver (the "solver" is a one-body re-occupation, so the
self-energy, the chemical potential search and the Matsubara sums of ``examples/dmft/triqs_dmft_step.py`` are not
exercised); the file exchange with TRIQS (the test writes the solver file with ``h5py``); more than one orbital,
entangled bands or spin; a total energy of DFT+DMFT; the double counting.

**What needs TRIQS.**

1. ``tests/test_downfold_model.py::test_triqs_reads_the_files``: the hopping parser, the archive and
   ``h_int_slater`` applied to files written by jsiesta. It needs jsiesta, ``h5py`` and TRIQS in the *same*
   environment and has never run, because no environment so far had both. Where one exists:

   .. code-block:: bash

      python -m pytest -q -rfEs tests/test_downfold_model.py::test_triqs_reads_the_files

2. The same check by hand, in a TRIQS environment without jsiesta (D-071): write the files with jsiesta (tutorial
   10, or a ``%block Downfold.Orbitals`` run), copy them, and run

   .. code-block:: bash

      python tests/fixtures/triqs/check_model_files.py LABEL_hr.dat LABEL.downfold.h5

   Expected for the SrVO\ :sub:`3` files of tutorial 10 with TRIQS 3.3.1: hopping integrals equal to the
   transposed stored matrices to 4e-11 eV, bands of a ``TBLattice`` at 20 random k-points to 6e-10 eV,
   ``reduce_4index_to_2index`` equal to the stored two-index matrices to 2e-16 eV, ``h_int_slater`` coefficients
   equal to the direct (2.258629 eV) and direct minus exchange (1.834919 eV) integrals, orbital names readable.
   Not distinguished by that model: the two index orders of the parser (its hopping matrices are symmetric).

3. The zero self-energy check of the cycle: ``examples/dmft/triqs_dmft_step.py --solver none`` with the files of
   one Kohn-Sham step must give a largest ``|delta n(k)|`` at rounding level and the Kohn-Sham Fermi level as
   chemical potential. Measured 9.8e-13 for SrVO\ :sub:`3` (SZP, 4x4x4, TRIQS 3.3.1; D-072). A larger value means
   different temperatures on the two sides or files that do not belong together.

4. The full cycle, ``examples/dmft/run_cycle.sh`` (:doc:`../tutorials/11_charge_self_consistent_dmft`).

**Environment used (D-071, D-072).** TRIQS 3.3.1 with CTHYB 3.3.0 (also TPRF and solid_dmft) in a Python virtual
environment on the Snellius cluster, built against the 2024 module stack; jsiesta in a separate CPU environment.
Start the DMFT step with ``mpirun``: under ``srun`` TRIQS does not detect MPI and every rank runs its own serial
calculation. A job script of the form used for the recorded run (24 cores of one node; paths are placeholders):

.. code-block:: bash

   #!/bin/bash
   #SBATCH --nodes=1
   #SBATCH --ntasks-per-node=24
   #SBATCH --time=12:00:00
   ROOT=/path/to/jsiesta                      # checkout with examples/dmft
   cat > env_jsiesta.sh <<'EOT'
   module purge
   module load 2024 libxc/6.2.2-GCC-13.3.0 Python/3.12.3-GCCcore-13.3.0
   source /path/to/jsiesta-cpu-venv/bin/activate          # jsiesta with h5py
   export JSIESTA_FFI_LIB=/path/to/libjsiesta_ffi.so JAX_PLATFORMS=cpu OMP_NUM_THREADS=24
   EOT
   cat > env_triqs.sh <<'EOT'
   module purge
   module load 2024 ScaLAPACK/2.2.0-gompi-2024a-fb mpi4py/4.0.1-gompi-2024a FFTW/3.3.10-GCC-13.3.0 \
       Boost/1.85.0-GCC-13.3.0 HDF5/1.14.5-gompi-2024a Clang/18.1.8-GCCcore-13.3.0 GMP/6.3.0-GCCcore-13.3.0 \
       Mako/1.3.5-GCCcore-13.3.0
   source /path/to/triqs-venv/bin/activate
   source /path/to/triqs-install/share/triqs/triqsvars.sh
   export OMP_NUM_THREADS=1
   EOT
   export MPIRUN="mpirun -np 24"
   $ROOT/examples/dmft/run_cycle.sh $ROOT/examples/dmft/srvo3/srvo3.fdf $ROOT/examples/pseudos 12 10 run1

A short TRIQS test of the DMFT step alone (30 minutes, a few iterations with 10000 Monte Carlo cycles per rank):

.. code-block:: bash

   mpirun -np 24 python examples/dmft/triqs_dmft_step.py --model srvo3.downfold.h5 --subspace srvo3.subspace.h5 \
       --state st_test.h5 --out out_test.h5 --beta 40 --iterations 3 --cycles 10000

The recorded SrVO\ :sub:`3` runs (D-066, D-072) used an earlier ``examples/dmft/srvo3/srvo3.fdf`` with perturbative
polarisation (``P``) on the Sr 5s and V 4s shells. Since D-092 that form is an input error (SIESTA would switch to
non-perturbative polarisation there) and the file writes the Sr 5p and V 4p shells out instead, so a repetition is
not expected to reproduce the numbers below to the last digit.

**Recorded numbers (D-072).** SrVO\ :sub:`3` ``t2g``, explicit 92-orbital basis, PBE, 300 Ry, SCF and model mesh
8x8x8, 0.025 eV (``beta`` 40 /eV), 24 cores, 2 h 56 min of which 2 h for the cRPA interaction at 6x6x6 and 10 Ha:

* interaction ``U``, ``U'``, ``J`` 3.593, 2.600, 0.467 eV (bare 15.85, 14.56, 0.61);
* twelve DMFT iterations on the Kohn-Sham bands (200000 cycles per rank, mixing 0.7): impurity occupation 0.42 to
  0.988, quasiparticle weight ``Z`` 0.584, ``Re Sigma(inf)`` 2.147 eV against the Hartree-Fock value 2.151 eV,
  average sign 1;
* ten charge cycles: change of the density correction 4.8e-2 to 1.8e-4 in five cycles, then between 2e-4 and
  1.4e-3; change of the model Hamiltonian 3.3e-3 eV to between 4e-5 and 2.2e-4 eV; ``t2g`` band width 2.5500 to
  2.5536 eV; Fermi level -4.9327 to -4.9293 eV; ``Z`` 0.582 (scatter 0.005); impurity occupation 0.995 to 1.003.

**Open.** No comparison with another charge self-consistent code or with published numbers for the cycle; ``Z``
not compared with a reference calculation with the same interaction and temperature; the Monte Carlo noise floor
was not tested by changing the number of cycles, and the tail-fit window (8 to 30 eV) was not varied; no total
energy of DFT+DMFT (the energy column of ``csc_history.dat`` is the Kohn-Sham functional of the corrected
density); no double counting (all orbitals correlated and equivalent); separated bands and ``nspin`` 1 only;
forces and stress with a correction are not derivatives of an energy. CTHYB printed ``Insert error : recovering
...`` a few times and warned about matrix elements of the Kanamori operator between blocks; neither was
investigated. The 6x6x6 model summary printed an occupation of 0.497 per orbital instead of 1/3, attributed but
not confirmed to the Fermi level of the 8x8x8 mesh evaluated on the 6x6x6 mesh (D-072).
