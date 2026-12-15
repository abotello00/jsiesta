Performance
===========

Where the time goes
-------------------

The timings at the end of every run separate *setup* (neighbour lists, two-centre integrals), *scf* and
*forces_and_stress*, and give the time of the first SCF iteration against the mean of the others. The command
adds the wall time from the start of the process: imports, input and basis generation, set-up, SCF, forces and
stress, analysis and output files, and the peak memory (:doc:`running`). For small systems a large part of the
first run is compilation: JAX compiles each function the first time it sees a new set of array shapes. Three
consequences:

* A single small calculation takes seconds even when the arithmetic takes milliseconds (``examples/si_bulk``:
  first SCF iteration 1.6 s, the others 0.09 s, on a laptop CPU).
* In one Python process, repeated runs with the same shapes are much faster than the first; loops over
  geometries or settings should live in one script rather than in many invocations of the command.
* Between processes, the persistent compilation cache keeps the compiled functions on disk. It is on by default
  for the ``jsiesta`` command (Si example: 5.9 s without it, 3.8 s from the second run on) and opt-in for the
  Python interface (``JSIESTA_COMPILATION_CACHE=/some/dir``); see :ref:`compilation-cache`.

Use symmetry for crystals
-------------------------

``JSiesta.UseSymmetry T`` (``use_symmetry=True``) reduces the k-points to the irreducible wedge and symmetrises
the density matrix, forces and stress. For bulk silicon with a 4x4x4 grid this is 8 k-points instead of 64, with
energies equal to 2e-9 eV. It is off by default so that a run uses the same k-points and mesh as SIESTA would.

With symmetry, a loop over geometries in one process (an equation of state, a relaxation through the ASE
calculator) compiles the SCF functions once for as long as the order of the group and the array shapes stay the
same: the symmetry tables are passed to the compiled functions as arguments. The force and stress functions are
still compiled again for each geometry (three functions, about 2 s for Si2 with DZP and a 4x4x4 k-grid). A
geometry that changes the group order (an atom moved off a symmetric position) compiles everything again once.

Without symmetry, the k-points of ``Spin`` none and polarized are still reduced by time reversal: of each pair
:math:`\mathbf{k}, -\mathbf{k}` only one is diagonalised, with twice the weight (``build_monkhorst_pack_mesh(...,
time_reversal=True)``; the report says ``time-reversal pairs folded``). Non-collinear and spin-orbit runs use the
full mesh. The k-points are solved in chunks whose size follows from a memory budget (64 MiB of Bloch matrices
per chunk); the environment variable ``JSIESTA_K_BATCH`` sets the number of k-points per chunk (``0``: all at
once). Both give the same results as the full, unchunked solve to rounding (``tests/test_scf_performance_paths.py``).

Shifted Monkhorst-Pack grids on primitive fcc or hexagonal cells break the lattice symmetry; without symmetry
this shows up as small spurious forces and off-diagonal stress. Prefer unshifted grids for those lattices.

Mesh cutoff
-----------

The cost of the mesh operations grows with ``MeshCutoff`` to the power 3/2. Hard pseudopotentials (the ONCV
PseudoDojo files, especially with core corrections) need 150 to 300 Ry for forces free of the *egg-box*
ripple; check the convergence of the quantity you care about (first tutorial on convergence). A sign of a mesh
that is too coarse is a net force on the cell that is not close to zero.

.. _egg-box:

Egg-box effect and grid-cell sampling
-------------------------------------

The mesh breaks the translation invariance: when all atoms move together by a fraction of a mesh cell, the
energy, the forces and the stress ripple with the period of the mesh. The ripple does not always shrink with the
cutoff. Measured for an O atom in an 8 Å box (PBE, DZP) moved along the diagonal of one mesh cell, peak to peak:
0.45 meV and 0.048 eV/Å at 100 Ry (50\ :sup:`3` mesh), 2.6 meV and 0.12 eV/Å at 150 Ry (60\ :sup:`3`). For
H2O at 100 Ry it is 2.4 meV and 0.19 eV/Å; for bulk Si (2x2x2 k-points, 100 Ry) 0.17 meV and 9e-4 eV/Å.

Grid-cell sampling (``%block Grid.CellSampling``, Python ``grid_cell_sampling``) averages the mesh terms over
the undisplaced atoms and rigid displacements by the given fractions of the mesh cell. The two-centre terms do
not change under a rigid displacement, so only the mesh work is repeated. The same O atom at 150 Ry, peak to
peak:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Sampling
     - Energy (meV)
     - Force (eV/Å)
   * - none
     - 2.57
     - 0.121
   * - cell centre (one point)
     - 0.085
     - 0.0040
   * - ``[2 2 2]`` (seven points)
     - 0.001
     - 6e-5

For H2O at 100 Ry one point gives 0.091 meV and 0.020 eV/Å, seven points 0.052 meV and 0.006 eV/Å.

By default jsiesta averages in every SCF iteration (``JSiesta.Grid.CellSampling.SCF T``): the averaged energy is
the functional that is minimised, and the forces and stress are its derivatives (H2O: force against a central
difference 6e-6 eV/Å). Each point costs one more mesh pass per SCF iteration: H2O at 150 Ry, 0.038 s per
iteration without sampling, 0.072 s with one point, 0.13 s with three. More than three points exceed the cache
of mesh plans of the C++ kernels, and seven cost 0.49 s, 13 instead of 8 times as much.

SIESTA (``grdsam``) averages once after the SCF, at the density matrix of the undisplaced mesh; jsiesta does
this with ``JSiesta.Grid.CellSampling.SCF F`` (Python ``grid_cell_sampling_scf=False``) and then agrees with
SIESTA's correction to 2e-4 eV/Å. This mode costs only one mesh evaluation per point after the SCF, but its
forces and stress are not derivatives of the reported energy (H2O: 2.6e-3 eV/Å against a central difference),
and the report says so. Use it to reproduce SIESTA; use the default for relaxations and finite differences.

Threads
-------

The C++ kernels use ``OMP_NUM_THREADS`` threads (capped by the hardware threads; at most 8 by default). The dense
eigensolver runs in the LAPACK that jaxlib takes from scipy's OpenBLAS, with OpenBLAS's threads; the rest of the
compiled code uses XLA's CPU thread pool, which follows the CPUs the process may run on. ``jsiesta --threads N``
sets the C++ kernels, the down-folding FFTs and OpenBLAS to ``N`` threads; to bound XLA as well, restrict the
CPUs (``taskset -c 0-3 jsiesta ...``). The provenance block of every run prints the counts in effect; all
variables are listed in :ref:`environment-variables`.

GPU
---

Build with ``JSIESTA_ENABLE_CUDA=ON`` (:doc:`../getting_started/installation`) and install a CUDA ``jaxlib``; the
tuning variables ``JSIESTA_CUDA_*`` are in :ref:`environment-variables`. The mesh operations, the semilocal
functionals and the JAX linear algebra then run on the device; meta-GGA evaluation through Libxc and parts of
the set-up remain on the host. Measured on one NVIDIA A100 for bulk silicon with PBE (8 to 512 atoms), an SCF
iteration is 2.4 to 7.7 times faster than SIESTA on 18 CPU ranks; set-up and compilation dominate below about
64 atoms. The measurements and their conditions are in the project status page of
:doc:`../development/index`.

Memory
------

Memory is dominated by the dense k-point matrices (orbitals squared times k-points) and by the mesh plan
(orbital values on mesh points). The examples of this documentation stay below 1 GB. On a workstation, run
exploratory jobs under a memory limit, for example
``systemd-run --user --scope -p MemoryMax=8G jsiesta in.fdf``.

.. _setup-scaling:

Set-up cost and memory with system size
---------------------------------------

``python -m jax_siesta.testing.bench_setup`` times each set-up stage of one system and records the peak resident
memory of the stage (the high-water mark is reset before each stage): species and basis, sparse pattern,
two-centre integrals, grid plan with the first density on the mesh, one density (``rhoofd``), one potential
matrix (``vmat``), Poisson and exchange-correlation, and a few SCF iterations at :math:`\Gamma`. ``--fit`` fits
the exponents of time and memory against the number of atoms; ``make bench`` runs a small set and writes the JSON
files to ``reports/bench/``.

Diamond silicon supercells (LDA, 100 Ry, 8 threads) on a laptop (Intel i7-10510U, 4 cores, 8 hardware threads,
15 GB; other jobs running, so times vary by 20 to 50 %). Times in seconds; *plan* is the first mesh call (plan
build and one density) with the peak memory it adds; *peak* is that of the whole process.

.. list-table::
   :header-rows: 1

   * - System
     - Orbitals
     - Edges
     - Mesh
     - Pattern
     - Two-centre
     - Plan (peak)
     - ``rhoofd``
     - ``vmat``
     - Peak
   * - Si 64 SZ
     - 256
     - 0.15 M
     - 72³
     - 0.02
     - 0.4
     - 0.4 (0.2 GB)
     - 0.23
     - 0.25
     - 0.8 GB
   * - Si 216 SZ
     - 864
     - 0.51 M
     - 100³
     - 0.08
     - 1.1
     - 1.4 (0.5 GB)
     - 0.84
     - 0.88
     - 1.6 GB
   * - Si 512 SZ
     - 2048
     - 1.2 M
     - 144³
     - 0.22
     - 6.3
     - 7.1 (1.5 GB)
     - 3.3
     - 3.6
     - 3.5 GB
   * - Si 64 DZP
     - 832
     - 1.6 M
     - 72³
     - 0.19
     - 1.4
     - 2.3 (0.4 GB)
     - 1.8
     - 1.7
     - 2.6 GB
   * - Si 216 DZP
     - 2808
     - 5.4 M
     - 100³
     - 0.60
     - 3.0
     - 4.8 (1.3 GB)
     - 3.8
     - 3.8
     - 2.8 GB (no SCF)

Pattern, plan, ``rhoofd`` and ``vmat`` grow linearly with the number of atoms at fixed density (fitted exponents
between 0.85 and 1.15 for time and memory, 8 to 512 atoms); the plan keeps about as much memory as it needs to be
built (its peak is at most 1.1 times what it keeps). Within 6 GB, the laptop runs SCF iterations for Si 512 with SZ
and Si 64 with DZP; Si 216 with DZP gets through the set-up and the mesh operations (2.8 GB) but its first SCF
iteration needs more than the remaining 3 GB, and Si 512 with DZP (13 M edges) stops at the grid plan: the process
holds 2.8 GB after the pattern and the two-centre integrals (matrices and their derivatives for the forces), and
the plan needs about 3 GB more.

The grid plan stores the orbital values of every atom image on every mesh point it overlaps; the kernels look up
the density-matrix block of each pair of atom images through a table over (atom, atom, cell shift). While that
table has at most ``JSIESTA_GRID_DENSE_BLOCK_LIMIT`` entries (default 64 M, 256 MB: about 1500 atoms with 27 cell
shifts) it is a dense array; above, a hash table with one slot per pair of atoms that actually overlap, with the
same results bit for bit and the mesh kernels 1.2 to 2 times slower (measured with the limit set to 0). The CUDA
plan and the plane-wave gather need the dense table and fall back to their per-edge paths above the limit; a
message on standard error says when that happens. ``JSIESTA_GRID_FORCE_GENERIC=1`` selects the older per-orbital
representation, whose mesh kernels are 25 to 100 times slower and serial; it exists for tests.

The density on the mesh is computed point by point, and the potential matrix and the density-matrix gradient are
split by atoms (each thread owns a contiguous range of atoms and the density-matrix blocks that start on them), so
``rhoofd``, ``vmat`` and the density-matrix part of the gradient give the same numbers bit for bit for any
``OMP_NUM_THREADS``; the position and cell gradients are sums over threads and agree to rounding (1e-12 relative).
Times on the same laptop at 80 Ry (mesh 60³), median of three calls; *dfscf* is the backward pass of ``rhoofd``
(density-matrix, position and cell gradients):

.. list-table::
   :header-rows: 1

   * - Threads
     - Si 64 DZP ``rhoofd``
     - ``vmat``
     - dfscf
     - 81-atom water box DZP ``rhoofd``
     - ``vmat``
     - dfscf
   * - 1
     - 2.59
     - 2.42
     - 11.8
     - 0.50
     - 0.49
     - 2.11
   * - 2
     - 1.28
     - 1.17
     - 7.0
     - 0.27
     - 0.27
     - 1.25
   * - 4
     - 1.18
     - 0.85
     - 4.1
     - 0.18
     - 0.20
     - 0.85
   * - 8
     - 0.85
     - 0.79
     - 3.7
     - 0.20
     - 0.20
     - 0.89

The speed-up from 1 to 8 threads is about 3 for Si 64 and 2.5 for the smaller water box, which stops gaining at the
4 physical cores. Recommended: leave ``OMP_NUM_THREADS`` at its default (all hardware threads, at most 8); with
two jobs on one machine give each the physical cores it may use, since the hyper-threads add 0 to 30 %. Run large
systems under a memory limit as above, and start from the peak memory of the table: the mesh plan grows with the
number of atoms times the mesh points per atom (``MeshCutoff`` to the power 3/2) times the orbitals per atom, and a
DZP basis takes about 2.5 times the plan memory of SZ.
