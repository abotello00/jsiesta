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

.. _eigensolver-performance:

Eigensolver: full spectrum or the lowest states
-----------------------------------------------

Each SCF iteration solves :math:`H(k)c = \varepsilon S(k)c` at every k-point and spin channel, but only the
occupied states and those near the Fermi level carry charge. jsiesta has two solvers:

* *full*: every state, by the compiled dense solver (``jnp.linalg.eigh`` after the overlap transform), inside
  the compiled SCF step;
* *partial*: the lowest :math:`n` states, by LAPACK on the host: the Cholesky factor of :math:`S(k)` is computed
  once per geometry, and every iteration reduces :math:`H(k)` to standard form (``?sygst``/``?hegst``) and calls
  the subset driver ``?syevr``/``?heevr`` (MRRR) for states 1 to :math:`n`. The default :math:`n` is the occupied
  states plus a quarter of them, at least 16 (``NumberOfEigenStates``). If the highest computed state still has an
  occupation above 1e-14 at the current Fermi level (a metal with a wide smearing, or a small ``NumberOfEigenStates``),
  the count grows by half and the solve is repeated in the same iteration; the output says so. Charge is never
  dropped.

Both give the same density matrix, energies, forces and stress to rounding (measured: energies identical to the
printed digits, forces 3e-13 eV/Å, stress 2e-14 eV/Å³, for an insulator, a metal with Methfessel-Paxton or cold
smearing, a fixed spin moment and non-collinear spin). The band structure, the DOS, the ``.EIG`` file and the other
analyses diagonalise the converged Hamiltonian in full, whatever solver the SCF used.

``Diag.Algorithm`` chooses (``MRRR``, ``Expert`` or ``ELPA`` for the partial solver; ``Divide-and-Conquer``,
``NoExpert`` or ``QR`` for the full one); without it jsiesta takes the partial solver on a CPU from 1000 basis
functions and the full solver below that and on a GPU. The output names the solver and the number of states.

Solve stage per SCF iteration (time and memory added to the process; median of five calls after the first,
with the range), diamond Si, seed Hamiltonian, LDA, the laptop of the table below with other jobs running:

.. list-table::
   :header-rows: 1

   * - System
     - Orbitals
     - k-points
     - Full: time, memory
     - Partial: time, memory
     - States computed
   * - Si 64 SZ
     - 256
     - :math:`\Gamma`
     - 0.017 s
     - 0.022 s
     - 160
   * - Si 64 SZ
     - 256
     - 14 (3x3x3, complex)
     - 0.64 s (0.63 to 0.73), 56 MB
     - 0.66 s (0.58 to 0.67), 9 MB
     - 160
   * - Si 8 DZP
     - 104
     - 36 (4x4x4, complex)
     - 0.31 s (0.29 to 0.46)
     - 0.19 s (0.18 to 0.23)
     - 32
   * - Si 216 SZ
     - 864
     - :math:`\Gamma`
     - 0.17 s (0.16 to 0.26)
     - 0.22 s (0.21 to 0.27)
     - 540
   * - Si 64 DZP, spin polarised
     - 832
     - :math:`\Gamma`
     - 0.29 s (0.28 to 0.31), 31 MB
     - 0.33 s (0.29 to 0.35), 23 MB
     - 160 per channel
   * - Si 64 DZP
     - 832
     - 14 (3x3x3, complex)
     - 9.4 s (9.0 to 10.0), 223 MB
     - 4.0 s (3.8 to 4.2), 28 MB
     - 160
   * - Si 512 SZ
     - 2048
     - :math:`\Gamma`
     - 2.11 s (2.07 to 2.14), 160 MB
     - 1.94 s (1.86 to 1.95), 51 MB
     - 1280
   * - Si 216 DZP
     - 2808
     - :math:`\Gamma`
     - 4.6 to 5.1 s, 300 MB
     - 2.3 to 2.5 s, 60 MB
     - 540

Below about 1000 orbitals at :math:`\Gamma` the two are within the noise of the machine, the full solver slightly
ahead (one compiled call against several host calls); above, the subset driver is faster, by how many states it
can skip: twice as fast for DZP (a fifth of the states computed), 10 % for SZ (two thirds). With complex k-points the
gain starts earlier (Si 64 DZP 3x3x3: 2.3 times). The one-time set-up (Cholesky factors against the full overlap
transform) is also cheaper: Si 64 DZP 3x3x3 2.5 s against 9 s. The time of the dense solve grows as
:math:`N^{2.4}` (full; :math:`N^{2.8}` from 864 orbitals on) and :math:`N^{2.0}` (partial) at :math:`\Gamma` between
256 and 2808 orbitals; the partial fit is flattered by the DZP points, which need a smaller fraction of the states.
Both tend to :math:`N^3`.

Memory. The dense solve adds 5 :math:`N^2` numbers (300 MB at 2808 orbitals) for the full solver, and the
eigenvectors of :math:`n` states for the partial one (60 MB). At Si 216 DZP neither is the largest term: the
history of the mixer (``SCF.Mixer.History`` copies of the Hamiltonian and of its residual on the sparse pattern,
5.4 M entries each) is. Its step now updates the history buffers in place, which halves its peak (Si 216 DZP:
1.7 GB added before, 0.86 GB after). Si 216 DZP at 100 Ry (mesh 100³, 8 threads, other jobs running) now runs a
complete SCF, 9 iterations, in 5.2 GB peak and 190 s with the partial solver (solve 2.3 to 2.5 s per
iteration, mesh terms 7.5 to 8.5 s) and 242 s with the full one (solve 10.7 to 12.6 s); before, the first
iterations peaked at 6.1 GB. Both reach the same free energy (-911.87787555 Ha).

An iterative solver (Chebyshev-filtered subspace iteration, warm-started from the previous iteration) was tried
on Si 216 DZP and rejected: one filter pass of degree 12 costs 1.8 s against 1.55 s for the subset driver on the
same matrix, and five passes are needed for a residual of 1e-9. Both scale as :math:`N^3` when the number of
states grows with :math:`N`, so there is no crossover within one node. Beyond about 5000 orbitals the next steps
are a distributed dense solver (ELPA, ScaLAPACK two-stage), a GPU subset solver (cuSOLVER ``syevdx``), or methods
that avoid the eigenvectors (PEXSI, CheSS).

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
and Si 64 with DZP; Si 216 with DZP runs a full SCF in 5.2 GB (:ref:`eigensolver-performance`; 6.1 GB before
the mixer updated its history in place), and Si 512 with DZP (13 M edges) stops at the grid plan: the process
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

.. _hybrid-performance:

Hybrid functionals: exact exchange
----------------------------------

``python -m jax_siesta.testing.bench_hfx`` times the exact-exchange stage of one system at a fixed PBE density
matrix (``--dm-cache`` keeps it between runs): set-up (Gaussian fits, pairs, and for the local RI route the
auxiliary basis, coefficients and kernel blocks) and one build of the exchange matrix and energy, for the
four-centre route (``--routes four_centre``, the default ``HFX.Method``) and the local RI route (``ri``,
``HFX.Method LocalRI``, :doc:`theory page <../_generated/theory_hybrid_functionals>`). HSE06, 8 threads, same laptop
as above; 5 Gaussians per shell unless stated, four-centre screening 1e-7. Times in seconds for one build; memory
is the peak of the process.

.. list-table::
   :header-rows: 1

   * - System
     - Four-centre build
     - Local RI build
     - Local RI set-up
     - Local RI stored blocks
     - Peak (RI)
   * - H\ :sub:`2`\ O DZP
     - 0.12
     - 0.014
     - 10.4 (fits 10)
     - 1 MB
     - 0.4 GB
   * - (H\ :sub:`2`\ O)\ :sub:`2` DZP
     - 1.65
     - 0.04
     - 11.0
     - 6 MB
     - 0.5 GB
   * - (H\ :sub:`2`\ O)\ :sub:`4` DZP
     - 15.9
     - 0.31
     - 12.1
     - 22 MB
     - 0.5 GB
   * - (H\ :sub:`2`\ O)\ :sub:`8` DZP
     - 104
     - 1.9
     - 14.6
     - 83 MB
     - 0.8 GB
   * - Si 2 SZ, 3³ k-points
     - 38.8
     - 1.3
     - 4.5
     - 217 MB
     - 0.9 GB
   * - Si 8 SZ, Γ
     - 231
     - 7.8
     - 10.0
     - 475 MB
     - 1.4 GB
   * - Si 2 DZP, 3³ k-points, 3 Gaussians
     - 688 (screening 1e-8)
     - 11.1
     - 3.7
     - 161 MB
     - 0.9 GB
   * - Si 64 SZ, Γ
     - not run
     - 63
     - 13.9
     - 504 MB
     - 2.1 GB

The four-centre build grows with the number of significant integral quartets (1.3 M for eight water molecules,
3 M for Si 8); the local RI build with the number of atom pairs times the square of the auxiliary functions per
atom (122 to 159 here), linearly from Si 8 to Si 64. The coefficient and kernel blocks are stored once per
distinct displacement of two species, so their memory saturates in a crystal (475 MB for Si 8, 504 MB for Si 64).
The Gaussian fits (about 10 s for water DZP with 5 Gaussians) are shared by both routes and dominate the set-up of
small systems. The local RI route trades accuracy for this speed: below 0.2 meV/atom in the total energy of the
molecules tried, 4.7 meV/atom for bulk Si SZ, and no forces or stress; the four-centre route stays the default.
