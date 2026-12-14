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
