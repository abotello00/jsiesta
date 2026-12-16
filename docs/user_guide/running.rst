Running the ``jsiesta`` command
===============================

.. code-block:: text

   jsiesta [input.fdf] [--pseudo-dir DIR] [--out-dir DIR] [--check] [--ignore-unsupported] [--traceback]
           [--quiet] [--threads N] [--no-cache] [--info] [--version]

.. list-table::
   :widths: 25 75

   * - ``input.fdf``
     - SIESTA input file. When omitted the input is read from standard input: ``jsiesta < in.fdf > out``.
   * - ``--pseudo-dir DIR``
     - Directory searched first for ``<Label>.psml`` (and ``<Label>.ion.xml`` with ``User.Basis``). The
       directory of the input file and ``SIESTA_PS_PATH`` are searched next.
   * - ``--out-dir DIR``
     - The run directory (default: the current directory): restart files (``DM.UseSaveDM``, ``MD.UseSaveXV``)
       are read from it and all output files are written to it.
   * - ``--check``
     - Do the whole set-up without the SCF and report it (see below). Use it before submitting a job.
   * - ``--ignore-unsupported``
     - Continue without the input options jsiesta does not implement and without labels that look misspelt
       (:ref:`fdf-unsupported`); they are listed as warnings instead of stopping the run.
   * - ``--traceback``
     - Show the Python traceback of an internal error (exit status 3), for a bug report.
   * - ``--quiet``
     - Print only errors and warnings (on standard error) and one final line,
       ``jsiesta: Total = ... eV, FreeEng = ... eV (converged in N SCF iterations)``. The files are written as
       usual.
   * - ``--threads N``
     - Threads of the C++ kernels (sets ``OMP_NUM_THREADS``), of the plane-wave FFTs of the down-folding
       (``JSIESTA_FFT_THREADS``) and of the OpenBLAS libraries loaded with numpy and scipy (which do the dense
       eigensolver), all set before the compiled library is loaded. XLA's own CPU thread pool is not controlled:
       it follows the CPUs the process may run on (``taskset -c 0-3 jsiesta ...``).
   * - ``--no-cache``
     - Do not use the persistent compilation cache (see :ref:`compilation-cache`).
   * - ``--info``
     - Print the installation and exit: the provenance block, whether the compiled library has Libxc (and which
       functionals that allows) and CUDA, the optional Python packages present, the places searched for the
       compiled library with the one loaded, the compilation cache with its size, and the environment variables
       below. Exit status 0, or 2 when the compiled library cannot be loaded.

``python -m jax_siesta`` is the same command.

Exit status
-----------

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Status
     - Meaning
   * - ``0``
     - The SCF converged (or ``--check`` passed), or it did not converge with ``SCF.MustConverge F``.
   * - ``1``
     - The SCF did not converge and ``SCF.MustConverge`` is true (the default, as in SIESTA). The report, the
       restart files and ``<label>.json`` (``"converged": false``) are written; forces, eigenvalues and bands
       go to ``<label>.FA.unconverged``, ``.EIG.unconverged`` and ``.bands.unconverged``.
   * - ``2``
     - Error in the input: an unknown unit, a malformed block, no lattice, an unknown functional, options
       jsiesta does not implement (unless ``--ignore-unsupported``), a missing pseudopotential, atoms closer than
       0.2 Ang. Also a missing or unloadable compiled library (``error in the installation``).
   * - ``3``
     - The SCF broke down numerically (non-finite values), or an internal error. The message is one line; rerun
       with ``--traceback`` to see where it happened.

Every error is reported on standard error without a Python traceback; an input error names the keyword and,
for a block, the line within the block, the file line and what was expected.

The run directory
-----------------

As in SIESTA, a run happens in the current directory (or ``--out-dir``): ``cd work; jsiesta ../inputs/si.fdf``
reads ``work/si.DM`` with ``DM.UseSaveDM T`` and writes every file to ``work``. ``%include`` files, blocks read
with ``%block X < file`` and pseudopotentials are looked up relative to the input file. When a restart file is
requested but missing, the warning gives the full path that was searched. The Python interface has the same
notion: ``Calculation.from_fdf(..., run_dir=None)`` defaults to the current directory.

Checking an input: ``--check``
------------------------------

``--check`` performs every step short of the SCF and prints:

* the cell vectors and volume, the atoms, and the **closest pair of atoms** (periodic images included; below
  0.2 Ang it is an error, below 0.5 Ang a warning, which catches a cell or coordinates in the wrong units);
* the number of orbitals, projectors and electrons, and the number of orbital pairs of the sparse pattern;
* the k-grid with its shift and the number of k-points (before any symmetry reduction);
* the real-space mesh and the cutoff it actually gives;
* the functional as resolved, the compiled library and whether it has Libxc and CUDA;
* a rough **peak-memory estimate** with its formula: dense solve ``10 x n_k x n_ch x n^2 x b`` bytes (``n`` the
  number of orbitals, doubled for non-collinear spin; ``n_ch`` 2 for collinear spin; ``b`` 8 when all k-points
  have integer ``2k`` and the spin is collinear, 16 otherwise), mesh arrays ``20 x N_mesh x n_s x 8``, the
  orbital values on the mesh ``8 x sum over orbitals of (4/3 pi rc^3) / dV`` and the sparse matrices
  ``40 x n_edges x n_s x 8``. It is an estimate within a factor of about two: compiled temporaries are not
  counted;
* all warnings.

The compiled library is loaded first, so a missing build is reported before any basis is generated (in normal
runs too). ``--check`` builds no integrals, no symmetry tables and compiles nothing, so it takes seconds even
for large systems. From Python: ``calc.check()`` returns the same information as a ``CheckReport``.

What the output shows
---------------------

1. **Provenance.** Eight to ten lines (see :ref:`provenance`): version and git commit (or how the package was
   installed), date, host, platform, the versions of Python, jax, jaxlib, numpy, scipy and spglib, the compiled
   library with Libxc and CUDA, the JAX devices, the thread counts, the environment variables that matter and
   the SHA-256 of the input file and of every pseudopotential.
2. **Input report.** The input file, the run directory and every warning: labels not used (with a suggestion
   when one is similar to a known label), requested outputs that are not produced, options ignored with
   ``--ignore-unsupported``.
3. **Options in effect.** Basis size, energy shift and split norm, functional and dispersion, mesh cutoff, k-grid
   and shift, spin mode and starting moments, net charge (with the compensating background it implies), the
   slab dipole correction and external field, electronic temperature (K and eV) and occupation
   function, mixer method, target, weight and history, tolerances, maximum iterations, ``SCF.MustConverge`` and
   symmetry. Values taken from the defaults are marked ``*``; the same table is stored in ``<label>.json`` under
   ``"settings"``.
4. **Species and basis.** For each species, the pseudopotential file and every radial function of the basis with
   its cut-off radius.
5. **System.** Cell, coordinates, number of orbitals and electrons, functional, spin, k-points, the real-space
   mesh and the cutoff it actually gives.
6. **SCF table.** One line per iteration: Harris energy, Kohn-Sham energy, free energy, the largest change of the
   density matrix (``dDmax``) and of the Hamiltonian (``dHmax``), and the Fermi level.
7. **Results.** Energy terms, forces, stress (eV/Ang³ and kBar), pressure (kBar and GPa), the frontier levels
   on the SCF k-points (HOMO, LUMO, gap and whether it is direct, or that the system is metallic), the Mulliken
   populations and net charges of the atoms (per orbital and per pair of atoms with ``WriteMullikenPop``),
   Hirshfeld charges (``WriteHirshfeldPop T``), spin moments (for spin-polarised runs), the electric dipole (cells
   with vacuum; :doc:`slabs_molecules_charged`) and timings. With
   ``JSiesta.ForcesAndStress F`` the forces and stress are replaced by ``Forces and stress were not computed``.
   The timings of ``Calculation.run`` (``setup``, ``scf``, ``forces_and_stress``, ``analysis``, ``total``) end
   with the number of SCF iterations, the time of the first and the mean of the others: the first includes the
   compilation of the SCF step (or its loading from the cache).
   After the timings, one line per analysis file says how it was written, e.g.
   ``SaveRho: written as si.RHO.cube (cube format; SIESTA's binary .RHO is not written)``.
8. **Wall-clock time.** After the files are written, the command prints the time from the start of the
   process, split into start-up and imports, input and basis generation (``Calculation.from_fdf``), set-up, SCF,
   forces and stress, analysis and output files (bands included) and the rest (report, overlap check), and the
   peak resident memory (``getrusage``). This is the time a user waits; ``total`` of the previous block covers
   ``Calculation.run`` only, about half of it for a small system.
9. **Warnings.** The warnings of the header are repeated at the end (and written to standard error), so that
   they are seen after a long SCF table.

Lines are prefixed ``jsiesta:`` where SIESTA writes ``siesta:``. The layout resembles SIESTA's but is not
identical, so scripts that parse SIESTA's standard output should read ``<label>.json`` or the files below instead.

Output files
------------

All are named after ``SystemLabel`` (default ``siesta``).

.. list-table::
   :header-rows: 1
   :widths: 16 44 40

   * - File
     - Contents
     - Format
   * - ``.XV``
     - Cell and atomic positions
     - SIESTA's; read by SIESTA with ``MD.UseSaveXV T``
   * - ``.DM``
     - Density matrix of the last iteration
     - SIESTA's; read by SIESTA with ``DM.UseSaveDM T``
   * - ``.FA``
     - Forces (eV/Ang); only for a converged run with forces (not with ``JSiesta.ForcesAndStress F``)
     - SIESTA's
   * - ``.EIG``
     - Fermi level and eigenvalues at the SCF k-points (eV); only for a converged run
     - SIESTA's
   * - ``.FA.unconverged``, ``.EIG.unconverged``, ``.bands.unconverged``
     - The same for a run whose SCF did not converge (not self-consistent: do not feed them to a relaxation)
     - SIESTA's
   * - ``.bands``
     - Band energies along ``%block BandLines`` (only with that block)
     - SIESTA's; plot with ``gnubands`` or ``sisl``
   * - ``.DOS``, ``.PDOS``, ``.pdos.json``
     - Total and projected density of states (states/eV) on the energies of
       ``%block ProjectedDensityOfStates`` (only with that block; :doc:`analysis`)
     - SIESTA's text layouts (``nspin`` 1 columns per spin); ``.pdos.json`` jsiesta's
   * - ``.RHO.cube``, ``.DRHO.cube``, ``.VH.cube``, ``.VNA.cube``, ``.VT.cube``
     - Density, ``rho - rho_atoms`` and potentials on the mesh (only with ``SaveRho``... ; one file per spin
       component, e.g. ``.RHO.up.cube``)
     - Gaussian cube (Bohr, e/Bohr³ or Hartree), not SIESTA's binary files
   * - ``.nc``
     - Geometry, S, H, DM, forces, stress (only with ``CDF.Save T``; needs ``netCDF4``)
     - SIESTA's ``CDF.Save`` layout
   * - ``_hr.dat``
     - Hopping integrals of the down-folded model in eV (only with ``%block Downfold.Orbitals``)
     - Wannier90's ``seedname_hr.dat``
   * - ``.downfold.h5``
     - The down-folded model with its interaction (only with ``%block Downfold.Orbitals``; needs ``h5py``)
     - jsiesta's own, described in ``DownfoldedModel.write_hdf5``
   * - ``.json``
     - Everything in the results section, the SCF history, timings, the options in effect, the warnings and the
       provenance; the keys are listed in :ref:`json-summary`
     - JSON, in eV and Ang

The ``.XV`` and ``.DM`` writers are tested byte for byte against files written by SIESTA. The ``.FA``, ``.EIG``,
``.bands``, ``.DOS`` and ``.PDOS`` writers follow the record layout of the SIESTA sources and are tested against
their own content, not yet against a SIESTA run.

.. _json-summary:

The JSON summary ``<label>.json``
---------------------------------

Written by the command from ``Results.to_dict()`` (the same dictionary in Python). ``"schema_version"`` is
raised when a key is removed or changes meaning; new keys may appear without a change of version.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Key
     - Unit
     - Contents
   * - ``schema_version``
     - --
     - Version of this layout (``1``)
   * - ``label``, ``converged``, ``outcome``, ``n_scf_iterations``
     - --
     - ``SystemLabel``; whether the SCF reached its tolerances; ``converged``, ``max_iterations`` ... ; number
       of iterations
   * - ``units``
     - --
     - The units of this file: ``{"energy": "eV", "length": "Ang", "force": "eV/Ang", "stress": "eV/Ang^3",
       "pressure": "GPa"}``
   * - ``energies``
     - eV
     - ``total``, ``free``, ``harris``, ``kinetic``, ``neutral_atom``, ``nonlocal``, ``hartree``, ``xc``,
       ``exact_exchange``, ``dispersion``, ``entropy_term`` (-TS) and ``extrapolated`` (E(sigma->0)); with the
       slab dipole correction or a field ``dipole_correction`` (SIESTA's ``DUext``, included in ``total``); with a
       net charge ``madelung_correction`` (included in ``total`` for an isolated ion, 0 otherwise) and
       ``total_uncorrected``
   * - ``fermi_level``, ``fermi_levels_spin``
     - eV
     - Fermi level; the two levels (up, down) with a fixed spin moment, else ``null``
   * - ``fixed_spin_moment``
     - Bohr magnetons
     - ``Spin.Total`` with ``Spin.Fix T``, else ``null``
   * - ``forces_computed``, ``forces``, ``stress``, ``pressure``
     - eV/Ang, eV/Ang^3, GPa
     - Atomic forces (one row per atom), static stress tensor and pressure; the last three are ``null`` when
       ``"forces_computed": false`` (``JSiesta.ForcesAndStress F``)
   * - ``total_spin_moment``, ``atomic_spin_moments``
     - Bohr magnetons
     - Spin moment of the cell and of each atom (Mulliken), as vectors
   * - ``mulliken``
     - electrons, e
     - Populations, net charges and moments of the atoms (``units`` inside)
   * - ``frontier_levels``
     - eV
     - HOMO, LUMO, gap and direct gap on the SCF k-points, with their k-points (fractional), ``metallic``
   * - ``hirshfeld``
     - electrons, e
     - Hirshfeld populations and charges (only with ``WriteHirshfeldPop T``)
   * - ``dipole``
     - e Ang, Debye
     - Electric dipole of the cell: ``vector_e_ang``, ``vector_debye`` (Cartesian, ``null`` for components
       without vacuum), ``normal_e_ang``, ``normal_debye`` (along the normal of each lattice plane), the vacuum
       analysis, the density at the cut planes and the charge of the cell (see :doc:`slabs_molecules_charged`)
   * - ``electrostatics``
     - Ang, V/Ang, eV
     - ``vacuum`` (``shape``: bulk, slab, wire or molecule; directions with vacuum and their cut planes),
       ``slab_axis``, ``slab_dipole_correction``, ``slab_cut``, ``external_field_v_ang``, ``net_charge``,
       ``madelung_correction_ev``, ``madelung_applied``, ``madelung_method``, ``notes``
   * - ``cell``, ``positions``, ``species``
     - Ang
     - Cell vectors (rows), atomic positions, species label of each atom
   * - ``n_orbitals``, ``n_kpoints``, ``mesh``
     - --
     - Basis size, k-points solved (irreducible with symmetry, folded by time reversal otherwise), mesh points
   * - ``scf_history``
     - Ha
     - One record per iteration: ``iteration``, ``free_energy_ha``, ``harris_energy_ha``, ``fermi_level_ha``,
       ``d_max``, ``h_max_ha``, ``energy_change_ha`` (atomic units, as the names say)
   * - ``timings_s``
     - s
     - ``setup``, ``scf``, ``scf_first_iteration``, ``scf_later_iterations_mean``, ``forces_and_stress`` (or
       ``final_energy``), ``analysis``, ``total`` (of ``Calculation.run``) and, from the command, ``startup``
       (process start to the command) and ``input_and_basis``. The time to write the files is printed, not
       stored
   * - ``settings``
     - as named
     - The options in effect, each ``{"value": ..., "source": "input" | "default"}``; units in the names
       (``mesh_cutoff_ry``, ``electronic_temperature_k``...)
   * - ``warnings``
     - --
     - Every warning of the input and of the run
   * - ``provenance``
     - --
     - The record described in :ref:`provenance`

.. _provenance:

Provenance
----------

Every run records where its numbers came from: the report starts with a compact block and ``<label>.json`` (and
``Results.provenance`` in Python) holds the full record. ``calc.run(log=print)`` prints the same block.

.. code-block:: text

   jsiesta: provenance (full record in <label>.json; JSIESTA_PROVENANCE=minimal drops host and paths):
     code        jsiesta 0.1.0, git 190a2a90bb37 (uncommitted changes)
     run         2026-12-15T13:42:27Z on myhost, Linux-7.3.6-x86_64-with-glibc2.44, Python 3.11.18
     libraries   jax 0.4.38, jaxlib 0.4.38, numpy 2.2.6, scipy 1.14.1, spglib 2.8.0
     compiled    .../jsiesta/cpp/build/libjsiesta_ffi.so (Libxc 6.2.2, CUDA no, Release build, GNU 16.2.1, FFI header of jaxlib 0.4.38)
     devices     cpu: TFRT_CPU_0
     threads     C++ kernels 8 (expected), XLA CPU 8 (expected), OpenBLAS 8/8; compilation cache off
     environment JSIESTA_COMPILATION_CACHE=off, XDG_CACHE_HOME=/home/user/.cache
     input       /home/user/si_bulk/si.fdf (sha256 0674db614413)
     pseudos     Si Si.psml (d74058dc9ee3)

Keys of ``"provenance"``: ``mode`` (``full`` or ``minimal``), ``jsiesta_version``, ``source`` (``kind``: ``git
checkout`` with ``git_commit`` and ``git_dirty``, or ``installed`` with ``install``, e.g. ``installed from
file:///...``, read from the installer's ``direct_url.json``), ``date_utc``, ``host``, ``platform``, ``python``,
``python_executable``, ``versions`` (jax, jaxlib, numpy, scipy, spglib), ``library`` (``path``, ``ffi_version``,
``libxc``, ``libxc_version``, ``cuda`` and ``build``: the record ``jsiesta_ffi_build.json`` CMake writes next to
the library, with build type, compiler, the jaxlib whose FFI header was used and where Libxc came from),
``devices`` (JAX backend and devices), ``threads``, ``compilation_cache`` (directory or ``null``),
``environment`` (the variables of the table below that are set, and every ``JAX_*``), ``input`` and
``pseudopotentials`` / ``basis_files`` (path and SHA-256 of each file read) and ``invocation``.

Thread counts marked *expected* are not reported by the libraries: for the C++ kernels it is the rule of
``cpp/include/jsiesta/threading.hpp`` (``OMP_NUM_THREADS`` capped by the hardware threads, else at most 8;
small loops run on one thread) evaluated in Python, for XLA's CPU pool the number of CPUs the process may use.
The OpenBLAS counts are read from the loaded libraries. Git is asked with a 5 s timeout and without taking the
index lock; nothing in the record can make a run fail. ``JSIESTA_PROVENANCE=minimal`` leaves out the host name and
every directory (files are named without their path; path-valued variables show ``(set)``). The user name is
never recorded.

.. _compilation-cache:

Compilation cache
-----------------

Each ``jsiesta`` invocation is a new process, which would compile every function again. The command therefore
keeps JAX's persistent compilation cache **on by default**, in ``$XDG_CACHE_HOME/jsiesta/compilation/
jsiesta-<version>_jaxlib-<version>`` (``~/.cache/jsiesta/...`` when ``XDG_CACHE_HOME`` is unset). JAX's cache
key already contains the compiled program, the compile options and the jaxlib version; the versioned directory
keeps different releases apart in addition, so after an upgrade the old directory can simply be deleted. The
cache is not bounded (JAX's size limit needs the optional ``filelock`` package): ``jsiesta --info`` shows its
size; a small run adds about 2 MB. ``JSIESTA_COMPILATION_CACHE=<dir>`` chooses another directory,
``JSIESTA_COMPILATION_CACHE=off`` or ``--no-cache`` turns it off.

The **Python interface** keeps the cache off unless asked (a library should not write into the home directory
unasked): set ``JSIESTA_COMPILATION_CACHE=<dir>`` before importing ``jax_siesta``, or call
``jax_siesta.enable_compilation_cache(dir)``. Measured on a laptop CPU (Intel i7-10510U, 8 threads; 2026-12-15),
wall time of the command, two runs each; repeated runs on this machine vary by 20 to 50 %:

.. list-table::
   :header-rows: 1
   :widths: 30 17 17 18 18

   * - Example
     - cache off
     - cache on, empty
     - cache on, second run
     - third run
   * - ``examples/si_bulk`` (2 atoms, 5 iterations)
     - 7.9 s, 8.0 s
     - 9.7 s
     - 5.9 s
     - 5.7 s
   * - ``examples/h2o`` (3 atoms, 10 iterations)
     - 6.6 s, 7.1 s
     - 8.0 s (after the Si runs)
     - 5.7 s
     - 5.6 s

The first run with an empty cache is slower (it writes the executables); results do not depend on whether an
executable came from the cache.

.. _environment-variables:

Environment variables
---------------------

The variables jsiesta reads (``jsiesta --info`` prints the same table with the values that are set). The
other pages link here.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Effect
   * - ``OMP_NUM_THREADS``
     - Threads of the C++ kernels (grid, two-centre integrals, projectors, Libxc evaluation), capped by the
       hardware threads; default at most 8. Also read by OpenBLAS when it is loaded. ``--threads`` sets it.
   * - ``JSIESTA_FFT_THREADS``
     - Workers of the plane-wave FFTs of the down-folding (``scipy.fft``); default ``-1``, all cores.
   * - ``JSIESTA_K_BATCH``
     - k-points per chunk of the k-point loop (``0``: all at once); default from a 64 MiB budget
       (:doc:`performance`).
   * - ``JSIESTA_COMPILATION_CACHE``
     - Directory of the persistent compilation cache, or ``off`` (also ``0``, ``no``, ``false``, ``none``). The
       command defaults to the directory above, the Python interface to no cache.
   * - ``XDG_CACHE_HOME``
     - Base of the command's default cache directory (default ``~/.cache``).
   * - ``JSIESTA_FFI_LIB``
     - Path of ``libjsiesta_ffi.so``. Without it the library is looked for in the installed package
       (``jax_siesta/_lib``, from ``pip install``) and then in ``cpp/build`` of the source tree (``make ffi``).
   * - ``JSIESTA_PROVENANCE``
     - ``minimal``: no host name and no directories in the report and in ``<label>.json``.
   * - ``SIESTA_PS_PATH``
     - Directories searched for ``<Label>.psml`` (and ``.ion.xml``) after ``--pseudo-dir`` and the directory of
       the input file, as in SIESTA.
   * - ``JSIESTA_GRID_PLAN_VERBOSE``
     - Print the size of the mesh plan of the C++ grid kernels when it is built (diagnostics).
   * - ``JSIESTA_GRID_DENSE_BLOCK_LIMIT``
     - Entries of the atom-pair table above which the mesh plan uses a hash; default 64e6 (:doc:`performance`).
   * - ``JSIESTA_CUDA_*``
     - GPU build only, for A/B measurements: ``JSIESTA_CUDA_PLAN_STREAM`` (unset automatic, ``1`` always stream
       the mesh plan, ``0`` never), ``JSIESTA_CUDA_PLAN_PIN=0`` and ``JSIESTA_CUDA_PLAN_OVERLAP=0`` (no page-locking,
       no copy/kernel overlap), ``JSIESTA_CUDA_PLAN_CHUNK_MB`` and ``JSIESTA_CUDA_PLAN_CHUNK_VALS`` (chunk size of
       a streamed plan), ``JSIESTA_CUDA_PLAN_VERBOSE`` (print the uploads), ``JSIESTA_CUDA_GRID_LEGACY=1`` (the
       older edge kernel), ``JSIESTA_CUDA_XC_LIBXC=1`` (semilocal functionals through Libxc on the host).
   * - ``CUDA_VISIBLE_DEVICES``, ``XLA_FLAGS``, ``JAX_*``
     - JAX's own settings (visible GPUs, XLA options, ``JAX_PLATFORMS``...). Recorded in the provenance.
   * - ``LIBXC_ROOT``, ``JSIESTA_USE_LIBXC``, ``JSIESTA_ENABLE_CUDA``
     - Build time only (``pip install``, ``make ffi``): where Libxc is, the explicit opt-out
       ``JSIESTA_USE_LIBXC=OFF``, and the GPU kernels (``ON``). See :doc:`../getting_started/installation`.
   * - ``JSIESTA_<KEY>``, ``JSIESTA_SIESTA_REF_CACHE``
     - Test suite only: the external references of ``tests/external_refs.toml`` (``JSIESTA_SIESTA_BIN``,
       ``JSIESTA_PSEUDODOJO_SR_PBE_DIR``...) and the replay cache of SIESTA runs; also
       ``JSIESTA_TEST_RSS_CLEAR_MIB``, ``JSIESTA_PLATFORM`` and ``JSIESTA_TEST_PACKAGING=1`` (the slow
       packaging test).

Restarting
----------

``DM.UseSaveDM T`` starts from ``<label>.DM`` of the run directory if it exists (a file from jsiesta or from
SIESTA with the same basis); ``MD.UseSaveXV T`` takes the geometry from ``<label>.XV`` there. A run that did not
converge still writes both, so it can be continued. Writing a converged run removes the ``.unconverged`` files
of an earlier run with the same label, and the reverse. See :doc:`restart_files`.

Band structures
---------------

.. code-block:: text

   BandLinesScale  ReciprocalLatticeVectors
   %block BandLines
      1  0.5  0.5  0.5  L
     30  0.0  0.0  0.0  \Gamma
     30  0.5  0.0  0.5  X
   %endblock BandLines

Both ``BandLinesScale`` values of SIESTA are supported (``pi/a``, the default, and
``ReciprocalLatticeVectors``). ``BandPoints`` is not.
