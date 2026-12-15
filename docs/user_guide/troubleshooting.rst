Troubleshooting
===============

``jsiesta: error in the installation: the compiled jsiesta library ... cannot be loaded``
   The kernels are not built. The message lists the places searched (``jsiesta --info`` too): ``JSIESTA_FFI_LIB``,
   ``jax_siesta/_lib`` of the installed package, ``cpp/build`` of the source tree. Install with
   ``LIBXC_ROOT=/path/to/libxc pip install <jsiesta source>``, which builds the library into the package, or in
   a development set-up build it with ``LIBXC_ROOT=/path/to/libxc make ffi``; or set ``JSIESTA_FFI_LIB`` to the
   path of an existing ``libjsiesta_ffi.so``. An ``JSIESTA_FFI_LIB`` that does not point to a file is reported
   as such. The library is loaded before anything else, so ``jsiesta --check`` shows this at once.

``libxc.so.N: cannot open shared object file``
   The library was built against a Libxc that has since moved or been removed: it records the Libxc directory
   of the build in its run path. Reinstall (``pip install --force-reinstall --no-deps <jsiesta source>``) or
   rerun ``make ffi`` against the Libxc now present (:doc:`../getting_started/installation`).

``Libxc was not found, and JSIESTA_USE_LIBXC is ON`` (while installing)
   ``pip install`` and ``make ffi`` need Libxc unless told otherwise. Give its location with ``LIBXC_ROOT``,
   ``CMAKE_PREFIX_PATH`` or ``PKG_CONFIG_PATH``, install it system-wide (``apt install libxc-dev``), or build
   without it explicitly with ``JSIESTA_USE_LIBXC=OFF`` (no meta-GGAs and no hybrids then).

``FFI handler registration ... the handler's API version ... is incompatible with the framework's API version``
   The library was compiled against the FFI header of a newer jaxlib than the one installed. ``pip install``
   uses the oldest supported header and avoids this; for ``make ffi`` build against the environment's own
   jaxlib (``VIRTUAL_ENV``) or upgrade jaxlib.

``jsiesta: error in the input: ...``
   The input cannot be run as written (exit status 2). The message names the keyword; for a block it gives the
   line within the block, the file line and what was expected. Frequent cases: an unknown unit (``5.43 A``
   instead of ``5.43 Ang``), a missing ``%block LatticeVectors`` (jsiesta does not build SIESTA's automatic cell
   for molecules), ``NumberOfAtoms`` disagreeing with the coordinates, two atoms closer than 0.2 Ang (usually a
   cell or coordinates in the wrong unit).

``N input option(s) cannot be honoured by jsiesta``
   The listed SIESTA options are not implemented (DFT+U, an electric field, a relaxation...) or a label looks misspelt (``MeshCutof: ... did you mean MeshCutoff?``). Running without them
   would give a different calculation from the one the input describes. Correct the spelling, remove the option,
   or rerun with ``--ignore-unsupported`` (Python: ``ignore_unsupported=True``) to continue without them; see
   :ref:`fdf-unsupported`.

``No pseudopotential X.psml in ...``
   The file name must be the species label of ``ChemicalSpeciesLabel`` plus ``.psml``. Use ``--pseudo-dir`` or
   ``SIESTA_PS_PATH``. If the message mentions a ``.psf`` file: only PSML is supported; PseudoDojo distributes
   PSML files.

``WARNING: input label X is not used by jsiesta``
   The keyword had no effect: it is not a SIESTA option jsiesta knows. A suggestion follows when a known label
   is similar. ``requested but not produced: ...`` lists output files SIESTA would write and jsiesta does not.

``XC functional 'revPBE' is not available in jsiesta``
   The functional is checked when the input is read. Names accepted: ``LDA``/``CA``/``PZ``, ``PW92``, ``PBE``,
   ``PBEsol``, ``R2SCAN``, ``SCAN``, ``TPSS``, or ``LIBXC-<x>+<c>``; hybrids ``HSE06``, ``PBE0``, ``B3LYP``.
   Meta-GGAs and hybrids need a build with Libxc. ``XC.Functional VDW`` (vdW-DF: ``DRSLL``, ``LMKLL``...) is not
   implemented; for van der Waals interactions use ``JSiesta.Dispersion RVV10`` (or ``D3``) with a GGA.

``jsiesta: internal error: ...`` (exit status 3)
   A numerical breakdown of the SCF (non-finite energies; check the geometry and the starting density) or a bug.
   Rerun with ``--traceback`` and include the traceback in a bug report.

``... has full-range exact exchange. Its lattice sum needs a k-point mesh with at least ...``
   ``PBE0`` and ``B3LYP`` in a periodic system need a k-point mesh whose supercell is larger than the range of
   the orbital pairs; the message gives the smallest divisions. For a molecule, enlarge the cell until no
   orbital reaches a periodic image. Otherwise use the screened hybrid ``HSE06``.

The SCF does not converge
   The command exits with status 1 and writes ``<label>.FA.unconverged`` (not ``.FA``), the restart files and
   ``<label>.json`` with ``"converged": false``; in Python ``run`` raises ``SCFConvergenceError`` with the
   partial results in ``.results``. Look at the SCF table. For metals and magnetic systems raise ``ElectronicTemperature`` (for example 25 meV),
   or use ``OccupationFunction MP`` or ``Cold`` with 0.1 to 0.3 eV (:ref:`metals-smearing`), give sensible
   starting moments in ``DM.InitSpin``, or try ``SCF.Mix density``. A magnetic system that oscillates between
   moments can be converged at a fixed moment (``Spin.Fix T``, ``Spin.Total``) and then restarted without the
   constraint from that density matrix. Raising ``MaxSCFIterations`` only helps if ``dDmax`` is still decreasing.

   *Metals and slabs in long cells* (charge sloshing: ``dHmax`` jumps to several eV in the first iterations and
   the iteration count grows with the cell length). Recipe, in this order:

   1. Switch on the Kerker preconditioner of the Hamiltonian mixing:

      .. code-block:: none

         JSiesta.Mix.Kerker.q0sq   0.3 Ry
         # SCF.Mixer.Weight then defaults to 0.7

      (Python: ``kerker_q0sq_ry=0.3``). The mesh potential is mixed instead of the matrix, and
      the long-wavelength part of its residual is damped. On bare Si(001) slabs of 8, 16 and 32 layers
      it cut the iterations from 15, 24 and 36 to 12, 16 and 33, and on a 16-atom vanadium cell 25 Angstrom long
      from 9 to 6; it cost one or two iterations on bulk Si and on a water layer.
   2. Otherwise a plain ``SCF.Mixer.Method broyden`` or a larger ``SCF.Mixer.History`` (10 to 12).
   3. For a metal, a smearing width of 0.1 eV or more (``OccupationFunction MP`` or ``Cold``).

   The preconditioner does not help, and costs one more mesh pass per iteration, for bulk cells of a few
   Angstrom, molecules and insulators; it is not available with ``SCF.Mix density``, non-collinear spin, meta-GGA
   or hybrid functionals. The converged results do not depend on it (to the SCF tolerances).

``The Fermi level found for ... occupations gives an electron count off by ...``
   The search for the Fermi level of Methfessel-Paxton or cold occupations (whose electron count is not monotone
   in the Fermi level) did not meet the electron count to 1e-10 N. It has not happened in the tests; a much larger
   width or ``OccupationFunction FD`` avoids it. Please report the input.

``The magnetic group ... has operations combined with time reversal``
   A fixed spin moment with ``JSiesta.UseSymmetry T`` and antiferromagnetic starting moments: those operations
   exchange the spin channels and would force the moment to zero. Give starting moments of one sign, or turn the
   symmetry off.

The energy of a metal changes with ``ElectronicTemperature``
   With Fermi-Dirac occupations the free energy moves by about :math:`\sigma^2` times the density of states.
   Compare ``E(sigma->0)`` (``energy_extrapolated_ev``) instead, or use ``OccupationFunction MP`` / ``Cold``,
   whose energies depend far less on the width; converge the k-mesh at the width you use
   (:ref:`metals-smearing`).

The total force is not zero, or forces look noisy
   The mesh is too coarse (egg-box effect): raise ``MeshCutoff``, or average over displacements of the mesh with
   ``%block Grid.CellSampling`` (:ref:`egg-box`). With shifted k-grids on fcc or hexagonal primitive cells, use an
   unshifted grid or ``JSiesta.UseSymmetry T``.

Results differ from SIESTA by tens of meV
   Expected when each code generates its own basis. Use ``User.Basis T`` with SIESTA's ``.ion.xml`` files for a
   like-for-like comparison, and the same mesh (``Mesh.Sizes``) and k-points.

The process is killed
   Out of memory: reduce the k-grid (use symmetry), the mesh cutoff or the basis, and see the memory section of
   :doc:`performance`.

The first calculation is slow
   Compilation. The command keeps compiled functions in a cache, so a second run of the same system is faster;
   check that the cache is on with ``jsiesta --info``. See :doc:`performance` and :ref:`compilation-cache`.

Where to ask
   Open an issue at https://github.com/abotello00/jsiesta/issues with the input file and the output.
