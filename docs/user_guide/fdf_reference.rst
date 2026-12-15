Input keywords (FDF)
====================

jsiesta reads SIESTA's FDF format: labels are case-insensitive and ``.``, ``_`` and ``-`` in them are ignored;
values may carry units; ``#``, ``!`` and ``;`` start comments; ``%block Label`` ... ``%endblock`` encloses
multi-line data; ``%include file`` and ``%block Label < file`` are followed; the first definition of a label
wins.

Numbers may use Fortran exponents (``1.d-4``, ``2.5D0``) everywhere, in single-line values and in blocks.

Every label of an input file falls into one of four classes:

1. **Interpreted**: the keywords of the tables below.
2. **Known SIESTA options that jsiesta does not implement** and that would change the calculation (DFT+U, an
   electric field, a relaxation...): listed in :ref:`fdf-unsupported`. Running without them would give a
   different calculation from the one the input describes, so their presence is an **error** (exit status 2),
   listing every offending label at once with the reason. ``jsiesta --ignore-unsupported`` (Python:
   ``Calculation.from_fdf(..., ignore_unsupported=True)``) continues without them and lists them as warnings.
3. **Requested outputs that jsiesta does not write** (``SaveRhoXC``, ``SaveHS``...; :ref:`fdf-not-produced`):
   not an error, but one warning line ``requested but not produced: SaveRhoXC (.RHOXC), ...``.
4. **Unknown labels**: a warning, with a suggestion (``did you mean ...?``) when a known label is similar. A
   label very similar to an interpreted one (``MeshCutof``, ``SpinPolarised``, ``XC.Author``) is taken as a
   misspelling whose setting would be dropped, and is an error like class 2 (overridable in the same way).
   A label that must be a block but is given on one line (or the reverse) is an error too.

Only the print-control and performance options of :ref:`fdf-ignored` are accepted without any message. Every
warning is printed in the header of the output, repeated at its end, written to standard error by the command,
stored in ``<label>.json`` under ``"warnings"`` and in ``Calculation.info["warnings"]``, and emitted with
``warnings.warn`` (category ``jax_siesta.JSiestaWarning``) by ``Calculation.from_fdf``.

Units
-----

Units are compared case-insensitively. An unknown unit is an error that names the keyword, the unit and the
accepted units; it is never replaced by the default unit.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Dimension
     - Accepted units
   * - length
     - ``Bohr``, ``Ang`` / ``Angstrom``, ``nm``, ``cm``, ``m``
   * - energy
     - ``Ha`` / ``Hartree``, ``mHa`` / ``mHartree``, ``Ry`` / ``Rydberg``, ``mRy``, ``eV``, ``meV``, and
       ``K`` / ``Kelvin`` (as k_B T, for ``ElectronicTemperature`` in particular)

Structure
---------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``SystemLabel``
     - ``siesta``
     - Prefix of the output files
   * - ``LatticeConstant``
     - 1 Bohr
     - Units: ``Bohr``, ``Ang``, ``nm``, ``cm``, ``m``. Scales the lattice blocks; it does not define a cell on
       its own
   * - ``%block LatticeVectors``
     - required
     - Rows are the lattice vectors, in units of ``LatticeConstant``. One of ``LatticeVectors`` and
       ``LatticeParameters`` is required: jsiesta does not build SIESTA's automatic cell for molecules (give a
       box large enough for the orbitals not to overlap their periodic images)
   * - ``%block LatticeParameters``
     -
     - ``a b c alpha beta gamma``. Giving both lattice blocks is an error, as in SIESTA
   * - ``NumberOfAtoms``, ``NumberOfSpecies``
     -
     - Optional; when given they must agree with the blocks (an error otherwise)
   * - ``%block ChemicalSpeciesLabel``
     - required
     - ``index Z Label``; the pseudopotential is ``Label.psml``. Ghost atoms (negative Z) are not supported.
   * - ``AtomicCoordinatesFormat``
     - ``Bohr``
     - ``Bohr``, ``Ang``, ``Fractional`` / ``ScaledByLatticeVectors``, ``ScaledCartesian`` and the
       ``NotScaledCartesian...`` names
   * - ``%block AtomicCoordinatesAndAtomicSpecies``
     - required
     - ``x y z species_index``. A malformed line is reported with the block, the line within the block, the
       file line and what was expected. Two atoms closer than 0.2 Ang (periodic images included) are an error,
       closer than 0.5 Ang a warning
   * - ``NetCharge``
     - 0
     - In units of \|e\|; positive removes electrons. The periodic Hartree term then implies a uniform
       compensating background (stated in the output). An isolated ion (vacuum along the three lattice vectors)
       gets the Madelung correction q^2 alpha/(2L) in its total energy (SIESTA's ``Emadel``, for any cell); a charged
       solid or slab gets a warning and no correction. See :doc:`slabs_molecules_charged`
   * - ``Slab.DipoleCorrection``
     - ``F``; ``T`` when ``ExternalElectricField`` is given
     - SIESTA 5's values: ``T`` / ``charge`` (the dipole from the density), ``F`` / ``none``. ``vacuum`` is not
       implemented. The old logical ``SlabDipoleCorrection`` is the same option. Needs a slab: vacuum along one
       lattice vector, normal to the other two, a neutral cell (an error otherwise; SIESTA switches the correction
       off silently when the system is not a slab). See :doc:`slabs_molecules_charged`
   * - ``%block ExternalElectricField``
     - none
     - One line ``Ex Ey Ez unit`` (``V/Ang``, ``V/nm``, ``V/m``, ``V/cm``, ``V/um``, ``V/Bohr``, ``Ry/Bohr/e``,
       ``Ha/Bohr/e``). Only for slabs and only along the normal of the slab (an error otherwise; SIESTA drops the
       in-plane part with a warning); not with ``JSiesta.UseSymmetry T``

Basis set
---------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``PAO.BasisSize``
     - ``DZP``
     - ``SZ``, ``DZ``, ``TZ``, ``QZ``, with ``P`` or ``2P`` (``SZP``, ``DZP``, ``TZP``, ``TZ2P``...);
       ``MINIMAL`` and ``STANDARD``
   * - ``PAO.EnergyShift``
     - 0.01 Ry
     - Sets the cut-off radii of the first zetas (the default of SIESTA 5)
   * - ``PAO.SplitNorm``
     - 0.15
     - Sets the radii of the inner zetas
   * - ``PAO.SplitNormH``
     - ``PAO.SplitNorm``
     - Split norm of hydrogen species; 0.5 is recommended (see :doc:`pseudos_and_basis`)
   * - ``%block PAO.Basis``
     -
     - Explicit shells with SIESTA 5.4.2's grammar (``n=``, ``P``, ``E``, ``Q``, ``S``, ``F``, radii, scale
       factors of 1); see :doc:`pseudos_and_basis` for the status of each option
   * - ``User.Basis``
     - ``F``
     - Read the basis from ``Label.ion.xml`` written by SIESTA instead of generating it

Hamiltonian
-----------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``XC.Functional`` / ``XC.Authors``
     - ``LDA`` / ``CA``
     - The functional is checked when the input is read: an unknown one (``revPBE``, ``RPBE``, ``BLYP``...) is
       an input error, and ``XC.Functional VDW`` (``DRSLL``, ``LMKLL``, ``KBM``, ``C09``, ``BH``, ``VV``) is
       rejected because vdW-DF functionals are not implemented (rVV10 is available with
       ``JSiesta.Dispersion RVV10``). ``LDA``: ``CA`` (= ``PZ``), ``PW92``. ``GGA``: ``PBE``, ``PBEsol``. Also
       accepted as ``XC.Authors``:
       ``R2SCAN``, ``SCAN``, ``TPSS``, and ``LIBXC-<x>+<c>`` with Libxc numbers. Hybrid functionals:
       ``XC.Authors HSE06``, ``PBE0``, ``B3LYP``, or a Libxc hybrid id. ``PBE0`` and ``B3LYP`` (full-range
       exchange) need, in a crystal, a k-point mesh at least as fine as the range of the orbitals (the error
       message gives the divisions) and an insulator. Hybrids work for every ``Spin`` mode (energies,
       eigenvalues, forces and stress) and are much slower than a GGA.
   * - ``HFX.NumberOfGaussians``
     - 5
     - jsiesta only. Gaussians fitted to each orbital shell for the exact exchange of a hybrid functional.
   * - ``HFX.ScreeningTolerance``
     - 1e-7
     - jsiesta only. Four-centre integrals whose bound times the density matrix is below this (Hartree) are
       skipped.
   * - ``HFX.PatternScale``
     - 1
     - jsiesta only. The density matrix and the exchange matrix are kept for orbital pairs within this multiple
       of the sum of their radii (1: pairs that overlap, as in HONPAS). Larger values reduce the truncation
       error of the exact exchange at a higher cost; semilocal terms are not affected.
   * - ``HFX.Method``
     - ``FourCentre``
     - jsiesta only. ``FourCentre``: four-centre integrals of the Gaussian fits (as HONPAS). ``LocalRI``: local
       resolution of the identity (pair-atomic auxiliary functions), for energies and eigenvalues only (forces
       and stress raise an input error; set ``JSiesta.ForcesAndStress F``). Its error and cost are measured on
       the hybrid-functional theory page.
   * - ``HFX.RI.Threshold``
     - 1e-4
     - jsiesta only, ``HFX.Method LocalRI``. Pivot threshold of the auxiliary functions built from products of
       the orbital Gaussians of a species; smaller values give more functions.
   * - ``HFX.RI.ExtraThreshold``
     - 1e-2
     - jsiesta only, ``HFX.Method LocalRI``. Pivot threshold of the additional primitive auxiliary functions
       (including two angular momenta above the products).
   * - ``Spin``
     - ``none``
     - ``none``, ``polarized``, ``non-collinear``, ``spin-orbit``. The older ``SpinPolarized``,
       ``NonCollinearSpin`` and ``SpinOrbit`` flags work too. Spin-orbit needs fully relativistic PSML files.
   * - ``%block DM.InitSpin``
     - all atoms +1
     - ``atom moment [theta phi]``; ``+`` / ``-`` for the sign only; angles in degrees for non-collinear runs
   * - ``MeshCutoff``
     - 300 Ry
     - The mesh used is the smallest one that gives at least this cutoff
   * - ``Mesh.SubDivisions``
     - 2
     -
   * - ``Mesh.Sizes``
     -
     - Explicit mesh ``n1 n2 n3``
   * - ``%block Grid.CellSampling``
     - none
     - Grid-cell sampling against the egg-box effect: one point ``f1 f2 f3`` per line, a rigid displacement of
       all atoms by ``f1 a1/N1 + f2 a2/N2 + f3 a3/N3`` (fractions of the mesh cell). The mesh terms are averaged
       over the undisplaced and the displaced positions. ``Grid.CellSampling [n1 n2 n3]`` gives SIESTA's
       regular set (``[1 1 1]`` or an empty list: the cell centre ``0.5 0.5 0.5``; ``[2 2 2]``: 7 points).
       ``GridCellSampling`` is the same label. Each point costs one more mesh pass per SCF iteration. Not with
       ``JSiesta.UseSymmetry``, non-collinear spin, hybrid or meta-GGA functionals, rVV10, a slab dipole
       correction or an external field (input error). See :ref:`egg-box`.
   * - ``JSiesta.Grid.CellSampling.SCF``
     - ``T``
     - jsiesta only. ``T``: average in every SCF iteration, so that forces and stress are derivatives of the
       reported energy. ``F``: SIESTA's way, the average after the SCF at its density matrix; the forces and
       stress are then not derivatives of the energy (the output says so). ``T`` cannot be combined with
       ``JSiesta.Mix.Kerker.q0sq``.
   * - ``DFTD3``
     - ``F``
     - DFT-D3(BJ) dispersion (needs the ``dftd3`` package)
   * - ``JSiesta.Dispersion``
     - ``none``
     - ``D3`` or ``RVV10`` (jsiesta extension)

Brillouin zone and occupations
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``%block kgrid.MonkhorstPack``
     - Gamma
     - Diagonal grids only; the fourth column is the displacement. The list form
       ``kgrid.MonkhorstPack [n1 n2 n3]`` (no displacement) is read too; giving both forms is an error.
       ``kgrid.Cutoff`` and ``kgrid.File`` are not supported (errors).
   * - ``JSiesta.UseSymmetry``
     - ``F``
     - Use the space group: irreducible k-points, symmetrised density matrix, forces and stress (jsiesta
       extension). ``kgrid.UseSymmetry`` is accepted as an alias.
   * - ``ElectronicTemperature``
     - 300 K
     - Units ``K``, ``eV``, ``meV``, ``Ry``... The smearing width of every occupation function is
       :math:`k_B T`, as in SIESTA.
   * - ``OccupationFunction``
     - ``FD``
     - ``FD`` (Fermi-Dirac), ``MP`` (Methfessel-Paxton) or ``Cold`` (Marzari-Vanderbilt cold smearing); other
       values are errors. See :ref:`metals-smearing` for the energies printed (``Total``, ``FreeEng``,
       ``E(sigma->0)``).
   * - ``OccupationMPOrder``
     - 1
     - Order :math:`N` of ``MP`` (0 is Gaussian smearing; at most 10). An error without ``OccupationFunction MP``,
       where SIESTA ignores it.
   * - ``Spin.Fix`` (``FixSpin``)
     - ``F``
     - Fix the total spin moment :math:`N_\uparrow - N_\downarrow` to ``Spin.Total``: two Fermi levels, both
       printed (``Fermi_up``, ``Fermi_dn``). Collinear spin (``Spin polarized``) only, as in SIESTA; otherwise
       an error. The newer name wins when both are given.
   * - ``Spin.Total`` (``TotalSpin``)
     - 0
     - The fixed moment in Bohr magnetons (:math:`N_\uparrow - N_\downarrow`, SIESTA's convention). An error
       without ``Spin.Fix T`` (SIESTA ignores it then).
   * - ``SolutionMethod``
     - ``diagon``
     - Diagonalisation is the only solver; other values are unsupported options

Self-consistency
----------------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``MaxSCFIterations``
     - 100
     -
   * - ``SCF.DM.Tolerance`` (``DM.Tolerance``)
     - 1e-5
     - SIESTA's default is 1e-4
   * - ``SCF.H.Tolerance``
     - 1e-5 Ha (0.27 meV)
     - SIESTA's default is 1 meV
   * - ``SCF.FreeE.Tolerance``
     - 1e-6 Ha
     - Always applied
   * - ``SCF.Mix``
     - ``Hamiltonian``
     - ``Hamiltonian`` or ``density``
   * - ``SCF.Mixer.Method``
     - Tikhonov-Pulay
     - ``pulay`` or ``broyden`` select those; the default is jsiesta's regularised Pulay with an adaptive
       controller
   * - ``SCF.Mixer.Weight`` (``DM.MixingWeight``)
     - automatic
     - Chosen from the system when absent
   * - ``SCF.Mixer.History`` (``DM.NumberPulay``)
     - automatic
     -
   * - ``JSiesta.Mix.Kerker.q0sq``
     - 0 Ry (off)
     - jsiesta only. With a positive value (an energy, :math:`\hbar^2 q_0^2/2m`; Ry by default) and
       ``SCF.Mix Hamiltonian`` the effective potential on the mesh is mixed and the long-wavelength part of its
       residual is damped by :math:`(q^2 + p\,q_0^2)/(q^2 + q_0^2)` (Kerker), for metals and slabs in long cells
       (:doc:`troubleshooting`, where 0.3 Ry is recommended). The weight then defaults to 0.7. Spin none and
       polarized, LDA and GGA functionals without exact exchange; not with ``SCF.Mix density``. SIESTA's ``SCF.Kerker.q0sq`` acts only
       on its charge mixing (``SCF.Mix charge``), which jsiesta does not have
   * - ``JSiesta.Mix.Kerker.Floor``
     - 0
     - The factor :math:`p` in ``[0, 1)`` kept at the longest wavelengths; a small value (0.1) keeps some of the
       longest-wavelength step for insulating regions; it was not better than 0 on the benchmark
   * - ``Diag.Algorithm``
     - automatic
     - Which states the SCF computes at every k-point (:ref:`eigensolver-performance`). ``Divide-and-Conquer``,
       ``NoExpert`` and ``QR`` (each also with ``-2stage``) select the full spectrum by the compiled dense solver;
       ``MRRR``, ``Expert`` and ``ELPA`` the lowest states only, by a LAPACK subset driver (``dsyevr``/``zheevr``)
       after a Cholesky reduction. Without the keyword jsiesta takes the subset solver on a CPU from 1000 basis
       functions (spinor components counted) and the full one otherwise and on a GPU. Results are the same
       either way; the output names the solver and the number of states. ELPA itself is not used
   * - ``NumberOfEigenStates``
     - occupied + max(16, occupied/4)
     - States per k-point and spin channel of the subset solver, as in SIESTA: a negative value adds its
       magnitude to the occupied states; the count is at least the occupied states plus one and at most the basis.
       Whenever the highest computed state could still hold charge (its occupation above 1e-14) jsiesta adds
       states (by half, at least 16) and says so; it never drops charge. Selects the subset solver when
       ``Diag.Algorithm`` is absent; an input error with a full-spectrum ``Diag.Algorithm``. SIESTA's default is
       every state
   * - ``SCF.MustConverge``
     - ``T``
     - Exit status 1 without convergence; in Python the default of ``run(must_converge=...)``
   * - ``SCF.DM.Converge``, ``SCF.H.Converge``, ``SCF.FreeE.Converge``
     - ``T``, ``T``, ``F``
     - jsiesta always applies all three criteria; ``SCF.DM.Converge F`` and ``SCF.H.Converge F`` are
       unsupported options
   * - ``MD.TypeOfRun``, ``MD.Steps`` (``MD.NumCGsteps``), ``MD.InitialTimeStep``, ``MD.FinalTimeStep``
     - ``CG``, 0
     - Single points only: a relaxation (``CG``, ``Broyden``, ``FIRE``) with steps, molecular dynamics
       (``Verlet``, ``Nose``... with ``MD.FinalTimeStep`` above ``MD.InitialTimeStep``) or another run type
       (``FC``, ``Lua``...) is an unsupported option. Drive relaxations from Python (tutorial on molecular
       geometry). The other ``MD.*`` options are accepted silently: they only steer what is not run

Files and post-processing
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Keyword
     - Default
     - Notes
   * - ``DM.UseSaveDM``, ``File.DM.Init``
     - ``F``
     - Start from a ``.DM`` file in the run directory (``--out-dir`` or the current directory; not the
       directory of the input file, as in SIESTA). A missing file is a warning that gives the full path searched
   * - ``MD.UseSaveXV``
     - ``F``
     - Geometry from the ``.XV`` file in the run directory
   * - ``UseSaveData``
     - ``F``
     - Both of the above
   * - ``CDF.Save``
     - ``F``
     - Also write ``<label>.nc``
   * - ``%block BandLines``, ``BandLinesScale``
     -
     - Write ``<label>.bands``
   * - ``WriteMullikenPop`` (``Charge.Mulliken.Format``; ``Charge.Mulliken``)
     - 0
     - The Mulliken charges of the atoms are always printed. 1: also per orbital; 2: also the overlap
       populations of atom pairs; 3: as 2, with a line saying that orbital overlap populations are not
       produced. ``Charge.Mulliken`` other than ``none`` means level 1 (:doc:`analysis`)
   * - ``WriteHirshfeldPop`` (``Charge.Hirshfeld``)
     - ``F``
     - Print Hirshfeld charges (free-atom densities of the pseudopotential files) and store them in ``.json``
   * - ``%block ProjectedDensityOfStates``
     -
     - One line ``E1 E2 sigma npoints unit``, or ``EF E1 E2 sigma npoints unit`` with energies relative to the
       Fermi level; ``sigma`` is SIESTA's Gaussian width parameter. Writes ``<label>.DOS``, ``<label>.PDOS``
       and ``<label>.pdos.json``
   * - ``PDOS.kgrid.MonkhorstPack`` (``DOS.kgrid.MonkhorstPack``)
     - SCF grid
     - k-grid of the DOS and PDOS (non-self-consistent), block or ``[n1 n2 n3]``; diagonal grids only
   * - ``SaveRho``, ``SaveDeltaRho``
     - ``F``
     - Write the valence (spin) density and ``rho - rho_atoms`` as ``<label>.RHO.cube`` and
       ``<label>.DRHO.cube`` (Gaussian cube, e/Bohr³; one file per spin component). SIESTA's binary files are
       not written
   * - ``SaveElectrostaticPotential``, ``SaveNeutralAtomPotential``, ``SaveTotalPotential``
     - ``F``
     - Write ``V_NA + V_H[rho - rho_atoms]``, ``V_NA`` and that plus ``V_xc`` as ``<label>.VH.cube``,
       ``<label>.VNA.cube`` and ``<label>.VT.cube`` (Hartree)
   * - ``JSiesta.ForcesAndStress``
     - ``T``
     - ``F`` stops after the energy: no forces, stress or ``.FA`` (not a SIESTA keyword); in Python the default
       of ``run(compute_forces_stress=...)``

Down-folding to a lattice model
-------------------------------

With a ``%block Downfold.Orbitals`` the command down-folds the converged calculation to a lattice model of
localised orbitals with a constrained-RPA interaction and writes ``<label>_hr.dat`` and ``<label>.downfold.h5``
(:doc:`../tutorials/10_effective_model`). These labels do not exist in SIESTA. Atoms, bands, orbitals and lattice
vectors are counted from one. Exactly one of ``Downfold.Bands``, ``Downfold.Window`` and ``Downfold.OuterBands``
is needed. Calculations with spin polarisation are not handled.

.. list-table::
   :header-rows: 1
   :widths: 34 14 52

   * - Label
     - Default
     - Meaning
   * - ``%block Downfold.Orbitals``
     -
     - One trial orbital per line: atom, ``l``, ``m`` (SIESTA convention) and optionally the zeta
   * - ``Downfold.Bands``
     -
     - First and last of the target bands, when no other band crosses them
   * - ``Downfold.Window``
     -
     - Energy window relative to the Fermi level that contains the target bands (two values, eV)
   * - ``Downfold.OuterBands``
     -
     - First and last of the bands from which an entangled target space is built
   * - ``Downfold.FrozenWindow``
     -
     - Window relative to the Fermi level whose bands the model reproduces exactly (two values, eV)
   * - ``Downfold.Method``
     - ``disentanglement``
     - Constrained polarisation for entangled bands: ``disentanglement`` or ``weighted``
   * - ``Downfold.Correlated``
     - all
     - First and last of the orbitals whose interaction is computed
   * - ``Downfold.ScreeningStates``
     - all
     - Disentanglement method: first and last of the model states (in order of energy) left out of the screening
   * - ``Downfold.MinProjection``
     - ``0``
     - Leave out outer bands with a smaller projection on the trial orbitals (selection by symmetry)
   * - ``Downfold.kgrid``
     - SCF grid
     - Three divisions of the mesh of k-points and wavevectors
   * - ``Downfold.Cutoff``
     - ``10 Ry``
     - Plane-wave cut-off of the dielectric matrix
   * - ``Downfold.DensityCutoff``
     - six times
     - Plane-wave cut-off of the products of two orbitals
   * - ``Downfold.InteractionRange``
     - ``0 Bohr``
     - Also compute the interaction between cells up to this distance
   * - ``Downfold.Truncation``
     -
     - Number of the lattice vector normal to a layer: Coulomb interaction cut off between periodic images
   * - ``Downfold.Frequency``
     - ``0 eV``
     - Imaginary frequency of the screening
   * - ``Downfold.Closure``
     - ``T``
     - Correction for the transitions the basis cannot represent
   * - ``Downfold.Interaction``
     - ``T``
     - ``F`` stops after the hopping integrals
   * - ``Downfold.Spreads``
     - ``T``
     - Compute centres and spreads of the orbitals

.. _fdf-unsupported:

SIESTA options that jsiesta does not implement
----------------------------------------------

Each of these is an input error (exit status 2) unless ``--ignore-unsupported`` is given; all offending labels
are listed at once. "When" says which values are offending; a block with the label always is.

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Label
     - When
     - Reason or alternative
   * - ``SolutionMethod``
     - not ``diagon``
     - only diagonalisation is implemented (no order-N, PEXSI, ELSI, CheSS, OMM, TranSIESTA)
   * - ``PAO.BasisType``
     - not ``split``
     - only the split-norm basis is generated
   * - ``DFTU.*``, ``LDAU.*`` (labels and blocks)
     - present
     - DFT+U is not implemented
   * - ``Slab.DipoleCorrection``
     - ``vacuum``
     - the dipole field from the potential in a vacuum region is not implemented; ``T`` (``charge``) computes it
       from the density. With ``--ignore-unsupported`` ``vacuum`` is taken as ``charge``
   * - ``Slab.DipoleCorrection.Origin``, ``Slab.DipoleCorrection.Vacuum``
     - present
     - the origin is not read (jsiesta places the cut of the correction in the vacuum itself; for a neutral slab
       the dipole does not depend on the origin); the vacuum block belongs to the ``vacuum`` mode
   * - ``Geometry.Hartree``, ``Geometry.Charge``
     - present
     - charge confinement / added potentials and charges are not implemented
   * - ``kgrid.Cutoff``, ``kgrid.File``
     - present
     - give the k-grid as ``%block kgrid.MonkhorstPack`` or ``kgrid.MonkhorstPack [n1 n2 n3]``
   * - ``SuperCell``
     - present
     - give the supercell geometry itself
   * - ``Zmatrix``, ``ZM.*``
     - present
     - Z-matrix input is not implemented; give ``AtomicCoordinatesAndAtomicSpecies``
   * - ``Geometry.Constraints``
     - present
     - constraints (of relaxations) are not implemented
   * - ``AtomicCoordinatesOrigin``
     - present
     - shift the coordinates yourself
   * - ``UseStructFile``
     - true
     - the geometry is read from the input file only
   * - ``Spin.Spiral``, ``Spin.OrbitStrength``
     - present
     - spin spirals and scaled spin-orbit coupling are not implemented
   * - ``DM.InitSpinAF``
     - true
     - antiferromagnetic starting moments are not generated; give ``%block DM.InitSpin``
   * - ``SimulateDoping``, ``Harris_functional``
     - true
     - not implemented
   * - ``XC.mix``
     - present
     - functional mixtures; use ``XC.Authors`` or ``LIBXC-<x>+<c>``
   * - ``SyntheticAtoms``, ``PS.KBprojectors``, ``PS.lmax``
     - present
     - synthetic atoms are not supported; the projectors are those of the PSML file
   * - ``SCF.Mixers``, ``SCF.Mixer.Kick``, ``SCF.Mixer.Kick.Weight``, ``DM.NumberKick``,
       ``DM.KickMixingWeight``, ``SCF.Mixer.Variant``, ``SCF.Mixer.Restart``, ``SCF.Mixer.Linear.After``,
       ``SCF.Mix.First``, ``DM.MixSCF1``, ``SCF.Mix.Spin``
     - present
     - SIESTA's mixer chains, kicks, variants and first-step options are not implemented; jsiesta mixes from the
       first iteration with ``SCF.Mixer.Method``, ``.Weight`` and ``.History``
   * - ``SCF.DM.Converge``, ``SCF.H.Converge``; ``SCF.EDM.Converge``
     - false; true
     - jsiesta always applies the dDmax and dHmax criteria; the EDM criterion is not implemented
   * - ``SCF.Read.Charge.NetCDF``, ``SCF.Read.Deformation.Charge.NetCDF``
     - true
     - restarts from a charge density are not implemented (use ``.DM`` or ``.nc``)
   * - ``MD.TypeOfRun``
     - not a single point
     - see the self-consistency table: relaxations and dynamics are not run
   * - ``MD.VariableCell``
     - true
     - variable-cell relaxations are not implemented (the stress is computed)
   * - ``BandPoints``, ``LocalDensityOfStates``, ``WaveFuncKPoints``
     - present
     - these analyses are not implemented; use ``%block BandLines`` and ``Results.eigenvalues_ev`` /
       ``band_structure``
   * - ``PDOS.kgrid.Cutoff``, ``DOS.kgrid.Cutoff``, ``PDOS.kgrid.File``
     - present
     - give the PDOS k-grid as ``%block PDOS.kgrid.MonkhorstPack``
   * - ``TS.*``, ``TBT.*``
     - present
     - TranSIESTA / TBtrans (NEGF) are not implemented
   * - ``Lua.Script``
     - present
     - Lua scripting is not supported
   * - ``PAO.SplitTailNorm``, ``PAO.FixSplitTable``, ``PAO.NewSplitCode``, ``PAO.OldStylePolOrbs``
     - true
     - basis-generation options not implemented in jsiesta's generator
   * - ``PAO.SoftDefault``, ``PAO.SoftInnerRadius``, ``PAO.SoftPotential``, ``PAO.Polarization.Scheme``,
       ``PAO.EnergyPolarizationShift``, ``PAO.EnergyCutoff``, ``PAO.EnergyPolCutoff``, ``PAO.ContractionCutoff``
     - present
     - basis-generation options not implemented in jsiesta's generator (soft confinement is set per shell
       with ``E`` in ``%block PAO.Basis``)
   * - ``PAO.Polarization.NonPerturbative``, ``PAO.NonPerturbative.Polarization.Orbitals``
     - true
     - non-perturbative polarisation orbitals are not generated; write the polarisation shell explicitly in
       ``%block PAO.Basis``
   * - ``PAO.Polarization.NonPerturbative.Fallback``
     - false
     - perturbative polarisation orbitals with a node are not generated

.. _fdf-not-produced:

Requested outputs that are not produced
---------------------------------------

When set to a true (or non-zero) value these give one warning line ``requested but not produced: ...``; the
run goes on.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Label
     - Output SIESTA would write
   * - ``SaveRhoXC``, ``SaveTotalCharge``, ``SaveIonicCharge``, ``SaveBaderCharge``, ``SaveInitialChargeDensity``
     - densities on the mesh (``.RHOXC``, ``.TOCH``, ``.IOCH``, ``.BADER``, ``.RHOINIT``); ``SaveRho`` and
       ``SaveDeltaRho`` write cube files (:doc:`analysis`)
   * - ``SaveHS``, ``Write.HSX``, ``WriteHS``
     - ``.HSX`` / ``.HS``; ``CDF.Save T`` writes H and S to ``<label>.nc``
   * - ``MullikenInSCF``, ``WriteVoronoiPop``
     - Mulliken populations at every SCF step (the final ones are printed), Voronoi populations
   * - ``COOP.Write``, ``WriteWaveFunctions``, ``WriteDenchar``
     - ``.fullBZ.WFSX``, ``.WFS``, ``.PLD`` / ``.DIM``
   * - ``WriteCoorXmol``, ``WriteCoorCerius``, ``WriteMDXmol``, ``WriteMDHistory``, ``WriteCoorStep.XYZ``
     - ``.xyz``, ``.xtl``, ``.ANI``, ``.MD``
   * - ``WriteIonPlotFiles``, ``XML.Write``, ``WriteDM.NetCDF``, ``WriteDMHS.NetCDF``
     - ion plot files, ``.xml``, the netCDF density-matrix files

.. _fdf-ignored:

Accepted and ignored without a message
--------------------------------------

Print-control and performance options that cannot change the results: ``SystemName``, ``LongOutput``,
``WriteCoorInitial``, ``WriteCoorStep``, ``WriteForces``, ``WriteKpoints``, ``WriteEigenvalues``,
``WriteKbands``, ``WriteBands``, ``WriteDM``, ``WriteDM.End.Of.Cycle``, ``Write.DM``, ``WriteCoorPrecision``
(jsiesta always writes the ``.DM``), ``DirectPhi``,
``BlockSize``, ``ProcessorY``, ``Mesh.ProcessorX/Y/Z``, ``UseSpatialDecomposition``,
``UseDomainDecomposition``, ``TimerReportThreshold``, ``UseTreeTimer``, ``AllocReportLevel``,
``AllocReportThreshold``, ``AtomicMass``, ``SCF.FreeE.Converge`` (the energy criterion is always applied), and
every label starting with ``Diag.``, ``PEXSI.``, ``ELSI.``, ``OMM.``, ``ON.``, ``CheSS.``, ``Optim.`` or ``MD.``
other than those in the tables above (they steer solvers that are not used and relaxations that are rejected).
