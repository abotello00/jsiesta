Differences from SIESTA
=======================

jsiesta implements the SIESTA *method* for a deliberately small scope. This page lists what a SIESTA user will
find different.

Not implemented
---------------

* **Geometry relaxation, molecular dynamics, phonons.** Only single points. Forces and stress are available, so
  relaxations can be driven from Python (tutorial on molecular geometry).
* **Pseudopotential formats other than PSML** (``.psf``, ``.vps``).
* **Solvers other than diagonalisation** (order-N, PEXSI, ELSI, TranSIESTA).
* **DFT+U, van der Waals density functionals other than rVV10.**
* **Electrostatic corrections partly.** The slab dipole correction (``Slab.DipoleCorrection T``) and a field
  normal to a slab are implemented, ``Slab.DipoleCorrection vacuum`` and ``.Origin`` are not; there is no
  correction for charged slabs (``Geometry.Charge``, ``Geometry.Hartree``) and no field on molecules or solids
  (:doc:`slabs_molecules_charged`).
* **Non-diagonal k-point grids, ``kgrid.Cutoff``, ``BandPoints``**.
* **Ghost atoms, synthetic atoms, Z-matrix input, constraints**.
* **Outputs:** wavefunctions, COOP, the ``.HSX`` file (the ``.nc`` file holds H and S), ``.PDOS.xml``, Voronoi
  populations, orbital overlap populations (``WriteMullikenPop 3``). Densities and potentials on the mesh are
  written as Gaussian cube files, not in SIESTA's binary format (:doc:`analysis`).
* **MPI.** Parallelism is by threads and GPU.

Beyond SIESTA
-------------

* **Hybrid functionals** (``XC.Authors HSE06``, ``PBE0``, ``B3LYP``), with the method of
  HONPAS: the exact exchange is computed from Gaussian fits of the orbitals. Energies, eigenvalues, forces and
  stress, for every ``Spin`` mode, at a cost far above a GGA: 7 s for a full build of the exchange matrix
  for bulk Si with a single-zeta basis and three Gaussians per orbital on an eight-thread laptop, less in the
  later SCF steps. Compared with HONPAS for bulk Si with the same orbitals and Gaussians: the exchange energy
  agrees to 0.3 meV and the band energies to 4 meV. The stress HONPAS prints for a hybrid does not contain the
  exchange term; the one of jsiesta is the strain derivative of the energy.

Different defaults
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Setting
     - jsiesta
     - SIESTA 5
   * - SCF tolerances
     - dDmax 1e-5, dHmax 1e-5 Ha (0.27 meV), and an energy criterion 1e-6 Ha
     - 1e-4 and 1 meV
   * - Mixer
     - regularised (Tikhonov) Pulay on the Hamiltonian with an adaptive step controller; weight and history
       chosen from the system
     - Pulay on the Hamiltonian, weight 0.25, history 2
   * - Max. SCF iterations
     - 100
     - 1000
   * - k-point reduction
     - time reversal (k / -k pairs solved once) for ``Spin`` none and polarized; the full space group with
       ``JSiesta.UseSymmetry T``
     - time reversal
   * - Unit cell
     - required (``LatticeVectors`` or ``LatticeParameters``)
     - built automatically for molecules when absent

The keywords for all of these work as in SIESTA when given explicitly. The physical defaults (mesh cutoff
300 Ry, LDA, 300 K, DZP with an energy shift of 0.01 Ry, one Bohr magneton per atom for a spin-polarised start)
are SIESTA's and are the same for an input file and the Python interface (:doc:`python_interface`).

Input handling
--------------

SIESTA ignores labels it does not know. jsiesta stops with an error (exit status 2) for SIESTA options it does
not implement and for labels that look like misspellings of options it uses, because the run would otherwise be
a different calculation from the one described; ``--ignore-unsupported`` continues anyway. Other unknown labels
and outputs that are not written are warnings. See :doc:`fdf_reference`.

Run directory
-------------

As in SIESTA, restart files are read from and written to the run directory (the current directory, or
``--out-dir``), not the directory of the input file.

Numerical differences
---------------------

* **Basis generation.** Independent implementation; see :doc:`pseudos_and_basis`. With SIESTA's own basis
  (``User.Basis``) the total energy of bulk Si agrees within 2 meV per cell and the forces of hcp Co within
  1e-4 eV/Ang; the validation status page under :doc:`../development/index` gives the tolerance of each test.
* **``%block PAO.Basis``.** Same grammar and orbitals (decision D-092), but jsiesta stops where SIESTA goes on
  silently: an unknown token on a shell line, more radii than zetas, ``Q`` with a charge outside [0, 100) e
  (SIESTA drops it), scale factors other than 1, a basis type other than ``split``, a ``P`` that SIESTA would turn
  into a non-perturbative polarisation shell, and an occupied shell of the pseudopotential missing from the block.
* **Neutral-atom energy.** jsiesta integrates the neutral-atom pair term exactly from the orbital density and
  the neutral-atom potential, whereas SIESTA interpolates it from a table and subtracts the self-energy of its
  ``chlocal`` charge, which is a cut and renormalised finite-difference Laplacian of the local potential and
  not exactly its charge. With the same basis this gives a smooth, short-ranged difference: about 5 meV per
  cell in Si and diamond, and up to 7e-4 eV/Ang\ :sup:`3` in the diagonal stress of diamond, independent of the
  mesh cutoff (decisions D-025, D-088).
* **On-site kinetic energy.** The table entries of both programs for confined semicore orbitals are off by
  0.1 to 0.3 meV per orbital (the kink at the cutoff radius), with opposite signs for V 3s; in bcc V this is a
  shift of 5 to 7e-4 eV of the semicore bands between the two programs.
* **Forces and stress** are derivatives of the discrete energy, including the egg-box ripple of the mesh.
* **Grid-cell sampling** (``Grid.CellSampling``) is averaged in every SCF iteration by default, so the forces
  stay derivatives of the energy; SIESTA averages once after the SCF (``grdsam``), which jsiesta does with
  ``JSiesta.Grid.CellSampling.SCF F``. jsiesta does not average the dipole (SIESTA does) and stops at a malformed
  line of the block (SIESTA skips it). See :ref:`egg-box`.
* **Cold smearing.** jsiesta's entropy of ``OccupationFunction Cold`` is
  :math:`S = u\,e^{-u^2}/\sqrt{2\pi}`, :math:`u = x + 1/\sqrt2`, the function that makes the free energy
  stationary in the occupations (checked numerically, and by finite differences of the forces). SIESTA 5.4.2's
  ``enpy`` (``fermid.F``) returns the opposite sign for ``Cold``, so its ``FreeEng`` and ``-T*S`` lines differ
  from jsiesta's by :math:`2\sigma S` (the occupations, the Fermi level and ``Total`` are the same); its
  ``FreeEng`` is then not the energy its forces derive from. Fermi-Dirac and Methfessel-Paxton entropies are
  the same in both programs.
* **Energy at zero smearing.** jsiesta prints and stores :math:`E_0` (``E(sigma->0)``, ``energy_extrapolated``)
  in addition to ``Total`` and ``FreeEng``; SIESTA prints only those two (see :ref:`metals-smearing`).
* **Slabs, molecules and charged cells** (:doc:`slabs_molecules_charged`). The dipole correction gives SIESTA's
  ``DUext`` (0.098133 eV for a water layer, both programs) and dipole (to 1e-6 e Bohr) with the same basis and
  mesh. Differences: jsiesta places the cut of the saw-tooth in the middle of the widest vacuum gap of the
  neutral-atom density, SIESTA half a cell away from the centre of the atoms' extent with their orbital radii
  (``m_efield.F90``; the same energy whenever both cuts lie in vacuum); a field or
  the correction on a cell that is not a slab is an error, where SIESTA drops the correction or the in-plane
  part of the field with a warning. The Madelung correction of a charged molecule is SIESTA's ``Emadel`` for
  SC, BCC and FCC cells (agreement 1e-7 eV) and extends it to any cell by an Ewald sum, where SIESTA warns and
  gives no correction. Both apply it to isolated systems only: SIESTA decides from the distances between the
  atoms (its ``shape`` molecule or atom), jsiesta from the density in the vacuum (vacuum along all three
  lattice vectors). jsiesta reports the dipole only along directions with vacuum; SIESTA prints a dipole for
  every cell (an origin-dependent number for a solid).
* **Fixed spin.** As in SIESTA, ``Spin.Fix`` gives two Fermi levels; jsiesta's ``Fermi`` line (and the Fermi
  level of its files) is their mean, and the report adds ``Fermi_up``, ``Fermi_dn`` and their difference.

Output
------

The text output is similar in layout, with the prefix ``jsiesta:``; it is not a drop-in replacement for parsers
of SIESTA's output. The ``.XV``, ``.DM``, ``.FA``, ``.EIG``, ``.bands``, ``.DOS``, ``.PDOS`` and ``.nc`` files use
SIESTA's formats (``.DOS`` and ``.PDOS`` written from the SIESTA sources and not compared with SIESTA-written
files). Every report also has the Mulliken charges of the atoms, the stress tensor in kBar and a line with the
HOMO, LUMO and gap on the SCF k-points, which SIESTA does not print in that form.

* **Mulliken populations** are SIESTA's definition; the table layout differs, and ``WriteMullikenPop 2`` gives
  overlap populations per pair of atoms and lattice vector instead of SIESTA's matrix.
* **Hirshfeld charges** use the free-atom valence densities of the pseudopotential files (those of the
  neutral-atom potential); SIESTA builds them from the basis orbitals, so the values differ slightly.
* **Grid files** are Gaussian cube files (``<label>.RHO.cube``...), not SIESTA's binary ``.RHO``; ``.VH`` is the
  same quantity as SIESTA's (``V_NA + V_H[rho - rho_atoms]``, the electrostatic potential of electrons and
  ions with the local pseudopotential), up to a constant.

Extensions
----------

``JSiesta.UseSymmetry``, ``JSiesta.Dispersion`` (``RVV10``), ``JSiesta.ForcesAndStress`` (energy without
forces), meta-GGA functionals by name, restart from a
Hamiltonian in a ``.nc`` file, the Python interface, automatic differentiation of the energy, and GPU
execution.
