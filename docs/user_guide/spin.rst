Spin, non-collinear magnetism and spin-orbit coupling
=====================================================

jsiesta has SIESTA's four spin modes. The keyword ``Spin`` (or ``nspin`` in Python) chooses the number of spin
components of the density matrix:

.. list-table::
   :header-rows: 1
   :widths: 22 10 34 34

   * - ``Spin``
     - ``nspin``
     - What it describes
     - Needs
   * - ``none`` (default)
     - 1
     - Every orbital holds a spin-up and a spin-down electron
     -
   * - ``polarized``
     - 2
     - Separate up and down densities along one axis (collinear magnetism)
     - Starting moments that break the up/down symmetry
   * - ``non-collinear``
     - 4
     - A magnetisation vector that may point anywhere, without coupling to the lattice
     - Starting moments with a direction
   * - ``spin-orbit``
     - 8
     - Non-collinear spin with spin-orbit coupling from the pseudopotential
     - Fully relativistic PSML files with ``lj`` projectors (at least for the heavy species)

The older SIESTA flags ``SpinPolarized``, ``NonCollinearSpin`` and ``SpinOrbit`` are read too
(:doc:`fdf_reference`). :doc:`../tutorials/06_magnetism` goes through the collinear and non-collinear cases with
the oxygen molecule; this page collects the inputs, what comes out, and the limits.

Starting moments
----------------

The SCF converges to a solution close to its start. In an input file the moments are given per atom in
``%block DM.InitSpin``:

.. code-block:: text

   Spin non-collinear
   %block DM.InitSpin
     1  +2.0              # atom, moment in Bohr magnetons (along z)
     2  -2.0
     3   1.5  90.0  0.0   # atom, moment, polar angle theta and azimuth phi in degrees (nspin 4 and 8)
   %endblock DM.InitSpin

``+`` and ``-`` in place of a number mean +1 and -1 Bohr magneton. ``DM.InitSpinAF`` is not supported (an input
error): give the antiferromagnetic moments in the block. In Python the moments are
part of the structure, one number per atom for ``nspin`` 2 and one number or a vector for ``nspin`` 4 and 8:

.. code-block:: python

   s = js.make_structure(cell, ["O", "O"], positions, initial_moments=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
   results = js.Calculation.from_structure(s, "pseudos", nspin=4, xc_functional="PBE").run()

Without any starting moment a spin-polarised run starts from 1 Bohr magneton per atom, as SIESTA does, and the
options in effect say ``default seed`` (:doc:`python_interface`); all-zero moments give a warning, because such
a run usually stays unpolarised. Try several starting configurations (ferromagnetic, antiferromagnetic, rotated)
and compare their energies: the tutorial shows an O\ :sub:`2` start with opposite moments that ends 1.2 eV above
the triplet.

What comes out
--------------

* ``results.spin_moment``: the total moment :math:`N_\uparrow - N_\downarrow` as a vector (Bohr magnetons); the
  report prints ``Total spin polarization`` with its length and components.
* ``results.atomic_spin_moments``: Mulliken moment of each atom, one row of three components per atom; orbital and
  shell resolution with ``results.mulliken()`` (:doc:`analysis`).
* The spin-resolved density on the mesh as cube files (``SaveRho``: ``up`` and ``down`` for ``nspin`` 2, ``mx``,
  ``my``, ``mz`` for 4 and 8; :doc:`analysis`), and spin-resolved DOS and PDOS.
* ``fixed_spin_moment`` (``Spin.Fix``, ``Spin.Total``) holds the total moment of a collinear run fixed, with two
  Fermi levels (:doc:`python_interface`, *Fixed spin moment*).

Spin-orbit coupling
-------------------

Spin-orbit coupling enters through the ``j``-dependent Kleinman-Bylander projectors of a fully relativistic PSML
file: the ``lj`` projector set that ONCVPSP writes in its fully relativistic mode, for example the PseudoDojo
``nc-fr`` tables. The files in ``examples/pseudos`` are scalar-relativistic, so a spin-orbit run needs other
files. Everything else is as for ``Spin non-collinear``:

.. code-block:: text

   Spin spin-orbit
   %block DM.InitSpin
     1  2.0  0.0  0.0
   %endblock DM.InitSpin

Measured with the fully relativistic Te file of the libpsml examples (ONCVPSP 3.3.0, ``lj`` projectors only), a
Te atom in a 10 Å box, SZP, PBE, 100 Ry, 0.05 eV: ``Spin spin-orbit`` lowers the energy by 0.424 eV against
``Spin non-collinear`` and reduces the spin moment from 2.000 to 1.783 Bohr magnetons (15 SCF iterations, 14 s on
a laptop). For a Bi atom with SIESTA's basis the energy change is within 1e-5 eV of SIESTA 5.4.2's (-0.7646 eV).

Which projectors are used
~~~~~~~~~~~~~~~~~~~~~~~~~

A fully relativistic PSML file may hold several projector sets: ``scalar_relativistic`` (the ``j``-average),
``spin_orbit`` (only the spin-orbit difference) and ``lj``. jsiesta chooses as SIESTA does, whatever the order
of the sets in the file (D-095):

* ``Spin spin-orbit``: the ``lj`` set. With ``User.Basis`` the projectors of the ``.ion.xml`` file are used when
  they are ``j``-dependent (a SIESTA spin-orbit run writes them), else the ``lj`` set of the PSML file.
* Every other spin mode: the ``scalar_relativistic`` set. A file with only the ``lj`` set is averaged over
  ``j`` with the weights :math:`(2j+1)/(2(2l+1))`, with a warning; SIESTA stops on such a file. For the Bi file
  the averaged ``lj`` set gives the energy of the file's own scalar-relativistic set to 1.3e-5 eV.
* The orbitals of a generated basis are solved with the scalar-relativistic semilocal potentials (from a file
  with only ``lj`` potentials, their average :math:`[(l+1)V_{l+1/2} + l V_{l-1/2}]/(2l+1)`), so a spin-orbit run
  and a non-collinear run have the same basis.

The species lines of the output say what each species uses, for example::

     Kleinman-Bylander projectors: 2 s, 4 p, 4 d, 4 f
     projectors: j-dependent (lj), spin-orbit coupling included

The same text is in ``results.info["projectors"]`` (per species label), also for a run through the ASE calculator
(``atoms.calc.jsiesta_results.info["projectors"]``).

A spin-orbit run that cannot have spin-orbit coupling is an input error: no species with ``lj`` projectors (only
scalar-relativistic files), or a fully relativistic file without an ``lj`` set (semilocal potentials only, or only
the ``scalar_relativistic`` and ``spin_orbit`` sets: jsiesta does not build ``lj`` projectors itself). A
scalar-relativistic file among fully relativistic ones gives that species no spin-orbit coupling, with a warning
that names it; this is a fair approximation for light elements (H, C, O next to a heavy atom). SIESTA stops in
that case and needs ``lj`` projectors for every species. ``Calculation.with_config(nspin=...)`` across ``nspin``
8 rebuilds the species with the other projector set.

Only SIESTA's default, off-site, form of spin-orbit coupling is implemented: ``Spin spin-orbit+onsite`` stops
with an input error.

Symmetry
--------

With ``JSiesta.UseSymmetry T`` (``use_symmetry=True``) the group is the *magnetic* group of the starting moments:
operations that map the structure onto itself and the moments onto themselves, possibly combined with time
reversal, with spinor rotations for ``nspin`` 4 and 8 (``mag_symprec`` is the tolerance on the moments). A
lower-symmetry starting configuration therefore gives fewer operations and more k-points. Without symmetry,
``nspin`` 1 and 2 fold the k-points by time reversal, ``nspin`` 4 and 8 do not (time reversal flips the spin;
:doc:`performance`). A fixed spin moment with symmetry refuses starting moments whose magnetic group contains
time-reversal operations (antiferromagnetic starts).

What works with which spin mode
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Feature
     - ``nspin``
   * - LDA, GGA, meta-GGA, four-centre hybrids, DFT-D3, rVV10, symmetry, DOS, populations, cube files
     - 1, 2, 4, 8
   * - Fixed spin moment
     - 2
   * - Local RI exact exchange, grid-cell sampling (refused with non-collinear spin), Kerker preconditioner,
       k/-k folding without symmetry, ASE calculator (tested)
     - 1, 2
   * - RPA response
     - 1, 2
   * - Down-folding and the DFT+DMFT cycle (``nspin`` 2 is refused), basis optimisation
     - 1
   * - Slab dipole correction, external field, dipole moment
     - tested with 1 only (the terms enter through the Hartree potential and do not depend on the spin)

The Features page gives the same per entry.

Limitations
-----------

* **Non-collinear GGA.** The GGA derivative uses a frozen spin axis: for PBE on a spin spiral the potential is
  within 7e-5 (relative) of the derivative of the energy (D-026), and the stress of a non-collinear GGA run is not
  the strain derivative of the energy (3e-4 eV/Å\ :sup:`3` for an H\ :sub:`3` triangle at a 0.2 Å mesh; LDA is
  exact; D-058). Use an LDA-based functional where finite-difference consistency matters.
* **Mixers and spin rotations.** The mixers are not covariant under a rotation of the spin axes after the second
  iteration: two frames give the same converged energy but different SCF trajectories (D-058).
* **Spin-orbit with hybrids.** A Co atom with spin-orbit coupling and HSE06 at 0.005 Ha electronic temperature
  does not converge in the Hamiltonian; it converges at 0.02 Ha (D-058).
* **SIESTA files.** ``.DM`` and ``.nc`` files of ``nspin`` 4 and 8 follow SIESTA's layout; the conventions are
  checked against a transcription of SIESTA's ``diag3k``, not by exchanging files with a running SIESTA
  (:doc:`restart_files`).

How it is validated
-------------------

Collinear spin against SIESTA 5.4.2 and its symmetry branch for Co hcp (components within 2e-2 eV, forces 1e-4
eV/Å) and the antiferromagnetic Co cell of the Phase 0 matrix; the O\ :sub:`2` triplet from a frozen SIESTA run
(moment 2 to 1e-6). Non-collinear spin and spin-orbit coupling against the ``pr_mgga`` branch of SIESTA for an
Si\ :sub:`2` dimer and an Fe atom with r2SCAN (moment within 5e-3 and 1e-4 Bohr magnetons); the LDA and GGA
non-collinear routes by identities only. These comparisons need SIESTA builds outside the repository
(:doc:`../development/validation_runs`). The spin-orbit energy change of a Bi atom (PBE, SIESTA's basis, a PSML
file with the ``scalar_relativistic`` set before the ``lj`` set) is within 1e-5 eV of SIESTA 5.4.2's, from a
frozen SIESTA run that needs no SIESTA (``tests/test_spin_orbit_projectors.py``); the same file checks that the
order of the sets does not matter and the errors and warnings above.
