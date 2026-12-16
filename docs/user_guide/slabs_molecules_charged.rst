Slabs, molecules and charged systems
====================================

jsiesta, like SIESTA, solves the Poisson equation on a periodic mesh. A molecule is computed in a box and a slab
in a cell with vacuum along one lattice vector; the periodic images are always present. This page describes
what that implies and the corrections jsiesta applies. Electrostatics notes, warnings and errors refer to the
lattice vectors as ``a1``, ``a2``, ``a3``.

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - System
     - What the periodic images do
     - What jsiesta does
   * - Neutral molecule
     - Dipole-dipole interaction of the images, :math:`\propto p^2/L^3`
     - Nothing to correct at the usual box sizes; the dipole is reported
   * - Neutral slab, polar
     - A spurious uniform field :math:`-4\pi p/\Omega` across the slab and the vacuum, an energy error
       :math:`\propto 1/L_{\mathrm{vac}}`
     - The dipole correction on request (``Slab.DipoleCorrection T``); the dipole along the normal is reported
   * - Charged molecule (ion)
     - The cell is neutralised by a uniform background; the energy has an error
       :math:`-q^2\alpha/(2L)`
     - The Madelung correction is added to the total energy; the background is stated
   * - Charged solid or slab
     - The background is real for a doped solid, an artefact for a defect or a charged slab
     - The background is stated; a warning, and no correction

Vacuum directions
-----------------

A lattice direction counts as vacuum when the planar average of the superposed free-atom valence densities
(the neutral-atom density, which is known before the SCF) falls below :math:`10^{-6}\ e/\mathrm{Bohr}^3` on some
lattice plane, or when the structure declares it non-periodic (``Structure.pbc`` or ``atoms.pbc`` False). The
*cut plane* of that direction is the middle of the widest gap of near-minimal planes: the plane where a dipole
is cut and where the saw-tooth potential of the correction jumps. It is fixed per geometry, so it does not
change during the SCF and moves with the atoms under strain. The run's analysis is in
``results.electrostatics.vacuum`` (``shape``: ``bulk``, ``slab``, ``wire`` or ``molecule``; ``axes``; ``cuts``
as fractional coordinates) and in ``<label>.json`` under ``"electrostatics"``.

**pbc=False.** A direction declared non-periodic is still periodic on the mesh. jsiesta checks that no orbital,
Kleinman-Bylander projector or neutral-atom potential of an atom overlaps one of an image across that boundary,
and refuses the run otherwise:

.. code-block:: text

   Structure.pbc is False along a3 (c), but atom 2 and the image of atom 2 shifted by [0, 0, -1] are 5.000 Ang
   apart, less than the sum of their ranges (5.628 Ang: orbitals, projectors or neutral-atom potentials overlap
   across the vacuum; 16 such pairs). A non-periodic direction must be vacuum: ...

(water, LDA, in a cell of 5 Ang along a3). Enlarge the vacuum, or set the direction periodic to compute a small
periodic box on purpose. The range of an atom is its largest orbital, projector or neutral-atom radius: 2.3 Ang
for O and 2.8 Ang for H with the default basis, so two H atoms of neighbouring images must be more than 5.5 Ang
apart. A cell whose density makes it a molecule but whose images still overlap gets a warning instead.

Dipole moment
-------------

Every run with vacuum reports the electric dipole of the cell,

.. math::

   \mathbf p = -\int_\Omega \mathbf r\,\delta\rho(\mathbf r)\,d^3r,
   \qquad \delta\rho = \rho - \rho_{\mathrm{atoms}},

with :math:`\rho` the electron density (positive) and :math:`\rho_{\mathrm{atoms}}` the neutral-atom density.
Each free atom is a neutral, spherical charge, so this equals the dipole of nuclei and electrons,
:math:`\sum_I Z_I\mathbf R_I - \int\mathbf r\rho`; it points from the negative to the positive charge. The
coordinate along each vacuum direction is measured from its cut plane, so a molecule that crosses the cell
boundary gets the same dipole as one in the middle of the box (tested to 3e-4 D). Along a periodic direction the
dipole of a cell depends on where the cell is cut and is not defined: those components are NaN in
``results.dipole_e_ang`` and ``results.dipole_debye``, ``null`` in the JSON, ``-`` in the report:

.. code-block:: text

   jsiesta: Electric dipole (Debye) =            -            -    -1.972738
   jsiesta: Electric dipole (e*Ang) =            -            -    -0.410713
   jsiesta:   (defined along the vacuum direction(s) a3 only; '-' = undefined in a periodic direction)

A bulk cell prints no dipole. For a charged cell the dipole depends on the origin; jsiesta takes the mean atomic
position and says so. ``results.dipole`` holds the full record
(:class:`~jax_siesta.observables.multipoles.DipoleMoment`), and the ASE calculator gives the ``dipole``
property.

**What to expect for water.** The dipole needs a converged basis. With the inputs of ``examples/h2o`` (PBE, DZP,
8 Ang box) jsiesta gives 1.430 D and SIESTA 5.4.2 1.430 D (the two agree to 2e-5 e Bohr with the same basis
and mesh); the PBE value in a complete basis is about 1.80 D and experiment 1.855 D. Measured with jsiesta:

.. list-table::
   :header-rows: 1
   :widths: 30 20 20 30

   * - Basis
     - Energy shift
     - Box
     - Dipole (D)
   * - SZ
     - 0.01 Ry
     - 8 Ang
     - 2.12
   * - DZP
     - 0.01 Ry
     - 8 Ang
     - 1.43
   * - DZP
     - 0.002 Ry
     - 10 Ang
     - 1.57
   * - TZP
     - 0.002 Ry
     - 10 Ang
     - 1.57
   * - TZ2P
     - 0.001 Ry
     - 12 Ang
     - 1.75

The direction is along the C2 axis, from O towards the H atoms.

Slab dipole correction
----------------------

A slab whose two surfaces differ has a dipole :math:`p` per cell along its normal. With periodic images the
average field in the cell must vanish, so the slab sits in a uniform field :math:`-4\pi p/\Omega` that also
fills the vacuum: the vacuum potential has a slope and the energy contains the interaction of the images, which
decays only as one over the vacuum length. The correction (Neugebauer and Scheffler 1992; Bengtsson 1999), as
in SIESTA, adds to the electron potential energy the saw-tooth

.. math::

   V_{\mathrm{dip}}(\mathbf r) = -\frac{4\pi p}{\Omega}\,z,
   \qquad z = h\,(u - \tfrac12),

where :math:`u \in [0, 1)` is the fractional coordinate along the stacking vector measured from the cut plane
and :math:`h` the distance between lattice planes; and to the total energy

.. math::

   E_{\mathrm{dip}} = \frac{2\pi p^2}{\Omega}\quad\text{(SIESTA's } \mathtt{DUext}\text{)}.

:math:`p = -\int z\,\delta\rho` is the dipole of the current density, and :math:`E = E_{\mathrm{KS}} +
E_{\mathrm{dip}}` is stationary in the density with exactly :math:`V_{\mathrm{dip}}` as potential. The forces
and the stress are its derivatives, as for every other term (checked against finite differences; the cut stays
at the same fractional coordinate when the cell is strained). The potential has mean zero and jumps by
:math:`4\pi p/A` at the cut plane, :math:`A` the area of the cell: the field then vanishes in the vacuum, and the
two vacuum levels are those of the two surfaces.

.. code-block:: text

   %block LatticeVectors
     3.6  0.0   0.0
     0.0  3.6   0.0
     0.0  0.0  12.0
   %endblock LatticeVectors
   Slab.DipoleCorrection  T

or ``slab_dipole_correction=True`` in Python (``Calculation.from_structure`` or the ASE calculator). The run
prints

.. code-block:: text

   slab corrections   dipole correction on, external field - *
   jsiesta: electrostatics: slab normal along a3, cut in the vacuum at 0.6188 of a3; dipole correction on
   jsiesta:   Dipole corr =           0.098134
   jsiesta: Dipole moment along the slab normal (a3) = -1.972736 Debye
   jsiesta: Electric field of the dipole correction = 0.477874 V/Ang

and ``energies_ev["dipole_correction"]`` holds :math:`E_{\mathrm{dip}}` (included in ``total``). The potential
files (``SaveElectrostaticPotential``, ``results.grid_function("v_electrostatic")``) contain the saw-tooth, as
SIESTA's ``.VH`` does. ``examples/water_layer`` is this input; the planar average of its ``layer.VH.cube`` is
flat at 2.954 eV above the layer and at -2.780 eV below it.

**Measured** for that water layer (one molecule per 3.6 x 3.6 Ang cell, LDA, SZ, 0.2 Ang mesh spacing along
the normal), as a function of the cell length :math:`L` along the normal:

.. list-table::
   :header-rows: 1
   :widths: 14 22 22 20 22

   * - L (Ang)
     - Total, uncorrected (eV)
     - Total, corrected (eV)
     - :math:`E_{\mathrm{dip}}` (eV)
     - Vacuum slope, uncorrected (eV/Ang)
   * - 12
     - -474.21037
     - -474.10824
     - 0.0981
     - -0.497
   * - 16
     - -474.18405
     - -474.10824
     - 0.0735
     - -0.369
   * - 20
     - -474.16852
     - -474.10824
     - 0.0588
     - -0.294
   * - 24
     - -474.15827
     - -474.10824
     - 0.0490
     - -0.244

The corrected energy varies by 8e-7 eV between 12 and 24 Ang; the uncorrected one converges to it as
:math:`a + b/L + c/L^2` with :math:`b` = -1.1742 eV Ang against :math:`-2\pi p^2/A` = -1.1767 eV Ang. With the
correction the vacuum slopes are below 1e-4 eV/Ang and the step at the cut equals :math:`4\pi p/A` to 5e-5 eV.
Against SIESTA 5.4.2 with the same basis and mesh: ``DUext`` 0.098133 eV in both programs, the dipole to 1e-6 e
Bohr and the change of the total energy and of the forces caused by the correction to 5e-7 eV and 5e-6 eV/Ang.

**Requirements.** Vacuum along exactly one lattice vector, orthogonal to the other two (build the cell with the
stacking vector along the normal); a neutral cell. Anything else is an ``InputError`` before the SCF, where
SIESTA switches the correction off with a message. A mirror-symmetric slab has no dipole and is unchanged by the
correction (to 1e-12 eV). The correction works with ``use_symmetry=True``. ``Slab.DipoleCorrection vacuum``
(the dipole from the potential in a vacuum region) and ``%block Slab.DipoleCorrection.Origin`` are not
implemented; jsiesta places the cut itself.

External electric field
-----------------------

A uniform field :math:`\mathbf E` along the normal of a slab adds :math:`+\mathbf E\cdot\mathbf r` to the
potential energy of an electron (as SIESTA: a field along +z pulls electrons towards -z) and
:math:`-\mathbf E\cdot\mathbf p` to the energy, with the same saw-tooth and cut plane:

.. code-block:: text

   %block ExternalElectricField
     0.0  0.0  0.5  V/Ang
   %endblock ExternalElectricField

or ``external_field_v_ang=(0.0, 0.0, 0.5)``. Units: ``V/Ang``, ``V/nm``, ``V/Bohr``, ``V/m``, ``V/cm``,
``V/um``, ``Ry/Bohr/e``, ``Ha/Bohr/e``. In an input file the dipole correction is switched on by default when a
field is given, as in SIESTA, so that the field is the one between the vacuum regions rather than a periodic
one; give ``Slab.DipoleCorrection F`` to turn it off. In Python the correction is never switched on implicitly.
The field is only implemented for slabs and only along the normal (an in-plane component cannot be represented
by a saw-tooth in a periodic cell and is an error, where SIESTA drops it with a warning), and not with
``use_symmetry=True``. Forces and stress with a field agree with finite differences; the field has not been
compared with SIESTA's numbers.

Charged cells
-------------

``NetCharge`` (``net_charge``) removes (positive) or adds electrons. The Hartree potential of the periodic mesh
has no :math:`\mathbf G = 0` term, which is the same as adding a uniform background of the opposite charge;
the options block and the notes say so:

.. code-block:: text

   net charge         1 e (with a uniform compensating background of -1 e)
   jsiesta: electrostatics: net charge +1 e: the G = 0 term of the Hartree potential is dropped, i.e. the cell
   carries a uniform compensating background of -1 e

**Isolated ions.** For a cell with vacuum along all three lattice vectors, the leading error of the energy is
the electrostatic energy of the lattice of point charges :math:`q` in their background, :math:`E_M q^2 =
-q^2\alpha/(2L)` (Makov and Payne 1995); jsiesta adds :math:`-q^2 E_M` to the total, free and Harris energies.
:math:`E_M` is computed by an Ewald sum for any cell; for cubic cells :math:`\alpha` = 2.837297 (SC), 3.639233
(BCC), 4.584862 (FCC), with :math:`L` the conventional cube edge, the constants SIESTA uses (``Emadel``; SIESTA
gives no correction for other cells). The report prints

.. code-block:: text

   jsiesta:      Madelung =           2.042804
   jsiesta:         Total =        -481.202635
   jsiesta: Total without Madelung correction = -483.245439 eV

and ``energies_ev`` has ``madelung_correction`` and ``total_uncorrected``. The correction is a constant for a
given cell: the forces are unchanged, and the stress does not contain its strain derivative. The eigenvalues are
not shifted. The next term, :math:`\propto qQ/L^3` with the quadrupole :math:`Q`, is not corrected.

Measured for H3O+ (LDA, SZ, mesh spacing 0.2 Ang) in cubic boxes of edge :math:`L`:

.. list-table::
   :header-rows: 1
   :widths: 14 24 24 18 20

   * - L (Ang)
     - Total, uncorrected (eV)
     - Total, corrected (eV)
     - Madelung (eV)
     - IP of water, uncorrected / corrected (eV)
   * - 9
     - -483.23676
     - -480.96697
     - 2.2698
     - 11.00 / 13.27
   * - 11
     - -482.87404
     - -481.01694
     - 1.8571
     - 11.38 / 13.24
   * - 13
     - -482.61198
     - -481.04059
     - 1.5714
     - 11.65 / 13.22
   * - 15
     - -482.41508
     - -481.05321
     - 1.3619
     - 11.85 / 13.21

The fitted :math:`1/L` slope of the uncorrected energy is -20.47 eV Ang against :math:`-q^2\alpha/2` = -20.43
eV Ang; the corrected energy varies by 0.09 eV (uncorrected: 0.82 eV) and follows :math:`a + c/L^3` to 1.4e-4
eV. The ionisation potential of water, :math:`E(\mathrm{H_2O^+}) - E(\mathrm{H_2O})` with the cation spin
polarised, varies by 0.06 eV with the correction and by 0.85 eV without. Against SIESTA 5.4.2 for H3O+ in a
10 Ang SC cell with the same basis and mesh: ``Emadel`` agrees to 1e-7 eV and ``Total`` to 1.5 meV (the
neutral-atom tables, as for neutral systems).

**Charged solids and slabs.** For a cell that is not isolated (a charged defect in a solid, a charged slab or
wire) no correction is applied and a warning gives the Madelung energy a point charge would have in that cell.
The correction of a charged defect needs the dielectric constant of the host, and a charged slab needs a
correction that is not implemented; the slab dipole correction refuses a charged cell.
