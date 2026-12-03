Down-folding to an effective Hamiltonian
========================================

Post-processing of a converged calculation towards a lattice model of a chosen set of bands: hopping integrals
between localised orbitals and a Coulomb interaction screened by all other electronic transitions (constrained
random phase approximation). The plan and the state of each stage are in
``docs/design/RPA_DOWNFOLDING_PLAN.md``; the tutorial :doc:`../tutorials/10_effective_model` is a worked example.

The short way is ``Results.downfold(orbitals, bands=...)`` (the function ``downfold_model``), or a
``%block Downfold.Orbitals`` in the input file of the ``jsiesta`` command (:doc:`../user_guide/fdf_reference`). It
returns a ``DownfoldedModel`` with the hopping integrals on the Wigner-Seitz lattice vectors, the occupations,
centres and spreads of the orbitals, and the bare and screened integrals. Its methods give the bands of the model,
the averages ``U``, ``U'`` and ``J``, the four-index and two-index interaction arrays in the conventions of the
TRIQS interaction Hamiltonians, and the Hartree and exchange potentials of the model for a double-counting
correction. ``write_hr`` writes the hopping integrals in the ``_hr.dat`` format of Wannier90 and ``write_hdf5``
the whole model to one HDF5 file (needs ``h5py``), both in eV and Angstrom; ``read_hr`` and
``read_downfolded_model`` read them back. The driver handles calculations without spin polarisation; for a
spin-polarised one the building blocks below are used directly. Both files were read with TRIQS 3.3.1
(``tests/fixtures/triqs/check_model_files.py``). The TRIQS parser of ``_hr.dat`` returns the transposed hopping
matrices.

For charge self-consistency with a many-body solver of the model, ``correlated_subspace`` gives the target bands on
the k-mesh with their Kohn-Sham occupation matrices (``CorrelatedSubspace.write`` stores them for the solver),
``read_occupation_change`` reads the answer of the solver, ``CorrelatedSubspace.density_matrix_correction`` turns it
into a matrix on the sparsity pattern, and ``Calculation.run(dm_correction=...)`` converges the Kohn-Sham potential
for the corrected density. ``examples/dmft`` has the two steps of such a cycle with TRIQS and CTHYB and a script
that alternates them. Forces and stress of a run with a density correction are not derivatives of its energy.

The building blocks are the following. ``band_states`` (in the observables section) gives the
Bloch states at any k-point. ``PlaneWaveMatrices`` evaluates them on the real-space mesh, and
``pair_matrix_elements_from_mesh`` gives the matrix elements of a plane wave between two states by a Fourier
transform. The same matrix elements are available through sparse matrices on the pattern of the overlap
(``PlaneWaveMatrices.sparse``, ``bloch`` and ``pair_matrix_elements``); the two routes are the same quadrature and
are tested against each other.

``StaticResponse`` builds the static polarisation of the random phase approximation from these matrix elements for a
converged Hamiltonian and a uniform mesh of k-points; ``symmetrised_dielectric_matrix`` and
``inverse_dielectric_matrix`` turn it into the dielectric matrix, and ``StaticResponse.dielectric_constant`` gives the
macroscopic dielectric constant with and without local fields. Two corrections belong to it. The first removes the
mesh error of the overlap between two states from the long-wavelength matrix elements (on by default; without it
the dielectric constant diverges as the wave vector goes to zero). The second, ``closure=True``, adds the screening
of the transitions that the orbital basis cannot represent, estimated without a fitted parameter from the weight
and the first energy moment that are missing in the basis. Silicon against ABINIT: with a DZP basis the dielectric
constant is 3.6 % low and the screening at short wavelength up to 38 % low; with the closure term the latter is
within 6 %, and within 2 % for a basis with an f shell.

``project_target_space`` takes a set of bands that is separated from the others and as many trial orbitals (basis
orbitals found with ``orbital_index``, or linear combinations of them on several atoms) and returns a
``TargetSpace``: the bands rotated to localised orbitals. Its methods give the hopping integrals ``t(R)`` on the
lattice vectors of ``wigner_seitz_vectors``, the bands of the model at any k-point, the occupation matrix, and the
orbitals on the real-space mesh with their centres and spreads. The orbitals are projected ones, not maximally
localised. ``bands_in_window`` selects the bands by energy and refuses a window that other bands cross.

The interaction of the model comes from four steps. ``pair_densities`` gives the Fourier coefficients of all
products of two localised orbitals. ``screening_matrix`` gives the screening part of the inverse dielectric matrix at
one wavevector of the mesh; with ``exclude_bands`` set to the target bands it is the constrained one, which leaves
out the transitions inside the target space. ``reduce_wavevectors`` and ``map_screening_matrix`` use the space group
and time reversal so that only the wavevectors not related by symmetry need a calculation. ``coulomb_integrals``
then gives the bare or screened integrals for any lattice vector, and ``kanamori_parameters`` the orbital averages
``U``, ``U'`` and ``J``. The integrals are returned in charge-density order, ``[R, i, j, k, l]`` for
``(ij|W|kl)(R)``.

For bands that cross others, ``Disentanglement`` takes a set of outer bands with more bands than trial orbitals,
optionally an energy window and a frozen window whose bands are kept exactly. ``target_space`` returns the
``TargetSpace`` of the model (``TargetSpace.select`` restricts it to some orbitals, for example the d shell of a d-p
model). The constrained polarisation has two definitions. In the disentanglement method the response is built with
``StaticResponse(..., state_transform=dis.states)`` and the model states ``dis.model_bands`` (or some of them) are
passed as ``exclude_bands``. In the weighted method the response is the ordinary one and
``exclude_probability=dis.probabilities`` weights every transition with the probability that not both of its states
are in the target space. With as many outer bands as orbitals both give the result of separated bands.

For a layer in a cell with vacuum, ``truncation`` (the index of the lattice vector normal to the layer) in
``screening_matrix``, ``coulomb_integrals`` and the dielectric-matrix functions replaces the Coulomb interaction by
one cut off at half the cell height (``coulomb_kernel``), so that the periodic images of the layer neither screen
nor interact. The k-mesh must have one division along the normal. The bands of the model can be selected by
symmetry with ``Disentanglement(..., min_projection=1e-6)``, which leaves out the bands without a component on the
trial orbitals (the bands that are even under the mirror plane when the trial orbitals are ``pz`` orbitals).

``frequency_ha`` in ``StaticResponse.polarisation`` and ``screening_matrix`` gives the screening at an imaginary
frequency, and with it ``U(i omega)`` from ``coulomb_integrals``. For a spin-polarised calculation one
``StaticResponse`` is built per spin channel (from the Hamiltonian of that channel, with ``spin_degeneracy=1``) and
the list is passed to ``screening_matrix`` with one set of excluded bands per channel; the target space and the pair
densities are built per channel, and ``coulomb_integrals(densities, ..., densities_right=...)`` gives the interaction
between the orbitals of two spins.

.. include:: ../_generated/api/downfold.inc
