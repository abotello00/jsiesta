Down-folding to an effective Hamiltonian
========================================

Post-processing of a converged calculation towards a lattice model of a chosen set of bands: hopping integrals
between localised orbitals and a Coulomb interaction screened by all other electronic transitions (constrained
random phase approximation). This part of the code is under construction; the plan and the state of each stage are
in ``docs/design/RPA_DOWNFOLDING_PLAN.md``.

What exists now are the building blocks of the polarisation. ``band_states`` (in the observables section) gives the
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

.. include:: ../_generated/api/downfold.inc
