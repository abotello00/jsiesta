# Plan: RPA down-folding to an effective Hamiltonian of a subset of bands

Branch `feature/rpa-downfolding`, started 2026-11-27. Status of each stage is kept in the table of Section 7;
decisions go to `logs/DECISIONS.md` as usual. Nothing in this plan is implemented or measured yet; every number
below is an estimate and is marked as such.

## 1. Goal and scope

From a converged jsiesta calculation, produce a lattice model for a chosen set of bands (the *target space*):

`H_eff = sum_{ij R} t_ij(R) c+_{i0} c_{jR} + 1/2 sum U_ijkl(R) c+ c+ c c`,

where `i, j` label localised orbitals spanning the target bands, `t` is the one-body part and `U` is the Coulomb
interaction screened by all electronic transitions *except* those inside the target space (constrained random
phase approximation, cRPA: Aryasetiawan et al., Phys. Rev. B 70, 195104 (2004)).

Target systems (decided 2026-11-27): transition-metal oxides and two-dimensional materials. The model is to be
read by TRIQS. In scope, in this order: static `U(omega = 0)`, `nspin` 1, three-dimensional crystals, target bands
separated from the rest (SrVO3 `t2g` is the first real case); then entangled bands, the truncated Coulomb kernel
for two-dimensional materials, `nspin` 2, frequency dependence. The full RPA dielectric matrix is a by-product
and is the main object that can be validated against another code.

Out of scope here: solving the model (DMFT, exact diagonalisation), constrained GW for the one-body part,
maximally localised Wannier functions computed inside jsiesta, RPA correlation energies, MPI.

## 2. Method

With Kohn-Sham states `psi_nk`, energies `e_nk` and occupations `f_nk` (Hartree units, cell volume `V`):

1. Independent-particle polarisation in a plane-wave product basis,
   `P_GG'(q, w) = (g_s / N_k V) sum_{k n m} (f_nk - f_mk+q) M_nm(k,q,G)* M_nm(k,q,G') / (w + e_nk - e_mk+q + i eta)`,
   with `M_nm(k,q,G) = <psi_nk| exp(-i (q+G).r) |psi_mk+q>`.
2. Split `P = P_t + P_r`: `P_t` holds the transitions with both states in the target space, `P_r` the rest.
3. Partially screened interaction, `W_r = (1 - v P_r)^-1 v`, with `v_G(q) = 4 pi / |q+G|^2`. With `P` instead of
   `P_r` this is the fully screened RPA interaction, and `1 - v P` is the RPA dielectric matrix.
4. Localised orbitals `w_iR` of the target space, as combinations of the target Bloch states:
   `|w_iR> = (1/N_k) sum_k exp(-i k.R) sum_n |psi_nk> T_ni(k)`.
5. `U_ijkl(R) = <w_i0 w_j0| W_r |w_kR w_lR>`, a sum over `q, G, G'` of pair densities of the localised orbitals;
   `t_ij(R) = <w_i0| H_KS |w_jR>`.

## 3. What jsiesta already provides, and what is missing

| Need | State |
|---|---|
| `H(R)`, `S(R)` on the sparse pattern; `H(k)` at any k by Bloch sums | exists (`scf/eigensolver.py`); a k-point not on the SCF mesh costs one diagonalisation, no new SCF |
| Eigenvectors at arbitrary k | `observables/bands.py::band_states` (Stage 1) |
| Orbital values on the mesh, per periodic image, with the lattice shift of the image | exists inside the C++ grid plan (`cpp/include/jsiesta/grid_plan.hpp`); no kernel exposes a phase per image |
| FFTs, reciprocal vectors of the mesh | exists (`grid/mesh.py`) |
| Plane-wave matrix elements `M_nm(k,q,G)` | `jax_siesta/downfold/planewaves.py`, `cpp/src/planewave.cpp` (Stage 1) |
| Localised orbitals of a band subset | missing (no Wannier code, no projector code) |
| Bare Coulomb integrals of localised orbitals, for cross-checks | the integral engine of the hybrid functionals (`cpp/src/eri.cpp`), through the Gaussian fits |
| Hybrid-functional starting point | exists on `feature/hybrid-functionals` (uncommitted when this plan was written) |

## 4. Design

### 4.1 Product basis: plane waves, through the real-space mesh (adopted)

The polarisation is a two-point function and needs a basis for products of orbitals. Three routes:

- **Plane waves up to a small cut-off, matrix elements integrated on the existing mesh. Adopted.** No new basis to
  build and validate; the Coulomb kernel is diagonal; the result is directly comparable with plane-wave codes
  (ABINIT is installed here). The cost grows with the cell volume, which is acceptable for down-folding: the cells
  of interest have a few to a few tens of atoms.
- Auxiliary atom-centred basis (resolution of the identity), as in FHI-aims and LibRPA. Better scaling and suited
  to molecules and slabs, but needs the auxiliary basis, three-centre integrals and a lattice-summed Coulomb
  matrix, each with its own validation. Not adopted now; Section 8.
- Four-centre integrals of the Gaussian fits (the hybrid engine). Gives the bare interaction but not the screening;
  kept only as an independent check of the bare `U`.

### 4.2 Plane-wave matrix elements: two routes on the mesh

`M_nm(k,q,G) = C_nk^+ A(k+q, q+G) C_mk+q`, with
`A_{mu nu}(k', Q) = sum_R exp(i k'.R) a_{mu, nu R}(Q)` and
`a_{mu, nu R}(Q) = int phi_mu(r) exp(-i Q.r) phi_nu(r - R) dr`.

Two routes were implemented in Stage 1 (D-063); they are the same mesh quadrature and agree to rounding.

- **Bloch states on the mesh, then one FFT per pair of states. Adopted for production after measuring.** A kernel
  evaluates `psi_nk(r_p)` on the points of the cell (phase of the lattice vector for each periodic image);
  `psi*_nk psi_mk+q exp(-i q.r)` is periodic and its FFT gives all `G` at once.
- **Sparse matrices `a(Q)` on the pattern of the overlap** (`a(0) = S`), from a potential-to-matrix gather with a
  phase for each image of the row orbital, then the existing Bloch sum and a dense contraction. This was the
  working assumption of the first version of this plan. It is 9 times slower on Si (Section 4.9) and is kept as
  the check of the first route and as the object that shows what the method is in the orbital basis.

Mesh dependence (Si DZP, 172 plane waves, largest change of a matrix element against a 400 Ry mesh): 3.0e-3 at
60 Ry, 1.3e-3 at 100 Ry, 8.9e-4 at 150 Ry, 3.3e-4 at 200 Ry. SrVO3 DZP against 600 Ry: 9.0e-4 at 150 Ry, 3.0e-4 at
300 Ry. The decrease is slow (as for the other mesh integrals); its effect on the dielectric matrix is measured in
Stage 2.

### 4.3 Bands and meshes

A uniform Gamma-centred mesh for `k`; `q` on the same mesh so that `k+q` falls on it. States come from one
diagonalisation of the converged `H(R)` on the full mesh (no symmetry reduction at first; the eigenvectors of
symmetry-related k-points would need the rotation of the orbital coefficients, which exists for the density
matrix but not for single states). All bands of the basis enter the sum over states: the sum is complete *within
the basis*. Whether the basis is complete enough for the screening is the main risk (Section 6).

### 4.4 Long wavelength limit and the Coulomb singularity

- Head and wings of `P` at `q -> 0`: computed at a small finite `q0` along three directions, with states at
  `k + q0` obtained by diagonalising `H(k + q0)`. This avoids the velocity operator, whose non-local
  pseudopotential commutator is not available. The extrapolation in `|q0|` is checked (Stage 2).
  Measured in Stage 2: the plain mesh matrix elements give a `1/q0^2` divergence, because the mesh overlap of two
  states is not exactly zero; with the mesh error of the overlap subtracted (D-064) the Si dielectric constant
  changes by 2e-3 between `|q0|` = 1e-3 and 1e-4. One direction, `(1,2,3)`, is used so far (cubic test case).
- When all partially filled bands are inside the target space, `P_r` has no intraband term and `W_r` behaves as in
  an insulator. A metal whose Fermi surface is not contained in the target space needs the intraband (Drude)
  term; not planned in the first stages, and refused with a message.
- The `1/q^2` singularity in the Brillouin-zone sum for `U`: an auxiliary-function treatment (Gygi and
  Baldereschi) for the `G = G' = 0` term. Convergence with the q mesh is measured, not assumed.
  Measured (D-066): bare self-energy of a Gaussian charge 3.6e-3 off at 2 divisions and 4.5e-4 at 4; SrVO3 `t2g`
  cRPA `U` 3.447 (4x4x4, 5 Ha), 3.564 (6x6x6, 10 Ha), 3.525 eV (8x8x8, 10 Ha), nearest-neighbour `V` 0.724, 0.767,
  0.762 eV. The screened `Q = 0` term uses `eps^-1_00` at a small `q` along one direction and drops the wings,
  which is correct for cubic cells only; the directional average is open.
- Two-dimensional materials (Stage 6): Coulomb kernel truncated along the direction normal to the layer,
  `v_G(q) = (4 pi / |q+G|^2) [1 - exp(-|q_par + G_par| L/2) cos(G_z L/2)]` for a cell of height `L` (Ismail-Beigi,
  Phys. Rev. B 73, 233103 (2006)). The screening then depends strongly on `q` near zero, so the q-mesh convergence
  of `U` is measured again for this case, and the long-range tail `U(R)` is part of the output.
  Measured (D-068), graphene `pz` model, DZP: with truncation `U00` is 9.875 and 9.873 eV for cell heights of 12 and
  16 Ang (without: 9.665 and 9.854); 9.875, 9.912, 9.924 eV at 8, 12, 16 divisions; published 9.3 (one height, no
  truncation) and 9.7 (extrapolated in the height). The `q = 0` term uses the analytic mean of the head over the
  region of one mesh wavevector. `U(R) R` goes to the bare value at long distance.

### 4.5 Target space and localised orbitals

- Stage 3 (separated bands): the user names the bands (index range or energy window) and the trial orbitals (atom,
  shell, `m`). `T(k)` is the projection of the trial orbitals onto the target bands followed by symmetric
  (Loewdin) orthonormalisation. These are the "projected" Wannier functions used as the starting point of
  Wannier90 and as projectors in DFT+DMFT; they are not maximally localised. Their spread and the decay of
  `t(R)` are reported.
  Measured (D-065): SrVO3 `t2g` from V 3d trial orbitals, 6x6x6 k: hoppings -0.270, -0.023, -0.080 eV against the
  published -0.259, -0.026, -0.086 (maximally localised, another pseudopotential); spread 1.86 Ang^2; bands between
  the mesh points within 9 meV. Si valence bands with bond orbitals decay slowly: 0.27, 0.11, 0.05 eV at 4, 6, 8
  divisions.
- Stage 5 (entangled bands): two published variants are implemented and compared, because they are known to give
  different `U`: (a) disentanglement (Miyake, Aryasetiawan, Imada, Phys. Rev. B 80, 155134 (2009)): the target
  space is a projected subspace inside an outer energy window, the Hamiltonian is made block diagonal between it
  and the rest, and the polarisation is built from the disentangled bands; (b) the weighted method (Sasioglu,
  Friedrich, Bluegel, Phys. Rev. B 83, 121101 (2011)): each transition is removed from `P` with the probability
  that both states lie in the target space.
- Optional (Stage 9): write Wannier90 input (`.amn`, `.mmn`, `.eig`; the `.mmn` overlaps are `M_nm(k, b, 0)` of
  Section 4.2) and read back its `U(k)` matrices, for maximally localised functions without implementing the
  minimisation here.

### 4.6 One-body part and double counting

`t_ij(R)` is the Kohn-Sham Hamiltonian in the localised basis; it reproduces the target bands exactly (checked by
re-diagonalising). The Kohn-Sham bands already contain the Hartree and exchange-correlation mean field of the
target electrons. The plan is to output `t` unchanged together with what a model solver needs to choose its own
correction: the occupations `n_ij` of the localised orbitals and the Hartree and Fock mean-field terms of the model
built from `U` and `n`. A constrained-GW one-body part is out of scope.

### 4.7 Frequency dependence (Stage 7)

Static first. Then `U(i w)` on an imaginary-frequency grid (smooth, no broadening parameter); real frequencies with
a broadening only if needed.

Measured in Stage 7 (D-069): silicon against ABINIT at imaginary frequencies up to 3 Ha, screening within 5.3 % with
the closure term (up to 47 % without it at 3 Ha). SrVO3 `t2g` `U(i w)`: 3.41, 3.86, 7.45, 12.97, 15.43 eV at 0, 0.1,
0.5, 2, 8 Ha, bare 15.85. Real frequencies are not implemented.

### 4.8 Components and interface

| Piece | Where | Language |
|---|---|---|
| States on the full mesh, with eigenvectors | `observables/bands.py` (extended) | JAX |
| Bloch states on the mesh; `a(Q)` gather with a phase per image | `cpp/src/planewave.cpp`, binding in `downfold/planewaves.py` | C++ (CPU) |
| `M`, `P`, `P_t`, dielectric matrix, `W_r` | new package `jax_siesta/downfold/` | JAX |
| Target space, projection, `t(R)` | `jax_siesta/downfold/` | JAX / NumPy |
| `U_ijkl(R)`, singularity treatment | `jax_siesta/downfold/` | JAX |
| Input and output | `io/fdf.py`, `app/` | Python |

User interface (proposal): `Results.downfold(bands=..., orbitals=..., cutoff=..., q_mesh=...)` returning a
`DownfoldedModel` (`t`, `U`, bare `v`, lattice vectors, orbital centres, occupations); fdf keys `Downfold.*` with a
`%block Downfold.Orbitals`. Files, chosen for TRIQS: `<label>_hr.dat` in Wannier90 format for `t` (TRIQS and TPRF
read it), and one HDF5 file with the full tensors `U_ijkl(R)` and the bare ones, the orbital centres and the
occupations. The tensors are stored in the index order of the TRIQS interaction Hamiltonians (operator order
`c+_i c+_j c_l c_k`), with the reduced matrices `U_ij`, `U'_ij`, `J_ij` alongside; the exact conventions and the
archive layout are checked against the TRIQS documentation in Stage 8, with a round trip through TRIQS if it can
be installed in a separate environment.

As built in Stage 8 (D-070): `Results.downfold(orbitals, bands=... | window_ev=... | outer_bands=..., ...)` returns
a `DownfoldedModel`; `%block Downfold.Orbitals` and the `Downfold.*` labels do the same from the input file. The
HDF5 file stores the integrals in charge-density order for all lattice vectors and, for the cell, the arrays in
the TRIQS order with the two-index reductions for equal and opposite spins, and the Hartree and exchange
potentials of the model. The conventions were taken from the TRIQS sources; TRIQS could not be installed, so the
round trip through it is a test that is skipped without TRIQS.

### 4.9 Cost (measured in Stage 1, laptop i7-10510U, 8 threads)

Per q-point, all occupied-empty pairs, 6x6x6 k-points, 172 plane waves (6 Ha), kinetic matrix as Hamiltonian:

| System | Orbitals | Mesh | Mesh route | Sparse route (gather + contraction) |
|---|---|---|---|---|
| Si SZP | 18 | 20^3 (100 Ry) | 3.3 s | 4.5 + 15.1 = 19.6 s |
| Si DZP | 26 | 20^3 (100 Ry) | 5.4 s | 14.5 + 32.8 = 47.3 s |
| Si DZP | 26 | 30^3 (200 Ry) | 17.5 s | 53.4 + 31.9 = 85.3 s |

The diagonalisation of the 216 k-points takes 3 s. SrVO3 DZP (81 orbitals, 583 plane waves at 10 Ha), mesh route,
all 81 x 81 pairs of one `(k, q)`: 4.2 s at 30^3 (150 Ry), 20.5 s at 48^3 (300 Ry). With the 19 % of the pairs that
are occupied-empty this is about 0.8 s per k-point at 150 Ry, that is of the order of 3 minutes per q-point for a
6x6x6 mesh and of an hour for the whole polarisation if the q-points are reduced by symmetry (estimate from these
numbers, not a run). The FFTs are NumPy on one thread; moving them to JAX (and to the GPU) is the first thing to
do when SrVO3 is run.

Measured in Stage 4 (D-066), SrVO3, 81 orbitals, constrained polarisation with closure term, FFT through
`scipy.fft` with threads, wavevectors reduced by symmetry: laptop, 4x4x4, 5 Ha (203 plane waves), 10 irreducible
wavevectors, about 4 minutes each on 8 threads; Snellius genoa, 10 Ha (587 plane waves), 6x6x6, 20 wavevectors,
2450 s each on one thread; 8x8x8, 35 wavevectors, 3 h for the set with 18 processes. No JAX or GPU version yet.

## 5. Validation

Identities (no reference needed):

- `a(0) = S`; `M_nm(k, 0, 0) = delta_nm`; `P` Hermitian in `G, G'` at imaginary frequency; `P_t + P_r = P`.
- The two routes for `M` of Section 4.2 agree.
- `t(R)` re-diagonalised gives the target bands.
- With `P_r = 0`, `U` equals the bare Coulomb integrals of the localised orbitals. Independent values: for one
  atomic orbital in a large cell, the radial Slater integral `F0`; for a molecule, the four-centre integrals of
  the hybrid engine (limited by the Gaussian fit error, which is reported).
- Finite-field check of the RPA response: the density induced by a weak external potential in a calculation with
  the exchange-correlation potential frozen equals `chi_RPA` applied to that potential. This goes through the SCF
  instead of the sum over states. It needs an external potential on the mesh in the SCF. Not done in Stage 2 (the comparison with ABINIT took its place); still open.

External references:

- **RPA dielectric matrix: ABINIT 10.9.0**, frozen in `tests/fixtures/abinit_rpa` (Stage 0, D-062). This ABINIT
  build cannot read PSML, so the reference uses the `psp8` file of the same PseudoDojo table; the two formats were
  compared (local potentials within 2.2e-7 Ha, same projector energies). Si, a = 5.43 Ang, PBE, Gamma-centred
  meshes, 150 bands: dielectric constant 22.08 (4x4x4) and 15.32 (6x6x6) with local fields, 24.27 and 16.90
  without; the inverse dielectric matrix on 15 reciprocal vectors at every irreducible q; the Kohn-Sham
  eigenvalues. The comparison is mesh for mesh (these meshes are far from converged), and between a converged
  plane-wave basis and a numerical orbital basis, so it is done as a basis series (SZ, DZP, TZP and beyond); the
  remaining difference is the measured basis error of the screening. ABINIT includes the commutator of the
  non-local pseudopotential in the long wavelength limit (`inclvkb 2`), which the finite-`q` route of Section 4.4
  contains by construction.
- **cRPA `U`: published SrVO3 `t2g` values**, in `tests/fixtures/crpa_published/srvo3_t2g.json` with their sources.
  The closest set-up is the ONCV column of the RESPACK paper (Nakamura et al., Comput. Phys. Commun. 261, 107781
  (2021), Table 9): PseudoDojo ONCV pseudopotentials with semicore states, Quantum ESPRESSO, maximally localised
  Wannier functions, a = 3.8425 Ang, 8x8x8 k, 50 bands: `U` = 3.50, `U'` = 2.43, `J` = 0.51, nearest-neighbour
  `V` = 0.65 eV (bare 15.73, 14.44, 0.61, 3.60; full RPA 1.06, 0.25, 0.39, 0.02). Across codes `U` is 3.2 to 3.5 eV.
  The same paper gives convergence tables (k mesh, bands, cut-off) that say what differences are meaningful: about
  0.1 eV. Our projected orbitals are not maximally localised, so the bare values are the first thing to compare.
- **ABINIT's cRPA** is a method-level reference only: its local orbitals are built from PAW atomic data (the
  tutorial case is SrVO3 with PAW data sets: `U` = 3.4, average over orbital pairs 2.8, `J` = 0.76 eV at 4x4x4 k).
  It is not run here unless the comparison with the published values leaves a question open.
- **Two-dimensional case**: a published cRPA value for a standard layer (graphene is the usual one: Wehling et al.,
  Phys. Rev. Lett. 106, 236805 (2011)); chosen in Stage 6.

## 6. Risks

1. **Basis completeness for the screening.** The sum over empty states is limited to the conduction bands that the
   orbital basis represents; a DZP basis may underestimate the screening and overestimate `U`. Stage 2 measures
   this against ABINIT before anything is built on top. If the error is large, the options are diffuse and
   higher-angular-momentum shells (the basis optimiser exists), or a response formulation that avoids the sum over
   states (Section 8).
   **Measured in Stage 2 (D-064)**, Si, 181 plane waves, against ABINIT (dielectric constant 22.08 at 4x4x4 k,
   15.32 at 6x6x6; "screening" is the largest error of `1 - eps^-1_GG` over the stored plane waves beyond the head,
   five q-points):

   | Basis (orbitals) | eps_M | head of eps^-1 | screening | screening with closure |
   |---|---|---|---|---|
   | SZ (8) | 13.62 | 50 % | 78 % | 18 % |
   | SZP (18) | 19.76 | 7.2 % | 46 % | 6.9 % |
   | DZP (26) | 21.29 | 4.6 % | 38 % | 6.0 % |
   | TZ2P (44) | 21.33 | 2.8 % | 29 % | 3.7 % |
   | DZP + second d + f (50) | 21.81 | 0.9 % | 19 % | 2.0 % |
   | the same, long orbitals (72) | 21.70 | 0.8 % | 16 % | 3.0 % |
   | DZP at 6x6x6 | 14.80 | 5.1 % | 39 % | 6.1 % |
   | with f shell at 6x6x6 | 15.14 | 1.0 % | 20 % | 2.1 % |

   The long-wavelength screening is 1 to 4 % low and improves with angular momentum, not with more zetas. The
   short-wavelength screening, which decides an on-site `U`, is far too weak in every basis that is affordable.
   The closure term (the weight missing from the basis, placed at the energy given by the f-sum rule; no fitted
   parameter) brings it to 2 to 6 %. Decision proposed: go on, with the closure term on for `U` and a basis with
   one shell of higher angular momentum as the recommended setting; both are reported in the output. Not known:
   how the closure term behaves for 3d states and semicore shells (SrVO3, Stage 4), for the constrained
   polarisation, and with the non-local commutator it neglects.
2. **Projected orbitals are not maximally localised**, so `U` and the range of `t` depend on the construction. The
   Wannier90 interface (Stage 9) is the remedy if this matters for the target systems.
3. **Entangled bands**: the two variants give different numbers by construction; the plan implements both and
   reports both.
   **Measured in Stage 5 (D-067), SrVO3 d-p model at 6x6x6:** d-dp `F0` 3.35 eV with the disentanglement (published
   3.2 and 3.3); dp-dp 10.17 and 10.04 eV with the two methods (published 10.1). The weighted method does not
   converge with the mesh for d-dp (`F0` 2.98, 2.43, 1.40 eV at 2, 4, 6 divisions; the long-wavelength screening
   becomes metallic), so the disentanglement is the method to use when the correlated shell is only part of a
   metallic band.
4. **Long wavelength limit and q convergence** of `U` (slow, like exact exchange in plane-wave codes).
5. **Mesh integration of the plane-wave matrix elements**: same quality as the other mesh integrals (the plane-wave
   cut-off is far below the mesh cut-off); checked by the mesh-cut-off dependence of `M`.
6. **Cost on this laptop** for anything beyond a few atoms; a GPU version of the new gather may be needed early.
7. **Spin-orbit coupling and non-collinear spin** change the pair densities to spinor products; deferred.
8. **Basis for SrVO3** (found in Stage 0): the automatic DZP basis has 81 orbitals and polarises V 3d (an `f`
   shell) and Sr 4p (a `4d` shell) instead of V 4s and Sr 5s. The empty Sr `d` and V `p` states take part in the
   screening, so Stage 4 needs an explicit `PAO.Basis` and a look at how the generator chooses the shell to polarise.
   **Measured in Stage 4 (D-066):** an explicit basis with these shells (92 orbitals) lowers the total energy by
   2.56 eV and the cRPA `U` by 0.12 eV (3.328 against 3.447 eV at 4x4x4, 5 Ha); the automatic basis at 8x8x8 gives
   `U` 3.525 eV and the explicit basis 3.382 eV against the published 3.50 (`U'` 2.526 and 2.394 against 2.43, `V`
   0.762 and 0.695 against 0.65). The generator's choice of the shell to polarise is not changed.

## 7. Stages

| Stage | Content | Check | Status |
|---|---|---|---|
| 0 | Reference set-up: ABINIT Si screening runs; ABINIT cRPA requirements; published SrVO3 values; Sr and V PSML files | `tests/test_downfold_references.py` | done (D-062) |
| 1 | Eigenvectors at any k (`band_states`); Bloch states on the mesh and `M_nm(k,q,G)` by FFT; sparse `a(Q)` with image phases as the second route | `tests/test_downfold_planewaves.py`; Section 4.9 measured | done (D-063) |
| 2 | Full RPA: static `P`, long wavelength limit with overlap correction, dielectric matrix, macroscopic dielectric constant, closure term for the missing empty states | `tests/test_downfold_polarisation.py`; ABINIT, basis series for Si (risk 1) | done (D-064) |
| 3 | Target space for separated bands: projection on trial orbitals, `t(R)` on the Wigner-Seitz set, occupations, orbitals on the mesh with centres and spreads | `tests/test_downfold_target.py`; SrVO3 `t2g` hoppings against published values | done (D-065) |
| 4 | cRPA: `P_r`, `W_r`, `U_ijkl(R)`, bare `v`, singularity treatment, q convergence | `tests/test_downfold_interaction.py`; SrVO3 `t2g` against published values (ABINIT cRPA not run) | done (D-066) |
| 5 | Entangled bands: disentanglement and weighted method | `tests/test_downfold_entangled.py`; SrVO3 d-p model against published values (by hand) | done (D-067) |
| 6 | Two-dimensional materials: truncated Coulomb kernel, q convergence, long-range `U(R)` | `tests/test_downfold_layer.py` (vacuum-height independence); graphene `pz` against published values (by hand) | done (D-068) |
| 7 | `nspin` 2; imaginary-frequency `U` | `tests/test_downfold_spin_frequency.py` (spin-degenerate limit, triplet molecule, frequency identities); Si at imaginary frequencies against ABINIT | done (D-069) |
| 8 | Interface: `Results.downfold`, fdf keys, `_hr.dat` and HDF5 output for TRIQS, theory page, tutorial | `tests/test_downfold_model.py` (driver against the building blocks, round trip of the files with independent readers); tutorial 10 executed; round trip through TRIQS not run (TRIQS not installed) | done (D-070) |
| 8b | Files read with TRIQS; charge self-consistent cycle with DMFT (TRIQS/CTHYB) | `tests/fixtures/triqs/check_model_files.py` (by hand, TRIQS 3.3.1); `tests/test_downfold_charge.py` (cycle with a known fixed point); SrVO3 `t2g` cycle on Snellius (`examples/dmft`) | done (D-071, D-072) |
| 9 | Optional: Wannier90 interface; GPU gather; symmetry reduction of `q` | measured | open |

Each stage ends with its tests, a `DECISIONS.md` entry (Stage 0 is D-062) and the log entries. Stage 2 is a
decision point: if the basis error of the screening cannot be brought down at acceptable cost, the plan is
revised before Stage 3.

## 8. Later, not planned here

- Auxiliary-basis (resolution of the identity) formulation, for larger cells, slabs and molecules.
- Screening without a sum over states: self-consistent response to each pair density (Sternheimer or finite
  field), which needs only occupied states.
- Truncated Coulomb kernels for wires and molecules.
- Intraband term for metals whose Fermi surface leaves the target space.
- Spinor formulation for `nspin` 4 and 8.
- Constrained GW for the one-body part.

## 9. Decisions taken (2026-11-27)

1. **Base branch.** The hybrid-functional work was committed and pushed (`feature/hybrid-functionals`); this branch
   starts from that commit.
2. **Target systems.** Two-dimensional materials and transition-metal oxides.
3. **Reference for `U`.** ABINIT and published SrVO3 values.
4. **Consumer of the model.** TRIQS.
5. **Static `U` first.**
