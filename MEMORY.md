# jsiesta Live Project Memory

- **Repository:** `jsiesta`, branch `main`, version 0.1.0; consolidated release of the development repository
  (`jsiesta_v0.1`, D-001 to D-044) in one commit (D-045). Authorship: `AUTHORS_CONTRIBUTORS.md`.
- **Current phase:** v0.1 complete: Phases 0–3 of `docs/design/IMPLEMENTATION_PLAN.md`, the review remediation and
  the GPU performance work (D-031 to D-044). Open items are listed under *Open issues*.
- **Last updated:** 2026-12-14 (D-081 review round, Phase 0: input errors, no silent numerical fallbacks, Features page; D-062 to D-072 RPA down-folding, stages 0 to 8 and charge self-consistency; D-073 to D-076 analytic gradient of the basis enthalpy on branch `feature/basis-gradient`; D-055 Libxc 7, D-056 hybrid functionals on branch `feature/hybrid-functionals`; D-046 to D-048 fixed costs, D-049 and D-050 basis optimisation, D-051 SIESTA restart files, D-052 projection table and test memory, D-053 user interface and documentation)
- **Status rule:** every "validated" entry below names the test that checks it against an *external* reference.
  Self-consistency tests alone do not count. Run `make check` (ruff, mypy, Doxygen + Sphinx -W, KG rebuild, pytest
  with JUnit XML in `reports/`); `make test-refs` makes missing SIESTA references fatal.

## User interface (D-053)

- `jsiesta in.fdf [--pseudo-dir DIR] [--check]` (also `python -m jax_siesta`, or the input on standard input) runs a
  SIESTA input with `<Label>.psml` files; Python: `jax_siesta.Calculation.from_fdf(...).run()` -> `Results` (eV, Ang).
  Code in `jax_siesta/app`; keywords in `docs/user_guide/fdf_reference.rst`; unused labels are reported.
- The basis is generated from the PSML file by default (Tier B generator); `User.Basis T` reads SIESTA's `.ion.xml`.
  Hydrogen needs `PAO.SplitNormH 0.5`.
- Documentation site: `docs/` (Getting started, User guide, Tutorials, API by section, Theory, Development).
  Tutorials: `docs/tutorials/*.py` + executed `*.ipynb` (`make tutorials`, about 55 minutes on the laptop).
  Examples and PseudoDojo PSML files (H, C, O, Si): `examples/`.

- **Since D-081 (2026-12-14):** an input that cannot be honoured stops (unknown unit, missing lattice, SIESTA
  options that are not implemented, labels close to a supported one); `--ignore-unsupported` /
  `ignore_unsupported=True` turns that into warnings. Exit status 2 input or installation, 1 not converged, 3
  numerical. `run()` raises `SCFConvergenceError` (with `.results`) unless `must_converge=False`; exceptions in
  `jax_siesta/app/errors.py`. One run directory for restart files (`--out-dir`, else the current directory). User
  defaults of both routes in `jax_siesta/app/defaults.py` (LDA, 300 Ry, 1 Bohr magneton per atom for `nspin` >= 2);
  `SCFConfig` fields keep 150 Ry and PBE. `--check` / `Calculation.check()` do the full set-up and print sizes and
  a memory estimate. The report prints the options in effect and the smallest overlap eigenvalue.
- **Features page:** `docs/features.toml` is the one source of the Features tab, of the landing-page summary and
  of the README table (`make features`, `python docs/_features.py --check`); update it with every feature.
- **Phase 1 of the review plan (D-082, 2026-12-14):** ASE calculator `jax_siesta.interop.ase.JSiesta`
  (`docs/user_guide/ase.rst`, `examples/ase`; `energy` = extrapolated, `free_energy` = F); solve with the cell
  plan, k/-k folding for `nspin` 1 and 2, k chunks (`JSIESTA_K_BATCH`), benchmark
  `python -m jax_siesta.testing.bench_scf`; `Results.mulliken`, `hirshfeld`, `dos`, `pdos`, `grid_function` and the
  keywords `WriteMullikenPop`, `ProjectedDensityOfStates`, `SaveRho` (cube files) (`docs/user_guide/analysis.rst`);
  `run(compute_forces_stress=False)`; occupation functions FD, MP, Cold (`OccupationFunction`,
  `Results.energy_extrapolated_ev`) and `Spin.Fix` / `Spin.Total`, compared with SIESTA 5.4.2 by hand (2e-5 eV).
- **Installation (D-082):** `pip install .` builds the library with scikit-build-core into `jax_siesta/_lib`; Libxc
  is required unless `JSIESTA_USE_LIBXC=OFF`; the next `make ffi` reconfigures `cpp/build` to Release. `jsiesta
  --info` lists the environment variables. Tests run with `JSIESTA_COMPILATION_CACHE=off` (`tests/conftest.py`).
- **Phase 2, first part (D-083):** generated tables are splines at 0.005 Bohr (orbitals) and 0.01 Bohr
  (neutral atom), neutral-atom potential built on the logarithmic grid: energies of generated bases moved (H2O
  +22 meV, V +96 meV per atom); every stored energy with O, H or V predates this. Si is 5.0 meV below SIESTA
  because SIESTA's pair term subtracts the self-energy of its `chlocal` table, which is not the charge of its
  `vlocal` (D-088; also diamond 4.75 meV and 6e-4 eV/Ang^3 of diagonal stress, V 4.7 meV). Dipole, slab dipole
  correction, field along a slab normal, Madelung correction for isolated ions
  (`docs/user_guide/slabs_molecules_charged.rst`); `pbc=False` with overlapping images is an error.
- **Mesh cut of orbitals (D-084):** at a zero node of the table; forces of V agree with finite differences to
  4e-5 eV/Ang. Finite-difference checks: steps of 0.001 Ang or less.
- **Mixing (D-085):** `kerker_q0sq_ry` / `JSiesta.Mix.Kerker.q0sq` (0.3 Ry, weight 0.7) for long metallic cells and
  slabs; off by default (costs 1 to 2 iterations on bulk Si and molecules). Symmetry no longer recompiles per
  geometry.
- **Frozen references (D-086):** SIESTA comparisons replay `tests/fixtures/references/siesta` when the binary is
  absent (`JSIESTA_REFS_MODE`, `python -m jax_siesta.testing.freeze_references`). Open from the new cases:
  diamond pair term 0.031 % off under strain; V forces against SIESTA 1.3e-3 eV/Ang at 200 Ry, mesh dependent.
- **Set-up scaling (D-087):** plan build peak about equal to the kept plan; `python -m
  jax_siesta.testing.bench_setup`, `make bench`; laptop limit now Si512 SZ (3.6 GB), Si216 DZP stops in the first
  SCF iteration (dense solve), Si512 DZP in the two-centre integrals. `JSIESTA_GRID_DENSE_BLOCK_LIMIT`.
- **Differences with SIESTA (D-088, D-091):** SIESTA's V forces are off its own energy derivative by 5 to 8e-4
  eV/Ang; its on-site kinetic table is off by 0.1 to 0.3 meV per semicore orbital. jsiesta's on-site T is the
  radial integral (`onsite_kinetic_radial`, `tests/test_onsite_kinetic.py`); tangents in `species/basis_grad.py`
  are integrated with an open end at r_c. Generated-basis energies moved again (V SZP +3.8 meV, H2O +0.2 meV).
  `tests/test_packaging.py` stores a stale Si energy.
- **SIESTA matrix files (D-089):** Y_SIESTA = (-1)^m Y_jsiesta; `io/siesta_files.py` converts on read and write,
  `read_dm`, `write_dm`, `read_nc_restart` need `basis=`. Coefficients from `band_states` and the downfolding
  output keep jsiesta's sign.
- **Grid-cell sampling (D-090):** `Grid.CellSampling`; mesh terms averaged in every SCF iteration by default
  (forces stay derivatives of the energy), `JSiesta.Grid.CellSampling.SCF F` for SIESTA's post-SCF average
  (validated against SIESTA for H2O). One point: egg-box 30 times less for O at 150 Ry, 1.9 times the cost per
  iteration; more than 3 points rebuild mesh plans each iteration (C++ plan cache of 4). Not with symmetry,
  non-collinear spin, hybrids, meta-GGA, rVV10, slab correction.
- **PAO.Basis (D-092):** parsed in `app/basis.py` with SIESTA 5.4.2's grammar; charge confinement `Q` supported
  (constant in the basis gradient); scale factor other than 1 and non-perturbative polarisation are input
  errors. Generated orbitals within 4e-5 of SIESTA's (Sr 4p 1.4e-4). Generated-basis energies moved again.
- **Eigensolver (D-093):** `eigensolver` auto/full/partial (`Diag.Algorithm`, `NumberOfEigenStates`); partial =
  host LAPACK subset solve, default on CPU from 1000 basis functions; `python -m jax_siesta.testing.bench_solve`.
  Laptop limit: Si216 DZP full SCF in 5.2 GB, 190 s. An iterative solver was measured and rejected.
- **Local RI exchange (D-094):** `HFX.Method LocalRI` (opt-in, `hfx/local_ri.py`, `cpp/src/lri.cpp`), energies
  only; good for molecules (0.2 meV per atom), bulk Si 4.7 meV per atom off; `python -m
  jax_siesta.testing.bench_hfx`. Open: forces, auxiliary functions beyond L = 4, screening in the contraction.
- **Spin-orbit projectors (D-095):** nspin 8 uses the lj projectors of the PSML or ion file on every route, other
  modes the scalar set (`select_psml_set`); spin-orbit without lj projectors and `spin-orbit+onsite` are input
  errors. Before D-095 spin-orbit with a generated basis could run without coupling; earlier spin-orbit numbers
  with generated bases are suspect. Bi atom against SIESTA: spin-orbit energy within 1e-5 eV.
- **Docs:** tutorials and examples executed with 190a2a9 (2026-12-15); checks made by hand are described in
  `docs/development/validation_runs.rst`.
- **Review plan:** Phases 0 to 3 done (D-079 to D-094).

## Hybrid functionals (branch `feature/hybrid-functionals`, D-055 to D-058)

- Plan and stage table: `docs/design/HYBRID_FUNCTIONALS_PLAN.md`. Stages 1 to 8 done: Libxc 5.1 to 7.x, hybrid
  description from Libxc, Gaussian fit of the orbitals, integral engine, exchange matrix, SCF, forces and stress,
  non-collinear spin and spin-orbit coupling, full-range hybrids in periodic systems.
- Use: `xc_functional="HSE06"` (or `XC.Authors HSE06`); `PBE0`, `B3LYP` (in a crystal they need a k-point mesh at least as fine as the range of the sparse pattern, and an insulator); every `nspin` (D-058);
  energies, eigenvalues, forces and stress (D-057); settings `hfx_n_gauss` (5) and `hfx_screen_tol` (1e-7).
- Code: `jax_siesta/hfx/` (`nao2gto.py`, `exchange.py`), `cpp/src/eri.cpp`, `cpp/src/hfx.cpp`,
  `cpp/include/jsiesta/libxc_compat.hpp`; the exchange is a host kernel called between compiled SCF steps.
- Validation of `nspin` 4/8 and of periodic PBE0 is by identities and finite differences only (no external
  reference). Truncation to the pattern, `E_x` per cell: Si 0.14 meV (HSE06), 2.1 meV (PBE0); diamond 1.5, 8.3 meV.
- Known, unchanged (D-058): non-collinear GGA stress is not the strain derivative of the energy (3e-4 eV/Ang^3
  for H3 at a 0.2 Ang mesh); mixers not covariant under spin rotation; Co atom with spin-orbit and HSE06 stalls
  at 0.005 Ha electronic temperature.
- HONPAS (D-059): binary `~/Work/codes/siesta-honpas/bin/siesta-honpas` (source `siesta-honpas-75c1e1c2f` next to it), key
  `honpas_bin` in `tests/external_refs.local.toml`. Si HSE06 with the same orbitals and Gaussians: exchange energy 0.28 meV,
  hybrid part of the total energy 0.24 meV and of the forces 2e-4 eV/Ang, bands 4 meV (unexplained). HONPAS prints a hybrid
  stress without the exchange term (checked against differences of its own energy). Hand runs: `reports/honpas_compare/`.
- Performance (D-060, Stage 9): each integral once for its eight orderings, one pass for the six derivative integrals,
  incremental builds in the SCF. Si2 SZ, 3 Gaussians, laptop: build 42 -> 7 s, exchange gradient 199 -> 13 s, whole run
  588 -> 50 s.
- Pattern range and distance bound (D-061): `HFX.PatternScale` (`hfx_pattern_scale`, `build_sparse_pattern(orbital_range_scale=)`)
  extends the pattern for `P` and `K`; Si HSE06 changes by 0.03 meV at 6x6x6 k (at 3x3x3 it does not converge: the density
  matrix repeats within the pattern). Screened kernels also use a bound from Gaussian envelopes of the pair densities
  (7 % fewer quartets on the standard pattern, 40 % on the doubled one). Open: half or more of the computed quartets are
  still negligible in hindsight; d shells, larger systems, diamond and PBE0 on an extended pattern.

## RPA down-folding (branch `feature/rpa-downfolding`, D-062)

- Plan and stage table: `docs/design/RPA_DOWNFOLDING_PLAN.md`. Decided: 2D materials and transition-metal oxides,
  static `U` first, output for TRIQS. Stages 0 (references), 1 (plane-wave matrix elements, D-063) and 2 (static
  polarisation and dielectric matrix, D-064), 3 (target space, `t(R)`, D-065) and 4 (cRPA interaction, D-066) done.
  Stage 5 (entangled bands, D-067) and Stage 6 (layers, D-068) done. Stage 7 (D-069) committed (`6c07fe1`). Stage 8 (D-070) done. Next: optional Stage 9. Stage 8 was (interface,
  TRIQS files).
- Charge self-consistency (D-072, `jax_siesta/downfold/charge.py`, `dm_correction` of `run_scf`,
  `tests/test_downfold_charge.py`, `examples/dmft`): Kohn-Sham step in jsiesta, DMFT step in TRIQS/CTHYB, coupled
  by files. SrVO3 `t2g` on Snellius (`reports/downfold/csc_run1`): `Z` 0.58, cycle converged to solver noise, effect
  of charge self-consistency small (band width +3.6 meV). TRIQS 3.3.1 environment on Snellius:
  `~/triqs33env` with `~/.TRIQS/share/triqs/triqsvars.sh`; start it with `mpirun`, not
  `srun`. Model files checked with TRIQS (D-071). Open: total energy, double counting, entangled bands.
- Stage 8 result (`tests/test_downfold_model.py`, tutorial `docs/tutorials/10_effective_model.py`): one call
  `Results.downfold(orbitals, bands=...)` (`jax_siesta/downfold/model.py`) or `%block Downfold.Orbitals` in the
  input file; files `<label>_hr.dat` (Wannier90 format) and `<label>.downfold.h5` (needs `h5py`). TRIQS index order
  `U_ijkl = (ik|jl)`. Open: TRIQS is not installed on this machine, the round trip through it has not run
  (`test_triqs_reads_the_files` is skipped); the driver refuses `nspin` 2.
- Stage 7 result (`tests/test_downfold_spin_frequency.py`, ABINIT imaginary-frequency reference in
  `tests/fixtures/abinit_rpa`): `frequency_ha` in `polarisation` and `screening_matrix`; a list of responses (one per
  spin) in `screening_matrix` and `densities_right` in `coulomb_integrals`. Si against ABINIT up to 3 Ha within 5.3 %
  with closure. SrVO3 `t2g` `U(i w)` 3.41, 3.86, 7.45, 12.97, 15.43 eV at 0, 0.1, 0.5, 2, 8 Ha. Open: a fully
  polarised H lattice does not converge in the SCF with PBE (not investigated); no magnetic solid run.
- Stage 6 result (`tests/test_downfold_layer.py`; graphene by hand, `reports/downfold/graphene_scf.py`,
  `graphene_u.py`): `truncation=axis` gives the Coulomb interaction cut off at half the cell height
  (`coulomb_kernel`), with its own singular term and `q = 0` head; `Disentanglement(min_projection=1e-6)` selects
  bands by symmetry. Graphene `pz`, DZP, 16x16x1: bare `U00` 16.83, `U01` 8.77 (published 17.0, 8.5); cRPA 9.92, 5.54,
  3.82, 3.41 eV (published 9.3 to 9.7, 5.3 to 5.5, 3.8 to 4.1, 3.5 to 3.6); independent of the cell height to 2 meV.
  `make_structure` takes lattice vectors as rows (a hand script with columns gave a wrong cell).
- Stage 5 result (`tests/test_downfold_entangled.py`; SrVO3 d-p model by hand, `reports/downfold/srvo3_dp.py`,
  `snellius_srvo3_dp.sbatch`, submit with `sbatch --export=ALL,NK=6`): `Disentanglement` in
  `jax_siesta/downfold/entangled.py`. d-dp at 6x6x6, disentanglement: `F0` 3.35, `U_diag` 4.40, `t2g` `U_mm` 4.21,
  `J_m` 0.64 eV (published 3.2 to 3.3, 4.3, 4.0, 0.60); dp-dp 10.17 and 10.04 (published 10.1). The weighted method
  does not converge with the mesh for d-dp (`F0` 2.98, 2.43, 1.40 at 2, 4, 6 divisions, metallic head); reason
  proposed, not verified.
- Stage 4 result (`tests/test_downfold_interaction.py`; SrVO3 by hand on Snellius, `reports/downfold/srvo3_u.py`,
  `snellius_srvo3.sbatch`): SrVO3 `t2g` cRPA at 8x8x8, automatic DZP basis: `U` 3.53, `U'` 2.53, `J` 0.47, `V` 0.76
  eV (published 3.50, 2.43, 0.51, 0.65); full RPA 1.05, 0.28, 0.37 (published 1.06, 0.25, 0.39); bare 15.96, 14.66,
  0.61 (published 15.73, 14.44, 0.61). Explicit basis (92 orbitals, `reports/downfold/srvo3/srvo3_explicit.fdf`)
  at 8x8x8: `U` 3.38, `U'` 2.39, `J` 0.47, `V` 0.70 eV. `q -> 0` term is for cubic cells only (one direction, no wings).
- Stage 3 result (`tests/test_downfold_target.py`; SrVO3 by hand, `reports/downfold/srvo3_t2g.py`): SrVO3 `t2g`
  hoppings -0.270, -0.023, -0.080 eV (published -0.259, -0.026, -0.086), bands 20 to 22 of the automatic DZP basis,
  selected by index (they overlap `eg` in energy).
- Stage 2 result (Si against ABINIT, `tests/test_downfold_polarisation.py`): dielectric constant DZP 21.29, with an
  f shell 21.81, ABINIT 22.08; short-wavelength screening 38 % (DZP) and 19 % (f shell) too weak, 6 % and 2 % with
  `closure=True` (`StaticResponse.polarisation`; parameter-free, silicon only so far). The q -> 0 limit needs the
  overlap correction (default).
- Code: `jax_siesta/downfold/planewaves.py`, `polarisation.py`, `target.py`, `interaction.py`, `entangled.py`, `model.py` (driver, files), `cpp/src/planewave.cpp`, `band_states` in `observables/bands.py`. Production
  route: Bloch states on the mesh + FFT (Si DZP 5.4 s per q at 6x6x6 k); the sparse `a(Q)` route is the check (47 s).
- ABINIT with a PSML reader (libpsml) on Snellius: `~/programs/abinit/build26/src/98_main/abinit`; jsiesta CPU
  environment there `~/wdir/venvs/jsiesta_cpu`, run copy `~/wdir/jsiesta_basis` (D-078)
- References: ABINIT 10.9.0 (`~/Work/codes/abinit-install/bin/abinit`, no PSML reader: use the PseudoDojo `psp8`
  twins) Si RPA screening frozen in `tests/fixtures/abinit_rpa` (dielectric constant 22.08 at 4x4x4, 15.32 at 6x6x6
  Gamma-centred, with local fields); published SrVO3 `t2g` values in `tests/fixtures/crpa_published` (RESPACK with
  PseudoDojo ONCV: `U` 3.50, `U'` 2.43, `J` 0.51 eV). `Sr.psml`, `V.psml` in `examples/pseudos`.
- Open: the automatic basis polarises V 3d and Sr 4p instead of V 4s and Sr 5s; SrVO3 needs an explicit `PAO.Basis`.

## Environment

- `.venv` (Python 3.12 since D-097; the old 3.11 one is kept as `.venv-py311`) from `requirements-dev.txt`: jax/jaxlib 0.12.1, numpy 2.2.6, scipy 1.15.3, spglib 2.8.0,
  mcp 1.27, sphinx 8.2.3, ruff 0.15.7, mypy 2.4.1, dftd3 1.7.0 (optional extra `[dispersion]`), myst-nb 1.4.0,
  jupytext 1.19.7, matplotlib 3.11.2 (documentation notebooks). The package is installed in editable mode (`jsiesta` script).
- `make ffi` builds `cpp/build/libjsiesta_ffi` with Libxc from `LIBXC_ROOT` (else `/opt/etsf`); releases 5.1 to 7.x
  work (tested 6.2.2, 7.0.0, 7.1.2; D-055). PySCF 2.15.1 is in the venv as the reference of the integral tests.
- External references: keys in `tests/external_refs.toml` (empty; set them in `tests/external_refs.local.toml` or `JSIESTA_<KEY>`):
  standard SIESTA 5.4.2, `siesta_spglib_full_impl`, `pr_mgga` SIESTA, SIESTA `Tests/Pseudos`, `pr_mgga` Tests, the SIESTA documentation index,
  scf_params Co pilot. Quantum ESPRESSO 7.5 was used once to freeze `tests/fixtures/qe_rvv10`.

## Validation status (external references)

- **Si bulk components, forces, stress (std + spglib SIESTA):** validated — `test_siesta_bulk_and_symmetry_parity` (matched meshes)
- **Absolute total / free energy:** validated — `test_siesta_total_and_free_energy_parity` (Si, 3 geometries; ≤ 2 meV/cell)
- **Co hcp collinear (nspin = 2, NLCC, semicore):** validated — `test_siesta_co_hcp_collinear_symmetry_parity` (components ≤ 2e-2 eV, F ≤ 1e-4 eV/Å, σ within 3e-3 eV/Å³; the 2.8 % σ_zz gap is the neutral-atom pair term: 57 % SIESTA's table error, 43 % a 0.075 % definitional difference, D-025)
- **Neutral-atom pair energy:** vs the exact value of SIESTA's own formula — `tests/test_na_pair_exact.py` (D-025): PseudoDojo H2O/Si 0.05–0.07 % (SIESTA's printed `Ena` 0.3–2 % off, smooth table error); pilot Co −0.075 % (jsiesta, definitional) and +0.097 % (SIESTA), opposite directions
- **Analytic stress terms = derivatives of their energies (fixed D, E):** validated — `tests/test_stress_components.py` (Si nspin 1; Co nspin 2 GGA and LDA with NLCC; ≤ 1e-9 Ha/Bohr³)
- **meta-GGA / NC / SOC vs pr_mgga:** validated (unchanged tolerances) — `test_pr_mgga_si_bulk_noncol_and_soc_parity`
- **DFT-D3(BJ):** validated — `tests/test_dispersion.py` (simple-dftd3 identity, FD, SIESTA energy/forces/stress)
- **rVV10:** validated — `tests/test_dispersion.py` (QE E_nl to 3.5e-11 Ry, analytic kernel, FD stress)
- **Forces/stress = derivatives of the energy:** validated — FD tests in `test_phase1_scf_and_forces.py`, `test_mgga_soc.py`
- **GPU kernels:** validated against the CPU path (not against SIESTA) — `tests/test_phase3_cuda.py`, 24 of 24 on an A100 with Libxc (job 29610921): orbital–grid kernels and their adjoints on the cached plan (D-036 to D-038), device LDA/GGA XC matching Libxc to 1e-14 (D-039), plans resident, streamed, and streamed without pinning (D-042 to D-044)
- **Tier B PAO generator:** partially — SZ/DZ/DZP radii and trends vs SIESTA (`test_basis_enthalpy.py`); Si energies 4.0 to 6.4 meV per cell below SIESTA 5.4.2 with the same radii (D-080; 5.2 meV of it also with SIESTA's tables); other elements not compared
- **Basis-enthalpy optimiser:** checked against SIESTA (D-040: same `PAO.Basis` in both codes, Si DZ; line minima within 0.05 Bohr, enthalpy curvatures within 3 %, 28 meV constant offset); pressure unit fixed (was 13.6x too small)
- **Gradient of the basis enthalpy (D-073 to D-077):** `species/basis_grad.py`, analytic gradient in `r_c`, `V0`, `r_i`
  with tangent orbitals and a continuous JAX generator; `BasisEnthalpyGradientObjective` and
  `optimize_basis_enthalpy(method="lbfgs")` over a `MappedBasisSpace` (smooth mapping, several structures and
  species). Self-consistency only (laptop CPU): against finite differences of the SCF enthalpy within 1.6e-4 (Si DZ),
  2e-5 (Si DZP), 3e-3 in the mapped coordinates (SiC, 16 parameters) — `tests/test_basis_grad.py`. `nspin = 1`,
  LDA/GGA, no symmetry, no species charge; one perturbative polarisation orbital per shell. Training rounds
  (D-077, tutorials 12 and 13, PseudoDojo): Si DZP at 0.05 GPa 71 meV/atom below the default DZP in a normal
  calculation, SiC DZP at 0.2 GPa 65 meV/atom below; not compared with SIESTA. Optimised basis sets always use
  soft confinement (D-074; enforced in `basis_grad.py` and the gradient objective)
- **Basis assessment (D-078):** `app/assessment.py` (equation of state, band rms against a reference) —
  `tests/test_basis_assessment.py`; ABINIT references for Si and SiC with the same PSML files frozen in
  `examples/basis_optimisation/reference`. `optimize_basis_enthalpy(enthalpy_tol_ev=...)` stopping rule; production
  runs converged to 5 meV in 40 to 44 evaluations (one of four gains 24 meV more with a tighter threshold)
- **Basis-optimisation speed (D-049, D-050):** SiC DZP, 3 structures, per evaluation: 1.32 s on one A100, SIESTA 23.8 s
  (same `PAO.Basis`); symmetry set-up and radial tables reused across evaluations and structures
- **Polarisation orbitals (D-050):** SIESTA convention (parent's cut-off and confinement, SIESTA's source term, `P`
  export); overlap with SIESTA's 1.00000 — `test_exported_polarised_basis_matches_siesta`
- **Broyden / ADIIS mixers:** validated against model problems and Co hcp endpoint/trajectory test — `tests/test_mixers.py`, `test_si_bulk_and_co_hcp_spin_modes_and_mixer_endpoint_agreement` (D-022); no external reference exists; ADIIS is slower than Tikhonov-Pulay on all benchmark systems; GR-Pulay not implemented
- **Harris energy:** validated against an independent recomputation, not against SIESTA — `tests/test_harris.py` (D-023); exact under DM mixing, SIESTA convention (non-variational) under Hamiltonian mixing
- **Phase 0 matrix parity (H2O, graphene, triclinic Si, C bilayer, Co AFM) with PseudoDojo SR PBE:** validated with per-case tolerances — `test_phase0_matrix_parity_against_siesta` (energies ≤ 5 meV except triclinic Si 52 meV; forces ≤ 3e-4 eV/Å except H2O 0.06 and triclinic Si 0.1; the H2O and triclinic-Si force differences are SIESTA's table error in its neutral-atom pair term, D-025)
- **SIESTA mesh criterion:** validated — `test_siesta_mesh_selection_matches_siesta` (15 cells, `criterion="siesta"`, D-020); the default since D-027 (`"jsiesta"` is the legacy option)
- **Fully relativistic PSML below nspin 8:** validated — `test_fully_relativistic_psml_below_nspin8_matches_siesta` (H2O, triclinic Si; same projector set as SIESTA, D-028)
- **Frozen spin axis (non-collinear GGA derivative):** bounded — `test_noncollinear_xc_derivative_with_frozen_spin_axis` (LDA exact, PBE <= 7e-5 relative on a spin spiral; D-026)
- **SIESTA restart files (`.XV`, `.DM`, `.nc`; D-051):** partially — formats byte-identical to SIESTA-written files (`test_siesta_written_dm_and_xv_are_reproduced_byte_for_byte`, needs a SIESTA source tree); spin conventions against a transcription of `diag3k`, round trips and warm starts are self-consistency tests (`tests/test_siesta_files.py`); the exchange with a running SIESTA (`test_siesta_reads_jsiesta_files_and_jsiesta_reads_siesta_files`) has not been run yet
- **User interface (`jax_siesta.app`, D-053):** self-consistency and identity tests only — `tests/test_app_interface.py`
  (eigenvalues vs dense SciPy solution 1e-8 eV, electron count, force vs finite difference 1.1e-5 eV/Ang at 200 Ry,
  file round trips, restart, exit codes). Not validated against SIESTA: `test_same_fdf_input_in_siesta_and_jsiesta`
  (needs `siesta_bin`) has never run; `.FA`/`.EIG`/`.bands` layouts follow the SIESTA sources but were not compared
  with SIESTA-written files
- **Hybrid functionals (D-056):** integrals and the molecular exchange matrix validated against PySCF/libcint
  (`tests/test_eri.py` 1e-10, `test_exchange_matrix_of_water_against_pyscf` 1e-9) with identities (supercell,
  k-points against supercell, Kohn-Sham = Harris); forces and stress checked by finite differences of `E_x` at
  fixed density matrix (1e-7) and of the total energy (mesh-limited, as for PBE); the hybrid SCF against HONPAS for Si
  (`test_hse06_silicon_against_honpas`, D-059: change from PBE to HSE06 in energy, forces, bands; 400 s, gated)
- **Libxc versions (D-055):** XC and meta-GGA tests pass with 6.2.2, 7.0.0 and 7.1.2; SIESTA parity not replayed with 7.x
- **KG verification status:** from JUnit results since D-019 (`make kg-results`); `resume_session_context` separates verified (external reference passed), self-consistent only, failing, skipped and never run

## Upstream issues found (reported here, not fixed upstream)

- SIESTA 5.4.2, cold smearing: the entropy term of the printed free energy has the opposite sign of the
  variational one (D-082).
- SIESTA 5.4.2 `grimme_dispersion_m.F90`: `DFTD3.UseXCDefaults T` overwrites functional parameters with generic
  defaults; D3 stress added with the wrong sign; bundled s-dftd3 1.1.0 gradient ~0.3 % off its energy (D-014).
- `siesta_spglib_full_impl`: forces of symmetric structures are not symmetrised (1e-3 eV/Å residual in hcp Co).

## Performance (A100 vs SIESTA, bulk Si, PBE; `docs/design/known_bottlenecks.md` Section 9)

- SCF iteration 2.4–7.7x faster than SIESTA on 18 ranks and 1.5–3.0x faster than on 192 ranks (8–512 atoms).
- Forces + stress 0.31–6.5 s (8–512 atoms): faster than SIESTA on 18 ranks from 64 atoms up, 2–4x slower than 192.
- r2SCAN forces + stress at 512 atoms 14.8 s with the Hessian plan streamed from host memory (D-043, D-044).
- Set-up and compilation dominate small cells: 7.7 s + 19 s at 64 atoms against 0.5 s for SIESTA's set-up (A100,
  before D-046/D-047). After them (job 29629429, 6 SCF iterations + forces): Si 64 PBE 39.5 s -> 17.3 s (9.7 s with
  a warm cache), a second geometry 19.7 s -> 6.7 s; Si 512 PBE 182 s -> 98 s, second geometry 139 s -> 65 s.

## Open issues

- **Generated basis against SIESTA (D-080):** the generator follows `atom.F` of SIESTA 5.4.2 (grid a = 0.001,
  b = 0.01; odd-numbered grid point for explicit radii; splines for the PSML tables; tail-norm split; default soft
  confinement 40 Ry / 0.9 rc; file density scaled to the ionic charge; `PAO.EnergyShift` 0.01 Ry). Si: same radii
  as SIESTA, energy 4.0 to 6.4 meV per cell below it for six bases, of which 5.2 meV is also there with SIESTA's
  `.ion.xml` tables (ion-electron terms, not a mesh effect, not traced). Bases optimised in jsiesta keep their
  enthalpy in SIESTA (`examples/basis_optimisation/siesta_opt_comparison`). Only Si was compared.
- **Numbers from the old generator:** D-073 to D-078, tutorials 12 and 13 and `examples/basis_optimisation`
  (other than `siesta_opt_comparison`) were measured before D-080 and are not redone.
- **BOBYQA:** `optimize_basis_enthalpy(method="bobyqa")` needs Py-BOBYQA.
- **Optimised bases against plane waves (D-078, `examples/basis_optimisation`):** lower energy and (at 0.05 GPa)
  better bands near the gap than the default DZP, but a worse equation of state (shorter a0, larger B0, growing
  with the basis pressure; SiC B0 +18 % at 0.2 GPa) and, for Si, the lowest valence band at Gamma 0.50 eV too
  high. The objective has no stress or energy differences. All Si bases incl. TZ2P give a0 0.008 to 0.040 Ang below
  and B0 6 to 15 % above ABINIT; the radial grid step explains 0.008 Ang, the rest is not traced.
- **Neutral-atom potential cut (D-075):** `generate_species_from_psml` cuts `V_NA` at the table point below the
  largest cut-off radius: the energy steps by 1.1 meV per 0.02 Bohr of that radius (Si fixture, whose
  `V_loc + Z / r` is 1e-4 Ha at 6.6 Bohr). `basis_grad.continuous_species` uses a taper; the NumPy generator is
  unchanged. Not tried with a real PSML.
- **Basis optimisation:** SCF (0.48 s) and host two-centre integrals (0.42 s) are most of a GPU evaluation; a new
  neighbour set costs a recompilation; large symmetric cells spend tens of seconds in the projection table.
- **Set-up and compilation cost:** reduced by D-046 (no recompilation per geometry, far fewer first-call
  compilations, opt-in persistent cache), D-047 (threaded host builds) and D-048 (one grid plan per geometry, no
  serial zero fill), measured on the A100: a second Si 512 geometry costs 52.6 s. The sparse pattern is still NumPy
  and the largest item (17 s), then the host two-centre set-up and force terms (11 s); 6 SCF iterations of real work
  are 12 s.
- **Host-side work left in the forces:** two-centre derivatives (0.32 s at 64 atoms) are now the largest stage.
- **Meta-GGA XC on the host:** Libxc meta-GGA still runs on the host, now threaded (D-047).
- **Plan limits:** `int32` value offsets cap a grid plan at 2^31 orbital values (about 2800 Si atoms); the host plan
  must fit in host memory.
- **SIESTA re-measurement:** SIESTA timings come from shared nodes with `DirectPhi .false.`; an exclusive-node run
  with ELPA is still open.
- **Restart-file exchange with SIESTA not measured:** `test_siesta_reads_jsiesta_files_and_jsiesta_reads_siesta_files`
  needs `siesta_bin` and `pseudodojo_sr_pbe_dir`; it has never run. `nspin` 4 and 8 file conventions are checked only
  against a transcription of `diag3k`.
- **A100 check of 190a2a9 (D-096):** results agree with the CPU; record in `reports/perf/job30625541/`. On Snellius
  remove the CUDA module's directories from `LD_LIBRARY_PATH` after the build, or every cuSolver call fails
  (`docs/development/validation_runs.rst`). jax 0.4.38 compiles the first force call twice as slowly as
  0.12.1; the pin moved to 0.12.1 (D-097). The Snellius budget of the project was reported low on 2026-12-15.
- **Tests that never run on the laptop:** the Co parity tests (`co_hcp`, `co_afm`) need a SIESTA cache, the
  PseudoDojo set and the Co pilot directory; D-091 moved them over their bounds unnoticed (widened in D-096).

- **Native-basis runs vs SIESTA not measured (D-053):** the same `.fdf` + PSML in both codes
  (`test_same_fdf_input_in_siesta_and_jsiesta`), and the SIESTA-format text files against SIESTA's own.
- **Mesh noise with ONCV pseudopotentials (D-053):** forces move by 0.02 eV/Ang between 150 and 200 Ry for displaced
  Si; SIESTA's remedy (grid-cell sampling) is not implemented.
- **Automatic polarisation shell:** the generator polarises the highest-`l` valence shell; SIESTA's choice for
  elements with d or semicore valence states may differ (not compared).
- Generated orbitals are normalised to 1 within 2.5e-10 on the tables (D-083).

- **SIESTA on the laptop:** `~/Work/codes/siesta-5.4.2/_build/Src/siesta` exists; `siesta_bin` is not set in
  `tests/external_refs.local.toml`, so the parity tests skip.
- **Licence:** none yet; the owner decides (D-081).
- **Synthetic fixtures (`tests/fixtures/psml`):** the p and d states of C, O, Si and Co are not bound; a basis
  generated from them needs explicit radii since D-081.
- **After D-081, not redone:** tutorials 3 and 9 and the quickstart sample output (execute with the D-080
  refresh); knowledge graph; SIESTA parity and GPU tests with the new input rules.

## Next steps

1. Cut set-up and compilation cost (two-centre tables on the device, persistent compilation cache).
2. Meta-GGA XC on the device; `vmat` without atomics.
3. **Not done by choice:** adopting SIESTA's neutral-atom pair formula (D-025); GR-Pulay; a per-iteration Harris
   comparison with SIESTA (needs SIESTA's diagonal atomic initial density matrix).
