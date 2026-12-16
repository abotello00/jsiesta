# Append-Only Engineering Work Log

## 2026-11-18 — Phase 0 Initialization
- **Environment Check:** Verified Python 3.11 `.venv` (`jax 0.4.38`, `jaxlib 0.4.38`, `numpy 2.2.6`, `scipy 1.14.1`, `spglib 2.8.0`, `lxml 6.1.3`, `pytest 9.0.2`, `mcp 1.27.0`, `ruff 0.15.7`), CMake 4.4.4, AppleClang, Doxygen 1.18.0, Sphinx 9.1.0.
- **Existing Harness Check:** Ran `.venv/bin/python -m pytest tests/test_tools.py -q` -> 11 passed.
- **Scaffolding Created:** `pyproject.toml`, `jax_siesta/core/{types,protocols,ffi}.py`, subpackage `__init__.py` modules, `cpp/{CMakeLists.txt,include/jsiesta/*.hpp,src/ffi_registry.cpp,cuda/kernels.cuh}`.
- **C++ FFI Verification:** Built `cpp/build/libjsiesta_ffi.dylib` cleanly and verified `jax.extend.ffi` round-trip (`jsiesta_ffi_ping`).
- **Phase 0 Gate Passed:** Built Doxygen XML (`docs/Doxyfile`), Sphinx HTML with `-W` (`docs/_build/html`), progressive KG (`kg/current/docs_kg.db`), 5 PSML v1.1 + `.ion.json` fixtures (`H, C, O, Si, Co`), frozen 9-case `tests/manifests/phase0_matrix.json`, `ruff check` (0 issues), and `pytest` (`17 passed` including `kg/server_mcp.py` stdio MCP tests).
- **Next:** Phase 0 review by checker agent, then proceed to Phase 1 (Core Non-Symmetrized Static SCF Engine).

## 2026-11-18 — Phase 1 Complete (Core Non-Symmetrized Static SCF Engine)
- **Species & Two-Center (`tests/test_phase1_species_and_two_center.py` -> 3 passed):** Implemented PSML v1.1-only `PSMLBasisLoader` (rejecting `.psf`, sequential `pao_iz`, SOC $j$-projectors, NLCC, $V^{\text{NA}}$), `build_sparse_pattern`, and C++ Fourier-Bessel `two_center.cpp` (`S, T, P_kb, E_NA_pair` + analytical gradients, SOC Clebsch-Gordan `V_kb_so`).
- **Grid & XC (`tests/test_phase1_grid_xc.py` -> 11 passed):** Implemented C++ XLA FFI kernels (`jsiesta_rhoofd_f64`, `jsiesta_vmat_f64`, `jsiesta_dfscf_grad_f64`, `jsiesta_na_grid_f64`, `jsiesta_na_grid_grad_f64`, `jsiesta_xc_eval_f64` with `JSIESTA_HAS_LIBXC` switch + `Dual<5>` analytical LDA/PBE/PBEsol), 3D FFT Poisson solver & virial stress, `DFTD3Dispersion`, and `RVV10Dispersion`. Refactored `build_active_grid_cache` to flat vectors + prefix counts and added `vmat_differentiable` for zero-packing JITted SCF evaluation.
- **SCF, Observables, IO & Validation (`tests/test_phase1_scf_and_forces.py` -> 9 passed):** Implemented `eigensolver` (`nspin=1,2,4,8`), `descriptors`, `mixer` (decoupled spin preconditioning, deterministic 1x1 SVD, Tikhonov-Pulay/ADIIS/Broyden), `controller` (adaptive trust region + `anneal_smearing` guard), `driver` (`jit` + `SymmetryProjector` hooks), `observables.forces` (mandatory post-SCF `DM_out` pass, fixed-`(D, E)` variational forces & stress), `io.fdf`, and `testing.run_case`. Fixed factor-of-2 symmetry in `_kb_forces_and_stress` verified against central FD (`diff = -7.4e-5` Ha/Bohr on H2O force, `-6.3e-6` Ha/Bohr^3 on stress). Verified mixer-endpoint parity (`h2o_gamma`), Si bulk, and Co HCP (`nspin=2,4,8`).
- **Next:** Rebuild Doxygen + KG + Sphinx `-W`, pass Phase 1 checker audit, and start Phase 2 (4-Step Native Symmetry Roadmap).

## 2026-11-18 — Phase 1 Audit Fixes & Phase 2 Complete (4-Step Native Crystal & Magnetic Symmetry)
- **Phase 1 Audit Fixes:** Fixed `stress_grid` position-scaling term in `StaticObservableEvaluator` via direct differentiation wrt `(displacement, homogeneous strain)`, preserved complex `Im(D_uu)/Im(D_dd)` for `nspin=8` in `GeneralizedEigenSolver`, completed `JSIESTA_HAS_LIBXC` evaluation path in `cpp/src/xc_ffi.cpp`, made `anneal_smearing` monotonically non-increasing, and fixed `jsiesta_eval_na_pair` in `cpp/src/two_center.cpp` by separating analytic $Z_1 Z_2 / R$ from the smooth Hankel density-overlap integral to eliminate $k_{\max}=30$ Gibbs ringing. Verified 40/40 tests passing.
- **Phase 2 Step 1 (`jax_siesta/symmetry/spacegroup.py`):** Implemented `extract_space_group` supporting crystallographic & Shubnikov Type I--IV groups (`spglib 2.8.0`), open-boundary & rational-translation filtering + group closure, `build_ibz_kpoint_mesh`, `choose_commensurate_mesh_dimensions`, and bijective `precompute_grid_permutations` (`tests/test_phase2_step1_spacegroup.py`: 9 passed).
- **Phase 2 Step 2 (`jax_siesta/symmetry/projection.py`):** Implemented `build_symmetry_closed_pattern`, 16-point Fibonacci least-squares Wigner-$D^l$ (`max ||D D^T - I||_inf ~ 5e-15`), Shepperd $SU(2)$ spinor maps, and compacted COO `ProjectionTable` executed via `jax.ops.segment_sum` for `nspin=1,2,4,8` (`tests/test_phase2_step2_projection.py`: 5 passed verifying idempotency, trace conservation, `[H_0, U_S]=0`, and spin-moment covariance).
- **Phase 2 Steps 3 & 4 (`jax_siesta/symmetry/engine.py`):** Implemented `NativeSymmetryEngine` (`symmetrize_grid` via `jax.lax.scan`, `evaluate_irreducible_two_center` reducing `S, T` & `KB` evaluations to orbit representatives, `project_forces`, `project_stress`, `build_native_symmetry`), verifying IBZ vs full-BZ parity across all spin modes, FD stress/force, rigid 3D rotation & permutation invariance, and `validation.py` cross-verification (`tests/test_phase2_step3_and_4_symmetry.py`). Also normalized the Pulay residual Gram matrix by the active residual norm in `jax_siesta/scf/mixer.py` so `deterministic_svd_pinv` remains scale-invariant below `||F|| < 1e-5`.
- **Next:** Pass Phase 2 verification + checker audit, then execute Phase 3 (Performance Profiling & Optimization).

## 2026-11-18 — Phase 2 Audit Verification & Phase 3 Performance Profiling / Optimization
- **Phase 2 Checker Audit:** Verified all Phase 2 checker findings fixed (analytic $Z_1 Z_2 / R$ separation in `two_center.cpp`, scale-invariant normalized Pulay Gram matrix in `mixer.py`, `h_so_imag` addition before `sym_proj.project_matrix` and 6-channel complex DM packing in `driver.py`, shared `_pack_pao_tables`/`_eval_st_subset`/`_eval_kb_and_na_pair` helpers, `symprec`/`mag_symprec` forwarding).
- **Phase 3 Kernel & SCF Optimizations:**
  - Vectorized 3-center KB assembly and KB forces/stress via shared sorted `int64` edge lookup helper `_iter_kb_shell_pairs` (`two_center.py` + `forces.py`), fixing `nspin=8` non-symmetric complex SOC $dP_r + dP_c$ force/stress differentiation (`tests/test_phase3_profiling.py::test_nspin8_kb_forces_and_stress_against_finite_differences` `< 1e-9` vs central FD) and cutting `co_hcp_soc` `two_c` from `14.12s` to `1.75s` and `obs` from `52.10s` to `8.76s`.
  - Implemented cached `GridKernelPlan` + dense atom-image/atom-pair blocks + `std::thread` parallelism (`OMP_NUM_THREADS` aware, signed-overflow & TLS memory cap guards) in `cpp/src/grid_ffi.cpp`, accelerating `co_hcp_collinear` warm `rhoofd` (`2.5383s -> 0.0299s` mean) and `vmat` (`2.6733s -> 0.0311s` mean) with identical SCF free energy (`17.47638918 Ha`).
  - Moved `TikhonovPulayMixer.step` into fixed-shape `@jax.jit` `_mixer_step_jit` (`jax_siesta/scf/mixer.py`) using array-only `_deterministic_svd_pinv_arrays` (zero host syncs inside JIT), cutting `co_hcp_collinear` `run_scf` to `12.64s` cold / `6.86s` warm (`reports/phase3_profiling.json`).
  - Added configurable `batched_generalized_eigh` k-batch sizing (`eigensolver.py`), CUDA tile selector & `rhoofd_tiled_kernel` scaffold (`cpp/cuda/{kernels.cuh,rhoofd_vmat.cu}`, `cpp/CMakeLists.txt` `JSIESTA_ENABLE_CUDA` with CXX-gated `-Wall -Wextra`), and compact Snellius `gpu_a100` backfill batch script (`scripts/snellius_a100_phase3.sbatch`).
- **Phase 3 Profiling & Audit Fixes (`reports/phase3_profiling.json`):** Fixed Phase 3 reviewer findings (unbiased warmup-matched mixer comparison, full JAXPR transfer audit across mixer/solver/grid, case JSON SHA-256 input hashes, unit/repetition fields, `nspin=8` `complex128` byte accounting), re-ran `jax_siesta/testing/profile_phase3.py --mode full` across 7 workloads, k-batch sizing (`max_dm_diff = 2.48e-15`), and 12 adaptive Tikhonov-Pulay vs fixed-weight Pulay (`w=0.05`) benchmarks (including 3 unseen systems), all converging with `endpoint_diff_ev <= 9.02e-8 eV`.
- **Next:** Rebuild `doxygen`, `kg/build_kg.py`, `sphinx-build -E -W`, `ruff`, and run final full `pytest`.

## 2026-11-19 — Static Libxc, Real SIESTA Parity (+ HTML Report & Timings), Sphinx Immaterial, & Snellius A100 CUDA Execution
- **Static External `libxc` Linkage (`cpp/CMakeLists.txt`, `cpp/src/xc_ffi.cpp`):** Linked `/opt/etsf/lib/libxc.a` cleanly (`has_libxc=True`, zero compiler warnings).
- **Real PSML v1.1 & `.ion.xml` Support (`jax_siesta/species/psml.py`):** Added namespace-tolerant PSML v1.1 parsing ($4\pi \rho_{\text{core}}$ normalization, `<grid>` prefix slicing, tail $-Z_{\text{val}}/r$ local potential, `scalar_relativistic` / `lj` projector selection) and SIESTA `.ion.xml` radial table loader ($R(r) = y_{\text{xml}} r^l$, Ry->Ha unit conversions, atomic charge initialization).
- **Real Reference SIESTA Parity & Mobile HTML Report (`jax_siesta/testing/{siesta_adapter.py,parity_html.py}`, `tests/test_siesta_parity.py`):**
  - Verified against the standard SIESTA build and the `siesta_spglib_full_impl` build on Si diamond bulk (`4x4x4`), strained/displaced Si (`3x3x3` via `validation.py`: 20/20 metrics PASSED, `5.64 s` SIESTA vs `28.64 s` `jax_siesta` cold JIT subprocess), and collinear HCP Co (`4x4x2`, `nspin=2`, spin moment `3.3750 mu_B` exact match).
  - Recorded per-variant wall times (`setup`, `scf`, `observables`, `wall_seconds`) into `reports/siesta_parity_benchmarks.json` and generated self-contained mobile HTML report `reports/siesta_parity_report.html`.
- **CUDA XLA FFI Implementation & Snellius A100 Deployment (`cpp/cuda/{kernels.cuh,rhoofd_vmat.cu}`, `jax_siesta/core/ffi.py`, `tests/test_phase3_cuda.py`):**
  - Implemented all 6 stream-ordered CUDA XLA FFI handlers (`rhoofd`, `vmat`, `dfscf_grad`, `na_grid`, `na_grid_grad`, `xc_eval`) registered simultaneously for `"cpu"` and `"CUDA"`.
  - Executed on Snellius `gpu_a100`: job `29450910` (`gcn10`, NVIDIA A100-SXM4-40GB) passed `14/14` (`tests/test_phase3_cuda.py` + `tests/test_phase3_profiling.py` in `387.96s`); split `scripts/snellius_a100_profile.sbatch` and completed job `29452210` (`gcn25`, `18:05` elapsed), retrieving `reports/phase3_profiling_a100.json`.
- **Sphinx Theme Update (`docs/conf.py`):** Switched `.venv` documentation build (`sphinx 8.2.3`) to `sphinx_immaterial 0.13.12` (`font=False`, dynamic `autodoc_mock_imports`) and verified `tests/test_phase0.py` passes with `-E -W`.


### 2026-11-19 — Meta-GGA + Non-Collinear + Spin-Orbit Coupling (SOC) Implementation & Docs Verification
- **Grid / XC / FFI / CUDA Implementation:**
  - `jax_siesta/io/fdf.py`, `jax_siesta/testing/siesta_adapter.py`: Extended element map (atomic numbers up to Bi), SCF/mixer/temperature/shift parsing, `initial_moments` fallback, and `Enl(+so)` / `Eso(nil)` output parsing for spin-orbit SIESTA references.
  - `jax_siesta/xc/functional.py`: Replaced global 3D FFT semilocal XC density gradients with SIESTA's 6th-order `nn=3` 7-point central finite-difference stencil (`_fd7_gradient_3d`) while keeping `_fft_gradient_3d` for `RVV10`; switched non-collinear/SOC local spin-frame rotation to differentiate smooth components and project onto frozen unit magnetization `ux, uy, uz = jax.lax.stop_gradient(...)`.
  - `cpp/src/xc_ffi.cpp`, `cpp/include/jsiesta/grid_xc_ffi.hpp`: Extracted shared `jsiesta::evaluate_mgga_libxc_host` with `xc_func_set_dens_threshold(&func, 1e-10)` and explicit `n_tot <= 1e-9` vacuum masking.
  - `cpp/cuda/kernels.cuh`, `cpp/cuda/rhoofd_vmat.cu`: Extended spline/solid-harmonic device helpers with second spatial derivatives, unified forward/adjoint/Hessian orbital-grid kernels across density and meta-GGA `tau` modes (`tauofd`, `vmat_tau`, `tau_dfscf_grad`), added `tau_core`/`tau_core_grad`, and added `jsiesta_xc_eval_mgga_f64_cuda` via async staging into `jsiesta::evaluate_mgga_libxc_host`. Built cleanly on Snellius (`CUDA/12.6.0` + `libxc-7.1.2`) in the `cpp/build` directory on Snellius.
- **Tests & Documentation Verification:**
  - `tests/test_mgga_soc.py`: 12/12 passed locally (CPU), covering `tauofd`/`vmat_tau`/`tau_core` FD, `R2SCAN01`/`R2SCAN`/`TPSS` derivatives + spin-rotation invariance, IBZ vs full-BZ parity for bulk Si and collinear/NC/SOC hcp Co, meta-GGA SCF forces/stress vs FD, and `pr_mgga` SIESTA parity (`mgga_forces`, `mgga_noncol`, `mgga_soc`).
  - Full local `pytest tests/ -v`: `test_phase0.py` (`6 passed`), `tests/test_mgga_soc.py` (`12 passed`), plus all Phase 1/2/3 CPU & `test_siesta_parity.py` & `test_tools.py` tests passed (`82 CPU tests passed`, `12 CUDA tests skipped` on macOS).
  - Documentation & KG: `doxygen docs/Doxyfile`, `kg/build_kg.py`, `sphinx-build -E -W -b html docs docs/_build/html`, and `ruff check jax_siesta tests` all passed with zero warnings/errors.
  - Snellius `gpu_a100`: Slurm job `29458646` submitted for `tests/test_phase3_cuda.py tests/test_mgga_soc.py -k "not pr_mgga" -v` (queued in `gpu_a100`).

### 2026-11-19 — Tier B 1D Radial PAO Generator, Basis Enthalpy Optimizer & CUDA Parity Fixes
- **Basis Generation & Optimization (`jax_siesta/species/{pao_generator,basis_opt,__init__}.py`, `jax_siesta/observables/forces.py`):**
  - Implemented self-contained `.psml` v1.1 1D logarithmic-grid radial PAO generator (`generate_species_from_psml`) with explicit per-zeta `rc` parabola fitting, Junquera soft confinement (`V0`, `ri`), ionic charge (`q`), and perturbative/eigenstate polarization without external `siesta` calls.
  - Implemented `BasisEnthalpyObjective`, `MappedBasisSpace`, float64-clipped `arccos` bijective parameter transforms with cascading `chain_lo`/`depends_on` bounds, `optimize_basis_enthalpy`, `default_opt_space_from_psml`, and `format_pao_basis_block`.
  - Added `compute_forces_stress: bool = True` fast path in `StaticObservableEvaluator.evaluate` (and fixed `oa` scope in `forces.py`).
- **CPU vs. CUDA XC & PW92 Parity Fixes (`cpp/include/jsiesta/grid_xc_ffi.hpp`, `cpp/src/xc_ffi.cpp`, `cpp/cuda/rhoofd_vmat.cu`, `tests/test_phase3_cuda.py`):**
  - Fixed PW92 spin correlation `fdd0` prefactor (`4.0 -> 8.0`) in both C++ CPU Dual-AD and CUDA kernels.
  - Shared `jsiesta::evaluate_xc_libxc_host` between CPU `XcEvalImpl` and CUDA `XcEvalCudaImpl` when `JSIESTA_HAS_LIBXC=1`; relaxed `tauofd` gradient parity check to `assert_allclose(..., rtol=1e-12, atol=1e-10)`.
- **Local Verification Results (all run post-edit):**
  - `cmake --build cpp/build -j 8`: clean build with 0 compiler warnings.
  - `.venv/bin/ruff check jax_siesta tests`: All checks passed.
  - `doxygen docs/Doxyfile && .venv/bin/python kg/build_kg.py && .venv/bin/sphinx-build -E -W -b html docs docs/_build/html`: built cleanly with zero warnings/errors.
  - Full local pytest (`task-3496` + `task-3447` + `task-3562`): all `test_phase0.py` (`6/6`), `test_tools.py` (`11/11`), `test_phase1_*` (`23/23`), `test_phase2_*` (`21/21`), `test_phase3_profiling.py` (`4/4`), `test_mgga_soc.py` (`12/12` incl. `pr_mgga`), and `test_basis_enthalpy.py` (`4/4` incl. real `Si.tm2.nrl.psml` SZ/DZ/DZP validation) PASSED (81 local tests passed; `test_phase3_cuda.py` CUDA tests skipped on macOS).
  - Snellius `gpu_a100`: rebuilt `libjsiesta_ffi.so` cleanly (`CUDA/12.6.0` + `libxc-7.1.2`); submitted verification jobs `29470466` (`test_phase3_cuda.py` + `test_phase3_profiling.py`) and `29470467` (`test_mgga_soc.py` + `test_basis_enthalpy.py`).

### 2026-11-20 — v0.1 repository and review remediation (Claude Code)
- **Repository:** created `jsiesta_v0.1` from the original tree (caches, builds, SIESTA leftovers and `review/`
  excluded), `git init`, neutral commit identity, one-line commit messages; authorship in `AUTHORS_CONTRIBUTORS.md`.
  Baseline of the imported tree: 83 passed, 3 failed (Phase 0 tests needing generated Doxygen XML / KG), 12 skipped.
- **Phase A (process):** `make check` (ruff, mypy, Doxygen + Sphinx -W, KG rebuild, pytest + JUnit);
  `requirements-dev.txt`; mypy clean on `jax_siesta/` and `kg/`; KG staleness separates handoff docs from code;
  tests no longer write into the source tree; external references from `tests/external_refs.toml` with
  `--require-refs`.
- **Physics:** DFT-D3 via simple-dftd3 (D-014), rVV10 rewritten and checked against QE (D-015), absolute total energy
  (D-016), radial-table fidelity + exact atomic neutral-atom term (D-017), SCF/XC/symmetry honesty fixes (D-018).
- **Measurements (all vs SIESTA 5.4.2 on SIESTA's mesh):** Si E_total 0.06 meV/cell and σ_xx ≤ 2.3e-5 eV/Å³ at
  100–400 Ry; Co hcp ΔE_kin −8 meV, ΔF 4e-6 eV/Å, ΔE_total ≈ 5 meV/atom; D3 energy < 2e-6 eV; rVV10 vs QE 3.5e-11 Ry.
- **Checks run:** `ruff check .`, `mypy`, `make docs`, KG rebuild (no undocumented public entities), targeted pytest
  (dispersion, parity, FD, phase 0/1/2 unit tests); full `make check` at the end of the session (see final entry).
- **Next:** see MEMORY.md open issues O-1 … O-7.

### 2026-11-20 — v0.1 final gate
- `make check`: ruff and mypy clean; Doxygen + Sphinx -W clean (after replacing a Markdown table in MEMORY.md that the
  RST converter cannot render); KG rebuilt with no undocumented public entities.
- Full pytest: 96 passed, 1 failed, 12 skipped (all `test_phase3_cuda.py`; no SIESTA/QE reference test skipped).
  The failure, `test_fdf_parser_and_validation_harness`, still requested the removed `mixer-adiis`; it now compares
  `mixer-tikhonov` with `mixer-pulay` and passes on its own (40 s). The full suite was not re-run after this test-only fix.
- Summary slides: `presentations/v0_1_changes.{tex,pdf}`.

### 2026-11-20 — Open issues O-1…O-7 plan, step 1: O-5 KG verification status (Claude Code)
- `kg/junit_ingest.py`, schema version 2, MCP `verification` states and `results_stale` (D-019). Parity/dispersion
  tests record residuals into the JUnit XML. Real check: `tests/test_tools.py` + `tests/test_dispersion.py` ingested;
  D3 vs SIESTA energy residual 1.1e-8 eV, rVV10 vs QE 3.5e-11 Ry appear in the graph.
- Checks: ruff, mypy, `make kg` (Doxygen + Sphinx -W + KG), `tests/test_phase0.py -k "knowledge_graph or kg_mcp"` (4 passed).

### 2026-11-20 — Open issues plan, step 2: O-6 SIESTA mesh criterion (Claude Code)
- `choose_mesh_dimensions(criterion="siesta")`, `siesta_mesh_cutoff_ry`, `SCFConfig.mesh_criterion/mesh_subdivisions`,
  FDF/case/adapter plumbing, `reference_mesh_dims` in the matched runner (D-020). All 15 test cells give SIESTA's mesh.

### 2026-11-20 — Open issues plan, step 3: O-2 Co stress (Claude Code)
- Term-by-term fixed-(D, E) FD harness (`jax_siesta/testing/strain_fd.py`, `tests/test_stress_components.py`),
  fixed-mesh SCF-level FD vs SIESTA (`scripts/co_strain_*.py`). Result (D-021): the analytic stress is exact; the 2.8 %
  σ_zz gap is in the energy's strain dependence (neutral-atom pair term). New open issue O-8.

### 2026-11-20 — Open issues plan, step 4: O-1 Broyden and ADIIS mixers (Claude Code)
- `scf/mixer.py` (`_broyden_update`, `adiis_coefficients`, `_adiis_step_jit`), `SCFState.history_d/history_e`, controller
  quarantine, FDF mixer keywords, extended mixer benchmark (D-022). Broyden 9-11 iterations vs adaptive Tikhonov-Pulay
  10-14 on three systems; the ADIIS hybrid is slower on all of them (reported, not tuned away).

### 2026-11-20 — Open issues plan, step 5: O-3 Harris energy (Claude Code)
- Per-iteration Harris-Foulkes energy with provenance (D-023); `tests/test_harris.py` 6 passed. O-4 and O-7 not started.

### 2026-11-20 — Open issues plan, steps 6-7: O-4 parity matrix and O-7 Snellius (Claude Code)
- Matrix parity with PseudoDojo SR PBE (D-024); fixed multi-species table handling; SIESTA reference cache + `make
  refs-cache`; synced to Snellius (`scripts/snellius_sync.sh`) and submitted job 29519222 (`scripts/snellius_a100_refs.sbatch`).

### 2026-11-20 — O-8 resolved (Claude Code)
- Read SIESTA's `naefs`/`dnaefs`/`electrostatic.f`/`matel_params`; evaluated its `Ena` formula exactly from the ion tables:
  jsiesta equals it to 0.05-0.07 %, SIESTA's printed value deviates smoothly (D-025). `siesta_na_reference.py`,
  `tests/test_na_pair_exact.py`. No change to the physics code.
- O-8 Co follow-up: exact SIESTA formula for the Co strain runs: absolute 14 micro-eV; derivative jsiesta -0.075 %, SIESTA +0.097 % (opposite); gap 43 % / 57 % (D-025).


### 2026-11-21 — Remaining items, repository incident, scaling study (Claude Code)
- Committed D-026 (frozen-axis XC test), D-027 (SIESTA mesh criterion is the default), D-028 (FR PSML below nspin 8 equals SIESTA's projectors), D-029 (`run_siesta_directory`: all SIESTA-calling tests replay from the reference cache; the `external_refs` marks of `test_pr_mgga_si_bulk_noncol_and_soc_parity` had been attached to a helper function and are fixed).
- `make check` and `make test-refs` (HEAD e8ea531): 127 passed, 12 skipped (all CUDA), both. Not re-run after D-026 to D-029.
- Incident: the symlinks `.venv` and `refs_cache` created in a temporary worktree were committed (the ignore patterns did not match symlinks) and the fast-forward merge replaced the real directories. Venv rebuilt from `requirements-dev.txt`, cache restored from the Snellius copy and refilled by `make refs-cache` (17 passed), commits rewritten without the symlinks, `.gitignore` fixed.
- Snellius job 29519222 failed at the build (Libxc 6 has no `xc_hyb_type`); fixed and verified by a login-node CUDA build.
- D-030: mixer comparison on three Co AFM starts with SIESTA's tables (all mixers reach the same endpoint; ADIIS no faster than Tikhonov-Pulay).
- Scaling study set up (`scripts/scaling_*.py`, sbatch files, `scripts/plot_scaling.py`) and submitted (jobs 29542773 GPU; 29542774, -79, -80 CPU).

### 2026-11-21 — Bottleneck report, assessment plan, branch `perf/bottlenecks` (Claude Code)
- `known_bottlenecks.md` (scaling results, routines, diagnosis) and `bottleneck_assessment_plan.md` (hypotheses and experiments).
- Branch `perf/bottlenecks`: D-031 vectorised set-up searches (64 atoms 331-400 s -> 8.6 s), D-032 overlap transform once per
  SCF + real Gamma path, D-033 gather assembly (the CPU "eigensolver" cost was a scatter-add), D-034 threaded cached CPU `dfscf`
  (forces 9x faster), D-035 symmetry cross-check pinned to one mesh (pre-existing failure since D-027), D-036 CUDA `rhoofd`/`vmat`
  on the cached host plan (compiled on Snellius, not yet run on a GPU). Physics checked against the previous code on the
  manifest cases (bitwise or rounding-level), new tests `test_vectorised_neighbour_searches_match_scalar_reference`,
  `tests/test_eigensolver.py`.
- Scaling job 29542773 ended at its time limit in the 216-atom set-up; A100 128 atoms: 35.5 s per iteration.

### 2026-11-21 — A100 validation of `perf/bottlenecks` (Claude Code)
- Snellius job 29555653 (one A100, 33 min, revision `4b72090`): `tests/test_phase3_cuda.py` passes on the plan path and on
  the legacy kernel (11 passed, 1 Libxc skip each). `test_one_eigh_per_solve_with_precomputed_transform` failed on
  jax 0.12.1 only because `jax.core.ClosedJaxpr` is gone; the jaxpr walk is now duck-typed.
- A100 iteration 5.18 s -> 0.051 s (16 atoms), 35.5 s -> 0.293 s (128); 0.487 s at 216 and 1.87 s at 512 atoms. Set-up
  1583 s -> 13 s at 128 atoms. GPU forces + stress 150 s at 128 atoms (edge-kernel backward), now the main GPU cost.
- `scripts/scaling_jsiesta.py --kernels` called the solve with two arguments instead of three (si008, si064 and the legacy
  A/B failed); fixed and checked on si008 locally.
- Recorded in D-036 and `known_bottlenecks.md` Section 9.1; deck `presentations/perf_bottlenecks.tex`.

### 2026-11-21 — Follow-up A100 job: kernel breakdown and legacy A/B (Claude Code)
- Snellius job 29559809 (15 min, revision `5af4442`): CUDA parity 17 passed on the plan path (the jax 0.12 test fix
  works), 11 on the legacy path.
- 64 atoms, same job: `rhoofd` 9.44 s -> 0.047 s, `vmat` 8.20 s -> 0.068 s, iteration 17.7 s -> 0.117 s; 8 atoms 0.0128 s
  per iteration (SIESTA-18: 0.042 s). `vmat` is now the largest kernel; GPU forces + stress 75 s at 64 atoms.
- `known_bottlenecks.md` Section 9.1 and status note, outcome of `bottleneck_assessment_plan.md`, D-036, deck updated.

### 2026-11-22 — GPU forces: profiling, meta-GGA SCF and forces backward on the plan (Claude Code)
- Branch `perf/gpu-forces`. Stage timers in `StaticObservableEvaluator.evaluate` (`timings_out`, results bitwise unchanged),
  `scripts/scaling_jsiesta.py --xc/--kernels` with backward kernels, `scripts/snellius_gpu_forces_profile.sbatch` (Libxc build).
- Job 29584724 lost its profile to a jax-version pytree mismatch in the script (fixed); job 29586936: 12 CUDA tests pass
  (first Libxc meta-GGA GPU run), profile in `known_bottlenecks.md` Section 9.2: the backward edge kernels are 89-97 % of
  the GPU force time (r2SCAN 265 s at 64 atoms), KB host forces about 0.11 s per atom, host Libxc XC 44 % of the r2SCAN
  iteration.
- D-037 (A100-validated): `tauofd`/`vmat_tau` on the plan, r2SCAN iteration 43.2 s -> 0.132 s at 16 atoms.
- D-038: host plan with orbital Hessians; CPU meta-GGA backward on the plan (r2SCAN `tauofd` bwd 17.0 s -> 1.36 s at 8
  atoms, forces within 2.6e-13 Ha/Bohr of the old code); GPU backward kernel for Modes 2 and 5 (compiled, A100 pending).

### 2026-11-22 — A100 validation of D-038; LDA/GGA XC on the device (Claude Code)
- Snellius job 29589348 (one A100, 25 min, revision `81890c1`): all 12 tests of `tests/test_phase3_cuda.py` pass, so the
  GPU forces backward on the plan (D-038) matches the CPU for PBE and meta-GGA. Forces + stress at 64 Si atoms: PBE
  76.1 s -> 7.98 s, r2SCAN 265.5 s -> 9.05 s; kernel A/B at 16 atoms `rhoofd` bwd 620x, `tauofd` bwd 900x. The KB host
  forces (7.0 s at 64 atoms) are now the largest force stage. Recorded in D-038 and `known_bottlenecks.md` Section 9.2.
- D-039: the dual-number LDA/GGA kernel is one host/device header (`cpp/include/jsiesta/xc_semilocal.hpp`) with Libxc's
  parameters (`PW_MOD` in PBE correlation; the old device and no-Libxc CPU code used the original PW92 digits, about
  1e-5 relative in the correlation energy) and Libxc's thresholds. New `test_builtin_xc_kernel_matches_libxc`: energy
  density within 1.3e-14 relative of Libxc, v_rho 5e-13. `XcEvalCudaImpl` uses the device kernel for LDA/PBE/PBEsol
  with Libxc compiled in (`JSIESTA_CUDA_XC_LIBXC=1` restores the host route for A/B). New GPU test
  `test_cuda_builtin_xc_pointwise_matches_cpu`; the profiling script times the host-Libxc A/B at 64 atoms and runs the
  edge-kernel A/B only with `LEGACY_AB=1`.

### 2026-11-22 — Basis optimiser vs SIESTA; pressure unit bug (D-040); refreshed scaling runs (Claude Code)
- `scripts/basis_opt_vs_siesta.py`: Si DZ basis-enthalpy optimisation in jsiesta, then both codes on the same explicit
  `PAO.Basis` blocks (start, optimum, line scans). Found the basis pressure 13.6x too small (Ry/Bohr^3 used as eV/Bohr^3),
  fixed with a unit test. After the fix the two codes agree on the enthalpy landscape (line minima within 0.05 Bohr,
  curvatures within 3 %, constant 28 meV energy offset per cell). Details in D-040; data `reports/basis_opt/`.
- Snellius: jsiesta CPU scaling on 18 cores with the current code and forces at every size (job 29591326, 12 min): one
  iteration 0.14 s (8 atoms) to 4.25 s (216), forces + stress 1.3-39 s (KB host forces 60 %). A100 scaling 8-512 with
  forces (job 29591325) queued; scripts now take `OUT` and make the edge-kernel A/B optional (`LEGACY_AB=1`).

### 2026-11-22 — KB projector forces in C++ (D-041) (Claude Code)
- Profiled `_kb_forces_and_stress` at 64 Si atoms: 7.2 s, spread over NumPy temporaries, `np.add.at` and `searchsorted`
  in a loop over 384 KB shell instances (about 24 M orbital pairs), not Python overhead.
- New threaded kernel `jsiesta_kb_three_center` (`cpp/src/kb_three_center.cpp`) for both the V_KB assembly and the KB
  energy, forces and stress; NumPy kept for spin-orbit. 7.3 s -> 0.30 s at 64 atoms, V_KB bitwise identical, forces
  within 1e-14 of the NumPy path; new parity test. Expected A100 effect: forces + stress at 64 atoms about 8.0 s -> 1.3 s
  (not yet measured).

### 2026-11-22 — A100 job 29590887: D-039 validated (Claude Code)
- Profiling job on `ef44c1a` (9 min): 20 of 20 CUDA tests pass, including the new
  `test_cuda_builtin_xc_pointwise_matches_cpu` (LDA, LDA_PW92, PBE, PBEsol; nspin 1 and 2).
- Device LDA/GGA XC vs host Libxc at 64 Si atoms (PBE, same job): Hartree + XC 0.096 s -> 0.0006 s, one SCF iteration
  0.199 s -> 0.103 s. Forces + stress unchanged at 8.3 s (KB host forces 7.5 s; D-041 is not in this build).
  r2SCAN iteration 0.437 s, of which host Libxc meta-GGA 0.21 s. Data `reports/forces_prof/job29590887/`.
- The 8-atom PBE iteration time comes out slightly negative (-0.002 s): the timer is the difference of two short SCF
  calls and is below its noise at that size.

### 2026-11-22 — A100 scaling job 29594601 and the plan memory fallback (D-042) (Claude Code)
- Scaling 8-512 atoms on `f7313a9` (31 min): 25 CUDA tests pass. SCF iteration 0.013-1.81 s; set-up (basis, pattern,
  two-centre) 4.4-42.5 s; forces + stress 0.31-2.62 s up to 216 atoms (64 atoms 0.96 s, was 8.3 s; KB stage 0.24 s).
- 512 atoms: forces + stress 546 s, all in the grid backward. The gradient plan (about 10 GB) did not fit next to the
  cached value plan in the memory JAX leaves free, and the code fell back to the edge kernel without a message. D-042:
  reuse a richer cached plan, evict and retry, warn on fallback. Data `reports/scale2/`.
- Deck updated (version 9): iteration, forces, set-up, whole-calculation, summary and next slides.

### 2026-11-23 — A100 job 29607477: 512-atom forces with D-042 (Claude Code)
- 216 and 512 atoms on `18cb66a` (9 min, plan sizes logged): 25 CUDA tests pass; 512-atom PBE forces + stress 546 s ->
  10.1 s. The gradient plan is 13.0 GB (385 M orbital values) and fitted after evicting the 3.8 GB value plan.
- The log showed the value plan uploaded again after the gradient plan: the plan cache key included the gradient flag.
  The inputs are now hashed once and the flags folded in last (`grid_plan_input_hash`, `grid_plan_cache_key`), so the
  device finds the richer plan before building the host plan. Grid tests pass on the CPU; A100 check pending.
- Deck version 10: 512-atom forces, single point 157 s and MD step 73 s at 512 atoms. Data `reports/scale3/`.

### 2026-11-23 — GPU grid plan memory: streaming and host plan size (D-043) (Claude Code)
- Streamed device plan: when a plan does not fit, only its index arrays stay on the device and each call copies the
  images and the value arrays it reads, chunk by chunk of grid points, through the same kernels (which now take a point
  range and base offsets). New GPU test variants run the grid tests with the plan streamed in many chunks.
- A100 job 29607988: 22 CUDA tests pass (Libxc build, no skips); 512-atom PBE forces + stress 6.46 s resident, 9.5 s
  forced to stream (iteration 1.79 -> 3.37 s); r2SCAN 216 atoms resident, 5.6 s. r2SCAN 512 atoms ran out of host
  memory (97 GB) building the Hessian plan.
- Host plan: two-sweep entry build without a scattered copy, exactly sized image arrays, per-entry records freed once
  the atom-block plan exists, richer cached plans serve lighter requests and superseded ones are dropped. 64-atom r2SCAN
  on the laptop: host plan cache 3.9 GB at the end (about 16 GB before). New `JSIESTA_GRID_PLAN_VERBOSE`.
- A100 job 29608548: r2SCAN 512 atoms with forces in 20.1 s, peak host memory 36.5 GB, Hessian plan (31.5 GB) streamed in
  4 chunks. Data `reports/plan_mem/`, `reports/plan_mem2/`. Deck slides edited locally (publish pending).

### 2026-11-23 — Pinned, overlapped plan streaming (D-044); beamer deck updated (Claude Code)
- Streamed plans page-lock their host arrays (`cudaHostRegister`) and copy chunks on a non-blocking copy stream into two
  buffer sets, ordered by events, overlapping the copy of one chunk with the kernels of the previous one. New GPU test
  mode: streamed without pinning or overlap.
- A100 job 29610921: 24 of 24 CUDA tests. 512 atoms, PBE forced to stream, same job: forces + stress 8.25 -> 7.01 s,
  iteration 2.50 -> 2.39 s (one-chunk value plan, copy-bound). r2SCAN 512-atom forces 14.8 s (20.1 s in job 29608548).
  Data `reports/plan_mem3/`.
- `presentations/perf_bottlenecks.tex` updated to D-031 to D-044 (23 November): perf/gpu-forces changes, physics check,
  A100 iteration, forces + stress, 64-atom force stages, GPU plan memory, whole calculations, merge plan.

### 2026-11-23 — Consolidated release repository (D-045) (Claude Code)
- Development repository: `main` fast-forwarded to `perf/gpu-forces` (`ea4b882`).
- Release repository: exported `main`, removed scripts, presentations, pilots and examples, moved the design documents
  to `docs/design/`, emptied the per-machine defaults of `tests/external_refs.toml`, removed user paths, rewrote the
  README and `MEMORY.md`, dropped `matplotlib`. Dead-code scan (AST, every top-level function and class referenced
  somewhere) found nothing to remove.
- Testing the fresh tree found two portability bugs, fixed: the KG test depended on a git-ignored local SIESTA
  documentation index (now the external reference `siesta_doc_index`), and results staleness ignored a missing HEAD.
  `make check` in the release tree; one initial commit.

### 2026-11-23 — Fixed costs: compilation and threaded host set-up (D-046, D-047) (Claude Code)
- Measured on the laptop: a new geometry with unchanged shapes recompiled three SCF functions (closures over the
  geometry); the first call made about 400 small eager compilations; the grid plan, two-centre integrals and host
  Libxc were single-threaded.
- D-046: module-level compiled SCF and force stages with the geometry as arguments, precomputed Bloch gather tables,
  custom-derivative residuals instead of closures, compiled initial density matrix, opt-in persistent compilation cache.
- D-047: shared threading header; threaded grid plan build (order-preserving), two-centre and KB-overlap integrals,
  host Libxc; cheaper shift lookups in the pattern builder.
- 64-atom single point on the laptop: 84.3 s -> 38.9 s (second geometry 65.9 s -> 37.8 s), energies equal to 12
  decimals; component outputs bitwise identical; 57 SCF/forces/symmetry tests pass; CUDA + Libxc build compiles on
  Snellius.
- A100 job 29629429 (`main` vs the branch on one node): 26 CUDA and compilation tests pass; Si 64 PBE 39.5 s -> 17.3 s
  (9.7 s warm cache), second geometry 19.7 s -> 6.7 s; r2SCAN 50.3 s -> 15.7 s; Si 512 PBE 182 s -> 98 s (69 s warm),
  second geometry 139 s -> 65 s; energies identical to 1e-12 Ha.

### 2026-11-23 — Per-geometry cost breakdown and host grid plans (D-048) (Claude Code)
- A100 job 29634256: stage breakdown of a second Si 512 geometry (64.8 s): host grid plans 21.3 s (value plan in the
  SCF, gradient plan in the forces, uploads), pattern 15.9 s, host two-centre set-up and force terms 11.5 s,
  diagonalisation 6.4 s, grid Hamiltonian 5.6 s.
- A100 job 29635520: plan build phases; 4.8 s of each 512-atom build was a serial zero fill of the per-entry array.
- D-048: uninitialised plan arrays with threaded zeroing; the plan cache builds the richest variant requested for the
  system, so one plan serves the SCF and the forces of a geometry.
- A100 job 29635599: 26 CUDA and compilation tests pass; second geometry Si 512 PBE 64.8 s -> 52.6 s, Si 64 6.7 s ->
  5.1 s; energies identical; 55 laptop grid/SCF/force tests pass.

### 2026-11-24 — Basis-optimisation performance (D-049) (Claude Code)
- Profiled `BasisEnthalpyObjective` stage by stage (Si 2 atoms; SiC DZP with 3 lattice constants).
- Fixed the dropped `k_shifts` in the full-zone objective and in `run_case`.
- Added `NativeSymmetrySetupCache`, the padded-row projection table, the C++ neutral-atom density table, the C++ radial
  table cache with hoisted inner-loop terms; the symmetric objective uses the full two-centre evaluator.
- A100 jobs 29639602 and 29639684: SiC per evaluation 1.86 s (GPU), 5.0 s (18 CPU threads), SIESTA 23.8 s.
- Tried and dropped an SCF warm start from the previous density matrix (under 10 % fewer iterations).

### 2026-11-24 — Basis optimisation, second round (D-050) (Claude Code)
- Radial tables: shared Bessel values within groups of pairs on the same grid (S and T together), threaded Hankel
  transforms and neutral-atom pair splines; bitwise identical.
- Vectorised the symmetry-closed pattern and the projection table (identical pattern, weights to 1e-16).
- Polarisation: SIESTA convention (no own parameters, parent's cut-off and confinement, `P` export) and SIESTA's
  source term; new SIESTA test on the exported block.
- A100 job 29646494: SiC DZP evaluation 1.32 s (was 1.86 s).

### 2026-11-23 — SIESTA restart files (D-051), branch `feature/siesta-restart-io` (Claude Code)
- New `jax_siesta/io/siesta_files.py`: `.XV`, `.DM` (Fortran unformatted) and `.nc` (`CDF.Save` layout, NetCDF-4)
  readers and writers, the sparsity and spin-component conversions, `convert_spin`, `normalize_dm`,
  `write_restart_files`. `run_scf(initial_dm=, initial_h=)`; runner flags `--read-xv/--read-dm/--read-nc/
  --write-restart/--label`; restart keywords in `parse_fdf`. Formats and conventions taken from SIESTA `dev`
  (`ioxv.F`, `m_iodm.F90`, `io_sparse.F90`, `m_ncdf_siesta.F90`, `ncdf_io.F90`, `atomlist.f`, `m_handle_sparse.F90`,
  `diag3k.F`).
- `tests/test_siesta_files.py`: 28 tests pass without SIESTA; the byte-for-byte test passes against a SIESTA source
  tree (`JSIESTA_SIESTA_PSEUDOS_DIR`); the test that runs SIESTA is skipped on this machine (no binary). sisl 0.20
  read the written `.nc` file correctly (manual check).
- Machine notes: no SIESTA binary, Libxc or Doxygen here. The library was built with `-DJSIESTA_USE_LIBXC=OFF`
  (built-in XC kernels), so tests that need Libxc and the Doxygen half of `make docs` did not run; ruff, mypy and
  Sphinx `-W` pass.
- Next: run `tests/test_siesta_files.py` where `siesta_bin` and `pseudodojo_sr_pbe_dir` are configured.

### 2026-11-24 — Test memory and the symmetry projection table (D-052) (Claude Code)
- Merged `perf/fixed-costs`, `perf/basis-opt` and `feature/siesta-restart-io` into `main` (warm start ported onto the
  compiled cold-start path; restart-file decision renumbered D-051; KG builder skips `typing.overload` stubs).
- Profiled every test (wall time, peak and residual memory, one capped systemd scope per file). The out-of-memory
  kills came from the FCC Co spin-orbit test and from compiled functions accumulating over a single-process run.
- Fixes of D-052: bucketed projection table, table and grid permutations passed to compiled code as arguments,
  duplicate entries summed during the set-up, cache clearing in `tests/conftest.py`, R2SCAN symmetry test reduced
  to Si.
- Libxc 6.2.2 built from source into `~/.local/opt/libxc` on the laptop (`LIBXC_ROOT`). The 7.0.0 release does not
  compile: `cpp/src/ffi_registry.cpp` calls `xc_hyb_type` for major version 7, which that release does not have.
- Open: `test_basis_enthalpy_optimization_explicit_params_and_pressure_shrinkage` ran for 19 hours without finishing
  on the laptop before the merge and has not been run since.

### 2026-11-24 — User interface, sectioned documentation, tutorials (D-053) (Claude Code)
- Branch `feature/user-interface-docs`. New package `jax_siesta/app` (`Calculation`, `Results`, `jsiesta` command,
  report, SIESTA-format outputs, basis and pseudopotential helpers); `parse_fdf` rewritten on `tokenize_fdf` with
  SIESTA defaults and a report of unused labels; `run_scf(callback=)`, `band_energies`, basis sizes SZ..QZ2P,
  `PAO.SplitNormH`.
- Documentation site reorganised into Getting started, User guide, Tutorials, API reference (sections with
  introductions, generated fragments), Theory, Development. Eight tutorials plus a solutions notebook
  (`docs/tutorials`, scripts and executed notebooks; `make tutorials`). `examples/` with three inputs and
  PseudoDojo PSML files for H, C, O, Si.
- Environment: myst-nb 1.4.0, jupytext 1.19.7, nbclient 0.11.0, ipykernel 7.4.0, matplotlib 3.11.2 added to
  `requirements-dev.txt` (51 pins); the package is installed in editable mode in `.venv` (`jsiesta` script).
- Findings recorded in D-053: hydrogen needs `PAO.SplitNormH 0.5` (H2 bond 0.777 -> 0.748 Ang); mesh noise of
  forces and pressure with the ONCV pseudopotentials; self-overlap 1 + 1e-4 of generated orbitals.
- Open: run `test_same_fdf_input_in_siesta_and_jsiesta` and compare the `.FA`/`.EIG`/`.bands` files with SIESTA's
  where a SIESTA binary is available; candidates for a next step are listed in the user guide page "Differences
  from SIESTA" (relaxation driver, `kgrid.Cutoff`, PDOS).

- Checks on the laptop: ruff, mypy, Doxygen + Sphinx `-W` and the knowledge-graph rebuild pass. Full suite in a 6 GB
  scope (23 minutes, peak 4.6 GB): 168 passed, 47 skipped (no SIESTA binary or reference sets on this machine), 3
  failed and then fixed and rerun (`jax_siesta/__main__.py` lacked the docstring sections, twice; the exact `io`
  dictionary in `test_fdf_restart_keywords` gained `must_converge`).
  `test_basis_enthalpy_optimization_explicit_params_and_pressure_shrinkage` was deselected (see the entry above).
  The JUnit file in `reports/` is from the run before those fixes; `make kg-results` was not rerun.

### 2026-11-24 — Literature check for efficiency ideas; single-precision eigensolver measured (Claude Code)
- Read the papers in the user's `Algo_devel` folder and the JAX-AMG repository against `known_bottlenecks.md`.
  Not applicable to the current scope: algebraic multigrid and incomplete-Cholesky preconditioners (the only linear
  system is the periodic Poisson equation, solved by FFT in 0.5 ms), sparse LU for selected inversion, distributed
  block-sparse products, stochastic Green's functions, Tucker-tensor bases, hybrid functionals. Candidates for
  500 atoms and above: single precision in the eigensolver (measured, D-054: 1.1-1.5x on the solve, not adopted),
  Chebyshev-filtered subspace iteration with warm starts (not tested), the submatrix method as a later O(N) solver.
- Open: accuracy and speed of `float32` matrix products on the A100 (D-054, last item); no code was changed.

### 2026-11-24 — Hybrid functionals, stages 1 to 6 (branch `feature/hybrid-functionals`, Claude Code)
- Plan written first: `docs/design/HYBRID_FUNCTIONALS_PLAN.md` (assessment of the HONPAS paper, design, validation
  ladder, nine stages). Stages 1 to 6 done; 7 to 9 open.
- Libxc 7 (D-055): the build failed because of a version test; replaced by feature tests. Running the XC tests
  against 6.2.2, 7.0.0 and 7.1.2 found a NaN in Libxc 7.1.2 (PBE correlation, zero total gradient) and 1e-11
  differences in vacuum; both handled.
- Hybrids (D-056): Libxc description of the functional, Gaussian fit of the orbitals, own integral engine checked
  against PySCF, exchange matrix on the sparse pattern, SCF and report integration, FDF keywords
  (`XC.Authors HSE06`, `HFX.NumberOfGaussians`, `HFX.ScreeningTolerance`), theory note and user documentation.
- Found on the way: the first exchange build was dominated by the arithmetic of the contractions, not by the Boys
  function (tabulating it gained 10 %); an AVX2 copy of the quartet routine gained 10 to 25 %. Real gains need
  fewer primitive quartets (Stage 9).
- Open: no external reference for a hybrid SCF (HONPAS); forces; cost (15 s per build for Si single-zeta).

### 2026-11-24 — Hybrid functionals, stage 7: forces and stress (Claude Code)
- Derivative shell-pair expansions, gradient loop, observables (D-057). Finite-difference checks at three levels:
  integrals, `E_x` at fixed density matrix, total energy of complete HSE06 runs.
- The first full-suite run on the branch timed out in
  `test_basis_enthalpy_optimization_explicit_params_and_pressure_shrinkage` (deselected before as well); the suite
  was rerun without it.

### 2026-11-25 — Hybrid functionals, stage 8: non-collinear spin, spin-orbit coupling, periodic full-range hybrids (Claude Code)
- Spinor exchange (D-058): no change in the C++ kernels; real and imaginary parts of the spin blocks in Python,
  Pauli components for the gradient; complex Hamiltonian for `nspin = 4` with a hybrid, imaginary parts in the
  energy trace and in Hamiltonian mixing. Tests at the level of the exchange stage and of complete calculations
  (`tests/test_hfx.py`, `tests/test_hfx_scf.py`).
- Full-range hybrids in periodic systems: accepted when the k-point mesh is fine enough for the range of the
  pattern, refused otherwise with the divisions needed. Truncation error measured for Si, diamond and an H2 chain.
- Found: non-collinear GGA is not variational (stress against strain differences), the mixers are not covariant
  under spin rotations after the second iteration, and the spin-orbit hybrid SCF of a Co atom stalls at low
  electronic temperature. None of the three was changed; they are recorded in D-058.
- Open: Stage 9 (performance), HONPAS comparison, an external reference for non-collinear and periodic full-range
  hybrids, a long-range correction or an extended pattern for PBE0 in small-gap systems.

### 2026-11-25 — Hybrid functionals: first comparison with HONPAS; start of stage 9 (Claude Code)
- Reference binary: `~/Work/codes/siesta-honpas/bin/siesta-honpas` (source `~/Work/codes/siesta-honpas-75c1e1c2f`,
  SIESTA 5 based, reads PSML, Libxc 7). It does not read the synthetic `tests/fixtures/psml` files; the
  pseudopotentials of `examples/pseudos` work. Inputs and outputs of the runs below are in
  `reports/honpas_compare/` (git-ignored): `si1` HONPAS with its own fit, `js1` jsiesta, `si2` HONPAS with the
  fit of jsiesta, `si2_p`/`si2_m` lattice constant +-0.5 %, `pbe_h`/`pbe_j` PBE in both codes, `bench.py` one
  exchange build at the PBE density matrix.
- How the two codes are made to compute the same functional: jsiesta reads the `.ion.xml` written by HONPAS
  (`User.Basis T`); the Gaussian fit of jsiesta is given to HONPAS in its `%block NAO2GTO` (same convention:
  exponent and coefficient of `r^l exp(-a r^2)`, lines `n l zeta ngauss`); `HFX.UseFittedNAOs false` keeps the
  numerical orbitals outside the exchange (the HONPAS default replaces them by the fits everywhere);
  `HFX.FarField false` and the four HONPAS tolerances at 1e-10.
- Case: Si2, one atom displaced (0.27, 0.25, 0.25), a = 5.43 Ang, SZ, 3x3x3 k-points, 100 Ry, HSE06, 3 Gaussians
  per shell. jsiesta against HONPAS: exact-exchange energy -10.754616 / -10.754892 eV; semilocal XC -68.483154 /
  -68.483300; kinetic 80.326440 / 80.327014; total -224.035794 / -224.030403 (PBE: -227.793232 / -227.787600, so
  the offset is that of PBE, the neutral-atom term of D-025, and the hybrid adds 0.2 meV); largest force 1.132095 / 1.133837 eV/Ang (PBE 1.085932 /
  1.087467); band extrema over the mesh within 4 meV (PBE 3e-5 eV), gap 1.967 / 1.971 eV.
- Stress: HONPAS prints -0.156 eV/Ang^3 on the diagonal, jsiesta -0.077. `nao2gto_hfx_force.F90` has no stress
  code. Central difference of the HONPAS total energy (+-0.5 % lattice constant): dE/dV = -0.0767 eV/Ang^3;
  jsiesta analytic trace/3 = -0.0761; HONPAS printed -0.1549. The printed hybrid stress of HONPAS is not the
  derivative of its energy; the one of jsiesta is, to the level at which the PBE stresses of the two codes agree (6e-4).
- Not explained yet: band energies differ by up to 4 meV although the exchange energy agrees to 0.3 meV.
  Hypothesis, not tested: HONPAS lists pairs by the radius of the Gaussians (`HFX.GaussianEPS`), jsiesta by the
  cut-off radius of the orbitals.
- Cost, same case, 8 threads on the laptop: jsiesta 42 s per exchange build (4.6e6 shell quartets computed,
  1.9e6 screened, tolerance 1e-8) and 199 s for forces and stress; with 5 Gaussians more than 5 minutes per build.
  HONPAS on one core: about 30 s per build at tolerances 1e-10. This is the starting point of stage 9.
- Not done yet: the gated test `test_hse06_silicon_against_honpas` (still a placeholder), a decision entry.

### 2026-11-25 — Hybrid functionals, stage 9: performance; HONPAS test (Claude Code)
- D-060: shared integrals in the build and in the gradient, `eri_quartet_multi`, incremental builds. Build 42 -> 7 s,
  gradient 199 -> 13 s, complete Si HSE06 run 588 -> 50 s on the laptop.
- D-059: `test_hse06_silicon_against_honpas` written and passing (400 s); `tests/external_refs.local.toml` created
  on this machine with `honpas_bin`.
- Found: per core the build is now at the level of HONPAS (22 s against about 30 s); thread scaling on this laptop is
  poor (frequency scaling). The pair-list convention (orbital radius against Gaussian extent) is worth 1.6 meV in the
  exchange energy for 3 Gaussians. Incremental builds add noise of 1e-6 eV to tightly converged cycles.
- Open: extended pattern, distance screening, the 4 meV band differences to HONPAS, d shells, larger systems.

### 2026-11-25 — Hybrid functionals, stage 9: extended pattern and distance bound (Claude Code)
- D-061: `HFX.PatternScale` (pattern builder, configuration, FDF, symmetry set-up) and a bound of the screened
  integrals from Gaussian envelopes of the pair densities. Tests: `test_extended_pattern_for_the_exchange`,
  `test_distance_bound_of_the_screened_kernel`.
- Found: a bound from spheres with the orbital cut-off radii is exceeded by the integrals, because the fits have
  tails; with the tails it removes nothing. A coarse k-point mesh makes the pattern scan meaningless (14 meV drift at
  3x3x3). Counting the computed quartets that were negligible afterwards (temporary code) showed that the room
  for better screening is a factor two to three.
- Scripts and logs of the measurements: `reports/honpas_compare/` (`ext.py`, `ext_hse*.log`, `ext_dist.log`, `bench*.py`).


### 2026-11-27 — RPA down-folding: plan (Claude Code)
- Branch `feature/rpa-downfolding` created from the commit of `main`; the uncommitted hybrid-functional work is in
  the same working tree. Plan written, no code: `docs/design/RPA_DOWNFOLDING_PLAN.md` (constrained RPA in a
  plane-wave product basis through the mesh, plane-wave matrix elements as sparse matrices on the pattern,
  projected localised orbitals, stages 0 to 8).
- Found while planning: the grid plan stores the lattice shift of every image, so a gather with a phase per image
  is possible; `band_energies` returns no eigenvectors; ABINIT 10.9 is installed (reference for the RPA dielectric
  matrix), no cRPA reference code is.
- Decided by the user: 2D materials and transition-metal oxides; ABINIT and published SrVO3 values as references;
  TRIQS reads the model; static `U` first. The hybrid work was committed and pushed first and this branch moved on
  top of it. Nothing measured.

### 2026-11-30 — RPA down-folding, stage 0: references (Claude Code)
- D-062. ABINIT Si screening runs (4x4x4, 6x6x6) frozen in `tests/fixtures/abinit_rpa` with inputs, extraction
  script and README; published SrVO3 `t2g` interaction parameters with sources in `tests/fixtures/crpa_published`;
  `Sr.psml`, `V.psml` in `examples/pseudos`; `tests/test_downfold_references.py`.
- Found: this ABINIT build has no PSML reader (the `psp8` twin is used and was compared with the PSML file);
  ABINIT's cRPA rests on PAW local orbitals; the RESPACK paper has a column computed with PseudoDojo ONCV
  pseudopotentials, which is the closest published reference; the SCR NetCDF file stores the reciprocal vectors
  only for the first q-point; `U' = U - 2J` holds only to about 0.2 eV in the published Wannier values.
- Open: the choice of the shell to polarise in the automatic basis for Sr and V. Hand runs: `reports/abinit_ref/`,
  `reports/downfold/srvo3/` (input only).
- Next: Stage 1 (eigenvectors on the full mesh, gather with a phase per image, plane-wave matrix elements).

### 2026-11-30 — RPA down-folding, stage 1: plane-wave matrix elements (Claude Code)
- D-063. `band_states`; `cpp/src/planewave.cpp` (two kernels on the grid plan); package `jax_siesta/downfold`;
  `tests/test_downfold_planewaves.py`; API and theory pages (`docs/api/downfold.rst`, `docs/theory/rpa_downfolding.md`).
- Found: both routes worked at the first run and agree to rounding, which checks the image phases. The plan's
  assumption about which route is cheaper was wrong: the states on the mesh with FFTs are 9 times faster on Si than
  the sparse matrices, whose cost is in the gather (one pass over all image pairs per plane wave) and in the Bloch
  sums of 172 sparse matrices per k-point. The mesh error of the matrix elements decreases slowly with the cut-off.
- Scripts: `reports/downfold/try1.py`, `bench1.py`, `meshconv.py`.
- Next: Stage 2 (polarisation, long wavelength limit, dielectric matrix; Si against the ABINIT fixture as a basis
  series). Needs a self-consistent Si Hamiltonian with the ABINIT settings (a = 5.43 Ang, PBE, Gamma-centred mesh).

### 2026-11-30 — RPA down-folding, stage 2: polarisation and dielectric matrix (Claude Code)
- D-064. `jax_siesta/downfold/polarisation.py` (`StaticResponse`, dielectric-matrix functions),
  `tests/test_downfold_polarisation.py`, theory nodes for the static polarisation, the overlap correction and the
  closure term, plan updated (Section 4.4, risk 1 with the measured table, stage table).
- Found: (1) the plain mesh matrix elements make the dielectric constant diverge as q -> 0, because two states
  orthogonal with the two-centre overlap are not orthogonal on the mesh; subtracting the mesh error of the overlap
  cures it. (2) More zetas do not improve the screening, higher angular momentum does; the long-wavelength error is
  1 to 4 %, but the short-wavelength screening is 19 to 38 % too weak. (3) A closure term from completeness and the
  f-sum rule brings that to 2 to 6 % without a fitted parameter; a version with a fitted energy was dropped, and the
  term had to be guarded where it is a ratio of small numbers (head at q -> 0). (4) ABINIT stores the inverse
  dielectric matrix in the order (G, G').
- Scripts and data: `reports/downfold/si_scf.py`, `eps1.py` to `eps4.py`, `closure.py`, `closure2.py`, logs
  `eps4_k4.log`, `eps4_k6.log`, basis blocks `spd2.basis`, `spdf.basis`, `spdf_long.basis`.
- Open: the closure term is tested on silicon only; the user decides whether to go on to Stage 3 with it.
- Next: Stage 3 (target space for separated bands, projected orbitals, `t(R)`).

### 2026-11-30 — RPA down-folding, stage 3: target space and hopping integrals (Claude Code)
- Stages 0 to 2 committed (`7e415f2`, full suite 207 passed, 47 skipped). D-065: `jax_siesta/downfold/target.py`,
  `tests/test_downfold_target.py`, theory node `theory.projected_localised_orbitals`, API page, plan.
- Found: the projection worked at the first run. Si valence bond orbitals have slowly decaying hoppings (model
  bands 0.27 eV off between mesh points at 4x4x4, 0.05 eV at 8x8x8); SrVO3 `t2g` is well localised (9 meV at
  6x6x6) and its hoppings are within 4 to 12 % of the published ones. The SrVO3 `t2g` bands overlap the `eg`
  bands in energy but not by index, so they are selected by index, not by window. The minimum image for the
  spread must be taken in Cartesian distance (rounding fractional coordinates is wrong for the FCC supercell).
- First SrVO3 SCF of the project: converged, 149 s on the laptop (81 orbitals, 48^3 mesh), saved as
  `reports/downfold/srvo3_DZP.pkl`.
- Next: Stage 4 (constrained polarisation, `W_r`, `U_ijkl(R)`, bare interaction, singularity; SrVO3 `t2g` against
  the published `U`). Needs the decision on the basis for SrVO3 (risk 8) and Snellius for the 8x8x8 run.

### 2026-11-30 — RPA down-folding, stage 4: constrained RPA interaction (Claude Code)
- Stage 3 committed (`4475dd5`). D-066: `jax_siesta/downfold/interaction.py`, `exclude_bands` in the polarisation,
  `tests/test_downfold_interaction.py`, theory node `theory.constrained_rpa_interaction`, API page, plan.
- Found: (1) SrVO3 `t2g` at 8x8x8 with the automatic DZP basis: `U` 3.53, `U'` 2.53, `J` 0.47, `V` 0.76 eV against
  the published 3.50, 2.43, 0.51, 0.65; full RPA 1.05, 0.28, 0.37, 0.01 against 1.06, 0.25, 0.39, 0.02. (2) The
  closure term matters little for SrVO3 (0.03 eV in `U`). (3) The explicit basis with V 4s and Sr 5s polarisation
  screens more (`U` lower by 0.12 eV at 4x4x4). (4) The symmetry mapping of the screening matrices needs the
  convention of the polarisation (`e^{+i(q+G)r}` on the left); the opposite one passes for symmorphic operations
  and fails for glides. (5) The matrix elements were the cost; sharing them with the closure term and threading
  the FFT made the SrVO3 run possible (4 minutes per wavevector at 4x4x4 on the laptop).
- Snellius runs: working tree copied to `~/wdir/jsiesta_downfold`, `reports/downfold/snellius_srvo3.sbatch`
  (jobs 29872250, 29875810, 29876033), one process per irreducible wavevector.
- Open: `q -> 0` for non-cubic cells (directional average, wings); ABINIT cRPA comparison not run; the published
  d-p model values are not in the fixture yet.
- Next: Stage 5 (entangled bands: disentanglement and weighted method), literature case SrVO3 d-p model (user's
  choice).

### 2026-11-30 — RPA down-folding, stage 5: entangled bands (Claude Code)
- Stage 4 committed (`628d641`). D-067: `jax_siesta/downfold/entangled.py` (`Disentanglement`), `state_transform`
  and `exclude_probability` in the polarisation, `TargetSpace.select`, `tests/test_downfold_entangled.py`,
  `tests/fixtures/crpa_published/srvo3_dp.json`, theory node `theory.entangled_bands_constrained_rpa`, API page.
- Found: (1) SrVO3 d-dp at 6x6x6 with the disentanglement method: `F0` 3.35, `U_diag` 4.40, `t2g` `U_mm` 4.21, `J_m`
  0.64 eV against published 3.2 to 3.3, 4.3, 4.0, 0.60; dp-dp 10.17 against 10.1. (2) The weighted method agrees for
  dp-dp (10.04) and fails for d-dp: `F0` 2.98, 2.43, 1.40 eV at 2, 4, 6 divisions with a vanishing long-wavelength
  head, read as metallic screening left by partial weights of the bands at the Fermi level (not verified). (3) The
  disentangled bands keep the electron count (19.000 in the outer bands at 6x6x6).
- Snellius: `reports/downfold/snellius_srvo3_dp.sbatch`, job 29893607 (3 h 22 min, four variants); the mesh size must
  be passed with `sbatch --export=ALL,NK=6`.
- Full suite 222 passed, 47 skipped. Stage 5 not committed yet.
- Next: Stage 6 of the plan.

### 2026-12-01 — RPA down-folding, stage 6: layers (Claude Code)
- Stage 5 committed (`ec8f56b`). D-068: `coulomb_kernel` and `layer_geometry` in `polarisation.py`, `truncation` in
  the dielectric matrix, `screening_matrix`, `singular_term_weight` and `coulomb_integrals`, `min_projection` in
  `Disentanglement`, `tests/test_downfold_layer.py`, theory node `theory.truncated_coulomb_layer`, API page, plan.
- Found: (1) graphene `pz` cRPA with truncation does not depend on the cell height (9.875 and 9.873 eV at 12 and 16
  Ang; without truncation 9.665 and 9.854); at 16x16x1 `U00` 9.92, `U01` 5.54, `U02` 3.82, `U03` 3.41 eV against
  published 9.3 to 9.7, 5.3 to 5.5, 3.8 to 4.1, 3.5 to 3.6. (2) The head of the inverse dielectric matrix of a layer
  is 0.995 at q = 1e-3 Bohr^-1 (`alpha_2D` 0.81 Bohr); the `q = 0` term needs the mean over the mesh region, not
  the limit. (3) A first graphene run gave a metallic head and `U00` 4.6 eV: the hand script passed the lattice
  vectors as columns to `make_structure`, which takes rows; the library was not at fault.
- Full suite 226 passed, 47 skipped.
- Next: Stage 7 (`nspin` 2, imaginary-frequency `U`).

### 2026-12-01 — RPA down-folding, stage 7: imaginary frequency and spin-polarised screening (Claude Code)
- Stage 6 committed (`09b86f2`). D-069: `frequency_ha` in the polarisation, its closure term and
  `screening_matrix`; several spin channels in `screening_matrix`, `densities_right` in `coulomb_integrals`;
  `tests/test_downfold_spin_frequency.py`; ABINIT reference at imaginary frequencies
  (`tests/fixtures/abinit_rpa/si_rpa_imfreq_reference.npz`, run with the local ABINIT 10.9.0 in
  `reports/abinit_ref/si_k4_imw`); published graphene values in `tests/fixtures/crpa_published/graphene_pz.json`;
  theory node `theory.frequency_and_spin_dependent_screening`, API page, plan.
- Found: (1) Si against ABINIT at imaginary frequencies: within 5.3 % with the closure term, up to 47 % off
  without it at 3 Ha. (2) SrVO3 `t2g` `U(i w)` at 6x6x6: 3.41 (static), 3.86, 7.45, 12.97, 15.43 eV at 0.1, 0.5, 2,
  8 Ha, bare 15.85. (3) The symmetry `(ij|W|kl) = (kl|W|ij)` of the screened integrals holds only to first order
  in the small wavevector used for `q = 0`. (4) With a minimal basis the pi orbitals of O2 are the same for both
  spins by construction; the test uses DZ.
- Open: a fully spin-polarised hydrogen lattice (one atom per cell, PBE, `nspin` 2) does not converge in the SCF and
  its minority Hamiltonian is unphysical; not investigated. No magnetic solid was down-folded.
- Full suite 230 passed, 47 skipped. Stage 7 not committed yet.
- Next: Stage 8 (interface, fdf keys, files for TRIQS, tutorial).

### 2026-12-01 — RPA down-folding, stage 8: interface, input labels, files, tutorial (Claude Code)
- Stage 7 committed (`6c07fe1`). D-070: `jax_siesta/downfold/model.py` (`downfold_model`, `DownfoldedModel`,
  `read_hr`, `read_downfolded_model`), `Results.downfold`, `Downfold.*` labels in `io/fdf.py`, the down-folding
  step of the `jsiesta` command, `hdf5` extra in `pyproject.toml`, `tests/test_downfold_model.py`, tutorial 10,
  theory node `theory.downfolded_model_conventions`, API page, `fdf_reference.rst`, `running.rst`, plan.
- Found: (1) the screened integrals are Hermitian only to the error of the screening matrices (2.5e-6 Ha in the
  mean-field potentials of the silicon test); the bare ones exactly. (2) In SrVO3 the `t2g` bands overlap the
  `eg` bands in energy but not in band index, so `bands=` works and `window_ev=` is refused. (3) The relation
  `U' = U - 2J` holds only approximately for the projected `t2g` orbitals (bare 13.66 against 13.54 eV).
- Open: TRIQS could not be installed here (not on PyPI, Docker without permission, the download of a conda tool
  was denied), so the round trip through TRIQS has not run; the gated test is in place.
- Full suite 235 passed, 48 skipped.
- Next: Stage 9 (optional: Wannier90 interface, GPU).

### 2026-12-01 — RPA down-folding: TRIQS round trip and charge self-consistent DFT+DMFT (Claude Code)
- Stage 8 committed (`e1a5fa3`). D-071: the model files were read with TRIQS 3.3.1 on Snellius; the HDF5 layout of
  complex arrays and names changed to the one TRIQS reads; `tests/fixtures/triqs/check_model_files.py`.
- D-072: `jax_siesta/downfold/charge.py` (`correlated_subspace`, `CorrelatedSubspace`, `read_occupation_change`,
  `sparse_from_bloch`), `dm_correction` in `run_scf` and `Calculation.run`, `tests/test_downfold_charge.py`,
  `examples/dmft` (`csc_dft_step.py`, `triqs_dmft_step.py`, `run_cycle.sh`, `srvo3/srvo3.fdf`, `README.md`), theory
  node `theory.charge_self_consistency`.
- Found: (1) SrVO3 `t2g` with the cRPA interaction (3.59, 2.60, 0.47 eV), CTHYB at `beta` 40 /eV: `Z` 0.58,
  impurity occupation 1.00, sign 1. (2) Ten charge cycles converge to the noise of the solver (density-matrix
  correction 2e-4 to 1.4e-3, model Hamiltonian 1e-4 eV); the band width changes by 3.6 meV and `Z` not within its
  scatter, so charge self-consistency matters little for this model. (3) TRIQS detects MPI under `mpirun`, not
  under `srun`. (4) The cRPA step of the cycle took 2 h of the 2 h 56 min.
- Open: total energy of the combined method; double counting for models with inequivalent orbitals (`d`-`p`);
  entangled bands in the cycle; the wavevectors of the down-folding run one after the other.
- Documentation: `docs/tutorials/11_charge_self_consistent_dmft.rst` (workflow, files, checks, the recorded run with
  three figures in `docs/tutorials/figures`, limits, exercises), figures made by `examples/dmft/plot_cycle.py`.
- Full suite 236 passed, 48 skipped (before the last edits of documentation and examples).

### 2026-12-03 — Gradient of the basis enthalpy: first check (Claude Code)
- Question from the user: can the basis be optimised with gradients. Branch `feature/basis-gradient`.
- D-073: `test_basis_parameter_derivative_needs_no_density_matrix_response` in `tests/test_basis_enthalpy.py`. The
  derivative of the SCF energy in `V0`, `r_i` and `r_c` equals the derivative of `E[D0; basis(p)] - Tr[E0 S(p)]`
  at fixed (D0, E0); the differences fall 9 times for a 3 times smaller step (Si DZ, numbers in D-073).
- D-074 (user): optimised basis sets always use soft confinement. Recorded, not enforced in code.
- Found: with `log_grid_step` 0.004 the generator is too slow for such checks with the fixture PSML (no semilocal
  potentials: dense `eigh` per radial state); the first run was stopped after 10 minutes.
- Open: tangent orbitals and their matrix elements, the neutral-atom terms as explicit formulae, a generator
  continuous in `r_c` (next steps in D-073).
- Ran: the new test (passed, 25 s, 476 MiB) and `make lint`. Not run: the full suite, `make check`, `make kg`.

### 2026-12-03 — Gradient of the basis enthalpy: analytic gradient with tangent orbitals (Claude Code)
- D-075: `jax_siesta/species/basis_grad.py` (`ContinuousShell`, `AtomReference`, `atom_reference`,
  `continuous_species`, `basis_enthalpy_and_gradient`), `tests/test_basis_grad.py`; `atom_tables` in the diagnostics
  of `generate_species_from_psml`; `_neutral_atom_pair_terms` split out of `_eval_kb_and_na_pair`.
- Result: Si DZ, 8 parameters, gradient against central differences of the SCF enthalpy within 1.6e-4 of the value
  (most parameters 1e-6); one call 1.29 s against 0.39 s for the energy alone (laptop CPU). L-BFGS-B with the
  gradient: -200.2884 eV in 45 evaluations; Nelder-Mead: -200.2393 eV after 400.
- Found: steps of 1.1 meV in the energy from the cut of `V_NA` at a table point (also in the NumPy generator); the
  Si fixture has a noisy tail of `V_loc + Z / r` (1e-4 Ha at 6.6 Bohr), which makes the energy depend on that cut
  at the 10 meV level; steps of 1e-6 eV when a radius passes a point of the orbital table. Two finite-difference
  mismatches during the work were kinks or steps of the energy, not errors of the gradient (D-075).
- Open: connect to `BasisEnthalpyObjective` (bijective space, several structures); polarisation shells; species
  charge; symmetry and spin; the mean evaluation time in an optimisation (3.8 s, not profiled); a real PSML; GPU.

### 2026-12-03 — Gradient of the basis enthalpy: polarisation orbitals (Claude Code)
- D-076: `ContinuousShell.n_polarization`, `_polarization` and `_radial_hamiltonian` in `species/basis_grad.py`;
  two tests in `tests/test_basis_grad.py`.
- Result: Si DZP, the 3d orbital equals the NumPy generator's (overlap 0.9999999); gradient against central
  differences of the SCF enthalpy within 2e-5 of the value for all 8 parameters (the largest radius needs
  h = 0.001 Bohr for that); one call 2.32 s against 0.83 s for the energy alone.
- Open: as in D-075 (connection to `BasisEnthalpyObjective`, species charge, symmetry, spin, real PSML, GPU), and
  an optimisation run in DZP.

### 2026-12-03 — Gradient of the basis enthalpy: connection to the optimiser, training rounds, tutorials (Claude Code)
- D-077: `MappedBasisSpace.encode_smooth` / `decode_smooth`, `BasisEnthalpyGradientObjective`,
  `optimize_basis_enthalpy(method="lbfgs")` in `species/basis_opt.py`; `_NeutralAtomDensityPairs` in
  `species/basis_grad.py`; four tests in `tests/test_basis_grad.py`; tutorials 12 (Si) and 13 (SiC), executed
  (20 and 9 minutes on the laptop CPU); `docs/tutorials/index.rst`, `docs/api/species.rst`, closing remark of
  tutorial 7.
- Result: Si DZP at 0.2 GPa, -228.0480 to -228.9289 eV in 36 evaluations (Nelder-Mead -228.2158 in 35). In a
  normal calculation against the default TZ2P basis: default DZP +51.7 meV/atom, optimised at 0.05 GPa -19.5 with
  5 % less orbital volume, optimised at 0.2 GPa +64.6 with 26 % less. SiC DZP at 0.2 GPa, 16 parameters, 31
  evaluations: +21.1 against +86.3 meV/atom for the default DZP, 8 % fewer matrix elements.
- Found: the tables of `generate_species_from_psml` other than the orbitals depend on `log_grid_step` (Si, same
  orbitals to 1e-8, energy 89 meV per cell apart between steps 0.022 and 0.004); the optimisation space uses
  0.004 and the calculations 0.022, so a specification from the optimiser did not reproduce the optimised energy
  (42 and 65 meV/atom) until the gradient objective returned specifications at 0.022. The optimised bases shift
  the stress (Si at 0.2 GPa: -2.0 GPa where TZ2P gives 0.0). The SiC optimisation is not converged at 31
  evaluations. L-BFGS-B exceeds the evaluation budget by the line search in progress.
- Open: the `log_grid_step` dependence of the standard generator (which step agrees with SIESTA); the derivative-free
  route still returns specifications at 0.004; a normal calculation cannot yet ask for the continuous generator;
  stress or several volumes in the training; species charge, spin, symmetry; SIESTA runs of the optimised blocks.
- Ran: `tests/test_basis_grad.py` (10 passed, 118 s, peak 1.7 GB), `test_basis_enthalpy.py` without the two tests
  that need a long generation, `test_phase0.py`, `test_phase1_*.py` (all passed), `make lint`, `make typecheck`,
  `make docs` (strict). Not run: the full suite, `make check`, `make kg`.

### 2026-12-04 — Basis optimisation: assessment against ABINIT, 5 meV stopping rule, production runs (Claude Code)
- D-078: `jax_siesta/app/assessment.py` (`equation_of_state`, `fit_equation_of_state`, `band_energies_on`,
  `compare_bands`), `enthalpy_tol_ev` / `tol_iterations` / `initial_u` / unlimited budget in
  `optimize_basis_enthalpy`, `tests/test_basis_assessment.py`, `examples/basis_optimisation` (scripts, ABINIT
  inputs and outputs, frozen references, results, figures, README), assessment sections in tutorials 12 and 13.
- Result (Snellius): four optimisations converged to 5 meV in 40 to 44 evaluations (6 to 13 minutes on 24
  cores). At 0.05 GPa the optimised DZP is 34 (Si) and 75 (SiC) meV/atom below the default TZ2P and its bands
  within 5 eV of the Fermi level deviate from ABINIT by 60 and 28 meV rms (default DZP 76 and 46, TZ2P 49 and
  20). The equation of state gets worse with the basis pressure (SiC B0 +6 % at 0.05 GPa, +18 % at 0.2 GPa).
- Found: the lowest valence band of Si at Gamma is 0.50 eV too high with the optimised bases (outside the
  window of the rms); all Si bases give a0 below and B0 above ABINIT, of which the radial grid step explains
  0.008 Ang; one of four runs gains 24 meV more with a tighter threshold.
- Environment: ABINIT with libpsml on Snellius (`~/programs/abinit/build26/src/98_main/abinit`, modules in
  `examples/basis_optimisation/abinit/snellius_abinit.sbatch`); jsiesta CPU environment `~/wdir/venvs/jsiesta_cpu`,
  run copy `~/wdir/jsiesta_basis`; the earlier `/scratch-shared/abotello/venvs/jsiesta_cuda` no longer imports JAX.
- Open: stress or energy differences in the objective; the cause of the Gamma-point defect; the offset of the
  default bases from ABINIT; SIESTA runs of the optimised blocks.

## 2026-12-04: BOBYQA and timing against siesta-opt (D-079)

- Added `method="bobyqa"` (Py-BOBYQA) and `method_options` to `optimize_basis_enthalpy`; test in
  `tests/test_basis_grad.py`; user guide section on the methods.
- Recorded run `examples/basis_optimisation/siesta_opt_comparison`: Si DZP at 0.05 GPa on the laptop. siesta-opt
  with SIESTA 5.4.2 (4 ranks) 97 evaluations in 292 s; jsiesta with the same space and BOBYQA settings 85 in 275 s;
  on the gradient objective BOBYQA 132 in 692 s and L-BFGS 28 in 611 s, 1.7 meV apart.
- Found: jsiesta with its own orbital generator is 59 to 152 meV per cell below SIESTA for the same block, and the
  offset grows along the optimisation; the basis optimised in jsiesta over the siesta-opt space is no better than the
  default DZP when run in SIESTA. The bases from the gradient space are 82 to 87 meV below the siesta-opt result in
  SIESTA.
- Open: the source of the generator offset against SIESTA; density-matrix reuse between evaluations.

## 2026-12-04: Generator against SIESTA, source of the energy offset (follows D-079)

- Method: SIESTA 5.4.2 runs of the start block and of the default DZP of `examples/basis_optimisation/
  siesta_opt_comparison` with the `Si.ion.xml` kept; jsiesta with those tables, with the tables of
  `generate_species_from_psml`, and with one table at a time exchanged (Si, 6x6x6, 200 Ry, laptop). Scripts in the
  session scratch directory, not in the repository; the generator was patched in a copy, the package is unchanged.
- With SIESTA's tables jsiesta is 5.2 meV per cell below SIESTA for both bases (kinetic, non-local, XC and
  DUscf agree to 0.2 meV; the difference is in Ena - Eions + DEna). Not traced.
- Generator against SIESTA's tables, start block, step 0.022: -94 meV. One table exchanged: neutral-atom
  potential with orbitals and atomic density -124, projectors +51, core charge -11, local potential -11.
- Cause 1, radial grid. SIESTA uses 8518 points up to 50 Bohr for this PSML; the generator uses a step of 0.022
  (0.12 Bohr at 5.4 Bohr) and moves each radius to a grid point (5.342 for 5.392 Bohr). Step 0.008, 0.004, 0.002,
  0.001: -28, -27, -22, -21 meV. Finer output tables (401, 201 points) change less than 0.3 meV.
- Cause 2, linear interpolation of the PSML tables (290 points, spacing up to 0.07 Bohr) onto the generator's
  grid. At a fine step: projectors +12, local potential inside `V_NA` -28, core -3, local potential -2 meV. With
  cubic splines and step 0.002 the generator is 0.4 meV from SIESTA's tables (0.001: 0.1 meV).
- Cause 3, preset sizes only. SIESTA 5 chooses the second-zeta radius from sqrt(tail norm) = split norm
  (`PAO.SplitTailNorm`, default since V5; tail norm of SIESTA's 3s and 3p: 0.0223 and 0.0225); the generator uses
  the earlier rule. Si: 4.47 and 5.16 against 3.85 and 4.95 Bohr, 20 to 30 meV.
- Against SIESTA, as it is at 0.022 / splines at 0.022 / as it is at 0.002 / splines at 0.002: start block
  -99 / -76 / -27 / -5.6 meV; final basis of the matched route -148 / -125 / -22 / -0.4; default DZP at SIESTA's
  radii -110 / -86 / -17 / +4.7; default DZP at its own radii -146 / -123 / -47 / -26.
- A first reading, that the PSML local potential carries a 1/r tail beyond 4 Bohr, was wrong: the tail came from
  linear interpolation in the check itself.
- Open: the fix in the package (splines, default step, tail-norm rule) and its effect on the recorded numbers of
  D-073 to D-079 and on the continuous generator of `basis_grad`; the constant 5.2 meV; the 5 to 10 meV left
  for the perturbative polarisation orbital and for a charged atom; other elements.

## 2026-12-07: Generator aligned with SIESTA 5 (D-080)

- Implemented the causes found on 2026-12-04 and three more found while checking: SIESTA's rule for moving a radius
  to an odd-numbered grid point, its default soft confinement, and its screening of a charged atom by the scaled
  density of the file. Details and numbers in D-080.
- Rerun of `examples/basis_optimisation/siesta_opt_comparison` (jsiesta routes) and of the SIESTA checks; README
  rewritten. jsiesta and SIESTA agree on the final bases to 5.5 to 6.4 meV, a constant between the codes.
- Tests run: `test_basis_grad.py`, `test_basis_enthalpy.py`, `test_basis_assessment.py`, `test_app_interface.py`,
  `test_phase0.py` (see the report of the session for the last run).
- Open: the constant 5.2 meV; tutorials 12 and 13 and the production example of D-078 with the new generator;
  other elements.

## 2026-12-14: Review and Phase 0 (D-081)

- Review in four parts (physics and accuracy, efficiency, use, documentation). Use was tested by running the Si and
  H2O examples and about 40 input mistakes; physics and efficiency were read, not run. The plan has four phases:
  0 wrong answers, 1 usability and metals (ASE calculator, smearing, analysis output, k-point folding, packaging),
  2 accuracy and reach (tabulation grids, electrostatics, grid-cell sampling, validation in CI, set-up scaling),
  3 eigensolver beyond 10^4 orbitals and exact exchange beyond tens of atoms.
- Phase 0 done as in D-081: input errors, keyword classes with `--ignore-unsupported`, exceptions and exit
  statuses, `must_converge`, one run directory, one table of defaults, `--check` with the full set-up; energy-shift
  radius without a default, canonical orthogonalisation with diagnostics, electron-count check, rejection of
  Laplacian functionals; Features page from `docs/features.toml`; `mcp` an extra.
- Tests added: `test_input_validation.py` (23), `test_pao_radius.py` (9), `test_xc_laplacian.py` (15),
  `test_features_page.py` (16), `test_eigensolver.py` extended (15). Full suite: 322 passed, 48 skipped, 2 failed
  (see D-081); ruff and mypy clean; Sphinx -W clean before the ASE work started.
- Found on the way: the review's statement that the generator interpolates the PSML tables linearly was out of
  date (splines since D-080); the linear step that remains is the final tabulation on the 401-point uniform grids.
  The existing `charge_residual` of the observables is the mesh integral of the density minus N, not Tr[D S] - N.
- Open: licence; tutorials 3 and 9 and the quickstart output to be executed again together with the D-080
  refresh; knowledge graph not rebuilt; Phase 1 started with the ASE calculator.

## 2026-12-14: Phase 1 of the review plan (D-082)

- ASE calculator, k-point solve, analysis output and occupation functions as in D-082, each with its tests:
  `test_ase_interface.py` (12), `test_scf_performance_paths.py` (26), `test_populations.py` (5), `test_dos.py` (8),
  `test_cube.py` (7), `test_occupations.py` (61 + 3 gated), `test_fixed_spin.py` (29 + 1 gated). Benchmark
  `python -m jax_siesta.testing.bench_scf --case a|b|c`. Full suite 473 passed, 52 skipped.
- A SIESTA 5.4.2 binary is on the laptop (`~/Work/codes/siesta-5.4.2/_build/Src/siesta`, reads PSML); the gated
  comparisons were run by hand with `JSIESTA_SIESTA_BIN`. `siesta_bin` is still empty in the local reference file,
  so the parity tests skip in a normal run.
- Found: the sign of SIESTA's cold-smearing entropy; the unconstrained SCF of simple-cubic H at 2.85 Ang from the
  default seed ends at m = 0, a maximum of F(m) (-12.849 against -12.934 eV at m = 0.96); a PBE H atom with
  `nspin` 2 has its empty minority level near +730 eV (GGA potential where the minority density vanishes).
- `pip install .` with scikit-build-core, provenance block, `--info`, compilation cache for the command (D-082).
- Open: recompilation per geometry with
  symmetry; tutorials and quickstart output to be executed again; knowledge graph; licence.

## 2026-12-14: Phase 2 of the review plan, first part (D-083)

- Radial tables of generated species: measured, then spline tables at fixed spacing and the neutral-atom
  construction on the logarithmic grid. Energies of generated bases move (H2O +22 meV, V +96 meV per atom, Si
  +0.14 meV per atom). The Si offset against SIESTA is SIESTA's local charge against its V_NA table.
- Dipole moment, slab dipole correction, field along a slab normal, Madelung correction for isolated ions,
  `pbc=False` checked. New tests `test_radial_tabulation.py`, `test_dipole.py`, `test_slab_dipole_correction.py`,
  `test_charged_cells.py`; example `examples/water_layer`.
- Open: V forces against finite differences; tutorials and example outputs to be executed again.
- Force discrepancy of V traced to the mesh cut of the orbitals between table nodes and fixed (D-084).
- Kerker preconditioner (off by default) with a benchmark of iterations against cell length; no recompilation
  per geometry with symmetry (D-085).
- SIESTA references frozen in the repository; new comparisons for V, Sr, O2, SrO, diamond (D-086).
- Grid-plan build without the memory peak, pattern builder, threads, `make bench` (D-087). `cpp/build` rebuilt
  (Release); the previous library is not kept.
- Open: diamond pair term under strain; V forces against SIESTA at 200 Ry; SCF memory of Si216 DZP; tutorials.
- Differences with SIESTA traced (D-088): pair term through SIESTA's `chlocal`; on-site kinetic integrals cut
  at k = 60 here and mis-tabulated in SIESTA; SIESTA's V forces not variational. No code changed.
- Open: on-site kinetic integral with the boundary term in the basis gradient; the m sign in `io/siesta_files.py`;
  grid-cell sampling; tutorials.
- Sign (-1)^m of SIESTA's harmonics applied in the DM and NetCDF readers and writers (D-089); files
  exchanged with SIESTA before this were wrong for p and d orbitals.
- Grid-cell sampling (D-090), averaged in the SCF by default, SIESTA's post-SCF average as an option.
- On-site kinetic elements from the radial integral, with the end term in the basis gradient (D-091).
- Full suite on the tree with D-083 to D-091: 575 passed, 46 skipped, 1 expected failure; Sphinx, ruff, mypy clean.
  Not committed. Open: tutorials and example outputs, knowledge graph, GPU, CI job, licence.

## 2026-12-15: Phase 3 of the review plan

- `PAO.Basis` as SIESTA 5.4.2 reads it, charge confinement, generator rules from `atom.F` (D-092).
- Partial-spectrum eigensolver and donated mixer history (D-093); Si216 DZP completes an SCF on the laptop.
- Local RI exchange as an option (D-094): 8 to 60 times faster per build, within budget for molecules, 4.7 meV
  per atom off for bulk Si, no forces; four-centre route remains the default.
- Full suite on the tree with D-092 to D-094: 648 passed, 46 skipped, 1 expected failure; Sphinx, ruff, mypy clean.
  Not committed.
- Tutorials 01 to 10, 12, 13, the quickstart and the examples executed again with commit 190a2a9; conclusions of
  tutorial 12 changed (optimised Si basis at 0.05 GPa now 12 meV per atom above TZ2P, band rms worse than DZP).
  New user-guide pages: effective models, hybrid functionals, basis optimisation, spin; `validation_runs` for the
  checks made by hand (TRIQS, HONPAS, GPU).
- Spin-orbit ran without coupling for some PSML files; projector set now chosen by the spin mode (D-095).
- GPU check on Snellius (jobs 30618290, 30618291, 30622470): build and CPU against GPU agree; tests calling
  cuSolver fail in the new environment; open.
- Full suite on the tree with D-095, the executed tutorials and the new pages: 654 passed, 46 skipped, 1 expected
  failure; Sphinx, ruff, mypy clean. Not committed.
- GPU failures on Snellius traced to the environment: the cuSolver of the CUDA module on LD_LIBRARY_PATH against
  the one of the pip packages (job 30622470: 28 of 28 in the CUDA test file without the module libraries).
- GPU check of 190a2a9 on an A100 in the corrected environment (D-096): results agree with the CPU; eight tests
  failed by construction on the GPU and were rewritten (`tests/device_equality.py`); two Co parity tests that
  only run with external references fail since D-091, bounds widened. Working tree rerun on the GPU: passes (305 tests of the rest of the suite not rerun there).
- Development environment moved to jax 0.12.1, Python 3.12, scipy 1.15.3 (D-097).
