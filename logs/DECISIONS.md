# Architectural & Physical Decisions Log

## D-001: PSML-Only Pseudopotential Support (2026-11-18)
- **Decision:** Exclusively parse and support the standardized norm-conserving `.psml` v1.1 XML format (semilocal channels, KB projectors, scalar-relativistic and $j$-dependent SOC channels, NLCC pseudo-core charge, valence configuration) alongside `.ion` reference basis tables. Drop legacy `.psf` support completely.
- **Rationale:** Avoids maintaining unstandardized radial-grid conventions while preserving exact norm-conserving SIESTA parity (`IMPLEMENTATION_PLAN.md` §1.1).

## D-002: Drop `libgridxc`; Use Direct C++ XC FFI + JAX FFTs + DFT-D3 / rVV10 (2026-11-18)
- **Decision:** Replace `libgridxc` with `jax.numpy.fft` for $\nabla\rho$, Poisson electrostatics, GGA stress, and Sabatini rVV10, paired with a C++ XLA FFI kernel (`xc_eval`) supporting compile-time `libxc` linkage (`JSIESTA_HAS_LIBXC`) and exact built-in analytical C++ LDA/PBE/PBEsol evaluation when `libxc` is absent.
- **Rationale:** Keeps grid arrays resident on-device with zero host round-trips and eliminates Fortran MPI grid-decomposition boilerplate (`IMPLEMENTATION_PLAN.md` §1.2).

## D-003: Purely Functional PyTrees & Protocol Extension Seams (2026-11-18)
- **Decision:** All simulation state is carried in frozen dataclasses registered with `jax.tree_util` (`Structure`, `SpeciesData`, `BasisData`, `SparsePattern`, `KPointMesh`, `SCFConfig`, `SCFState`, `Observables`) with zero hidden globals, and every subsystem is behind a `typing.Protocol`.
- **Rationale:** Enables `jax.jit`/`vmap`/`grad` transformations and modular extensibility (DFT+U, hybrids, BdG) (`IMPLEMENTATION_PLAN.md` §1.4).

## D-004: Native `spglib` Symmetry & Commensurate Mesh Invariants (2026-11-18)
- **Decision:** Use `spglib` for spatial and Shubnikov Type I–IV magnetic space groups, 16-point Fibonacci Wigner-$D$ rotation matrices, symmetry-closed CSR/COO sparsity, precompiled sparse `segment_sum` projection $\mathcal{P}_{\text{sym}}$, and symmetry-commensurate `(N1, N2, N3)` grid sizing.
- **Rationale:** Eliminates runtime binary search misses and eggbox symmetry-breaking noise (`IMPLEMENTATION_PLAN.md` §3).

## D-005: `scf_params` Adaptive Controller & Post-SCF `DM_out` Contract (2026-11-18)
- **Decision:** Embed conditioning descriptors, Tikhonov–Pulay / ADIIS / Broyden mixers, decoupled charge/spin preconditioning, deterministic $1\times 1$ Gram SVD, closed-loop trust-region adaptive controller, and mandatory post-SCF `DM_out` energy recomputation (`final_post_scf_free_e` distinct from `last_scf_free_e`).
- **Rationale:** Guarantees $\le 0.2\text{ meV/cell}$ endpoint reproducibility across mixers and eliminates premature or oscillating SCF stalls (`IMPLEMENTATION_PLAN.md` §4).

## D-006: Zero-Warning Sphinx + Doxygen Auto-Docs & Progressive Knowledge Graph (2026-11-18)
- **Decision:** Configure `doxygen` XML generation for `cpp/` and `sphinx-build -W` for Python/theory/architecture docs (converting Markdown/Mermaid/Doxygen XML cleanly using Sphinx built-ins when optional third-party extensions like `myst_parser`/`breathe` are absent), and index AST + Doxygen + theory + validation + decision nodes atomically into `kg/current/docs_kg.db`.
- **Rationale:** Ensures documentation builds cleanly in offline environments while remaining compatible with full `myst_parser`/`breathe` setups (`IMPLEMENTATION_PLAN.md` §5.3–5.4).

## D-007: Cached Geometry-Invariant Grid Plans & Fixed-Shape JIT Mixing (2026-11-18)
- **Decision:** Cache geometry- and sparsity-invariant orbital-grid caches and dense atom-pair blocks (`GridKernelPlan`, verified by hash + exact byte compare) inside `cpp/src/grid_ffi.cpp`, and execute SCF mixing via fixed-shape padded `@jax.jit` kernels (`_mixer_step_jit`) without host transfers inside Krylov iterations.
- **Rationale:** Eliminates redundant per-SCF cubic-spline evaluations, open-addressing hash probes, and Python-side JAX kernel dispatches while preserving exact numerical identity and bitwise invariance under atomic perturbations (`IMPLEMENTATION_PLAN.md` §6 Phase 3).

## D-008: Dual-Target CPU/CUDA XLA FFI Registration & Stream-Ordered Device Kernels (2026-11-19)
- **Decision:** Register all 6 grid and XC XLA FFI handlers for both `"cpu"` and `"CUDA"` platforms (`jax_siesta.core.ffi.register_grid_xc_target`), gated by `jsiesta_has_cuda()`, and execute device kernels on XLA's assigned `cudaStream_t` using stream-ordered `cudaMallocAsync`/`cudaFreeAsync` (`cpp/cuda/rhoofd_vmat.cu`).
- **Rationale:** Enables identical pure-JAX host/device graphs (`mesh.py`, `functional.py`, `scf/driver.py`, `observables/forces.py`) to run bit-for-bit on macOS/Linux CPU and NVIDIA A100 GPUs without changing caller APIs.

## D-009: Real PSML v1.1 + SIESTA `.ion.xml` Twin Mode & Mobile HTML Parity Reporting (2026-11-19)
- **Decision:** Support optional `.ion.xml` PAO/KB/VNA radial tables in `PSMLBasisLoader` alongside standardized PSML v1.1 (`$4\pi r^2$` pseudocore normalization and tail $-Z_{\text{val}}/r$ completion), validate against real `siesta` and `siesta_spglib_full_impl` binaries via `validation.py`, and render self-contained responsive HTML reports (`reports/siesta_parity_report.html`) including measured timings.
- **Rationale:** Separates PAO basis-generation choices from Kohn-Sham solver/symmetry parity so component energies, forces, stress, spin moments, and wall-clock runtimes can be inspected reproducibly offline.

## D-010: Sphinx Immaterial Theme for Offline API & Theory Docs (2026-11-19)
- **Decision:** Configure `docs/conf.py` to use `sphinx_immaterial` (`"font": False`, `sphinx==8.2.3`) while keeping `-E -W` strict warning checking and `kg/build_kg.py` dictionary guards.
- **Rationale:** Provides responsive mobile/desktop HTML navigation for Sphinx + Doxygen documentation without requiring external font network fetches.


## D-011: Meta-GGA + Non-Collinear + SOC Architecture (FD7, Frozen Spin Axis, Vacuum Mask, CUDA Staging)
- **Status:** Accepted
- **Decision:**
  1. Use SIESTA's 6th-order ``nn=3`` 7-point central finite-difference stencil (``_fd7_gradient_3d``) in ``jax_siesta/xc/functional.py`` for semilocal XC density gradients while keeping ``_fft_gradient_3d`` for ``RVV10`` dispersion.
  2. Rotate non-collinear/SOC spin densities and kinetic energy densities using smooth component gradients projected onto a frozen local spin axis (``jax.lax.stop_gradient`` on ``ux, uy, uz``, matching ``libgridxc`` ``old_scheme = .true.``).
  3. Extract ``jsiesta::evaluate_mgga_libxc_host`` in ``cpp/src/xc_ffi.cpp`` with ``xc_func_set_dens_threshold(&func, 1e-10)`` and explicit ``n_tot <= 1e-9`` vacuum masking, shared between CPU and CUDA XLA FFI handlers.
  4. Extend ``cpp/cuda/{kernels.cuh,rhoofd_vmat.cu}`` with unified orbital-grid/Hessian kernels (``tauofd``, ``vmat_tau``, ``tau_dfscf_grad``, ``tau_core``, ``tau_core_grad``) and host-staged ``jsiesta_xc_eval_mgga_f64_cuda``.
- **Rationale:** Global FFT gradients caused ``1e6-2.57e9`` ``v_sigma`` vacuum Gibbs spikes on atomic core boundaries, and differentiating ``|m|`` directly introduced ``C^0`` cusps in SOC calculations. FD7 + frozen axis + vacuum threshold eliminates both artifacts and achieves parity with ``pr_mgga`` SIESTA.

## D-012: Tier B In-Python 1D Radial PAO Generator & Junquera Basis Enthalpy Optimizer (2026-11-19)
- **Status:** Accepted
- **Decision:**
  1. Implement an internal 1D logarithmic-grid Sturm–Liouville atomic KS/PAO solver (``jax_siesta/species/pao_generator.py``) directly from ``.psml`` v1.1 semilocal or Vanderbilt local/KB potentials, spherical JAX LDA/PBE XC, soft confinement $V_0 / (r_c - r)$ cutoff divergence, and explicit per-zeta $r_c$ split-norm parabola fitting (replacing split-norm percentages with explicit ``rc_list`` plus ``v0_ha``, ``ri_bohr``, and ``ionic_charge``).
  2. Implement Junquera Basis Enthalpy optimization (``jax_siesta/species/basis_opt.py``) matching SIESTA's ``Src/basis_enthalpy.f90`` radial-shell volume convention ($V_{\text{orb}} = \sum_{\text{atoms}}\sum_{n l \zeta} \frac{4}{3}\pi r_c^3$, $1\text{ GPa} = 6.797861843486488\times 10^{-5}\text{ eV}/\text{Bohr}^3$), float64-guarded arccos bijective parameter mapping, cascading lower/upper bounds (`chain_lo` / `depends_on`), Nelder–Mead / Powell / DE optimizers, and `compute_forces_stress=False` fast energy evaluation in ``StaticObservableEvaluator``.
- **Rationale:** Eliminates external `siesta` binary dependencies inside basis optimization loops while enforcing exact radial-shell ordering and SIESTA basis-volume definitions.
- **Correction (D-040):** the value quoted above, 6.797861843486488e-5, is 1 GPa in Ry/Bohr^3 (SIESTA's internal unit), not eV/Bohr^3; 1 GPa = 9.2489e-4 eV/Bohr^3.

## D-013: PW92 Second-Derivative Pre-factor & CUDA Libxc LDA/GGA Parity Fix (2026-11-19)
- **Status:** Accepted
- **Decision:**
  1. Fix ``fdd0 = 8.0 / (9.0 * (cbrt(2.0) * 2.0 - 2.0))`` in both ``cpp/src/xc_ffi.cpp`` and ``cpp/cuda/rhoofd_vmat.cu`` (replacing ``4.0``).
  2. Extract ``jsiesta::evaluate_xc_libxc_host`` in ``cpp/include/jsiesta/grid_xc_ffi.hpp`` and ``cpp/src/xc_ffi.cpp`` and invoke it under ``#ifdef JSIESTA_HAS_LIBXC`` inside ``XcEvalCudaImpl``, matching the host Libxc bridge used by ``XcEvalMggaCudaImpl``.
  3. Use mixed ``rtol=1e-12, atol=1e-10`` for ``tauofd`` VJP gradient parity assertions in ``tests/test_phase3_cuda.py``.
- **Rationale:** Ensures exact CPU==CUDA parity across spin-polarized PW92 and Libxc LDA/GGA functionals without diverging built-in Dual-AD correlation constants ($A = 0.0310907$ vs $0.031091$).

## D-014: DFT-D3 via simple-dftd3; three upstream SIESTA D3 issues documented (2026-11-20)
- **Status:** Accepted
- **Decision:** Replace the improvised pairwise model in ``jax_siesta/xc/dispersion.py`` with a thin wrapper around
  the reference implementation ``simple-dftd3`` (PyPI ``dftd3`` ≥ 1.7, optional dependency ``[dispersion]``).
  Published damping parameters are loaded per functional (``d3_method_for_functional``); ATM three-body is on
  (``s9 = 1``, SIESTA's default); cut-offs default to the library values (60/40/40 Bohr) and are configurable.
  The functional now reaches the model (``DFTD3Dispersion(config.xc_functional)``).
- **Validation:** ``tests/test_dispersion.py`` — identity with the library, FD forces (1e-9) and FD strain stress
  (1e-10), and cross-code parity with SIESTA 5.4.2 (energy < 2e-6 eV, forces < 3e-5 eV/Å, σ_xx vs FD of SIESTA's
  D3 energies < 2e-6 eV/Å³).
- **Upstream issues found (SIESTA 5.4.2-10-g6080da615, ``Src/grimme_dispersion_m.F90``):**

  1. With ``DFTD3.UseXCDefaults T`` the loaded functional parameters are overwritten by the generic
     ``siesta_d3_dat`` defaults (s8 = 1, a1 = 0.4, a2 = 5.0) at lines 236–251. Si test cell: SIESTA −0.580247 eV,
     which equals s-dftd3 with the generic parameters; PBE-D3(BJ) gives −0.602710 eV.
  2. The D3 stress is added with the wrong sign (``stress = stress - Gstress*2/vol`` while ``Gstress`` is
     +∂E/∂ε). Converged FD of SIESTA's own total energy: −0.0336 eV/Å³; SIESTA prints −0.0619 eV/Å³.
  3. SIESTA bundles s-dftd3 1.1.0, whose analytic gradient is ~0.3 % inconsistent with its energy
     (F₁ₓ −0.006882 vs FD −0.006901 eV/Å); s-dftd3 1.7.0 agrees with FD.
- **Rationale:** Review finding H3. Re-implementing D3 tables is error-prone; the reference library is the
  specification. Parity with SIESTA requires explicit ``DFTD3.UseXCDefaults F`` parameters until issue 1 is fixed.

## D-015: rVV10 re-implemented from Sabatini et al. and validated against Quantum ESPRESSO (2026-11-20)
- **Status:** Accepted
- **Decision:** Replace the improvised k-space kernel in ``RVV10Dispersion`` with the published functional:
  θ = n/κ^{3/2}, κ = b(3π/2)(n/9π)^{1/6}, q = ω₀/κ with smooth saturation (q_cut = 0.5, q_min = 1e-4, 12 terms),
  kernel φ = −(3/2)/[(qR²+1)(q′R²+1)(qR²+q′R²+2)], natural cubic-spline cardinal functions on a 20-point
  q-mesh, the kernel's radial Fourier transform tabulated on R ≤ 100 Bohr (1024 intervals) and spline-interpolated
  in the modulus of G, and β = (1/32)(3/b²)^{3/4}. Numerical parameters (q-mesh, q_cut, r_max, n_r) equal QE's ``xc_rVV10`` so
  the two codes are comparable term by term; the implementation itself is written from the paper. The functional
  now acts on valence + core density, like the semilocal XC and QE. The SCF loop no longer computes the rVV10
  strain derivative every iteration (``compute_stress=False``).
- **Validation:** ``tests/test_dispersion.py`` — analytic k = 0 kernel (< 1e-4 rel.), E_nl on QE's converged
  carbon-bilayer density equals QE's printed value to 3.5e-11 Ry (fixture ``tests/fixtures/qe_rvv10``), stress vs
  FD (< 1e-9), potential = functional derivative (``tests/test_phase1_grid_xc.py``).
- **Consequence:** the SIESTA adapter now refuses matched runs with dispersion: SIESTA has no rVV10
  (``XC.authors VV`` is VV10 with rPW86 exchange) and its D3 defaults are wrong (D-014).

## D-016: Absolute total energy — one-centre neutral-atom constants (2026-11-20)
- **Status:** Accepted
- **Finding (review H1):** ``total_energy`` / ``final_post_scf_free_e`` were defined only up to a per-species
  constant (Si: −84.60 eV/atom vs SIESTA ``Etot``) because ``E_NA`` omitted all one-centre terms; no test compared
  total energies, so it went unnoticed.
- **Decision:** ``neutral_atom_self_energy`` (``jax_siesta/integrals/two_center.py``) adds, per atom,
  C = ½J[ρ_NA,ρ_NA] − ½J[ρ_L,ρ_L] − ∫V_NA n_at, evaluated as ½∫r²V′²dr (plus the −Z/r tail for V_loc) with
  cubic-spline derivatives of the radial tables. It is geometry independent, so forces and stress are unchanged.
  ``e_na`` now equals SIESTA's ``Ena + DEna − Eions``. The SIESTA adapter exports ``e_total_ev``,
  ``final_post_scf_free_e_ev`` and ``e_na_ev`` for both codes.
- **Validation:** ``tests/test_siesta_parity.py::test_siesta_total_and_free_energy_parity`` — three Si geometries on
  SIESTA's mesh: absolute ΔE ≈ 6.4 meV/cell (< 10 meV), geometry-independent to < 0.3 meV (observed 0.11 meV).
  ½J[ρ_L,ρ_L] matches SIESTA's ``Eions`` to 0.14 meV/atom; the isolated-atom one-centre ``Ena`` differs by
  1.8 meV/atom (SIESTA evaluates it with its reciprocal-space two-centre machinery), which accounts for most of the
  residual absolute offset.

## D-017: Radial-table fidelity and exact atomic neutral-atom term (2026-11-20)
- **Status:** Accepted
- **Findings (review H2, M5):** Co hcp disagreed with SIESTA by 0.44–0.85 eV in E_kin; Si stress oscillated with the
  mesh (σ_xx 3.6e-3 … 5.4e-3 eV/Å³ for 100–400 Ry while SIESTA stays at 4.8–4.9e-3).
- **Root causes and decisions:**

  1. ``.ion.xml`` tables (500 points per function, Co 3s spacing 0.0046 Bohr) were linearly interpolated onto a shared
     401-point grid. Now each species' grid is at least as fine as its finest source table and functions are
     cubic-spline resampled (PAOs and KB projectors through SIESTA's smooth R/r^l). With SIESTA's own density matrix,
     jsiesta's S now matches SIESTA's to 2.3e-6 (was 1.7e-5), Tr[D T] to 0.011 eV (was 0.164 eV), Tr[D V_KB] to 0.5 meV.
  2. Two-centre quadrature raised to k_max = 60 Bohr⁻¹, 1024 points, 601-point pair splines (on-site T within 0.5 meV
     of exact for Co semicore; Tr[D T] within 3 meV of SIESTA).
  3. With an ``.ion.xml`` the local potential is SIESTA's ``reduced_vlocal`` (for Co SIESTA regenerates it from
     ``chlocal``; the PSML one shifted the ion self-energy by 24 meV/atom). Now ½J[ρ_L] = SIESTA ``Eions`` to 0.2 meV/atom.
  4. The atomic part Σ_IJ ∫V_NA,I n_J is evaluated exactly as two-centre integrals
     (``neutral_atom_density_two_center``) and only ∫V_NA δρ is integrated on the mesh, as SIESTA does
     (Ena two-centre, DEna on the mesh). Si σ_xx now agrees with SIESTA to ≤ 2.3e-5 eV/Å³ at 100/150/250/400 Ry and
     E_total to 0.06 meV/cell at every mesh; the one-centre constant becomes ½J[ρ_NA] − ½J[ρ_L].
  5. ``build_native_symmetry(..., mesh_shape_override=...)`` accepts SIESTA's mesh after a commensurability check
     (``check_mesh_commensurate``); ``SCFConfig.symmetrize_grid`` can switch grid symmetrisation off.
  6. The adapter reads SIESTA's free energy from ``FreeEng`` (there is no ``Free =`` line).
- **Result (Co hcp, matched 16×16×30 mesh, no symmetry):** ΔE_kin −8 meV, ΔE_KB +1.3 meV, ΔE_xc +1.6 meV,
  ΔE_F 0.07 meV, ΔF 4e-6 eV/Å, ΔE_total ≈ +5 meV/atom; Co σ_zz still differs by ~4 % (SIESTA's own analytic σ_zz
  differs by 4 % from the FD of its free energy; open issue O-2 in MEMORY.md).

## D-018: Honest SCF/XC/symmetry contracts — review items M1, M2, M3, H4, L1, L3, L4, L5 (2026-11-20)
- **Status:** Accepted
- **M1:** ``mixer_variant`` ``"adiis"`` and ``"broyden"`` raise ``NotImplementedError`` (they ran Pulay with a different
  diagonal shift). The mixer-endpoint test now compares three genuinely different trajectories (adaptive
  Tikhonov–Pulay, fixed-weight short-history Pulay, coupled-spin Tikhonov–Pulay). Real ADIIS/Broyden remain planned.
- **M2:** ``estimate_vacuum_fraction`` uses the largest periodic empty gap per lattice direction minus an atomic
  diameter (bulk → 0, H2O box → 0.91, graphene slab → 0.73); the recommended Tikhonov λ now reaches the mixer.
- **M3:** ``harris_energy_ha`` is NaN (not computed) instead of an alias of the KS free energy.
- **H4:** PAO cut-off radii snap to the generator's log grid; ``SpeciesBasisSpec.log_grid_step`` (default 0.022, basis
  optimiser 0.004) shrinks the plateaus 5×; ``BasisOptimizationResult.best_effective_params`` reports the radii
  actually used; the pressure test optimises a 2D (rc 3s, rc 3p) space with a real budget and requires
  V(5 GPa) < 0.99 V(0.2 GPa).
- **L1:** convergence requires that the temperature used for the current DM equals the target.
- **L3:** ``LIBXC-<id>`` specs are classified through ``jsiesta_libxc_info``; hybrids and VV10 functionals are rejected.
- **L4:** removed a no-op conditional; documented which outcome labels are reserved.
- **L5:** when filtering after group closure drops operations, the largest valid subgroup is rebuilt greedily so the
  projector stays idempotent.

## D-019: Knowledge-graph verification status comes from test results (review M7, open issue O-5) (2026-11-20)
- **Status:** Accepted
- **Finding:** all ``verified_by`` edges were derived from imports and every suite was ``registered``; a module
  imported by a failing, skipped or never-run test still counted as verified. A package import
  (``from jax_siesta.species import X``) additionally marked every submodule verified.
- **Decision:**

  1. ``kg/junit_ingest.py`` parses pytest JUnit XML. Suites get ``pass | fail | partial | skip | never-run``;
     ``verified_by`` edges carry that status (schema version 2, new ``edges.status``/``details_json`` and
     ``test_results`` table). ``kg/build_kg.py`` takes ``--junit [PLATFORM=]PATH`` (repeatable); the default is
     ``reports/pytest.junit.xml``.

  2. A suite is an *external-reference* check only if it contains ``@pytest.mark.external_refs`` tests; a module
     is ``verified`` only when those tests passed. Other passing suites give ``self_consistent_only``.
     ``resume_session_context`` returns the state of every module (``verification``) next to the old lists.

  3. Parity and dispersion tests record residuals and tolerances through the ``record_residuals`` fixture
     (``tests/conftest.py``); they travel in the JUnit XML into the graph (``trace_physics_lineage``).

  4. The JUnit file is stamped with commit, dirtiness and platform. ``check_staleness`` reports
     ``results_stale`` (no results, other commit than HEAD, or a tracked file newer than the results) without
     touching ``up_to_date``: running pytest must not make the code graph look stale.

  5. ``verified_by`` edges now spread only to entities in the same file, not to submodules of an imported package.

  6. ``make check`` ends with ``make kg-results``, which re-ingests the JUnit file written by the tests.

- **Consequence:** until the full suite has run with the reference binaries, most modules show
  ``self_consistent_only`` or ``never_run``; that is the intended honest state.

## D-020: SIESTA mesh-selection criterion as an option (review L6, open issue O-6) (2026-11-20)
- **Status:** Accepted
- **Finding:** ``choose_mesh_dimensions`` used ``ceil(|a_i| sqrt(E)/pi)`` along each lattice vector. SIESTA
  (``get_mesh_sizes`` in ``Src/meshsubs.F``) uses the reciprocal vectors, i.e. the interplanar spacing, makes every
  count a 5-smooth multiple of ``MeshSubDivisions`` and increases all counts until ``chkgmx`` reports a mesh cutoff
  of at least the requested one. The two differ for non-orthogonal cells (Co hcp 18x18x27 vs SIESTA 16x16x30,
  Si fcc 30^3 vs 24^3), so parity runs had to pass SIESTA's mesh explicitly.
- **Decision:**

  1. ``choose_mesh_dimensions(..., criterion="siesta", mesh_subdivisions=nsm)`` ports that algorithm, with
     ``siesta_mesh_cutoff_ry`` as the port of ``chkgmx`` (basis-reduced shortest lattice vector, scanning
     coefficients in [-2, 2]). The default ``"jsiesta"`` is unchanged, so no baseline moves.

  2. ``SCFConfig.mesh_criterion`` and ``SCFConfig.mesh_subdivisions`` carry the choice to every caller
     (``run_scf``, ``StaticObservableEvaluator``, ``build_native_symmetry`` via
     ``choose_commensurate_mesh_dimensions``, the basis optimiser, ``run_case``). Symmetry divisors and
     equivalent axes are combined with ``nsm`` by least common multiple.

  3. ``parse_fdf`` selects ``"siesta"`` (an FDF file has SIESTA semantics), reads ``MeshSubDivisions`` and returns
     ``Mesh.Sizes`` as ``mesh_sizes``. ``load_case_json`` reads ``mesh_criterion`` and ``mesh_subdivisions``. The
     SIESTA adapter writes ``MeshSubDivisions`` explicitly.

  4. ``run_jsiesta_matched_case`` always uses the ``"siesta"`` criterion and takes ``reference_mesh_dims``: it
     raises unless the criterion selects exactly SIESTA's ``InitMesh`` dims. ``mesh_shape_override`` stays as an
     escape hatch, but no parity test uses it any more.

- **Validation:** ``tests/test_siesta_parity.py::test_siesta_mesh_selection_matches_siesta`` runs SIESTA's setup on
  15 cells (the nine Phase 0 cells, Co and Si parity cells at two cutoffs, a skewed hexagonal slab, a triclinic cell
  at ``MeshSubDivisions`` 1, 2, 4): every mesh equals SIESTA's. ``tests/test_phase1_grid_xc.py`` freezes three of
  them and the invariants (alias-free cutoff, divisibility, symmetry constraints) without a SIESTA binary.
- **Not done:** the default stays ``"jsiesta"``; switching it would re-baseline the frozen Phase 0 manifest.

## D-021: Co hcp stress — the analytic stress is exact; the 2.8 % gap to SIESTA is in the energy (review H2, open issue O-2) (2026-11-20)
- **Status:** Accepted
- **Question:** MEMORY.md recorded for Co hcp (nspin = 2, NLCC, 16x16x30 mesh) jsiesta sigma_zz 0.06512 vs SIESTA
  0.06699 eV/A^3 (-2.8 %), with *neither* code equal to the finite difference (FD) of its own free energy
  (jsiesta analytic 1.3 % above its FD, SIESTA 4 % below), and suspected the NLCC or spin-polarised GGA strain term.
- **Method:**

  1. ``jax_siesta/testing/strain_fd.py`` and ``StaticObservableEvaluator.evaluate(components_out=...)`` split the
     stress into kinetic, Pulay overlap, KB, neutral-atom pair, neutral-atom grid, Hartree, XC and dispersion terms
     and compare each with a fourth-order FD of the corresponding energy at fixed (D, E).

  2. ``scripts/co_strain_fd.py`` strains real Co along z (+-1e-3, +-2e-3) on a *fixed* 16x16x30 mesh with
     ``SCF.DM.Tolerance`` 1e-8 for both codes and differences the re-converged free energies.

  3. ``scripts/co_strain_components.py`` and ``scripts/co_strain_na_pair.py`` give the strain derivative of every
     energy component and of the neutral-atom pair energy.

- **Findings:**

  1. At fixed (D, E) every analytic term equals its FD: kinetic, Pulay, KB, pair, Hartree and XC to <= 2e-11
     Ha/Bohr^3 at step 1e-5 (Si nspin 1, Co nspin 2 GGA and LDA, all with NLCC). The NLCC and spin-polarised GGA
     strain derivatives are correct. The earlier mismatches came from the step: the discretised energy (tables,
     cut-off radii, mesh) is smooth only at small steps; at 1e-4 the neutral-atom grid term is off by 1.7e-6
     Ha/Bohr^3, at 3e-3 by 7e-6.

  2. At fixed mesh and tight tolerance both codes are self-consistent: SIESTA analytic 0.066991 vs 4-point FD
     0.066999; jsiesta analytic 0.065116 vs 0.065028 (0.14 %). The "SIESTA 4 % below its own FD" and "jsiesta 1.3 %
     above" numbers were artefacts of changing meshes and loose tolerances between strained runs.

  3. The 2.8 % gap is a real difference in how the energy depends on strain, d(E_jsiesta - E_SIESTA)/d(eps) =
     -0.044 eV per unit strain: neutral-atom term -0.062, kinetic +0.027, KB -0.005, XC -0.004. Of the neutral-atom
     term, the pair energy alone is -0.049 (jsiesta 28.841 vs SIESTA ``Ena`` 28.890 eV per unit strain, 0.17 %); the
     value is converged in jsiesta (unchanged with 2x k points, k_max 80 and 3x pair-spline points).

- **Decision:** no change to the stress code. The Co parity test now records the stress residuals and its tolerance
  moves from 5e-3 to 3e-3 eV/A^3 (measured 2.3e-3 without and 2.5e-3 with symmetry).
- **Open (not resolved here):** which side's neutral-atom pair table is more accurate. SIESTA's ``Ena`` comes from its
  own radial tables and interpolation; jsiesta's is a converged two-centre integral of the same ``.ion.xml`` tables.
  The kinetic derivative differs by 0.4 %. A single-atom-pair test against SIESTA's ``Ena`` as a function of distance
  would settle it. Tracked as O-8 in MEMORY.md.

## D-022: Real Broyden and ADIIS mixers (review M1, open issue O-1) (2026-11-20)
- **Status:** Accepted
- **Decision:**

  1. ``mixer_variant="broyden"`` is Johnson's modified Broyden (equivalent to Anderson/type-II mixing): with secant
     pairs ``(dx_i, dF_i)`` and the newest residual ``F_n``, ``x_next = x_n + W F_n - sum_i gamma_i (dx_i + W dF_i)``,
     ``gamma = (G + w0^2 diag(G))^-1 dF F_n`` (``w0 = 0.01``, multiplicative so it is scale invariant; an absolute
     regulariser turned the method into linear mixing once the residual differences shrank).

  2. ``mixer_variant="adiis"`` is the ADIIS-to-Tikhonov-Pulay hybrid of plan section 4.2.1 for Hamiltonian mixing. It
     minimises the augmented-Roothaan-Hall model ``f(c) = E_n + 2 b.c + c.A.c`` on the simplex (projected gradient,
     fixed iteration count, never worse than the newest entry) from the stored output density matrices, the
     Hamiltonians built from them and the energies at those densities, and blends the coefficients with the
     Tikhonov-Pulay ones as the largest residual falls from 0.1 to 1e-4 Ha (Hu and Yang's window).
     ``SCFState`` gets ``history_d`` and ``history_e`` (``None`` for the other mixers); the controller's quarantine
     rolls them with the Krylov history. ``mix_target="DM"`` is rejected for ``"adiis"``.

  3. ``SCF.Mixer.Method`` (pulay, broyden), ``SCF.Mix`` (hamiltonian, density), ``SCF.Mixer.Weight`` and
     ``SCF.Mixer.History`` are read from FDF files; anything else raises. ADIIS is selected through ``case.json``.
     GR-Pulay is not implemented.

- **Validation:** ``tests/test_mixers.py`` (Broyden finite termination: residual 1e-12 after n + 4 steps on an
  n-dimensional affine map, 17 vs 29 iterations for Pulay on a stiff model; ADIIS coefficients feasible, never worse
  than the newest entry, exact energy relation on a quadratic model). ``test_phase1_scf_and_forces.py`` runs Co hcp
  with five trajectories (adaptive Tikhonov-Pulay, fixed Pulay, coupled spin, Broyden, ADIIS hybrid): endpoints agree
  within 0.2 meV and the trajectories are pairwise different. The JIT audit in ``profile_phase3.py`` covers the new
  compiled paths (no host callbacks).
- **Benchmark (quick suite, iterations to ``d_tol`` = ``h_tol`` = 1e-5; adaptive Tikhonov-Pulay / fixed Pulay w = 0.05 /
  Broyden / ADIIS hybrid; endpoint differences to the adaptive run <= 2e-9 eV):**

  - H2O: 10 / 11 / 9 / 28.
  - Si bulk: 5 / 4 / 4 / 9.
  - Co hcp collinear: 14 / 13 / 11 / 18.
  - SiC zincblende: 7 / 10 / 9 / 13.

- **Reading the numbers:** Broyden is at least as fast as the adaptive Tikhonov-Pulay mixer on three of four systems
  and slower on SiC. The ADIIS hybrid is slower everywhere; none of the blend windows tried (0.1-1.0 down to
  1e-4-1e-2) made it faster than Tikhonov-Pulay on these well-conditioned systems, so the published window is kept.
  ADIIS targets poor initial guesses and near-degenerate cases; no such system is in the benchmark set yet. No claim of
  a speed-up is made for it.

## D-023: Harris-Foulkes energy with provenance (review M3, open issue O-3) (2026-11-20)
- **Status:** Accepted
- **Decision:**

  1. Each SCF iteration computes E_Harris = E_band[H_in] - Tr[D_in H_grid,in] + E_grid[D_in] + E_NA,pair - TS, which equals
     E_KS[D_in] + Tr[H_in (D_out - D_in)] - TS (SIESTA ``compute_energies``). The grid terms at D_in come from the
     evaluation that built H_in, so no extra grid pass is needed under Hamiltonian mixing and one is reused under DM mixing.

  2. Under DM mixing H_in = H[D_in], so the value is the exact Harris-Foulkes energy (``harris_provenance`` =
     ``exact_dm_mixing``). Under Hamiltonian mixing no such D_in exists; as in SIESTA, D_in is the previous D_out and
     H_in the mixed H (``siesta_h_mixing``), which is not variational.

  3. ``SCFState.harris_energy_ha``/``harris_provenance`` carry it; ``Observables.harris_energy_ha`` reports the value of the
     last iteration (not recomputed after convergence) with ``Observables.harris_provenance``. NaN only when a state has none.

- **Validation:** ``tests/test_harris.py`` recomputes E_KS[D_in] independently through the post-SCF evaluator and adds
  Tr[H_in (D_out - D_in)] and the entropy: agreement within 1e-8 Ha for H2O (nspin 1) and Co hcp (nspin 2), both mixing
  modes; at convergence Harris equals the KS free energy within 1e-7 Ha.
- **Not comparable with SIESTA:** SIESTA's per-iteration ``Eharris`` cannot be compared, because the trajectories differ.
  Even the first iteration is not comparable: jsiesta's cold start diagonalises ``H_0 + V_NA + V_xc[rho_NA]`` (Si first
  Harris energy -215.749 eV, already within 4 meV of the converged -215.745), SIESTA starts from the atomic density
  matrix (-215.431 eV), so the two ``D_in`` differ. At convergence Harris equals the KS free energy, which the existing
  parity tests cover.

## D-024: Phase 0 parity matrix, multi-species table fix and the SIESTA reference cache (open issues O-4, O-7) (2026-11-20)
- **Status:** Accepted
- **Findings and decisions:**

  1. Real pseudopotentials: the manifest cases run with the PseudoDojo nc-sr-05 PBE scalar-relativistic PSML set (key
     ``pseudodojo_sr_pbe_dir``), whose single scalar-relativistic projector set is unambiguous for both codes. The FR
     set also loads (the loader takes its ``scalar_relativistic`` set below nspin 8), but whether SIESTA reads the same
     projectors from an FR file without SOC was not established. The bilayer runs without D3 (validated separately).

  2. Bug found by the first multi-species parity run (H2O): the KB tables of species with different point counts were
     stacked without resampling (crash), the PAO tables were resampled *linearly* onto the first species' grid, and the
     neutral-atom tables raised. ``unify_species_tables`` (``species/psml.py``, applied in ``build_basis``) now puts all
     species on the finest grid with natural cubic splines. All earlier parity cases were single-species.

  3. Tolerances are per case and measured (about 1.3x), see ``_MATRIX_TOL`` in ``tests/test_siesta_parity.py``. Measured
     residuals against SIESTA (absolute dE_total in meV, max force in eV/Ang, max stress in eV/Ang^3):

     - H2O (box): 3.1, 0.063, 1.0e-4.
     - graphene slab: 2.7, 6.4e-5, 5.2e-5.
     - triclinic Si: 52, 0.097, 5.3e-3.
     - C bilayer (no D3): 5.3, 2.8e-4, 8.0e-5.
     - Co AFM (nspin = 2): 1.8, 1.7e-10 (zero by symmetry), 6.6e-4, spin moment 5.8e-6 muB.

     Kinetic, KB, Hartree and XC agree to <= 4 meV in every case; the Fermi level is compared only for the metals
     (bilayer, Co AFM; in a gap it is arbitrary, and graphene's 4x4 grid misses the K point).

  4. The remaining differences sit in one term, the neutral-atom pair energy (open issue O-8, narrowed down here):
     SIESTA's ``Ena`` and jsiesta's exact two-centre integral differ in their displacement derivative by 2.0 % (H2O, O/H
     pseudos), 0.3 % (triclinic Si; the pair forces are large, so this is 0.1 eV/Ang), < 0.5 % (C) and 0.17 % (Co strain), and
     by a constant 26 meV/atom for PseudoDojo Si. Each code's analytic forces equal the finite difference of its own energy
     (H2O: SIESTA -0.864 vs -0.868, jsiesta -0.927 vs -0.931 eV/Ang). SIESTA's ``Ena`` does not depend on the mesh cutoff
     (60-400 Ry) and jsiesta's value is converged in its quadrature. Rewriting the pair energy as SIESTA's gradient form
     ``sum T[V_NA,I, V_NA,J] / (16 pi)`` does not reproduce ``Ena`` either (triclinic Si 0.538 vs SIESTA 0.607 and
     jsiesta 0.604), so SIESTA's table construction would have to be replicated to close the gap.

  5. SIESTA reference cache (``JSIESTA_SIESTA_REF_CACHE``): ``run_siesta_reference`` identifies a run by the mode, the
     FDF text and the PSML bytes, replays a cached run (inputs, outputs, ion tables) when present and stores new runs.
     Registry keys ``siesta_bin_or_cache`` / ``siesta_sym_bin_or_cache`` are satisfied by a binary or a cache, so
     machines without a SIESTA binary can run the parity tests that go through ``run_siesta_reference``. ``make
     refs-cache`` fills ``refs_cache/`` (12 entries, 124 MB, git-ignored). A replay without any binary passed locally.
     Tests that call SIESTA directly (mesh selection, D3, pr_mgga, the validation-harness strain test) are not cache
     capable and are not run on the cluster.

  6. ``scripts/snellius_sync.sh`` copies the repository, the cache and the pseudopotentials to Snellius;
     ``scripts/snellius_a100_refs.sbatch`` builds the CUDA library with Libxc enabled (so the meta-GGA GPU test no longer
     skips), runs ``test_phase3_cuda.py`` and the cache-capable parity tests with ``--require-refs`` and writes
     ``reports/pytest_a100_refs.junit.xml``.

- **Validation:** all eight cache-capable parity tests pass locally with the cache filled (10.5 minutes);
  ``tests/test_phase1_species_and_two_center.py`` covers the unequal-table case.
- **Forces at fixed (D, E), displaced structures (addendum to D-021):** ``tests/test_stress_components.py::
  test_forces_match_fixed_dm_finite_differences`` moves the atoms of Si (nspin 1) and Co hcp (nspin 2, GGA, NLCC, semicore)
  off their sites and compares the force on atom 0 with a fourth-order finite difference of the fixed-(D, E) energy:
  agreement within 2e-8 Ha/Bohr. The Co parity run itself only sees forces that vanish by symmetry.

## D-025: Neutral-atom pair energy: jsiesta equals the exact value of SIESTA's formula; SIESTA's tables carry the error (open issue O-8) (2026-11-20)
- **Status:** Accepted. No change to the jsiesta energy, forces or stress.
- **Question:** the displacement/strain derivative of the neutral-atom pair energy differed from SIESTA's ``Ena`` by 0.2-2 %
  (H2O 2.0 %, triclinic Si 0.3 %, Co strain 0.17 %), which is the whole force and stress difference of D-021 and D-024.
- **What SIESTA computes** (``Src/naefs.F`` and ``Src/dnaefs.F``, summed in ``setup_H0``): ``Ena = sum_ordered T[vna_I, vna_J] /
  (16 pi) + 1/2 sum_ordered psover(R)``. The first term is the gradient overlap of the screened neutral-atom potentials and
  *includes the self term* ``R = 0`` (no distance exclusion); the second is the point-charge minus smeared-charge
  electrostatic energy of the normalised ``chlocal`` pseudo-charges (``elec_corr`` tables, ``electrostatic.f``).
- **Method:** ``jax_siesta/testing/siesta_na_reference.py`` evaluates both terms exactly (k-space integrals to 200
  inverse Bohr) from the ``vna`` and ``chlocal`` tables of SIESTA's own ``.ion.xml``.
- **Findings:**

  1. The formula and units are right: the exact value reproduces SIESTA's printed ``Ena`` in absolute value to 5 meV
     (H2O, 116.0177 vs 116.0127 eV) and 23 meV (triclinic Si, 118.8326 vs 118.8556 eV), i.e. 0.02 %.

  2. jsiesta's two-centre pair energy equals the exact value of that formula: derivative for a 0.02 Bohr step of atom 0 in z,
     H2O 0.06734 (exact 0.06737, SIESTA 0.06601 eV); triclinic Si 0.60447 (exact 0.60488, SIESTA 0.60652 eV). jsiesta differs
     from the exact value by 0.05-0.07 %, SIESTA by 2.0 % and 0.3 %.

  3. SIESTA's deviation from its own formula is smooth and systematic: for H2O, SIESTA minus exact is -4.3 meV at the
     reference geometry with a slope of -32.9 meV/Bohr (-62 meV/Ang) over a +-0.1 Bohr scan (rms 0.25 meV about the linear
     fit). That slope is the whole 0.063 eV/Ang force difference of the H2O parity case.

  4. Cause: SIESTA builds these tables at a fixed resolution. ``matel_params``: q cut-off 100 inverse Bohr, 1024 points;
     ``electrostatic.f``: the ``chlocal`` charge is integrated on its q grid and accepted if within ``cherr = 0.05`` of Z,
     then renormalised. ``Debug.Elec.Corr true`` shows the integrated charges: O 5.9854 of 6 (-0.24 %), H 0.9915 of 1
     (-0.85 %), Si 4.0108 of 4 (+0.27 %). SIESTA's ``Ena`` does not depend on ``MeshCutoff`` (60-400 Ry), as expected for
     fixed tables; harder pseudopotentials (PseudoDojo O, Si) show the largest deviation, the older tm2 Si and C almost none.

- **Decision:** jsiesta keeps its converged evaluation. The H2O and triclinic-Si force/stress differences in D-024 are
  SIESTA's table error, not a jsiesta defect, and the per-case tolerances stay as measured. Emulating SIESTA's table
  numerics was not attempted: it would make jsiesta less accurate to match a known numerical error.
- **Validation:** ``tests/test_na_pair_exact.py`` (H2O and triclinic Si, through the cache-capable SIESTA runner): the
  exact formula reproduces the printed ``Ena`` to 0.05 eV absolute; jsiesta's derivative is within 0.3 % of the exact one
  and SIESTA's is at least twice as far from it.
- **Co hcp strain case (D-021), checked with the exact formula:** the pilot Co tables are not the same story. Absolute
  ``Ena`` agrees with SIESTA's printed value to 14 micro-eV (689.796823 vs 689.796809 eV), so the formula is right, but
  the strain derivative (eV per unit strain, +-1e-3 and +-2e-3, 4-point) is exact 28.8623, jsiesta 28.8407 (-0.075 %) and
  SIESTA 28.8902 (+0.097 %): both codes deviate by about 0.1 %, in opposite directions. The -0.0495 gap of D-021 therefore
  splits into +0.0280 from SIESTA's tables (57 %) and -0.0216 (43 %) from a difference of *definition*: jsiesta's pair term
  is ``Z1 Z2/R`` minus the Hartree interaction of the PAO-based ``rho_NA``, SIESTA's is the gradient form of ``vna``
  plus the ``chlocal`` correction. The two are the same quantity only if ``vna`` is the Poisson potential of the
  density jsiesta uses, which holds to 0.05-0.07 % for the PseudoDojo tables (H2O, Si) and 0.075 % for this Co
  pseudopotential. The other component differences of D-021 (kinetic +0.027, KB, XC) are the self-consistent density
  response to that term, not separate errors: the total, which is variational, differs by -0.044 and the pair term
  alone by -0.0495. Covered by ``test_co_strain_pair_energy_against_exact_siesta_formula``.
- **Possible follow-up, not done:** replace jsiesta's pair term by SIESTA's formula (``naefs`` + ``dnaefs``, with the
  one-centre constants re-derived). That would remove the 43 % definitional part (sigma_zz gap about -2.8 % to -1.5 %) but
  leaves SIESTA's own table error, and would give up a self-consistent definition. Judged not worth the C++ and
  force/stress rework for a 0.075 % effect on one term.

- **Addendum to D-021 and D-024:** the open point about the neutral-atom pair term is closed by D-025 (SIESTA's tables, not jsiesta).


## D-026: Non-collinear GGA derivative with the frozen spin axis is accepted and bounded (review L2) (2026-11-20)
- **Status:** Accepted. No code change; the error is now measured and pinned by a test.
- **Question:** for ``nspin=4/8`` the XC energy is evaluated in the local spin frame with the axis ``u = m/|m|`` frozen
  under differentiation (libgridxc ``old_scheme``). The potential and the forces/stress that come from ``jax.grad``
  therefore omit the ``(grad u) . dm`` term of the density-gradient projection. How large is the error?
- **Measurement** (``tests/test_phase1_grid_xc.py::test_noncollinear_xc_derivative_with_frozen_spin_axis``): directional
  derivative of ``xc_energy_from_grid`` against a central finite difference on a 16^3 grid with a spin spiral (axis turning
  through 2 pi per cell plus a z-component), three spiral wave numbers: LDA 1e-10 relative (exact, no gradients), PBE
  3e-6 to 7e-5 relative. For a uniform axis (ferromagnetic canted Co) the omitted term is zero.
- **Decision:** keep the frozen axis. It is SIESTA's own scheme, so SIESTA's potential carries the same omission, the
  energy value is exact, and the effect on forces is below the parity tolerances for any realistic texture. Test bounds:
  LDA 1e-6, PBE 2e-4 relative.

## D-027: SIESTA's mesh criterion is the default (2026-11-20)
- **Status:** Accepted. Supersedes the "default stays ``jsiesta``" part of D-020.
- **Change:** ``SCFConfig.mesh_criterion``, ``choose_mesh_dimensions``, ``choose_commensurate_mesh_dimensions`` and the
  ``case.json`` reader now default to ``"siesta"`` (SIESTA's ``get_mesh_sizes`` + ``chkgmx``, ``MeshSubDivisions = 2``).
  The legacy Nyquist criterion stays available as ``mesh_criterion="jsiesta"``.
- **Why:** the criterion reproduces SIESTA's ``InitMesh`` dims in all 15 cells tested (D-020), so every cross-code
  comparison and every FDF-driven run is now on the same mesh without a per-call override, and a default run no longer
  differs from SIESTA by an arbitrary mesh choice. Co hcp at 120 Ry changes from 18x18x27 to 16x16x30.
- **Re-baselining:** the frozen Phase 0 manifest (``tests/manifests/phase0_matrix.json``) stores tolerances, not
  reference numbers (its baseline and candidate both run this code), so nothing there needed regenerating. Tests that
  pinned the old default (``test_siesta_mesh_criterion_values_and_invariants``) were updated; results that depend on the
  mesh shift within the tolerances of their tests (see the full-suite run recorded in the work log).

## D-028: Fully relativistic PSML below nspin 8 reads the same projectors in SIESTA and jsiesta (2026-11-20)
- **Status:** Accepted. No code change; covered by a new test.
- **Question:** the PseudoDojo nc-fr PSML (``relativity="dirac"``) holds three projector sets (``scalar_relativistic``,
  ``spin_orbit``, ``lj``). jsiesta uses ``scalar_relativistic`` for ``nspin < 8`` and ``lj`` only for ``nspin == 8``. Does
  SIESTA, run without spin-orbit, use the same set?
- **Check:** ``test_fully_relativistic_psml_below_nspin8_matches_siesta`` runs H2O and triclinic Si with the nc-fr-04 PBE
  files in both codes (mesh criterion matched). Kinetic and KB energies agree to 0.6 and 0.2 meV (H2O) and 0.2 meV
  (Si), Hartree, XC to 0.2 meV; the residuals of the neutral-atom pair term, forces and stress equal those of the
  scalar-relativistic matrix of D-024 (SIESTA's table error, D-025). A different projector set would move the KB energy by
  tens of meV. Hence the two codes select the same channels.
- **Added:** reference key ``pseudodojo_fr_pbe_dir`` (``tests/external_refs.toml``) and its sync to Snellius.

## D-029: Every SIESTA-calling cross-code test can replay from the reference cache (2026-11-20)
- **Status:** Accepted.
- **Change:** ``run_siesta_directory`` (``jax_siesta/testing/siesta_adapter.py``) runs a SIESTA binary on a prepared
  directory (FDF on stdin) and caches the run in ``JSIESTA_SIESTA_REF_CACHE`` keyed by executable key + FDF + PSML bytes,
  like ``run_siesta_reference``; both share ``_cache_replay`` / ``_cache_store``. The four tests that called SIESTA
  directly now use the cache: ``test_siesta_mesh_selection_matches_siesta`` (15 set-up runs), ``test_d3_matches_siesta``,
  ``test_pr_mgga_si_bulk_noncol_and_soc_parity`` and, through the adapter subprocesses,
  ``test_siesta_strained_displaced_via_validation_harness``. Their markers are ``*_or_cache``.
- **Bug found on the way:** the ``external_refs`` and ``skipif`` marks of ``test_mgga_soc.py`` were attached to the helper
  ``_mgga_residuals`` instead of ``test_pr_mgga_si_bulk_noncol_and_soc_parity``, so that test had no reference gating at all.
- **Verified:** the four tests pass with the binaries pointed at ``/nonexistent`` and only the cache (``tests/test_ref_cache.py``
  covers hit/miss semantics with a fake executable). ``make refs-cache`` and ``scripts/snellius_a100_refs.sbatch`` now run all
  of ``REFS_CACHE_TESTS``; ``snellius_sync.sh`` also sends the nc-fr PseudoDojo set and the ``pr_mgga`` ``Pseudos``/``10.Functionals`` inputs.

## D-030: Mixers on hard starts (matched basis, Co AFM cell, 120 Ry) (2026-11-21)
- **Status:** Accepted. No code change; measurement only.
- **Setup:** the Phase 0 ``co_afm`` cell with SIESTA's ``Co.ion.xml`` tables (so the basis equals SIESTA's), three initial
  moment patterns (AFM +2/-2, ferromagnetic +2/+2, weak AFM +0.1/-0.1) and the four mixers, matrix tolerances
  (``d_tol = h_tol = 1e-6``).
- **Result:** all 12 runs converge and every mixer reaches the same endpoint for a given start. From the AFM and weak-AFM
  starts that is the SIESTA state (moment +-0.743 mu_B per atom, total energy 1.77 meV from SIESTA's -8325.866 eV); from the
  ferromagnetic start it is a different, genuine stationary state at -8326.728 eV (862 meV lower, 3.41 mu_B per cell). Iterations
  (AFM / ferro / weak AFM): Tikhonov-Pulay 37 / 21 / 21, Broyden 42 / 26 / 20, ADIIS 42 / 35 / 29, fixed Pulay 120 / 78 / 40.
- **Reading:** on these starts ADIIS gives no advantage over the adaptive Tikhonov-Pulay default, and Broyden is on par; the
  fixed-weight Pulay is the slowest by a factor 2-3. The earlier 60 Ry scratch runs that appeared to give different endpoints
  (28 eV apart) used jsiesta's own PAO generation, not SIESTA's tables, at a cutoff too low for this pseudopotential, and are
  not evidence about the mixers.

## D-031: Vectorised neighbour searches in the set-up (P2 of `known_bottlenecks.md`) (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`).
- **Change:** the scalar Python loops of `build_sparse_pattern` (`species/psml.py`) and of `_eval_kb_and_na_pair`
  (`integrals/two_center.py`: KB orbital/projector links, neutral-atom pairs, the exact atomic pair-density term) are replaced
  by per-atom distance tables over all atoms and images (`_enumerate_kb_links`, `_enumerate_atom_pairs`), with an atom-level
  cut-off test before the per-orbital one. Same criteria (including the `1e-8`/`1e-9` margins), same output order.
- **Physics unchanged:** on the nine manifest cases (Si bulk and triclinic, H2O, graphene, C bilayer, Co hcp
  collinear/AFM/NC/SOC) and the 8- and 16-atom Si supercells, the pattern (sources, destinations, cell shifts, edge vectors,
  transposes, `row_ptr`), S, T, their derivatives, V_KB, V_KB^SO and the KB link values are bitwise identical to the previous
  code. E_NA pair, the NA pair forces and stress differ only in rounding (summation order): at most 2.3e-13 Ha on E_NA at 16 atoms
  and 2e-16 Ha/Bohr on forces. New test `test_vectorised_neighbour_searches_match_scalar_reference` (4 cases) compares the three
  searches with the scalar algorithms.
- **Effect (laptop, CPU):** pattern + two-centre set-up 26.5 s -> 3.9 s at 8 atoms, 60.7 s -> 3.7 s at 16, 8.6 s at 64 and
  15.3 s at 128 atoms (the scaling study measured 331 s and 1309 s on Snellius for 64 and 128 atoms). Growth is now roughly
  linear; the remainder is the compiled S/T engine and the per-species-pair tables.
- **Minor behaviour change:** shifts outside the search box (possible only through symmetry `extra_edges`) are appended to the
  shift table in sorted order instead of set-iteration order. Results do not depend on the shift index order.

## D-032: Eigensolver: overlap transform once per SCF, real arithmetic for real Bloch problems (F7, B4) (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`).
- **Finding:** every SCF iteration rebuilt the orthogonalising transform of the constant overlap (`eigh(S)`, Cholesky,
  `inv(L)`); under `jax.vmap` the batched `lax.cond` became a `select`, so the Löwdin branch (with its own `eigh` of the
  transformed H) ran as well; and the problem was always solved in complex arithmetic, also at Gamma.
- **Change (`scf/eigensolver.py`):** `batched_overlap_transform` / `GeneralizedEigenSolver.overlap_transform` compute
  `X = L^-dagger` (Cholesky, `min eig S > 1e-8`) or `S^-1/2` (Löwdin) with the previous criterion; `solve(...,
  s_transform=X)` then costs one `eigh(X^dagger H X)` per k-point and spin. `run_scf` computes `X` once and passes it to
  the jitted solve as an argument. When every `2k` is integer and nspin is 1 or 2, `H(k)` and `S(k)` are real and the
  problem is solved in real arithmetic. The Phase 3 profiler times the solve the same way as the driver.
- **Physics unchanged:** on the complex path (Si 3x3x3, graphene 4x4x1, Co hcp nspin 2/4/8) full SCF runs give bitwise
  identical iteration counts, energies, forces, stress and moments; on the real path (H2O at Gamma, Si 2x2x2) the
  differences are rounding: at most 3.6e-15 Ha in energies and 8e-15 Ha/Bohr in forces. New `tests/test_eigensolver.py`
  (pencil identity, Löwdin branch, real vs complex DM to 1e-11, one `eigh` in the jaxpr with the transform).
- **Effect (laptop CPU, one Gamma solve, random pencil):** 0.38 s -> 0.019 s at 416 orbitals, 2.98 s -> 0.12 s at 832,
  25.0 s -> 0.86 s at 1664 (29x); a single real `eigh` is 0.57 s at 1664. The A100 in-SCF solve was about 4x the plain
  `eigh(h, s)` benchmark for the same reasons (`known_bottlenecks.md` 3.3); to be re-measured on Snellius.

## D-033: Bloch assembly by gathers instead of a scatter-add (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`).
- **Finding:** `_bloch_assemble` (`scf/eigensolver.py`) placed the edge values into the dense `H(k)`/`S(k)` with
  `zeros.at[:, src, dst].add(...)`. On the XLA CPU backend a scatter-add with repeated indices costs about 6 us per edge:
  2.37 s at 16 Si atoms (397 488 edges), against 3.6 ms for the `eigh` itself. It ran for H every iteration (and for S too
  before D-032), so it was most of jsiesta's CPU "eigensolver" time in the scaling study, not XLA's `eigh` (B4).
- **Change:** `_assembly_plan` builds, on the host and once per trace, a padded table of the edges of each distinct
  `(mu, nu)` pair and the dense position of each pair; the assembly is then two gathers and a sum over the (few) periodic
  images. A traced pattern falls back to the scatter-add.
- **Physics unchanged:** same SCF comparison as D-032 (seven cases, against the code before D-032): identical iteration
  counts; differences at rounding level (at most 3.9e-14 Ha in energies, 1.5e-14 Ha/Bohr in forces, 1.8e-13 in moments).
  `test_gather_assembly_equals_scatter_assembly`.
- **Effect (laptop CPU, 16 atoms, Gamma):** assembly 2.37 s -> 0.4 ms; one full `solve` 4.78 s -> 5 ms with the
  transform of D-032.

## D-034: CPU `dfscf` backward on the cached atom-block path, threaded (B3 on the CPU) (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`).
- **Finding:** `DfscfGradCoreImpl` (`cpp/src/grid_ffi.cpp`), the backward of `rhoofd` used by `jax.grad` for forces and
  stress, rebuilt the active-orbital cache on every call and ran a single-threaded loop over all pairs of active orbitals
  at every grid point with an edge hash lookup per pair, while the forward kernels used the cached, threaded atom-block
  path. Laptop: 34 s for forces + stress at 16 Si atoms, 170 s at 64.
- **Change:** for non-meta-GGA calls the backward uses `get_or_build_grid_plan(..., need_grad=true)` (values and
  gradients per atom image) and dense DM blocks, with per-thread accumulators for d_DM, d_positions and d_cell. The algebra
  is the same per (orbital pair, point) term; pairs without an edge have a zero DM entry and their d_DM is not mapped back.
  The meta-GGA backward keeps the generic loop. `resolve_num_threads` now honours `OMP_NUM_THREADS` up to the hardware
  thread count (it was capped at 16, so 16 of the 18 cores in the Snellius CPU scaling job).
- **Physics unchanged:** SCF + forces + stress for H2O, Si (3x3x3), graphene, Co hcp nspin 2/4/8: identical energies and
  iteration counts, forces within 3e-13 Ha/Bohr and stress within 2e-13 Ha/Bohr^3 of the previous code (summation order).
  `tests/test_stress_components.py` (analytic terms = fixed-(D, E) finite differences to 1e-9) passes.
- **Effect (laptop, 16 atoms):** forces + stress 34.2 s -> 3.8 s.

## D-035: Symmetrised-vs-unsymmetrised cross-check pinned to one mesh (regression from D-027) (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`); the failure is on `main` as well (not caused by D-031 to D-034).
- **Finding:** the first full `make check` after D-027 failed `test_symmetry_forces_stress_fd_rotation_permutation_and_validation`:
  at 80 Ry the unsymmetrised and symmetrised (IBZ) Si runs differ by 24.6 meV in free energy (tolerance 0.65 meV); forces
  and stress agree. Diamond's non-symmorphic translations (1/4, 1/4, 1/4) require N divisible by 4: with the SIESTA mesh
  criterion (default since D-027) the plain run gets 18^3 and the symmetry-commensurate one 20^3, so the two runs compare
  different meshes. With the legacy criterion both get 24^3, which is why the test passed before D-027. Same numbers on
  `main` and on the branch (-147.10680 / -147.13136 eV).
- **Change:** the test sets `mesh_criterion = "jsiesta"` for this cross-check and asserts that the plain and commensurate
  meshes are equal. No production code change.
- **Consequence for users:** with the default criterion, a symmetrised run of a non-symmorphic crystal can use a finer
  mesh than the same unsymmetrised run (SIESTA itself does not symmetrise the mesh); compare such runs on one mesh.

## D-036: CUDA rhoofd/vmat on the cached host plan (P1 of `known_bottlenecks.md`) (2026-11-21)
- **Status:** Accepted (branch `perf/bottlenecks`); validated on one A100 (Snellius job 29555653, revision `4b72090`,
  jax 0.12.1, CUDA 12.6): `tests/test_phase3_cuda.py` (GPU vs CPU to 1e-11, discrete adjoint to 1e-12, end-to-end SCF
  and observables) passes on the plan path and on the legacy kernel (`JSIESTA_CUDA_GRID_LEGACY=1`), 11 passed each; the
  Libxc meta-GGA test skips because that build has no Libxc. JUnit files and log: `reports/perf/`. Confirmed by job
  29559809 (revision `5af4442`): 17 passed on the plan path (with `tests/test_eigensolver.py`), 11 on the legacy path.
- **Change:** `cpp/include/jsiesta/grid_plan.hpp` exposes the CPU plan cache of `grid_ffi.cpp` (orbital values per
  atom image and grid point, dense atom-pair DM blocks, block-to-edge maps) as `get_flat_grid_plan`. The CUDA `rhoofd`
  and `vmat` handlers copy their (small) inputs to the host, get the cached plan, upload it once per geometry (device LRU of
  two) and contract with one warp per grid point: `rhoofd` without atomics (lanes over the block entries, shuffle
  reduction), `vmat` with `atomicAdd` on consecutive block entries, then a gather to the edges. The edge-parallel kernel
  remains the fallback (meta-GGA, backward modes, plans without the atom-block form, device memory short) and can be forced
  with `JSIESTA_CUDA_GRID_LEGACY=1` for A/B runs.
- **Effect (A100, Si supercells, `reports/perf/jsiesta_a100_perf_*.json`):** one SCF iteration 5.18 s -> 0.051 s at
  16 atoms, 9.45 s -> 0.072 s at 32 and 35.5 s -> 0.293 s at 128 (100-130x); 0.487 s at 216 and 1.87 s at 512 atoms (of
  which the dense solve 0.97 s). Against SIESTA as measured in the scaling study (non-exclusive nodes, assessment A6
  still open) the A100 iteration is now 1.6x (16 atoms) to 7.5x (512) faster than 18 ranks and 1.4-1.8x faster than
  192 ranks. Forces + stress on the GPU are still slow (150 s at 128 atoms; the backward uses the edge kernel). Same-job
  A/B at 64 atoms (job 29559809): `rhoofd` 9.44 s -> 0.047 s, `vmat` 8.20 s -> 0.068 s, iteration 17.7 s -> 0.117 s
  (152x); at 8 atoms the iteration is 0.0128 s. `vmat` (atomics) is now the largest kernel.
- **Effect (A100, job 29589348, Si supercells):** forces + stress at 64 atoms 76.1 s -> 7.98 s (PBE) and 265.5 s ->
  9.05 s (r2SCAN); at 8 atoms 10.4 s -> 1.16 s and 35.0 s -> 1.31 s. Grid backward stage at 64 atoms 68.0 s -> 0.14 s
  (PBE) and 257.2 s -> 0.76 s (r2SCAN). Kernels at 16 atoms, edge kernel vs plan in the same job: `rhoofd` backward
  17.5 s -> 0.028 s (620x), `tauofd` backward 47.7 s -> 0.053 s (900x). The KB projector forces on the host (7.0 s at
  64 atoms) are now 88 % (PBE) and 77 % (r2SCAN) of the force time.
- **Compile-time evidence (ptxas, sm_80):** edge kernel Modes 0/1 148/162 registers and a 1712-byte stack frame per thread,
  Mode 2 236 registers and 6.4 kB, Mode 5 255 registers, 18 kB and spills (assessment F3); new plan kernels 56-90 registers,
  no stack.
- **Known limits:** `vmat` sums with atomics, so its last bits vary from run to run (the old `vmat` was deterministic, the
  old `rhoofd` was not); the GPU backward (forces) still uses the edge kernel; the plan path needs the host plan's atom-block
  form (`n_atoms^2 * n_shifts <= 6.4e7`, raised from 4e6 so that the CPU and GPU fast paths reach about 1500 atoms with
  27 shifts; the dense pair table costs 4 bytes per slot, at most 256 MB) and fits within the memory XLA leaves
  free (`XLA_PYTHON_CLIENT_MEM_FRACTION`).

## D-037: CUDA tauofd/vmat_tau (meta-GGA SCF kernels) on the cached host plan (2026-11-22)
- **Status:** Accepted (branch `perf/gpu-forces`); validated on one A100 (Snellius job 29586936, revision `bf77aa8`,
  Libxc 6.2.2): `test_cuda_mgga_grid_and_dfscf_parity` (GPU `tauofd` and `vmat_tau` against the CPU to 1e-11) and
  `test_cuda_mgga_xc_and_end_to_end_scf_parity` pass, with the rest of `tests/test_phase3_cuda.py` (12 passed).
- **Effect (A100, same job, 16 Si atoms, r2SCAN):** `tauofd` 21.1 s -> 0.015 s, `vmat_tau` 17.5 s -> 0.021 s against the
  edge kernel (`JSIESTA_CUDA_GRID_LEGACY=1`); one SCF iteration 43.2 s -> 0.132 s. 64 atoms: 0.473 s per iteration.
- **Why:** for meta-GGA production runs the SCF iteration also calls `tauofd` and `vmat_tau` (Modes 3 and 4), which
  still used the edge kernel of D-036's diagnosis (191-202 registers, 6.4 kB stack per thread). On the laptop CPU they
  cost 2.5-3x `rhoofd` each at 8 Si atoms.
- **Change (`cpp/cuda/rhoofd_vmat.cu`):** the device plan can carry the orbital gradients of the host plan
  (`get_flat_grid_plan(..., need_grad=true)`, the arrays the CPU `tauofd`/`vmat_tau` already use). The D-036 kernels are
  templated on the number of components: `tau_s(p) = 1/2 sum_ab sum_c d_c phi_a^T D_s,ab d_c phi_b` and
  `V_tau,s,ab += dvol/2 V_tau,s(p) sum_c d_c phi_a d_c phi_b^T`, the same algebra and factors as the CPU plan path.
  The device LRU keeps two plans, so the value plan (`rhoofd`, `vmat`) and the gradient plan (`tauofd`, `vmat_tau`)
  of a meta-GGA SCF step stay resident together. Fallback to the edge kernel as before.
- **Compile-time evidence (ptxas, sm_80):** the twelve plan kernels (`rhoofd`/`vmat` x 1, 2, 4 spin components x 1 or 3
  orbital components) use 48-80 registers and no stack.
- **Known limits:** the gradient plan stores four arrays per orbital value instead of one, and a meta-GGA run keeps
  both plans on the device (five units of value storage). A value request could reuse a resident gradient plan; not
  done yet. The meta-GGA backward (Mode 5) is still the edge kernel.

## D-038: Forces backward (rhoofd and tauofd) on the cached plan, CPU meta-GGA and GPU (2026-11-22)
- **Status:** accepted (branch `perf/gpu-forces`). CPU verified locally; GPU validated on an A100 in Snellius job
  29589348 (revision `81890c1`): all 12 tests of `tests/test_phase3_cuda.py` pass, including
  `test_cuda_grid_and_dfscf_parity_and_adjointness`, `test_cuda_mgga_grid_and_dfscf_parity` (GPU vs CPU to 1e-11) and
  both end-to-end observables tests (PBE and Libxc r2SCAN01).
- **Why:** GPU forces + stress were 75 s at 64 Si atoms against 0.12 s per SCF iteration, because both backward modes
  (Mode 2 `dfscf_grad`, Mode 5 `tau_dfscf_grad`) still used the edge kernel. On the CPU the meta-GGA backward was the
  single-threaded generic loop with an edge-hash lookup per orbital pair: 17.0 s of the 21.4 s r2SCAN forces at 8 atoms.
- **Change (host plan and CPU, `cpp/src/grid_ffi.cpp`):** the host plan can store orbital Hessians (`need_hess`,
  implies gradients; part of the cache key). The CPU backward fast path of D-034 now covers the meta-GGA too: per atom
  pair `R_a = sum_b w_ab grad phi_b`, `f_a = 1/2 H_a R_a` and the mirrored b-side term, the same terms as the generic
  loop. `get_flat_grid_plan` exports the Hessians (`FlatGridPlan::has_hess`, `img_h**`).
- **Change (GPU, `cpp/cuda/rhoofd_vmat.cu`):** `plan_dfscf_kernel<NS, TAU>`, one warp per grid point. The pair terms
  are regrouped per atom image X (a-side of the blocks (X, Y) plus b-side of the blocks (Y, X)), so each image's force
  is reduced once per grid point; `d_dm` by atomics on the block entries (as `vmat`), `d_pos` by atomics per image,
  `d_cell` reduced in shared memory per thread block. Mode 2 uses the gradient plan (shared with `tauofd`), Mode 5 the
  Hessian plan.
- **Physics unchanged (CPU):** SCF + forces + stress against the previous library: Si PBE bitwise identical; Si r2SCAN
  forces within 5.6e-15 Ha/Bohr, stress 3.3e-16 Ha/Bohr^3; spin-polarised Co hcp r2SCAN forces within 2.6e-13 Ha/Bohr,
  stress 3.3e-14 Ha/Bohr^3 (summation order). `test_tauofd_vmat_tau_adjoint_and_tau_core_fd` (backward vs finite
  differences, nspin 1/2/4) and `test_mgga_scf_forces_and_stress_vs_finite_differences` pass.
- **Effect (laptop CPU, 8 Si atoms, r2SCAN):** `tauofd` backward 17.0 s -> 1.36 s; forces + stress 21.4 s -> 4.5 s
  (warm plan; the first call per geometry also builds the Hessian plan).
- **Compile-time evidence (ptxas, sm_80):** new backward kernels 121-134 registers, no stack; old Mode 2 236 registers and
  6.4 kB stack, Mode 5 255 registers, 18 kB stack and spills.
- **Known limits:** atomics make the last bits of GPU forces vary between runs (as `vmat`); the Hessian plan stores ten
  arrays per orbital value, so a meta-GGA force call on the GPU holds up to two large plans (device LRU of two).

## D-039: LDA/GGA exchange-correlation on the device when Libxc is compiled in (2026-11-22)
- **Status:** accepted and A100-validated (branch `perf/gpu-forces`, job 29590887 on `ef44c1a`): all 20 CUDA tests pass,
  including the 8 cases of `test_cuda_builtin_xc_pointwise_matches_cpu` (device kernel vs CPU Libxc), `test_cuda_xc_parity`
  and the end-to-end observables tests.
- **Why:** with Libxc compiled in, `XcEvalCudaImpl` copied the grid to the host and called Libxc for every functional,
  PBE included: Hartree + XC took 0.094 s of the 0.200 s PBE iteration at 64 Si atoms on the A100 (job 29589348), and the
  device kernel (`xc_eval_cuda_kernel`) was only used without Libxc. The device kernel could not simply be switched on:
  its PBE correlation used the original PW92 digits, while Libxc's `GGA_C_PBE` uses `PW_MOD` (A = 0.0310907, 0.01554535,
  0.0168869), a relative difference of about 1e-5 in the correlation energy, and its density floors differed from Libxc's.
- **Change:** one host/device header, `cpp/include/jsiesta/xc_semilocal.hpp` (`jsiesta::xc::eval_semilocal_xc_point`),
  replaces the two copies of the dual-number kernel in `cpp/src/xc_ffi.cpp` (CPU build without Libxc) and
  `cpp/cuda/rhoofd_vmat.cu`. Parameters follow the Libxc ids that `xc_ffi.cpp` calls: `LDA_C_PW` (12, original digits and
  fz20 = 1.709921) for LDA_PW92, `PW_MOD` for PBE and PBEsol correlation. The thresholds follow Libxc too: each part
  floors its inputs at its own density threshold (1e-15 exchange and LDA correlation, 1e-12 PBE correlation), clamps
  `sigma_ud`, screens empty spin channels in exchange, and unpolarised input is evaluated in total n and sigma with the
  wrapper's output mapping. `XcEvalCudaImpl` now evaluates ids 1, 2, 10 and 11 on the device; the host Libxc copy remains
  for A/B runs (`JSIESTA_CUDA_XC_LIBXC=1`). New C entry point `jsiesta_xc_eval_builtin` runs the same arithmetic on the
  host for testing.
- **Physics:** `test_builtin_xc_kernel_matches_libxc` (LDA, LDA_PW92, PBE, PBEsol; nspin 1 and 2; 20000 points from
  1e-11 to 20 a.u., reduced gradients up to 3): energy density within 1.3e-14 relative, v_rho within 5e-13 relative, and
  the v_sigma error times sigma within 6e-15 of e_xc. A CPU build without Libxc now gives the Libxc PBE energies (before,
  about 1e-5 relative in the correlation energy).
- **Effect (A100, job 29590887, PBE, 64 Si atoms, A/B in the same job):** Hartree + XC 0.096 s (host Libxc,
  `JSIESTA_CUDA_XC_LIBXC=1`) -> 0.0006 s (device kernel); one SCF iteration 0.199 s -> 0.103 s. At 8 and 16 atoms the
  Hartree + XC stage is now 0.3 ms (was 12 and 24 ms in job 29589348).
- **Known limits:** meta-GGA XC (`XcEvalMggaCudaImpl`) still evaluates Libxc on the host; custom `LIBXC-<x>+<c>` specs use
  that route as well.

## D-040: Basis pressure in eV, and the basis optimiser checked against SIESTA (2026-11-22)
- **Status:** accepted (branch `perf/gpu-forces`).
- **Bug:** `EV_PER_BOHR3_PER_GPA` in `jax_siesta/species/basis_opt.py` held 6.7979e-5, which is 1 GPa in Ry/Bohr^3 (SIESTA's
  `units_codata2018.f90`: `GPa = 6.79786e-5`, energies in Ry), used as eV/Bohr^3. The p V term of the basis enthalpy was
  therefore 13.6x too small and every optimisation ran at 1/13.6 of the requested pressure (0.2 GPa acted as 0.015 GPa).
  Found by comparing with SIESTA's `BASIS_ENTHALPY` for the same basis: SIESTA's p V = 0.963 eV, jsiesta's 0.071 eV. The
  existing test (smaller volume at 5 GPa than at 0.2 GPa) holds with either constant.
- **Fix:** the constant is SIESTA's `GPa / eV` (9.2489e-4 eV/Bohr^3); `test_basis_pressure_unit_matches_codata_and_siesta`
  checks it against CODATA 2018 and SIESTA's printed pressure.
- **Effect (Si bulk, Si.tm2.nrl.psml, PBE, DZ 3s/3p, four cut-off radii, 0.2 GPa, Nelder-Mead 60 evaluations,
  `scripts/basis_opt_vs_siesta.py`):** with the old constant the radii ran to 7.5/3.6 (3s) and 9.5/4.4 Bohr (3p); with the
  fix the optimum is 6.03/3.35 (3s) and 7.14/3.81 Bohr (3p).
- **Check against SIESTA (same explicit `PAO.Basis` block in both codes, start, optimum and +-0.25/+-0.5 Bohr line scans of
  each radius, 18 bases):** the free energies differ by a near-constant 16-41 meV per 2-atom cell (mean 28 meV). The
  enthalpy landscapes agree: curvature along each radius within 3 %, position of the line minimum within 0.05 Bohr
  (SIESTA's minima lie 0.135, 0.136, 0.004 and 0.127 Bohr from jsiesta's optimum, jsiesta's own 0.137, 0.124, 0.056 and
  0.121), and the enthalpy gain start -> optimum is -99 meV (jsiesta) and -85 meV (SIESTA). So a basis optimised with
  jsiesta is near-optimal in SIESTA; the 60-evaluation optimum itself is about 0.13 Bohr from the line minima (budget).
- **Cost:** 12-24 s per jsiesta evaluation (laptop CPU, PAO generation + two-centre + SCF) against 1.5-1.7 s for SIESTA on
  this 2-atom cell.
- **Not covered:** polarisation shells, soft-confinement and charge parameters, multi-species bases; a comparison with
  SIESTA's own simplex optimiser.

## D-041: KB projector terms (V_KB assembly, energy, forces, stress) in a threaded C++ kernel (2026-11-22)
- **Status:** accepted and A100-measured (branch `perf/gpu-forces`, scaling job 29594601 on `f7313a9`: 25 CUDA tests pass, 1 meta-GGA Libxc test skipped because that build has no Libxc).
- **Why:** the KB projector forces (`_kb_forces_and_stress`) took 7.0 s of the 8.0 s A100 forces + stress at 64 Si atoms
  (88 %, job 29589348) and about 0.11 s per atom on every machine, because they ran on the host as a NumPy loop over the
  384 KB shell instances with large fancy-index temporaries, `np.add.at` and a `searchsorted` per orbital pair (about 24 M
  pairs at 64 atoms). The V_KB assembly in the two-centre set-up used the same loop.
- **Change:** `cpp/src/kb_three_center.cpp`, `jsiesta_kb_three_center` (C ABI, called through
  `jax_siesta.integrals.two_center.kb_three_center_native`). Links are sorted by (shell, orbital, shift, m); for each link
  group of a row it forms `W_m = sum_c D(mu, nu_c, t_r - t_c) P_c,m` over the groups of the same shell (pattern edge by
  binary search in the row's sorted keys), then the energy `E_k sum P W`, the force `2 E_k sum dP W` on the orbital's atom
  with the reaction on the projector atom, and the stress (force times bond vector). Rows are split into contiguous
  ranges per thread (`OMP_NUM_THREADS`), each thread writes only its own rows' V_KB entries and keeps private force and
  stress sums added in thread order, so the result is deterministic. The NumPy loop stays for spin-orbit shells
  (nspin 8) and for libraries built without the kernel.
- **Physics unchanged:** V_KB bitwise identical to the NumPy assembly (Si supercells); KB energy, forces and stress within
  1.4e-13 Ha, 8e-15 Ha/Bohr and 1.3e-17 Ha/Bohr^3 at 64 atoms (nspin 1 and 2); full observables against the previous code:
  energies identical, forces within 2.6e-13 Ha/Bohr, stress within 3.3e-14 Ha/Bohr^3 (Si PBE, Si r2SCAN, Co r2SCAN).
  New test `test_native_kb_kernel_matches_numpy_reference` (displaced Si + Co cell, l = 0-2, unequal tables, nspin 1 and 2).
- **Effect (laptop CPU, 8 threads, 64 Si atoms):** KB forces + stress + energy 7.3 s -> 0.30 s (25x); two-centre set-up
  7.1 s -> 5.9 s (the rest of the set-up is the overlap integrals); 8 atoms 1.1 s -> 0.035 s. Co r2SCAN observables case
  50.6 s -> 36.9 s.
- **Effect (A100 node host, PBE, job 29594601 against job 29590887):** KB stage at 64 atoms 7.54 s -> 0.24 s; forces +
  stress 0.31, 0.40, 0.59, 0.96, 1.71 and 2.62 s at 8, 16, 32, 64, 128 and 216 atoms (64 atoms: 8.3 s before; SIESTA
  PostSCF 1.06 s on 18 ranks, 0.29 s on 192). The largest stage is now the two-centre derivatives (0.32 s at 64 atoms).

## D-042: Device grid plan reuses a richer cached plan and evicts before giving up (2026-11-22)
- **Status:** accepted and A100-validated for the evict-and-retry part (job 29607477 on `18cb66a`: 25 CUDA tests pass; 512-atom PBE forces + stress 546 s -> 10.1 s). The cache-key part (below) is CPU-verified and awaits an A100 run.
- **Why:** in scaling job 29594601 the 512-atom PBE forces took 546 s, of which 540 s in the grid backward, while 216
  atoms took 0.34 s. The backward needs the plan with orbital gradients (4 arrays of 385 M values for 512 Si atoms,
  13 GB); it was uploaded next to the cached value plan of the same geometry (3.8 GB) in the 40 % of device
  memory that JAX leaves free (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.6`). The upload failed and `get_device_grid_plan`
  returned no plan without a message, so the edge kernel ran.
- **Change:** in `cpp/cuda/rhoofd_vmat.cu`, a cached plan with gradients (or Hessians) now serves requests that need
  less, so a value request after the backward does not upload a second copy. When an upload fails, the cached plans are
  dropped and the upload is retried once. If it still fails, one warning on stderr gives the plan size and the free
  device memory. `JSIESTA_CUDA_PLAN_VERBOSE=1` prints the size of every upload.
- **Cache key:** job 29607477 showed the value plan being uploaded again after the gradient plan, because the cache key
  of `GridKernelPlan` included the gradient and Hessian flags, so the "richer plan" check never matched. The inputs are
  now hashed once (`grid_plan_input_hash`) and the flags folded in last (`grid_plan_cache_key`). The device looks for the
  requested variant and then the richer ones, before building the host plan.
- **Effect (A100, job 29607477, PBE):** 512 atoms: forces + stress 10.1 s (grid backward 3.6 s including the 13.0 GB
  plan upload, two-centre 2.8 s, KB 1.9 s), against SIESTA PostSCF 15.8 s (18 ranks) and 1.5 s (192). Plan sizes logged
  with `JSIESTA_CUDA_PLAN_VERBOSE=1`: 3.81 GB values only, 13.04 GB with gradients (385 M orbital values); 216 atoms
  1.28 and 4.39 GB.
- **Physics:** none; the plan arrays and kernels are unchanged, and a value-only request reads the same `vals` array from
  a gradient plan.
- **Known limits:** if the gradient plan alone does not fit (meta-GGA backward with Hessians at 512 atoms, about 23 GB),
  the edge kernel still runs, now with the warning. A streamed or chunked plan would remove that limit.

## D-043: Stream the device grid plan from the host when it does not fit (2026-11-23)
- **Status:** accepted and A100-validated (streaming: job 29607988; host memory: job 29608548).
- **Why:** the cached grid plan stores every orbital value (and gradient, and for the meta-GGA backward Hessian) per
  grid point. At 512 Si atoms that is 3.8 GB for values, 13.0 GB with gradients and about 23 GB with Hessians, against
  the 16 GB JAX leaves free on a 40 GB A100. When the plan did not fit, the code fell back to the edge kernel, which is
  two orders of magnitude slower (546 s against 10 s for the PBE backward in jobs 29594601 and 29607477). The r2SCAN
  backward at 512 atoms and anything much larger than 512 atoms would always fall back.
- **Change:** a third mode between the resident plan and the edge kernel. Images and values are stored in grid-point
  order, so a range of grid points is one contiguous slice of every array. A streamed plan keeps only the index arrays on
  the device (image offsets, atom-pair block table, block-edge maps) and the host plan alive; each call copies, chunk by
  chunk, the images and only the value arrays that kernel reads, into one set of buffers, and launches the same kernels
  on the chunk. The kernels (`plan_rhoofd_kernel`, `plan_vmat_kernel`, `plan_dfscf_kernel`) take a grid-point range and
  base offsets for the image and value arrays; the resident plan is the one-chunk case. Order of attempts: resident,
  resident after evicting the cache, streamed, edge kernel (with a warning). The chunk budget is half the free device
  memory. Environment: `JSIESTA_CUDA_PLAN_STREAM` (unset automatic, 1 always streamed, 0 never),
  `JSIESTA_CUDA_PLAN_CHUNK_MB` (budget) and `JSIESTA_CUDA_PLAN_CHUNK_VALS` (values per chunk, for tests).
- **Physics:** none; the same kernels on the same arrays. Results differ from the resident plan only through the order
  of atomic additions. GPU gate: `test_cuda_grid_and_dfscf_parity_and_adjointness` and
  `test_cuda_mgga_grid_and_dfscf_parity` now run with the plan resident and streamed (20000 values per chunk, so the
  16^3 test mesh is split into many chunks), against the CPU at 1e-11 (values) and 1e-10 (gradients).
- **A100 job 29607988 (`18cb66a` + this change):** all 22 CUDA tests pass with Libxc built in (no skips), including
  both grid tests with the plan streamed in many chunks. 512 Si atoms, PBE: plan resident, SCF iteration 1.79 s and
  forces + stress 6.46 s (10.1 s in job 29607477; the flag-free cache key of D-042 removed the second value-plan upload:
  grid backward 3.6 -> 1.2 s). Plan forced to stream (1 chunk of 3.7 GB for values, 2 of up to 8.2 GB with
  gradients): iteration 3.37 s, forces + stress 9.5 s, so about 0.8 s per 3.8 GB copied (about 5 GB/s from pageable
  memory). r2SCAN at 216 atoms: all three plans resident (1.28, 4.39 and 10.59 GB), forces + stress 5.6 s. r2SCAN at
  512 atoms was killed by the host out-of-memory handler (97 GB of the 120 GB of the job) while building the host plan
  with Hessians.
- **Host memory (same change):** the host plan kept every per-entry record (96 bytes per orbital value at a point) next
  to the per-image arrays, the build held a second copy while scattering them, the per-image arrays grew one image at
  a time (up to twice their size while growing), and the cache kept the value and gradient plans of a geometry next to
  its Hessian plan. Now the entries are counted in a first sweep and written in place in a second (same order, results
  identical), the per-image arrays are sized exactly before filling, the per-entry records are freed once the atom-block
  plan exists (only the generic path without atom blocks reads them), a cached plan that stores more arrays serves a
  request that needs fewer, and cached plans that store fewer arrays are dropped before a richer one is built. Measured
  at 64 Si atoms, r2SCAN with forces (`JSIESTA_GRID_PLAN_VERBOSE=1`): plans of 0.46, 1.61 and 3.92 GB kept, 3.48 GB of
  per-entry records during each build; the cache ends at 3.92 GB in one plan, against about 16 GB in three plans
  before, and the build peak is about 7.4 GB.
- **A100 job 29608548 (r2SCAN, 512 Si atoms, forces):** 22 CUDA tests pass. Host plans of 3.67, 12.90 and 31.36 GB kept
  (27.86 GB of per-entry records during each build), the cache holding one plan at a time; peak resident memory of the
  job 36.5 GB (97 GB and killed in job 29607988). The value and gradient plans are resident on the device; the plan with
  Hessians (31.5 GB) streams in 4 chunks of up to 8.2 GB. Forces + stress 20.1 s (grid backward 7.4 s, grid forward
  4.4 s, fresh grid 4.1 s, two-centre 2.7 s, KB 1.6 s); SCF iteration 5.6 s; first SCF call with compilation 165 s.
- **Known limits:** each streamed call copies its part of the plan over PCIe (pageable host memory, one buffer set, no
  overlap of copy and kernel), about 5 GB/s on the A100 node. The host plan must fit in host memory; the per-entry
  records are 96 bytes whatever the plan stores, so even a value plan needs them briefly. Value offsets are `int32`, so a plan is limited to 2^31 orbital values (about
  2800 Si atoms with this basis at 100 Ry).

## D-044: Page-locked host plan and copy/kernel overlap for streamed grid plans (2026-11-23)
- **Status:** accepted and A100-validated (job 29610921: 24 of 24 CUDA tests).
- **Why:** a streamed plan (D-043) copied each chunk from pageable host memory with the kernels waiting, about 5 GB/s on
  the A100 node: forcing the 512-atom PBE plan to stream raised the SCF iteration from 1.79 s to 3.37 s and the forces
  from 6.5 s to 9.5 s (job 29607988), and the r2SCAN 512-atom backward streams 31.5 GB per call.
- **Change:** when a streamed plan is created, its host arrays (images and the value arrays it serves) are page-locked
  in place with `cudaHostRegister` and released when the plan is dropped, so the chunk copies are asynchronous DMA with
  no staging copy. The chunks go through two device buffer sets: the copies run on one non-blocking copy stream per
  process, the kernels on the call stream, and events order them (chunk i waits for its copy; the copy into a buffer set
  waits for the kernels of the chunk that used it two steps earlier), so the copy of chunk i + 1 overlaps the kernels of
  chunk i. The chunk budget (half the free device memory) is split over the two sets. A range another plan already
  registered counts as pinned. `JSIESTA_CUDA_PLAN_PIN=0` and `JSIESTA_CUDA_PLAN_OVERLAP=0` switch the two parts off;
  if page-locking fails the copies stay pageable (still correct). Sub-buffers are 256-byte aligned.
- **Physics:** none; same kernels and chunks as D-043. GPU gate: the two grid parity tests now run resident, streamed
  (pinned, overlapped) and streamed without either, each against the CPU.
- **Effect (A100 job 29610921, 512 Si atoms, same job, plan forced to stream):** PBE without pinning or overlap: SCF
  iteration 2.50 s, forces + stress 8.25 s (grid backward 2.23 s); with both: 2.39 s and 7.01 s (grid backward 1.43 s,
  fresh grid and grid forward 0.84 -> 0.61 s and 0.81 -> 0.56 s). r2SCAN (Hessian plan streamed in 8 chunks of up to
  4.1 GB): forces + stress 14.8 s, grid backward 3.9 s, against 20.1 s and 7.4 s in job 29608548 (other node). The
  resident PBE iteration is 1.79 s, so streaming the 3.8 GB value plan twice per iteration still costs about 0.6 s: it
  is one chunk, so nothing overlaps, and the copy itself is the limit. Peak host memory 37.6 GB with page-locking.
  The pageable run here (2.50 s per iteration) is faster than in job 29607988 (3.37 s) on another node.
- **Known limits:** page-locking costs time once per plan (once per geometry), and the pinned memory is not swappable.
  Streaming stays copy-bound: the kernels at 512 atoms are shorter than the copies they overlap.

## D-045: Consolidated release repository (2026-11-23)
- **Status:** accepted.
- **Why:** the development repository grew study scripts, cluster job scripts, presentations and per-machine paths
  next to the engine. A pushable repository should hold the engine, its tests, its documentation and the decision
  record, and nothing tied to one person's machines.
- **Change:** `main` of the development repository was fast-forwarded to `perf/gpu-forces` (D-031 to D-044) and
  exported into a new repository with one initial commit. Removed from the release: `scripts/` (scaling, profiling and
  Snellius job scripts, the O-2 strain studies of D-021, the basis comparison of D-040), `presentations/`,
  `pilots/reclat*` and `examples/`; they remain in the development repository at commit `ea4b882`, where the log
  entries that name them can be followed. Moved to `docs/design/`: `IMPLEMENTATION_PLAN.md`, `PLAN.md`,
  `IMPLEMENTATION.md`, `EVIDENCE.md`, `known_bottlenecks.md`, `bottleneck_assessment_plan.md` (references updated;
  excluded from the Sphinx build). `tests/external_refs.toml` now lists every key with an empty default; per-machine
  paths go in `tests/external_refs.local.toml` or `JSIESTA_<KEY>`. Local file links and user paths were removed from
  the design documents and the work log. `matplotlib` and its dependencies were dropped from `requirements-dev.txt`
  (only the removed plotting script used them). README rewritten for the engine.
- **Portability fixes found by testing the fresh tree:** the knowledge-graph test required the SIESTA documentation
  index (`indexes/default/current/docs.db`), a git-ignored local build, so a fresh clone failed it. The index is now
  the external reference `siesta_doc_index` (`JSIESTA_SIESTA_DOC_INDEX`, also read by `kg/build_kg.py`, which takes
  `--legacy-db`); the legacy-provenance assertions moved to `test_knowledge_graph_links_legacy_siesta_routines`,
  skipped without the index. `check_staleness` counted test results recorded at a commit as current when the tree has
  no HEAD (no git, or no commit yet); it now reports them as stale.
- **CI:** `.github/workflows/ci.yml` runs ruff, mypy and the documentation build (Doxygen 1.18.0, pinned because the
  Doxyfile treats warnings as errors; Sphinx `-W`) on pushes and pull requests, and publishes the HTML on GitHub Pages
  from `main`. The physics tests stay local (`make check`): they need the compiled library, Libxc and the SIESTA
  references. Checked locally: the documentation builds from a clean tree without the compiled library.
- **Physics:** none; the engine and kernels are byte-identical to `ea4b882` except for docstring paths to the moved
  design documents.

## D-046: Compile once per array shape, not once per geometry (2026-11-23)
- **Status:** accepted (branch `perf/fixed-costs`); measured on the A100 (job 29629429: the 26 CUDA and compilation
  tests pass).
- **Why:** `run_scf` built its compiled functions as closures over the geometry (positions, neutral-atom density,
  packed basis, overlap), so every new geometry re-traced and recompiled them even with unchanged shapes: 2.2-2.6 s
  for a 2-atom cell on the laptop, about 2 s at 64 atoms and 9 s at 512 on the A100 (from the scaling jobs). A
  persistent cache could not hit either. The first call of a process also made about 400 small compilations of
  one-off array operations run outside any compiled function (initial density matrix, seed potential, the whole force
  evaluation): 13 of the 16 s of compilation for that cell. (The geometry-step rows of the decks assumed the
  compilation was paid once; it was not.)
- **Change:** the SCF's compiled functions (overlap transform, solve, grid Hamiltonian and energies, the seed
  Hamiltonian, the per-iteration bookkeeping) and the force evaluation's grid stages (fresh grid pass, grid-energy
  forward pass with its pullback, backward pass) are module-level `jax.jit` functions that take every geometry-dependent
  array as an argument; only shapes, spin mode, functional, dispersion choice and the symmetry engine (static by
  identity) are static. The eigensolver accepts the Bloch gather tables and the real-arithmetic flag precomputed once
  from the concrete pattern (`bloch_assembly_plan`), so the pattern can be a traced argument without losing the gather
  assembly or the real path. The custom derivatives of the grid kernels carry their packed buffers as residuals instead
  of closures, so the compiled forward pass can return its pullback. The initial density matrix goes through the
  compiled solve; the on-site Zeeman seed is vectorised NumPy. `jax_siesta.core.compilation.enable_compilation_cache`
  (opt-in, `JSIESTA_COMPILATION_CACHE`) points JAX's persistent cache at a directory with zero thresholds, so the many
  short compilations are cached too.
- **Effect (laptop, Si 2 atoms, SCF + forces):** first call 397 compilations, 16.6 s of compile time -> 43, 3.6 s;
  with a warm persistent cache 0.5 s. A new geometry with the same shapes: 4 compilations and 3.7 s -> none and 0.9 s.
  64 atoms (6 SCF iterations + forces, together with D-047): 84.3 s -> 38.9 s for the first geometry, 65.9 s -> 37.8 s
  for the second.
- **Effect (A100, job 29629429, with D-047; 6 SCF iterations + forces):** Si 64 PBE 39.5 s -> 17.3 s for the first
  geometry (9.7 s with a warm persistent cache), 19.7 s -> 6.7 s for a displaced second geometry; Si 64 r2SCAN
  50.3 s -> 15.7 s and 32.2 s -> 10.3 s; Si 512 PBE 182 s -> 98 s (69 s warm), 139 s -> 65 s. With a warm cache the
  first and second geometries cost the same, so no compilation is left per geometry. At 512 atoms the remaining
  second-geometry cost (pattern 16 s, SCF 23 s, forces 19 s) is set-up and work, not compilation; it is not broken
  down yet.
- **Physics:** none. Energies equal to 6e-14 eV (the initial solve is now compiled instead of eager), forces to 1e-17
  Ha/Bohr; SCF, forces, symmetry, mixer, Harris, meta-GGA/SOC and stress-component tests unchanged (57 passed).
  New `tests/test_compilation.py`: a second geometry with the same shapes compiles nothing; the cache is opt-in.

## D-047: Threaded host set-up and threaded host Libxc (2026-11-23)
- **Status:** accepted (branch `perf/fixed-costs`); measured on the A100 (job 29629429).
- **Why:** after D-046 the fixed cost of a geometry is host work, all single-threaded: the grid plan build, the
  overlap/kinetic and KB-overlap integrals (one loop over orbital pairs that recomputed the solid harmonics of the same
  atom-pair vector for every orbital pair, and spline tables built one shell pair at a time), the sparse pattern
  (NumPy sorts over all edges and their transposes), and for meta-GGA the host Libxc call (one thread over all grid
  points).
- **Change:** `cpp/include/jsiesta/threading.hpp` (thread count from `OMP_NUM_THREADS`, `parallel_ranges`,
  `run_threads`) replaces the private helpers of the grid and KB kernels. Grid plan: the per-entry sweep runs on atom
  ranges with per-thread counters whose prefix sums keep the serial order; image grouping runs on point ranges with
  exact per-point offsets; a plan beyond the `int32` offsets keeps the generic representation instead of overflowing.
  Two-centre S/T and KB overlaps: spline tables built in parallel over shell pairs, orbital pairs (links) in parallel
  ranges, solid harmonics recomputed only when the vector changes. Pattern: shift indices by a lookup table instead of
  `searchsorted`, transposed shift codes by arithmetic, used shifts by `bincount` (no copy of all transposed shifts).
  Libxc (LDA/GGA and meta-GGA host paths, used by the CPU build and by the GPU's meta-GGA route): grid-point ranges per
  thread, each with its own Libxc handles.
- **Effect (laptop, 8 threads, 64 Si atoms):** two-centre 6.35 s -> 2.52 s; first value-plan build and `rhoofd`
  5.60 s -> 3.82 s; pattern 1.89 s -> 1.30 s (512 atoms: 17.9 s -> 13.3 s); r2SCAN Libxc evaluation on 72^3 points
  0.197 s -> 0.076 s (spin-unpolarised), 0.366 s -> 0.147 s (polarised).
- **Effect (A100 node, job 29629429, first geometry):** two-centre 6.23 s -> 1.96 s (64 atoms), 24.7 s -> 7.95 s (512
  atoms); pattern 1.68 s -> 1.42 s and 18.9 s -> 16.5 s. Energies identical to the previous build to 1e-12 Ha.
- **Physics:** none. Overlap, kinetic and their derivatives, V_KB, the neutral-atom pair energy, the grid density and
  the plan gradients are bitwise identical to the previous build at 64 atoms; the sparse patterns are identical at 8, 64
  and 512 atoms; the r2SCAN energy density and potentials are bitwise identical.
- **Known limits:** the pattern builder is still NumPy (13 s at 512 atoms on the laptop, 16 s on the A100 node: sorting and the transpose
  search over 12.7 M edges); a C++ builder would remove most of it.


## D-048: One host grid plan per geometry, built without a serial zero fill (2026-11-23)
- **Status:** accepted (branch `perf/fixed-costs`); measured on the A100 (jobs 29634256, 29635520, 29635599).
- **Why:** a stage breakdown of a second Si 512 geometry (job 29634256, 64.8 s for pattern, two-centre, 6 SCF
  iterations and forces) found 21.3 s in the host grid plans: the SCF built the plan of orbital values (7.9 s), the
  forces then built the plan with gradients of the same geometry (10.0 s), plus 3.4 s of uploads. Timing the phases of
  a build (job 29635520) put 4.8 s of either build in one step: `std::vector::resize` zero-filling the per-entry array
  (27.9 GB at 512 atoms) on one thread, just before the threaded fill sweep overwrites every element. The image arrays
  were zero-filled serially in the same way.
- **Change:** the per-entry array and the image arrays use an allocator that leaves trivially constructible elements
  uninitialised (`PlanVec` in `cpp/src/grid_ffi.cpp`); each thread of the image fill zeroes its own value range before
  writing it. The host plan cache records the richest variant (gradients, Hessians) requested per system and grid (atom,
  orbital, shell and radial-point counts, mesh shape); a plainer request for a geometry not yet cached builds that
  variant, so in a loop over geometries the SCF builds the plan the forces will need and the forces find it in the
  cache (a cached plan that stores more arrays already matched a plainer request). The first geometry of a process
  still builds both. The verbose plan logs (`JSIESTA_GRID_PLAN_VERBOSE`, `JSIESTA_CUDA_PLAN_VERBOSE`) report build and
  upload times.
- **Effect (A100 node, 18 threads):** value-plan build at 512 atoms 8.29 s -> 3.29 s, gradient plan 10.31 s -> 3.89 s;
  at 64 atoms 1.00 s -> 0.39 s and 1.26 s -> 0.48 s. Second geometry (6 SCF iterations + forces): Si 512 PBE 64.8 s ->
  52.6 s (SCF 23.0 s -> 19.1 s, forces 19.1 s -> 9.2 s); Si 64 PBE 6.7 s -> 5.1 s; Si 64 r2SCAN builds one plan with
  Hessians instead of two plans (7.1 s).
- **Physics:** none. Densities and plan gradients are bitwise identical to the previous build; energies identical to
  1e-12 Ha; 26 CUDA and compilation tests (A100) and 55 grid, SCF, force, stress and meta-GGA tests pass.
- **Known limits:** in a process that alternates systems of the same shapes with and without forces, the plainer runs
  build the richer plan (more host memory, about 20 % more build time). At 512 atoms the sparse pattern (17 s) is now
  the largest per-geometry item, then the host two-centre set-up and force terms (11 s) and the 13 GB gradient-plan
  upload (2.7 s).

## D-049: Basis optimisation: reuse the symmetry set-up and the radial tables, faster projection, k-shift fix (2026-11-24)
- **Status:** accepted (branch `perf/basis-opt`); measured on the laptop and on the A100 (jobs 29639602, 29639684).
- **Why:** a profile of `BasisEnthalpyObjective` (Si, 2 atoms, 8 parameters, Nelder-Mead) gave 6.0 s per evaluation, of
  which 3.0 s rebuilt the symmetry set-up of an unchanged structure (space group, closed pattern, projection table in
  Python), 1.0 s went to the irreducible two-centre path (Python orbit bookkeeping), 0.5 s to the neutral-atom pair
  table (NumPy, 16 M `sin` per species pair), 0.2 s to symmetry projections run as a scatter (`segment_sum`, 15 ms each
  on the CPU), and 8 recompilations per evaluation, because each new engine object changed the static key of the
  compiled SCF. With several training structures (SiC, DZP, 3 lattice constants) the radial spline tables were rebuilt
  for each structure although they depend only on the radial functions. Without symmetry the objective (and
  `run_case`) dropped `k_shifts` and sampled an unshifted mesh: 2.1 eV off the symmetric result at 2x2x2 for Si.
- **Change:** `NativeSymmetrySetupCache` (`symmetry/engine.py`) keeps the structure part (space group, IBZ k-mesh,
  commensurate mesh, permutations) and the last 8 engines keyed by orbital layout and distance-cutoff pattern
  (`same_edges`); a reused engine is the same object, so nothing recompiles. The projection table is stored as padded
  rows (ELL) and applied as a gather and a row sum in a compiled function (20x faster than the scatter). The
  neutral-atom density table is the threaded C++ `jsiesta_na_density_table` (same trapezoid rules; 2e-14 Ha from the
  NumPy version), its Python cache capped at 64 entries. The C++ S/T and KB-overlap entry points keep the radial tables
  of the last 4 sets of radial functions and build pair tables on first use; `R^L` and the k weights are hoisted out of
  the inner loop of `build_pair_splines` (bitwise identical). The objective evaluates the two-centre integrals of the
  symmetric path with the full threaded evaluator on the closed pattern (faster than the irreducible path: 0.68 s vs
  1.13 s for Si DZP, 0.95 s vs 5.6 s for 16 atoms; equal to 1e-14). `k_shifts` reach the full-zone mesh in the
  objective and in `run_case`.
- **Effect:** Si 2 atoms (symmetric, laptop): 6.0 s -> 0.51 s per evaluation (0.36 s on the A100). SiC DZP, 3 lattice
  constants, 100 Ry, 4x4x4 shifted k, per evaluation on one A100 node share (18 cores): jsiesta 1.86 s on the GPU
  (symmetric; 1.94 s full zone), 5.0 s on the 18 CPU threads; SIESTA with the same `PAO.Basis` (3 runs) 23.8 s on 1 rank,
  26.1 s on 18 ranks. On the laptop the same evaluation went from 6.8 s to 4.5 s. The 64-atom two-centre set-up went
  from 2.27 s to 1.37 s.
- **Physics:** none beyond the k-shift fix. Enthalpies of the symmetric objective identical to 6 decimals; S, T, their
  derivatives, V_KB, E_NA and the densities of the 64-atom check bitwise identical; 66 symmetry, two-centre, SCF, force
  and basis tests and `make check` pass (158 passed; one earlier `make check` run crashed once in `numpy.linalg.solve`
  inside the rVV10 test and did not reproduce in two reruns).
- **Tried and dropped:** starting each evaluation's SCF from the previous converged density matrix: 8.0 -> 7.4
  iterations at `d_tol` 1e-5, none at 1e-6 (the neutral-atom start is already as good).
- **Known limits:** with symmetry, a new neighbour set still costs the Python set-up (about 15 s for SiC DZP, 54756
  edges) and a recompilation; for basis optimisation on the GPU the full-zone path is as fast and its first evaluation
  is 7 s instead of 33 s. The host two-centre integrals are now 58 % of a GPU evaluation (1.08 s of 1.86 s).
  `format_pao_basis_block` writes a perturbative polarisation shell as an explicit shell (`n=2 2` for C), which SIESTA
  rejects; SIESTA's form is the `P` flag on the parent shell, which also ties the polarisation cut-off to the parent's
  (the default optimisation space varies it independently). PAO generation from a PSML without semilocal potentials
  solves each radial state by a dense `eigh` (2.1 s per state on the 2398-point grid of the test fixture).

## D-050: Basis optimisation, second round: radial tables, vectorised symmetry set-up, SIESTA polarisation convention (2026-11-24)
- **Status:** accepted (branch `perf/basis-opt`); A100 timing in job 29646494.
- **Why:** after D-049 the radial spline tables of each new basis were most of the two-centre cost (one table per
  shell pair and variant, 615 k spherical Bessel values each, S and T built separately, the Hankel transforms and the
  neutral-atom pair splines serial); a new neighbour set with symmetry cost 6.5 s of Python loops (closed pattern and
  projection table, one iteration per block and operation; 306 s for 16 SiC atoms). Exporting an optimised DZP basis
  to SIESTA failed: `format_pao_basis_block` wrote the perturbative polarisation shell as an explicit `n=2 l=2` shell
  (SIESTA: "PAO 2d with n<n_valence should not be in PAO.Basis"), and the default optimisation space varied the
  polarisation cut-off and confinement, which SIESTA ties to the parent shell (`atom.F`, `POLgen`). Running SIESTA on
  a corrected block showed that the polarisation orbitals themselves differed (overlap 0.95-0.98 with SIESTA's; all
  other orbitals above 0.9998).
- **Change:** radial tables: pairs with the same `r_c1 + r_c2` and `l1 + l2` (so the same R grid and Bessel values),
  including S and T of a pair, are built in one task that computes each Bessel value once; tasks are handed out
  dynamically; the Hankel transforms and the neutral-atom pair splines are threaded (all bitwise identical).
  Symmetry set-up: `build_symmetry_closed_pattern` and `compile_projection_table` work on arrays (all blocks of one
  `(l1, l2)` class per operation, shifts and blocks looked up by integer codes); the closed pattern is identical, the
  projection weights agree to 1e-16. Polarisation, SIESTA convention: a perturbative polarisation shell has no
  optimisation parameters; the generator gives it the parent's first-zeta cut-off and the parent's soft confinement
  (an explicit different value raises `ValueError`); its source term is SIESTA's, `r u_parent / (dr/di)^(3/2)` on the
  logarithmic grid (SIESTA's Numerov recursion takes `-r u_parent` as the source of `g = u / sqrt(dr/di)`); the
  export writes it as the `P n_zeta` flag of the parent shell.
- **Effect:** SiC DZP, 3 lattice constants: two-centre per evaluation 1.28 s -> 0.64 s on the laptop; symmetry set-up
  6.55 s -> 0.59 s (16 atoms: closed pattern 54 s -> 10.5 s, projection table 306 s -> 46 s). On the A100 a steady
  evaluation 1.86 s -> 1.32 s (SIESTA 23.8 s for the same 3 runs), the first one 32.9 s -> 15.5 s. The DZP space of
  SiC has 18 parameters instead of 22. Polarisation orbitals now overlap SIESTA's by 1.00000 with soft confinement
  and 0.9995 without (grid snapping of r_c), C and Si.
- **Physics:** the perturbative polarisation orbitals change (to SIESTA's); everything else unchanged (densities,
  S, T, V_KB, E_NA of the 64-atom check bitwise identical; symmetric objective enthalpies identical to 6 decimals
  before the polarisation change). New test `test_exported_polarised_basis_matches_siesta` (external: SIESTA and
  PseudoDojo) runs SIESTA on the exported block and compares every orbital's cut-off and shape.
- **Known limits:** larger symmetric cells still spend tens of seconds in the projection table (aggregation of many
  entries); the textbook-source polarisation is no longer available.

## D-051: SIESTA restart files: `.XV`, `.DM` and `.nc` in and out (2026-11-23)
- **Status:** accepted; branch `feature/siesta-restart-io`. The exchange with a running SIESTA is not yet measured
  (no SIESTA binary on the development machine); the test that does it is in place and skipped there.
- **Why:** every run started cold, and nothing jsiesta computed could be handed to SIESTA or to tools that read
  SIESTA files. Geometries, density matrices and Hamiltonians now move in both directions.
- **Change:** new `jax_siesta/io/siesta_files.py`. `run_scf` takes `initial_dm` and `initial_h`;
  `run_single_point` and its CLI take `--read-xv`, `--read-dm`, `--read-nc`, `--write-restart`, `--label`;
  `parse_fdf` returns the restart keywords (`SystemLabel`, `MD.UseSaveXV`, `DM.UseSaveDM`, `UseSaveData`,
  `File.DM.Init`, `CDF.Save`, `SaveHS`) under `"io"`. `netCDF4` is an optional dependency (`[netcdf]`), imported
  only when a `.nc` file is touched.
- **Sparsity layout:** a jsiesta edge `(src, dst, T)` is SIESTA's element `(io = src, column = isc * no_u + dst)`
  with `isc = i1 + nsc1 (i2 + nsc2 i3)` and offset `i` or `i - nsc` above `nsc / 2` (`superx`, `linear2pm`). Files are
  written with the smallest odd `nsc` that holds the pattern; SIESTA re-indexes any `nsc` on reading. Reading matches
  elements by `(row, column orbital, offset)`, so another `nsc`, unsorted columns (SIESTA's own files) and a
  different pattern are all handled; unmatched elements are dropped or left zero, as in SIESTA.
- **Files without auxiliary supercell** (Gamma-only SIESTA runs, `nsc = 1`): the stored element is the sum over
  images. The density matrix is replicated to every image (exact at Gamma, where `D(T)` does not depend on `T`;
  SIESTA does the same). The Hamiltonian is put on one image, which keeps `H(Gamma)` only: valid for a Gamma-only
  restart, not for k-point sampling.
- **Spin components** (from `diag3k.F` and its notes): SIESTA's `D^{ss'}(io, jo) = c_{io,s} c*_{jo,s'}` is the jsiesta
  edge value, stored as `(Re uu, Re dd, Re ud, -Im ud, Im uu, Im dd, Re du, Im du)`. SIESTA's
  `H^{ss'}(io, jo) = <jo s|H|io s'>` is the conjugate of the jsiesta edge value with the spins exchanged, so
  `H5, H6 = -Im h^uu, -Im h^dd`, `H7 + iH8 = (h^ud)^*` and `H3 - iH4 = h^ud` of the transposed edge. `H`, `EDM` and `Ef`
  are in Ry in the files.
- **Warm start semantics:** `initial_dm` replaces the cold-start density matrix, is rescaled to the electron count
  (as SIESTA's `normalize_dm`) and symmetry-projected; the first Hamiltonian is `H[D]`, as in a SIESTA restart.
  `initial_h` is the first input Hamiltonian under Hamiltonian mixing; alone, the starting density matrix is the one
  it produces. Under density-matrix mixing `H_in = H[D_in]` always, so `initial_h` only builds `D_in` when no density
  matrix is given. A file with another number of spin components is converted (`convert_spin`).
- **What SIESTA can read:** `.XV` (`MD.UseSaveXV`) and `.DM` (`DM.UseSaveDM`, `File.DM.Init`). SIESTA has no reader
  that restarts from a Hamiltonian, in any format, so the `.nc` file is a restart file for jsiesta and an exchange
  file for tools (sisl, TBtrans-style post-processing), not an input to SIESTA's SCF.
- **Checked (`tests/test_siesta_files.py`):** files written by SIESTA (`Tests/14.FileIO/save_dm.DM`,
  `Tests/15.TDDFT/TDDFT_h2o.{DM,XV}`) are read and written back byte for byte. The spin conventions reproduce a
  literal transcription of `diag3k`'s Hamiltonian assembly and density-matrix extraction for `nspin` 4 and 8 to 1e-10
  (density matrix from jsiesta's own eigensolver). Round trips are exact for `nspin` 1, 2, 4, 8. Bulk Si, 2x2x2
  k-points: a restart from the `.DM` file, from `H`, or from `H` and `DM` of the `.nc` file converges in at most 3
  iterations (cold: more) to the same energy within 1e-7 Ha, under both mixing targets. Outside the suite: sisl 0.20
  reads the `.nc` file and gives `S(k)` to 4e-16, `H(k)` to 2e-12 eV, `Tr[D S] = 8` and the Fermi level.
- **Not checked:** SIESTA reading the jsiesta `.DM`/`.XV`, and jsiesta starting from a SIESTA `.DM`/`.nc` of the same
  system (`test_siesta_reads_jsiesta_files_and_jsiesta_reads_siesta_files`, needs `siesta_bin` and
  `pseudodojo_sr_pbe_dir`; it was written without a SIESTA binary to run it against). The `nspin` 4 and 8 conventions
  rest on the `diag3k` transcription, not on a SIESTA run.
- **Not written:** velocities (zero), the `GRID` group and the radial tables of the `BASIS` group of the `.nc` file,
  `.HSX`, `.TSHS` and `DMHS.nc`.

## D-052: Projection table in row-length buckets, passed to compiled code as an argument; test memory bounded (2026-11-24)

- **Why:** on a 15 GB laptop the test suite was killed by the out-of-memory daemon. FCC Co with spin-orbit coupling
  (1 atom, 48 operations, `test_nspin8_offdiagonal_su2_hamiltonian_and_dm_mixing`) needed more than 8 GB: (i) the
  projection-table set-up of D-050 held every generated `(dst, src, weight)` entry before summing duplicates; (ii) the
  row-padded table of D-049 was 215136 x 528 with 73 % padding (1.3 GB), because with spin-orbit coupling and a cubic
  group the row lengths differ by a factor of six; (iii) the compiled SCF and force functions take the symmetry engine
  as a static argument and read its arrays directly, so each of them baked in a private copy of the table and of the
  grid permutations. Independently, a single-process run of the suite grew by several hundred MiB per SCF test,
  because JAX keeps every compiled function and its constants.
- **Decision:** (i) `_CooAccumulator` sums duplicates while the entries are generated. (ii) `ProjectionTable` stores
  the rows sorted by length in at most 8 buckets of similar length (dynamic programming over the distinct lengths,
  fewest buckets with at most 15 % padding); applying it is one gather and row sum per bucket and a final gather
  `row_pos`, still without a scatter. Uniform tables keep a single bucket. (iii) `NativeSymmetryEngine.jit_arrays`
  and `bound`, with `symmetry_jit_arrays` and `bind_symmetry` in `core/protocols.py`: the five compiled functions
  receive the table and the grid permutations as the argument `sym_arrays`. (iv) `tests/conftest.py` drops JAX's
  caches after a test once the process is above 1.5 GB (`JSIESTA_TEST_RSS_CLEAR_MIB`).
  `test_mgga_ibz_symmetry_vs_full_bz` keeps the Si case only: the agreement across spin modes is the subject of
  `test_ibz_symmetrized_vs_full_bz_unsymmetrized_parity`, and the meta-GGA part (symmetrising tau) does not depend on
  the spin mode.
- **Effect (laptop CPU):** projection, single bucket -> buckets, same result to 2e-16: Si bulk (48 operations)
  1.17 -> 0.87 ms; Co hcp collinear 1.22 -> 1.11 ms; Co hcp spin-orbit 3.04 -> 2.84 ms; FCC Co spin-orbit
  190 -> 54 ms with 113.6 M -> 34.6 M stored entries. FCC Co spin-orbit: resident memory after the set-up
  1.6 -> 0.8 GB, SCF from more than 5 GB (killed) to about 1 GB. The R2SCAN test: 236 s -> about 9 s.
- **Not measured:** the GPU, compilation time and end-to-end SCF time.

## D-053: User interface: `jsiesta` command for FDF inputs, `Calculation`/`Results`, sectioned documentation with tutorials (2026-11-24)

- **Why:** the code could only be driven through `jax_siesta/testing/run_case.py` and JSON case files, by composing
  five stage calls by hand, with a basis taken from SIESTA `.ion` files. The documentation site was one page of
  theory notes, one of logs and one flat list of every module. A SIESTA user had no way to run an input file, and a
  new user no place to start.
- **Decision:**
  (i) *Package `jax_siesta/app`* (no new physics): `Calculation` (inputs; `from_fdf`, `from_structure`,
  `with_structure`, `with_config`, `run`), `Results` (eV / Ang properties, `eigenvalues_ev`, `band_structure`,
  `to_dict`), `BandStructure`, `make_structure`; `report` (SIESTA-style log with prefix `jsiesta:`); `outputs`
  (`.FA`, `.EIG`, `.bands` in SIESTA's record layouts, `.XV`/`.DM`/`.nc` through `io.siesta_files`, `.json`);
  `basis` (pseudopotential lookup incl. `SIESTA_PS_PATH`, `%block PAO.Basis` reader, `build_species`); `cli`
  (`jsiesta [in.fdf] [--pseudo-dir] [--out-dir] [--check]`, also `python -m jax_siesta` and standard input; exit
  status 0 / 1 not converged with `SCF.MustConverge` / 2 input error). `pyproject.toml` installs the `jsiesta`
  script; `make venv` installs the package in editable mode.
  (ii) *`parse_fdf` rewritten on a tokenizer* (`tokenize_fdf`: `%include`, `%block X < file`, `;` comments, first
  definition wins as in SIESTA). New keywords: `LatticeParameters`, coordinate-format aliases, `DM.InitSpin`
  (default: every atom +1 when spin-polarised, as SIESTA starts polarised), legacy spin flags, k-grid
  displacement, `SCF.DM.Tolerance`/`DM.Tolerance`, `SCF.H.Tolerance`, `SCF.FreeE.Tolerance`, `MaxSCFIterations`,
  `NetCharge`, `DFTD3`, `PAO.BasisSize`/`EnergyShift`/`SplitNorm`/`SplitNormH`, `PAO.Basis`, `User.Basis`,
  `BandLines`, `SCF.MustConverge`, and the extensions `JSiesta.UseSymmetry`, `JSiesta.Dispersion`. Labels that are
  neither interpreted nor known print options are returned in `"unused"` and reported. **Behaviour changes of
  `parse_fdf`:** defaults now follow SIESTA where the keyword means the same (`XC` LDA/CA instead of PBE,
  `MeshCutoff` 300 Ry instead of 150, `PAO.EnergyShift` 0.02 Ry); the first definition of a label wins (it was the
  last); a non-diagonal k-grid, an unknown `Spin`, coordinate format or occupation function raise instead of
  being ignored. SCF tolerances and the mixer keep jsiesta's defaults.
  (iii) *Small additions to the stages:* `run_scf(callback=)` (one record per iteration, read-only);
  `observables.band_energies` (eigenvalues at arbitrary k-points, all spin modes); `default_basis_spec` accepts
  `SZ`..`QZ` with `P`/`nP` (was SZ, DZ, DZP) and `generate_species_from_psml` takes `energy_shift_ha` and
  `split_norm` for size names; `jax_siesta.__version__`.
  (iv) *Documentation:* Sphinx site in six sections with hand-written introductions: Getting started, User guide (8
  pages incl. an FDF keyword reference and a page of differences from SIESTA), Tutorials, API reference (11 Python
  sections + C++ grouped by purpose, fragments generated by `docs/conf.py` from `API_SECTIONS`; a package without
  a section fails the build), Theory, Development (status, decisions, work log and diagrams as separate pages).
  Tutorials are "percent" scripts in `docs/tutorials` converted and executed by `make tutorials` (jupytext +
  nbclient) and rendered by myst-nb without re-execution, since the CI has no compiled library. `examples/` holds
  three inputs and the PseudoDojo `nc-sr-04_pbe_standard` PSML files for H, C, O, Si (CC BY 4.0, attribution in
  `examples/pseudos/README.md`); the repository's own PSML fixtures are synthetic and unsuitable for tutorials.
- **Effect (laptop CPU, 8 threads, PseudoDojo PBE, basis generated from the PSML files):**
  `jsiesta` on `examples/`: Si bulk DZP 4x4x4 150 Ry 9.5 s wall (5.1 s inside `run`), H2O 4.4 s, O2 triplet 5.4 s
  (total moment 2.000); peak memory below 0.9 GB.
  Si: symmetry on/off energies equal to 2e-9 eV (8 vs 64 k-points); indirect gap 0.57 eV at 0.85 Gamma-X;
  a0 = 5.461 Ang and B0 = 93.9 GPa from a Birch-Murnaghan fit (32^3 mesh, 6x6x6), zero of the stress pressure at
  5.457 Ang (5.4621 vs 5.4617 with a 48^3 mesh).
  Identities in `tests/test_app_interface.py` (6 pass, 14 s, 0.8 GB): eigenvalues vs a dense SciPy solution of the
  Bloch problem 1e-8 eV; Fermi occupations sum to N; force vs central difference of the energy 1.1e-5 eV/Ang (H2,
  200 Ry); file round trips; restart from `.DM` in fewer iterations; exit codes.
  Basis generation from PseudoDojo files takes under 1 s per species (15 s or more for the synthetic fixtures,
  which lack semilocal potentials and take the dense-eigensolver path).
- **Found on the way:**
  *Hydrogen split norm.* H2 with DZP and the default split norm 0.15 has its minimum at 0.777 Ang (TZ2P 0.771),
  against 0.750 for converged PBE. With `PAO.SplitNormH 0.5` (SIESTA's recommendation) it is 0.748 Ang and the
  energy 0.24 eV lower. The generator route and the loader route with the same orbitals agree (0.7780 vs
  0.7782 Ang, total energy within 4 meV), so this is the basis, not the generator's potentials. The keyword is
  supported; the default is unchanged (SIESTA's is also `PAO.SplitNorm`).
  *Mesh noise with ONCV pseudopotentials.* Si with one atom displaced: the force changes by 0.02 eV/Ang between
  150 and 200 Ry and the pressure by 0.2 GPa between 300 and 400 Ry; egg-box amplitude 3.7 meV (60 Ry) and
  0.9 meV (150 Ry) per cell; H2O at 250 Ry has a net force of 0.08 eV/Ang. For H2 at 80 Ry the force differs from
  the finite difference of the energy by about 1e-3 eV/Ang for any step (1e-5 at 200 Ry).
  *Self-overlap of generated orbitals* is 1 + 1e-4 (Si DZP): the radial functions are normalised on the
  logarithmic grid and then tabulated on a uniform one.
  A shifted Monkhorst-Pack grid on the fcc primitive cell breaks the symmetry (0.017 eV/Ang forces in perfect Si
  without symmetry); the examples use unshifted grids.
- **Not checked:** no SIESTA binary on this machine. `test_same_fdf_input_in_siesta_and_jsiesta` (same `.fdf` and
  PSML in both codes, each generating its DZP basis; tolerances 0.1 eV and 0.03 eV/Ang are estimates) has never
  run. The `.FA`, `.EIG` and `.bands` layouts follow the SIESTA sources (`iofa`, `ioeig`, `bands.F`) and have not
  been compared with SIESTA-written files or read by `gnubands`/sisl. Spin-orbit runs with a natively generated
  basis, meta-GGA runs through the new interface, `User.Basis` with a real `.ion.xml`, `CDF.Save` through the
  command, and the GPU were not run. The automatic polarisation shell follows the generator's rule (highest `l`
  of the valence configuration), which may differ from SIESTA's for elements with d or semicore valence states.
  The O2 binding energy of the solutions notebook (7.67 eV, converged PBE about 6.2 eV) is reported there with
  the two effects known to raise it (superposition error, spherical atom), not separated.


## D-054: Single-precision eigensolver with a double-precision correction: measured, not adopted (2026-11-24)

- **Why:** from 512 Si atoms the dense solve is half of an A100 SCF iteration (`known_bottlenecks.md` 9.1). The
  literature (Katbashev et al., J. Chem. Phys. 163, 132501 (2025); Khadatkar and Motamarri, J. Chem. Phys. 159, 031102
  (2023)) reports 1.5-2x from single precision on GPUs. Tested before touching the solver.
- **Measured (one A100, Snellius job 29663197, JAX 0.12.1, best of 3, standalone script, no jsiesta code):** symmetric
  matrix with a known spectrum and known eigenvectors, modelled on the orthogonalised Hamiltonian of bulk Si in DZP
  (2/13 of the states in a valence band 0.45 Ha wide, gap 0.02 Ha, the rest up to 3.5 Ha; 300 K). `f32` is
  `jnp.linalg.eigh` in `float32`; `+rq` adds `float64` Rayleigh quotients (one product); `+oa` adds one
  Ogita-Aishima refinement step in `float64` (four products), rotating only resolved pairs (`|E_ij| < 1e-3`).

  Seconds for `eigh` in f64, `eigh` in f32, f32+rq and f32+oa, then the speed-up of the last three:
  832 orbitals 0.0113, 0.0100, 0.0102, 0.0107 (1.13, 1.11, 1.06);
  1664 orbitals 0.0289, 0.0253, 0.0260, 0.0281 (1.14, 1.11, 1.03);
  2808 orbitals 0.0906, 0.0647, 0.0674, 0.0762 (1.40, 1.34, 1.19);
  6656 orbitals 0.684, 0.531, 0.563, 0.664 (1.29, 1.21, 1.03);
  13000 orbitals 3.89, 2.56, 2.79, 3.52 (1.52, 1.39, 1.11).
  Errors at 13000 orbitals (f64 / f32 / f32+rq / f32+oa): density matrix, largest element 4e-15 / 8e-7 / 8e-7 / 5e-8;
  electron count 1e-13 / 1e-3 / 1e-3 / 1e-3 (of 4000; it follows the 6e-6 loss of orthonormality, which the capped
  refinement does not remove); band energy from the eigenvalues 0 / 2e-4 / 7e-8 / 7e-8 Ha. The uncapped
  Ogita-Aishima step made the vectors worse (closely spaced eigenvalues), hence the cap.
- **Decision:** not adopted. The gain on the solve is 1.1-1.5x, which is at most about 10 % of the iteration at 512
  atoms and about 25 % at 1000 atoms, and it costs a density matrix accurate to 1e-6 or a correction that returns
  most of the time.
- **Not checked:** real jsiesta matrices and an SCF run to convergence; metals (the capped refinement does not correct
  partially occupied, closely spaced states); k-points (complex matrices); the CPU. One `float32` product at 13000
  orbitals took 0.033 s against 0.229 s in `float64` (tensor cores are a possible cause; its accuracy was not
  measured), so a purification in `float32` built on products could be faster than `eigh`; this was not tested.
- **Data:** `reports/perf/job29663197/` (script, job file, output, JSON; the directory is not under version control).

## D-055: Libxc 5.1 to 7.x: feature tests instead of a version test, and two guards for 7.1 (2026-11-24)

- **Why:** hybrid functionals read their parameters from Libxc, and the code did not compile with Libxc 7: it
  assumed `xc_hyb_type()` for major version 7, an interface of the development line that was not released (7.0.0 and
  7.1.2 keep `XC_FAMILY_HYB_*`, `xc_hyb_exx_coef` and `xc_hyb_cam_coef`).
- **Decision:** `cpp/include/jsiesta/libxc_compat.hpp` classifies functionals by the macros of the header
  (`libxc_semilocal_family`, `libxc_is_hybrid`). CMake honours `LIBXC_ROOT` before any other Libxc and prints the
  version. New queries `jsiesta_libxc_version` and `jsiesta_libxc_hybrid_coef`. Two findings with 7.1.2:
  (i) PBE-type correlation returns NaN derivatives when the total density gradient is exactly zero while the spin
  gradients are not (opposite spin gradients); `guarded_sigma_ud` in `xc_ffi.cpp` keeps the total at 1e-12 of the
  spin gradients. (ii) Below 1e-9 a.u. 7.1.2 differs from 6.2.2, 7.0.0 and the built-in kernels by up to 1.4e-11
  (energy) and 1.1e-10 (potential) relative, consistent with a more accurate `log(1 + x)` in PW92; the tolerance
  of `test_builtin_xc_kernel_matches_libxc` is 100 times looser in that range only.
- **Effect (laptop):** `tests/test_phase1_grid_xc.py` and `tests/test_mgga_soc.py`: 31 passed, 1 skipped with each
  of 6.2.2, 7.0.0 and 7.1.2; functional metadata identical for the three. The guard leaves the 7.0.0 energy of the
  test density unchanged to all 16 digits.
- **Not checked:** the SIESTA parity tests with Libxc 7 (no SIESTA binary on this machine); Libxc 5.x; the GPU
  build.

## D-056: Hybrid functionals by Gaussian fits of the orbitals (NAO2GTO), first version (2026-11-24)

- **Why:** request to support hybrid functionals following the HONPAS paper (Shang et al., Comput. Phys. Commun.
  254, 107204 (2020)). Plan, assessment of the paper and stage table: `docs/design/HYBRID_FUNCTIONALS_PLAN.md`.
- **Decision:** the method of the paper is adopted (fit of the radial functions with Gaussians, analytic four-centre
  integrals, exchange matrix on the sparse pattern with Schwarz and density screening, truncation of `P` and `K`
  to the pattern); its MPI master/worker distribution is not (threads over bra shell pairs). Components:
  `xc/functional.py::exact_exchange_spec` (alpha, beta, omega from Libxc; names `HSE06`, `PBE0`, `B3LYP`); the
  Libxc route evaluates a hybrid through the kernel of its semilocal family (it went to the LDA kernel before);
  `hfx/nao2gto.py` (fit); `cpp/src/eri.cpp` (own McMurchie-Davidson engine, shells of real solid harmonics up to
  `l = 4`, kernels `1/r` and `erfc(omega r)/r`); `cpp/src/hfx.cpp` (lattice sums); `hfx/exchange.py`
  (`Nao2GtoExchange`, protocol `ExactExchange`). In the SCF the exchange matrix joins the density-dependent
  Hamiltonian and its energy the exchange-correlation energy of each step, so the Kohn-Sham and Harris
  bookkeeping is unchanged. Full-range hybrids are refused for crystals (the lattice sum over the orbital-range
  supercell is adequate for the short-range kernel only). Forces and stress are returned as NaN with
  `forces_available = False`. PySCF is a test-only dependency.
- **Effect (laptop, 8 threads), integrals:** against PySCF/libcint, all shell types to `l = 3` and two with
  `l = 4`, three kernels, three geometries, agreement 1e-10 (`tests/test_eri.py`).
- **Effect, exchange matrix:** `K[P]` of water (DZP, 23 orbitals) against PySCF for the same Gaussians and density
  matrix agrees to 1e-9 for the HSE06 kernel and a mixed kernel (`tests/test_hfx.py`). `K` of a unit cell equals
  `K` of its 2x1x1 supercell (1e-11); symmetry and linearity hold.
- **Effect, SCF:** HSE06 for a hydrogen chain with 4 k-points equals the doubled cell with 2 k-points to 2e-6 eV;
  Kohn-Sham, in-flight and Harris energies agree at convergence (`tests/test_hfx_scf.py`). Water (DZP, 100 Ry):
  gap 8.24 eV (PBE), 10.55 eV (HSE06), 11.37 eV (PBE0); 25 s against 5 s for PBE. Bulk Si (single-zeta, 4x4x4
  k-points, 4 Gaussians, tolerance 1e-6): gap on the mesh 1.98 eV (PBE) and 2.51 eV (HSE06); 118 s for 5
  iterations, 15 s per exchange build (516 504 quartets, 240 microseconds of thread time each).
- **Effect, tolerances (bulk Si, single-zeta):** screening 1e-6 against 1e-12 changes `E_x` by 0.7 meV per cell and
  `H_x` by at most 0.3 meV; 1e-5 by 4 and 7 meV. Fit residual 1 to 2.5 % of the orbital norm for 5 to 8 Gaussians
  (H, O, Si DZP); `E_x` of Si moves by +69 meV (3 Gaussians) and -25 meV (5) relative to 4, per two-atom cell: the
  fit is not converged.
- **Not checked:** HONPAS (no binary; `test_hse06_silicon_against_honpas` is a skipped placeholder), so the SCF
  results have no external reference; the truncation to the pattern; DZP bulk Si (cost); symmetry-reduced runs;
  the GPU build (the exchange runs on the host there); memory for larger cells (every shell pair of every image
  stores its Hermite expansion).
- **Open:** forces and stress (Stage 7), `nspin` 4 and 8 and periodic full-range exchange (Stage 8), performance
  (Stage 9: permutation symmetry, incremental builds, sparse Hermite coefficients; the hybrid route also computes
  an unused kinetic-energy density because all Libxc ids go through the meta-GGA route).

## D-057: Forces and stress of the exact exchange (2026-11-24)

- **Why:** Stage 7 of `docs/design/HYBRID_FUNCTIONALS_PLAN.md`; D-056 returned NaN forces for hybrids.
- **Decision:** derivative integrals from two kinds of derivative expansions of a shell pair
  (`make_shell_pair_mode`): with respect to the first centre (neighbouring Cartesian powers) and with respect to a
  translation of the pair (shift of the Hermite index); both go through the unchanged `eri_quartet`. The quartet
  sum is symmetric under the exchange of the orbitals of each pair and of the pairs, so one derivative per quartet
  gives the force (factor 4) and, with the pair-translation derivative, the strain derivative
  (`jsiesta_hfx_gradient`, `Nao2GtoExchange.forces_and_strain_derivative`). The integrals are contracted with the
  two density-matrix blocks on the fly. The Pulay part needs nothing new: the energy-density matrix is built from
  the eigenvalues of the Hamiltonian with the exchange matrix. `StaticObservableEvaluator` adds the term; NaN
  forces for hybrids are gone (`forces_available` now only says whether forces were requested).
- **Effect (laptop):** derivative integrals against fourth-order differences of the integrals: 5.6e-11 relative
  (shells to `l = 3`, three kernels). `E_x` at fixed density matrix, triclinic periodic cell and water: forces
  within 1e-6 to 7e-9 Ha/Bohr of central differences, strain derivative within 2e-8 to 5e-10 Ha, net force 1e-15.
  Complete HSE06 calculations against differences of the free energy: force on H in water 4.254661 against
  4.253432 eV/Ang (PBE at the same mesh: 4.509672 against 4.507678); stress of a hydrogen chain -0.0611738 against
  -0.0611633 eV/Ang^3 (PBE: -0.0624571 against -0.0624438). The mesh limits both functionals equally.
- **Not checked:** HONPAS forces; symmetry-reduced runs with a hybrid; the cost for a realistic system (six integral
  evaluations per quartet, once per calculation); the screening of the gradient uses the Schwarz bounds of the
  undifferentiated integrals, which is not a rigorous bound for the derivatives.

## D-058: Hybrid functionals for non-collinear spin and spin-orbit coupling; full-range hybrids in periodic systems (2026-11-25)

- **Why:** Stage 8 of `docs/design/HYBRID_FUNCTIONALS_PLAN.md`. Hybrids were limited to `nspin` 1 and 2, and
  PBE0/B3LYP to isolated systems.
- **Decision, spin:** `H^{ss'}_x = -K[P^{ss'}]` for the four spin blocks. The kernels are unchanged (they never
  assumed a symmetric density matrix): `matrix_and_energy` sends six real matrices (real and imaginary parts of
  `uu`, `dd`, `ud`), and the gradient eight (real and imaginary parts of the Pauli components, which are
  symmetric and antisymmetric, the two cases for which one derivative per quartet stands for four). The exchange
  matrix of `uu` and `dd` has an imaginary part without spin-orbit coupling, so with a hybrid the Hamiltonian of
  `nspin = 4` is complex; `_trace_dm_h` includes the imaginary parts of the diagonal blocks, and Hamiltonian
  mixing mixes them (six real channels) instead of keeping the spin-orbit part of `H0` fixed.
- **Decision, full range:** the lattice sum over the density matrix on the sparse pattern is finite, so it is
  used as it is, without a correction for the long-range tail. It is refused when the density matrix repeats
  within the pattern, that is when the translations of the pattern along a direction span as many cells as the
  k-point mesh has divisions (`build_exact_exchange` takes `k_grid`). The blanket refusal for periodic systems
  is gone. The screened kernel is not restricted (its error from repeated values is the usual finite-size error).
- **Effect (laptop), spin:** `K` of a matrix without symmetry against PySCF, 1e-9 relative. Random spinor density
  matrix in a triclinic periodic cell: collinear limit equals `nspin = 2` (1e-13), energy invariant and matrix
  covariant under an SU(2) rotation (1e-12), `dE = Re Tr[dP^dagger H_x]` (1e-9), forces and strain derivative
  against central differences 2e-8 Ha/Bohr and 1e-10 Ha. SCF: two iterations of HSE06 in two spin frames agree to
  3e-11 eV (8e-5 eV when the imaginary part of `H_x` is dropped); Co atom with HSE06, `nspin` 2 against 4,
  1e-9 eV; Co atom with spin-orbit coupling, two moment directions, 1e-7 eV. Stress of a non-collinear H3
  triangle with LDA0 against strain differences of the free energy: 0.0022887 against 0.0022925 eV/Ang^3
  (3.8e-6); Slater exchange through the same Libxc route without exact exchange deviates by 2.5e-6, and the
  exchange term at the converged density matrix by 1e-9.
- **Effect, full range:** PBE0 for a hydrogen chain, one cell with six k-points against two cells with three,
  equal to 1e-15 eV. Error of truncating density matrix and exchange matrix to the pattern, measured as the
  change of `E_x` per cell when the pattern range is doubled (single-zeta basis, three Gaussians, PBE density
  matrix, 8x8x8 k-points; script and output in `reports/perf/hfx_truncation/`): Si 0.14 meV (HSE06) and 2.1 meV
  (PBE0); diamond 1.5 and 8.3 meV; H2 chain 0.03 and 0.2 meV. The PBE0 values still move by 0.3 to 0.5 meV
  between 1.5 and 2 times the range. With repeated values (hydrogen chain, pattern extended across the vacuum
  with one k-point) the PBE0 `E_x` went from -4.0 to -14.5 eV for four times the range, HSE06 from -3.17 to
  -3.39 eV and converged: this is the case that is refused.
- **Found on the way (not changed):** (1) the non-collinear GGA route is not variational: PBE, `nspin = 4`, H3
  triangle, stress against strain differences 3e-4 eV/Ang^3 at a 0.2 Ang mesh and 8.5e-5 at 0.1 Ang; LDA 4e-9;
  collinear PBE 3.5e-6. (2) The mixers are not covariant under a rotation of the spin axes: PBE energies of two
  frames agree exactly after two iterations and differ by 2.6e-3 eV after three; converged energies agree.
  (3) Co atom with spin-orbit coupling and HSE06 at an electronic temperature of 0.005 Ha: energy converged to
  1e-7 Ha but the Hamiltonian residual stays at 2e-5 Ha for 150 iterations, in all channels, with either mixing
  target; it converges in 34 iterations at 0.02 Ha. (4) A central-difference step of 1e-3 Ang in the fixed-density
  force test had an error of 3e-7 Ha/Bohr for the larger spinor matrices; the step is now 2.5e-4 Ang.
- **Not checked:** an external reference for a non-collinear or periodic full-range hybrid SCF (PySCF with
  periodic boundary conditions was considered and not set up); full-range hybrids for small-gap systems and
  metals, where the truncated sum is not expected to be valid; self-consistent effect of the truncation (the
  measurement is at a PBE density matrix); symmetry-reduced runs with a hybrid; forces of a non-collinear hybrid
  against energy differences (only the stress, because of the egg-box error of the H3 test); a crystal with
  spin-orbit coupling; the cause of item (3). SIESTA-format Hamiltonian and density-matrix files of `nspin = 4`
  hold four real components, so the imaginary part of the diagonal blocks is not written or read back.

## D-059: Hybrid SCF compared with HONPAS (2026-11-25)

- **Why:** the hybrid SCF had no external reference (D-056 to D-058 rest on PySCF for the integrals and the
  molecular exchange matrix, and on identities). A HONPAS build became available
  (`~/Work/codes/siesta-honpas/bin/siesta-honpas`, SIESTA 5 based, PSML, Libxc 7).
- **Decision:** `test_hse06_silicon_against_honpas` replaces the placeholder (key `honpas_bin`). The two codes are
  made to evaluate the same functional. jsiesta reads the orbitals HONPAS writes (`User.Basis T`, `.ion.xml`).
  HONPAS reads the Gaussian fit of jsiesta in `%block NAO2GTO` (same convention, exponent and coefficient of
  `r^l exp(-a r^2)`), keeps the numerical orbitals outside the exchange (`HFX.UseFittedNAOs false`; its default
  replaces them by the fits in every term), and runs with `HFX.FarField false` and its four tolerances at 1e-8.
  A PBE run of each code gives the difference that exists without a hybrid; the test compares the change from PBE
  to HSE06 and the exact-exchange energy.
- **Effect (measured, Si2 with one atom displaced, SZ, 3x3x3 k-points, 100 Ry, 3 Gaussians per shell):**
  exact-exchange energy -10.754616 eV against -10.754892 eV (0.28 meV); total energy -224.035794 against
  -224.030403 eV, of which 5.6 meV is the PBE difference (neutral-atom term, D-025), so the hybrid adds 0.24 meV;
  hybrid part of the largest force 0.046163 against 0.046370 eV/Ang; band extrema over the mesh within 4 meV
  (PBE: 3e-5 eV), gap 1.967 against 1.971 eV. The test takes 400 s here, 330 s of them in HONPAS on one core.
- **Finding, stress of HONPAS:** HONPAS prints -0.155 eV/Ang^3 (trace/3) for this case, jsiesta -0.0761.
  `nao2gto_hfx_force.F90` contains no stress. The central difference of the HONPAS total energy for a lattice
  constant changed by 0.5 % up and down is -0.0767 eV/Ang^3. The stress of jsiesta is the derivative of the energy to the level
  at which the PBE stresses of the two codes agree (6e-4 eV/Ang^3); the hybrid stress printed by HONPAS is not.
- **Finding, pairs beyond the cut-off radius:** jsiesta lists shell pairs by the cut-off radii of the orbitals,
  HONPAS by the extent of the Gaussians (`HFX.GaussianEPS`). Scaling the radii of the pair list in jsiesta by 1.3
  changes the exchange energy by -1.6 meV and the matrix by at most 0.4 meV (3 Gaussians, whose tails are long).
  This is of the size of the 0.28 meV difference in the energy; it does not explain 4 meV in the bands.
- **Not checked:** the origin of the 4 meV band differences (candidates not tested: `HFX.TruncateDM`, the
  pair lists, the screening of HONPAS); other systems, basis sizes with d shells, spin, PBE0, more Gaussians;
  the HONPAS default mode (fitted orbitals everywhere), which is a different functional; forces at tolerances
  tighter than 1e-8.

## D-060: Exchange build and gradient: shared integrals, shared derivative tables, incremental builds (2026-11-25)

- **Why:** Stage 9. For the case of D-059 one exchange build took 42 s and the gradient 199 s on the laptop
  (8 threads), against about 30 s per build for HONPAS on one core; with 5 Gaussians a build took over 5 minutes.
- **Decision 1, each integral once:** `(ab|cd)` serves up to eight contributions `K[x,y] += P[z,w] (xz|yw)`. The
  loops over (bra pair, block of `K`, ket pair) are unchanged; for each item the images under the eight orderings
  that exist as items are found (`find_images`), the first in a fixed order of the keys computes the integral and
  applies all of them. Nothing is assumed about the symmetry of `P`. The screening uses the largest density-matrix
  block of the images. In the gradient the four orderings within the bra and within the ket are shared: the
  derivative with respect to the second centre is the pair-translation derivative minus that of the first.
- **Decision 2, one pass for the six derivative integrals:** the Hermite integrals and their contraction with the
  ket do not depend on the Hermite coefficients of the bra, and the six derivative expansions of a pair have the
  same primitives. `eri_quartet_multi` does the pass once and one final contraction per expansion.
- **Decision 3, incremental builds:** `Nao2GtoExchange(incremental=True)` (set by `build_exact_exchange`) applies
  the kernel to the change of the density matrix since the previous call, with 0.1 times the screening tolerance,
  and builds in full again after 8 steps. Off by default for direct use of the class.
- **Effect (measured, case of D-059, i7-10510U, 8 threads, tolerance 1e-8):** build 42.3 -> 7.1 s (shell quartets
  computed 4.57e6 -> 0.85e6), on one core 22 s; gradient 199 -> 62.8 s (shared orderings) -> 12.7 s (shared
  tables), results equal to 1e-15 between the last two and within the screening noise otherwise (strain
  derivative 0.1108721 before, 0.1108925 after, 0.1108858 at tolerance 1e-11); complete calculation with forces
  and stress 588 s (6 iterations) -> 50 s (8 iterations; SCF 27 s). With the factor 0.01 on the incremental
  tolerance: 6 iterations, SCF 40 s; with 0.1 the energies of successive iterations scatter by 1e-6 eV at
  `DM.Tolerance 1e-6`. Timings on this laptop vary by tens of percent with its temperature.
- **Measured and not adopted:** a looser primitive tolerance (1e-8 instead of 1e-12: 7.5 -> 7.0 s; at 1e-6 the
  matrix changes by 0.1 meV). Screening tolerance 1e-6: 2.9 s, energy 0.3 meV, matrix 0.08 meV off.
- **Not checked / not done:** the extended pattern for `K` and a distance-dependent bound for the short-range
  kernel (both in the plan); thread scaling beyond this laptop (4 cores: 12.7 s against 22 s on one, with
  frequency scaling); systems with d shells or many atoms; the incremental build with `nspin` 4 and 8 beyond the
  existing tests; a profile of the integral routine (no profiler on this machine).

## D-061: Extended pattern for the exact exchange; distance bound for the screened kernel (2026-11-25)

- **Why:** the two items of Stage 9 left open by D-060. The density matrix and the exchange matrix were kept
  only on orbital pairs that overlap (or share a projector), and the screening used the Schwarz bound alone,
  which does not decay with the distance between the two pair densities.
- **Decision, extended pattern:** `build_sparse_pattern(orbital_range_scale=s)` adds the orbital pairs within
  `s` times the sum of their radii. `SCFConfig.hfx_pattern_scale` (FDF `HFX.PatternScale`, default 1) passes it
  from `Calculation.run` and from the symmetry set-up. The whole calculation runs on the extended pattern; the
  overlap and the semilocal Hamiltonian vanish on the extra pairs, the density matrix and the exchange matrix do
  not. The shell pairs of the integrals are unchanged (orbitals that overlap).
- **Decision, distance bound:** for a kernel without full-range part, each shell pair gets a Gaussian envelope of
  its density, `|phi_i phi_j|(r) <= w exp(-gamma |r - c|^2)`. It is found numerically when the pairs are built:
  the product of the radial fits (with their tails, to the radius beyond which the norm is below 1e-12) times
  the largest value of the angular parts, sampled on 32 x 24 points in cylindrical coordinates; centre at the
  centroid; exponent among 0.25, 0.5 and 0.75 of the sum of the smallest exponents, whichever gives the smallest
  charge; height raised by 30 % for the sampling. A quartet is then bounded by the short-range interaction of two
  Gaussians, `q1 q2 [erf(sqrt(alpha) R) - erf(sqrt(alpha_s) R)]/R`, and the screening uses the smaller of this
  and the Schwarz product. `jsiesta_hfx_set_distance_screening` and `Nao2GtoExchange(distance_screening=...)`
  switch it off.
- **Tried first and replaced:** a bound from the gap between two spheres that contain the pair densities,
  `A_ab A_cd erfc(omega d)/d`. With spheres of the orbital cut-off radii it removed 25 % of the quartets of the
  standard pattern, but the integrals exceeded it (by up to 2.6, 5554 cases) because the fits have tails beyond
  the cut-off radius, and the matrix changed by 0.016 meV. With spheres that contain the tails it was never
  exceeded and removed 0.2 % (standard pattern) and 1.5 % (doubled pattern).
- **Effect, extended pattern (measured, Si2 of D-059, 3 Gaussians, tolerance 1e-8, 6x6x6 k-points):** edges 4704,
  7536, 17452 for scale 1, 1.5, 2; total energy -224.617102, -224.617070, -224.617074 eV, so the truncation of
  the standard pattern is 0.03 meV per cell here; largest force 1.047504, 1.047532, 1.047544 eV/Ang; time of the
  complete run 49, 80, 177 s (before the distance bound). PBE on the extended pattern: energy, forces and stress
  unchanged to the digits printed.
- **Finding, coarse k-point meshes:** with 3x3x3 k-points the same scan gives -224.035795, -224.042038,
  -224.050051 eV: the energy moves by 14 meV and does not converge. The density matrix repeats every three
  cells (21.8 Bohr), so a pattern of longer range adds further periodic copies, each damped only by the kernel.
  This is the finite-size error of a screened hybrid at that mesh, already present in the standard pattern; the
  extension is meaningful when the k-point mesh spans the range of the pattern.
- **Effect, distance bound (same case):** standard pattern, one build at the PBE density matrix: quartets
  848314 -> 791444 at tolerance 1e-8 (matrix changed by 0.001 meV), 315352 -> 265693 at 1e-6. Doubled pattern,
  complete run: quartets per build 2.78e6 -> 1.67e6, time 169 -> 105 s, total energy -224.617074 -> -224.617073
  eV. The bound was never exceeded by a computed integral (checked with temporary code on 0.8e6 and 1.7e6 quartets
  per build).
- **Measured, not acted on:** of the quartets computed with the bound, 46 % (standard pattern) and 68 %
  (doubled) have a largest element times density matrix below the tolerance. A sharper estimate could gain up
  to a factor of two to three.
- **Not checked:** the extended pattern for a system where the truncation is larger (diamond: 1.5 meV with HSE06
  at a fixed density matrix, D-058) and for PBE0; the envelope for d shells and for fits with more Gaussians;
  the extended pattern with symmetry reduction (the option is passed to the symmetry set-up, no test runs it); the effect of
  the bound on the gradient separately from the build; HONPAS with a matching range (it has no such option).

## D-062: RPA down-folding: plan and references (2026-11-30)

- **Why:** The user wants an effective Hamiltonian for a subset of bands (hopping and screened interaction) from
  jsiesta, for two-dimensional materials and transition-metal oxides, to be read by TRIQS; static interaction
  first. Before any code, the method has to be fixed and something external has to exist to compare with.
- **Decision:** Constrained RPA in a plane-wave product basis, with plane-wave matrix elements integrated on the
  existing mesh and stored as sparse matrices on the pattern; projected localised orbitals; stages and risks in
  `docs/design/RPA_DOWNFOLDING_PLAN.md`. References: for the full RPA dielectric matrix, ABINIT 10.9.0 on Si,
  frozen in `tests/fixtures/abinit_rpa` (ABINIT here cannot read PSML; it uses the `psp8` file of the same
  PseudoDojo table); for the constrained interaction, published SrVO3 `t2g` values in
  `tests/fixtures/crpa_published/srvo3_t2g.json`, the primary one being the ONCV column of the RESPACK paper
  because it uses the same pseudopotential family. ABINIT's own cRPA is PAW-based and is kept as a method-level
  reference that is not run. `Sr.psml` and `V.psml` (PseudoDojo, semicore) added to `examples/pseudos`.
- **Effect (measured):** PSML against `psp8` for Si, O, Sr, V: local potentials within 2.2e-7 Ha between 0.02 and
  5 Bohr, projector energies identical to six digits. ABINIT, Si, a = 5.43 Ang, PBE, 20 Ha, 150 bands, 6 Ha for
  the dielectric matrix: dielectric constant 22.0834 (4x4x4 Gamma-centred) and 15.3241 (6x6x6) with local fields,
  24.2684 and 16.8974 without; 30 bands change it by 0.07 and 0.04, a 10 Ha dielectric matrix by 0.002. Runs:
  1.4 and 6.1 minutes on 4 cores of the laptop. jsiesta reads the Sr and V files and sets up SrVO3 (81 orbitals,
  DZP). `tests/test_downfold_references.py` (2 tests) checks the frozen data for internal consistency.
- **Not checked:** Nothing of jsiesta is compared with these references yet. No SrVO3 SCF was run. The PseudoDojo
  table version used in the RESPACK paper is not stated there. The index order (`G`, `G'`) of ABINIT's stored
  matrix is not established (it matters only through a complex conjugation). The automatic basis for SrVO3
  polarises V 3d and Sr 4p instead of V 4s and Sr 5s; left as it is. ABINIT's cRPA was not run. The full test
  suite was not rerun (no library code changed).

## D-063: Plane-wave matrix elements between Bloch states; the mesh route is the production route (2026-11-30)

- **Why:** Stage 1 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: the polarisation needs
  `M_nm(k,q,G) = <psi_nk| exp(-i(q+G).r) |psi_mk+q>`, and nothing in the code gave eigenvectors at arbitrary k or
  a mesh integral with a wavevector that is not a reciprocal lattice vector.
- **Decision:** `band_states` returns eigenvalues and eigenvectors (`band_energies` now calls the same routine).
  New C++ file `cpp/src/planewave.cpp` with two kernels on the cached grid plan, called through `ctypes`:
  `jsiesta_bloch_states_on_mesh` (Bloch states on the points of the cell) and `jsiesta_planewave_gather` (sparse
  matrices `a(Q)` on the pattern; both put the phase of the lattice vector on each periodic image). New package
  `jax_siesta/downfold` (`PlaneWaveMatrices`, `pair_matrix_elements`, `pair_matrix_elements_from_mesh`,
  `plane_wave_vectors`, `uniform_kmesh`). The plan assumed the sparse route for production; measured, the route
  through the states on the mesh and one FFT per pair of states is faster, so it becomes the production route and
  the sparse route the check. `nspin` 1 and 2 only (one channel at a time); no spinor version.
- **Effect (measured, laptop i7-10510U, 8 threads):** The two routes agree to 1e-13 or better. `a(0)` against the
  two-centre overlap: 3.5e-5, 1.0e-5, 6.3e-6 at 16^3, 24^3, 36^3 mesh points (Si SZP). On-site elements of one Si
  atom against radial integrals `int R^2 j0(Qr) r^2 dr`: within 2e-4 (40^3 points, 7 Ang box). Cost per q-point,
  Si DZP, 6x6x6 k, 172 plane waves, 100 Ry mesh: 5.4 s (mesh route) against 47.3 s (sparse route: 14.5 s gather,
  84 ms per plane wave, and 32.8 s for the Bloch sums and contractions). Mesh dependence of the matrix elements
  against 400 Ry: 1.3e-3 at 100 Ry, 3.3e-4 at 200 Ry. SrVO3 DZP, all pairs of one `(k, q)`: 4.2 s at 150 Ry.
  Tests: `tests/test_downfold_planewaves.py` (4 tests, 5 s). Full suite: 203 passed, 47 skipped, 1 deselected
  (1283 s, peak 4734 MiB); a first run failed the two knowledge-graph tests because `planewave.cpp` had no
  file-level documentation block.
- **Not checked:** No comparison with another code yet (Stage 2, ABINIT). The Hamiltonian in the tests and timings
  is the kinetic matrix, not a self-consistent one. The effect of the mesh error on the dielectric matrix. Meshes
  whose plan has no atom-block representation (very large patterns) are refused. No GPU version; the FFTs are
  NumPy on one thread. The gather was not optimised (the symmetric pair of images is computed twice).

## D-064: Static RPA polarisation and dielectric matrix; overlap correction at long wavelength; closure term for the missing empty states (2026-11-30)

- **Why:** Stage 2 of `docs/design/RPA_DOWNFOLDING_PLAN.md`, and its decision point: whether the sum over the
  empty states of an orbital basis gives the screening well enough to build the constrained RPA on it.
- **Decision:** New module `jax_siesta/downfold/polarisation.py` (NumPy on top of the Stage 1 kernels):
  `StaticResponse` (states on a uniform k mesh, static `P_GG'(q)` for any `q` with the states at `k+q` from a
  diagonalisation, time reversal used for the occupied-empty block, `dielectric_constant` at a small finite `q`),
  `symmetrised_dielectric_matrix`, `inverse_dielectric_matrix`. Two corrections. (1) For plane waves with
  `|q+G|` below 0.1 of the shortest reciprocal vector the matrix elements are corrected by the mesh error of the
  overlap, `a_mesh(0) - S`, carried at the centre of each orbital pair; on by default. (2) `closure=True` adds the
  screening of the transitions outside the basis as one effective transition per plane wave: weight from
  completeness, energy from the f-sum rule (kinetic part only), no fitted parameter; skipped where the missing
  weight is below 1e-8, the moment is not positive, the basis carries more than 90 % of the sum rule, or
  `q+G -> 0`. An earlier version with one fitted energy was rejected (too sensitive to the value). Proposed for
  the next stages: closure on for `U`, and a basis with one more angular-momentum shell as the recommended setting.
- **Effect (measured, laptop i7-10510U; Si, a = 5.43 Ang, PBE, 100 Ry mesh, 181 plane waves at 6 Ha, ABINIT
  fixture of D-062):** The index order of ABINIT's stored matrix is `(G, G')` (off-diagonal error 0.014 against
  about 0.08 transposed). Dielectric constant with / without local fields at 4x4x4 k (ABINIT 22.08 / 24.27): SZ
  13.62 / 14.95, DZ 13.89 / 15.23, SZP 19.76 / 21.89, DZP 21.29 / 23.50, TZP 21.44 / 23.66, TZ2P 21.33 / 23.52,
  QZ2P 21.32 / 23.52, DZP with an extra d and an f shell (50 orbitals) 21.81 / 24.00; DZP at 250 Ry 21.30 / 23.51.
  At 6x6x6 (ABINIT 15.32 / 16.90): DZP 14.80 / 16.40, with f shell 15.14 / 16.72. Limit: 21.2927 at `|q|` = 1e-3
  and 21.2945 at 1e-4 with the overlap correction, 25.2 at 1e-4 without. `eps^-1` at the five q-points of the
  fixture, largest error of the head and of `1 - eps^-1_GG` beyond the head: DZP 4.6 % and 38 %; TZ2P 2.8 % and
  29 %; f shell 0.9 % and 19 %. With the closure term: DZP 2.6 % and 6.0 % (6x6x6: 2.7 % and 6.1 %), SZP 2.6 % and
  6.9 %, TZ2P 2.5 % and 3.7 %, f shell 0.8 % and 2.0 % (6x6x6: 0.8 % and 2.1 %); largest off-diagonal error DZP
  0.0139 -> 0.0077. Lowest conduction bands against ABINIT: DZP up to 1.86 eV too high, f shell 0.13 eV. Identities:
  `P` Hermitian to 1e-17, negative, the same with and without the use of time reversal (6e-17). Cost, plain plus
  closure, five q-points and the limit: DZP 4x4x4 99 s, f shell 4x4x4 215 s, DZP 6x6x6 672 s, f shell 6x6x6 1514 s.
  Tests: `tests/test_downfold_polarisation.py` (4 tests, 21 s, peak 987 MiB). Full suite: 207 passed, 47 skipped,
  1 deselected (1235 s, peak 4701 MiB).
- **Not checked:** Anything but silicon: no metal, no 3d or semicore states, no second spin channel (the code
  takes one channel). The closure term with the constrained polarisation, and the size of the non-local
  commutator it neglects. The long-orbital f basis is slightly worse with closure (3.0 %) than the short one;
  not understood. The limit uses one direction `(1,2,3)`, enough for a cubic crystal only. The finite-field check
  of the plan (Section 5) was not done. No frequency dependence. Not optimised: the polarisation is a Python loop
  over k-points with NumPy FFTs, and `q` is not reduced by symmetry.

## D-065: Target space of separated bands: projected localised orbitals and hopping integrals (2026-11-30)

- **Why:** Stage 3 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: the one-body part of the model and the orbitals in
  which the screened interaction will be expressed.
- **Decision:** New module `jax_siesta/downfold/target.py` (NumPy): `project_target_space` (projection of trial
  orbitals on a fixed set of bands, symmetric orthonormalisation by a singular value decomposition, refused when a
  singular value falls below 1e-3), `TargetSpace` (`hamiltonian_k`, `hopping`, `interpolate`, `occupations`,
  `orbitals_on_mesh`, `centres_and_spreads`), `wigner_seitz_vectors` (shortest lattice vectors of the supercell of
  the k-mesh with degeneracies, as in Wannier90's `hr.dat`), `bands_in_window` (refuses a window that other bands
  cross), `orbital_index`. A trial orbital is a basis orbital or a list of `(orbital, lattice shift, coefficient)`
  terms, so bond orbitals over two atoms are possible. Choosing the lattice-vector image by the distance between
  the orbital centres instead of `|R|` was tried for the interpolation and dropped (not better for Si).
- **Effect (measured, laptop i7-10510U):** Si valence bands, four sp3 bond orbitals, DZP: model bands equal the
  target bands at the mesh points to 1e-15 Ha; `t(R)` real to 6e-17 and Hermitian under `R -> -R` to 1e-17;
  occupations 2 per orbital; singular values 1.22 to 2.29; error of the model bands at the half-shifted mesh 0.27,
  0.11, 0.05 eV for 4, 6, 8 divisions; spread 6.9 (4x4x4) and 7.7 Bohr^2 (6x6x6), four equal values; mesh norm
  1 - 2e-6. Cubic SrVO3 (a = 3.8425 Ang, PBE, automatic DZP basis with 81 orbitals, 300 Ry, 6x6x6 k, 300 K; SCF
  149 s): `t2g` bands 20 to 22, -0.92 to 1.61 eV around the Fermi level, separated by index from the bands below
  (1.54 eV) and above (0.37 eV) although the `eg` bands start at 1.34 eV; trial orbitals V 3d xy, yz, xz (first
  zeta), singular values 0.82 to 1.00. Hoppings of the xy orbital: (1,0,0) -0.270 eV, (0,0,1) -0.023 eV, (1,1,0)
  -0.080 eV, (1,1,1) -0.006 eV, (2,0,0) +0.003 eV; published `t1`, `t2`, `t3` (RESPACK paper, Table 2, fixture of
  D-062) -0.259, -0.026, -0.086 eV. On-site energy 0.652 eV above the Fermi level, occupation 1/3 per orbital
  (one electron), spread 1.86 Ang^2, centres on V to 2e-6 Bohr, error at the half-shifted mesh 8.7 meV. Projection
  and analysis of SrVO3: 7 s diagonalisation, 43 s for the orbitals on the mesh. Tests:
  `tests/test_downfold_target.py` (5 tests, 14 s). Full suite: 212 passed, 47 skipped, 1 deselected
  (1097 s, peak 4776 MiB).
- **Not checked:** The published hoppings are for maximally localised orbitals and another pseudopotential, and
  the assignment of `t1` to `t3` to lattice vectors follows the usual convention (the figure of the paper is not
  transcribed), so the 4 to 12 % differences are not attributed. The SrVO3 comparison is a hand run
  (`reports/downfold/srvo3_scf.py`, `srvo3_t2g.py`), not a test. Entangled bands (Stage 5), `nspin` 2, spinors.
  No maximal localisation. Spreads are not converged with the k-mesh for Si. The automatic SrVO3 basis still
  lacks V 4s and Sr 5s polarisation choices (risk 8).

## D-066: Constrained RPA: screened and bare interaction between localised orbitals, singular term, symmetry reduction of the wavevectors (2026-11-30)

- **Why:** Stage 4 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: the two-body part of the model, with SrVO3 `t2g` as the
  case that has published numbers.
- **Decision:** `StaticResponse.polarisation(..., exclude_bands=...)`: transitions between two excluded (target) bands
  get weight zero; everything else, the overlap correction and the closure term are unchanged. With the closure term
  the matrix elements of the occupied rows are computed once and shared with the sum over states. New module
  `jax_siesta/downfold/interaction.py` (NumPy). `pair_densities`: `rho_ij(q+G)` of the localised orbitals from one FFT
  of `w_i^* w_j` on the supercell mesh of the k-mesh. `screening_matrix`: `eps^-1 - 1` in the symmetrised form for one
  wavevector; `q = 0` is taken at a small finite `q` (direction (1,2,3), length 1e-3) and its wings are dropped.
  `coulomb_integrals`: `(ij|W|kl)(R)` in charge-density order, array `[R, i, j, k, l]`, Hartree; bare part summed over
  all pair-density wavevectors, screened correction over the plane waves of the screening matrix.
  `kanamori_parameters`: `U`, `U'`, `J`. Singular term: Gygi-Baldereschi auxiliary function `exp(-alpha Q^2)/Q^2`
  (`singular_term_weight`); the `Q = 0` term of the screened part carries `eps^-1_00(q -> 0)`. Symmetry:
  `reduce_wavevectors` (space group and time reversal) and `map_screening_matrix` (rotation of the plane-wave indices
  with the phase of the fractional translation); only the irreducible wavevectors are computed. The stored matrices
  follow the convention of the polarisation, `X(G,G')` with `e^{+i(q+G)r}` on the left; the first version of the
  mapping and of the sum used the opposite one and failed for glide operations. FFTs of the matrix elements through
  `scipy.fft` with threads (`JSIESTA_FFT_THREADS`, default all cores). The index order for TRIQS and the fdf interface
  stay in Stage 8.
- **Effect (measured):** Tests (`tests/test_downfold_interaction.py`, 6 tests, 21 s, laptop i7-10510U). Bare
  self-energy of a Gaussian charge: error 3.6e-3 relative at 2 divisions, 4.5e-4 at 4, independent of `alpha`.
  Hydrogen 1s-like orbital against the radial Slater integral: 0.62947 against 0.62897 Ha. Pair densities equal the
  k-sum of the matrix elements. Screening matrix mapped by a glide operation or by time reversal against the direct
  calculation: 2e-6 at 100 Ry, 3e-5 at 60 Ry (mesh). Symmetry-reduced against full wavevector sum: 5e-7. Si valence
  bond orbitals, 4x4x4: bare `U` 12.24 eV, screened 3.19 (no closure) and 3.04 eV (closure). SrVO3 `t2g`, hand runs
  (`reports/downfold/srvo3_u.py`; PBE, a = 3.8425 Ang, SCF at 6x6x6 k, bands 20 to 22 excluded, screening cut-off 10
  Ha = 587 plane waves, bare cut-off 60 Ha, automatic DZP basis with 81 orbitals; Snellius genoa). Published: RESPACK
  with PseudoDojo ONCV at 8x8x8 (fixture of D-062). Values in eV. `U`, `U'`, `J`, `V(100)` in this order: bare, 6x6x6:
  15.968, 14.663, 0.610, 3.805; bare, 8x8x8: 15.959, 14.655, 0.610, 3.778; published 15.73, 14.44, 0.61, 3.60. cRPA,
  6x6x6, closure: 3.564, 2.563, 0.473, 0.767 (`eps^-1_00(q -> 0)` 0.1863); no closure: 3.597, 2.560, 0.490, 0.769
  (0.1867). cRPA, 8x8x8, closure: 3.525, 2.526, 0.473, 0.762 (0.1921); published 3.50, 2.43, 0.51, 0.65. full RPA,
  6x6x6, closure: 1.048, 0.275, 0.371, 0.012; published 1.06, 0.25, 0.39, 0.02. Further neighbours, cRPA 8x8x8: V(110)
  0.510, V(111) 0.415, V(200) 0.395 eV. Imaginary parts below 5e-9 eV. The closure term changes `U` by 0.03 eV here
  (the 3d screening comes from states the basis has), against 0.15 eV for Si. Explicit `PAO.Basis` (92 orbitals: Sr 5s
  polarised and 4d double zeta, V 4s and 3d polarised, O 2p polarised; `reports/downfold/srvo3/srvo3_explicit.fdf`):
  total energy 2.56 eV lower than the automatic basis; hoppings -0.2625, -0.0311, -0.0842 eV; spread 1.986 Ang^2; bare
  `U` 15.907, `U'` 14.614, `J` 0.607, `V` 3.916 eV (4x4x4). cRPA at 4x4x4 with a 5 Ha screening cut-off: `U` 3.328,
  `U'` 2.246, `J` 0.526, `V` 0.666 eV, against 3.447, 2.354, 0.530, 0.724 eV for the automatic basis with the same
  settings. Explicit basis at 8x8x8, 10 Ha, closure (3 h 53 min for the 35 wavevectors): bare `U` 15.839, `U'` 14.549,
  `J` 0.605, `V` 3.766 eV; cRPA `U` 3.382, `U'` 2.394, `J` 0.469, `V(100)` 0.695, `V(110)` 0.467, `V(111)` 0.380,
  `V(200)` 0.359 eV; `eps^-1_00(q -> 0)` 0.1756. Against the published 3.50, 2.43, 0.51, 0.65 the automatic basis is
  closer in `U` (+0.03 against -0.12 eV) and the explicit basis in `U'` and `V` (-0.04 and +0.05 against +0.10 and
  +0.11 eV). Cost: laptop (8 threads), 4x4x4, 5 Ha, 10 irreducible wavevectors of 64: about 4 minutes each. Snellius,
  81 orbitals, 10 Ha: 6x6x6, 20 irreducible wavevectors of 216, 2450 s each on one thread (42 minutes for the set, 20
  in parallel); 8x8x8, 35 of 512, 3 h for the set with 18 in parallel. Full suite
  (`reports/full_suite_downfold4.log`): 216 passed, 47 skipped, 1 deselected, 2 failed (1108 s, peak 4900 MiB); the
  two failures were the knowledge-graph tests naming two methods of `PairDensities` without docstring sections; after
  adding them, `tests/test_phase0.py` and the down-folding tests pass (16 passed, 1 skipped); the whole suite was not
  run again after that docstring-only change.
- **Not checked:** The published values come from maximally localised orbitals, another pseudopotential and a band
  cut-off of their own; the remaining differences (`V` 0.11 eV, `U'` 0.10 eV, `J` -0.04 eV) are not attributed, and
  the comparison with ABINIT's cRPA was not run. The SrVO3 comparison is a hand run, not a test. The Hamiltonian of
  the 6x6x6 SCF is used on the 8x8x8 mesh. Convergence with the screening cut-off beyond 10 Ha and with the mesh
  cut-off for SrVO3. The `q -> 0` term uses one direction and drops the wings: correct for cubic crystals only; no
  directional average. A metal whose Fermi surface is not inside the target space (no intraband term). `nspin` 2,
  spinors, two-dimensional kernel. The closure term for 3d and semicore states was only compared with its absence, not
  with a converged sum. No JAX or GPU version; the response of one wavevector is not parallel over k beyond the FFT
  threads.

## D-067: Entangled bands: projected subspace with frozen window, disentanglement and weighted constrained RPA (2026-11-30)

- **Why:** Stage 5 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: target bands that cross other bands. The literature case
  chosen by the user is the d-p model of SrVO3 (V 3d and O 2p orbitals; the `eg` bands cross higher bands).
- **Decision:** New module `jax_siesta/downfold/entangled.py`, class `Disentanglement`. For a set of outer bands with
  more bands than trial orbitals the subspace at each k-point is `T = A (A^dagger A)^-1/2` (rectangular) from the
  projections of the trial orbitals on the outer bands. Bands in a frozen energy window are kept exactly (frozen bands
  plus the leading left singular vectors of the projections on the other bands; gauge from the polar factor).
  `TargetSpace` accepts the rectangular rotation and has `select` for a subset of the orbitals (the d shell of the
  d-p model). Two constrained polarisations. (a) Disentanglement (Miyake, Aryasetiawan, Imada 2009):
  `StaticResponse(..., state_transform=dis.states)` replaces the outer bands by the eigenstates of the model block and
  of the orthogonal complement (coupling dropped) at every k-point, also off the mesh, and the model states go into
  `exclude_bands`. (b) Weighted method (Sasioglu, Friedrich, Bluegel 2011): `polarisation(...,
  exclude_probability=dis.probabilities)` multiplies each transition by one minus the product of the probabilities of
  its two states to be in the correlated orbitals. No spread minimisation; windows and outer bands are chosen by hand.
- **Effect (tests):** `tests/test_downfold_entangled.py` (Si SZP, 3 tests, 7 s): with as many outer bands as orbitals
  both methods equal `exclude_bands` to 1e-10; with 13 outer bands the subspace is orthonormal to 1e-12, frozen bands
  are reproduced to 1e-10, the state rotation is unitary and keeps the trace of the energies, the probabilities sum
  to the number of orbitals and do not depend on eigenvector phases, and the removed polarisation is negative
  semi-definite for both methods. Published d-p values (Vaugier 2012, Amadon 2014) are in
  `tests/fixtures/crpa_published/srvo3_dp.json` with a consistency test. Full suite: 222 passed, 47 skipped, 1
  deselected, 1100 s (`reports/full_suite_downfold5.log`).
- **Effect (SrVO3 d-p model, by hand, `reports/downfold/srvo3_dp.py`):** explicit basis (92 orbitals), outer bands
  11 to 30, frozen window from 9 eV below to 1.3 eV above the Fermi level, 14 trial orbitals (V d, O p). Smallest
  tested singular value 0.764. Model bands equal the Kohn-Sham bands 11 to 19 exactly and deviate at most 0.006,
  0.084, 0.186 eV (`t2g`) and 0.307 eV (`eg`). At 6x6x6 the bands 11 to 30 hold 19.000 electrons before and after
  disentanglement; d occupation 3.06, p 15.94; on-site energies relative to the Fermi level `eg` 0.98, `t2g` -0.46,
  p -3.65 and -3.85 eV; largest d-p hopping 2.41 eV; d spreads 0.65 and 0.84 Ang^2.
- **Effect (d-dp interaction on the d shell, 6x6x6, 10 Ha, bare cut-off 60 Ha, closure, Snellius job 29893607,
  about 50 minutes per variant on 24 cores):** bare `F0` 18.92, `U_diag` 20.23, Slater `J` 1.12, `t2g` `U_mm` 19.45
  eV (published bare `F0` 19.5 and 19.4, `J` 1.06, `t2g` `v_mm` 20.7). Disentanglement: `F0` 3.35, `U_diag` 4.40,
  Slater `J` 0.90, `t2g` `U_mm` 4.21, `U_mm'` 2.92, `J_m` 0.64, `eg` `U_mm` 4.67 eV, against Vaugier `F0` 3.2, `J`
  0.85, `t2g` `U_mm` 4.0, `J_m` 0.60 and Amadon `U` 3.3, `U_diag` 4.3. With the mesh (2, 4, 6 divisions; the first two
  at 5 Ha) the disentanglement `F0` is 4.00, 3.16, 3.35.
- **Effect (dp-dp, all transitions among the 14 model states removed, 6x6x6):** `F0` on the d shell 10.17
  (disentanglement) and 10.04 eV (weighted), against 10.1 (Amadon) and 9.9 to 11 (Vaugier).
- **Effect (weighted method for d-dp, a negative result):** `F0` 2.98, 2.43, 1.40 eV at 2, 4, 6 divisions, and the
  head of the inverse dielectric matrix at long wavelength is 0.155, 0.0001, 0.0000. It does not converge with the
  mesh. Interpretation (not verified by a separate calculation): the bands at the Fermi level have a d probability of
  about 0.8, so the transitions within these bands keep a weight of about 0.36 and screen like a metal; in dp-dp the
  bands at the Fermi level are inside the frozen window with probability one, and the head is 0.378, close to the
  0.374 of the disentanglement. The weighted method is kept in the code for this comparison; for a correlated shell
  that is only part of a metallic band the disentanglement method is the one to use.
- **Not checked:** the published values use LDA, another basis, other windows and projectors without the
  disentangled band structure, so the agreement of about 5 % is not a parity test. Convergence beyond 6x6x6 and
  10 Ha. Dependence on the frozen window and on the outer bands. Maximally localised orbitals. The literature case
  is a hand run, not a test. The interpretation of the weighted result. Another material, a non-cubic cell, `nspin`
  2. The intraband (Drude) term of the screening outside the model is absent as before.

## D-068: Layers: truncated Coulomb interaction, two-dimensional singular term and long-wavelength head, bands selected by symmetry (2026-12-01)

- **Why:** Stage 6 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: two-dimensional materials are one of the two target
  classes. In a cell with vacuum the periodic images of the layer screen and interact, and the result depends on the
  cell height. The published case is the `pz` model of graphene (Wehling et al. 2011, Roesner et al. 2015).
- **Decision:** `coulomb_kernel(cell, wavevectors, truncation)` in `jax_siesta/downfold/polarisation.py`: `4 pi / Q^2`,
  or with `truncation` (index of the lattice vector normal to the layer, which must be perpendicular to the others)
  the interaction cut off at half the cell height (Ismail-Beigi 2006). The dielectric matrix is `1 - v^1/2 P v^1/2`
  with this kernel; `screening_matrix`, `coulomb_integrals`, `singular_term_weight` and the dielectric-matrix
  functions take `truncation`. Singular term in the plane: auxiliary function `2 pi L exp(-alpha Q^2) / Q`. Head of
  `q = 0`: a layer does not screen at long wavelength, `eps^-1_00 = 1 / (1 + a q)`; the screening part of the head
  times the interaction is finite and is averaged analytically over a disc with the area of one mesh wavevector,
  with `a` from the head at a small in-plane wavevector (`ScreeningMatrix.small_q` carries its length). Wings are
  dropped as before. `Disentanglement(..., min_projection=...)` leaves out the bands without a component on the trial
  orbitals, also from the frozen bands, so that the `pi` bands of a layer are selected by their mirror symmetry and
  not by index or energy.
- **Effect (tests, `tests/test_downfold_layer.py`, 4 tests, about 40 s, 740 MiB):** limits of the kernel; an isolated
  Gaussian charge and a pair of them in a layer cell reach the analytic values (self-interaction error 7e-4 and 9e-5
  Ha at 4 and 8 divisions; 1e-5 at 16 by hand) and two cell heights agree to 5e-6, while the untruncated sum is off
  by 3e-4 to 5e-4 depending on the height; graphene SZ `pz` model at 4x4x1 with heights 9 and 12 Ang gives the same
  bare (5e-3 eV) and constrained-RPA (2e-2 eV) interaction with truncation, and a larger difference without;
  refusals. Full suite: 226 passed, 47 skipped, 1 deselected, 1187 s (`reports/full_suite_downfold6.log`).
- **Effect (graphene `pz` model, by hand, `reports/downfold/graphene_scf.py`, `graphene_u.py`):** a = 2.47 Ang, PBE,
  DZP (26 orbitals), `pi` bands frozen up to 12.5 eV above the Fermi level and selected by `min_projection`;
  nearest-neighbour hopping -2.93 eV, spread 0.96 Ang^2. With truncation at 8x8x1 and 3 Ha, heights 12 and 16 Ang:
  `U00` 9.875 and 9.873 eV, head of the inverse dielectric matrix 0.9949 in both, `alpha_2D` 0.81 Bohr. Without
  truncation: `U00` 9.665 and 9.854 eV, head 0.70 and 0.75. Bare, truncated: `U00` 16.82, `U01` 8.77, `U02` 5.58,
  `U03` 4.88 eV at both heights.
- **Effect (convergence and published values, height 12 Ang, truncated):** at 16x16x1 and 3 Ha, bare `U00` 16.83,
  `U01` 8.77, `U02` 5.56, `U03` 4.85 eV (Wehling: 17.0, 8.5, 5.4, 4.7); constrained RPA `U00` 9.92, `U01` 5.54, `U02`
  3.82, `U03` 3.41 eV (Wehling, one height without truncation: 9.3, 5.5, 4.1, 3.6; Roesner, extrapolated in the vacuum
  height: 9.7, 5.3, 3.8, 3.5). `U00` at 8, 12, 16 divisions: 9.875, 9.912, 9.924 eV; with 6 Ha at 8 divisions 9.922;
  with the small wavevector 1e-2 instead of 1e-3 Bohr^-1 9.897. `U(R) R` along a lattice vector at 16 divisions:
  9.4, 11.7, 12.9, 13.8 eV Ang for the first four vectors, towards the bare 14.4. The 16x16x1 run took about 22
  minutes on the laptop (30 irreducible wavevectors).
- **Not checked:** the published values come from another method (FLAPW, projected Wannier functions, no truncation),
  so the agreement of 2 % with Roesner in `U00` and 4 % in `U01` is not a parity test. Basis convergence of the
  screening for graphene (DZP only; the closure term did not change the long-wavelength polarisation). A layer
  without a mirror plane or with a polar axis (wings dropped). A metallic layer: the head model assumes a gapped
  constrained polarisation. Anisotropic layers (the disc average is isotropic). Wires and molecules. A second
  material (a transition-metal dichalcogenide). Symmetry mapping was used for the hexagonal group only in this stage.

## D-069: Imaginary-frequency screening and spin-polarised constrained RPA (2026-12-01)

- **Why:** Stage 7 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: the interaction of the model as a function of the
  frequency, `U(i omega)`, and the down-folding of a spin-polarised calculation.
- **Decision (frequency):** `StaticResponse.polarisation(..., frequency_ha=omega)` and `screening_matrix(...,
  frequency_ha=omega)`. With time-reversal symmetry a transition of energy `Delta` and its reversed partner give
  the weight `2 (f_n - f_m) Delta / (Delta^2 + omega^2)`, so the matrix stays Hermitian and no broadening is
  needed; without time reversal a non-zero frequency is refused. The closure term uses the same function of its
  mean excitation energy. Real frequencies are not implemented.
- **Decision (spin):** `screening_matrix` accepts one `StaticResponse` per spin channel (each from the Hamiltonian
  of its channel with `spin_degeneracy=1`) and sums their polarisations, with one set of excluded bands or
  probabilities per channel. Target space and pair densities are built per channel with the existing functions;
  `coulomb_integrals(densities, ..., densities_right=other)` gives `U` between the orbitals of two spins. No new
  class. `nspin` 4 and 8 (spinors) are not covered.
- **Effect (ABINIT, silicon, new reference):** `tests/fixtures/abinit_rpa/si_rpa_imfreq_reference.npz` (ABINIT
  10.9.0, 4x4x4, 150 bands, 6 Ha, imaginary frequencies 0.1, 0.3, 1, 3 Ha; input and extraction script beside it).
  jsiesta DZP against it, head at long wavelength for the frequencies 0, 0.1, 0.3, 1, 3 Ha: 0.0467, 0.0738, 0.2258,
  0.7097, 0.9541 with closure against 0.0453, 0.0725, 0.2252, 0.7089, 0.9533. At `q` = (1/4, 0, 0), largest error
  of the screening of the other plane waves: without closure 18.5, 20.0, 25.0, 37.1, 47.2 %; with closure 3.5,
  3.5, 3.4, 0.7, 5.3 %. The states missing in the orbital basis carry a growing share of the response at high
  frequency, and the closure term supplies it. Two of the frequencies are in
  `tests/test_downfold_polarisation.py::test_silicon_dielectric_matrix_against_abinit`.
- **Effect (tests, `tests/test_downfold_spin_frequency.py`, 3 tests, 26 s, 890 MiB):** silicon computed with two
  spin channels gives the screening matrices and the direct integrals of the unpolarised calculation to 1e-5; the
  polarisation is continuous at zero frequency, Hermitian, decreasing, and falls as the inverse square; `W(i omega)`
  of the full RPA rises to within 1 % of the bare value at 50 Ha; triplet O2 (DZ): the bare interaction is exactly
  symmetric between the spin pairs and differs between the channels, the screened one is symmetric to first order
  in the small wavevector of `q = 0` (3.4e-4 Ha of 0.75). Full suite: 230 passed, 47 skipped, 1 deselected, 1191 s
  (`reports/full_suite_downfold7.log`).
- **Effect (SrVO3 `t2g`, by hand, explicit basis, 6x6x6, 10 Ha, closure, Snellius jobs 29933868 to 29933871 and
  29936801, about 50 to 60 minutes each on 24 cores):** `U`, `U'`, `J`, `V(100)` in eV at the imaginary frequencies
  0, 0.1, 0.5, 2, 8 Ha: 3.41, 2.42, 0.47, 0.70; 3.86, 2.86, 0.48, 0.84; 7.45, 6.39, 0.51, 1.77; 12.97, 11.83, 0.54,
  3.16; 15.43, 14.19, 0.58, 3.73; bare 15.85, 14.56, 0.61, 3.79. Head of the inverse dielectric matrix 0.170, 0.207,
  0.454, 0.827, 0.982.
- **Not checked:** no published `U(i omega)` was compared (published curves are on the real axis). No magnetic
  solid was run: the spin-polarised path is tested by the degenerate limit and on a molecule only. A fully polarised
  hydrogen lattice did not converge in the SCF with PBE (empty minority channel), which is outside this work and
  not investigated. Spin-flip (transverse) screening and `nspin` 4 and 8. Real frequencies, analytic continuation,
  a frequency grid and its integration weights. The closure term at finite frequency was compared with ABINIT for
  silicon only. Layers at finite frequency (the head model assumes a gapped constrained polarisation).

## D-070: Interface of the down-folding: driver, model object, input labels, files for TRIQS (2026-12-01)

- **Why:** Stage 8 of `docs/design/RPA_DOWNFOLDING_PLAN.md`: until now a model was obtained by chaining six
  building blocks in a hand script. A user needs one call, an input-file route, and files a model solver reads.
- **Decision (driver and object):** `jax_siesta/downfold/model.py`. `downfold_model(results, orbitals, ...)`, also
  `Results.downfold(orbitals, ...)`, chains states, target space (separated bands by `bands` or `window_ev`,
  entangled bands by `outer_bands` with `frozen_window_ev`, `method`, `correlated`, `screening_states`,
  `min_projection`), pair densities, constrained screening on the wavevectors not related by symmetry, and the
  integrals; `truncation`, `frequency_ha` and `closure` are passed through. It returns a frozen `DownfoldedModel`
  in Hartree and Bohr with `hamiltonian`, `bands`, `kanamori`, `triqs_u_matrix`, `density_density`, `mean_field`,
  `summary_lines`, `write_hr` and `write_hdf5`. The driver refuses `nspin` other than 1 and points to the
  building blocks.
- **Decision (one-body part, plan Section 4.6):** the hopping integrals are written unchanged, together with the
  occupation matrix and the Hartree and exchange potentials of the model interaction in the cell
  (`mean_field`); the double-counting correction is left to the model solver.
- **Decision (files):** `<label>_hr.dat` in the Wannier90 format (first orbital index fastest and row of the
  matrix, eV, degeneracies not divided out, ten decimals) and `<label>.downfold.h5` (eV and Angstrom, layout in the
  docstring of `write_hdf5`): the integrals in charge-density order `[R, i, j, k, l]` for all stored lattice
  vectors, and for the cell the four-index array in the operator order `c+_i c+_j c_l c_k` of the TRIQS
  interaction Hamiltonians (`U_ijkl = (ik|jl)`) with its two-index reductions for equal and opposite spins.
  Complex arrays use the native complex type of `h5py`. `h5py` is an optional dependency (`hdf5` extra).
- **Decision (input file):** `%block Downfold.Orbitals` switches the down-folding on in the `jsiesta` command;
  the other labels are `Downfold.Bands`, `Window`, `OuterBands`, `FrozenWindow`, `Method`, `Correlated`,
  `ScreeningStates`, `MinProjection`, `kgrid`, `Cutoff`, `DensityCutoff`, `InteractionRange`, `Truncation`,
  `Frequency`, `Closure`, `Interaction`, `Spreads` (`docs/user_guide/fdf_reference.rst`). Numbers count from one
  in the file. These labels do not exist in SIESTA.
- **Effect (tests, `tests/test_downfold_model.py`, 5 tests and 1 skipped, 18 s, peak 950 MiB):** on silicon SZP,
  2x2x2, the driver with symmetry reduction gives the bare integrals of the chain written out by hand to 1e-12
  and the screened ones to 1.3e-5 Ha of 0.06 (the mesh error of the symmetry already measured in D-066); the bands
  of the model are the Kohn-Sham valence bands to 1e-8 eV. `_hr.dat` read by a reader written in the test from
  the format gives back the hopping integrals to 1e-9 eV and, at a k-point outside the mesh of the SCF, the
  Kohn-Sham bands to 1e-7 eV. The HDF5 file read with `h5py` and with `read_downfolded_model` gives back the
  model. The interaction energy of the mean-field state from the four-index array with Wick's theorem equals
  the one from `mean_field` to 1e-12, which ties the TRIQS index order to the charge-density order. Entangled
  case (13 outer bands, 8 orbitals, valence bands frozen, interaction of 2 orbitals) with both methods. Input
  labels parsed with units, and the command writes both files; a wrong number of bands gives exit status 2.
- **Effect (tutorial, `docs/tutorials/10_effective_model.py`, executed, about 4 minutes, peak 1.3 GB):** SrVO3
  `t2g` with SZP, 100 Ry, 4x4x4, 2 Ha: occupation 1/3 per orbital, spread 2.31 Ang^2, nearest-neighbour hopping
  -0.299 eV, interpolation error along the path 0.073 eV, bare `U`, `U'`, `J` 14.55, 13.54, 0.45 eV, cRPA 3.13,
  2.26, 0.42 eV, `V(100)` 0.57 eV. These are tutorial settings; the converged values are those of D-066.
- **Effect (suite):** 235 passed, 48 skipped, 1 deselected, 1204 s (`reports/full_suite_downfold8.log`), run before
  the log entries were written.
- **Not checked:** the files were not read by TRIQS. TRIQS could not be installed on this machine (not on PyPI;
  no container or conda tool available), so the conventions were taken from the TRIQS 3.3 sources
  (`triqs/operators/util/U_matrix.py`, `hamiltonians.py`, `triqs/lattice/utils.py`) and from the `h5` sources;
  `test_triqs_reads_the_files` does the round trip and is skipped without TRIQS. From the sources:
  `parse_hopping_from_wannier90_hr_dat` takes the slower orbital index as the row, so it returns the transposed
  matrices (the complex conjugate Hamiltonian; the same bands); whether the `h5` library reads the string dataset
  `orbitals/labels` was not confirmed. The driver was not rerun on the converged SrVO3 and graphene cases of D-066
  to D-068 (it calls the same functions as the hand scripts). No spin-polarised driver. The mean-field terms
  contain only the interaction inside the cell and among the orbitals that carry the interaction. No frequency
  grid in one call (one frequency per model). In the SrVO3 tutorial each wavevector takes about 19 s whatever
  the number of plane waves; where that time goes was not profiled.

## D-071: Model files read with TRIQS; HDF5 layout changed to the one of the TRIQS archive (2026-12-01)

- **Why:** D-070 left the round trip through TRIQS open. A working TRIQS 3.3.1 environment exists on Snellius
  (CTHYB 3.3.0, TPRF, solid_dmft), so the files of tutorial 10 were read there.
- **Found:** the archive of TRIQS 3.3 reads neither the native complex type of `h5py` (`can not find the numpy type
  from the HDF5 type`) nor a dataset of variable-length strings. The TRIQS sources consulted for D-070 were of the
  `unstable` branch, which reads the complex compound type; the released version does not.
- **Decision:** `DownfoldedModel.write_hdf5` stores complex arrays as TRIQS does (real, last axis of length two,
  string attribute `__complex__` = "1") and the orbital names as fixed-length byte strings.
  `read_downfolded_model` reads both layouts. `tests/fixtures/triqs/check_model_files.py` is the check, run by
  hand in a TRIQS environment (it does not need jsiesta).
- **Effect (TRIQS 3.3.1, files of tutorial 10, SrVO3 `t2g`):** hopping integrals parsed by
  `parse_hopping_from_wannier90_hr_dat` equal the transposed stored matrices divided by the degeneracy to 4e-11 eV;
  bands of a `TBLattice` built from them equal the bands of the stored hopping integrals at 20 random k-points to
  6e-10 eV; `reduce_4index_to_2index` of the stored four-index array equals the stored equal-spin and
  opposite-spin matrices to 2e-16 eV; the coefficients of `n_up,0 n_down,1` and `n_up,0 n_up,1` in `h_int_slater`
  are the stored direct integral (2.258629 eV) and direct minus exchange (1.834919 eV); the orbital names are read.
- **Not checked:** the hopping matrices of this model are symmetric (largest `|t - t^T|` 2e-15 eV), so the test of
  the parser against the transposed matrices does not tell the two index orders apart here; that TRIQS takes the
  slower index as the row follows from its source only. The pytest version of the round trip
  (`test_triqs_reads_the_files`) has still not run, since no environment has both jsiesta and TRIQS.

## D-072: Charge self-consistent cycle with a many-body solver of the down-folded model (2026-12-01)

- **Why:** the down-folded model is solved outside jsiesta (DMFT with TRIQS). The solver changes the occupations of
  the target bands, and with them the electron density. A calculation is charge self-consistent when the Kohn-Sham
  potential is that of the changed density. This is the demonstration the user asked for.
- **Decision (library):** `jax_siesta/downfold/charge.py`. `correlated_subspace` builds the model of separated
  target bands on the k-mesh of the SCF cycle and returns a `CorrelatedSubspace`, which writes the model
  Hamiltonian `h_k` and the Kohn-Sham occupation matrices in the gauge of the localised orbitals
  (`LABEL.subspace.h5`, eV) and turns a change of these matrices, `delta_n_k`, into a correction of the sparse
  density matrix, `dD = (g_s/N_k) sum_k exp(-2 pi i k.R) A dN A^+` with `A` the orbital coefficients of the
  localised orbitals. `run_scf` and `Calculation.run` take `dm_correction`, which is added to the output density
  matrix of every iteration, and its band-energy term to the band energy. The energy-weighted density matrix is
  not corrected. Theory node `theory.charge_self_consistency`.
- **Decision (example, not library):** `examples/dmft` holds the two steps and the loop, coupled by files, because
  jsiesta and TRIQS live in different environments. `csc_dft_step.py` is the Kohn-Sham step, `triqs_dmft_step.py`
  the DMFT step (CTHYB, Kanamori interaction from the orbital averages of the cRPA integrals, lattice occupations
  from a Matsubara sum with the high-frequency part done analytically, chemical potential from the electron
  number), `run_cycle.sh` alternates them. All orbitals of the model are correlated and equivalent, so an
  orbital-independent double-counting potential drops out; no double counting is implemented.
- **Effect, identities:** the sparse density-matrix convention used for the correction reproduces the density
  matrix of the SCF to 4e-16 (Si, SZ). `tests/test_downfold_charge.py` replaces the solver by Fermi occupations at
  another temperature (simple-cubic H, T 0.01 and 0.04 Ha), for which the fixed point of the cycle is the plain SCF
  at that temperature. Difference of the density matrices after 1, 2, 3 cycles 0.097, 1.1e-4, 5.6e-8. With a zero
  self-energy and `1/beta` equal to the Kohn-Sham temperature the DMFT step gives a largest `|delta n(k)|` of
  9.8e-13 and the Kohn-Sham Fermi level (SrVO3, SZP, 4x4x4, TRIQS 3.3.1 on Snellius).
- **Effect, SrVO3 `t2g` (Snellius genoa, 24 cores, job 29950289, 2 h 56 min; explicit basis of D-066, PBE, 300 Ry,
  SCF and model mesh 8x8x8, temperature 0.025 eV, `beta` 40 /eV; files in `reports/downfold/csc_run1`):** cRPA at
  6x6x6 and 10 Ha gives `U` 3.593, `U'` 2.600, `J` 0.467 eV (bare 15.85, 14.56, 0.61); this step took 2 h of the
  run. Twelve DMFT iterations on the fixed Kohn-Sham bands (200000 cycles on each of 24 ranks, mixing 0.7,
  about 20 s each) bring the impurity occupation from 0.42 to 0.988 of 1 electron, quasiparticle weight `Z` 0.584,
  `Re Sigma(inf)` 2.147 eV (Hartree-Fock value with the measured occupation 2.151 eV), average sign 1. Ten
  charge cycles with one DMFT iteration each follow.
- The change of the density-matrix correction between cycles falls from 4.8e-2 to 1.8e-4 in five cycles and then
  stays between 2e-4 and 1.4e-3. The change of the model Hamiltonian falls from 3.3e-3 eV to between 4e-5 and
  2.2e-4 eV. I take this floor to be the Monte Carlo noise of the solver; this was not tested by changing the
  number of Monte Carlo cycles.
- The SCF of a charge cycle starts from the last density matrix and takes 10, 8, 7, 4, 2, then 3 to 4 iterations
  (45 to 80 s per Kohn-Sham step).
- The effect of charge self-consistency on this model is small. The `t2g` band width goes from 2.5500 to
  2.5536 eV, the Fermi level from -4.9327 to -4.9293 eV, the largest change of an occupation matrix element
  against the one-shot result is 6e-3 (the change against Kohn-Sham is 0.25), and `Z` is 0.582 with a scatter of
  0.005 over the ten cycles, equal to the one-shot value within that scatter. The impurity occupation ends at
  0.995 to 1.003.
- **Not checked:** no comparison with another charge self-consistent code or with published numbers for this
  cycle. `Z` 0.58 was not compared against a reference calculation with the same interaction and temperature. No
  total energy of the combined method is computed; the energy column of `csc_history.dat` is the Kohn-Sham
  functional of the corrected density without the interaction and double-counting terms. Forces and stress with a
  correction are not derivatives of an energy. Only separated bands, `nspin` 1, all orbitals correlated and
  equivalent. The DMFT loop is not converged to better than the Monte Carlo noise and the tail fit window (8 to
  30 eV) was not varied. CTHYB printed `Insert error : recovering ...` a few times per run and warns that the
  Kanamori operator has matrix elements between its blocks; neither was investigated. The summary of the 6x6x6
  model prints an occupation of 0.497 per orbital instead of 1/3; I attribute it to evaluating the Fermi level of
  the 8x8x8 mesh on the 6x6x6 mesh at 0.025 eV, without having confirmed it. The down-folding step runs its
  wavevectors one after the other (about 6 min each here).

## D-073: Gradient of the basis enthalpy: the derivative at fixed (D, E) is the derivative of the SCF energy (2026-12-03)

- **Status:** first check only (branch `feature/basis-gradient`); no gradient code yet. Laptop, CPU.
- **Why:** the basis optimiser (D-012, D-040, D-049, D-050) is derivative free. A gradient in the basis parameters
  (cut-off radii, soft-confinement depth and inner radius) would make spaces with many parameters affordable. The
  parameters reach the energy through SciPy (radial generator, cut-off radii snapped to the logarithmic grid) and
  C++ host kernels (radial tables, two-centre integrals), so `jax.grad` cannot be applied to the objective as it is.
  Before any of that is rewritten, the formula the gradient would rest on was checked.
- **Statement checked:** for a basis parameter `p`, `dE_SCF/dp = d/dp ( E[D0; basis(p)] - Tr[E0 S(p)] )`, with the
  density matrix `D0` and the energy-weighted density matrix `E0` of the converged reference held fixed (the same
  structure as the forces). No response of the density matrix and no derivative through the SCF cycle or the
  eigensolver is needed. `E[D0; basis(p)]` is the post-SCF energy of `StaticObservableEvaluator` with the reference
  state and the matrices of the changed basis, so it contains every dependence on the basis, including the
  neutral-atom density and potential built from the first-zeta orbitals.
- **Effect (measured):** Si diamond, DZ (3s, 3p; soft confinement 10 Ha), fixture PSML, PBE, 60 Ry, 2x2x2 shifted k,
  no symmetry, SCF to 1e-9. Central differences, eV per unit of the parameter, SCF against fixed (D, E):
  `V0`(3s) 2.4708e-2, difference 2.3e-5 at h = 0.5 Ha and 2.5e-6 at h = 0.167; `r_i`(3s) -0.17652, 1.3e-4 at 0.05 Bohr
  and 1.4e-5 at 0.0167; `r_c`(3s, zeta 1) -0.3803, 1.8e-2 at 0.353 Bohr and 2.0e-3 at 0.118; `r_c`(3p, zeta 2)
  -0.2246, 2.6e-2 at 0.316 and 2.9e-3 at 0.105; `r_c`(3s, zeta 2) -0.1796, 4.7e-3 at 0.085 (one step size only).
  Every difference measured at two steps falls 9 times when the step falls 3 times: the two derivatives agree and
  differ only by the second-order term of the finite difference. The two parts (the D term and `-Tr[E0 dS]`) are
  5 to 30 times larger than their sum and of opposite sign. Test
  `test_basis_parameter_derivative_needs_no_density_matrix_response` (25 s, 476 MiB): a self-consistency test,
  not a comparison with another code.
- **Not checked:** `V0` and `r_i` of the 3p shell at two step sizes (one step: 3.4e-5 and 5e-6 eV); `r_c` of the 3p
  first zeta (the neighbour set changes within one grid step, the check needs a fixed pattern with a margin); the
  species charge; polarisation shells; symmetry; spin; metals with smearing; more than one species. The cut-off
  steps are whole points of the logarithmic grid (step 0.022), not small steps: with the step 0.004 of the
  optimiser the generator was too slow for this check (dense `eigh` per radial state for a PSML without
  semilocal potentials, D-049).
- **Next:** (1) the tangent of each radial function in each parameter (linear response of the radial equation at
  fixed atomic potential; the split-norm parabola is analytic); (2) matrix elements between tangents and orbitals
  with the existing two-centre and grid kernels, treating a tangent as an extra radial function, plus the
  neutral-atom terms; (3) a generator on the scaled coordinate `r / r_c`, so that the energy is continuous in
  `r_c`.

## D-074: Optimised basis sets always use soft confinement (2026-12-03)

- **Why:** decided by the user for the gradient of the basis enthalpy (D-073). A hard-confined orbital has a kink at
  `r_c`; its derivative in `r_c` is then discontinuous at `r_c` and the kinetic-energy matrix elements of that
  derivative are delicate (slow convergence of the Hankel transforms). With the soft-confinement potential, which
  diverges at `r_c`, the orbital and its derivatives vanish smoothly there.
- **Decision:** every shell of a basis that is optimised, or differentiated in its parameters, has `V0 > 0`. New
  code for the gradient may assume it and should refuse a shell with `V0 = 0`.
- **Effect:** none measured. The optimiser already keeps `V0` within `(0.5, 60)` Ha by default.
- **Not done:** nothing enforces it yet. `ShellBasisSpec.v0_ha` defaults to 0, and `default_basis_spec` (the
  SIESTA presets SZ to TZ2P from `PAO.EnergyShift`) gives hard confinement, which stays as it is for reproducing
  SIESTA defaults.

## D-075: Analytic gradient of the basis enthalpy with tangent orbitals; continuous orbital generator (2026-12-03)

- **Status:** accepted on branch `feature/basis-gradient`; Si DZ on the laptop CPU only. Not connected to
  `BasisEnthalpyObjective` or `optimize_basis_enthalpy` yet.
- **Why:** D-073 showed that the derivative of the SCF energy in a basis parameter is the derivative at fixed
  (D, E). This entry computes that derivative without finite differences of the energy.
- **Decision (generator):** `jax_siesta/species/basis_grad.py`, `continuous_species`. The radial equation of each
  shell is solved in JAX on the grid `r_i = r_c x_i` with fixed `x_i` (400 intervals, logarithmic), with the same
  finite-difference form as the NumPy generator; channel potentials and projectors come from cubic splines of the
  free-atom tables, which `generate_species_from_psml` now returns in `diagnostics["atom_tables"]`. Split zetas use
  SIESTA's parabola at their own radius. Orbitals reach the tables through a natural cubic spline. Nothing snaps
  to a grid point, so the tables are smooth in `r_c`, `V0`, `r_i`, and their tangents are a forward-mode Jacobian
  (`jax.jacfwd`). Three choices differ from the NumPy generator, all to keep the energy smooth. (1) The orbital
  tables end at a fixed `table_radius` (8 Bohr, 481 points), not at the largest cut-off radius. (2) `V_NA` ends
  at the largest radius with a cubic taper 0.2 Bohr wide instead of a cut at a table point. (3) Soft confinement
  is required (D-074): `V0 <= 0` raises.
- **Decision (gradient):** `basis_enthalpy_and_gradient`. Every non-zero tangent `d phi / d p` is added to its
  species as one more radial function with the cut-off radius of its orbital. Overlap, kinetic and
  Kleinman-Bylander matrices and the grid Hamiltonian of the converged density are built once in this extended
  basis with the existing kernels (no SCF); the elements between a tangent and an orbital are contracted with D
  and E. The neutral-atom reference depends on the first-zeta orbitals: its mesh terms use the neutral-atom
  kernel with the tangent tables (it is linear in them) and the Hartree potential of the converged density; its
  pair term (quadratic in the tables) is a central difference of `_neutral_atom_pair_terms`, which was split
  out of `_eval_kb_and_na_pair` for this (code moved, not changed). The volume term is `4 pi P r_c^2` per radial
  function and atom. Restricted to `nspin = 1`, LDA and GGA, no symmetry, no dispersion (raises otherwise).
- **Effect (measured):** Si diamond, DZ, fixture PSML, PBE, 60 Ry, 2x2x2 shifted k, 0.2 GPa, SCF to 1e-9, radii
  between table points (5.406, 3.795, 6.693, 4.808 Bohr), `V0` 10 Ha.
  (a) Generator against the NumPy generator at its snapped radii: overlaps 0.9999998 to 0.9999999. (b) Tangent
  tables against central differences of the tables (h = 1e-3): 2e-8 of 0.1 (orbitals), 1.5e-7 of 4.5e-2 (`V_NA`).
  (c) Gradient against central differences of the SCF enthalpy (h = 0.003 Bohr, 0.015 Ha), eV per unit, value and
  difference: `r_c` 3s zeta 1 -0.228090, 2.0e-7; zeta 2 -0.090886, 1.1e-5; `V0` 3s 0.0244210, 2.9e-9; `r_i` 3s
  -0.186463, 2.4e-7; `r_c` 3p zeta 1 -0.295497, 4.8e-5; zeta 2 -0.110397, 1.1e-6; `V0` 3p 0.0381763, 1.1e-8; `r_i`
  3p -0.0720909, 3.0e-7. Largest relative difference 1.6e-4. (d) The neutral-atom parts are not small: for `r_c`
  of 3s zeta 1 the orbital part is -1.338e-2, the pair part +4.194e-2 and the mesh part -4.194e-2 Ha/Bohr. (e)
  Cost of one call with a warm cache, 16 orbitals extended to 72: SCF and energy 0.39 s, tangents 0.35 s, extended
  matrices 0.32 s, neutral-atom terms 0.22 s, total 1.29 s. The gradient costs 2.3 energy evaluations; central
  differences of 8 parameters cost 16. (f) Optimisation from the same start (8 parameters, box bounds, SCF to
  1e-8, start -199.4288 eV): L-BFGS-B with this gradient stopped after 45 evaluations and 169 s at -200.28842 eV;
  Nelder-Mead reached -200.23930 eV after 400 evaluations and 335 s and had not converged (49 meV higher). In the
  optimisation an evaluation with gradient took 3.8 s on average, not 1.3 s; the cause was not profiled (new
  neighbour sets recompile, D-049). Several parameters ended on their bounds (`r_c` 3s zeta 2 at 2.5, `r_i` 3s at
  2.4, `V0` 3p near 0.5).
- **Found:** (1) In the NumPy generator (and in this one before the taper) `V_NA` is cut at the table point below the
  largest radius, so the energy steps by 1.1 meV each time that radius passes a point of the neutral-atom table
  (0.02 Bohr). With the Si fixture the remainder `V_loc + Z / r` is 4e-5 to 9e-5 Ha at 6.6 Bohr (interpolation
  noise of the fixture), and the total energy moved by 4 to 25 meV with the form of the cut. A real PSML was not
  tried. (2) When a cut-off radius passes a point of the orbital table the energy steps by about 1e-6 eV; a finite
  difference across such a point differs from the gradient by 6e-4 of its value. (3) A linear taper left a kink
  in the energy at every table point (the finite difference of the largest radius was off by 0.8 %); the cubic
  taper removed it.
- **Not checked:** another code; a real pseudopotential; more than one species (written for it, not run);
  polarisation shells and the species charge (not implemented); symmetry, spin, metals; the GPU; larger cells.
  The cost of the extended basis grows with the number of parameters per shell (here 4.5 times the orbitals).
- **Tests:** `tests/test_basis_grad.py` (generator against the NumPy generator, tangents against differences, refusal
  of `V0 = 0`, gradient against differences for all 8 parameters). All are self-consistency tests.

## D-076: Polarisation orbitals in the continuous generator and in the gradient of the basis enthalpy (2026-12-03)

- **Status:** accepted on branch `feature/basis-gradient`; Si DZP on the laptop CPU only.
- **Why:** D-075 covered valence shells only, so DZP, the usual production size, had no gradient.
- **Decision:** `ContinuousShell.n_polarization` (0 or 1), the `P` flag of the shell. The polarisation orbital follows
  the SIESTA convention of D-050: it is the response of the first zeta to a uniform field in the channel `l + 1`,
  solved at the eigenvalue of the first zeta on the same scaled grid, with the first cut-off radius and the soft
  confinement of its shell and SIESTA's source term. It has no parameters of its own, so it depends on `r_c` (first
  zeta), `V0` and `r_i` of its shell and gets one tangent for each. The linear system is solved densely in JAX
  (`jnp.linalg.solve`), so the tangents come from the same forward-mode Jacobian. Polarisation orbitals follow the
  valence shells in the species, as in `generate_species_from_psml`. In the basis volume the polarisation orbital
  counts with the first radius of its shell, so that radius has twice the volume derivative.
  `_radial_hamiltonian` is the part of `_first_zeta` now shared by both.
- **Effect (measured):** Si diamond DZP (3s and 3p double zeta, 3d polarisation), same settings as D-075, 0.2 GPa.
  The 3d orbital against the NumPy generator at its snapped radii: overlap 0.9999999. Its tangents against central
  differences of the table (h = 1e-3): 7e-9 of 3.0e-2 (`r_c`), 1.4e-11 of 2.5e-3 (`V0`), 3.4e-9 of 3.1e-2 (`r_i`);
  exactly zero for the 3s parameters and for the second radius of 3p. Gradient against central differences of
  the SCF enthalpy (h = 0.003 Bohr, 0.015 Ha), relative difference: 3s `r_c` 2.7e-7 and 1.8e-5, `V0` 2.6e-7, `r_i`
  2.0e-6; 3p second `r_c` 6.2e-6, `V0` 8.1e-8, `r_i` 1.4e-6. For the 3p first radius (the largest, 0.014254 eV/Bohr
  after a cancellation of -0.40 from the energy against +0.42 from the volume) the difference is 1.4e-4 eV/Bohr at
  h = 0.003, 3e-7 at h = 0.001 and 6e-7 at h = 0.0005: an error of the finite difference. Cost of one call with a
  warm cache, 26 orbitals extended to 112: SCF and energy 0.83 s, tangents 0.38 s, extended matrices 0.87 s,
  neutral-atom terms 0.23 s, total 2.32 s (the gradient costs 1.8 energy evaluations).
- **Not checked:** more than one polarisation orbital per shell and polarisation of a shell with a semicore
  partner (refused or not tried); a species whose polarisation channel has no projector other than through the
  fixture; another code; a real PSML; an optimisation run in DZP.
- **Tests:** `test_polarisation_orbital_reproduces_the_numpy_generator_and_has_tangents` and
  `test_basis_enthalpy_gradient_with_a_polarisation_shell` in `tests/test_basis_grad.py` (the second peaks at
  1.2 GB, 16 s). Self-consistency tests.

## D-077: Gradient connected to the basis optimiser; smooth bounded mapping; training rounds for Si and SiC (2026-12-03)

- **Status:** accepted on branch `feature/basis-gradient`; laptop CPU, PseudoDojo PSML files of `examples/pseudos`.
- **Why:** D-075 and D-076 gave the gradient for one structure in the physical parameters. An optimisation needs the
  bounds and the ordering of the radii, several training structures and species, and the interface of the existing
  optimiser.
- **Decision:** (a) `MappedBasisSpace.encode_smooth` and `decode_smooth`. Each parameter is
  `lo + (hi - lo) sin^2(u)`, with the same cascading bounds as the existing mapping (an upper bound may be another
  parameter minus a gap), and `decode_smooth` returns the Jacobian of all parameters in `u`, including the
  dependence through the upper bounds. The existing mapping (`decode`) is unchanged for the derivative-free
  methods. (b) `BasisEnthalpyGradientObjective(space, psml_paths, targets, scf_config, pressure_gpa)` with
  `value_and_gradient(u)`, the weighted mean over the training structures of
  `basis_enthalpy_and_gradient`, contracted with that Jacobian. Its orbitals come from the continuous generator,
  the free atom of each species is solved once, and the orbital table reaches to the largest upper bound of a
  radius. It refuses a space with an active species charge, a shell without soft confinement (D-074) and a
  polarisation shell that is not perturbative and single zeta. An SCF that does not converge gives 1e10 and a zero
  gradient. (c) `optimize_basis_enthalpy(method="lbfgs")` runs SciPy's L-BFGS-B in `u` with `max_evaluations` as
  `maxfun` and `maxiter`; the other methods accept the same objective through `__call__`. (d) The pair term of the
  neutral-atom density in the gradient is now a reciprocal-space sum over structure factors
  (`_NeutralAtomDensityPairs`) instead of one two-centre table per tangent; the screened ion-ion part stays a
  central difference of `_neutral_atom_pair_terms(density_part=False)`. (e) The species specifications returned
  by the gradient objective carry the `log_grid_step` of the atom references (the default of `SpeciesBasisSpec`,
  0.022), not that of the space (0.004), see the finding below. (f) Tutorials 12 (Si) and 13 (SiC).
- **Effect (measured):** SiC zincblende DZP, 16 parameters, two structures, 80 Ry, 2x2x2 shifted k, 0.2 GPa: all 16
  components of the gradient in `u` against central differences within 3e-3 of the value (limited by the finite
  difference), unchanged to 7 digits by (d), which takes one evaluation of one structure from 11.6 s to 6.0 s
  (SCF 1.8 s, extended matrices 2.4 s, neutral-atom terms 1.85 s; 26 orbitals extended to 112). Si DZP, 8
  parameters, structures at 5.30 and 5.47 Ang, 80 Ry, 2x2x2 shifted k, start from `default_opt_space_from_psml`
  (radii 5.34, 4.48, 6.80, 5.11 Bohr, `V0` 15 Ha): one evaluation of both structures 7.2 s with the gradient, 2.9 s
  without. At 0.2 GPa L-BFGS-B goes from -228.0480 to -228.9289 eV in 36 evaluations (248 s) and changes by less
  than 0.1 meV in 25 more; Nelder-Mead reaches -228.2158 eV in 35 evaluations (94 s). At 0.05 GPa: -229.2173 to
  -229.7199 eV in 61 evaluations, still falling by tenths of a meV per evaluation; several trial steps give
  enthalpies 8 to 15 eV higher or slow SCF runs. Test in a normal calculation (Si at 5.47 Ang, 4x4x4 k, 150 Ry,
  symmetry, orbitals of the continuous generator passed as species), energy relative to the default TZ2P basis
  (44 orbitals) in meV per atom, orbital volume in Bohr^3 per cell, stress in GPa: default DZP +51.7, 6854, 0.28;
  optimised at 0.2 GPa +64.6, 5104, -2.02; optimised at 0.05 GPa (53 evaluations) -19.5, 6535, -0.52; TZ2P 0,
  10290, 0.00. SiC at 4.36 Ang, same settings, optimised at 0.2 GPa with 31 evaluations (-277.9298 to -278.6405
  eV, 551 s), matrix elements in place of the volume: default DZP +86.3, 49686, 3.98; optimised +21.1, 45630, 0.16;
  TZ2P 0, 142296, 2.55.
- **Found:** (1) The tables of `generate_species_from_psml` other than the orbitals depend on `log_grid_step`. For
  one set of Si parameters the orbitals at steps 0.022, 0.01 and 0.004 agree with the continuous generator to 1e-8
  in the overlap, but the energy of Si (2x2x2 k, 80 Ry) is -227.694, -227.617 and -227.605 eV, against -227.696,
  -227.689 and -227.689 eV for the continuous generator at the same snapped radii. Exchanging single tables between
  the steps 0.022 and 0.004 moves the energy by -37 meV (Kleinman-Bylander projectors, which differ by up to
  1.2e-2), +5 meV (local potential) and +8 meV (core charge): no single table explains the 89 meV. The calculations
  of `jax_siesta.app` use 0.022, the optimisation space 0.004. Before (e) a specification from the gradient
  optimiser gave 42 (Si) and 65 (SiC) meV per atom more than the optimised orbitals in a normal calculation; with
  (e) 6 meV per atom for SiC, which is the snapping of the radii to the radial grid. Which step is closer to
  SIESTA was not determined. (2) L-BFGS-B exceeds `max_evaluations` by the line search in progress (36 for 35, 53
  for 45). (3) The SiC optimisation is not converged at 25 to 31 evaluations and the enthalpy is flat in several
  directions: budgets of 25 and 30 give -278.576 and -278.641 eV with second-zeta radii that differ by up to
  0.6 Bohr, and a run with other SCF mixing settings -278.682 eV after 31. (4) The sparsity pattern of Si at
  5.47 Ang has the same 28054 elements for the default and both optimised bases.
- **Not checked:** another code (the optimised blocks were not run in SIESTA); convergence of the SiC optimisation;
  other starting points and the number of minima; a training set with more than one material; the effect of the
  training on the equation of state beyond the stress at one volume; spin, symmetry, species charge and
  hybrid functionals (refused or not implemented); GPU; the old route on the same problems beyond 35 evaluations
  of Nelder-Mead.
- **Tests:** `test_smooth_mapping_round_trip_bounds_and_jacobian`,
  `test_gradient_objective_refuses_what_the_gradient_does_not_cover`,
  `test_two_species_objective_gradient_in_the_mapped_coordinates` (SiC DZ with the fixture PSML files, the
  gradient in `u` along two directions) and `test_lbfgs_lowers_the_basis_enthalpy_of_silicon` in
  `tests/test_basis_grad.py`. Self-consistency tests.

## D-078: Assessment of a basis by equation of state and bands against ABINIT; enthalpy stopping rule; production runs (2026-12-04)

- **Status:** accepted on branch `feature/basis-gradient`; production runs on Snellius (genoa, 24 cores per job),
  recorded in `examples/basis_optimisation`.
- **Why:** D-077 judged an optimised basis by one total energy and one stress (user, 2026-12-04: show the
  convergence of the band structure and the equation of state, compare with ABINIT, and run the two systems at
  production level with an unlimited budget and a convergence criterion of 5 meV per cell on the basis enthalpy).
- **Decision:** (a) `jax_siesta/app/assessment.py`, used after an optimisation and not inside it.
  `equation_of_state` (uniform scaling, third-order Birch-Murnaghan fit, `fit_equation_of_state`),
  `band_energies_on` (bands at given k-points) and `compare_bands`, which aligns two band structures at the
  valence-band maximum, places the Fermi level in the middle of the reference gap and returns the root mean square
  and the maximum of the deviation over the reference band energies within a window (5 eV); it needs a gap and the
  same number of valence electrons. (b) `optimize_basis_enthalpy` takes `enthalpy_tol_ev`, `tol_iterations`,
  `max_evaluations=None` and `initial_u` for L-BFGS. The run stops after the first iteration at which the best
  enthalpy is less than the threshold below the best enthalpy `tol_iterations` iterations earlier. (c) The
  production script restarts L-BFGS from the best point (empty curvature memory) until a whole restart gains
  less than the threshold, because in D-077 the enthalpy crept by about 1 meV per iteration and then fell by
  80 meV. (d) Plane-wave references with ABINIT built with libpsml (the same PSML files; 60 Ha, 8x8x8 k-points with
  four shifts), frozen in `examples/basis_optimisation/reference/*.json`, nine lattice constants and bands
  along L-Gamma-X-W-K-Gamma. (e) Tutorials 12 and 13 end with this assessment at 6x6x6 k-points and 200 Ry.
- **Effect (measured):** ABINIT: Si a0 5.4691 Ang, B0 87.6 GPa, B0' 4.28, gap on the path 0.610 eV; SiC 4.3801 Ang,
  210.8 GPa, 3.89, 1.364 eV. Production optimisation (three volumes at 0.96, 1.00, 1.04 of 5.47 and 4.36 Ang, 4x4x4
  shifted k, 150 Ry, 5 meV over three iterations): Si at 0.05 GPa 44 evaluations, 604 s, -229.3418 to -229.8245 eV;
  Si at 0.2 GPa 43, 367 s, -228.1725 to -229.0067 eV; SiC at 0.05 GPa 40, 766 s, -278.8526 to -279.1923 eV; SiC at
  0.2 GPa 42, 574 s, -277.9758 to -278.7027 eV. Each needed two rounds, the restart gaining 0.8 to 2.8 meV. Continued
  with a threshold of 0.5 meV over five iterations: 0.4, 0.4 and 0.3 meV more in 8 to 12 evaluations, but 24.3 meV
  in 56 evaluations for SiC at 0.2 GPa (inner confinement radius of Si 3p moves by 1.2 Bohr). Assessment at 8x8x8
  k and 300 Ry, in the order a0 (Ang), B0 (GPa), E0 relative to the default TZ2P (meV per atom), band rms and
  maximum within 5 eV of the Fermi level (meV), gap (eV). Si: default DZP 5.4606, 93.6, +51.2, 76, 355, 0.580;
  default TZ2P 5.4579, 92.9, 0, 49, 171, 0.628; optimised at 0.05 GPa 5.4540, 94.7, -34.4, 60, 260, 0.632; at
  0.2 GPa 5.4293, 100.8, +55.9, 72, 325, 0.625. SiC: default DZP 4.3780, 206.5, +83.5, 46, 139, 1.268; default
  TZ2P 4.3736, 211.5, 0, 20, 124, 1.346; optimised at 0.05 GPa 4.3691, 223.1, -75.0, 28, 154, 1.375; at 0.2 GPa
  4.3639, 248.3, +38.1, 95, 408, 1.368.
- **Found:** (1) Optimised bases are lower in energy and, at 0.05 GPa, closer to plane waves in the bands near the
  gap than the default DZP, but their equation of state is worse: shorter a0 and larger B0, growing with the basis
  pressure (SiC B0 +6 % and +18 % against -2 % for the default DZP). The energy rises too fast on expansion. (2) At
  0.2 GPa nothing but the range of the orbitals improves. (3) Outside the window the lowest valence band of Si at
  Gamma is 0.50 eV too high with both optimised production bases (0.10 and 0.15 eV with the default ones); cause
  not identified. (4) All Si bases, TZ2P included, give a0 0.008 to 0.040 Ang below and B0 6 to 15 % above ABINIT.
  For one Si basis `log_grid_step` 0.022, 0.01, 0.004 give a0 5.4512, 5.4579, 5.4593 Ang with B0 94.4, 94.2, 94.0 GPa
  and the same bands (6x6x6 k, 200 Ry): the radial grid step of D-077 accounts for 0.008 Ang and for none of the
  bulk modulus. (5) The 5 meV rule with one restart missed 24 meV in one of four runs.
- **Not checked:** SIESTA runs of the optimised blocks; other starting points; the cause of (3) and of the
  remaining offset in (4); k-point convergence of either code beyond the meshes used; a training objective with
  stress or energy differences; metals and spin (`compare_bands` refuses a reference without gap).
- **Tests:** `tests/test_basis_assessment.py` (fit on constructed data; alignment, window and refusals of
  `compare_bands`; Si DZP, pressure of the fitted curve against the stress tensor within 0.5 GPa),
  `test_lbfgs_lowers_the_basis_enthalpy_of_silicon` (stopping rule, unlimited budget, restart).

## D-079: BOBYQA in the basis optimiser; timing against siesta-opt with SIESTA (2026-12-04)

- **Why:** In the SIESTA-driven optimiser (`siesta-opt`, gitlab.com/abotello/Siesta_basis_opt) BOBYQA is the
  preferred refinement method. The question was whether it fits jsiesta and what an optimisation costs by each route.
- **Decision:** (a) `optimize_basis_enthalpy(method="bobyqa")` calls `pybobyqa.solve` (Py-BOBYQA, optional, imported
  on use; extra `bobyqa` in `pyproject.toml`) with bounds of 5 pi on every unconstrained coordinate, as siesta-opt.
  It takes either objective and the value only. `method_options` passes `rhobeg`, `rhoend`, `npt`;
  `max_evaluations=None` is allowed (the run ends at `rhoend`). No enthalpy stopping rule for it. (b) The comparison
  is a recorded run in `examples/basis_optimisation/siesta_opt_comparison`, with the parameter space of siesta-opt
  read from a file so that both routes have the same bounds and starting vector.
- **Effect:** Si DZP, 0.05 GPa, 6x6x6 k, 200 Ry, laptop (i7-10510U, 4 cores), BOBYQA `rhobeg` 0.15, `rhoend` 1e-3,
  single runs. siesta-opt with SIESTA 5.4.2 on 4 MPI ranks: 97 evaluations, 292 s, 3.0 s each. jsiesta, same 12
  parameters, symmetry on: 85 evaluations, 275 s, 3.2 s each. jsiesta on the 8-parameter space of the gradient
  objective without symmetry: BOBYQA 132 evaluations, 692 s (5.2 s each), -229.9150 eV; L-BFGS 28 evaluations,
  611 s (21.8 s each, SCF to 1e-7), -229.9167 eV. Test `test_bobyqa_lowers_the_basis_enthalpy_of_silicon` (18 s).
- **Found:** (1) For the same `PAO.Basis` block jsiesta with its own generator is lower in energy than SIESTA: 59 meV
  per cell for the default DZP, 102 meV at the soft-confined starting block (`log_grid_step` 0.022; 32 meV at
  0.004), 124 to 152 meV at the final bases of the jsiesta routes. The offset is not constant (D-040 had 28 meV
  for one DZ block). The basis of the jsiesta run in the siesta-opt space is, in SIESTA, 76 meV above the one
  siesta-opt found (-229.6300 against -229.7063 eV; default DZP -229.6336). (2) The bases of the 8-parameter runs
  are the lowest in SIESTA as well (-229.7881 and -229.7932 eV). (3) With the input on standard input, as siesta-opt
  passes it, `mpirun` did not start SIESTA in the shell of these runs; a wrapper gives the input as an argument.
  (4) siesta-opt names its extra `pybobyqa`, which PyPI does not have (the package is `Py-BOBYQA`).
- **Not checked:** which part of the generator causes the offset; other machines, core counts, systems or repeated
  timings; reuse of the density matrix between jsiesta evaluations; BOBYQA with a failed SCF (the value 1e10 enters
  its model); the full test suite, `make check` and `make kg`.

## D-080: Orbital generator aligned with SIESTA 5 (2026-12-07)

- **Why:** For the same `PAO.Basis` block jsiesta with its own generator was 99 to 148 meV per cell below SIESTA
  5.4.2 (D-079), and a basis optimised in jsiesta was not optimal in SIESTA. Bases must transfer to SIESTA.
- **Decision:** `generate_species_from_psml` follows `atom.F` of SIESTA 5.4.2, read from its source.
  (1) Radial grid `r_i = b (e^{a i} - 1)` with a = 0.001, b = 0.01 Bohr (`NewAParameter`, `NewBParameter`; fields
  `log_grid_step`, `log_grid_b` of `SpeciesBasisSpec`); it was a = 0.022. (2) An explicit radius moves to the
  nearest grid point and then to the next odd-numbered one (`Restricted.Radial.Grid`); a radius from the split
  norm does not. (3) PSML tables are resampled with cubic splines, not linearly. (4) Second-zeta radius of a
  preset size from sqrt(tail norm) = split norm (`PAO.SplitTailNorm`; `split_tail_norm=False` gives the SIESTA 4
  rule). (5) A shell without soft confinement gets SIESTA 5's default, 40 Ry from 0.9 of the cut-off radius
  (`PAO.SoftDefault`), in the preset sizes and in a block without `E`; a negative `ri_bohr` is a fraction of
  the radius; the radius from the energy shift is that of the hard-wall orbital. `format_pao_basis_block` always
  writes `E`. (6) Screening by the valence density of the file scaled to the ionic charge, as SIESTA; the
  self-consistent atom is kept for a file without that density. (7) `PAO.EnergyShift` defaults to 0.01 Ry in the
  fdf route and in `Calculation` (was 0.02). (8) With projectors in the radial equation the dense
  diagonalisation is replaced by shift-invert Lanczos with banded solves and the Woodbury formula (equal to the
  dense result to 1e-11; the Si fixture took 320 s per call on the new grid, now 0.7 s).
- **Effect:** Si, 6x6x6 k, 200 Ry, laptop. Radii equal to SIESTA's to the six digits it prints; orbitals of a
  block with ionic charge overlap SIESTA's to 3e-8 or better. Energy against SIESTA: start block of D-079 -4.0 meV
  (was -99), earlier final basis -5.7 (was -148), default DZP -5.3 (was -146); with SIESTA's `.ion.xml` tables
  jsiesta is -5.2, the same at 400 Ry. The continuous generator of `basis_grad` is 0.46 meV from the NumPy one at
  the same radii. `examples/basis_optimisation/siesta_opt_comparison` rerun: final bases in jsiesta and in SIESTA
  -229.8273 / -229.8212 (12 parameters, BOBYQA), -229.8057 / -229.7993 (8, BOBYQA), -229.8027 / -229.7972 eV
  (8, L-BFGS), differences 6.1, 6.4, 5.5 meV; the 12-parameter basis is in SIESTA 115 meV below the result of
  siesta-opt from the same start and 188 meV below the default DZP (single runs).
- **Contributions before the change** (start block, against SIESTA's tables): grid 73 meV (with radii moved by up
  to 0.07 Bohr), linear interpolation 21 (local potential in `V_NA` -28, projectors +12, core -3), self-consistent
  ion 4.7 at q = 0.065; for the default DZP also the missing soft confinement and the split rule.
- **Changed defaults:** every energy from a generated basis changes. The numbers of D-073 to D-078, of tutorials
  12 and 13 and of `examples/basis_optimisation` (other than `siesta_opt_comparison`) were measured with the old
  generator and are not redone. Tests adjusted: guards against a vanishing derivative in two finite-difference
  tests (the reference point moved), a noise floor of 5e-5 eV per unit in one, the fdf default.
- **Not checked:** the constant 5.2 meV (in Ena - Eions + DEna; not a mesh effect); elements other than Si,
  semicore shells, `PAO.SplitNormH`, TZ sizes and a second polarisation orbital against SIESTA; PSML files without
  semilocal potentials against SIESTA (SIESTA needs them); the Tier A fallback of `load_species`, which still
  interpolates linearly.

## D-081: Review round, Phase 0: inputs that cannot be honoured are errors; no silent numerical fallbacks; Features page (2026-12-14)

- **Why:** A review of the code as a user would meet it (examples and about 40 deliberate input mistakes run on
  the laptop; physics and efficiency by reading) found inputs that gave a different calculation with exit status 0:
  `LatticeConstant 5.47 A` read as Bohr, a missing lattice run in a 1 Bohr cube, `DFTU.Proj`, `kgrid.Cutoff`,
  `MeshCutof` reduced to one warning line, `SolutionMethod OMM` and `SaveRho` dropped without a message, an
  unsupported functional that passed `--check` and then ended in a traceback. In the numerics: a radius of 6.0
  Bohr when the energy-shift search found no root, a rank-deficient overlap transform that left spurious states
  in the spectrum, and Libxc functionals that need the Laplacian evaluated with a Laplacian of zero. Three
  hand-written feature lists (README, landing page, `MEMORY.md`) disagreed.
- **Decision (input and interface; `io/fdf.py`, `app/`):** (1) Every number is read by one set of helpers
  (Fortran `d` exponents everywhere); an unknown unit is an error that lists the accepted ones; a lattice is
  required (`LatticeConstant` alone is not a cell; both lattice blocks are an error); block errors name the
  block, the line and the expected fields; `NumberOfAtoms` and `NumberOfSpecies` are checked; the list form of
  `kgrid.MonkhorstPack` is read. (2) Labels are classified: supported; accepted without effect (print control);
  SIESTA options that change the calculation and are not implemented, and labels close to a supported one
  (similarity 0.8 or more): `UnsupportedFeatureError`, exit status 2, all labels listed at once; requested
  outputs that are not produced: one line; other unknown labels: a warning with a suggestion. The override is
  `--ignore-unsupported` / `from_fdf(ignore_unsupported=True)`. Warnings go to the header, a final block,
  standard error, `<label>.json`, `calc.info["warnings"]` and `warnings.warn(JSiestaWarning)`. (3) The functional
  is resolved in `from_fdf`, `from_structure` and `with_config`; exceptions `JSiestaError`, `InputError`,
  `UnsupportedFeatureError`, `InstallationError`, `SCFConvergenceError`, `NumericalBreakdownError`
  (`app/errors.py`, subclasses of the built-in ones used before); exit status 2 input or installation, 1 not
  converged, 3 numerical or internal, no traceback without `--traceback`. (4) `run(must_converge=None)` raises
  `SCFConvergenceError` with `.results` unless `SCF.MustConverge F` or `must_converge=False`; the command writes
  `.FA.unconverged`, `.EIG.unconverged`, `.bands.unconverged` for a run that did not converge. (5) One run
  directory (`--out-dir`, else the current directory; `run_dir=` in Python) for reading and writing restart
  files; `%include` and pseudopotentials stay relative to the input file. (6) One table of user defaults
  (`app/defaults.py`: DZP, 0.01 Ry, LDA, 300 Ry, 300 K, 1 Bohr magneton per atom for `nspin` >= 2) for both
  routes; the fields of `SCFConfig` keep their values (150 Ry, PBE) for the lower-level code and tests. Setting
  names are validated; `electronic_temperature_k`; "options in effect" in the header and `"settings"` in the
  json. (7) `--check` and `Calculation.check()` load the library, resolve the functional, build the pattern, the
  k-points and the mesh, and print sizes, the closest pair of atoms (error below 0.2 Ang) and a memory estimate
  with its formula. `core/ffi.py`: a `JSIESTA_FFI_LIB` that is not a file is an error.
- **Decision (numerics):** (8) `pao_generator`: the energy-shift radius is searched in 2 to 12 Bohr first (same
  radii as before, bit for bit), then down to 0.5 Bohr or out to the end of the grid minus 4 Bohr; an unbound
  free state or no root raises `ValueError` naming the shell; the old split rule raises where it returned 0.72
  of the radius. (9) `scf/eigensolver.py`: Cholesky when the smallest eigenvalue of S(k) exceeds 1e-8 of the
  largest, else canonical orthogonalisation with the discarded directions as zero columns, whose states are
  placed 1e3 Ha above the largest row sum of the reduced Hamiltonian (never occupied, zero coefficients).
  `overlap_conditioning` and a line in the report; the driver warns below a ratio of 1e-6 and when directions are
  discarded. `electron_count_residual` (Tr[D S] - N) is checked after the SCF: warning above 1e-6 N, error above
  1e-3 electrons. (10) `xc/functional.py`: a Libxc meta-GGA flagged as needing the Laplacian is rejected at
  resolution (flag read from Libxc through the loaded library, with a frozen list of the 48 ids of Libxc 6.2.2
  as a second check). No C++ change.
- **Decision (documentation and packaging):** `docs/features.toml` (68 entries: 23 validated, 18 self-consistent,
  4 experimental, 13 planned, 10 not planned) is the one source of the Features page (second tab), of the summary
  on the landing page and of the table in `README.md` (`docs/_features.py`, `make features`; the build fails on a
  cited test, document, fdf label or Python name that does not exist). `mcp` moved to the extra `kg`; the vendored
  modules and `kg` are no longer installed. No licence yet (owner's decision pending).
- **Effect:** Si example: total energy -229.758466 eV before and after. With the old code a 6x6 overlap with one
  eigenvalue 1e-12 and 8 electrons gave Tr[D S] = 6 and a Fermi level outside the gap; now 8 and inside. Results
  for a well-conditioned overlap are bitwise equal (random pencils; Si fixture at three k-grids). Radii of the six
  example pseudopotentials at 0.01 and 0.02 Ry are bitwise equal; none used the 6.0 Bohr radius. The synthetic
  fixtures of `tests/fixtures/psml` did, for every p and d shell (unbound states): they now need explicit radii
  (`test_hybrid_with_spin_orbit_coupling_for_an_atom`, `test_basis_enthalpy` smoke check). Full suite on the
  laptop, 6 GB cap: 322 passed, 48 skipped (26 external references, 22 CUDA), 2 failed; of the two, the Co test
  above passes after its change, and the strict Sphinx test failed on a package under construction at that moment
  (the same build passed before and is to be rerun).
- **Changed behaviour for existing inputs:** an input without a lattice, with an unknown unit, or with an
  unimplemented option stops; options that were ignored without a message (`SCF.Mix.First`, `SCF.Mixer.Variant`,
  `SCF.Mixers`, `SolutionMethod` other than `diagon`) are errors; `from_structure` without a functional or cutoff
  now uses LDA and 300 Ry (tests and tutorials that relied on PBE and 150 Ry state them); `nspin` >= 2 without
  moments starts from 1 Bohr magneton per atom; a run that does not converge raises in Python; overlap directions
  with eigenvalues between 1e-10 and 1e-8 (absolute) were kept and are now discarded by the relative rule.
- **Not checked:** the SIESTA parity tests (no SIESTA on this machine) and the GPU tests; the claim that SIESTA's
  `atom.F` also stops for an unbound state (from memory, source not read); the Laplacian flag bit with Libxc 5 and
  7; `--check` counts k-points before symmetry reduction; only tutorial 1 was executed again (3 and 9 changed by
  one explicit keyword each); the quickstart sample output in the documentation is older than D-080.

## D-082: Review round, Phase 1: ASE calculator, faster k-point solve, analysis output, occupation functions, fixed spin moment (2026-12-14)

- **Why:** After D-081 the code refused wrong inputs but still lacked what makes single points usable: a driver for
  relaxation, sensible cost with k-points, the output a SIESTA user asks for, and occupations for metals.
- **Decision (ASE; `jax_siesta/interop/ase.py`):** `JSiesta(Calculator)` with energy, free energy, forces, stress
  (jsiesta's stress is ASE's, (1/V) dF/d(strain); only the Voigt order is applied), moments; `Calculation.from_ase`,
  `Results.to_ase`. The package stays "static single points": relaxation, equations of state and the rest are
  ASE's. Species and basis are built once; each SCF starts from the previous density matrix mapped onto the new
  sparse pattern by (row orbital, column orbital, lattice shift). `energy` is the energy extrapolated to zero
  width (ASE's documented meaning), `free_energy` the one the forces derive from. A request for the energy alone
  runs without forces; a later request for the same atoms adds them without an SCF. A cell with three independent
  vectors is required; `pbc=False` only withholds the stress.
- **Decision (solve; `scf/eigensolver.py`, `scf/driver.py`, `observables/bands.py`):** (1) Bloch sums as one matrix
  product per lattice vector when n_cells N^2 <= 4 n_edges (`_cell_plan`), per edge otherwise. (2)
  `build_monkhorst_pack_mesh(time_reversal=True)` folds k and -k for `nspin` 1 and 2 (used by `Calculation` when
  symmetry is off; refused by `run_scf` for `nspin` 4 and 8). (3) Two-pass solve in k chunks from a memory budget
  (64 MiB, `JSIESTA_K_BATCH`). (4) The energy-density matrix is built once after the loop; the density matrix from
  the occupied bands plus a margin, with a fallback when a dropped band has an occupation above 1e-14 in magnitude; real phases at real k;
  assembly tables on the device as int32. (5) Band energies without eigenvectors (host `eigvalsh`), one overlap
  transform for the spin channels. Triangular solves in place of the explicit inverse were slower on the CPU and
  are not used.
- **Decision (analysis; `observables/populations.py`, `dos.py`, `volumetric.py`, `io/cube.py`):** Mulliken
  populations in every report (`WriteMullikenPop` 1 per orbital, 2 atom-pair overlap populations), Hirshfeld
  charges with the free-atom densities of the pseudopotential files (SIESTA uses the basis orbitals: numbers
  differ), `Results.dos` / `pdos` and `%block ProjectedDensityOfStates` (`.DOS`, `.PDOS`, `.pdos.json`), mesh
  functions (`rho`, `delta_rho`, `v_hartree`, `v_electrostatic`, `v_total`) as cube or XSF files for `SaveRho` and
  related keywords, a line with HOMO, LUMO and gap. `run(compute_forces_stress=False)` /
  `JSiesta.ForcesAndStress F`, and `Results.with_forces_and_stress()` to add them later.
- **Decision (occupations; `scf/occupations.py`):** Fermi-Dirac, Gaussian, Methfessel-Paxton (order up to 10) and
  cold smearing with x = (e - mu) / (k_B T) as in SIESTA; generalised entropy so that F = E - sigma S is
  stationary; energy extrapolated to zero width E0 = (E + (p - 1) F) / p with p = 2 (Fermi-Dirac, Gaussian),
  2N + 2 (Methfessel-Paxton of order N), 3 (cold). For functions whose count is not monotonic in the Fermi level
  the search starts from the Gaussian root and scans +-8 sigma. Negative occupations use the weighted form of the
  density matrix. Fixed spin moment (`Spin.Fix`, `Spin.Total`; `nspin` 2) with one Fermi level per channel;
  `fermi_level_ev` is their mean.
- **Decision (installation and provenance):** scikit-build-core builds `cpp/` on `pip install .` and puts the
  library in `jax_siesta/_lib` (lookup: `JSIESTA_FFI_LIB`, the package, `cpp/build`); an editable install does not
  run CMake, so `make venv` and `make ffi` work as before. Libxc is required by the build unless
  `JSIESTA_USE_LIBXC=OFF` (it was a CMake warning); found through `LIBXC_ROOT`, a CMake package, `pkg-config`,
  system directories. The build pins the header of `jaxlib` 0.4.x (a library built with the 0.4.38 header runs
  under jaxlib 0.10.2; the reverse is refused at registration). The installed library carries the path of the
  Libxc it was built with: a wheel is for the machine that built it. Release is the default build type. Every run
  prints a provenance block (version, commit, libraries, compiled library, devices, threads, input and
  pseudopotential checksums; `JSIESTA_PROVENANCE=minimal`) and stores it in `<label>.json` with
  `schema_version` 1; `jsiesta --info`, `--quiet`, `--threads`, `--no-cache`; the compilation cache is on for the
  command (`~/.cache/jsiesta`), opt-in from Python. Measured: wheel build 14 to 17 s; Si example from an installed
  wheel -229.758466 eV; second run of the command with the cache 3.8 s against 5.9 s (Si), 3.7 against 5.8 s (H2O).
- **Effect (laptop CPU, 8 cores, other jobs running, +-20 %):** solve per SCF iteration Si2 DZP 6x6x6 0.42 ->
  0.04 s (0.028 s folded, 216 -> 112 k-points), the same with `nspin` 2 0.87 -> 0.06 s, Si8 2x2x2 0.137 ->
  0.030 s, Si64 at Gamma 0.25 -> 0.18 s (the mesh part, about 2 s, is unchanged); D, E and forces within 1e-13 of
  the earlier code; peak memory of the first case 750 -> 430 MiB; bands on the full mesh 3 to 5 times faster.
  Without forces and stress: Si example 6.5 -> 5.1 s, H2O 2.7 -> 2.4 s (later runs of a process). ASE: stress
  against ASE's numerical stress 1.7e-5 eV/Ang^3, forces 8e-6 eV/Ang; H2O relaxes in 3 BFGS steps, 35 SCF
  iterations with the warm start against 42 (Si SZ, 3 steps: 22 against 16, worse); Si DZP at 100 Ry a0 5.490 Ang,
  B0 90.4 GPa. Simple-cubic H, widths 0.05 to 0.3 eV: Fermi-Dirac F moves by 56 meV, E0 by 0.99 meV
  (Fermi-Dirac), 0.13 meV (Methfessel-Paxton 1), 0.30 meV (cold). Fermi-Dirac results are bitwise as before.
  dF/dm against (mu_up - mu_down) / 2: 3.7e-5 eV. Against SIESTA 5.4.2 with its basis (`User.Basis`), by hand
  with `JSIESTA_SIESTA_BIN`: total energy 1.8e-5 eV and Fermi level 1.5e-5 eV for the three functions and for a
  fixed moment. Full suite, 6 GB cap: 473 passed, 52 skipped (external references, CUDA), 0 failed; Sphinx -W clean.
- **Changed behaviour:** `Results.kmesh`, `.EIG` and the report list the folded k-points for `nspin` 1 and 2 (as
  SIESTA); the ASE `energy` of a default run is (E + F) / 2; `OccupationMPOrder` without `MP` and `Spin.Total`
  without `Spin.Fix` are errors (SIESTA ignores them); `Results.downfold` refuses a run that is not Fermi-Dirac or
  has a fixed moment.
- **Upstream issue found:** SIESTA 5.4.2 prints, for cold smearing, a free energy with the entropy term of the
  opposite sign (FreeEng - Total +3.16e-4 eV against -3.16e-4 eV here for simple-cubic H): its cold free energy
  is not the energy its forces derive from.
- **Confirmed, not fixed:** with symmetry every geometry recompiles six functions (2.6 of 5.5 s per geometry for
  Si2): `_StaticByIdentity` hashes by identity, and the compiled code reads `_trev_sign_jax` and `_axial_rot_jax`
  from the engine. Fix: pass those arrays through `jit_arrays()` / `bound()` and key the static argument on shapes.
- **Not checked:** `nspin` 4 and 8, MD, NEB and vibrations through ASE; `.DOS` and `.PDOS` against files written
  by SIESTA (layout from `pdos.F90`); GPU; the gated SIESTA tests in an unattended run (`siesta_bin` is not set in
  `tests/external_refs.local.toml`); the memory model of the k chunks with the cell plan (conservative); tutorials
  not executed again (tutorial 4 now calls `Results.dos`); the CUDA build through pip, macOS, the CI job and Libxc 5.2.3
  (Ubuntu 24.04) were not run.

## D-083: Review round, Phase 2 (first part): radial tables of generated species; electrostatics of slabs, molecules and charged cells (2026-12-14)

- **Why (tables):** the generator wrote orbitals, the neutral-atom density and potential, the core density and the
  projectors on uniform grids of 401 (201) points by linear interpolation, and built the Hartree potential of the
  neutral-atom density by the trapezoid rule on that 401-point table. Measured against converged tables (PBE,
  200 Ry): Si DZP -0.26 meV per cell, H2O DZP -22.0 meV, bcc V SZP -191.6 meV per 2-atom cell; forces 2.7e-5,
  8.1e-3, 4.9e-3 eV/Ang. Nearly all of it is the trapezoid Hartree potential (H2O -21.4, V -188 meV); linear
  interpolation is 0.3 to 5 meV; the orbital spacing matters when semicore and valence orbitals share one table
  (V: +1.45 meV at 0.018 Bohr).
- **Decision (tables; `species/pao_generator.py`, `basis_grad.py`, `psml.py`):** every table is a cubic spline of the
  function on the logarithmic grid, taken up to its own radius; spacing 0.005 Bohr for orbitals, 0.01 Bohr for
  the neutral-atom tables (`PAO_TABLE_SPACING_BOHR`, `NA_TABLE_SPACING_BOHR`; `n_pao_grid` is a minimum); the
  neutral-atom density and V_NA = V_loc + V_H are built on the logarithmic grid, as in SIESTA, then splined;
  projectors keep 201 points (finer changed nothing). The continuous generator uses the same tables (V_H on a
  four times finer grid with Richardson extrapolation). `unify_species_tables` splines up to each function's cut;
  table lengths now differ between species, so it runs for every calculation with several species. No
  renormalisation (norm within 2.5e-10 of 1 with splines; SIESTA does not renormalise). No C++ change.
- **Effect (tables):** energies of generated bases move by +0.27 meV per cell (Si DZP), +22.0 meV per molecule (H2O
  DZP), +191.7 meV per cell (V SZP), and are within 0.013, 0.016 and 0.117 meV of converged tables. Generation
  0.7 -> 1.0 s per species; run times unchanged within 1 s. Si DZP equation of state (8x8x8, 300 Ry): a0 5.47873
  -> 5.47858 Ang, B0 88.94 -> 88.96 GPa (ABINIT 5.4691 Ang, 87.6 GPa). NumPy against continuous generator: 0.384
  meV (0.387 before): the two solvers, not the tables.
- **Explained, not a defect:** Si DZP is 4.98 meV per cell below SIESTA 5.4.2 (5.19 meV with SIESTA's own tables;
  0.02 meV from refining them). About 5.0 meV is the two-centre neutral-atom term: SIESTA uses `chlocal` for
  Eions and the pair term while its V_NA table implies another local charge; SIESTA's formula with the consistent
  charge reproduces jsiesta to 1 micro-eV (1.75 meV chlocal against -laplacian V_loc, 3.25 meV V_NA table against
  V_loc + V_H, the latter not traced further); 0.43 meV is SIESTA's printed Ena against its own exact formula.
- **Closed:** the V_NA cut at a table point is at most 6 micro-eV for real PSML files (remainder at the radius
  1e-15 Ha for Si, 2e-6 for O); the 1.1 meV step of D-075 belongs to the synthetic fixture. The 0.8 meV steps in
  a radius scan are the radius snapping to the logarithmic grid (0.0135 Bohr). The "1 + 1e-4" norm predates D-080.
- **Found, open:** for bcc V the analytic force differs from the finite difference of the energy by 9.5e-4 eV/Ang
  at 200 Ry and 2.7e-4 at 500 Ry (SZ, h = 0.005 Ang), independent of the tables: a mesh effect with semicore
  orbitals, to be traced in the force code or the grid kernels. `integrals/two_center.py::_pack_pao_tables` and
  `mesh.py` use `np.interp` when tables of different length reach them without `unify_species_tables`.
- **Why (electrostatics):** `NetCharge` and `pbc=False` were accepted without correction or check; no dipole.
- **Decision (electrostatics; `grid/electrostatics.py`, `observables/multipoles.py`):** vacuum along a direction
  is found from the planar average of the atomic density (at most 1e-6 e/Bohr^3 at the cut) or declared by
  `pbc=False`; `pbc=False` with atoms overlapping across that boundary is an error, and the ASE calculator passes
  `atoms.pbc` through. Dipole p = -integral of r delta-rho with the cut in the widest gap; undefined (NaN) along
  periodic directions. Slab dipole correction (`Slab.DipoleCorrection`) and a field along the slab normal
  (`%block ExternalElectricField`) enter the Hartree energy, E = 2 pi p^2 / V - E_field p, so potential, forces
  and stress follow by differentiation; the cut is fixed per geometry. For an isolated charged system the
  Madelung correction -q^2 E_M (Ewald sum, any cell) is added to the energies; no eigenvalue shift, not in the
  stress. Charged bulk and slabs: a warning that nothing is applied. A correction or field needs exactly one
  vacuum direction, an orthogonal stacking vector and, for a field, no symmetry.
- **Effect (electrostatics):** water layer, 12 to 24 Ang cell height: corrected energy constant to 7.8e-7 eV
  (uncorrected moves by 52 meV, slope -2 pi p^2 / A to 0.21 %); vacuum potential step 4 pi p / A to 4.3e-5 eV.
  Forces and stress changes against finite differences 2.9e-6 eV/Ang and 4.9e-7 eV/Ang^3. H3O+ in boxes of 9 to
  15 Ang: 1/L slope -20.467 against -20.428 eV Ang; corrected spread 0.105 of the uncorrected. Ewald constants
  2.8372975, 3.6392334, 4.5848621. Against SIESTA 5.4.2 with its basis: water dipole 2.0e-5 e Bohr; correction
  energy 1.7e-7 eV; forces change 4.5e-6 eV/Ang; Madelung energy 1.1e-7 eV. Neutral bulk results bitwise as before.
  Water dipole: 1.43 D with DZP (SIESTA the same), 1.75 D with TZ2P at 0.001 Ry (complete basis, PBE: 1.80 D).
- **Not checked:** the field against SIESTA; slab correction with `nspin` above 1 or a non-diagonal cell; GPU;
  SIESTA comparison of generated bases for elements other than Si; equations of state of the other Si bases;
  V DZP (above the 4 GB cap used). Stored numbers of tutorials and examples with O, H or V are stale.

## D-084: Orbitals on the mesh are cut at a zero node of their table (2026-12-14)

- **Why:** the force discrepancy for bcc V left open in D-083. The analytic force was right; the discrete energy
  had jumps. The mesh kernels cut each orbital at its radius, which falls between two nodes of the table, so the
  spline stepped from about 2e-5 to zero there. A mesh point crossing a cut sphere changed the density by up to
  1.8e-7 e/Bohr^3 (187 events in a scan for V, at 2.7051, 3.0208 and 4.8393 Bohr: the 3s, 3p and 3d radii). A
  finite difference sees jump / h: 6e-4 eV/Ang at h = 0.001 Ang, 1.9e-3 at 0.00025 Ang. Term by term at fixed
  D and E: kinetic, Pulay, KB, neutral-atom pair agree to 2e-8 eV/Ang; neutral-atom mesh term 4.5e-4, exchange
  and correlation 1.2e-4. The SCF Hamiltonian equals dE/dD to 2.2e-10 Ha.
- **Decision (`grid/mesh.py::_continuous_cut_radius`, used by `_pack_basis_grid_buffers`):** the cut radius of each
  shell on the mesh moves out to the first table node at or beyond the radius from which the table is zero (at
  most one spacing, 0.005 Bohr). The function represented is the same; the step is gone, a kink in the slope
  stays, as for any confined orbital. All mesh consumers share the buffers, so H = dE/dD holds. No C++ change.
- **Effect:** V SZ, 200 Ry, force against finite difference of F: 2 to 4e-5 eV/Ang for h <= 0.001 Ang (was 6e-4
  to 1.9e-3); stress 5e-6 eV/Ang^3 (was up to 3.8e-4). Si DZP: free energy 4e-11 Ha, D 8e-9. H2O DZP: energy
  1e-9 eV, force on O 1.9e-5 eV/Ang (a correction: the O cut jumped too). Sr: 1.7e-5 -> 8.8e-6 eV/Ang.
- **Note on tests:** strain steps of 1e-5 (`test_stress_components.py`) move no mesh point across a cut sphere and
  could not see this. Finite-difference steps of 0.01 Ang are spoiled by the curvature of the egg-box term; use
  0.001 Ang or less. New `tests/test_force_consistency.py` (4 tests, 46 s), each failing with the old cut.
- **Not checked:** V at 500 Ry with a small step; V SZP and DZP; meta-GGA, spin, symmetry and GPU after the change;
  species read from SIESTA ion files, where a table without a zero node keeps its radius.

## D-085: Kerker preconditioner for Hamiltonian mixing (off by default); symmetry engine static by shape (2026-12-14)

- **Why:** the review asked for a preconditioner against charge sloshing in long metallic cells, and D-082 left the
  recompilation of six functions per geometry with symmetry.
- **Measured first (iterations to dDmax, dHmax 1e-5; default adaptive Tikhonov-Pulay on the sparse H):** the
  automatic weight already falls with cell length (V 1x1 to 1x8: 0.099 to 0.060). Si bulk 5; water layer 10; V
  bcc SZ 1x1/1x2/1x4/1x8: 5/5/8/9; graphite 1/2/4 cells: 6/6/7; Sr fcc 1 to 8 cells: 5/5/5/6; bare Si(001) DZ
  1000 K, 4/8/16/32 layers: 11/15/24/36; H-capped 4/8/16: 11/14/16. SIESTA 5.4.2 with its defaults: 18 for 4
  layers, no convergence in 300 for 8, diverges for 16 layers and for V 1x4.
- **Decision (`scf/preconditioner.py`, `scf/mixer.py`, `scf/driver.py`):** with `kerker_q0sq_ry > 0`
  (`JSiesta.Mix.Kerker.q0sq`) the mixer works on the effective potential on the mesh, with the step x + w P F,
  P(q) = (q^2 + p q0^2) / (q^2 + q0^2), P(0) = 1, on the charge channel; the next Hamiltonian is H0 + vmat(v), one
  more vmat per iteration. Weight 0.7 when on and none is given. `nspin` 1 and 2, LDA and GGA; refused with
  exact exchange, meta-GGA, DM mixing. Off by default: with q0^2 = 0.3 Ry it costs one iteration for bulk Si
  (6) and two for the water layer (12). Gains: Si(001) 8/16/32 layers 12/16/33, V 1x4/1x8 6/6, graphite 5/5/5,
  Sr 4/4/4/4, O2 11 (13). A run that reaches the iteration limit in a cell longer than 30 Bohr warns with the
  recipe. SIESTA's `SCF.Kerker.q0sq` is not reused: there it acts on charge mixing only.
- **Checked:** end point independent of the mixer (8-layer slab: energy 2.9e-7 eV, forces 5.9e-5 eV/Ang, stress
  1.4e-7 eV/Ang^3); option off is bitwise the default. Energies of all variants within 2e-5 eV per cell.
- **Decision (symmetry; `symmetry/engine.py::compile_key`, `_StaticSymmetry` in `scf/driver.py` and
  `observables/forces.py`):** the engine's arrays (time-reversal signs, axial rotations, Cartesian rotations, atom
  map) travel as traced arguments; the static argument compares by (type, number of operations, mesh shape,
  `nspin`, edge and segment counts). Si2 DZP, five volumes: compilations per further geometry 6 -> 0 (3 before
  the force functions adopted the key), trace and compile time 10.0 -> 0 s for four geometries; energies, forces
  and stress identical. A geometry with another group order compiles again.
- **Not checked:** the cost per iteration of the preconditioner; SIESTA parity tests with symmetry (need the
  spglib build of SIESTA); the preconditioner with fixed spin moment and with the slab dipole correction.

## D-086: Frozen SIESTA references; comparisons for V, Sr, O2, SrO and diamond (2026-12-14)

- **Why:** the comparisons with SIESTA ran only on the machine with the binary; everywhere else, CI included, they
  were skipped (30 external skips), and only H, C, O and Si were covered.
- **Decision (`jax_siesta/testing/frozen_refs.py`, `freeze_references.py`, `siesta_adapter.py`):** each comparison
  stores its SIESTA runs in `tests/fixtures/references/siesta/<case>.json`: the input, SHA-256 of each
  pseudopotential, SIESTA's version and build lines, parsed results, an excerpt of the output, `.FA` / `.EIG`
  where read, and SIESTA's `.ion.xml` tables (xz, deduplicated; 967 kB in all; no user, host or home path:
  checked on every write). `JSIESTA_REFS_MODE`: `auto` (live when the binary is configured, else frozen),
  `frozen` (a changed input or pseudopotential fails, it does not skip), `live` (SIESTA runs and must equal the
  stored run: numbers 1e-5, tables 1e-6), `freeze`. Marker `frozen_reference`; regenerate with
  `python -m jax_siesta.testing.freeze_references --all`. The directory is under `tests/fixtures` because the
  knowledge-graph check counts other JSON files under `tests` as untracked. The Features page shows which
  validated features have a frozen reference. CI runs them (job not run).
- **Effect:** 18 comparisons run without SIESTA, tolerances unchanged; external skips 30 -> 19 (left: sets and
  binaries absent here, and the tm2 pseudopotentials, which are not in the repository).
- **New cases (`tests/test_siesta_parity_cases.py`; SIESTA's basis and mesh, PBE, one displaced atom; tolerance
  1.5 times the measured difference):** total energy, forces, stress: V bcc SZP 1.2e-3 eV, 1.3e-3 eV/Ang, 3.2e-4
  eV/Ang^3; Sr fcc SZP 5.7e-4, 4.9e-5, 9.8e-6; O2 triplet DZP 1.2e-3, 1.4e-2, 3.3e-5; SrO DZP 3.7e-4, 4.4e-4,
  1.1e-4; diamond DZP 4.7e-3, 1.8e-3, 7.0e-4. Eigenvalues up to E_F + 5 eV within 7.1e-4 eV (V) and 1.6e-4 eV
  (others); Mulliken charges 7e-6 e; O2 moment exact. jsiesta is lower in energy in every case.
- **Explained:** the O2 force difference is SIESTA's tabulated neutral-atom pair term (its derivative is 0.11 % off
  the exact formula, jsiesta 0.009 %; implied 1.42e-2 against 1.40e-2 eV/Ang measured).
- **Open:** (1) diamond: under strain jsiesta's pair term is 0.031 % off SIESTA's exact formula (SIESTA's table
  0.0005 %); it accounts for the stress difference (6.1e-4 of 5.9 to 7.0e-4) and 82 % of the force difference.
  Probably the local-charge definition of D-083; not traced. (2) V: the pair term explains 2.4e-4 of 1.3e-3
  eV/Ang and 1.0e-4 of 3.2e-4 eV/Ang^3; the rest changes with the cutoff (force 9.9e-4 at 120 Ry, 1.29e-3 at
  200 Ry, 2.6e-4 at 400 Ry) while the energy difference does not; semicore bands 5 to 7e-4 eV below SIESTA's.
  Kept as a strict expected failure with the numbers. (3) The docstring of `energies_ev["neutral_atom"]` says
  Ena + DEna; it is Ena + DEna - Eions.
- **Not checked:** the CI job; the comparisons that stay live-only (fully relativistic set, SIESTA files byte for
  byte, HONPAS, the sr-05 matrix, symmetry and meta-GGA builds of SIESTA, Co).

## D-087: Set-up cost and memory with system size: grid plan, sparse pattern, threads (2026-12-14)

- **Measured first (`python -m jax_siesta.testing.bench_setup`; laptop, 4 cores, LDA, 100 Ry, under load +-20 to
  50 %):** the pattern, the plan and the kernels were already linear in atoms (exponents 0.9 to 1.0). What
  limited the size was the peak of the grid-plan build, 7 to 8 times what the plan keeps (112-byte records per
  entry and an edge hash): Si64 SZ +1408 MiB, Si216 SZ +3761, Si64 DZP +3879; Si512 SZ and Si216 DZP were killed
  at 6 GB in that stage. The pattern builder cost 290 bytes of peak per edge and a global sort. Above
  n_atoms^2 n_shifts = 64e6 (about 1540 Si atoms) the kernels fell back to a serial path 25 to 100 times slower.
- **Defect found:** on that fallback path `EdgeHashMap::pack_key` packed the two orbital indices into overlapping
  bit fields; keys collided beyond 16384 orbitals, so results above the limit could be wrong. Keys are now two
  words, injective.
- **Decision (`cpp/src/grid_ffi.cpp`, `species/psml.py`):** (1) the atom-block plan is built by a two-pass sweep
  over atoms (count, prefix, fill); the peak is at most 1.06 times the kept plan. (2) `vmat` and `dfscf`: each
  thread owns a range of atoms balanced by work and all threads write one block buffer (the 256 MB cap on
  per-thread copies is gone); `rhoofd` hands out chunks of points dynamically. (3) Above
  `JSIESTA_GRID_DENSE_BLOCK_LIMIT` (64e6) the atom-pair table is an open-addressing hash, with one message on
  stderr; the CUDA and plane-wave paths still need the dense table. (4) The pattern builder finds neighbouring
  atom images with a k-d tree and writes each atom-pair block at its sorted position; the previous builder stays
  for `extra_edges`. New exported symbol `jsiesta_grid_plan_revision()` (2); no FFI signature changed. `make
  bench` writes `reports/bench`.
- **Effect:** plan peak Si64 SZ +197 MiB, Si216 SZ +506, Si64 DZP +450, 64 water molecules DZP +286 (was +2306);
  gradient plan Si64 DZP +4597 -> +1179 MiB, 12.0 -> 8.4 s. Pattern Si512 DZP 5.4 s, +3563 MiB -> 1.6 s, +981 MiB.
  Kernels at 8 threads, Si64 DZP: `dfscf` 10.1 -> 7.1 s, `rhoofd` and `vmat` within noise; Si216 SZ 1.25 ->
  0.97, 1.23 -> 0.96, 4.73 -> 3.97 s. Hashed table: bitwise equal, 1.2 to 2 times slower than dense. `rhoofd`,
  `vmat` and the density-matrix derivative are bitwise the same for 1, 2, 3, 4 and 8 threads (before: 1.5e-15
  and 1.5e-12). With one thread every result (D, E, H, energies, forces, stress, pattern) is bitwise that of the
  previous code; at 8 threads D differs by 1.4e-12 relative, the earlier thread dependence of `vmat`. Si512 SZ
  now runs an SCF at 3.6 GB.
- **What limits now:** Si216 DZP passes set-up and the mesh operations at 2.9 GB, and its first SCF iteration needs
  3.3 GB more (dense solve at Gamma, `scf/`); for Si512 DZP the two-centre integrals peak at +2.9 GB
  (`integrals/`).
- **Not checked:** CUDA (not compiled here: above the limit the GPU kernels take the edge path and print a wrong
  reason); the speed of the hashed table was not tuned; Doxygen not regenerated.

## D-088: Where the remaining differences with SIESTA come from: local charge, on-site kinetic table, SIESTA's forces (2026-12-14)

- **Status:** findings only; no production code changed. The open points of D-086 (diamond, V) and the 3.25 meV
  of D-083 (Si).
- **Pair term, both codes compared by formula.** SIESTA: Ena = J[rho_NA, rho_NA] + Z^2/R - J[rho_chl, rho_chl],
  with rho_chl the `chlocal` table (`atom.F`: finite-difference Laplacian of `vlocal`, cut where
  abs(r V_loc + 2Z) < 1e-5 Ry, renormalised to Z). jsiesta: Z^2/R - J[n, n] + 2 J[rho_NA, n] with n the atomic
  orbital density, no Laplacian. The difference is J[rho_L', rho_L'] - J[rho_chl, rho_chl], rho_L' = rho_NA - n:
  for C 2.9e-5 Ha at 2 Bohr. The one-centre terms agree (C: 10.369252 against 10.369251 Ha).
- **Measured against that prediction (SIESTA - jsiesta):** diamond energy +5.20 meV predicted, 4.75 measured;
  diagonal stress -6.2e-4 eV/Ang^3 predicted, -5.9 to -7.0e-4 measured, the same from 120 to 600 Ry. Si: 5.01
  predicted, 5.21 measured; stress 4.1e-4 against 4.3e-4. V 4.73 meV, O2 -1.26 meV. The Si tests compare energy
  and forces only, and the force of this term vanishes in the diamond structure, so Si looked like an energy
  offset. This replaces the attribution of the 3.25 meV in D-083 (Si: `chlocal` against `vlocal` 4.79 meV, cut
  of the `vna` table 0.21 meV).
- **Diamond force difference (1.8e-3 eV/Ang):** SIESTA's forces follow its interpolated Ena table (matel, 0.0314
  Bohr). With the table error of SIESTA's printed Ena added, E(jsiesta) - E(SIESTA) is flat over +-0.02 Ang
  (-4.919, -4.918, -4.920, -4.918, -4.921 meV). jsiesta: central difference -0.743202 against analytic -0.743248
  eV/Ang.
- **On-site kinetic energy, a defect in both codes.** The kink of a confined orbital at r_c makes the kinetic
  integrand fall as k^-2. jsiesta (`cpp/src/two_center.cpp`, k <= 60 per Bohr, 1024 points) against the radial
  integral: V 3s -0.30 meV, 3p -0.19, O 3d -0.27, Sr 4s -0.13, O 2s -0.13, C 2s -0.04. An emulation of SIESTA's
  matel grid gives V 3s +0.29, 3p +0.16. Together: Tr(D dT) = -6.7 meV for bcc V and the semicore bands 5 to
  7e-4 eV below SIESTA's. The comment "converged for 3s/3p semicore" in that file is wrong for the on-site term.
- **Fix tried and taken out.** The radial integral for on-site T moves generated-basis energies by +0.027 meV
  (Si DZP), +0.21 (H2O), +3.81 (V SZP) and brings V kinetic 8.53 -> 2.68 meV and the eigenvalues 7.1e-4 ->
  2.6e-4 eV of SIESTA. It breaks `test_basis_grad.py` (3s r_c: 0.2120 against 0.2099; bound 0.1 %): the energy
  then depends on r_c through the upper limit and the tangent misses 0.5 R'(r_c)^2 r_c^2 dr_c/dp. A larger k cut
  in C++ (240) fails the same test by 0.26 %. Patch kept outside the repository; to be redone with the boundary
  term.
- **V forces.** SIESTA's are not the derivative of its energy: analytic minus central difference (1e-3 Ang) is
  +8.0e-4, -5.7e-4, +5.3e-4 eV/Ang at 120, 200, 400 Ry (1.7e-3 with LDA at 200 Ry); jsiesta's is within 8e-5.
  At 200 Ry the 1.29e-3 difference is 5.7e-4 that, 2.4e-4 SIESTA's Ena table, 0.6e-4 the pair definition, and
  about 4e-4 not identified (3 to 5 % of either code's change between 200 and 400 Ry). The expected failure is
  renamed `test_v_bcc_forces_and_stress_siesta_not_variational`, bounds unchanged.
- **Matrices against SIESTA (`CDF.Save`):** S within 8.7e-7 (C) and 2.3e-6 (V); overlap gradient within 6.9e-7;
  H off-site within 3.3e-5 eV (C). SIESTA's files carry real harmonics with the factor (-1)^m for odd m.
- **Reported, not confirmed by a test:** `io/siesta_files.py` does not apply that sign when it reads or writes
  DM and H, which would make a restart from a SIESTA DM wrong between odd-m and even-m orbitals.
- **Not explained:** the mesh-dependent 4e-4 eV/Ang (and up to 2.5e-4 eV/Ang^3) of V; the off-diagonal stress of
  diamond (-1.1e-4, -2.2e-4); 0.8 meV of the V total. SIESTA's T only through the emulation.

## D-089: SIESTA's sign of real harmonics in exchanged matrix files (2026-12-15)

- **Defect:** SIESTA's `rlylm` (`spher_harm.f`) carries the Condon-Shortley factor, Y_SIESTA = (-1)^m Y_jsiesta
  (its p orbitals are -y, z, -x); jsiesta's harmonics (`cpp/include/jsiesta/math_utils.hpp`) have none. The order
  of orbitals is the same. `io/siesta_files.py` exchanged DM, H and S without the factor s_mu s_nu, so every
  element between an odd-m and an even-m orbital had the wrong sign in files read from or written for SIESTA.
  Energies, forces, eigenvalues and populations do not depend on it, which is why no parity test saw it; the one
  test that exchanges matrices with a running SIESTA had never run (it needs the binary), and fails on the old
  code (DM difference 0.097).
- **Measured (SIESTA 5.4.2, its basis), max difference without / with the sign:** distorted H2O DZP: S 1.22 /
  5.2e-7, DM 1.28 / 1.0e-4, H 30.3 / 1.1e-4 eV; Tr(DS) 5.52 / 8.000000. Displaced diamond DZP: S 0.547 / 8.7e-7,
  H 10.95 / 1.6e-4 eV. Restart of jsiesta from SIESTA's DM: first Harris energy off by -4.9 eV and 20 iterations
  (15 cold) without the sign, within 2e-10 eV and 7 iterations with it. SIESTA from a jsiesta DM (H2O): first
  E_KS 6.7 eV too high and 28 iterations (21 cold) before, exact to the printed digits and 6 iterations now.
- **Decision:** `siesta_orbital_signs(basis)`, `siesta_edge_signs(pattern, basis)`; applied in `read_dm`,
  `write_dm`, `read_nc_restart`, `write_siesta_nc` (S, H, DM, EDM, all spin components) and
  `write_restart_files`. `read_dm`, `write_dm` and `read_nc_restart` take a required keyword `basis=` (API
  change). The layout-only functions stay in the file's convention. The exchange test compares only the elements
  the file holds (jsiesta's pattern is larger: Si 49686 against 32102 elements). New
  `tests/test_siesta_orbital_phase.py` with a frozen SIESTA run of H2O.
- **Not affected:** cube, PDOS, Mulliken, bands, DOS output. `band_states` coefficients and the downfolding
  trial orbitals and `hr.dat` follow jsiesta's sign.
- **Not checked:** spin-polarised, non-collinear and spin-orbit files against SIESTA; f orbitals against a SIESTA
  run; the `.nc` read path in the frozen test (by hand only); sisl; why SIESTA's pattern holds fewer elements.

## D-090: Grid-cell sampling, averaged inside the SCF by default (2026-12-15)

- **What SIESTA does (`grdsam.F`, called from `final_H_f_stress.F`):** after the SCF, with the density matrix
  fixed, `dhscf` is called with all atoms displaced by each point of `Grid.CellSampling` (fractions of the fine
  mesh cell; block, or list `[n1 n2 n3]`), and the mesh energies, the dipole, the mesh forces and the stress are
  averaged with the origin. The final total energy is the averaged one; the forces are then not derivatives of
  it.
- **Egg-box before (PBE, DZP, 8 positions along the diagonal of a mesh cell, peak to peak):** O atom 100 Ry 0.45
  meV and 0.048 eV/Ang; O atom 150 Ry 2.57 meV and 0.121 eV/Ang (worse than at 100 Ry); H2O 100 Ry 2.36 meV and
  0.191 eV/Ang; Si 2x2x2 k 0.17 meV and 9e-4 eV/Ang.
- **Decision:** `SCFConfig.grid_cell_sampling` and `grid_cell_sampling_scf` (default true; fdf
  `JSiesta.Grid.CellSampling.SCF`). By default the mesh Hamiltonian and mesh energies are averaged over the
  displaced positions in every SCF iteration, and forces and stress loop over the displacements (the strain
  derivative strains the displacement with the cell): energy, forces and stress stay consistent. SIESTA's
  post-SCF average is the option. Positions are traced, nothing recompiles per displacement; off is bitwise the
  previous code. `InputError` with symmetry, nspin 4 and 8, hybrids, meta-GGA, rVV10, slab dipole correction or
  external field, and Kerker in the SCF mode. The dipole is not averaged; a malformed block line is an error.
- **Measured:** one point (0.5, 0.5, 0.5), O atom 150 Ry: 0.085 meV and 0.0040 eV/Ang (30 times less); seven
  points 0.001 meV and 6e-5 eV/Ang. H2O 100 Ry, 7 points: force ripple 0.0057 eV/Ang in the SCF mode, 0.0154
  post-SCF. Force against central differences (H2O): 6e-6 eV/Ang in the SCF mode, 2.6e-3 post-SCF. O2 triplet
  7e-6 eV/Ang, Si stress 1.7e-7 eV/Ang^3. Cost per SCF iteration, H2O 150 Ry: 1.9 times with 1 point, 3.5 with
  3, 12.9 with 7 (the C++ cache of mesh plans holds 4, so plans are rebuilt every iteration; not changed).
- **Against SIESTA 5.4.2 (post-SCF mode, H2O, one point, SIESTA's basis; frozen case `h2o_grid_cell_sampling`):**
  the change of the forces due to sampling (up to 0.0669 eV/Ang) agrees within 1.7e-4 eV/Ang, the change of the
  energy (-1.1120 meV) within 2e-8 eV.
- **Not checked:** the default SCF mode has no external reference (finite differences only); stress against
  SIESTA; more than one point against SIESTA; spin with k-points; charged cells; GPU. Sum of forces of the Si
  test with sampling 8.1e-4 eV/Ang, recorded, not compared with the unsampled value.

## D-091: On-site kinetic elements from the radial integral; open-ended tangents in the basis gradient (2026-12-15)

- **Why:** D-088: the sum over k <= 60 per Bohr misses up to 0.32 meV per on-site kinetic element (kink at r_c).
- **Decision (`integrals/two_center.py`, `species/basis_grad.py`):** after the C++ call, on-site T between
  functions of the same (l, m) is the radial integral 0.5 int (R'^2 r^2 + l(l+1) R^2) dr with the orbitals
  splined through the zero at r_c and Gauss-Legendre quadrature per spline piece; on-site T between different
  (l, m) is zero. The symmetry path uses the same routine. No C++ change (comments corrected). Off-site T
  needed nothing: k = 60 against 400 changes it by at most 2e-4 meV at 1 Bohr.
- **Gradient:** the derivative of the upper limit is 0.5 R'(r_c)^2 r_c^2 dr_c/dp. The tangent of an orbital does
  not vanish at r_c (it equals -R'(r_c) dr_c/dp; checked to 1e-8 for Si 3s), so tangent-orbital elements are
  integrated with the tangent's end open plus the end term -0.5 R_a(c) R_b'(c) c^2. The first attempt (D-088)
  closed the tangent to zero, which adds 0.5 R'^2 r_c^2 too much per diagonal element (measured 4.49e-5 against
  4.48e-5 Ha for Si 3s). Orbitals themselves keep the imposed zero: with an open end the 1e-6 to 5e-6 the tables
  reach at r_c breaks the 5e-7 Ha spacing bound of `test_radial_tabulation.py`.
- **Measured, on-site T against an independent quadrature (meV, before -> after):** V 3s -0.315 -> -0.017, V 3p
  -0.202 -> -0.012, Sr 4s -0.136 -> -0.010, O 2s -0.129 -> 0.000, O 3d -0.267 -> 0.000, C 3d -0.083 -> 0.000
  (reference uncertain by 0.01 to 0.06 meV for SIESTA's tables). Hard sphere exact to 2e-14 relative. Gradient
  against finite differences of the SCF (Si DZ): 3s r_c1 6.8e-4 -> 4.3e-5 relative, 3p r_c1 6.4e-5 -> 1.5e-4,
  3s r_c2 3.3e-4 -> 4.5e-4; bounds of `test_basis_grad.py` unchanged.
- **Energies of generated bases move:** Si DZP +0.027 meV, H2O DZP +0.208 meV, V SZP +3.81 meV.
- **Against SIESTA (frozen references, jsiesta - SIESTA total, meV):** V -1.21 -> +2.57, Sr -0.57 -> +0.73, O2
  -1.19 -> -0.39, SrO -0.37 -> +0.92, C -4.75 -> -4.69; V kinetic -8.53 -> -2.68, V eigenvalues 7.1e-4 -> 2.6e-4
  eV. The totals of V, Sr and SrO are further from SIESTA than before because jsiesta's error used to cancel
  SIESTA's own table error (same sign for Sr 4s and O 2s) or the pair-term difference (V).
- **Tolerances widened in `tests/test_siesta_parity_cases.py` (to 1.5 times the measured value):** V total and
  free energy 2e-3 -> 4e-3 eV; O2 neutral-atom 8e-4 -> 3e-3; SrO total and free 6e-4 -> 1.5e-3; SrO Mulliken
  1.5e-5 -> 8e-5 e; C Hartree 1e-5 -> 2.5e-5. The SrO and C ones rest on SIESTA's kinetic table as emulated in
  D-088, not on a direct reading of SIESTA's T.
- **Not checked:** live SIESTA; the basis gradient for a semicore species; `tests/test_packaging.py` stores a Si
  energy that was already stale after D-083 (runs only with `JSIESTA_TEST_PACKAGING=1`).

## D-092: `PAO.Basis` grammar of SIESTA 5.4.2 and charge confinement (2026-12-15)

- **Audit against `basis_specs.f` (`repaobasis`) and `atom.F`:** before this, `Q` and `F` were errors, the type
  token and `PAO.SplitNormH` with a block were ignored silently, `n=` had to be one token, radii had to be all
  given or all zero, and a line of integers could be read as a scale line.
- **Decision (`app/basis.py`, `species/pao_generator.py`):** the reader follows `repaobasis`: optional `n`,
  options `P`, `E`, `Q`, `S`, `F` in any order, radii lists with zero (energy shift or split norm), negative
  fraction and repetition of the last value, scale line only if its first token is a real number. An
  `InputError` for what jsiesta cannot honour or SIESTA changes silently: basis types other than `split`, scale
  factor other than 1, `P` where SIESTA falls back to non-perturbative polarisation, `Q` outside [0, 100),
  unknown or repeated options, missing occupied shell, non-perturbative polarisation keys. `F` per shell warns
  (no effect in SIESTA for a split basis).
- **Charge confinement:** V_Q = -Z exp(-lambda r) / (2 sqrt(r^2 + delta^2)) Ha (`build_vsoft`; the manual omits
  the sign), defaults lambda 0, delta 0.01; added to the first-zeta problem; split zetas and the perturbative
  polarisation orbital inherit it. In the basis gradient and the optimiser Q is a constant of the shell; shells
  with Q stay optimisable in r_c, V0 and r_i, tangents within the bound of `test_basis_grad.py`.
- **Generator rules taken from `atom.F` on the way (every generated basis moves slightly):** the singular radius
  of the soft confinement is the grid point after the nearest one plus 1e-6, and a negative r_i is relative to
  it; the energy-shift radius is interpolated; the polarisation orbital is solved at the eigenvalue minus the
  confinement energy; split zetas are orthogonalised to the smoothed inner shells of the same l (was missing: Sr
  5s second zeta 0.43 -> 9e-6).
- **Against SIESTA 5.4.2, each code generating its basis (max difference of R(r)):** Si and O DZP 1.0 to 2.7e-4
  before, at most 2.3e-5 now; H2O with SIESTA's charge-confinement block 2.9e-5; O anion 2.5e-5; Sr 3.9e-5 (4p
  semicore 1.4e-4). Effect of Q on the energy, SIESTA and difference: H2O -821.26 and -0.06 meV; anion +1707.55
  and +0.18; SrO +297.51 and +0.06. Effect of Q on forces within 5e-5, 1.4e-4 and 1.1e-3 eV/Ang. Frozen cases
  `pao_charge_confinement_{h2o,anion,sro}`. Si default DZP against SIESTA -4.98 -> -5.35 meV per cell (stored
  expectation updated, same tolerance).
- **Not explained:** SrO with the generated basis is 4.2 meV from SrO with SIESTA's tables, with or without Q;
  Sr 4p 1.4e-4. Absolute forces of these molecules differ from SIESTA's by 4.2e-2 (H2O) and 6.5e-2 eV/Ang (SrO)
  also with SIESTA's own tables at this mesh: reported as the position of the mesh relative to the atoms, not
  checked here.
- **Not done:** non-perturbative polarisation, scale factors other than 1, `FilterCutoff`.

## D-093: Partial-spectrum eigensolver on the host; mixer history donated (2026-12-15)

- **Where the memory went (Si216 DZP, 2808 orbitals, 5.4 M edges, 100 Ry, Gamma):** set-up 1.44 GB, seed grids to
  3.1 GB, mixing history +0.79 GB, dense solve +0.3 GB transient, `mixer.step` +1.68 GB transient; peak 6.1 GB.
  The 3.3 GB attributed to the dense solve in D-087 was mostly the mixer.
- **Decision 1 (`scf/mixer.py`):** the mixer steps donate their history buffers. Results bitwise the same; peak
  of the step +0.86 GB.
- **Decision 2 (`scf/subset_solver.py`):** `SCFConfig.eigensolver` (`auto`, `full`, `partial`) and `eigenstates`;
  fdf `Diag.Algorithm` (MRRR, Expert, ELPA select partial; D&C, QR, NoExpert full) and `NumberOfEigenStates` with
  SIESTA's meaning. Partial: Cholesky factor of S(k) on the host once per geometry (canonical orthogonalisation
  under the same conditioning criterion as the full path), per iteration `sygst`/`hegst`, `syevr`/`heevr` for
  the lowest n states (default occupied + max(16, occupied/4)), back-substitution, occupations in a compiled
  step. If the highest computed state has an occupation above 1e-14 in magnitude at any Fermi level, max(n/2,
  16) states are added and the iteration solved again; the output reports it. `auto`: partial on a CPU from
  1000 basis functions, full below and on any other device (GPU path unchanged). Bands, DOS, PDOS, `.EIG` and
  downfolding diagonalise the converged H themselves and are not affected; exchange uses only D.
- **Measured (laptop under load from other jobs, +-20 % or worse):** solve per iteration Si216 DZP 4.6 to 5.1 ->
  2.3 to 2.5 s (+300 -> +60 MB); Si64 DZP 3x3x3 9.4 -> 4.0 s; Si512 SZ 2.11 -> 1.94 s; below 1000 orbitals at
  Gamma partial is 10 to 25 % slower. Si216 DZP now completes an SCF: 9 iterations, 190 s (242 s with the full
  solver), peak 5.2 GB. Partial against full: D within 2e-11, SCF energies identical, forces within 3e-13
  eV/Ang, stress within 2e-14 eV/Ang^3 (insulator, Methfessel-Paxton and cold metals, fixed moment, nspin 4,
  symmetry-reduced meshes).
- **Rejected with numbers:** `lax.linalg.eigh(subset_by_index)` fails on CPU; Chebyshev-filtered subspace
  iteration: one degree-12 pass 1.8 s against 1.55 s for the whole `syevr`, 5 to 6 passes needed, and both scale
  as N^3 when the number of states grows with N; reduction by matrix products 2 times slower than `sygst`.
- **Not checked:** GPU; hybrids and nspin 8 with the partial solver; timings on a quiet machine. Beyond about
  5000 orbitals the next step is a distributed or GPU subset solver (ELPA, `cusolverDnXsyevdx`) or a method
  without eigenvectors.

## D-094: Local resolution of the identity for exact exchange, as an option (2026-12-15)

- **Existing route measured (four-centre integrals of Gaussian fits, HSE06, 8 threads, laptop under load):** per
  build water DZP 0.12 s, (H2O)2 1.65, (H2O)4 15.9, (H2O)8 104 s (1.26 M quartets); Si2 SZ 3x3x3 k 38.8 s, Si8 SZ
  231 s, Si2 DZP 3x3x3 688 s. Memory about 0.5 GB; the cost is per quartet.
- **Decision (`hfx/local_ri.py`, `cpp/src/lri.cpp`; `HFX.Method LocalRI`, `SCFConfig.hfx_method`):** products of
  orbitals on atoms A and B are expanded in auxiliary functions on A and B, fitted in the metric of the
  functional's kernel; auxiliary functions per species from products of the fit Gaussians (L up to 2 lmax + 2,
  at most 4, the limit of the integral engine), selected by pivoted Cholesky (`HFX.RI.Threshold` 1e-4,
  `HFX.RI.ExtraThreshold` 1e-2); blocks stored once per species pair and displacement; contraction in C++.
  HSE06 and PBE0, molecules and k-points, nspin 1 and 2. Forces and stress are not implemented: `InputError`.
  The four-centre route stays the default.
- **Time per build:** (H2O)8 104 -> 1.9 s, Si8 SZ 231 -> 7.8 s, Si2 DZP 3x3x3 688 -> 11.1 s (the last with a
  different screening and fit for the four-centre number); Si64 SZ 63 s in 2.1 GB (four-centre not run).
- **Accuracy against the four-centre route, self-consistent:** water, water dimer, O2 triplet: total energy within
  0.2 meV per atom, eigenvalues within 4.1 meV. Si2 with k-points: 4.7 meV per atom and 8.5 meV; the exchange
  energy stays 2.8 to 3.7 meV per atom off for any threshold tried (attributed to the L <= 4 limit, not
  shown). Against HONPAS (Si, exchange energy per cell): 9.8 meV with local RI, 0.28 meV four-centre.
- **Why not the default:** misses 1 meV per atom for bulk Si; no forces.
- **Not checked:** nspin 4 and 8; periodic PBE0; thread-count independence of the contraction; Si64 accuracy.
  Other schemes (global RI, ISDF, ACE) were set aside without measurement. The Gaussian fit costs about 10 s per
  run for water DZP in both routes (no disk cache).

## D-095: Projector set of a PSML file chosen by the spin mode; spin-orbit input that cannot be honoured is an error (2026-12-15)

- **Defect (since the first commit):** the generator took the first `<nonlocal-projectors>` block of a PSML file
  in every spin mode. With a fully relativistic file that lists the scalar-relativistic block first, `Spin
  spin-orbit` with a generated basis ran without spin-orbit coupling and without a message: Bi atom, non-collinear
  and spin-orbit both -2116.9265 eV. On the `User.Basis` route the j of the ion projectors was dropped: no
  spin-orbit coupling there either, and an ion file with lj projectors used without spin-orbit counted
  projectors twice.
- **What SIESTA 5.4.2 does (`initatom.f`, `atom.F` `get_psml_kbprojs`):** with spin-orbit the lj set, and it stops
  if the file has none; without, the scalar-relativistic set, and it stops if only lj projectors exist.
- **Decision (`species/psml.py` `select_psml_set`, `pao_generator.py`, `app/basis.py`):** spin-orbit runs use the
  j-dependent projectors on every route, other runs the scalar set, independent of block order; a file with only
  lj projectors is averaged over j with a warning (SIESTA stops). Orbitals always come from the scalar or
  j-averaged potentials, so they are the same in both modes. `InputError`: spin-orbit when no species has
  j-dependent projectors, or a fully relativistic file without them; `Spin spin-orbit+onsite` (was run as the
  off-site form). Warning when only some species have them. Each species reports its projector set.
  `Calculation.with_config` rebuilds the species when the spin-orbit mode changes.
- **Three more defects found next to it:** (1) the generator cut a projector without an `rcut` attribute at 2.0
  Bohr: 86 % of the norm of the Bi projectors lost, atom 10.4 eV too low; no file in `examples/pseudos` is
  affected. (2) `psml.py` resampled projectors linearly on 201 points: 0.31 eV per Bi atom; now a cubic spline on
  0.005 Bohr. (3) A file with semilocal potentials, no projectors and no ion file gave a zero nonlocal part; now
  an error.
- **Measured (Bi atom, SZ, PBE):** spin-orbit minus non-collinear 0 before, -0.670 eV now. Against SIESTA 5.4.2
  with its ion file: -0.7646242 against -0.764614 eV (frozen case `bi_atom_spin_orbit`); both totals 21 meV from
  SIESTA's, not traced. Te atom: -0.560 eV and 1.729 mu_B with the old code, -0.4235 eV and 1.783 now (not
  compared with SIESTA).
- **Suspect earlier results:** the spin-orbit comparison with the meta-GGA build of SIESTA (D-058 and nearby) ran
  on linearly interpolated projectors and could not be repeated here (no reference configured); the statement of
  D-028 that j-averaging is what SIESTA does was wrong.
- **Not checked:** GPU; Te against SIESTA; the fully relativistic PseudoDojo comparison below nspin 8.


## D-096: GPU check of the review branch on an A100; test changes that follow from it (2026-12-15)

- **Runs (Snellius, `gpu_a100`, commit 190a2a9; record in `reports/perf/job30625541/`, not in git):** jobs
  30618290 (first check), 30622470 (diagnosis), 30625541 (check in the corrected environment), 30625542 (timing),
  30633810 (classification of failures, timing with jax 0.12.1); CPU jobs 30634244 and 30634411 for the Co
  parity tests. 2.17 GPU-hours.
- **Environment defect, not a code defect:** with the libraries of the CUDA module on `LD_LIBRARY_PATH` every
  cuSolver call of jaxlib fails (`gpusolverDnCreate failed`); the module is needed for the build only. Recipe in
  `docs/development/validation_runs.rst`.
- **Result:** CUDA build without warnings. Seven calculations on CPU and GPU of one node agree to 3e-12 eV and
  3e-11 eV/Å (slab with dipole correction: 5e-7 eV/Å, 13 against 18 iterations). CUDA and profiling tests 28 of
  28, device paths 85 of 85, hybrid tests 29 of 29, frozen SIESTA references 26 passed. The hashed pair table on
  the GPU falls back to the per-edge kernel with the right message and makes a Si run about twice as slow.
- **Eight tests failed on the GPU only, by their construction:** six compare two runs bit for bit (the CUDA mesh
  kernels accumulate with atomics; differences 1e-15 to 6e-12, and for a metal slab 15 against 12 iterations of
  one configuration); `ffi_ping` has no CUDA registration; a subprocess could not import the package.
  **Decision:** `tests/device_equality.py`: bitwise on the CPU as before, a bound on the GPU; the thread-count
  test skips on the GPU; the ping runs on the CPU device; the subprocess gets `PYTHONPATH`. The GPU bounds were
  written without a GPU.
- **Timing against the recorded A100 numbers:** those were taken with jax 0.12.1. With that version 190a2a9 is
  faster than the tree they were recorded with (cold total Si64 16.0 against 18.2 s, Si512 63.2 against 98.4 s).
  With the pinned jax 0.4.38 the first force call compiles twice as slowly (Si64 first-geometry forces and stress
  +99 % PBE, +106 % R2SCAN; cold total +25 to +29 %). Si512: SCF 23.8 against 50.5 s, 1.64 against 1.85 s per
  iteration. Peak host/device memory: Si216 11.8/3.5 GB, Si512 30.5/9.0 GB.
- **Found by the cache replay, not a GPU matter:** the two Co parity tests against SIESTA (`co_hcp`, `co_afm`;
  they need references that the laptop does not have) pass at a09189f and baf5c72 and fail from bc2da03. Cause
  shown by switching it off: D-091, +7.0 to +7.6 meV per Co atom in the kinetic energy, +3.7 meV in the total,
  away from SIESTA (co_afm total: +1.8 to +9.2 meV per cell). Same direction and size as for V in D-091.
  **Decision:** bounds widened to 1.3 times the measured residuals (hcp kinetic 2.0e-2 to 2.8e-2 eV, KB 5.0e-3
  to 7.5e-3; co_afm components 6.0e-3 to 1.5e-2). That the radial integral, not SIESTA's table, is the accurate
  one rests on the V 3s measurement of D-091; it was not measured for Co.
- **Not covered:** dftd3 and
  doxygen are absent on the cluster (two tests); one cache-replay test misses its cache entry.
- **Working tree after 190a2a9 on the A100 (jobs 30634584, 30634585; 2.71 GPU-hours in all):** the rewritten tests
  pass on the GPU (one failure: doxygen absent); measured differences are 130 to 6e4 times below their bounds,
  except default against switched-off preconditioner on the metal slab, where six repeated runs of one
  configuration took 12 to 15 iterations and differed by up to 1.4e-6 eV and 1.0e-4 eV/Å (CPU: bitwise equal);
  that bound was then set to 2e-5 eV and 1e-3 eV/Å. Spin-orbit (D-095) on CPU and GPU: Bi atom equal, Bi2
  forces to 4e-13 eV/Å. Co tests pass with the widened bounds; `co_hcp` total energy in SIESTA mode is at 2.17e-2
  of 2.5e-2. Of the rest of the suite 235 tests ran on the GPU for this tree and 305 did not (time limit); those
  passed on the GPU at 190a2a9.

## D-097: Development environment on jax 0.12.1 and Python 3.12 (2026-12-16)

- **Why:** on the A100 jax 0.4.38 compiles the first force call twice as slowly as 0.12.1 (D-096), and the
  recorded GPU timings were taken with 0.12.1.
- **Decision:** `requirements-dev.txt` pins jax and jaxlib 0.12.1 and scipy 1.15.3 (jax 0.12.1 needs scipy 1.15
  and Python 3.12); `make venv` and CI use Python 3.12. The package still declares Python 3.11 and jax 0.4.38 as
  the oldest supported, and the wheel is still built against the header of jaxlib 0.4.38; neither is tested any
  more by the suite. The laptop library built with the 0.4.38 header was kept and runs under jaxlib 0.12.1.
- **What had to change:** eight mypy errors from the new jax stubs (ignores, and an explicit `None` check in the
  chunked density-matrix sum of `eigensolver.py`); `test_grid_plan_build_peak_memory_is_bounded_by_the_plan`
  measured nothing late in a full run (resident size did not grow, 0.5 MiB) and now measures in a new process.
- **Not done:** tutorials and example outputs were not executed again with the new versions; Python 3.11 with an
  older jax is not exercised anywhere.
- **A100 under jax 0.12.1 (job 30644493; 3.40 GPU-hours in all for D-096 and this):** every test that ran has the
  outcome it had under 0.4.38 (CUDA and profiling 28, device paths 85, spin-orbit 6, hybrids 29, frozen
  references 26, forces 4; failures only for absent doxygen and dftd3). CPU against GPU as before (3e-12 eV,
  8e-11 eV/Å). Si64 cold: forces 4.69 s, total 14.65 s (11.18 and 21.61 s under 0.4.38). About 270 tests of the
  general suite did not run on the GPU under 0.12.1 (time limit); they passed there under 0.4.38.

