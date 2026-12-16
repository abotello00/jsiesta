# jsiesta

[![CI](https://github.com/abotello00/jsiesta/actions/workflows/ci.yml/badge.svg)](https://github.com/abotello00/jsiesta/actions/workflows/ci.yml)
[Documentation](https://abotello00.github.io/jsiesta/)

A clean-room JAX + C++/CUDA implementation of SIESTA's static Kohn–Sham method: total energies, atomic forces and the
stress tensor with confined numerical atomic orbitals, Kleinman–Bylander pseudopotentials from PSML files, the
neutral-atom potential and a uniform real-space grid. Every physics term is checked against SIESTA.

## Use it like SIESTA, or from Python

```bash
make venv                              # .venv with pinned dependencies; installs the `jsiesta` command
LIBXC_ROOT=/path/to/libxc make ffi     # compiled kernels (cpp/build/libjsiesta_ffi)
source .venv/bin/activate

cd examples/si_bulk
jsiesta si.fdf --pseudo-dir ../pseudos > si.out      # an .fdf input and <Label>.psml pseudopotentials
```

The run prints a SIESTA-style report (basis, SCF table, energies, forces, stress) and writes `si.XV`, `si.DM`,
`si.FA`, `si.EIG`, `si.bands` and `si.json`. Input options that jsiesta cannot honour, and labels that look misspelt,
stop the run with a list of them (`--ignore-unsupported` continues without them); other unused labels are listed in
a warning. Nothing is dropped silently. The same calculation from Python:

```python
import jax_siesta as js

results = js.Calculation.from_fdf("si.fdf", pseudo_dir="../pseudos").run()
print(results.energy_ev, results.forces_ev_ang, results.pressure_gpa)
results.band_structure([("L", (.5, .5, .5)), ("Γ", (0, 0, 0)), ("X", (.5, 0, .5))]).plot()
```

| | |
|---|---|
| [Getting started](https://abotello00.github.io/jsiesta/getting_started/index.html) | Installation and a first calculation |
| [Features](https://abotello00.github.io/jsiesta/features/index.html) | What the code does, how each item is validated (reference, tolerance, test), what is missing and the roadmap |
| [User guide](https://abotello00.github.io/jsiesta/user_guide/index.html) | The command, supported FDF keywords, Python interface, basis sets, restart files, differences from SIESTA |
| [Tutorials](https://abotello00.github.io/jsiesta/tutorials/index.html) | Thirteen tutorials (`docs/tutorials`): twelve notebooks with exercises, also as plain Python scripts (tutorial 9 holds the solutions), and a recorded charge self-consistent DFT+DMFT run (tutorial 11) |
| [API reference](https://abotello00.github.io/jsiesta/api/index.html) | Organised by stage of the calculation, each with an introduction |
| [`examples/`](examples/) | Ready-to-run inputs and PseudoDojo pseudopotentials for H, C, O, Si, Sr, V |

Scope: static single points only (no relaxation or dynamics in the code itself; forces and stress are available to
external optimisers), PSML pseudopotentials only.

## For developers

- Specification: [docs/design/IMPLEMENTATION_PLAN.md](docs/design/IMPLEMENTATION_PLAN.md)
- Project state, validation status and open issues: [MEMORY.md](MEMORY.md)
- Decisions: [logs/DECISIONS.md](logs/DECISIONS.md); history: [logs/WORK_LOG.md](logs/WORK_LOG.md)
- Authorship: [AUTHORS_CONTRIBUTORS.md](AUTHORS_CONTRIBUTORS.md)

## What it does

<!-- features:begin -->
<!-- Generated from docs/features.toml by `python docs/_features.py --readme` (make features). -->

| Area | Capability |
|---|---|
| Calculations | Total and free energy — validated; Forces and stress — validated; Exact neutral-atom pair energy — validated; Real-space mesh from MeshCutoff — validated; Eigenvalues and band structures — self-consistent; Spin moments — validated; Charged cells — validated; Mulliken and Hirshfeld populations — self-consistent; Electric dipole moment — validated; Density of states and projected DOS — self-consistent; Slab dipole correction — validated; Grid-cell sampling — validated; External electric field — self-consistent |
| Spin | Collinear spin — validated; Non-collinear spin — validated; Spin-orbit coupling — validated; Fully relativistic PSML without spin-orbit — validated; Fixed spin moment — validated |
| Functionals | LDA and GGA — validated; meta-GGA (r2SCAN, SCAN, TPSS) — validated; Hybrid functionals (HSE06, PBE0, B3LYP) — validated; DFT-D3(BJ) dispersion — validated; rVV10 non-local correlation — validated; Local resolution-of-identity exact exchange — experimental |
| Basis sets | PSML pseudopotentials — validated; SIESTA basis from .ion.xml — validated; Generated basis (SZ to TZ2P) — experimental; Explicit shells (PAO.Basis) — validated; Basis-enthalpy optimiser — self-consistent; Analytic gradient of the basis enthalpy — self-consistent; Basis assessment (equation of state, bands) — self-consistent |
| k-points and symmetry | Monkhorst-Pack k-point grids — validated; Space-group symmetry — validated; Magnetic symmetry — validated; Partial-spectrum eigensolver — self-consistent; k/−k folding without symmetry and a chunked k-point loop — self-consistent |
| SCF | Tikhonov-Pulay mixer with adaptive controller — self-consistent; Pulay, Broyden and ADIIS mixers — self-consistent; Harris energy — self-consistent; Fermi-Dirac occupations — validated; Methfessel-Paxton and cold smearing — validated; Kerker preconditioner — self-consistent |
| Files | SIESTA .fdf input and the jsiesta command — self-consistent; Python interface — self-consistent; .DM and .XV restart files — validated; .nc file and Hamiltonian restart — self-consistent; Output files (.FA, .EIG, .bands, .json) — self-consistent; TRIQS and Wannier90 model files — self-consistent; ASE calculator and structure import/export — self-consistent; Density and potentials as cube files — self-consistent; Provenance of every run — self-consistent |
| Beyond DFT | RPA polarisation and dielectric matrix — validated; Target bands and hopping integrals — self-consistent; Constrained-RPA interaction — self-consistent; Down-folding driver — self-consistent; Charge self-consistent DFT+DMFT — experimental |
| Hardware | Threaded CPU kernels — self-consistent; CUDA kernels — self-consistent; Compilation reuse and cache — self-consistent; Measured sizes and timings — experimental; pip install that builds the compiled library — experimental |
| Planned | Validation set in CI with frozen references — phase 2; Iterative or distributed eigensolver — phase 3; Scale factors and non-perturbative polarisation in PAO.Basis — phase 3 |
| Not implemented | Geometry relaxation, molecular dynamics, phonons; Pseudopotentials other than PSML; Order-N, PEXSI, ELSI, TranSIESTA; DFT+U; vdW-DF functionals other than rVV10; MPI; Non-diagonal k-grids, kgrid.Cutoff, BandPoints; Ghost atoms, Z-matrix, constraints; Wavefunction, .PDOS.xml, COOP and .HSX outputs |

*validated*: a test compares it with an external code or published values; *self-consistent*: checked by identities, finite differences and round trips only; *experimental*: works in the cases tried, with known open limitations. References, tolerances, the tests that check each item, input keywords and limitations are on the [Features](https://abotello00.github.io/jsiesta/features/index.html) page of the documentation.
<!-- features:end -->

The table is generated from [docs/features.toml](docs/features.toml), which also feeds the Features page of the
documentation; the live validation status of each item, with the test that checks it, is kept in
[MEMORY.md](MEMORY.md).

## Layout

```
jax_siesta/          Python/JAX package
  core/              immutable PyTrees (Structure, BasisData, SparsePattern, SCFState, Observables), protocols, FFI loader
  species/           PSML reader, .ion basis, PAO generator, basis-enthalpy optimiser
  integrals/         two-centre integrals (S, T, V_KB, V_NA) and their derivatives
  grid/              mesh selection, FFT Poisson, orbital-grid FFI wrappers
  xc/                Libxc evaluation, DFT-D3, rVV10
  hfx/               exact exchange of hybrid functionals (Gaussian fits, four-centre integrals)
  symmetry/          spglib wrapper, Wigner-D, density-matrix projection, grid symmetrisation
  scf/               eigensolver, mixers, adaptive controller, SCF driver
  observables/       post-SCF pass, energies, forces and stress
  io/                FDF reader, case.json, observables.json, SIESTA restart files (.XV, .DM, .nc)
  app/               user interface: Calculation/Results, the jsiesta command, report and output files
  testing/           SIESTA adapters, external references, physical-identity checks, profiling
cpp/                 C++ (include/, src/) and CUDA (cuda/) kernels behind the XLA FFI
kg/                  knowledge-graph builder and read-only MCP server
docs/                Sphinx + Doxygen sources: user guide, tutorials (notebooks), API sections, theory, design
examples/            SIESTA-style inputs and PSML pseudopotentials
tests/               unit, identity, SIESTA-parity and GPU tests; fixtures and case manifests
logs/, MEMORY.md     decision log, work log, live project state
```

Every pipeline stage (`BasisAndPseudos`, `TwoCenterIntegrals`, `SymmetryProjector`, `RealSpaceGridOps`,
`ExchangeCorrelation`, `DispersionModel`, `EigenSolver`, `SCFMixer`, `ObservableEvaluator`) sits behind a
`typing.Protocol` in `jax_siesta/core/protocols.py`. New methods are added as new implementations of a protocol, not
by editing the core kernels.

## Development quick start

```bash
make venv          # .venv from requirements-dev.txt (uv, Python 3.12), editable install
make ffi           # cpp/build/libjsiesta_ffi with Libxc (LIBXC_ROOT, CMake package or pkg-config)
make check         # ruff, mypy, Doxygen + Sphinx -W, knowledge graph, pytest with JUnit XML in reports/
make tutorials     # execute docs/tutorials/*.py into notebooks (about an hour on a laptop, 48 minutes of it for 12 and 13)
make features      # regenerate the "What it does" table from docs/features.toml

# the case runner used by the validation manifests: energies, forces and stress go to observables.json
JAX_ENABLE_X64=True .venv/bin/python jax_siesta/testing/run_case.py \
    tests/manifests/cases/si_bulk/case.json --psml-dir tests/fixtures/psml
```

## Restart files (SIESTA `.XV`, `.DM`, `.nc`)

`jax_siesta.io` reads and writes the three files SIESTA uses to continue a calculation, converting the sparsity
layout (supercell column indices), the spin components and the units (Ry) in both directions.

```bash
# write <label>.XV, <label>.DM and <label>.nc from the final state
JAX_ENABLE_X64=True .venv/bin/python jax_siesta/testing/run_case.py case.json --write-restart out --label si

# start from them: geometry from the .XV, density matrix from the .DM, Hamiltonian from the .nc
JAX_ENABLE_X64=True .venv/bin/python jax_siesta/testing/run_case.py case.json \
    --read-xv out/si.XV --read-dm out/si.DM --read-nc out/si.nc
```

```python
from jax_siesta.io import read_dm, read_nc_restart, structure_from_xv, write_restart_files

structure = structure_from_xv("si.XV", template=structure)       # cell and positions from SIESTA
dm0 = read_dm("si.DM", pattern, config.nspin, basis=basis)       # any nsc, any sparsity pattern, any spin mode
dm0, h0, ef = read_nc_restart("si.nc", pattern, config.nspin, basis=basis)  # DM and H (Hartree) from CDF.Save
state, mesh = run_scf(structure, basis, pattern, two_center, kmesh, config, initial_dm=dm0, initial_h=h0)
write_restart_files("out", "si", structure, basis, pattern, two_center.overlap, state, config)
```

| File | jsiesta reads | jsiesta writes | SIESTA reads it with |
|---|---|---|---|
| `<label>.XV` | cell and positions (species data from the input structure) | yes, zero velocities | `MD.UseSaveXV T` |
| `<label>.DM` | initial density matrix, rescaled to the electron count | yes | `DM.UseSaveDM T` / `File.DM.Init` |
| `<label>.nc` | `H` (first input Hamiltonian), `DM`, geometry | yes: geometry, `S`, `H`, `DM`, `EDM`, `Ef`, forces, stress | not as a restart: SIESTA has no reader for `H`; sisl and other tools read it |

The species index in the `.XV` file is the position of the species in `structure.species_labels`, so the SIESTA input
must list `ChemicalSpeciesLabel` in that order; both codes must use the same basis (SIESTA's `.ion` tables). The
`.nc` file needs the optional `netCDF4` package (`pip install .[netcdf]`).

For the GPU build, configure with `cmake -S cpp -B cpp/build -DJSIESTA_USE_LIBXC=ON -DJSIESTA_ENABLE_CUDA=ON`
(CUDA 12). It runs the same algorithms as the CPU build; `tests/test_phase3_cuda.py` checks the two against each
other.

## Validation against SIESTA

Cross-code tests need SIESTA builds and pseudopotential sets outside this repository. Their keys are listed, empty,
in `tests/external_refs.toml`; set them per machine in `tests/external_refs.local.toml` (git-ignored) or with
`JSIESTA_<KEY>` environment variables (e.g. `JSIESTA_SIESTA_BIN`). Tests whose references are missing are skipped;
`make test-refs` makes them fail instead. `make refs-cache` stores the SIESTA runs in `refs_cache/`, so the same tests
can replay them on machines without SIESTA (`JSIESTA_SIESTA_REF_CACHE`). DFT-D3 needs the optional `dftd3` package
(`pip install .[dispersion]`).

## Documentation and knowledge graph

`make docs` builds the documentation site: hand-written guides, the tutorials (notebooks stored with their output,
rendered by myst-nb), and the API reference generated from the docstrings (Sphinx) and the C++/CUDA headers
(Doxygen), split into one section per stage of the calculation. Every public
entity documents its theory, algorithm, invariants and SIESTA mapping, and the build fails on warnings. The CI
workflow (`.github/workflows/ci.yml`) runs ruff, mypy and this build on every push and pull request, and publishes
the result from `main` at <https://abotello00.github.io/jsiesta/>. The physics tests need the C++ library, Libxc
and the SIESTA references, so they run with `make check` outside the CI. `make kg`
rebuilds the knowledge graph in `kg/current/` (code entities, theory notes, decisions, validation edges) and the
diagrams in `docs/architecture/`; `make kg-results` adds the pass/fail status of the last test run.
`python kg/server_mcp.py` serves the graph to MCP clients (`resume_session_context`, `trace_physics_lineage`,
`check_staleness`); it needs the `mcp` package (in `requirements-dev.txt`, or `pip install .[kg]`).

## Vendored tools

`knowledge.py`, `index_docs.py`, `rebuild_index.py`, `siesta_mcp.py` and `validation.py` come from the `siesta-mcp`
project. They index a SIESTA source tree for code navigation (`rebuild_index.py <siesta-source> indexes/default`,
then `siesta_mcp.py indexes/default/current/docs.db`) and run manifest-driven numerical comparisons
(`validation.py <manifest.json>`); `test_mcp.py` is a stdio smoke test of the MCP server. The evidence contract is
[docs/design/EVIDENCE.md](docs/design/EVIDENCE.md). These modules and `kg/` are run from a checkout of the repository
and are not installed with the package.

## Design documents

[docs/design/](docs/design/) holds the specification (`IMPLEMENTATION_PLAN.md`), the plan and report of the vendored
tools (`PLAN.md`, `IMPLEMENTATION.md`), the evidence contract (`EVIDENCE.md`) and the GPU performance study with its
assessment plan (`known_bottlenecks.md`, `bottleneck_assessment_plan.md`).
# jsiesta
