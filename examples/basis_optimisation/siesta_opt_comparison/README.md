# Timing of a basis optimisation: siesta-opt with SIESTA against jsiesta

A recorded run (laptop, Intel i7-10510U, 4 cores and 8 threads; SIESTA route 2026-12-04, jsiesta routes rerun on
2026-12-07 after the orbital generator was aligned with SIESTA, D-080). The same optimisation, a DZP basis of
bulk silicon at a basis pressure of 0.05 GPa, is done by [siesta-opt](https://gitlab.com/abotello/Siesta_basis_opt)
(commit 95d3505) driving SIESTA 5.4.2, and inside jsiesta.

> **Not recomputed since 2026-12-07** (before decisions D-083 to D-094, which moved the energies of generated bases
> again: H2O about +22 meV, V about +100 meV per atom, Si below a meV per cell). Repeating it needs siesta-opt with
> SIESTA 5.4.2 for the first route and about half an hour on this laptop for the three jsiesta routes.

## Settings

Si diamond, 5.47 Å, PBE, `examples/pseudos/Si.psml`, 6x6x6 unshifted k-points, 200 Ry, 25 meV, SCF converged to
1e-5 in the density matrix and 1e-4 eV in the Hamiltonian. BOBYQA (Py-BOBYQA 1.5.0) with `rhobeg` 0.15, `rhoend`
1e-3 and at most 300 evaluations.

| Route | Parameters | Notes |
|---|---|---|
| siesta-opt + SIESTA, BOBYQA | 12: species charge, 3s and 3p (two radii, `V0`, `ri`), explicit 3d (radius, `V0`, `ri`) | 4 MPI ranks, parallel over k (132 k-points); each SCF starts from the density matrix of the previous one |
| jsiesta, BOBYQA, same space | the same 12, same bounds, same starting vector (`siesta_opt/space.json`) | `BasisEnthalpyObjective`, symmetry on, 8 threads; every SCF starts from atomic densities |
| jsiesta, BOBYQA, continuous generator | 8: 3s and 3p (two radii, `V0`, `ri`); perturbative 3d, charge fixed | `BasisEnthalpyGradientObjective` called for the value; no symmetry (216 k-points) |
| jsiesta, L-BFGS with gradient | the same 8 | SCF converged to 1e-7; stops when the enthalpy falls by less than 1 meV over three iterations |

The jsiesta clock starts before the objective is built, so it includes the set-up and the compilation (the first
evaluation takes 6 to 22 s). The siesta-opt time is that of the whole `siesta-opt run` command.

## Result

| Route | Evaluations | Wall time (s) | s per evaluation | Start (eV) | Final (eV) | Within 5 meV of its final value | Final basis in SIESTA (eV) |
|---|---|---|---|---|---|---|---|
| siesta-opt + SIESTA, BOBYQA | 97 | 292 | 3.0 | -229.3865 | -229.7063 | 61 evaluations, 196 s | -229.7063 |
| jsiesta, BOBYQA, same space | 148 | 396 | 2.7 | -229.3904 | -229.8273 | 120 evaluations, 322 s | -229.8212 |
| jsiesta, BOBYQA, continuous generator | 187 | 871 | 4.7 | -229.2914 | -229.8057 | 87 evaluations, 473 s | -229.7993 |
| jsiesta, L-BFGS with gradient | 37 | 483 | 13.0 | -229.2914 | -229.8027 | 30 evaluations, 408 s | -229.7972 |

For reference, in SIESTA the default DZP gives -229.6336 eV and the starting block of siesta-opt -229.3865 eV.
All three BOBYQA runs ended at `rhoend`. `figures/enthalpy_against_time.png` shows the best enthalpy against time.

## What it shows

- With the same parameter space and the same BOBYQA settings an evaluation costs the same in both routes on this
  machine: 3.0 s through SIESTA and 2.7 s in jsiesta.
- A basis optimised in jsiesta keeps its enthalpy in SIESTA. For the three final bases jsiesta is 6.1, 6.4 and
  5.5 meV per cell below SIESTA, and 4.0 meV at the starting block: a constant between the codes (5.2 meV with
  SIESTA's own orbital tables, the same at 400 Ry), so differences between bases carry over to about 1 meV.
- The jsiesta run in the space of siesta-opt ended, in SIESTA, 115 meV below the result of siesta-opt and 188 meV
  below the default DZP. It took 148 evaluations against 97; both stopped at `rhoend` from the same starting
  vector, so the two BOBYQA runs ended in different places. These are single runs.
- BOBYQA and L-BFGS reach the same enthalpy on the same objective (3.0 meV apart). L-BFGS needs 37 evaluations
  against 187 and, although an evaluation with the gradient at the tighter SCF tolerance takes almost three times
  longer, about half the wall time (483 s against 871 s) for 8 parameters.
- Before D-080 the generator of jsiesta differed from SIESTA's (radial grid, interpolation of the PSML tables,
  default soft confinement, split-norm rule, charged atom); the same comparison then gave bases that were 124 to
  152 meV higher in SIESTA than in jsiesta, and the run in the space of siesta-opt was no better than the default
  DZP in SIESTA.

Not measured: more than one machine or core count, repeated runs (the times are single runs), other systems, the
jsiesta routes with the density matrix reused between evaluations, and BOBYQA with more parameters.

## Files

| File | Purpose |
|---|---|
| `siesta_opt/si.toml`, `POSCAR`, `dry_run.out` | Input of siesta-opt |
| `run_siesta_opt.sh`, `siesta_mpi.sh` | Launch of the SIESTA route; `siesta_opt/run.log`, `timing.jsonl`, `results/` are its output |
| `siesta_opt/dump_space.py` | Writes the parameter space of siesta-opt to `space.json` |
| `run_jsiesta.py ROUTE` | The jsiesta routes (`matched`, `smooth`, `lbfgs`); `results/jsiesta_ROUTE.json` and `.log` |
| `check_in_siesta.py` | Runs SIESTA on the final block of every route; `results/siesta_check.json` |
| `collect.py` | Table above, `results/summary.json` and the figure |

siesta-opt declares its BOBYQA extra as `pybobyqa`, which is not a package on PyPI; install `Py-BOBYQA` by hand.
