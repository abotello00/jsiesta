# Basis optimisation at production level: Si and SiC

A recorded run (Snellius, one genoa node, 24 cores per job, 2026-12-04), not a quick example. It optimises a DZP
basis for bulk silicon and for cubic silicon carbide with the analytic gradient of the basis enthalpy
(tutorials 12 and 13 of the documentation explain the method), with no limit on the number of evaluations and a
convergence threshold of 5 meV per cell, at two basis pressures. The result is then judged by what a basis is
used for: the equation of state and the bands, against plane-wave calculations (ABINIT) with the same PSML
pseudopotential files.

> **Not recomputed since 2026-12-04** (commit a09189f, before decisions D-080 to D-094). The orbital generator was
> aligned with SIESTA 5 afterwards and the energies of generated bases moved several times (H2O about +22 meV, V
> about +100 meV per atom, Si below a meV per cell; D-083, D-091, D-092), so a new run gives other numbers.
> Tutorials 12 and 13 run a reduced version with the current code.

## Files

| File | Purpose |
|---|---|
| `common.py` | Systems, training settings, assessment settings |
| `optimise.py SYSTEM PRESSURE` | The optimisation; writes `results/SYSTEM_pPRESSURE.json` and `.pkl` |
| `verify.py SYSTEM PRESSURE` | Continues a finished optimisation with a ten times tighter threshold |
| `assess.py SYSTEM` | Equation of state and bands of the default and optimised bases; `results/SYSTEM_assessment.json` |
| `plot.py` | Figures in `figures/` and the tables below |
| `snellius.sbatch` | Job script for the three tasks |
| `abinit/` | Input generator, job script and outputs of the plane-wave references; `collect.py` writes `reference/*.json` |
| `logs/` | Outputs of the jobs of the recorded run |

## Settings

Training: three volumes (lattice constant times 0.96, 1.00, 1.04; 5.47 Å for Si, 4.36 Å for SiC), 4x4x4 shifted
k-points, 150 Ry, PBE, SCF converged to 1e-7, no symmetry (the gradient needs none). Parameters: the cut-off radius
of each zeta and the soft-confinement `V0` and `ri` of each valence shell, 8 for Si and 16 for SiC; the
polarisation shell follows its parent. Start: `default_opt_space_from_psml` (soft confinement of 15 Ha).

Stopping rule: L-BFGS stops when the best enthalpy has fallen by less than 5 meV over three iterations. It is then
restarted from the best point with an empty curvature memory, and the optimisation ends when a whole restart
gains less than 5 meV.

Assessment: 8x8x8 k-points with symmetry, 300 Ry; nine lattice constants from -6 % to +6 % and a third-order
Birch-Murnaghan fit; bands on the 129 k-points of the reference along L-Γ-X-W-K-Γ at the lattice constants above.
Both band structures are aligned at the valence-band maximum, and the deviation is the root mean square over all
band energies within 5 eV of the Fermi level (the middle of the reference gap). ABINIT: 60 Ha, 8x8x8 k-points
with four shifts, PSML files read through libpsml.

## Optimisation

| System | Pressure (GPa) | Evaluations | Wall time (s) | Enthalpy, start to end (eV) | Gain of the tighter threshold (meV) |
|---|---|---|---|---|---|
| Si | 0.05 | 44 | 604 | -229.3418 to -229.8245 | 0.4 (8 evaluations) |
| Si | 0.2 | 43 | 367 | -228.1725 to -229.0067 | 0.4 (9 evaluations) |
| SiC | 0.05 | 40 | 766 | -278.8526 to -279.1923 | 0.3 (12 evaluations) |
| SiC | 0.2 | 42 | 574 | -277.9758 to -278.7027 | 24.3 (56 evaluations) |

In three of the four runs a threshold of 0.5 meV over five iterations gains less than half a meV after the 5 meV
rule has stopped. For SiC at 0.2 GPa it gains 24 meV, with the inner radius of the Si 3p confinement moving by
1.2 Bohr: the enthalpy is flat in that direction, and the 5 meV rule with one restart did not see the end of it.
The assessment below uses the bases of the 5 meV rule. The optimised `PAO.Basis` blocks are in the
`results/*.json` files (`pao_basis`); the orbitals themselves, as used in the assessment, in the `.pkl` files.

![history](figures/si_history.png) ![history](figures/sic_history.png)

## Assessment

Silicon. ABINIT: a0 = 5.4691 Å, B0 = 87.6 GPa, B0' = 4.28, gap on the path 0.610 eV.

| Basis | Orbitals | Orbital volume (Bohr³) | a0 (Å) | B0 (GPa) | B0' | E0 − E0(TZ2P) (meV/atom) | Band rms (meV) | Band max (meV) | Gap (eV) |
|---|---|---|---|---|---|---|---|---|---|
| default DZP | 26 | 6854 | 5.4606 | 93.6 | 4.14 | 51.2 | 76 | 355 | 0.580 |
| default TZ2P | 44 | 10290 | 5.4579 | 92.9 | 4.24 | 0.0 | 49 | 171 | 0.628 |
| optimised DZP, 0.05 GPa | 26 | 7013 | 5.4540 | 94.7 | 4.14 | -34.4 | 60 | 260 | 0.632 |
| optimised DZP, 0.2 GPa | 26 | 5153 | 5.4293 | 100.8 | 3.91 | 55.9 | 72 | 325 | 0.625 |

Silicon carbide. ABINIT: a0 = 4.3801 Å, B0 = 210.8 GPa, B0' = 3.89, gap on the path 1.364 eV.

| Basis | Orbitals | Orbital volume (Bohr³) | a0 (Å) | B0 (GPa) | B0' | E0 − E0(TZ2P) (meV/atom) | Band rms (meV) | Band max (meV) | Gap (eV) |
|---|---|---|---|---|---|---|---|---|---|
| default DZP | 26 | 5027 | 4.3780 | 206.5 | 3.95 | 83.5 | 46 | 139 | 1.268 |
| default TZ2P | 44 | 7542 | 4.3736 | 211.5 | 3.99 | 0.0 | 20 | 124 | 1.346 |
| optimised DZP, 0.05 GPa | 26 | 5749 | 4.3691 | 223.1 | 3.84 | -75.0 | 28 | 154 | 1.375 |
| optimised DZP, 0.2 GPa | 26 | 2791 | 4.3639 | 248.3 | 3.39 | 38.1 | 95 | 408 | 1.368 |

![eos](figures/si_eos.png) ![eos](figures/sic_eos.png)

![bands](figures/si_bands.png)

![bands](figures/sic_bands.png)

## What the numbers say

- **Energy.** At 0.05 GPa the optimised DZP basis is lower in energy than the default TZ2P basis, by 34 (Si) and
  75 (SiC) meV per atom, with 26 orbitals instead of 44.
- **Bands.** At 0.05 GPa the deviation from plane waves in the window falls from 76 to 60 meV (Si) and from 46 to
  28 meV (SiC), and the gap moves from 0.580 to 0.632 eV (reference 0.610) and from 1.268 to 1.375 eV (reference
  1.364). The default TZ2P basis remains better for the bands: 49 and 20 meV. At 0.2 GPa the bands of SiC are worse
  than with the default DZP basis (95 meV).
- **Outside the window.** The figures show what the number does not: with the optimised bases the bottom of the
  lowest valence band of silicon at Γ lies 0.50 eV too high (0.10 and 0.15 eV with the default bases). The cause
  was not identified (the bases of tutorial 12, which have an equally short second zeta of the 3s shell, show it
  at 0.2 GPa and much less at 0.05 GPa). It is the reason to look at the bands and not only at the deviation in a
  window.
- **Equation of state.** The optimised bases give a shorter lattice constant and a larger bulk modulus than the
  default ones, and the error grows with the pressure: for SiC B0 is 6 % (0.05 GPa) and 18 % (0.2 GPa) above the
  reference, against 2 % below for the default DZP. The curves show why: the energy of the optimised bases rises
  too fast on expansion, where short orbitals cannot follow the atoms. The training set contains three volumes,
  but it enters only through the mean enthalpy, which rewards a low energy at each volume and not the right
  differences between them.
- **A basis pressure of 0.2 GPa is too high for these two materials** by every measure except the range of the
  orbitals. 0.05 GPa improves energies and bands over the default DZP and makes the equation of state somewhat
  worse.
- **The default bases are not at the plane-wave values either.** For silicon all four bases, TZ2P included, give a
  lattice constant 0.008 to 0.040 Å below and a bulk modulus 6 to 15 % above ABINIT. Part of this is the radial
  grid of the orbital generator: for one silicon basis, `log_grid_step` 0.022 (the default used here), 0.01 and
  0.004 give a0 = 5.4512, 5.4579 and 5.4593 Å, with the same bulk modulus and bands (6x6x6 k-points, 200 Ry). The
  rest was not traced.

## Not done

The optimised blocks were not run in SIESTA. One starting point per run; other minima were not searched. No
stress, forces or energy differences in the objective. Only two materials, each trained on itself.

## Reproducing

```bash
cd abinit && python make_inputs.py && sbatch snellius_abinit.sbatch && python collect.py && cd ..
for s in si sic; do for p in 0.05 0.2; do sbatch --export=ALL,TASK=optimise,SYSTEM=$s,PRESSURE=$p snellius.sbatch; done; done
for s in si sic; do sbatch --export=ALL,TASK=assess,SYSTEM=$s snellius.sbatch; done
python plot.py
```

`snellius_abinit.sbatch` needs an ABINIT built with libpsml; `snellius.sbatch` needs the C++ library of jsiesta
(`cpp/build_cpu`) and a Python environment with jsiesta's dependencies (`JSIESTA_PY`).
