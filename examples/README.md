# Examples

Ready-to-run SIESTA-style inputs. From this directory:

```bash
cd si_bulk && jsiesta si.fdf --pseudo-dir ../pseudos > si.out
```

| Directory | System | Shows |
|---|---|---|
| `si_bulk/` | Bulk silicon, PBE, DZP, 4x4x4 k-points | A periodic solid, a band structure (`BandLines`) |
| `h2o/` | Water molecule in a box | A molecule at the Gamma point, forces |
| `o2_spin/` | Oxygen molecule, triplet | `Spin polarized` and `DM.InitSpin` |
| `water_layer/` | Polar water layer with 8 Ang of vacuum, LDA, SZ | `Slab.DipoleCorrection T`: flat vacuum levels 5.73 eV apart in `layer.VH.cube`, the dipole of the cell (about 11 s) |
| `v_metal/` | Bulk vanadium (bcc), PBE, DZP, 10x10x10 k-points | A metal: `OccupationFunction MP` at 0.2 eV and the energy extrapolated to zero width, `E(sigma->0)` (about 15 s) |
| `basis_optimisation/` | Si and SiC, DZP basis optimised on a cluster | A recorded production run: optimisation to 5 meV, equation of state and bands against ABINIT |
| `basis_optimisation/siesta_opt_comparison/` | Si DZP with BOBYQA | A recorded timing of the optimisation through siesta-opt with SIESTA and inside jsiesta |
| `pseudos/` | PSML pseudopotentials for H, C, O, Si, Sr, V | See `pseudos/README.md` for their origin and licence |

Each run takes a few seconds and writes `<label>.XV`, `.DM`, `.FA`, `.EIG`, `.json` (and `.bands` for silicon)
in the directory where it is started. The tutorials in `docs/tutorials` build on these systems.
