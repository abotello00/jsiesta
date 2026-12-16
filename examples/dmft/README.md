# Charge self-consistent DFT + DMFT with jsiesta and TRIQS

A cycle between Kohn-Sham calculations with jsiesta and dynamical mean-field theory (DMFT) with
[TRIQS](https://triqs.github.io) and its CTHYB solver, coupled by files. The model is down-folded from the
Kohn-Sham bands, with its interaction from the constrained random phase approximation, so no parameter is chosen
by hand. Theory: `docs/theory/rpa_downfolding.md` (node `theory.charge_self_consistency`).

| File | Environment | What it does |
|---|---|---|
| `csc_dft_step.py` | jsiesta | One Kohn-Sham calculation. Reads the occupation change of the last DMFT step, converges the Kohn-Sham potential for the corrected density, writes the new model on the k-mesh. First call: also the cRPA interaction (`--interaction`). |
| `triqs_dmft_step.py` | TRIQS (no jsiesta) | DMFT iterations on the model of the last Kohn-Sham step. Writes the occupation change `delta_n_k`. Keeps the self-energy between calls. |
| `run_cycle.sh` | shell | Alternates the two. Each environment is set up by a file you provide (`env_jsiesta.sh`, `env_triqs.sh`). |
| `plot_cycle.py` | numpy, h5py, matplotlib | Figures of a finished run. |
| `srvo3/srvo3.fdf` | | Input of the example: SrVO3, the three `t2g` bands. |

The worked example with its results is in the documentation: `docs/tutorials/11_charge_self_consistent_dmft.rst`.

## Files exchanged

| File | Written by | Content (eV) |
|---|---|---|
| `LABEL.downfold.h5` | jsiesta, once | Interaction of the model (`DownfoldedModel.write_hdf5`) |
| `LABEL.subspace.h5` | jsiesta, every step | `h_k`: model Hamiltonian at each k-point; `occupations_k`: Kohn-Sham occupation matrices of one spin in the same gauge; `fermi_level`, `temperature`, `n_electrons` |
| `LABEL.dmft_out.h5` | TRIQS, every step | `delta_n_k`: occupation matrix of one spin of the interacting model minus the Kohn-Sham one; diagnostics (`mu`, `sigma_iw`, `quasiparticle_weight`, ...) |
| `dmft_state.h5` | TRIQS | Self-energy, chemical potential |
| `csc_state.pkl`, `csc_history.dat` | jsiesta | States of the last Kohn-Sham step; one line per step |

Complex arrays are stored as TRIQS stores them (real arrays with a last axis of length two and the attribute
`__complex__`), so both sides read every file.

## Running

```bash
cat > env_jsiesta.sh <<'EOF'
source /path/to/jsiesta-venv/bin/activate
export OMP_NUM_THREADS=24
EOF
cat > env_triqs.sh <<'EOF'
source /path/to/triqs/share/triqs/triqsvars.sh
export OMP_NUM_THREADS=1
EOF
MPIRUN="mpirun -np 24" examples/dmft/run_cycle.sh examples/dmft/srvo3/srvo3.fdf examples/pseudos 12 10 run1
```

The arguments are the input file, the directory of the pseudopotentials, the number of DMFT iterations on the fixed
Kohn-Sham bands (the one-shot result), the number of charge cycles, and the working directory.

## What must hold

* The electronic temperature of the input file must be `1/beta` of the DMFT step. Then a zero self-energy gives a
  zero occupation change: `triqs_dmft_step.py --solver none` prints the largest `|delta n(k)|`, which must be at
  rounding level.
* The k-mesh of the model is the k-grid of the SCF cycle.
* The target bands must be separated from all others in band index, and all orbitals of the model are treated as
  correlated and equivalent. For such a model an orbital-independent double-counting potential drops out because
  the chemical potential is fixed by the number of electrons. Models with inequivalent orbitals (a `d`-`p` model)
  need a double-counting term, which is not implemented.
* Forces and stress of a Kohn-Sham step with a density correction are not derivatives of its energy.

## Result of the example

> **Recorded on 2026-12-03 (commit c7c6c6a), not repeated since.** The generated bases changed afterwards (D-080 to
> D-094: H2O about +22 meV, V about +100 meV per atom) and `srvo3/srvo3.fdf` now writes the Sr 5p and V 4p shells
> explicitly (D-092). The Kohn-Sham step 0 alone gives a `t2g` band width of 2.5471 eV with the current code
> (2026-12-15, commit 190a2a9; recorded below: 2.5500 eV).

Measured on one node with 24 cores (TRIQS 3.3.1, 200000 Monte Carlo cycles per rank, `beta` = 40 /eV), 12 DMFT
iterations on the Kohn-Sham bands followed by 10 charge cycles; 2 h 56 min, of which 2 h for the cRPA interaction.

| | Kohn-Sham | one-shot DMFT | charge self-consistent |
|---|---|---|---|
| cRPA `U`, `U'`, `J` (eV) | 3.59, 2.60, 0.47 | | |
| `t2g` band width (eV) | 2.5500 | 2.5500 | 2.5536 |
| quasiparticle weight `Z` | 1 | 0.584 | 0.582 (scatter 0.005) |
| impurity occupation | | 0.988 | 0.995 to 1.003 |

The change of the density-matrix correction between charge cycles falls from 4.8e-2 to about 5e-4 and stays
there, which is the noise of the Monte Carlo solver. For this model the effect of charge self-consistency is small.

`tests/fixtures/triqs/check_model_files.py LABEL_hr.dat LABEL.downfold.h5` reads the files of a model with TRIQS and
checks them against each other.
