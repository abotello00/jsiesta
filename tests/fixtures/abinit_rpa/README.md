# ABINIT RPA screening reference (silicon)

Frozen reference for the full RPA dielectric matrix of Stage 2 of `docs/design/RPA_DOWNFOLDING_PLAN.md`;
`tests/test_downfold_references.py` checks its internal consistency.

- Code: ABINIT 10.9.0 (`optdriver 3`, zero frequency, `inclvkb 2`: the commutator of the non-local pseudopotential
  is included in the long wavelength limit).
- System: Si, diamond structure, a = 5.43 Ang, PBE, wave-function cut-off 20 Ha, Gamma-centred 4x4x4 and 6x6x6
  k meshes (`si_k4.abi`; the 6x6x6 input differs only in `ngkpt`). The q-points are those of the k mesh.
- Pseudopotential: PseudoDojo `nc-sr-04_pbe_standard`, file `Si.psp8` (the one shipped with ABINIT in
  `tests/Pspdir/Psdj_nc_sr_04_pbe_std_psp8`). This ABINIT build cannot read PSML. `examples/pseudos/Si.psml` is
  the PSML file of the same table (ONCVPSP 3.3.0 against 3.2.3 for `psp8`, same generation input);
  `compare_psp8_psml.py` compares the two formats: local potentials within 9.8e-8 Ha (Si), 1.7e-7 (O), 2.2e-7 (Sr),
  1.2e-7 (V) between 0.02 and 5 Bohr, and identical projector energies to the six digits printed.

## Numbers

Macroscopic dielectric constant at q -> 0, with and without local fields:

| k mesh | bands | cut-off of the dielectric matrix (Ha) | with local fields | without |
|---|---|---|---|---|
| 4x4x4 | 30 | 6 | 22.0158 | 24.2650 |
| 4x4x4 | 60 | 6 | 22.0697 | 24.2677 |
| 4x4x4 | 150 | 6 | 22.0834 | 24.2684 |
| 4x4x4 | 150 | 10 | 22.0818 | 24.2684 |
| 6x6x6 | 30 | 6 | 15.2826 | 16.8939 |
| 6x6x6 | 60 | 6 | 15.3152 | 16.8966 |
| 6x6x6 | 150 | 6 | 15.3241 | 16.8974 |
| 6x6x6 | 150 | 10 | 15.3232 | 16.8974 |

The values are far from converged in the k mesh (Gamma-centred meshes converge slowly for this quantity); they are
meant for a comparison with the same mesh, not as the dielectric constant of silicon.

`si_rpa_reference.npz` (from `extract.py`), for each mesh `k4`, `k6` (150 bands, 6 Ha):

- `*_eps_macro`, `*_eps_macro_no_local_fields`: the table above, in the order of its rows.
- `*_q` (irreducible q-points, reduced coordinates), `*_g` (the first 15 reciprocal vectors, reduced coordinates,
  the same list for every q), `*_epsm1` (static inverse dielectric matrix on these vectors, complex).
  ABINIT stores the symmetrised matrix, `delta_GG' + |q+G|^-1 4 pi chi_GG' |q+G'|^-1`; at zero frequency it is
  Hermitian (to 4e-8 here), and which index is `G` and which `G'` in the file is not established: a transposition
  is a complex conjugation. For the first q-point the head is the limit along `*_q_gamma_limit`.
- `*_kpoints`, `*_eigenvalues_ha`: the lowest 12 Kohn-Sham eigenvalues at the irreducible k-points (Hartree).

## Regenerating

Run `abinit si_k4.abi` (about 1.5 minutes on 4 cores; 6 minutes for 6x6x6), then `abinit scr_k4.abi` in the same
directory after changing `getwfk_filepath` to the wave-function file of data set 2, and
`python extract.py <directory containing si_k4 and si_k6>`.

## Imaginary frequencies

`si_rpa_imfreq_reference.npz` (from `extract_imfreq.py`, input `scr_k4_imfreq.abi`: the 4x4x4 screening run with 150
bands and 6 Ha, `gwcalctyp 2`, `nfreqre 1`, and the imaginary frequencies 0.1, 0.3, 1 and 3 Ha given through
`cd_customnimfrqs` and `cd_imfrqs`):

- `k4_frequencies_ha`: 0 and the four imaginary frequencies (Hartree).
- `k4_epsm1`: inverse dielectric matrix `[q, frequency, G, G']` on the same q-points and reciprocal vectors as the
  static reference; the zero-frequency slice equals `k4_epsm1` of `si_rpa_reference.npz` to 7e-9.
- Head at q -> 0 for the five frequencies: 0.0453, 0.0725, 0.2252, 0.7089, 0.9533.

Regenerate with `abinit scr_k4_imfreq.abi` in the directory of the 4x4x4 run (about half a minute on 4 cores) and
`python extract_imfreq.py <that directory>`.
