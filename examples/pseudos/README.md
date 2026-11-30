# Pseudopotentials for the examples and tutorials

`H.psml`, `C.psml`, `O.psml`, `Si.psml`, `Sr.psml` and `V.psml` are unmodified files from the PseudoDojo project: optimised
norm-conserving Vanderbilt (ONCVPSP) pseudopotentials, scalar-relativistic, PBE, "standard" accuracy, table
`nc-sr-04_pbe_standard`, in PSML format (downloaded from http://www.pseudo-dojo.org).

- PseudoDojo is described in M. J. van Setten, M. Giantomassi, E. Bousquet, M. J. Verstraete, D. R. Hamann,
  X. Gonze and G.-M. Rignanese, *The PseudoDojo: Training and grading a 85 element optimized norm-conserving
  pseudopotential table*, Comput. Phys. Commun. **226**, 39 (2018). Please cite it when you use these files.
- The PSML format: A. García, M. J. Verstraete, Y. Pouillon and J. Junquera, *The PSML format and library for
  norm-conserving pseudopotential data curation and interoperability*, Comput. Phys. Commun. **227**, 51 (2018).
- The PseudoDojo pseudopotentials are distributed under the Creative Commons Attribution 4.0 licence (CC BY 4.0).

The full tables (all elements, other functionals, fully relativistic versions for spin-orbit calculations) are
available from the PseudoDojo web site; choose "psml" as the format.

`Sr.psml` (4s, 4p, 5s: 10 electrons) and `V.psml` (3s, 3p, 3d, 4s: 13 electrons) include the semicore shells; they
were added for the SrVO3 reference case of the down-folding work (`docs/design/RPA_DOWNFOLDING_PLAN.md`).
The same table is distributed in ABINIT's `psp8` format; for Si, O, Sr and V the two formats were compared
(local potentials within 2.2e-7 Ha, same projector energies; `tests/fixtures/abinit_rpa/README.md`).
