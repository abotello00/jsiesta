"""Read the files of a down-folded model with TRIQS and check them against each other.

Run by hand in an environment with TRIQS (jsiesta is not needed)::

    python check_model_files.py LABEL_hr.dat LABEL.downfold.h5

Checks: the TRIQS parser of ``_hr.dat`` against ``hopping/t`` of the HDF5 file read with the TRIQS archive; the bands of
a ``TBLattice`` built from the parsed hopping integrals against the eigenvalues of the Fourier sum of ``hopping/t``;
``reduce_4index_to_2index`` of ``interaction/triqs/U`` against the stored two-index matrices; and that
``h_int_slater`` accepts the four-index array and gives the direct and exchange integrals as coefficients.
"""

import sys

import numpy as np
from h5 import HDFArchive
from triqs.lattice.tight_binding import TBLattice
from triqs.lattice.utils import parse_hopping_from_wannier90_hr_dat
from triqs.operators import c, c_dag
from triqs.operators.util.hamiltonians import h_int_slater
from triqs.operators.util.U_matrix import reduce_4index_to_2index

hr_path, h5_path = sys.argv[1], sys.argv[2]
hoppings, n_orb = parse_hopping_from_wannier90_hr_dat(hr_path)
with HDFArchive(h5_path, "r") as archive:
    cell = np.asarray(archive["cell"])
    vectors = np.asarray(archive["hopping"]["vectors"])
    degeneracy = np.asarray(archive["hopping"]["degeneracy"])
    t = np.asarray(archive["hopping"]["t"])
    centres = np.asarray(archive["orbitals"]["centres"])
    try:
        labels = list(archive["orbitals"]["labels"])
    except Exception as exc:  # noqa: BLE001 - report what the archive does with a string dataset
        labels = f"not readable: {type(exc).__name__}: {exc}"
    u4 = np.asarray(archive["interaction"]["triqs"]["U"])
    equal = np.asarray(archive["interaction"]["triqs"]["U_equal_spin"])
    opposite = np.asarray(archive["interaction"]["triqs"]["U_opposite_spin"])
    charge = np.asarray(archive["interaction"]["screened"])
print("orbitals", n_orb, "lattice vectors", len(vectors), "dtype of U", u4.dtype, "labels", labels)
assert n_orb == t.shape[1] and len(hoppings) == len(vectors)

# 1. hopping integrals: TRIQS takes the slower orbital index of the file as the row and divides by the degeneracy
worst = 0.0
for ir, r in enumerate(vectors):
    worst = max(worst, np.abs(hoppings[tuple(int(x) for x in r)] - t[ir].T / degeneracy[ir]).max())
print("parsed hopping - transpose(t)/degeneracy: %.2e eV" % worst)
assert worst < 1e-9
print("largest |t - transpose(t)| (zero when the parser order does not matter): %.2e eV" % np.abs(t - np.swapaxes(t, 1, 2)).max())

# 2. bands of the TRIQS lattice against the Fourier sum of the stored hopping integrals
lattice = TBLattice(
    units=[tuple(row) for row in cell], hoppings=hoppings, orbital_positions=[(0.0, 0.0, 0.0)] * n_orb,
    orbital_names=[str(i) for i in range(n_orb)],
)
rng = np.random.default_rng(0)
kpoints = rng.random((20, 3)) - 0.5
h_k = np.einsum("kr,rij->kij", np.exp(2j * np.pi * (kpoints @ vectors.T)) / degeneracy[None, :], t)
mine = np.linalg.eigvalsh(0.5 * (h_k + np.swapaxes(h_k.conj(), 1, 2)))
theirs = np.array([np.linalg.eigvalsh(lattice.fourier(k)) for k in kpoints])
print("bands of TBLattice - bands of the file: %.2e eV" % np.abs(mine - theirs).max())
assert np.abs(mine - theirs).max() < 1e-8

# 3. interaction: index order and reductions
u_same, u_other = reduce_4index_to_2index(u4)
print("reduce_4index_to_2index against stored matrices: %.2e %.2e eV" % (np.abs(u_same - equal).max(), np.abs(u_other - opposite).max()))
assert np.abs(u_same - equal).max() < 1e-12 and np.abs(u_other - opposite).max() < 1e-12
assert np.abs(u4 - np.transpose(charge[0], (0, 2, 1, 3))).max() < 1e-12
print("largest imaginary part of U: %.2e eV" % np.abs(u4.imag).max())
h_int = h_int_slater(["up", "down"], n_orb, u4.real, off_diag=True)
# coefficient of n_up,0 n_down,1 is the direct integral; of n_up,0 n_up,1 the direct minus the exchange integral
def coefficient(operator, term):
    for monomial, value in operator:
        if monomial == term:
            return value
    return 0.0
(direct_term, _), = list(c_dag("up", 0) * c_dag("down", 1) * c("down", 1) * c("up", 0))
(same_term, _), = list(c_dag("up", 0) * c_dag("up", 1) * c("up", 1) * c("up", 0))
direct = coefficient(h_int, direct_term)
same = coefficient(h_int, same_term)
print("h_int_slater: n_up0 n_down1 %.6f (stored %.6f), n_up0 n_up1 %.6f (stored %.6f) eV" % (direct.real, opposite[0, 1], same.real, equal[0, 1]))
assert abs(direct - opposite[0, 1]) < 1e-9 and abs(same - equal[0, 1]) < 1e-9
print("all checks passed")
