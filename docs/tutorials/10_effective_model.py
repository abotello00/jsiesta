# %% [markdown]
# # 10. An effective model: hopping integrals and screened interaction
#
# Many questions about correlated materials are asked of a lattice model, not of the full crystal: a few
# orbitals per cell, hopping integrals between them, and a Coulomb repulsion `U`. This tutorial derives such a
# model from a Kohn-Sham calculation. The example is SrVO3, a metal with one electron in the three `t2g`
# orbitals of vanadium, which is the usual test case of the method.
#
# The one-body part comes from rotating the target bands to localised orbitals. The interaction is the Coulomb
# interaction screened by all electronic transitions *except* those inside the target bands, because the model
# will screen with those itself (constrained random phase approximation, cRPA). The theory is in
# `docs/theory/rpa_downfolding.md`.
#
# **You will learn** to choose target bands and trial orbitals, to check the model against the bands it came
# from, to read the interaction parameters, and to write the files a model solver reads.
#
# Run time: about five minutes, most of it in the screening.

# %%
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import jax_siesta as js
from jax_siesta.downfold import read_downfolded_model

PSEUDOS = Path("../../examples/pseudos").resolve()
WORK = Path("work/10")
WORK.mkdir(parents=True, exist_ok=True)
plt.rcParams["figure.dpi"] = 90
HA_EV = 27.211386

a = 3.8425  # experimental lattice constant, Angstrom
srvo3 = js.make_structure(
    a * np.eye(3), ["Sr", "V", "O", "O", "O"],
    [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], fractional=True,
)
calc = js.Calculation.from_structure(
    srvo3, PSEUDOS, basis="SZP", k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=100.0, label="srvo3",
)
results = calc.run()
print("converged:", results.converged, " Fermi level:", round(results.fermi_level_ev, 3), "eV")

# %% [markdown]
# ## The target bands
#
# The bands around the Fermi level tell us what the model should contain.

# %%
path = [
    ("Γ", (0.0, 0.0, 0.0)), ("X", (0.5, 0.0, 0.0)), ("M", (0.5, 0.5, 0.0)),
    ("Γ", (0.0, 0.0, 0.0)), ("R", (0.5, 0.5, 0.5)),
]
bands = results.band_structure(path, points_per_segment=24)
energies = bands.energies_ev[0] - results.fermi_level_ev
for b in range(17, 26):
    print(f"band {b}: {energies[:, b].min():6.2f} to {energies[:, b].max():6.2f} eV")

# %% [markdown]
# Three bands (20, 21 and 22, counting from zero) cross the Fermi level. Below them, separated by a gap, are the
# nine oxygen `2p` bands; above them the two `eg` bands of vanadium. The three bands are the `t2g` bands. They
# overlap the `eg` bands in energy, but as a set of band indices they are separate at every k-point, so they
# can be selected with `bands=`. (When the target bands cross other bands, use `outer_bands=` instead; see the
# last section.)
#
# ## Down-folding
#
# The trial orbitals say which localised orbitals the bands are rotated to: here the `xy`, `yz` and `xz`
# orbitals of the vanadium atom (atom 1 counting from zero; `l = 2`; `m = -2, -1, 1` in the SIESTA convention).
# `cutoff_ha` is the cut-off of the plane waves in which the dielectric matrix is expressed. The k-mesh of the
# down-folding is also its mesh of wavevectors.

# %%
model = results.downfold(
    [(1, 2, -2), (1, 2, -1), (1, 2, 1)],
    bands=(20, 21, 22),
    k_divisions=(4, 4, 4),
    cutoff_ha=2.0,
    interaction_vectors=[[1, 0, 0]],
)
print("\n".join(model.summary_lines()))

# %% [markdown]
# What to check in this summary:
#
# * The **smallest singular value** of the projection measures how well the trial orbitals describe the bands.
#   A value near zero means that a trial orbital is missing from the bands at some k-point.
# * The **occupation** is 1/3 per orbital and spin-summed: one `d` electron shared by three orbitals.
# * The **spread** is small compared with the square of the lattice constant, so the orbitals are localised.
# * The largest hopping integral is the one between equal orbitals on neighbouring vanadium atoms.
#
# ## The one-body part reproduces the bands
#
# `model.bands` diagonalises the Fourier sum of the hopping integrals. At the points of the 4 x 4 x 4 mesh it
# gives the Kohn-Sham bands exactly; between them it interpolates.

# %%
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(bands.distances, energies[:, 11:26], color="0.7", lw=1.0)
ax.plot(bands.distances, model.bands(bands.kpoints_frac) * HA_EV - results.fermi_level_ev, "C3--", lw=1.2)
for x, label in bands.ticks:
    ax.axvline(x, color="0.5", lw=0.5)
ax.set_xticks([x for x, _ in bands.ticks], [label for _, label in bands.ticks])
ax.set_xlim(bands.distances[0], bands.distances[-1])
ax.set_ylim(-8, 6)
ax.axhline(0.0, color="0.3", lw=0.6, ls=":")
ax.set_ylabel("E − E$_F$ (eV)")
ax.set_title("Kohn-Sham bands (grey) and the three-orbital model (red)")
fig.tight_layout()

difference = model.bands(bands.kpoints_frac) * HA_EV - bands.energies_ev[0][:, 20:23]
print(f"largest difference along the path: {np.abs(difference).max():.3f} eV")

# %% [markdown]
# The difference is the interpolation error of a 4 x 4 x 4 mesh; it decreases with the mesh because the hopping
# integrals decay with distance.
#
# ## The interaction
#
# The integrals are stored for every combination of four orbitals. The usual parameters are their orbital
# averages: `U` (two electrons in the same orbital), `U'` (in different orbitals) and the exchange `J`.

# %%
for name, screened in (("bare", False), ("cRPA", True)):
    u, u_prime, j = (x * HA_EV for x in model.kanamori(screened))
    print(f"{name:5s} U = {u:6.2f}   U' = {u_prime:6.2f}   J = {j:5.2f} eV    U - 2J = {u - 2 * j:6.2f}")

equal_spin, opposite_spin = model.density_density()
np.set_printoptions(precision=3, suppress=True)
print("\ninteraction between electrons of opposite spin (eV):")
print(opposite_spin * HA_EV)
print("interaction between electrons of equal spin (eV):")
print(equal_spin * HA_EV)

# %% [markdown]
# The screening reduces `U` and `U'` by a factor of more than four and leaves `J` almost unchanged: `J` is the
# interaction of a charge distribution without a monopole, which the surrounding electrons screen little. The
# relation `U' = U - 2J` of orbitals with spherical symmetry holds approximately for both (last column).
#
# **These numbers are not converged.** With this small basis and mesh the screened `U` is about 3.1 eV. A
# converged calculation with jsiesta (8 x 8 x 8 mesh, larger basis, 10 Ha cut-off; run on 2026-11-30, before the
# changes of the basis generator of decisions D-080 to D-094, and not repeated since) gave `U` = 3.53, `U'` = 2.53
# and `J` = 0.47 eV; a published plane-wave value is 3.50, 2.43 and 0.51 eV. The quantities to converge are the
# k-mesh, `cutoff_ha` and the basis set, in that order of importance for a metal like this one.
#
# ## Files for a model solver
#
# Two files hold the model in eV and Angstrom: the hopping integrals in the `_hr.dat` format of Wannier90,
# which many codes read, and an HDF5 file with everything.

# %%
model.write_hr(WORK / "srvo3_hr.dat")
model.write_hdf5(WORK / "srvo3.downfold.h5")
print("".join((WORK / "srvo3_hr.dat").read_text().splitlines(keepends=True)[:3]))

with h5py.File(WORK / "srvo3.downfold.h5", "r") as f:
    f.visititems(lambda name, item: print(f"{name:38s} {item.shape}") if isinstance(item, h5py.Dataset) else None)

again = read_downfolded_model(WORK / "srvo3.downfold.h5")
print("\nread back: U =", round(again.kanamori()[0] * HA_EV, 4), "eV")

# %% [markdown]
# `interaction/screened` and `interaction/bare` hold the integrals `(ij|U|kl)(R)` with index order
# `[R, i, j, k, l]`: orbitals `i` and `j` belong to one electron, `k` and `l` to the other. The group
# `interaction/triqs` holds the same numbers of the home cell in the index order of the TRIQS interaction
# Hamiltonians, `U[i, j, k, l]` for the operator `c†_i c†_j c_l c_k`, and its two-index reductions. Complex
# arrays are stored as TRIQS stores them: real and imaginary part along a last axis of length two.
# `mean_field` holds the Hartree and exchange potentials of the model, which a solver needs to choose its
# double-counting correction, together with `orbitals/occupations`.
#
# With TRIQS installed, the files are used as follows. This cell is text, not code that ran here, because TRIQS
# is not a dependency of jsiesta; the files of this tutorial were read with TRIQS 3.3 in a separate check
# (`tests/fixtures/triqs/check_model_files.py`). Note that the TRIQS parser of `_hr.dat` returns the transposed
# hopping matrices. A complete cycle of Kohn-Sham and DMFT calculations built on these files is in
# `examples/dmft`.
#
# ```python
# from h5 import HDFArchive
# from triqs.lattice.utils import parse_hopping_from_wannier90_hr_dat
# from triqs.lattice.tight_binding import TBLattice
# from triqs.operators.util.hamiltonians import h_int_slater
#
# hoppings, n_orb = parse_hopping_from_wannier90_hr_dat("srvo3_hr.dat")
# with HDFArchive("srvo3.downfold.h5", "r") as archive:
#     cell = archive["cell"]
#     centres = archive["orbitals"]["centres"]
#     u = archive["interaction"]["triqs"]["U"]
# lattice = TBLattice(units=cell, hoppings=hoppings, orbital_positions=[tuple(c) for c in centres],
#                     orbital_names=[str(i) for i in range(n_orb)])
# h_int = h_int_slater(["up", "down"], n_orb, u.real, off_diag=True)
# ```
#
# ## The same from an input file
#
# The `jsiesta` command runs the down-folding after the self-consistent cycle when the input file has a
# `%block Downfold.Orbitals`, and writes `<SystemLabel>_hr.dat` and `<SystemLabel>.downfold.h5`. In the input
# file atoms, bands and orbitals are counted from one, as everywhere in SIESTA input:
#
# ```
# %block Downfold.Orbitals
#   2  2 -2      # atom, l, m
#   2  2 -1
#   2  2  1
# %endblock Downfold.Orbitals
# Downfold.Bands   21 23
# Downfold.kgrid   4 4 4
# Downfold.Cutoff  4 Ry
# ```
#
# ## Bands that cross others
#
# A model that also contains the oxygen `2p` orbitals, or the `eg` orbitals, has target bands that cross
# other bands. Then `outer_bands=` gives a range of bands from which the model subspace is built by projection,
# `frozen_window_ev=` an energy window whose bands the model reproduces exactly, and `correlated=` the
# orbitals whose interaction is wanted (for example the five `d` orbitals of a `d`-`p` model). For a layer with
# vacuum, `truncation=2` cuts the Coulomb interaction between the periodic images.
#
# ## Exercises
#
# 1. Compute the fully screened interaction by replacing the constrained screening with the full one. (Hint:
#    the building blocks `screening_matrix(..., exclude_bands=None)` and `coulomb_integrals` in
#    `jax_siesta.downfold`.) Why is it so much smaller than the cRPA value in a metal?
# 2. Repeat the down-folding with `cutoff_ha` 1.0 and 3.0. Which of `U`, `U'` and `J` depends on it most?
# 3. Add `interaction_range_bohr=15.0` and print the screened interaction between orbitals in different cells
#    as a function of distance. How fast does it decay compared with the bare one?
# 4. Use `frequency_ha=1.0` to obtain the interaction at an imaginary frequency. Between which two limits must
#    the result lie?
