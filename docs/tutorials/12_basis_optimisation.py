# %% [markdown]
# # 12. Optimising a basis with gradients
#
# Tutorial 7 ended with the remark that choosing cut-off radii and confinement parameters by hand is tedious.
# This tutorial lets the code choose them for silicon. What is minimised is the **basis enthalpy** of Anglada,
# Soler, Junquera and Artacho,
#
# $$H_\text{basis} = E_\text{KS} + P\,V_\text{basis},$$
#
# the total energy plus a pressure times the volume of the spheres of all orbitals. The energy alone would
# always ask for longer orbitals; the pressure sets the price of range, and with it the cost of the
# calculations done later with the basis.
#
# SIESTA and the older route in jsiesta minimise this function without derivatives. Here the derivatives are
# available: the energy is stationary in the density matrix, so the derivative of the converged energy in a
# basis parameter needs only the derivative of each radial function, which automatic differentiation of the
# orbital generator provides, and one extra build of the Hamiltonian. One call gives the enthalpy and its
# whole gradient for about the price of three energy evaluations, whatever the number of parameters.
#
# **You will learn** to set up training structures and a parameter space, to evaluate and check the gradient,
# to optimise with a quasi-Newton method, to use the pressure to choose between accuracy and range, and to test
# the resulting basis in a normal calculation.
#
# Run time: about twenty minutes on a laptop CPU.

# %%
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import jax_siesta as js
from jax_siesta.core.types import SCFConfig
from jax_siesta.species import (
    BasisEnthalpyGradientObjective,
    BasisTrainingStructure,
    default_opt_space_from_psml,
    format_pao_basis_block,
    optimize_basis_enthalpy,
)

PSEUDOS = Path("../../examples/pseudos").resolve()
plt.rcParams["figure.dpi"] = 90

# %% [markdown]
# ## Training structures
#
# A basis should work at more than one geometry. The objective is the mean of the basis enthalpy over a set of
# *training structures*; here bulk silicon at a compressed and at the equilibrium lattice constant. Small
# k-meshes and a moderate mesh cut-off are enough, because the optimum of the basis depends little on them
# (exercise 3 asks you to check).


# %%
def silicon(a):
    cell = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    return js.make_structure(cell, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)


targets = [
    BasisTrainingStructure(silicon(a), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5)) for a in (5.30, 5.47)
]
scf = SCFConfig(
    nspin=1, xc_functional="PBE", mesh_cutoff_ry=80.0, d_tol=1e-7, h_tol_ha=1e-7, max_scf_iterations=200,
    use_symmetry=False,
)

# %% [markdown]
# The gradient is taken at the converged density matrix, and its error is proportional to the error of the
# density matrix (for the energy it is the square). The SCF tolerance is therefore tighter than usual.
#
# ## The parameter space
#
# `default_opt_space_from_psml` generates a DZP basis from the pseudopotential, adds a soft confinement of
# 15 Ha to every shell, and makes the numbers free parameters. For each valence shell these are the cut-off radius of every zeta, and the depth `V0` and
# inner radius `ri` of the soft-confinement potential that brings the first zeta smoothly to zero at its
# radius. The polarisation shell has no parameters of its own: as in SIESTA it takes the radius and confinement
# of the shell it polarises. The charge of the free atom, which the older route can also vary, is kept fixed.

# %%
psml = {"Si": PSEUDOS / "Si.psml"}
space = default_opt_space_from_psml(psml, basis_size="DZP", xc="PBE", optimize_q=False)
print(f"{'parameter':14s} {'start':>8s} {'lower':>8s} {'upper':>24s}")
for spec in space.specs:
    if spec.name in space.active_names:
        upper = f"{spec.hi:.2f}" if spec.hi is not None else f"{spec.depends_on} - {spec.gap}"
        print(f"{spec.name:14s} {spec.initial:8.3f} {spec.lo:8.2f} {upper:>24s}")

# %% [markdown]
# Radii are in Bohr and `V0` in Hartree. The bounds keep the radii ordered (second zeta inside the first,
# confinement inside the second). The optimiser works in unconstrained coordinates `u` that map onto these
# intervals, so every point it tries is a valid basis.
#
# ## Value and gradient
#
# `BasisEnthalpyGradientObjective` ties the space, the pseudopotentials, the training structures and the
# pressure together. Its orbitals come from a generator written for this purpose: it solves the same radial
# equation as the standard one, on a grid that scales with the cut-off radius, so that the orbitals are smooth
# functions of the radii.

# %%
PRESSURE = 0.2  # GPa, a value often used with this method
objective = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=PRESSURE)
u0 = objective.initial_u()

t0 = time.perf_counter()
h0, g0 = objective.value_and_gradient(u0)
t_first = time.perf_counter() - t0
t0 = time.perf_counter()
objective.value_and_gradient(u0)
t_grad = time.perf_counter() - t0
t0 = time.perf_counter()
objective(u0)
t_value = time.perf_counter() - t0
print(f"basis enthalpy at the start: {h0:.4f} eV")
print(f"first call {t_first:.1f} s (compilation); then {t_grad:.1f} s with the gradient, {t_value:.1f} s without")

# %% [markdown]
# A gradient deserves a check before it is trusted. The cheapest one compares it with a central difference
# along a direction in which every parameter changes:

# %%
direction = g0 / np.linalg.norm(g0)
step = 2e-3
fd = (objective(u0 + step * direction) - objective(u0 - step * direction)) / (2.0 * step)
print(f"slope along the gradient: analytic {g0 @ direction:.5f} eV, finite difference {fd:.5f} eV")

# %% [markdown]
# ## Optimisation
#
# With a gradient, a quasi-Newton method can be used. `method="lbfgs"` runs L-BFGS, which builds an
# approximation of the curvature from the gradients it has seen. For comparison the same objective is also
# minimised with the Nelder-Mead simplex, the derivative-free method of the older route, with the same number
# of evaluations.

# %%
N_EVAL = 35
objective = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=PRESSURE)
t0 = time.perf_counter()
result = optimize_basis_enthalpy(objective, method="lbfgs", max_evaluations=N_EVAL)
t_lbfgs = time.perf_counter() - t0

simplex = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=PRESSURE)
t0 = time.perf_counter()
result_nm = optimize_basis_enthalpy(simplex, method="nm", max_evaluations=N_EVAL)
t_nm = time.perf_counter() - t0

print(f"start                         : {h0:.4f} eV")
print(f"L-BFGS      {result.n_evaluations:3d} evaluations, {t_lbfgs:5.0f} s: {result.best_enthalpy_ev:.4f} eV")
print(f"Nelder-Mead {result_nm.n_evaluations:3d} evaluations, {t_nm:5.0f} s: {result_nm.best_enthalpy_ev:.4f} eV")

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for res, label in ((result, "L-BFGS with gradient"), (result_nm, "Nelder-Mead")):
    best = np.minimum.accumulate([entry["enthalpy_ev"] for entry in res.history])
    ax.semilogy(np.arange(1, best.size + 1), best - result.best_enthalpy_ev + 1e-4, marker="o", ms=3, label=label)
ax.set_xlabel("evaluation")
ax.set_ylabel("best enthalpy above the final L-BFGS value (eV)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# (The curves are shifted by 0.1 meV so that the last point can be drawn on a logarithmic axis.)
#
# With the gradient the enthalpy falls by 0.88 eV and the optimisation is finished: in a run continued to 60
# evaluations it changed by less than 0.1 meV. The simplex has recovered 0.17 eV after the same number of
# evaluations. An evaluation with the gradient takes two and a half times as long as one without, so the
# comparison at equal time is less one-sided than the figure; but the simplex has no information on the slope,
# and the number of evaluations it needs grows with the number of parameters. `max_evaluations` is a budget,
# not an exact count: L-BFGS completes the line search it is in.
#
# Much of the 0.88 eV comes from the starting point, whose confinement of 15 Ha is far too strong. What the
# optimised basis is worth is tested below against the default basis of jsiesta.
#
# ## The pressure sets the price of range
#
# The pressure is the one number you choose. A high pressure gives short orbitals and cheap calculations, a
# low pressure gives long orbitals and a lower energy. A second optimisation at a quarter of the pressure:

# %%
PRESSURE_LOW = 0.05
objective_low = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=PRESSURE_LOW)
t0 = time.perf_counter()
result_low = optimize_basis_enthalpy(objective_low, method="lbfgs", max_evaluations=45)
print(f"{result_low.n_evaluations} evaluations, {time.perf_counter() - t0:.0f} s\n")

print(f"{'parameter':14s} {'start':>8s} {f'{PRESSURE} GPa':>10s} {f'{PRESSURE_LOW} GPa':>10s}")
for spec in space.specs:
    if spec.name in space.active_names:
        print(f"{spec.name:14s} {spec.initial:8.3f} {result.best_params[spec.name]:10.3f} {result_low.best_params[spec.name]:10.3f}")
print(f"{'energy (eV)':23s} {result.best_energy_ev:10.4f} {result_low.best_energy_ev:10.4f}")
print(f"{'volume (Bohr^3)':23s} {result.best_volume_bohr3:10.0f} {result_low.best_volume_bohr3:10.0f}")

# %% [markdown]
# At the lower pressure the first-zeta radii are 0.8 Bohr (3s) and 0.5 Bohr (3p) longer, the orbitals occupy
# 28 % more volume, and the energy of the training structures is 0.14 eV per cell lower. In both cases the
# second zeta of the 3s shell is a short function of 1.7 to 1.8 Bohr, and the confinement is 1 to 2.5 Ha instead
# of the 15 Ha of the start. The inner radius of the 3p confinement has gone to its lower bound of 0.5 Bohr:
# the confining potential then acts over the whole orbital.
#
# This second optimisation is stopped before it is finished (continued to 60 evaluations the enthalpy still
# falls by a few tenths of a meV per evaluation), and it takes longer than the first one, because some trial
# steps land on bases for which the calculation converges slowly.
#
# The result is written in SIESTA's `PAO.Basis` format (energies in Ry, as SIESTA expects):

# %%
print(format_pao_basis_block(result_low.best_species_specs))

# %%
start_species = objective.basis_at(u0)[2]["Si"]
curves = (
    (start_species, ":", "start"),
    (result.best_species_data["Si"], "--", f"{PRESSURE} GPa"),
    (result_low.best_species_data["Si"], "-", f"{PRESSURE_LOW} GPa"),
)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
for species, style, tag in curves:
    r = np.asarray(species.pao_r)
    for i, (values, ang, rc) in enumerate(zip(np.asarray(species.pao_values), species.pao_l, species.pao_rcut)):
        axes[ang].plot(r[r <= rc], values[r <= rc], style, color=f"C{i}", label=f"{tag}, rc = {rc:.2f}")
for ang, ax in enumerate(axes):
    ax.set_title("spd"[ang] + (" (polarisation)" if ang == 2 else ""))
    ax.set_xlabel("r (Bohr)")
    ax.axhline(0.0, color="0.7", lw=0.6)
    ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## Does it help in a real calculation?
#
# The basis enthalpy is a means, not the goal. The test is a normal calculation, at settings that were not used
# in the training: a 4x4x4 k-mesh, 150 Ry and symmetry, at the equilibrium lattice constant. The default DZP
# basis of jsiesta, the two optimised ones and the default TZ2P basis as a reference. The optimised orbitals are
# passed to `Calculation` as they are (`best_species_data`); the last row instead lets the standard generator
# rebuild the orbitals from the parameters, which is what happens when the `PAO.Basis` block is pasted into an
# input file.


# %%
def orbital_volume(species):
    return 2 * sum(4.0 * np.pi / 3.0 * float(rc) ** 3 for rc in np.asarray(species.pao_rcut))


settings = dict(k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=150.0, use_symmetry=True)
config = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=150.0, use_symmetry=True)
calculations = {
    "default DZP": js.Calculation.from_structure(silicon(5.47), PSEUDOS, basis="DZP", **settings),
    f"optimised, {PRESSURE} GPa": js.Calculation(silicon(5.47), result.best_species_data, config, (4, 4, 4)),
    f"optimised, {PRESSURE_LOW} GPa": js.Calculation(silicon(5.47), result_low.best_species_data, config, (4, 4, 4)),
    "default TZ2P": js.Calculation.from_structure(silicon(5.47), PSEUDOS, basis="TZ2P", **settings),
    f"{PRESSURE_LOW} GPa, from the block": js.Calculation.from_structure(
        silicon(5.47), PSEUDOS, basis=dict(result_low.best_species_specs), **settings
    ),
}
rows = []
for name, calc in calculations.items():
    res = calc.run()
    rows.append((name, res.basis.n_orb, orbital_volume(calc.species["Si"]), res.energy_ev, res.pressure_gpa))
e_ref = rows[3][3]
print(f"{'basis':26s} {'orbitals':>8s} {'volume (Bohr^3)':>16s} {'E - E(TZ2P) (meV/atom)':>24s} {'P (GPa)':>9s}")
for name, n_orb, volume, energy, pressure in rows:
    print(f"{name:26s} {n_orb:8d} {volume:16.0f} {(energy - e_ref) * 500:24.1f} {pressure:9.2f}")

# %% [markdown]
# The basis optimised at 0.05 GPa is 71 meV per atom lower in energy than the default DZP basis, with slightly
# less orbital volume, and 20 meV per atom lower than the default TZ2P basis, which has 44 orbitals instead
# of 26. The total energy is variational in the basis, so lower is better. The basis optimised at 0.2 GPa is
# 13 meV per atom above the default DZP, with a quarter less volume: at that pressure the optimiser was asked
# to save range, and it did.
#
# The pressure in the last column is the stress of the crystal, not the basis pressure. The reference gives
# zero at this lattice constant; the basis optimised at 0.2 GPa gives -2.0 GPa, which means a shorter
# equilibrium lattice constant. Short orbitals make the energy depend on the volume of the cell in a way the
# complete basis does not, and the training looked at energies only. Exercise 4 looks at this.
#
# The last row differs from the third by 0.5 meV per atom. The standard generator works on a logarithmic radial
# grid and moves each cut-off radius to a grid point, so it does not build exactly the orbitals the optimiser
# saw (compare the volumes); in tutorial 13 this costs 6 meV per atom. For most purposes the block is good
# enough; to reproduce the optimised numbers, pass `best_species_data` as done here.
#
# ## Limits
#
# * The gradient is implemented for calculations without spin and without symmetry, with LDA and GGA
#   functionals. The older route (`BasisEnthalpyObjective`, methods `nm`, `powell`, `de`) has none of these
#   limits and can also vary the charge of the free atom.
# * Soft confinement is required for every shell, and a shell can have one polarisation orbital.
# * L-BFGS finds the nearest minimum. The basis enthalpy can have several; the older route offers a global
#   search (`de`), and its result can be refined here.
# * The result depends on the training set: this basis was trained on bulk silicon only.
#
# ## Exercises
#
# 1. Repeat the optimisation with a basis pressure of 1 GPa. Which parameters change most, and where does the
#    result fall in the table of the test calculation?
# 2. Start from a different point: multiply the starting radii by 1.2 through `ShellOptConfig` and
#    `MappedBasisSpace.from_species_configs`. Do you reach the same minimum?
# 3. Train with a 4x4x4 k-mesh and 150 Ry instead. How much do the optimised parameters move, compared with
#    the difference between start and optimum?
# 4. Add a third training structure, silicon expanded to 5.65 Å. How does the pressure in the test calculation
#    change?
