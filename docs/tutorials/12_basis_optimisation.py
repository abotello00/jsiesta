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
# whole gradient for the price of about two energy evaluations.
#
# **You will learn** to set up training structures and a parameter space, to evaluate and check the gradient,
# to optimise with a quasi-Newton method, to use the pressure to choose between accuracy and range, and to
# assess the resulting basis by its equation of state and its bands against a plane-wave calculation.
#
# Run time: about half an hour on a laptop CPU.

# %%
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import jax_siesta as js
from jax_siesta.app import band_energies_on, compare_bands, equation_of_state, fit_equation_of_state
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
# With the gradient the enthalpy falls by 0.91 eV, and the last evaluations gain about a meV each: the
# optimisation is close to finished. The simplex has recovered 0.24 eV after the same number of
# evaluations. An evaluation with the gradient takes 1.5 to 2.5 times as long as one without (the times
# printed here depend on what else the computer was doing), so the comparison at equal time
# is less one-sided than the figure; but the simplex has no information on the slope, and the number of
# evaluations it needs grows with the number of parameters. `max_evaluations` is a budget,
# not an exact count: L-BFGS completes the line search it is in.
#
# Much of the 0.91 eV comes from the starting point, whose confinement of 15 Ha is far too strong. What the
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
# At the lower pressure the first-zeta radii are 0.3 Bohr (3s) and 0.6 Bohr (3p) longer, the orbitals occupy
# 30 % more volume, and the energy of the training structures is 0.15 eV per cell lower. In both cases the
# second zeta of the 3s shell is a short function of 1.7 to 1.8 Bohr, and the confinement is 1 to 3.3 Ha instead
# of the 15 Ha of the start. At 0.05 GPa the inner radius of the 3p confinement has gone to its lower bound of
# 0.5 Bohr (0.8 Bohr at 0.2 GPa): the confining potential then acts over the whole orbital.
#
# This second optimisation is stopped by its budget, not by convergence, and it takes longer than the first
# one, because some trial steps land on bases for which the calculation converges slowly.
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
# The basis optimised at 0.05 GPa is 40 meV per atom lower in energy than the default DZP basis, with a fifth
# less orbital volume, and within 12 meV per atom of the default TZ2P basis, which has 44 orbitals instead
# of 26. The total energy is variational in the basis, so lower is better. The basis optimised at 0.2 GPa is
# 39 meV per atom above the default DZP, with 40 % less volume: at that pressure the optimiser was asked
# to save range, and it did.
#
# The pressure in the last column is the stress of the crystal, not the basis pressure. Plane waves give almost
# zero at this lattice constant (their equilibrium is at 5.469 Å, see below) and the default bases about
# +1 GPa; the basis optimised at 0.2 GPa gives -1.6 GPa, which means a shorter equilibrium lattice constant.
# Short orbitals make the energy depend on the volume of the cell in a way the complete basis does not, and
# the training looked at energies only. Exercise 4 looks at this.
#
# The last row agrees with the third to the 0.1 meV per atom shown. The standard generator works on a
# logarithmic radial grid and moves each cut-off radius to a grid point, so it does not build exactly the
# orbitals the optimiser saw (compare the volumes); in tutorial 13 the difference is larger. For most purposes
# the block is good enough; to reproduce the optimised numbers, pass `best_species_data` as done here.

# %% [markdown]
# ## Equation of state and bands against plane waves
#
# One energy at one volume is a thin test. What you compute with a basis are structures and bands, so those
# are what to look at, against a calculation without atomic orbitals. `examples/basis_optimisation/reference`
# holds ABINIT results for this crystal with the same pseudopotential files (plane waves up to 60 Ha, 8x8x8
# k-points): total energies at nine lattice constants, and bands along L-Γ-X-W-K-Γ.
#
# Three helpers of `jax_siesta.app` do the work. `equation_of_state` runs the crystal at scaled volumes and
# fits the Birch-Murnaghan form, which gives the equilibrium lattice constant, the bulk modulus $B_0$ and its
# pressure derivative. `band_energies_on` gives the bands at the k-points of the reference, and `compare_bands`
# aligns both at the valence-band maximum and returns the root-mean-square deviation over all band energies
# within 5 eV of the Fermi level (the middle of the gap). None of this enters the optimisation; it is the
# check after it.

# %%
reference = json.loads((PSEUDOS.parent / "basis_optimisation" / "reference" / "si.json").read_text())
ref_eos = fit_equation_of_state(reference["eos"]["volume_ang3"], reference["eos"]["energy_ev"])
kpoints = np.array(reference["bands"]["kpoints_frac"])
ref_bands = np.array(reference["bands"]["energies_ev"])

ASSESS_K = (6, 6, 6)
assess_config = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=200.0, use_symmetry=True)
assessed = {}
for name in list(calculations)[:4]:
    species = calculations[name].species
    eos = equation_of_state(silicon(5.47), species, assess_config, ASSESS_K)
    energies, n_electrons = band_energies_on(silicon(5.47), species, assess_config, ASSESS_K, kpoints)
    assessed[name] = (eos, compare_bands(energies, ref_bands, n_electrons, window_ev=5.0))


def lattice_constant(eos):
    return (4.0 * eos.v0_ang3) ** (1.0 / 3.0)


print(f"{'basis':22s} {'a0 (Ang)':>9s} {'B0 (GPa)':>9s} {'B0p':>5s} {'band rms (meV)':>15s} {'max (meV)':>10s} {'gap (eV)':>9s}")
for name, (eos, bands) in assessed.items():
    print(f"{name:22s} {lattice_constant(eos):9.4f} {eos.b0_gpa:9.1f} {eos.bp:5.2f} {1000 * bands.rms_ev:15.0f}"
          f" {1000 * bands.max_ev:10.0f} {bands.gap_ev:9.3f}")  # fmt: skip
ref_gap = next(iter(assessed.values()))[1].reference_gap_ev
print(f"{'ABINIT':22s} {lattice_constant(ref_eos):9.4f} {ref_eos.b0_gpa:9.1f} {ref_eos.bp:5.2f} {'':15s} {'':10s} {ref_gap:9.3f}")

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.8))
v = np.linspace(ref_eos.volumes_ang3.min(), ref_eos.volumes_ang3.max(), 200)
ax.plot(v, ref_eos.energy_ev(v) - ref_eos.e0_ev, "k--", lw=1.6, label="ABINIT")
for i, (name, (eos, _)) in enumerate(assessed.items()):
    ax.plot(eos.volumes_ang3, eos.energies_ev - eos.e0_ev, "o", color=f"C{i}", ms=3)
    ax.plot(v, eos.energy_ev(v) - eos.e0_ev, color=f"C{i}", lw=1, label=name)
ax.set_xlabel("volume per cell (Å$^3$)")
ax.set_ylabel("E − E$_0$ (eV)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Every curve is drawn relative to its own minimum, so the figure shows the position of the minimum and the
# curvature, not the total energies. The bands, each basis on top of the reference; the grey band marks the
# window of the deviation in the table:

# %%
fig, axes = plt.subplots(1, len(assessed), figsize=(3.4 * len(assessed), 4.4), sharey=True)
ticks = reference["bands"]["tick_index"]
for ax, (name, (_, bands)) in zip(axes, assessed.items()):
    ax.plot(bands.reference_ev - bands.fermi_ev, color="k", lw=1.6)
    ax.plot(bands.energies_ev - bands.fermi_ev, color="C3", lw=0.9, ls="--")
    ax.plot([], [], color="k", lw=1.6, label="ABINIT")
    ax.plot([], [], color="C3", lw=0.9, ls="--", label="jsiesta")
    ax.axhspan(-5.0, 5.0, color="0.92", zorder=0)
    for t in ticks:
        ax.axvline(t, color="0.7", lw=0.6)
    ax.set_xticks(ticks, reference["bands"]["tick_labels"])
    ax.set_xlim(0, len(kpoints) - 1)
    ax.set_ylim((-13.5, 9.0))
    ax.set_title(f"{name}\nrms {1000 * bands.rms_ev:.0f} meV", fontsize=9)
axes[0].set_ylabel("E − E$_F$ (eV)")
axes[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()

# %% [markdown]
# The picture is less simple than the total energy suggested.
#
# * **Bands.** The lower energy does not give better bands: within the window the basis optimised at 0.05 GPa
#   deviates from plane waves by 62 meV, the default DZP by 48 meV and the default TZ2P by 31 meV. The basis
#   optimised at 0.2 GPa doubles the deviation of the default DZP (97 meV). The gap is closer to the plane-wave
#   value with the optimised bases (0.627 eV at 0.05 GPa against 0.610 eV; default DZP 0.579 eV).
# * **Outside the window.** Look at the lowest band at Γ in the panels of the optimised bases: it is flat and
#   lies about 0.4 eV above the reference, at both pressures; the default bases do not have this defect. The
#   number in the table does not see it, the figure does.
# * **Equation of state.** The optimised bases give a shorter lattice constant and a larger bulk modulus than
#   the default ones, and more so at the higher pressure (5.430 Å and 104 GPa at 0.2 GPa, 5.459 Å and 95 GPa at
#   0.05 GPa, against 5.469 Å and 88 GPa with plane waves). In the figure their energy rises too fast on
#   expansion, where short orbitals cannot follow the atoms. This is the same defect as the negative stress in
#   the table further up.
# * **The default bases are not at the plane-wave values either**: DZP and TZ2P give 5.480 Å and 89 GPa, a
#   lattice constant about 0.01 Å longer than with plane waves.
#
# So the optimisation at 0.05 GPa has bought a lower energy and a better gap, at the price of bands that
# deviate more within the window, of the bottom of the valence band and of a stiffer equation of state.
# Whether that is a good trade depends on what the basis is for. The basis enthalpy rewards a low energy at each training volume, not
# the right energy differences between volumes, and nothing in it looks at bands.
#
# `examples/basis_optimisation` repeats this at production level for Si and SiC: optimisation without a limit
# on the evaluations until the enthalpy changes by less than 5 meV, training on three volumes with denser
# k-points, and the same assessment with converged settings.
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
