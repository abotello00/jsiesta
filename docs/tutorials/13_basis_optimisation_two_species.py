# %% [markdown]
# # 13. Optimising the basis of a compound
#
# Tutorial 12 optimised the basis of silicon. With two species the number of parameters doubles, and this is
# where gradients pay off: the whole gradient comes from one extra build of the Hamiltonian, while a
# derivative-free search needs more evaluations for every parameter added. The example is cubic silicon
# carbide, with 16 parameters for a DZP basis on both species.
#
# **You will learn** to train the bases of several species together, to read the gradient species by species,
# and to see what the optimisation does to the orbitals of each element in the compound.
#
# Run time: about ten minutes on a laptop CPU.

# %%
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import jax_siesta as js
from jax_siesta.core.types import SCFConfig
from jax_siesta.scf.driver import build_monkhorst_pack_mesh
from jax_siesta.species import (
    BasisEnthalpyGradientObjective,
    BasisTrainingStructure,
    default_opt_space_from_psml,
    format_pao_basis_block,
    optimize_basis_enthalpy,
)
from jax_siesta.species.basis_grad import basis_enthalpy_and_gradient

PSEUDOS = Path("../../examples/pseudos").resolve()
plt.rcParams["figure.dpi"] = 90

# %% [markdown]
# ## Set-up
#
# Everything is as in tutorial 12, with two entries in the dictionary of pseudopotentials. The training
# structures are zincblende SiC at two lattice constants around the experimental one (4.36 Å).


# %%
def sic(a):
    cell = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    return js.make_structure(cell, ["Si", "C"], [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)


targets = [BasisTrainingStructure(sic(a), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5)) for a in (4.25, 4.38)]
scf = SCFConfig(
    nspin=1, xc_functional="PBE", mesh_cutoff_ry=80.0, d_tol=1e-7, h_tol_ha=1e-7, max_scf_iterations=200,
    use_symmetry=False,
)
psml = {"Si": PSEUDOS / "Si.psml", "C": PSEUDOS / "C.psml"}
space = default_opt_space_from_psml(psml, basis_size="DZP", xc="PBE", optimize_q=False)
objective = BasisEnthalpyGradientObjective(space, psml, targets, scf, pressure_gpa=0.2)
print(space.ndim, "parameters:", ", ".join(space.active_names))

# %% [markdown]
# ## What the gradient says before any optimisation
#
# The gradient at the starting point is already informative. It is easier to read in the physical parameters
# than in the unconstrained coordinates of the optimiser, so the next cell calls the function underneath the
# objective for one training structure. Radii are in Bohr and `V0` in Hartree; a negative entry means that
# increasing the parameter lowers the enthalpy.

# %%
u0 = objective.initial_u()
params0, _ = space.decode_smooth(u0)
thetas0 = {label: np.array([params0[name] for name in names]) for label, names in objective._names.items()}
kmesh = build_monkhorst_pack_mesh((2, 2, 2), (0.5, 0.5, 0.5))
timings = {}
basis_enthalpy_and_gradient(targets[1].structure, objective.atoms, thetas0, kmesh, scf, pressure_gpa=0.2)
h_start, grad_start, details = basis_enthalpy_and_gradient(
    targets[1].structure, objective.atoms, thetas0, kmesh, scf, pressure_gpa=0.2, timings_out=timings
)
print(f"{'parameter':14s} {'value':>8s} {'dH/dp (eV per unit)':>20s}")
for label in ("Si", "C"):
    for name, value, slope in zip(objective._names[label], thetas0[label], grad_start[label]):
        print(f"{name:14s} {value:8.3f} {slope:20.4f}")
print(f"\n{details['n_orb']} orbitals, extended to {details['n_orb_extended']} for the gradient")
print("seconds:", {key: round(val, 2) for key, val in timings.items()})

# %% [markdown]
# Nearly all radii have a positive slope: at this pressure the starting orbitals are longer than they are
# worth. The largest slopes belong to the first zeta of Si 3p, the longest orbital, and to the second zetas of
# carbon. The slopes in `V0` look small, but `V0` can move by tens of Hartree, and they are all positive: the
# 15 Ha of the start is too strong for every shell. The slopes in `ri` are negative, so the confinement should
# start further out. All of this is local information, valid near the starting point.
#
# The timing shows where the work goes. `scf` is the ordinary calculation. For the gradient, each derivative
# of a radial function is added to the basis as an extra function (`tangents`), the Hamiltonian and the overlap
# are built once in this extended basis (`extended_matrices`), and the terms of the neutral-atom reference are
# added (`neutral_atom`). The 16 derivatives together cost a little more than twice the calculation itself; by
# central differences they would cost 32 calculations.
#
# ## Optimisation

# %%
N_EVAL = 30
t0 = time.perf_counter()
result = optimize_basis_enthalpy(objective, method="lbfgs", max_evaluations=N_EVAL)
t_lbfgs = time.perf_counter() - t0
history = np.array([entry["enthalpy_ev"] for entry in result.history])
print(f"{result.n_evaluations} evaluations in {t_lbfgs:.0f} s: {history[0]:.4f} -> {result.best_enthalpy_ev:.4f} eV")

fig, ax = plt.subplots(figsize=(6.0, 3.4))
best = np.minimum.accumulate(history)
ax.semilogy(np.arange(1, best.size + 1), best - best[-1] + 1e-4, marker="o", ms=3)
ax.set_xlabel("evaluation")
ax.set_ylabel("best enthalpy above the final value (eV)")
fig.tight_layout()

# %%
print(f"{'parameter':14s} {'start':>8s} {'optimised':>10s}")
for spec in space.specs:
    if spec.name in space.active_names:
        print(f"{spec.name:14s} {spec.initial:8.3f} {result.best_params[spec.name]:10.3f}")
print()
print(format_pao_basis_block(result.best_species_specs))

# %% [markdown]
# The orbitals of carbon shrink most (first zetas from 4.5 and 5.5 Bohr to 3.2 and 3.9 Bohr), those of silicon
# less (5.3 and 6.8 to 4.9 and 5.9 Bohr). The confinement is relaxed from 15 Ha to between 1 and 7 Ha, and
# carbon keeps a stronger one than silicon.
#
# The optimisation was stopped by the budget, not by convergence, and the enthalpy is flat in several
# directions: with a budget of 25 evaluations the same start gives -278.58 eV, and second-zeta radii that
# differ from the ones above by several tenths of a Bohr. Read the parameters as one good basis, not as the
# optimum; exercise 3 of tutorial 12 and a larger budget tell you how far they are from it.

# %%
start_species = objective.basis_at(u0)[2]
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
for row, label in enumerate(("Si", "C")):
    for species, style, tag in ((start_species[label], "--", "start"), (result.best_species_data[label], "-", "optimised")):
        r = np.asarray(species.pao_r)
        for i, (values, ang, rc) in enumerate(zip(np.asarray(species.pao_values), species.pao_l, species.pao_rcut)):
            axes[row, ang].plot(r[r <= rc], values[r <= rc], style, color=f"C{i}", label=f"{tag}, rc = {rc:.2f}")
    for ang in range(3):
        axes[row, ang].set_title(f"{label} {'spd'[ang]}" + (" (polarisation)" if ang == 2 else ""))
        axes[row, ang].legend(fontsize=7)
        axes[row, ang].axhline(0.0, color="0.7", lw=0.6)
for ax in axes[1]:
    ax.set_xlabel("r (Bohr)")
fig.tight_layout()

# %% [markdown]
# ## Test in a normal calculation
#
# As in tutorial 12, the test uses settings that were not part of the training: the experimental lattice
# constant, a 4x4x4 k-mesh, 150 Ry and symmetry. The number of matrix elements of the Hamiltonian measures the
# cost of everything that follows the choice of the basis. The optimised orbitals are passed as they are; the
# last row lets the standard generator rebuild them from the `PAO.Basis` block.

# %%
settings = dict(k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=150.0, use_symmetry=True)
config = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=150.0, use_symmetry=True)
calculations = {
    "default DZP": js.Calculation.from_structure(sic(4.36), PSEUDOS, basis="DZP", **settings),
    "optimised DZP": js.Calculation(sic(4.36), result.best_species_data, config, (4, 4, 4)),
    "default TZ2P": js.Calculation.from_structure(sic(4.36), PSEUDOS, basis="TZ2P", **settings),
    "optimised, from the block": js.Calculation.from_structure(
        sic(4.36), PSEUDOS, basis=dict(result.best_species_specs), **settings
    ),
}
rows = []
for name, calc in calculations.items():
    res = calc.run()
    rows.append((name, res.basis.n_orb, res.pattern.n_edges, res.energy_ev, res.pressure_gpa))
e_ref = rows[2][3]
print(f"{'basis':26s} {'orbitals':>8s} {'matrix elements':>16s} {'E - E(TZ2P) (meV/atom)':>24s} {'P (GPa)':>9s}")
for name, n_orb, n_edges, energy, pressure in rows:
    print(f"{name:26s} {n_orb:8d} {n_edges:16d} {(energy - e_ref) * 500:24.1f} {pressure:9.2f}")

# %% [markdown]
# The optimised basis is 65 meV per atom lower in energy than the default DZP basis, and its Hamiltonian has
# 8 % fewer matrix elements. The default TZ2P basis is another 21 meV per atom lower, with almost three times
# the matrix elements of a DZP basis. The stress, however, is not closer to the reference: 0.2 GPa against 2.6
# GPa for TZ2P and 4.0 GPa for the default DZP. As in tutorial 12, the training used energies only.
#
# Rebuilding the orbitals from the block with the standard generator costs 6 meV per atom, because that
# generator moves each radius to a point of its radial grid.
#
# ## Exercises
#
# 1. Freeze the basis of silicon at the result of tutorial 12 and optimise only carbon (build the space with
#    `MappedBasisSpace.from_species_configs` and its `frozen` argument). How much enthalpy is lost compared with
#    the joint optimisation?
# 2. Add diamond and bulk silicon to the training set, each with its own weight. Does one basis serve the three
#    materials, and what does it cost in the enthalpy of SiC?
# 3. Count the evaluations a central finite difference of the gradient would need for this problem, and compare
#    the time with the timing printed above.
