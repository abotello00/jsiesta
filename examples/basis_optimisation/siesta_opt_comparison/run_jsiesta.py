"""The jsiesta routes of the timing comparison with siesta-opt: Si DZP at a basis pressure of 0.05 GPa.

Usage: python run_jsiesta.py ROUTE

ROUTE
    matched   BOBYQA over the parameter space of siesta-opt (siesta_opt/space.json: species charge, cut-off radii,
              soft confinement of 3s, 3p and of an explicit 3d shell), orbitals of ``generate_species_from_psml``,
              symmetry on. Same starting vector, bounds and BOBYQA settings as the siesta-opt run.
    smooth    BOBYQA over the space of the gradient objective (no species charge, perturbative 3d), orbitals of
              the continuous generator, value only.
    lbfgs     L-BFGS with the analytic gradient over the same space as ``smooth``.

Writes results/jsiesta_ROUTE.json with the enthalpy and the wall time of every evaluation. The clock starts before
the objective is built, so the set-up of the atoms and the compilation are included.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import jax_siesta as js
from jax_siesta.core.types import SCFConfig
from jax_siesta.species import (
    BasisEnthalpyGradientObjective,
    BasisEnthalpyObjective,
    BasisTrainingStructure,
    default_opt_space_from_psml,
    format_pao_basis_block,
    optimize_basis_enthalpy,
)
from jax_siesta.species.basis_opt import BasisParamSpec, MappedBasisSpace, ShellOptConfig

HERE = Path(__file__).resolve().parent
PSML = {"Si": HERE.parents[1] / "pseudos" / "Si.psml"}
PRESSURE_GPA = 0.05
K_GRID = (6, 6, 6)  # unshifted, as written by siesta-opt
HARTREE_EV = 27.211386245988
BOBYQA = {"rhobeg": 0.15, "rhoend": 1e-3}
MAX_EVALUATIONS = 300


def scf(symmetry: bool, tolerance: float) -> SCFConfig:
    return SCFConfig(
        nspin=1, xc_functional="PBE", mesh_cutoff_ry=200.0, d_tol=tolerance, h_tol_ha=min(tolerance, 1e-4 / HARTREE_EV),
        electronic_temp_ha=0.025 / HARTREE_EV, max_scf_iterations=100, use_symmetry=symmetry,
    )  # fmt: skip


def siesta_opt_space() -> MappedBasisSpace:
    """The parameter space of siesta-opt in jsiesta names and units (vcte in Ry becomes v0 in Ha)."""
    data = json.loads((HERE / "siesta_opt" / "space.json").read_text())

    def name(n: str) -> str:
        return n.replace("_ionic_charge", "_q").replace("_vcte", "_v0_ha").replace("_rinn", "_ri")

    specs = []
    for s in data["specs"]:
        f = 0.5 if s["name"].endswith("_vcte") else 1.0
        specs.append(
            BasisParamSpec(
                name=name(s["name"]), lo=f * s["lo"], hi=None if s["hi"] is None else f * s["hi"], initial=f * s["initial"],
                depends_on=None if s["depends_on"] is None else name(s["depends_on"]), gap=s["gap"],
            )
        )  # fmt: skip
    shells = (
        ShellOptConfig(n=3, l=0, n_zeta=2),
        ShellOptConfig(n=3, l=1, n_zeta=2),
        ShellOptConfig(n=3, l=2, n_zeta=1, is_polarization=True, polarization_mode="eigenstate", parent_l=1),
    )
    return MappedBasisSpace(specs=specs, species_shells={"Si": shells}, xc="PBE")


route = sys.argv[1]
t_start = time.perf_counter()
cell = 5.47 * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
structure = js.make_structure(cell, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)
target = BasisTrainingStructure(structure, k_grid=K_GRID, k_shifts=(0.0, 0.0, 0.0))
if route == "matched":
    space = siesta_opt_space()
    objective = BasisEnthalpyObjective(space, PSML, [target], scf(True, 1e-5), pressure_gpa=PRESSURE_GPA)
else:
    space = default_opt_space_from_psml(PSML, basis_size="DZP", xc="PBE", optimize_q=False)
    tolerance = 1e-7 if route == "lbfgs" else 1e-5  # the gradient needs a tightly converged density matrix
    objective = BasisEnthalpyGradientObjective(
        space, PSML, [target], scf(False, tolerance), pressure_gpa=PRESSURE_GPA
    )

times: list[float] = []


def timed(function):
    def wrapper(*args, **kwargs):
        out = function(*args, **kwargs)
        times.append(time.perf_counter() - t_start)
        value = out[0] if isinstance(out, tuple) else out
        step = times[-1] - (times[-2] if len(times) > 1 else 0.0)
        print(
            f"evaluation {len(times):4d}  H = {value:14.6f} eV  best {objective.best_enthalpy_ev:14.6f}  {step:6.1f} s",
            flush=True,
        )
        return out

    return wrapper


if route == "matched":
    objective.evaluate_details = timed(objective.evaluate_details)
else:
    objective.value_and_gradient = timed(objective.value_and_gradient)

if route == "lbfgs":
    result = optimize_basis_enthalpy(
        objective, method="lbfgs", max_evaluations=MAX_EVALUATIONS, enthalpy_tol_ev=1e-3, tol_iterations=3
    )
else:
    result = optimize_basis_enthalpy(
        objective, method="bobyqa", max_evaluations=MAX_EVALUATIONS, method_options=BOBYQA
    )
wall = time.perf_counter() - t_start
block = format_pao_basis_block(result.best_species_specs)
print(
    f"{route}: {result.message}; {result.n_evaluations} evaluations, {wall:.0f} s, best {result.best_enthalpy_ev:.6f} eV"
)
print(block)

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / f"jsiesta_{route}.json").write_text(
    json.dumps(
        {
            "route": route,
            "ndim": space.ndim,
            "message": result.message,
            "n_evaluations": result.n_evaluations,
            "wall_s": wall,
            "enthalpy_ev": result.best_enthalpy_ev,
            "energy_ev": result.best_energy_ev,
            "params": result.best_params,
            "effective_params": result.best_effective_params,
            "pao_basis": block,
            "history": [
                {"eval": h["eval"], "enthalpy_ev": h["enthalpy_ev"], "t_s": t}
                for h, t in zip(result.history, times)
            ],
        },
        indent=1,
    )  # fmt: skip
)
