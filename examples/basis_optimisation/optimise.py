"""Production optimisation of a DZP basis: unlimited budget, converged to 5 meV per cell in the basis enthalpy.

Converged means that a restarted L-BFGS run gains less than 5 meV per cell (see the loop below).

Usage: python optimise.py SYSTEM PRESSURE_GPA      (SYSTEM: si or sic)

Writes results/SYSTEM_pPRESSURE.json (history, parameters, PAO.Basis block) and .pkl (the optimised species with
the orbitals of the continuous generator, for assess.py).
"""

import json
import pickle
import sys
import time

from common import ENTHALPY_TOL_EV, RESULTS, TRAIN_K, TRAIN_SCALES, TRAIN_SCF, crystal, psml_files
from jax_siesta.species import (
    BasisEnthalpyGradientObjective,
    BasisTrainingStructure,
    default_opt_space_from_psml,
    format_pao_basis_block,
    optimize_basis_enthalpy,
)

system, pressure = sys.argv[1], float(sys.argv[2])
psml = psml_files(system)
targets = [BasisTrainingStructure(crystal(system, s), k_grid=TRAIN_K, k_shifts=(0.5, 0.5, 0.5)) for s in TRAIN_SCALES]
space = default_opt_space_from_psml(psml, basis_size="DZP", xc="PBE", optimize_q=False)
objective = BasisEnthalpyGradientObjective(space, psml, targets, TRAIN_SCF, pressure_gpa=pressure)

_evaluate = objective.value_and_gradient


def logged(u, compute_gradient=True):
    t0 = time.perf_counter()
    out = _evaluate(u, compute_gradient)
    print(f"evaluation {objective.n_evaluations:4d}  H = {out[0]:14.6f} eV  best {objective.best_enthalpy_ev:14.6f}"
          f"  {time.perf_counter() - t0:6.1f} s", flush=True)  # fmt: skip
    return out


objective.value_and_gradient = logged
t0 = time.perf_counter()
# L-BFGS can creep along a flat direction with less than the threshold per iteration and then fall further. A run
# that stops on the threshold is therefore restarted from its best point with an empty curvature memory, until a
# whole restart gains less than the threshold.
start_u, rounds = None, []
for _ in range(30):
    before = objective.best_enthalpy_ev
    result = optimize_basis_enthalpy(
        objective, method="lbfgs", max_evaluations=None, enthalpy_tol_ev=ENTHALPY_TOL_EV, tol_iterations=3,
        initial_u=start_u,
    )  # fmt: skip
    rounds.append({"n_evaluations": result.n_evaluations, "enthalpy_ev": result.best_enthalpy_ev, "message": result.message})
    print(f"round {len(rounds)}: {result.message}; best {result.best_enthalpy_ev:.6f} eV", flush=True)
    if before - result.best_enthalpy_ev < ENTHALPY_TOL_EV:
        break
    start_u = result.best_u
wall = time.perf_counter() - t0
print(f"{len(rounds)} rounds, {result.n_evaluations} evaluations, {wall:.0f} s")
block = format_pao_basis_block(result.best_species_specs)
print(block)

RESULTS.mkdir(exist_ok=True)
tag = f"{system}_p{pressure:g}"
(RESULTS / f"{tag}.json").write_text(
    json.dumps(
        {
            "system": system, "pressure_gpa": pressure, "message": result.message, "rounds": rounds, "n_evaluations": result.n_evaluations,
            "wall_s": wall, "enthalpy_ev": result.best_enthalpy_ev, "energy_ev": result.best_energy_ev,
            "volume_bohr3": result.best_volume_bohr3, "start": {sp.name: sp.initial for sp in space.specs},
            "params": result.best_params, "pao_basis": block,
            "history": [{"eval": h["eval"], "enthalpy_ev": h["enthalpy_ev"], "energy_ev": h["energy_ev"]} for h in result.history],
        },
        indent=1,
    )  # fmt: skip
)
with open(RESULTS / f"{tag}.pkl", "wb") as fh:
    pickle.dump(result.best_species_data, fh)
