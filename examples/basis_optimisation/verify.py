"""How much enthalpy does the 5 meV criterion leave? Continue a finished optimisation with a ten times tighter one.

Usage: python verify.py SYSTEM PRESSURE_GPA      (after optimise.py)

Restarts L-BFGS at the optimised parameters and stops when the enthalpy falls by less than 0.5 meV over five
iterations, or after 150 evaluations. Writes results/SYSTEM_pPRESSURE_verify.json.
"""

import json
import sys
import time

from common import RESULTS, TRAIN_K, TRAIN_SCALES, TRAIN_SCF, crystal, psml_files
from jax_siesta.species import (
    BasisEnthalpyGradientObjective,
    BasisTrainingStructure,
    default_opt_space_from_psml,
    optimize_basis_enthalpy,
)

system, pressure = sys.argv[1], float(sys.argv[2])
tag = f"{system}_p{pressure:g}"
done = json.loads((RESULTS / f"{tag}.json").read_text())
psml = psml_files(system)
targets = [BasisTrainingStructure(crystal(system, s), k_grid=TRAIN_K, k_shifts=(0.5, 0.5, 0.5)) for s in TRAIN_SCALES]
space = default_opt_space_from_psml(psml, basis_size="DZP", xc="PBE", optimize_q=False)
objective = BasisEnthalpyGradientObjective(space, psml, targets, TRAIN_SCF, pressure_gpa=pressure)
t0 = time.perf_counter()
result = optimize_basis_enthalpy(
    objective, method="lbfgs", max_evaluations=150, enthalpy_tol_ev=5e-4, tol_iterations=5,
    initial_u=space.encode_smooth(done["params"]),
)  # fmt: skip
gain = done["enthalpy_ev"] - result.best_enthalpy_ev
moved = {k: result.best_params[k] - v for k, v in done["params"].items()}
print(f"{tag}: {result.message}; {result.n_evaluations} evaluations, {time.perf_counter() - t0:.0f} s")
print(f"enthalpy {done['enthalpy_ev']:.6f} -> {result.best_enthalpy_ev:.6f} eV, gain {1000 * gain:.2f} meV")
print("largest parameter change:", max(moved.items(), key=lambda kv: abs(kv[1])))
(RESULTS / f"{tag}_verify.json").write_text(
    json.dumps({"message": result.message, "n_evaluations": result.n_evaluations, "gain_ev": gain,
                "enthalpy_ev": result.best_enthalpy_ev, "params": result.best_params, "parameter_change": moved}, indent=1)
)  # fmt: skip
