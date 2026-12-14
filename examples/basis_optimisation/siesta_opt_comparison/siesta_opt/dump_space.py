"""Write the parameter space that siesta-opt builds for si.toml (names, bounds, initial values) to space.json."""

import json
from pathlib import Path

from siesta_opt.basis_config import BASIS_SIZES
from siesta_opt.config import load_config
from siesta_opt.dry_run import parse_siesta_output
from siesta_opt.mapped_params import MappedParameterSpace

here = Path(__file__).resolve().parent
config = load_config(here / "si.toml")
shells = parse_siesta_output(config.dry_run_output_path.read_text())
bounds = config.parameter_bounds
space = MappedParameterSpace.from_shell_structure(
    shells, BASIS_SIZES["DZP"], ["Si"], ic_bounds=tuple(bounds.ic_bounds), vcte_bounds=tuple(bounds.vcte_bounds),
    rc_lo_mult=bounds.rc_lo_mult, rc_z1_abs_max=bounds.rc_z1_abs_max, rc_gap=bounds.rc_gap, rinn_lo=bounds.rinn_lo,
    rinn_gap=bounds.rinn_gap, basis_spec=config.basis_spec,
)  # fmt: skip
specs = [
    {"name": s.name, "lo": s.lo, "hi": s.hi, "initial": s.initial, "depends_on": s.depends_on, "gap": s.gap}
    for s in space.specs
]
(here / "space.json").write_text(
    json.dumps({"shells": shells, "specs": specs, "u0": list(space.get_initial_u())}, indent=1)
)
for s in specs:
    print(s)
