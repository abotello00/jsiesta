"""Evaluate the final basis of every route in SIESTA, at the settings of the optimisation.

Usage: SIESTA=/path/to/siesta NP=4 python check_in_siesta.py

Takes siesta_opt/initial_input.fdf, replaces its PAO.Basis block and runs SIESTA in results/siesta_check/NAME.
Writes results/siesta_check.json with the total energy and the basis enthalpy of each block.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
template = (HERE / "siesta_opt" / "initial_input.fdf").read_text().replace("SaveRho  T\n", "")
block_re = re.compile(r"%block pao-basis.*?%endblock pao-basis", re.S | re.I)

blocks = {"start": block_re.search(template).group(0), "default_dzp": "PAO.BasisSize DZP"}
siesta_opt = json.loads((HERE / "siesta_opt" / "results" / "results.json").read_text())
blocks["siesta_opt"] = siesta_opt["results"]["DZP"]["pao_basis_block"].strip()
for route in ("matched", "smooth", "lbfgs"):
    path = RESULTS / f"jsiesta_{route}.json"
    if path.exists():
        blocks[f"jsiesta_{route}"] = json.loads(path.read_text())["pao_basis"].strip()

command = f"mpirun -n {os.environ.get('NP', '4')} {os.environ.get('SIESTA', 'siesta')} input.fdf < /dev/null"
out: dict[str, dict] = {}
for name, block in blocks.items():
    work = RESULTS / "siesta_check" / name
    work.mkdir(parents=True, exist_ok=True)
    (work / "input.fdf").write_text(block_re.sub(lambda _m: block, template))
    shutil.copy2(HERE.parents[1] / "pseudos" / "Si.psml", work / "Si.psml")
    text = subprocess.run(
        command,
        shell=True,
        cwd=work,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    ).stdout
    (work / "siesta.out").write_text(text)
    energy = re.search(r"siesta:\s+Total =\s+(-?[\d.]+)", text)
    enthalpy = re.search(r"\(Free\)E \+ p_basis\*V_orbitals\s+=\s+(-?[\d.]+)", text)
    out[name] = (
        {"energy_ev": float(energy.group(1)), "enthalpy_ev": float(enthalpy.group(1))}
        if energy and enthalpy
        else {"failed": True}
    )
    print(name, out[name], flush=True)
    for junk in work.iterdir():
        if junk.name not in ("input.fdf", "siesta.out"):
            junk.unlink() if junk.is_file() else shutil.rmtree(junk)
(RESULTS / "siesta_check.json").write_text(json.dumps(out, indent=1))
