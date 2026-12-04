"""Collect the ABINIT results into the reference files used by the assessment (reference/si.json, sic.json).

Usage: python collect.py   (after the job of snellius_abinit.sbatch, in this directory)

Reads the total energies of the equation-of-state datasets from the main output and the band energies of the last
dataset from its _EIG file (written in eV because of enunit 1).
"""

import json
import re
from pathlib import Path

import numpy as np

from make_inputs import ECUT_HA, SCALES, SYSTEMS

HA_EV = 27.211386245988
HERE = Path(__file__).resolve().parent
LABELS = ("L", "Γ", "X", "W", "K", "Γ")
BOUNDS = np.array([[0.5, 0.5, 0.5], [0, 0, 0], [0.5, 0, 0.5], [0.5, 0.25, 0.75], [0.375, 0.375, 0.75], [0, 0, 0]])

for name, (species, _, a_ang) in SYSTEMS.items():
    out = (HERE / f"{name}.abo").read_text()
    etotal = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^\s+etotal(\d+)\s+(\S+)", out, re.M)}
    energies = [etotal[i + 1] * HA_EV for i in range(len(SCALES))]
    a_list = [a_ang * s for s in SCALES]
    eig = (HERE / f"{name}_out" / f"o_DS{len(SCALES) + 2}_EIG").read_text()
    assert "eV" in eig.splitlines()[0], "expected eigenvalues in eV (enunit 1)"
    kpts, bands = [], []
    for block in re.split(r"\n\s*kpt#", eig)[1:]:
        head, _, rest = block.partition("\n")
        kpts.append([float(x) for x in re.search(r"kpt=\s*(\S+)\s+(\S+)\s+(\S+)", head).groups()])
        bands.append([float(x) for x in rest.split()])
    kpts, bands = np.array(kpts), np.array(bands)
    ticks = []
    for bound in BOUNDS:
        first = ticks[-1] + 1 if ticks else 0
        ticks.append(first + int(np.argmax(np.linalg.norm(kpts[first:] - bound, axis=1) < 2e-4)))
    # the file gives the k-points with four decimals: rebuild them exactly from the end points of each segment
    exact = [BOUNDS[0]]
    for (i0, i1), (k0, k1) in zip(zip(ticks[:-1], ticks[1:]), zip(BOUNDS[:-1], BOUNDS[1:])):
        exact.extend(k0 + (k1 - k0) * j / (i1 - i0) for j in range(1, i1 - i0 + 1))
    exact = np.array(exact)
    assert exact.shape == kpts.shape and np.abs(exact - kpts).max() < 1e-4, np.abs(exact - kpts).max()
    kpts = exact
    data = {
        "system": name,
        "code": "ABINIT 10.x built with libpsml, PBE (ixc -101130), same PSML files as jsiesta",
        "ecut_ha": ECUT_HA,
        "k_grid": [8, 8, 8],
        "species": list(species),
        "eos": {"a_ang": a_list, "volume_ang3": [a**3 / 4.0 for a in a_list], "energy_ev": energies},
        "bands": {
            "a_ang": a_ang,
            "kpoints_frac": kpts.tolist(),
            "energies_ev": bands.tolist(),
            "tick_index": ticks,
            "tick_labels": list(LABELS),
        },
    }
    (HERE.parent / "reference").mkdir(exist_ok=True)
    (HERE.parent / "reference" / f"{name}.json").write_text(json.dumps(data, indent=1))
    print(name, "eos points", len(energies), "band k-points", kpts.shape[0], "bands", bands.shape[1], "ticks", ticks)
