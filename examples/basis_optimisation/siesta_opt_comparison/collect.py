"""Table and figure of the timing comparison between siesta-opt with SIESTA and the jsiesta routes.

Usage: python collect.py      (writes results/summary.json and figures/enthalpy_against_time.png)
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LABELS = {
    "siesta_opt": "siesta-opt + SIESTA, BOBYQA",
    "jsiesta_matched": "jsiesta, BOBYQA, same space",
    "jsiesta_smooth": "jsiesta, BOBYQA, continuous generator",
    "jsiesta_lbfgs": "jsiesta, L-BFGS with gradient",
}

runs: dict[str, dict] = {}
records = [json.loads(line) for line in (HERE / "siesta_opt" / "timing.jsonl").read_text().splitlines()]
log = (HERE / "siesta_opt" / "run.log").read_text()
wall = float(re.search(r"wall time ([\d.]+) s", log).group(1))
in_siesta = float(np.sum([r["wall_time_s"] for r in records]))
# the clock of each evaluation is the time spent in SIESTA so far plus the share of the remaining time of the driver
scale = wall / in_siesta
runs["siesta_opt"] = {
    "ndim": 12, "wall_s": wall, "in_code_s": in_siesta,
    "h": [r["enthalpy_ev"] if r["success"] else np.inf for r in records],
    "t": list(scale * np.cumsum([r["wall_time_s"] for r in records])),
    "scf_steps": float(np.mean([r["scf_steps"] for r in records if r["scf_steps"]])),
}  # fmt: skip
for route in ("matched", "smooth", "lbfgs"):
    path = RESULTS / f"jsiesta_{route}.json"
    if path.exists():
        d = json.loads(path.read_text())
        runs[f"jsiesta_{route}"] = {
            "ndim": d["ndim"], "wall_s": d["wall_s"], "h": [h["enthalpy_ev"] for h in d["history"]],
            "t": [h["t_s"] for h in d["history"]], "message": d["message"],
        }  # fmt: skip

check = (
    json.loads((RESULTS / "siesta_check.json").read_text())
    if (RESULTS / "siesta_check.json").exists()
    else {}
)
summary = {}
fig, ax = plt.subplots(figsize=(7.0, 4.2))
print(
    f"{'route':40s} {'n':>3s} {'evals':>5s} {'wall s':>7s} {'s/eval':>6s} {'start':>11s} {'final':>11s} {'to 5 meV':>14s} {'to 1 meV':>14s} {'in SIESTA':>11s}"
)
for name, r in runs.items():
    h, t = np.array(r["h"], dtype=float), np.array(r["t"], dtype=float)
    best = np.minimum.accumulate(h)
    row = {"ndim": r["ndim"], "n_evaluations": len(h), "wall_s": r["wall_s"], "s_per_evaluation": r["wall_s"] / len(h),
           "start_ev": float(h[0]), "final_ev": float(best[-1])}  # fmt: skip
    for tol in (5, 1):
        i = int(np.argmax(best - best[-1] <= tol * 1e-3))
        row[f"within_{tol}_mev"] = {"evaluations": i + 1, "wall_s": float(t[i])}
    row["enthalpy_in_siesta_ev"] = check.get(name, {}).get("enthalpy_ev")
    summary[name] = row
    w5, w1 = row["within_5_mev"], row["within_1_mev"]
    in_siesta_txt = "" if row["enthalpy_in_siesta_ev"] is None else f"{row['enthalpy_in_siesta_ev']:11.4f}"
    print(f"{LABELS[name]:40s} {row['ndim']:3d} {len(h):5d} {r['wall_s']:7.0f} {row['s_per_evaluation']:6.2f} {h[0]:11.4f} {best[-1]:11.4f}"
          f" {w5['evaluations']:5d} {w5['wall_s']:6.0f} s {w1['evaluations']:5d} {w1['wall_s']:6.0f} s {in_siesta_txt}")  # fmt: skip
    ax.step(t, np.maximum(best - best[-1], 1e-5) * 1e3, where="post", label=LABELS[name])
ax.set_yscale("log")
ax.set_xlabel("wall time (s)")
ax.set_ylabel("best basis enthalpy above the final one (meV)")
ax.axhline(5.0, color="0.6", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Si DZP at 0.05 GPa: each route against its own final enthalpy", fontsize=9)
fig.tight_layout()
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "enthalpy_against_time.png", dpi=150)
if check:
    summary["siesta_check"] = check
(RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
