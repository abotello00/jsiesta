"""Figures of a finished cycle of ``run_cycle.sh``: needs only numpy, h5py and matplotlib.

    python plot_cycle.py WORKDIR LABEL OUTPUT_DIR

Writes ``dmft_iterations.png`` (impurity occupation and quasiparticle weight at every DMFT iteration, read from the
logs), ``charge_cycle.png`` (changes between charge cycles, from ``csc_history.dat``) and ``self_energy.png``
(imaginary part of the self-energy on the Matsubara axis, one-shot and charge self-consistent).
"""

import re
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

work, label, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "lines.linewidth": 2.0, "lines.markersize": 4.5,
})


def read_complex(dataset):
    values = np.asarray(dataset)
    return values[..., 0] + 1j * values[..., 1] if dataset.attrs.get("__complex__") is not None else values


# DMFT iterations, in the order of the log files
pattern = re.compile(r"dmft: iteration (\d+): .*impurity occupation ([\d.]+) .*Z = ([\d.]+)")
rows, first_of_charge_cycle = [], None
for log in sorted(work.glob("dmft_*.log")):
    for match in pattern.finditer(log.read_text()):
        if log.name != "dmft_000.log" and first_of_charge_cycle is None:
            first_of_charge_cycle = int(match.group(1))
        rows.append([float(x) for x in match.groups()])
rows = np.array(rows)
fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.2), sharex=True)
for ax, column, title, target in (
    (axes[0], 1, "Electrons on the impurity (target 1)", 1.0),
    (axes[1], 2, "Quasiparticle weight Z", None),
):
    if target is not None:
        ax.axhline(target, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.plot(rows[:, 0], rows[:, column], "-o", color=BLUE)
    ax.set_title(title)
    if first_of_charge_cycle is not None:
        ax.axvline(first_of_charge_cycle - 0.5, color=MUTED, lw=0.8)
if first_of_charge_cycle is not None:
    axes[0].annotate("fixed Kohn-Sham bands", (first_of_charge_cycle - 0.8, 0.5), ha="right", color=MUTED)
    axes[0].annotate("charge cycles", (first_of_charge_cycle - 0.2, 0.5), ha="left", color=MUTED)
axes[1].set_xlabel("DMFT iteration")
fig.tight_layout()
fig.savefig(out / "dmft_iterations.png")

# Charge cycles
history = np.loadtxt(work / "csc_history.dat")
cycles = history[1:, 0]
fig, axes = plt.subplots(3, 1, figsize=(5.6, 5.6), sharex=True)
axes[0].semilogy(cycles, history[1:, 4], "-o", color=BLUE)
axes[0].set_title("Largest change of the density-matrix correction")
axes[1].semilogy(cycles, history[1:, 5] * 1000.0, "-o", color=BLUE)
axes[1].set_title("Largest change of the model Hamiltonian (meV)")
axes[2].plot(history[:, 0], history[:, 3], "-o", color=BLUE)
axes[2].set_title("Width of the model bands (eV)")
axes[2].ticklabel_format(useOffset=False)
axes[2].set_xlabel("charge cycle (0: Kohn-Sham)")
axes[2].set_xticks(history[:, 0])
fig.tight_layout()
fig.savefig(out / "charge_cycle.png")

# Self-energy on the Matsubara axis
last = sorted(work.glob(f"{label}.dmft_out_*.h5"))[-1]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for path, name, colour, marker in (
    (work / f"{label}.dmft_oneshot.h5", "one-shot", BLUE, "o"), (last, "charge self-consistent", ORANGE, "s"),
):
    with h5py.File(path, "r") as f:
        sigma, beta = read_complex(f["sigma_iw"]), float(np.asarray(f["beta"]))
    omega = (2 * np.arange(sigma.shape[0]) + 1) * np.pi / beta
    keep = omega < 6.0
    mean = np.einsum("wii->w", sigma).imag / sigma.shape[1]
    ax.plot(omega[keep], mean[keep], marker=marker, color=colour, label=name, lw=1.2, markersize=3.5,
            markeredgecolor="white", markeredgewidth=0.4)
ax.set_xlabel("Matsubara frequency (eV)")
ax.set_title("Im Σ(iω), mean over the three orbitals (eV)")
ax.legend(frameon=False, labelcolor=INK)
fig.tight_layout()
fig.savefig(out / "self_energy.png")
