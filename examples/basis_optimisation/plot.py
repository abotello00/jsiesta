"""Figures and table of the production example from the files in results/ and reference/.

Usage: python plot.py      (writes figures/*.png and prints the table of the README)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, PRESSURES_GPA, RESULTS, SYSTEMS
from jax_siesta.app import fit_equation_of_state

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
STYLE = {"default DZP": ("C0", "-"), "default TZ2P": ("C2", "-"), "optimised DZP, 0.05 GPa": ("C3", "-"), "optimised DZP, 0.2 GPa": ("C1", "-")}

for system in SYSTEMS:
    ref = json.loads((HERE / "reference" / f"{system}.json").read_text())
    res = json.loads((RESULTS / f"{system}_assessment.json").read_text())
    ref_eos = fit_equation_of_state(ref["eos"]["volume_ang3"], ref["eos"]["energy_ev"])
    ref_bands = np.array(ref["bands"]["energies_ev"])
    n_occ = 4
    ref_bands = ref_bands - ref_bands[:, :n_occ].max()
    fermi = 0.5 * ref_bands[:, n_occ].min()
    a0_ref = (4.0 * ref_eos.v0_ang3) ** (1.0 / 3.0)

    # optimisation histories
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for pressure in PRESSURES_GPA:
        opt = json.loads((RESULTS / f"{system}_p{pressure:g}.json").read_text())
        best = np.minimum.accumulate([h["enthalpy_ev"] for h in opt["history"]])
        ax.semilogy(np.arange(1, best.size + 1), best - best[-1] + 1e-4, label=f"{pressure:g} GPa, {opt['n_evaluations']} evaluations")
    ax.axhline(5e-3, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("evaluation")
    ax.set_ylabel("best enthalpy above the final value (eV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"{system}_history.png", dpi=130)
    plt.close(fig)

    # equation of state: energies relative to each minimum
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    v = np.linspace(min(ref["eos"]["volume_ang3"]), max(ref["eos"]["volume_ang3"]), 200)
    ax.plot(v, ref_eos.energy_ev(v) - ref_eos.e0_ev, "k--", lw=1.5, label=f"ABINIT, a0 = {a0_ref:.3f} Å")
    for name, data in res["bases"].items():
        eos = fit_equation_of_state(data["eos"]["volume_ang3"], data["eos"]["energy_ev"])
        color, ls = STYLE[name]
        ax.plot(eos.volumes_ang3, eos.energies_ev - eos.e0_ev, "o", color=color, ms=3)
        ax.plot(v, eos.energy_ev(v) - eos.e0_ev, ls, color=color, lw=1, label=f"{name}, a0 = {data['eos']['a0_ang']:.3f} Å")
    ax.set_xlabel("volume per cell (Å$^3$)")
    ax.set_ylabel("E − E$_0$ (eV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"{system}_eos.png", dpi=130)
    plt.close(fig)

    # bands on top of the reference
    names = list(res["bases"])
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 4.6), sharey=True)
    x = np.arange(ref_bands.shape[0])
    for ax, name in zip(axes, names):
        bands = np.array(res["bases"][name]["bands"]["energies_ev"])
        ax.plot(x, ref_bands - fermi, color="k", lw=1.6)
        ax.plot(x, bands - fermi, color="C3", lw=0.9, ls="--")
        ax.plot([], [], color="k", lw=1.6, label="ABINIT")
        ax.plot([], [], color="C3", lw=0.9, ls="--", label="jsiesta")
        for t in ref["bands"]["tick_index"]:
            ax.axvline(t, color="0.7", lw=0.6)
        ax.axhspan(-5.0, 5.0, color="0.92", zorder=0)
        ax.set_xticks(ref["bands"]["tick_index"], ref["bands"]["tick_labels"])
        ax.set_xlim(0, x[-1])
        ax.set_ylim(-13.5, 9.0)
        ax.set_title(f"{name}\nrms {1000 * res['bases'][name]['bands']['rms_ev']:.0f} meV", fontsize=9)
    axes[0].set_ylabel("E − E$_F$ (eV)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / f"{system}_bands.png", dpi=130)
    plt.close(fig)

    print(f"\n{system}: ABINIT a0 {a0_ref:.4f} Ang, B0 {ref_eos.b0_gpa:.1f} GPa, B' {ref_eos.bp:.2f}, gap on the path {ref_bands[:, n_occ].min():.3f} eV")
    print("| basis | orbitals | orbital volume (Bohr^3) | a0 (Ang) | B0 (GPa) | B' | E0 - E0(TZ2P) (meV/atom) | band rms (meV) | band max (meV) | gap (eV) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    e_ref = res["bases"]["default TZ2P"]["eos"]["e0_ev"]
    for name, d in res["bases"].items():
        e, b = d["eos"], d["bands"]
        print(f"| {name} | {d['n_orbitals']} | {d['orbital_volume_bohr3']:.0f} | {e['a0_ang']:.4f} | {e['b0_gpa']:.1f} | {e['bp']:.2f} |"
              f" {500 * (e['e0_ev'] - e_ref):.1f} | {1000 * b['rms_ev']:.0f} | {1000 * b['max_ev']:.0f} | {b['gap_ev']:.3f} |")  # fmt: skip
