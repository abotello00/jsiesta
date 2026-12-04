"""Assess the default and the optimised bases of one system: equation of state and bands against plane waves.

Usage: python assess.py SYSTEM      (after optimise.py for both pressures and abinit/collect.py)

Writes results/SYSTEM_assessment.json. The bands are computed on the k-points of the ABINIT reference.
"""

import json
import pickle
import sys
import time

import numpy as np

import jax_siesta as js
from common import ASSESS_K, ASSESS_SCALES, ASSESS_SCF, HERE, PRESSURES_GPA, PSEUDOS, RESULTS, crystal
from jax_siesta.app import band_energies_on, compare_bands, equation_of_state

system = sys.argv[1]
reference = json.loads((HERE / "reference" / f"{system}.json").read_text())
kpoints = np.array(reference["bands"]["kpoints_frac"])
ref_bands = np.array(reference["bands"]["energies_ev"])
structure = crystal(system)

bases = {}
for name in ("DZP", "TZ2P"):
    bases[f"default {name}"] = js.Calculation.from_structure(structure, PSEUDOS, basis=name, xc_functional="PBE").species
for pressure in PRESSURES_GPA:
    with open(RESULTS / f"{system}_p{pressure:g}.pkl", "rb") as fh:
        bases[f"optimised DZP, {pressure:g} GPa"] = pickle.load(fh)

out = {"system": system, "k_grid": list(ASSESS_K), "mesh_cutoff_ry": ASSESS_SCF.mesh_cutoff_ry, "bases": {}}
for name, species in bases.items():
    t0 = time.perf_counter()
    eos = equation_of_state(structure, species, ASSESS_SCF, ASSESS_K, ASSESS_SCALES)
    energies, n_electrons = band_energies_on(structure, species, ASSESS_SCF, ASSESS_K, kpoints)
    cmp = compare_bands(energies, ref_bands, n_electrons, window_ev=5.0)
    out["bases"][name] = {
        "n_orbitals": int(energies.shape[1]),
        "orbital_volume_bohr3": float(sum(4.0 * np.pi / 3.0 * float(rc) ** 3 for i in structure.species_indices
                                          for rc in np.asarray(species[structure.species_labels[i]].pao_rcut))),
        "eos": {"volume_ang3": eos.volumes_ang3.tolist(), "energy_ev": eos.energies_ev.tolist(), "e0_ev": eos.e0_ev,
                "v0_ang3": eos.v0_ang3, "a0_ang": (4.0 * eos.v0_ang3) ** (1.0 / 3.0), "b0_gpa": eos.b0_gpa, "bp": eos.bp,
                "residual_mev": eos.residual_mev},
        "bands": {"rms_ev": cmp.rms_ev, "max_ev": cmp.max_ev, "n_values": cmp.n_values, "gap_ev": cmp.gap_ev,
                  "energies_ev": cmp.energies_ev.tolist()},
    }  # fmt: skip
    b = out["bases"][name]
    print(f"{name:26s} a0 {b['eos']['a0_ang']:.4f} Ang  B0 {eos.b0_gpa:6.1f} GPa  B' {eos.bp:.2f}  band rms {1000 * cmp.rms_ev:6.1f} meV"
          f"  max {1000 * cmp.max_ev:6.1f} meV  gap {cmp.gap_ev:.3f} eV  ({time.perf_counter() - t0:.0f} s)", flush=True)  # fmt: skip
(RESULTS / f"{system}_assessment.json").write_text(json.dumps(out, indent=1))
