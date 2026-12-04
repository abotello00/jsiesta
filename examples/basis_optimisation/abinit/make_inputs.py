"""Write the ABINIT inputs of the plane-wave references: equation of state and bands of Si and SiC.

Usage: python make_inputs.py   (writes si.abi and sic.abi next to this file)

Datasets 1 to 9 are ground states at nine lattice constants (the equation of state), dataset 10 is the ground state
at the lattice constant of the band comparison and dataset 11 its bands along L-Gamma-X-W-K-Gamma. The
pseudopotentials are the PSML files of examples/pseudos, read through libpsml, so both codes use the same files.
"""

from pathlib import Path

ANG = 1.0 / 0.529177210903
SYSTEMS = {
    # name: (species, znucl, lattice constant of the bands in Ang)
    "si": (("Si", "Si"), (14,), 5.47),
    "sic": (("Si", "C"), (14, 6), 4.36),
}
SCALES = (0.94, 0.955, 0.97, 0.985, 1.0, 1.015, 1.03, 1.045, 1.06)
ECUT_HA = 60.0

for name, (species, znucl, a_ang) in SYSTEMS.items():
    labels = list(dict.fromkeys(species))
    lines = [
        f"# {name}: plane-wave reference for the basis optimisation examples of jsiesta",
        f"ndtset {len(SCALES) + 2}",
        f"ecut {ECUT_HA}",
        "ecutsm 0.5",
        "nstep 200",
        "occopt 1",
        "nband 12",
        "ixc -101130  # PBE",
        'pseudos "' + ", ".join(f"{lbl}.psml" for lbl in labels) + '"',
        'pp_dirpath "./pseudos/"',
        f'outdata_prefix "{name}_out/o"',
        f'tmpdata_prefix "{name}_tmp/t"',
        f'indata_prefix "{name}_in/i"',
        "kptopt 1",
        "ngkpt 8 8 8",
        "nshiftk 4",
        "shiftk 0.5 0.5 0.5  0.5 0.0 0.0  0.0 0.5 0.0  0.0 0.0 0.5",
        "tolvrs 1.0d-12",
        "enunit 1",
        "natom 2",
        f"ntypat {len(labels)}",
        "typat " + " ".join(str(labels.index(s) + 1) for s in species),
        "znucl " + " ".join(str(z) for z in znucl),
        "xred 0.0 0.0 0.0  0.25 0.25 0.25",
        "rprim 0.0 0.5 0.5  0.5 0.0 0.5  0.5 0.5 0.0",
    ]
    for i, scale in enumerate(SCALES, start=1):
        lines.append(f"acell{i} 3*{a_ang * scale * ANG:.10f}")
    scf, bands = len(SCALES) + 1, len(SCALES) + 2
    lines += [
        f"acell{scf} 3*{a_ang * ANG:.10f}",
        f"prtden{scf} 1",
        f"acell{bands} 3*{a_ang * ANG:.10f}",
        f"iscf{bands} -2",
        f"getden{bands} -1",
        f"kptopt{bands} -5",
        f"ndivsm{bands} 12",
        f"kptbounds{bands} 0.5 0.5 0.5  0.0 0.0 0.0  0.5 0.0 0.5  0.5 0.25 0.75  0.375 0.375 0.75  0.0 0.0 0.0",
        f"tolwfr{bands} 1.0d-12",
        f"tolvrs{bands} 0.0",
    ]
    Path(__file__).with_name(f"{name}.abi").write_text("\n".join(lines) + "\n")
    print("wrote", name + ".abi")
