"""Relax a water molecule with ASE's BFGS and the JSiesta calculator; compare SCF iterations with and without warm start.

Run from anywhere (needs ASE: ``pip install jsiesta[ase]``)::

    python examples/ase/relax_molecule.py [output_directory]

The output directory (default ``relax_h2o``) receives the jsiesta report of every single point (``h2o.out``), the
BFGS log and trajectory, and the SIESTA-format files of the last geometry. The relaxation is done twice, the second
time with ``warm_start=False``, to show what reusing the density matrix between steps saves.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from ase import Atoms
from ase.build import molecule
from ase.optimize import BFGS
import numpy as np

from jax_siesta.interop.ase import JSiesta

PSEUDOS = Path(__file__).resolve().parent.parent / "pseudos"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "relax_h2o")
SETTINGS = {
    "pseudo_dir": PSEUDOS,
    "basis": "DZP",
    "split_norm_h": 0.5,  # SIESTA's recommendation for hydrogen (see the user guide)
    "xc_functional": "PBE",
    "mesh_cutoff_ry": 200.0,
}


def start() -> Atoms:
    """Water from ASE's G2 set with the bonds stretched by 0.05 Ang, in a box with 3.5 Ang of vacuum."""
    atoms = molecule("H2O")
    for i in (1, 2):
        bond = atoms.positions[i] - atoms.positions[0]
        atoms.positions[i] += 0.05 * bond / np.linalg.norm(bond)
    atoms.center(vacuum=3.5)  # jsiesta is periodic: a molecule needs a box
    return atoms


def geometry(atoms: Atoms) -> tuple[float, float]:
    """Mean O-H bond length (Ang) and H-O-H angle (degrees)."""
    return float(np.mean([atoms.get_distance(0, 1), atoms.get_distance(0, 2)])), float(atoms.get_angle(1, 0, 2))


for warm in (True, False):
    atoms = start()
    tag = "warm" if warm else "cold"
    atoms.calc = JSiesta(directory=OUT / tag, label="h2o", log="h2o.out", warm_start=warm, write_files=warm, **SETTINGS)
    e0 = atoms.get_potential_energy(force_consistent=True)
    t0 = time.perf_counter()
    opt = BFGS(atoms, logfile=str(OUT / tag / "bfgs.log"), trajectory=str(OUT / tag / "h2o.traj"))
    converged = opt.run(fmax=0.02, steps=30)
    wall = time.perf_counter() - t0
    d, angle = geometry(atoms)
    # A forces request after an energy-only one at the same geometry adds a record without an SCF (forces_only).
    iterations = [s["n_iterations"] for s in atoms.calc.steps if not s.get("forces_only")]
    print(f"[{tag}] converged={converged} after {opt.nsteps} BFGS steps, {len(iterations)} single points, {wall:.1f} s")
    print(f"[{tag}] SCF iterations per single point: {iterations} (total {sum(iterations)})")
    print(f"[{tag}] E - E(start) = {atoms.get_potential_energy(force_consistent=True) - e0:.4f} eV, "
          f"max force {np.abs(atoms.get_forces()).max():.4f} eV/Ang, O-H {d:.4f} Ang, H-O-H {angle:.2f} deg")
