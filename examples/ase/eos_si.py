"""Equation of state of silicon with ASE, and a relaxation of the cell with ``FrechetCellFilter``.

Run from anywhere (needs ASE: ``pip install jsiesta[ase]``)::

    python examples/ase/eos_si.py [output_directory]

Part 1 computes the energy at seven volumes (+-6 %), fits ASE's Birch-Murnaghan form and prints the equilibrium
lattice constant and bulk modulus, with the pressure from the stress tensor at each volume next to the energy.
Part 2 starts from a compressed cell and lets BFGS relax the cell through the stress; the lattice constant it finds
should agree with the minimum of the fit. DZP basis, PBE, 100 Ry, 4x4x4 k-points: small settings for a quick run,
not converged ones.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from ase.build import bulk
from ase.eos import EquationOfState
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.units import GPa
import numpy as np

from jax_siesta.interop.ase import JSiesta

PSEUDOS = Path(__file__).resolve().parent.parent / "pseudos"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "eos_si")
SETTINGS = {"pseudo_dir": PSEUDOS, "basis": "DZP", "xc_functional": "PBE", "mesh_cutoff_ry": 100.0, "kpts": (4, 4, 4)}

t0 = time.perf_counter()
calc = JSiesta(directory=OUT, label="si", log="si.out", **SETTINGS)
a_ref = 5.43
volumes, energies = [], []
print(" a (Ang)   V (Ang^3/cell)   F (eV)        pressure from stress (GPa)")
for scale in np.linspace(0.94, 1.06, 7) ** (1.0 / 3.0):
    atoms = bulk("Si", "diamond", a=a_ref * scale)
    atoms.calc = calc
    energy = atoms.get_potential_energy(force_consistent=True)
    pressure = -np.trace(atoms.get_stress(voigt=False)) / 3.0 / GPa
    volumes.append(atoms.get_volume())
    energies.append(energy)
    print(f" {a_ref * scale:.4f}   {atoms.get_volume():8.3f}       {energy:.5f}   {pressure:8.3f}")
eos = EquationOfState(volumes, energies, eos="birchmurnaghan")
v0, e0, b0 = eos.fit()
a_eos = (4.0 * v0) ** (1.0 / 3.0)  # two atoms per primitive cell, V = a^3 / 4
print(f"Birch-Murnaghan: a0 = {a_eos:.4f} Ang, B0 = {b0 / GPa:.1f} GPa ({time.perf_counter() - t0:.1f} s)")

t1 = time.perf_counter()
atoms = bulk("Si", "diamond", a=5.30)
atoms.calc = calc
opt = BFGS(FrechetCellFilter(atoms), logfile=str(OUT / "cell_bfgs.log"))
# fmax in eV/Ang (for the cell degrees of freedom: virial / number of atoms). 0.01 is reached in a few steps; at
# fmax 0.002 BFGS cycles between two shears with energies 4e-6 eV apart at these settings, although the stress
# agrees with finite differences of the energy to 4e-6 eV/Ang^3 (see docs/user_guide/ase.rst).
converged = opt.run(fmax=0.01, steps=20)
a_relaxed = (4.0 * atoms.get_volume()) ** (1.0 / 3.0)
print(f"FrechetCellFilter + BFGS from a = 5.30: converged={converged} in {opt.nsteps} steps, a = {a_relaxed:.4f} Ang, "
      f"remaining pressure {-np.trace(atoms.get_stress(voigt=False)) / 3.0 / GPa:.3f} GPa "
      f"({time.perf_counter() - t1:.1f} s)")
print(f"difference to the fit: {a_relaxed - a_eos:+.4f} Ang")
