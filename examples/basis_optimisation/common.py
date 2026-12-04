"""Systems and settings shared by the production scripts of the basis optimisation example."""

from pathlib import Path

import numpy as np

import jax_siesta as js
from jax_siesta.core.types import SCFConfig

HERE = Path(__file__).resolve().parent
PSEUDOS = HERE.parent / "pseudos"
RESULTS = HERE / "results"
SYSTEMS = {"si": (("Si", "Si"), 5.47), "sic": (("Si", "C"), 4.36)}  # species, lattice constant in Ang
PRESSURES_GPA = (0.05, 0.2)

# training: three volumes, 4x4x4 shifted k-points, 150 Ry; the gradient needs nspin = 1 and no symmetry
TRAIN_SCALES = (0.96, 1.0, 1.04)
TRAIN_K = (4, 4, 4)
TRAIN_SCF = SCFConfig(
    nspin=1, xc_functional="PBE", mesh_cutoff_ry=150.0, d_tol=1e-7, h_tol_ha=1e-7, max_scf_iterations=200,
    use_symmetry=False,
)  # fmt: skip
ENTHALPY_TOL_EV = 5e-3  # per cell

# assessment: 8x8x8 k-points with symmetry, 300 Ry
ASSESS_K = (8, 8, 8)
ASSESS_SCF = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=300.0, use_symmetry=True)
ASSESS_SCALES = (0.94, 0.955, 0.97, 0.985, 1.0, 1.015, 1.03, 1.045, 1.06)


def crystal(system: str, scale: float = 1.0):
    """Diamond or zincblende structure of the system with the lattice constant multiplied by ``scale``."""
    species, a_ang = SYSTEMS[system]
    cell = scale * a_ang * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    return js.make_structure(cell, list(species), [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)


def psml_files(system: str) -> dict:
    return {label: PSEUDOS / f"{label}.psml" for label in dict.fromkeys(SYSTEMS[system][0])}
