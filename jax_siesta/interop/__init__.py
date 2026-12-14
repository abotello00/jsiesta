r"""Interfaces to other Python packages of atomistic simulation (ASE).

Theory:
    jsiesta computes static single points: energy, forces and stress for one geometry. Relaxations, equations of
    state, nudged elastic bands and vibrational analyses are sequences of single points driven by an outside
    algorithm. The Atomic Simulation Environment (ASE) provides those drivers for any code that implements its
    calculator protocol, so jsiesta implements the protocol instead of the drivers.

Algorithm:
    ``jax_siesta.interop.ase`` holds the calculator ``JSiesta`` and the conversions between ``ase.Atoms`` and
    ``jax_siesta.core.types.Structure``. This package does not import ASE itself: ``import jax_siesta`` and
    ``import jax_siesta.interop`` work without ASE installed; only ``jax_siesta.interop.ase`` needs it.

Invariants:
    - Nothing here adds physics; every number comes from ``Calculation.run``.
    - Importing ``jax_siesta`` never imports ``ase``.

SIESTA Mapping:
    SIESTA's own geometry drivers (``MD.TypeOfRun CG / Broyden / FIRE``, ``MD.VariableCell``) are replaced by
    ASE's optimisers; jsiesta keeps the single point (``siesta_forces``).
"""

__all__: list[str] = []
