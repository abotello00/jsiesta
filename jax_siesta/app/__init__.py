r"""User interface: SIESTA-style runs from ``.fdf`` files and a compact Python API.

Theory:
    The physics modules of jsiesta are separate stages (species, integrals, grid, SCF, observables) that a
    developer composes by hand. This package composes them for the common case, a single-point calculation, in
    the two forms users know: an input file given to a command, as with SIESTA, and a few Python objects for
    scripts and notebooks.

Algorithm:
    ``Calculation`` (inputs) -> ``run()`` -> ``Results`` (outputs in eV and Angstrom). ``jax_siesta.app.cli`` is
    the ``jsiesta`` command; ``report`` formats the log; ``outputs`` writes SIESTA-format files; ``basis`` finds
    pseudopotentials and builds basis sets.

Invariants:
    - Nothing here adds physics: every number comes from the stage modules, which remain usable directly.
    - Input that is not understood is reported, never ignored silently.
    - Options jsiesta does not implement are errors unless ignored explicitly; other input problems warn.

SIESTA Mapping:
    ``siesta.F`` (program flow), ``siesta_init``, ``siesta_analysis`` and the output routines.
"""

from jax_siesta.app.errors import (
    InputError,
    InstallationError,
    JSiestaError,
    JSiestaWarning,
    NumericalBreakdownError,
    SCFConvergenceError,
    UnsupportedFeatureError,
)
from jax_siesta.app.defaults import USER_DEFAULTS
from jax_siesta.app.assessment import (
    BandComparison,
    EquationOfState,
    band_energies_on,
    birch_murnaghan,
    compare_bands,
    equation_of_state,
    fit_equation_of_state,
)
from jax_siesta.app.basis import (
    atomic_xc_name,
    build_species,
    describe_species,
    find_pseudopotential,
    parse_pao_basis_block,
)
from jax_siesta.app.calculation import (
    BandStructure,
    Calculation,
    CheckReport,
    ForcesNotComputedError,
    Results,
    estimate_memory_bytes,
    make_structure,
)
from jax_siesta.app.outputs import band_lines_path, write_bands, write_eigenvalues, write_forces, write_outputs

__all__ = [
    "USER_DEFAULTS",
    "BandComparison",
    "BandStructure",
    "Calculation",
    "CheckReport",
    "EquationOfState",
    "InputError",
    "InstallationError",
    "JSiestaError",
    "JSiestaWarning",
    "NumericalBreakdownError",
    "Results",
    "ForcesNotComputedError",
    "SCFConvergenceError",
    "UnsupportedFeatureError",
    "atomic_xc_name",
    "band_energies_on",
    "band_lines_path",
    "birch_murnaghan",
    "build_species",
    "compare_bands",
    "describe_species",
    "equation_of_state",
    "estimate_memory_bytes",
    "find_pseudopotential",
    "fit_equation_of_state",
    "make_structure",
    "parse_pao_basis_block",
    "write_bands",
    "write_eigenvalues",
    "write_forces",
    "write_outputs",
]
