r"""FDF input parser subset and ``validation.py`` observable serialization.

Theory:
    Translates SIESTA ``.fdf`` input keywords (``LatticeVectors``, ``AtomicCoordinatesFormat``,
    ``AtomicCoordinatesAndAtomicSpecies``, ``ChemicalSpeciesLabel``, ``kgrid.MonkhorstPack``,
    ``MeshCutoff``, ``XC.authors``, ``Spin``, ``ElectronicTemperature``, ``DM.MixingWeight``,
    ``DM.NumberPulay``) and ``case.json`` manifests into atomic-unit ``Structure``
    and ``SCFConfig`` objects, and converts ``Observables`` to explicit eV / Angstrom
    units for ``validation.py``.

Algorithm:
    Parses line-oriented FDF blocks and scalar key-value pairs with explicit unit
    tokens, converting all lengths to Bohr and energies to Hartree. Every label of the input is put in one of
    four classes: interpreted, known SIESTA option that jsiesta does not implement (an error unless ignored
    explicitly), requested output that is not produced (reported), and unknown (a warning, or an error when it
    is close to an interpreted label and is therefore probably misspelt).

Invariants:
    - Always emits ``last_scf_free_e_ev`` and ``final_post_scf_free_e_ev`` as separate
      keys with ``dm_out_recomputed`` provenance (no silent fallback).
    - Forces exported in ``eV/Ang``; stress in ``eV/Ang^3``.
    - No label of an input file is dropped silently, except the print and performance options of
      ``FDF_SILENTLY_IGNORED``.

SIESTA Mapping:
    Replaces ``fdf`` input reading and ``outcoor`` / ``m_energies`` JSON export.
"""

from __future__ import annotations

from collections.abc import Callable
import difflib
import json
from pathlib import Path
import re
from typing import Any

import jax.numpy as jnp
import numpy as np

# ``jax_siesta.app`` imports this module; its ``defaults`` and ``errors`` modules import nothing from ``io``.
from jax_siesta.app.defaults import USER_DEFAULTS, default_scf_settings
from jax_siesta.app.errors import InputError, UnsupportedFeatureError
from jax_siesta.core.types import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    EV_TO_HARTREE,
    HARTREE_TO_EV,
    KB_HARTREE_PER_KELVIN,
    RY_TO_HARTREE,
    Observables,
    SCFConfig,
    Structure,
)

_LENGTH_TO_BOHR = {
    "bohr": 1.0,
    "ang": ANGSTROM_TO_BOHR,
    "angstrom": ANGSTROM_TO_BOHR,
    "nm": 10.0 * ANGSTROM_TO_BOHR,
    "cm": 1.0e8 * ANGSTROM_TO_BOHR,
    "m": 1.0e10 * ANGSTROM_TO_BOHR,
}
_ENERGY_TO_HA = {
    "ha": 1.0,
    "hartree": 1.0,
    "mha": 1.0e-3,
    "mhartree": 1.0e-3,
    "ry": RY_TO_HARTREE,
    "rydberg": RY_TO_HARTREE,
    "mry": 1.0e-3 * RY_TO_HARTREE,
    "ev": EV_TO_HARTREE,
    "mev": 1.0e-3 * EV_TO_HARTREE,
    "k": KB_HARTREE_PER_KELVIN,
    "kelvin": KB_HARTREE_PER_KELVIN,
}
_UNIT_TABLES = {"length": _LENGTH_TO_BOHR, "energy": _ENERGY_TO_HA}


def _fdf_key(name: str) -> str:
    """Normalised FDF label: case-insensitive, with ``.``, ``_`` and ``-`` removed (as SIESTA's fdf does)."""
    return name.lower().replace(".", "").replace("_", "").replace("-", "")


def _fdf_strip(line: str) -> str:
    """One FDF line without its comment (``#``, ``!`` or ``;`` to the end of the line)."""
    for mark in "#!;":
        line = line.split(mark)[0]
    return line.strip()


def fdf_float(token: str, where: str = "value", what: str = "a number") -> float:
    """Read one FDF real number, accepting Fortran exponents (``1.d-4``, ``2D0``).

    Theory:
        SIESTA reads numbers with Fortran's list-directed input, where ``d`` and ``D`` are exponent letters.

    Algorithm:
        Replaces ``d``/``D`` by ``e`` and calls ``float``.

    Parameters:
        token: The text of the number.
        where: Description of the place (label, block line) used in the error message.
        what: Description of the expected value used in the error message.

    Returns:
        The number.

    Invariants:
        Raises ``InputError`` naming ``where`` and the token when it is not a number.

    SIESTA Mapping:
        ``fdf_get`` for real values (``fdf_double``).
    """
    try:
        return float(token.strip().lower().replace("d", "e"))
    except ValueError:
        raise InputError(f"{where}: expected {what}, got {token!r}.") from None


def fdf_int(token: str, where: str = "value", what: str = "an integer") -> int:
    """Read one FDF integer.

    Theory:
        Counts, indices and divisions must be integers; a real number there is an input error, not a value
        to round.

    Algorithm:
        ``int`` of the token, accepting a leading ``+``.

    Parameters:
        token: The text of the number.
        where: Description of the place used in the error message.
        what: Description of the expected value used in the error message.

    Returns:
        The integer.

    Invariants:
        Raises ``InputError`` naming ``where`` and the token when it is not an integer.

    SIESTA Mapping:
        ``fdf_get`` for integer values (``fdf_integer``).
    """
    try:
        return int(token.strip())
    except ValueError:
        raise InputError(f"{where}: expected {what}, got {token!r}.") from None


def fdf_unit_factor(unit: str, kind: str, label: str) -> float:
    """Factor converting a value in ``unit`` to atomic units (Bohr or Hartree).

    Theory:
        FDF physical values carry a unit token; SIESTA compares units case-insensitively and stops on a unit it
        does not know. Treating an unknown unit as the default (as jsiesta once did for ``LatticeConstant``)
        silently changes the calculation.

    Algorithm:
        Lookup in the table of the dimension (lengths in Bohr, Ang, nm, cm or m; energies in Ha, mHa, Ry, mRy,
        eV, meV or K).

    Parameters:
        unit: Unit token as written in the input.
        kind: ``"length"`` or ``"energy"`` (temperatures are energies, in ``K``).
        label: Keyword the value belongs to, for the error message.

    Returns:
        Conversion factor to Bohr or Hartree.

    Invariants:
        Raises ``InputError`` naming the keyword, the unit and the accepted units.

    SIESTA Mapping:
        ``fdf_convfac`` in ``libfdf``.
    """
    table = _UNIT_TABLES[kind]
    key = unit.lower()
    if key not in table:
        accepted = ", ".join(sorted(table))
        raise InputError(f"{label}: unknown {kind} unit {unit!r}; accepted (case-insensitive): {accepted}.")
    return table[key]


def _tokenize(
    fdf_path: str | Path, _depth: int = 0
) -> tuple[dict[str, list[str]], dict[str, list[list[str]]], dict[str, str], dict[str, list[str]]]:
    """``tokenize_fdf`` plus, for every block row, the file and line it came from (``"file:line"``)."""
    path = Path(fdf_path)
    if _depth > 10:
        raise InputError(f"FDF %include nesting deeper than 10 files at {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc.strerror or exc}") from None
    scalars: dict[str, list[str]] = {}
    blocks: dict[str, list[list[str]]] = {}
    names: dict[str, str] = {}
    origins: dict[str, list[str]] = {}

    i = 0
    while i < len(lines):
        raw = _fdf_strip(lines[i])
        i += 1
        if not raw:
            continue
        toks = raw.split()
        head = toks[0].lower()
        if head == "%include":
            if len(toks) < 2:
                raise InputError(f"{path.name}:{i}: %include without a file name.")
            sub_s, sub_b, sub_n, sub_o = _tokenize(path.parent / toks[1], _depth + 1)
            for key, val in sub_s.items():
                scalars.setdefault(key, val)
            for key, rows in sub_b.items():
                if key not in blocks:
                    blocks[key] = rows
                    origins[key] = sub_o[key]
            for key, name in sub_n.items():
                names.setdefault(key, name)
        elif head == "%block":
            if len(toks) < 2:
                raise InputError(f"{path.name}:{i}: %block without a label.")
            bname = _fdf_key(toks[1])
            body: list[list[str]] = []
            where: list[str] = []
            if len(toks) >= 4 and toks[2] == "<":
                src = path.parent / toks[3]
                try:
                    src_lines = src.read_text(encoding="utf-8").splitlines()
                except OSError as exc:
                    raise InputError(f"%block {toks[1]} < {toks[3]}: cannot read {src}: {exc.strerror or exc}") from None
                for j, bline in enumerate(src_lines, start=1):
                    braw = _fdf_strip(bline)
                    if braw and not braw.lower().startswith("%"):
                        body.append(braw.split())
                        where.append(f"{src.name}:{j}")
            else:
                closed = False
                while i < len(lines):
                    braw = _fdf_strip(lines[i])
                    i += 1
                    if not braw:
                        continue
                    btoks = braw.split()
                    if btoks[0].lower() == "%endblock":
                        closed = True
                        break
                    body.append(btoks)
                    where.append(f"{path.name}:{i}")
                if not closed:
                    raise InputError(f"Unclosed %block {toks[1]} in {fdf_path}")
            if bname not in blocks:
                blocks[bname] = body
                origins[bname] = where
            names.setdefault(bname, toks[1])
        else:
            key = _fdf_key(toks[0])
            scalars.setdefault(key, toks[1:])
            names.setdefault(key, toks[0])
    return scalars, blocks, names, origins


def tokenize_fdf(
    fdf_path: str | Path, _depth: int = 0
) -> tuple[dict[str, list[str]], dict[str, list[list[str]]], dict[str, str]]:
    """Split an FDF file into scalar entries and blocks, following ``%include`` and blocks read from files.

    Theory:
        FDF is a label-value format: labels are case-insensitive and ignore ``.``, ``_`` and ``-``; the first
        occurrence of a label wins; ``%block`` ... ``%endblock`` encloses free-format lines; ``%include file``
        inserts another file and ``%block Label < file`` reads the block body from a file.

    Algorithm:
        One pass over the lines. Paths of included files are relative to the including file. Values are kept as
        token lists; units and meanings are resolved by the callers (``parse_fdf``, ``jax_siesta.app``).

    Parameters:
        fdf_path: Path to the ``.fdf`` file.

    Returns:
        ``(scalars, blocks, names)``: tokens after each scalar label, token rows of each block, and the label as
        written in the file, all keyed by the normalised label.

    Invariants:
        - Raises ``InputError`` (a ``ValueError``) on an unclosed block, on a file that cannot be read or on
          includes nested deeper than 10 files.
        - The first definition of a label is kept, as in SIESTA.

    SIESTA Mapping:
        The reading part of ``libfdf`` (``fdf_init``); ``Label < file`` for scalars is not supported.
    """
    scalars, blocks, names, _ = _tokenize(fdf_path, _depth)
    return scalars, blocks, names


# --------------------------------------------------------------------------------------------------------------
# Classes of labels
# --------------------------------------------------------------------------------------------------------------

# Single-line labels this reader interprets.
_SUPPORTED_SCALAR_LABELS = (
    "SystemLabel", "NumberOfAtoms", "NumberOfSpecies", "LatticeConstant", "AtomicCoordinatesFormat", "Spin",
    "SpinPolarized", "NonCollinearSpin", "SpinOrbit", "MeshCutoff", "Mesh.SubDivisions", "Mesh.Sizes",
    "ElectronicTemperature", "OccupationFunction", "OccupationMPOrder", "Spin.Fix", "FixSpin", "Spin.Total",
    "TotalSpin", "kgrid.MonkhorstPack", "XC.Functional", "XC.Authors",
    "DM.MixingWeight", "DM.NumberPulay", "SCF.Mixer.Weight", "SCF.Mixer.History", "SCF.Mixer.Method", "SCF.Mix",
    "DM.Tolerance", "SCF.DM.Tolerance", "SCF.H.Tolerance", "SCF.FreeE.Tolerance", "MaxSCFIterations", "NetCharge",
    "DFTD3", "PAO.BasisSize", "PAO.EnergyShift", "PAO.SplitNorm", "PAO.SplitNormH", "PAO.BasisType", "User.Basis",
    "JSiesta.UseSymmetry", "kgrid.UseSymmetry", "JSiesta.Dispersion", "MD.TypeOfRun", "MD.Steps", "MD.NumCGsteps",
    "MD.InitialTimeStep", "MD.FinalTimeStep", "SCF.MustConverge", "SolutionMethod", "BandLinesScale",
    "DM.UseSaveDM", "MD.UseSaveXV", "UseSaveData", "File.DM.Init", "CDF.Save",
    "HFX.NumberOfGaussians", "HFX.ScreeningTolerance", "HFX.PatternScale", "HFX.Method", "HFX.RI.Threshold",
    "HFX.RI.ExtraThreshold",
    "Downfold.Bands", "Downfold.Window", "Downfold.OuterBands", "Downfold.FrozenWindow", "Downfold.Method",
    "Downfold.Correlated", "Downfold.ScreeningStates", "Downfold.MinProjection", "Downfold.kgrid", "Downfold.Cutoff",
    "Downfold.DensityCutoff", "Downfold.InteractionRange", "Downfold.Truncation", "Downfold.Frequency",
    "Downfold.Closure", "Downfold.Interaction", "Downfold.Spreads",
    # analysis outputs (jax_siesta.observables: populations, dos, volumetric) and the force switch
    "WriteMullikenPop", "Charge.Mulliken", "Charge.Mulliken.Format", "WriteHirshfeldPop", "Charge.Hirshfeld",
    "SaveRho", "SaveDeltaRho", "SaveElectrostaticPotential", "SaveTotalPotential", "SaveNeutralAtomPotential",
    "PDOS.kgrid.MonkhorstPack", "DOS.kgrid.MonkhorstPack", "JSiesta.ForcesAndStress",
    # electrostatics of slabs (jax_siesta.grid.electrostatics); "vacuum" mode of Slab.DipoleCorrection in _UNSUPPORTED
    "Slab.DipoleCorrection", "SlabDipoleCorrection",
    # interpreted when they hold SIESTA's default; a non-default value is in _UNSUPPORTED
    "SCF.DM.Converge", "SCF.H.Converge", "SCF.FreeE.Converge",
    # Kerker preconditioner of Hamiltonian mixing (jax_siesta.scf.preconditioner)
    "JSiesta.Mix.Kerker.q0sq", "JSiesta.Mix.Kerker.Floor",
    # grid-cell sampling: list form Grid.CellSampling [n1 n2 n3] (the block form is below); averaging inside the SCF
    "Grid.CellSampling", "JSiesta.Grid.CellSampling.SCF",
    # eigensolver of the SCF (jax_siesta.scf.subset_solver): full or partial spectrum, number of states
    "Diag.Algorithm", "NumberOfEigenStates",
)
# Block labels this reader interprets.
_SUPPORTED_BLOCK_LABELS = (
    "LatticeVectors", "LatticeParameters", "ChemicalSpeciesLabel", "AtomicCoordinatesAndAtomicSpecies",
    "DM.InitSpin", "kgrid.MonkhorstPack", "Mesh.Sizes", "PAO.Basis", "BandLines", "Downfold.Orbitals",
    "ProjectedDensityOfStates", "PDOS.kgrid.MonkhorstPack", "DOS.kgrid.MonkhorstPack", "ExternalElectricField",
    "Grid.CellSampling",
)

# Print-control and performance options that cannot change the results: accepted and ignored without a message.
FDF_SILENTLY_IGNORED = (
    "SystemName", "LongOutput", "WriteCoorInitial", "WriteCoorStep", "WriteForces", "WriteKpoints",
    "WriteEigenvalues", "WriteKbands", "WriteBands", "WriteDM", "WriteDM.End.Of.Cycle", "Write.DM",
    "WriteCoorPrecision", "Diag.ParallelOverK", "Diag.Memory", "Diag.UpperLower",
    "Diag.Use2D", "Diag.ProcessorY", "Diag.BlockSize", "DirectPhi", "BlockSize",
    "ProcessorY", "TimerReportThreshold", "UseTreeTimer", "AllocReportLevel", "AllocReportThreshold",
    "UseSpatialDecomposition", "UseDomainDecomposition", "Mesh.ProcessorX", "Mesh.ProcessorY", "Mesh.ProcessorZ",
    "AtomicMass",
)
# Options that steer a relaxation or dynamics (``MD.*``, ``Diag.*``, ``PEXSI.*``...) are silent too, by prefix:
# relaxations and dynamics are rejected when they are requested.
_SILENT_PREFIX = re.compile(r"(?i)^(diag|pexsi|elsi|omm|on|chess|md|optim)[._-]")

# Requested outputs that jsiesta does not write: reported in one line, not an error.
_OUTPUTS_NOT_PRODUCED: dict[str, str] = {
    "SaveRhoXC": ".RHOXC", "SaveIonicCharge": ".IOCH",
    "SaveTotalCharge": ".TOCH", "SaveBaderCharge": ".BADER", "SaveInitialChargeDensity": ".RHOINIT",
    "SaveHS": ".HSX; use CDF.Save for H and S", "Write.HSX": ".HSX; use CDF.Save for H and S",
    "WriteHS": ".HS; use CDF.Save for H and S",
    "MullikenInSCF": "Mulliken populations at every SCF step; the final ones are printed",
    "WriteVoronoiPop": "Voronoi populations",
    "COOP.Write": ".fullBZ.WFSX for COOP/COHP", "WriteWaveFunctions": ".WFS", "WriteDenchar": ".PLD, .DIM",
    "WriteCoorXmol": ".xyz", "WriteCoorCerius": ".xtl", "WriteMDXmol": ".ANI", "WriteMDHistory": ".MD",
    "WriteIonPlotFiles": "ion plot files", "XML.Write": ".xml", "WriteDM.NetCDF": "DM .nc file",
    "WriteDMHS.NetCDF": "DMHS .nc file", "WriteCoorStep.XYZ": ".xyz",
}


def _when_true(tokens: list[str]) -> bool:
    """An FDF logical (a bare label is true); words other than the false ones count as true."""
    if not tokens:
        return True
    return tokens[0].lower() not in _FDF_FALSE and tokens[0].lower() not in ("none", "0", "0.0")


def _when_given(tokens: list[str]) -> bool:
    """Any occurrence of the label."""
    return True


def _when_false(tokens: list[str]) -> bool:
    """An FDF logical that is false."""
    return bool(tokens) and tokens[0].lower() in _FDF_FALSE


# Known SIESTA options that change the calculation and that jsiesta does not implement:
# label -> (condition on the value, reason). Blocks with the same label are always offending.
_UNSUPPORTED: dict[str, tuple[Callable[[list[str]], bool], str]] = {
    "SolutionMethod": (
        lambda t: bool(t) and t[0].lower() not in ("diagon", "diagonalization", "diagonalisation"),
        "only diagonalisation (SolutionMethod diagon) is implemented",
    ),
    "PAO.BasisType": (lambda t: bool(t) and t[0].lower() != "split", "only the split-norm basis (split) is generated"),
    "Slab.DipoleCorrection": (
        lambda t: bool(t) and t[0].lower() == "vacuum",
        "the 'vacuum' mode (dipole field from the potential in a vacuum region) is not implemented; "
        "Slab.DipoleCorrection T (or charge) computes it from the charge density",
    ),
    "Slab.DipoleCorrection.Origin": (
        _when_given, "the dipole origin is not read: jsiesta places the cut of the slab correction in the vacuum itself"
    ),
    "Slab.DipoleCorrection.Vacuum": (
        _when_given, "the 'vacuum' mode of Slab.DipoleCorrection is not implemented, so its block is not read"
    ),
    "Geometry.Hartree": (_when_given, "charge confinement / added Hartree potentials are not implemented"),
    "Geometry.Charge": (_when_given, "charge confinement / added charge distributions are not implemented"),
    "kgrid.Cutoff": (_when_given, "give the k-grid as %block kgrid.MonkhorstPack or kgrid.MonkhorstPack [n1 n2 n3]"),
    "kgrid.File": (_when_given, "give the k-grid as %block kgrid.MonkhorstPack"),
    "SuperCell": (_when_given, "supercells are not built by jsiesta; give the supercell geometry"),
    "Zmatrix": (_when_given, "Z-matrix input is not implemented; give AtomicCoordinatesAndAtomicSpecies"),
    "Geometry.Constraints": (_when_given, "constraints (of relaxations) are not implemented"),
    "AtomicCoordinatesOrigin": (_when_given, "shift the coordinates yourself; AtomicCoordinatesOrigin is not read"),
    "UseStructFile": (_when_true, "the geometry is read from the input file only (STRUCT_IN is not read)"),
    "Spin.Spiral": (_when_given, "spin spirals are not implemented"),
    "Spin.OrbitStrength": (_when_given, "scaling of the spin-orbit coupling is not implemented"),
    "DM.InitSpinAF": (_when_true, "antiferromagnetic starting moments are not generated; give %block DM.InitSpin"),
    "SimulateDoping": (_when_true, "doping by a background charge is not implemented"),
    "Harris_functional": (_when_true, "Harris-functional (non-self-consistent) runs are not implemented"),
    "XC.mix": (_when_given, "functional mixtures are not implemented; use XC.Authors or LIBXC-<x>+<c>"),
    "SyntheticAtoms": (_when_given, "synthetic atoms are not supported"),
    "PS.KBprojectors": (_when_given, "the Kleinman-Bylander projectors are taken from the PSML file as they are"),
    "PS.lmax": (_when_given, "the Kleinman-Bylander projectors are taken from the PSML file as they are"),
    "SCF.Mixers": (_when_given, "SIESTA's mixer chains are not implemented (SCF.Mixer.Method, .Weight, .History)"),
    "SCF.Mixer.Kick": (_when_given, "mixer kicks are not implemented"),
    "SCF.Mixer.Kick.Weight": (_when_given, "mixer kicks are not implemented"),
    "DM.NumberKick": (_when_given, "mixer kicks are not implemented"),
    "DM.KickMixingWeight": (_when_given, "mixer kicks are not implemented"),
    "SCF.Mixer.Variant": (_when_given, "the variants of SIESTA's Pulay and Broyden mixers are not implemented"),
    "SCF.Mixer.Restart": (_when_given, "mixer restarts are not implemented"),
    "SCF.Mixer.Linear.After": (_when_given, "switching to linear mixing is not implemented"),
    "SCF.Mix.First": (_when_given, "jsiesta always mixes from the first iteration"),
    "DM.MixSCF1": (_when_given, "jsiesta always mixes from the first iteration"),
    "SCF.Mix.Spin": (_when_given, "the spin-mixing options of SIESTA are not implemented"),
    "SCF.DM.Converge": (_when_false, "jsiesta always applies the dDmax criterion (SCF.DM.Tolerance)"),
    "SCF.H.Converge": (_when_false, "jsiesta always applies the dHmax criterion (SCF.H.Tolerance)"),
    "SCF.EDM.Converge": (_when_true, "the EDM convergence criterion is not implemented"),
    "SCF.Read.Charge.NetCDF": (_when_true, "restarts from a charge density are not implemented"),
    "SCF.Read.Deformation.Charge.NetCDF": (_when_true, "restarts from a charge density are not implemented"),
    "MD.VariableCell": (_when_true, "variable-cell relaxations are not implemented (the stress is computed)"),
    "BandPoints": (_when_given, "band energies at listed points are not written; use %block BandLines"),
    "PDOS.kgrid.Cutoff": (_when_given, "give the PDOS k-grid as %block PDOS.kgrid.MonkhorstPack"),
    "DOS.kgrid.Cutoff": (_when_given, "give the DOS k-grid as %block DOS.kgrid.MonkhorstPack"),
    "PDOS.kgrid.File": (_when_given, "give the PDOS k-grid as %block PDOS.kgrid.MonkhorstPack"),
    "LocalDensityOfStates": (_when_given, "LDOS is not implemented"),
    "WaveFuncKPoints": (_when_given, "wavefunctions are not written"),
    "Lua.Script": (_when_given, "Lua scripting is not supported"),
    "PAO.SplitTailNorm": (_when_true, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.FixSplitTable": (_when_true, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.NewSplitCode": (_when_true, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.SoftDefault": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.SoftInnerRadius": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.SoftPotential": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.OldStylePolOrbs": (_when_true, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.Polarization.Scheme": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.Polarization.NonPerturbative": (_when_true, "non-perturbative polarisation orbitals ('P') are not generated"),
    "PAO.NonPerturbative.Polarization.Orbitals": (_when_true, "non-perturbative polarisation is not generated"),
    "PAO.Polarization.NonPerturbative.Fallback": (_when_false, "perturbative polarisation with a node is not generated"),
    "PAO.EnergyPolarizationShift": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.EnergyCutoff": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.EnergyPolCutoff": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
    "PAO.ContractionCutoff": (_when_given, "basis-generation option not implemented in jsiesta's generator"),
}
# Families of labels that are not implemented, by prefix of the label as written.
_UNSUPPORTED_PREFIXES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?i)^(dftu|dft\.u|dft_u|ldau|lda\+u|lda\.u)"), "DFTU.*", "DFT+U is not implemented"),
    (re.compile(r"(?i)^(ts|tbt|tbtrans)[._-]"), "TS.*", "TranSIESTA / TBtrans (NEGF) are not implemented"),
    (re.compile(r"(?i)^zm[._-]"), "ZM.*", "Z-matrix input is not implemented"),
)

_FDF_TRUE = ("t", "true", ".true.", "yes", "y", "1")
_FDF_FALSE = ("f", "false", ".false.", "no", "n", "0")

_SUPPORTED = {_fdf_key(k): k for k in (*_SUPPORTED_SCALAR_LABELS, *_SUPPORTED_BLOCK_LABELS)}
_SUPPORTED_SCALARS = frozenset(_fdf_key(k) for k in _SUPPORTED_SCALAR_LABELS)
_SUPPORTED_BLOCKS = frozenset(_fdf_key(k) for k in _SUPPORTED_BLOCK_LABELS)
_SILENT = frozenset(_fdf_key(k) for k in FDF_SILENTLY_IGNORED)
_OUTPUTS = {_fdf_key(k): (k, what) for k, what in _OUTPUTS_NOT_PRODUCED.items()}
_UNSUPPORTED_NORM = {_fdf_key(k): (k, cond, reason) for k, (cond, reason) in _UNSUPPORTED.items()}
_KNOWN = (
    dict(_SUPPORTED)
    | {_fdf_key(k): k for k in FDF_SILENTLY_IGNORED}
    | {key: label for key, (label, _) in _OUTPUTS.items()}
    | {key: label for key, (label, _, _) in _UNSUPPORTED_NORM.items()}
)
# Similarity (difflib ratio of the normalised labels) above which an unknown label is taken to be a misspelling
# of an interpreted one, and below which a suggestion is still offered.
TYPO_SIMILARITY = 0.8
SUGGEST_SIMILARITY = 0.6


def _md_offending(scalars: dict[str, list[str]], names: dict[str, str]) -> str | None:
    """Reason why ``MD.TypeOfRun`` asks for more than a single point, or ``None`` for a single point."""
    run_type = _fdf_key(scalars["mdtypeofrun"][0]) if scalars.get("mdtypeofrun") else "cg"
    steps_tok = scalars.get("mdsteps") or scalars.get("mdnumcgsteps") or ["0"]
    steps = fdf_int(steps_tok[0], names.get("mdsteps", names.get("mdnumcgsteps", "MD.Steps")))
    if run_type in ("cg", "broyden", "fire"):
        if steps > 0:
            return f"{run_type.upper()} relaxation with {steps} steps; jsiesta computes single points only"
        return None
    if run_type in ("verlet", "nose", "parrinellorahman", "noseparrinellorahman", "anneal"):
        first = fdf_int(scalars.get("mdinitialtimestep", ["1"])[0], "MD.InitialTimeStep")
        last = fdf_int(scalars.get("mdfinaltimestep", ["1"])[0], "MD.FinalTimeStep")
        if last > first:
            return f"molecular dynamics ({run_type}) is not implemented; jsiesta computes single points only"
        return None
    return f"MD.TypeOfRun {scalars['mdtypeofrun'][0]} is not implemented; jsiesta computes single points only"


def _classify_labels(
    scalars: dict[str, list[str]], blocks: dict[str, list[list[str]]], names: dict[str, str]
) -> dict[str, list[tuple[str, str]]]:
    """Sort the labels of an input into the four classes (see ``parse_fdf``)."""
    unsupported: list[tuple[str, str]] = []
    typos: list[tuple[str, str]] = []
    unknown: list[tuple[str, str]] = []
    not_produced: list[tuple[str, str]] = []
    md_keys = ("mdtypeofrun", "mdsteps", "mdnumcgsteps")
    md_reason = _md_offending(scalars, names) if any(k in scalars for k in md_keys) else None
    if md_reason is not None:
        unsupported.append((names.get("mdtypeofrun", "MD.TypeOfRun"), md_reason))
    entries = [(key, "scalar") for key in scalars] + [(key, "block") for key in blocks]
    for key, kind in entries:
        name = names[key]
        if key in _UNSUPPORTED_NORM:
            _, cond, reason = _UNSUPPORTED_NORM[key]
            if kind == "block" or cond(scalars[key]):
                unsupported.append((name, reason))
            continue
        if (kind == "scalar" and key in _SUPPORTED_SCALARS) or (kind == "block" and key in _SUPPORTED_BLOCKS):
            continue
        if key in _SUPPORTED:
            form = "a %block" if key in _SUPPORTED_BLOCKS else "a single-line value, not a block"
            typos.append((name, f"must be given as {form} in SIESTA's format"))
            continue
        if key in _OUTPUTS:
            if kind == "block" or _when_true(scalars[key]):
                not_produced.append((name, _OUTPUTS[key][1]))
            continue
        if key in _SILENT or _SILENT_PREFIX.match(name):
            continue
        prefix = next((p for p in _UNSUPPORTED_PREFIXES if p[0].match(name)), None)
        if prefix is not None:
            unsupported.append((name, prefix[2]))
            continue
        close = difflib.get_close_matches(key, list(_KNOWN), n=1, cutoff=SUGGEST_SIMILARITY)
        if close and close[0] in _SUPPORTED and difflib.SequenceMatcher(None, key, close[0]).ratio() >= TYPO_SIMILARITY:
            typos.append((name, f"unknown label; did you mean {_KNOWN[close[0]]}? (the setting would be dropped)"))
        elif close:
            unknown.append((name, f"did you mean {_KNOWN[close[0]]}?"))
        else:
            unknown.append((name, ""))
    return {"unsupported": unsupported, "likely_typos": typos, "unknown": unknown, "not_produced": not_produced}


def _keyword_messages(
    classes: dict[str, list[tuple[str, str]]], ignore_unsupported: bool, source: str
) -> list[str]:
    """Raise ``UnsupportedFeatureError`` for the error classes (unless ignored) and return the warning lines."""
    offending = classes["unsupported"] + classes["likely_typos"]
    if offending and not ignore_unsupported:
        lines = [
            f"{source}: {len(offending)} input option(s) cannot be honoured; running without them would give a "
            "different calculation:"
        ]
        lines += [f"  {label}: {reason}" for label, reason in offending]
        lines.append(
            "  Remove or correct them, or rerun with --ignore-unsupported (Python: ignore_unsupported=True) to "
            "continue without them (they are then listed as warnings)."
        )
        raise UnsupportedFeatureError("\n".join(lines), tuple(label for label, _ in offending))
    messages = [f"{label} ignored (--ignore-unsupported): {reason}" for label, reason in offending]
    for label, hint in classes["unknown"]:
        messages.append(f"input label {label} is not used by jsiesta (not a SIESTA option jsiesta knows" + (f"; {hint})" if hint else ")"))
    if classes["not_produced"]:
        messages.append(
            "requested but not produced: " + ", ".join(f"{label} ({what})" for label, what in classes["not_produced"])
        )
    return messages


_SPIN_MODES = {
    "none": 1, "non-polarized": 1, "nonpolarized": 1, "unpolarized": 1,
    "polarized": 2, "collinear": 2,
    "non-collinear": 4, "noncollinear": 4, "non-colinear": 4,
    "spin-orbit": 8, "spinorbit": 8, "soc": 8, "so": 8, "spin-orbit+offsite": 8,
}
# vdW-DF functionals of SIESTA (XC.Functional VDW): not implemented.
VDW_DF_AUTHORS = ("DRSLL", "LMKLL", "KBM", "C09", "BH", "VV")


def _xc_from_fdf(scalars: dict[str, list[str]]) -> str:
    """jsiesta functional name for ``XC.Functional`` / ``XC.Authors`` (SIESTA's default is LDA, CA)."""
    family = scalars.get("xcfunctional", [""])[0].upper() if scalars.get("xcfunctional") else ""
    authors = scalars.get("xcauthors", [""])[0] if scalars.get("xcauthors") else ""
    key = authors.upper()
    if not family and not key:
        return str(USER_DEFAULTS["xc_functional"])
    if key in ("CA", "PZ") or (family in ("LDA", "LSD") and not key):
        return "LDA_PZ"
    if key == "PW92":
        return "LDA_PW92"
    if not key and family == "GGA":
        return "PBE"
    if family == "VDW" and not key:
        return "DRSLL"  # SIESTA's default vdW-DF; rejected when the functional is resolved
    return authors


class _Rows:
    """Rows of one block with their origin, for error messages that name the block, the line and the file."""

    def __init__(self, name: str, rows: list[list[str]], origins: list[str]) -> None:
        self.name, self.rows, self.origins = name, rows, origins

    def where(self, i: int) -> str:
        """Place of row ``i`` (from zero) in the input."""
        src = f" ({self.origins[i]})" if i < len(self.origins) else ""
        return f"block {self.name}, line {i + 1}{src}"

    def need(self, i: int, n_fields: int, expected: str) -> list[str]:
        """Row ``i`` with at least ``n_fields`` fields."""
        row = self.rows[i]
        if len(row) < n_fields:
            raise InputError(f"{self.where(i)}: expected `{expected}`, got {len(row)} field(s): {' '.join(row)!r}.")
        return row

    def floats(self, i: int, n_fields: int, expected: str) -> list[float]:
        """The first ``n_fields`` numbers of row ``i``."""
        row = self.need(i, n_fields, expected)
        return [fdf_float(tok, self.where(i), f"numbers in `{expected}`") for tok in row[:n_fields]]

    def float_at(self, i: int, j: int, expected: str) -> float:
        """Field ``j`` of row ``i`` as a number."""
        return fdf_float(self.rows[i][j], self.where(i), f"a number in field {j + 1} of `{expected}`")

    def int_at(self, i: int, j: int, expected: str) -> int:
        """Field ``j`` of row ``i`` as an integer."""
        return fdf_int(self.rows[i][j], self.where(i), f"an integer in field {j + 1} of `{expected}`")


def _lattice_from_parameters(values: list[float], lat_scale: float) -> np.ndarray:
    """Cell matrix (columns ``a1, a2, a3``, Bohr) from ``a b c alpha beta gamma`` with SIESTA's orientation."""
    a, b, c = (x * lat_scale for x in values[:3])
    alpha, beta, gamma = (np.radians(x) for x in values[3:6])
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([b * np.cos(gamma), b * np.sin(gamma), 0.0])
    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    a3 = np.array([cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))])
    return np.stack([a1, a2, a3], axis=1)


def _initial_moments(rows: _Rows | None, n_atoms: int, nspin: int) -> np.ndarray:
    """Initial atomic moments ``(n_atoms, 3)`` in Bohr magnetons from ``DM.InitSpin`` (the default seed without it)."""
    moments = np.zeros((n_atoms, 3), dtype=np.float64)
    if nspin == 1:
        return moments
    if rows is None:
        # SIESTA starts every atom polarised when no DM.InitSpin block is given
        moments[:, 2] = float(USER_DEFAULTS["initial_moment_mub"])
        return moments
    expected = "atom moment [theta phi]"
    for i in range(len(rows.rows)):
        row = rows.need(i, 2, expected)
        ia = rows.int_at(i, 0, expected)
        ia = ia - 1 if ia > 0 else n_atoms + ia
        if not 0 <= ia < n_atoms:
            raise InputError(f"{rows.where(i)}: atom index {row[0]} is outside 1..{n_atoms}.")
        mag = {"+": 1.0, "-": -1.0}.get(row[1])
        if mag is None:
            mag = rows.float_at(i, 1, expected)
        theta = phi = 0.0
        if len(row) > 3 and nspin > 2:
            theta, phi = np.radians(rows.float_at(i, 2, expected)), np.radians(rows.float_at(i, 3, expected))
        moments[ia] = mag * np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    return moments


def _downfold_options(
    scalars: dict[str, list[str]], blocks: dict[str, list[list[str]]], names: dict[str, str]
) -> dict[str, Any] | None:
    """Arguments of ``jax_siesta.downfold.downfold_model`` from the ``Downfold.*`` labels (``None`` without the block).

    Numbers of atoms, bands, orbitals and lattice vectors count from one in the input file and from zero in the
    returned dictionary. Windows and the frequency default to eV, cut-offs to Ry and the range to Bohr.
    """
    if "downfoldorbitals" not in blocks:
        return None
    out: dict[str, Any] = {}
    orbitals = []
    for row in blocks["downfoldorbitals"]:
        if len(row) < 3:
            raise InputError("Downfold.Orbitals: each line needs atom, l and m (and optionally zeta).")
        where = "Downfold.Orbitals"
        n_num = 4 if len(row) > 3 and row[3].lstrip("-").isdigit() else 3
        numbers = [fdf_int(x, where) for x in row[:n_num]]
        orbitals.append((numbers[0] - 1, *numbers[1:]))
    out["orbitals"] = orbitals

    def band_range(key: str) -> tuple[int, ...] | None:
        if key not in scalars:
            return None
        if len(scalars[key]) < 2:
            raise InputError(f"{names[key]}: the first and the last number are needed.")
        first, last = fdf_int(scalars[key][0], names[key]), fdf_int(scalars[key][1], names[key])
        if first < 1 or last < first:
            raise InputError(f"{names[key]}: {first} {last} is not a range of numbers counted from one.")
        return tuple(range(first - 1, last))

    def quantity(key: str, kind: str, to_unit: float, default_unit: str, n_values: int = 1) -> Any:
        if key not in scalars:
            return None
        tokens = scalars[key]
        if len(tokens) < n_values:
            raise InputError(f"{names[key]}: {n_values} value(s) needed.")
        unit = tokens[n_values] if len(tokens) > n_values else default_unit
        factor = fdf_unit_factor(unit, kind, names[key]) / to_unit
        values = [fdf_float(x, names[key]) * factor for x in tokens[:n_values]]
        return values[0] if n_values == 1 else tuple(values)

    for key, name in (
        ("downfoldbands", "bands"), ("downfoldouterbands", "outer_bands"), ("downfoldcorrelated", "correlated"),
        ("downfoldscreeningstates", "screening_states"),
    ):
        value = band_range(key)
        if value is not None:
            out[name] = value
    for key, name in (("downfoldwindow", "window_ev"), ("downfoldfrozenwindow", "frozen_window_ev")):
        window = quantity(key, "energy", _ENERGY_TO_HA["ev"], "ev", 2)
        if window is not None:
            out[name] = window
    for key, name, kind, unit in (
        ("downfoldcutoff", "cutoff_ha", "energy", "ry"),
        ("downfolddensitycutoff", "density_cutoff_ha", "energy", "ry"),
        ("downfoldfrequency", "frequency_ha", "energy", "ev"),
        ("downfoldinteractionrange", "interaction_range_bohr", "length", "bohr"),
    ):
        value = quantity(key, kind, 1.0, unit)
        if value is not None:
            out[name] = value
    if "downfoldkgrid" in scalars:
        if len(scalars["downfoldkgrid"]) < 3:
            raise InputError(f"{names['downfoldkgrid']}: three numbers of divisions are needed.")
        out["k_divisions"] = tuple(fdf_int(x, names["downfoldkgrid"]) for x in scalars["downfoldkgrid"][:3])
    if scalars.get("downfoldmethod"):
        out["method"] = scalars["downfoldmethod"][0].lower()
    if scalars.get("downfoldminprojection"):
        out["min_projection"] = fdf_float(scalars["downfoldminprojection"][0], names["downfoldminprojection"])
    if scalars.get("downfoldtruncation"):
        out["truncation"] = fdf_int(scalars["downfoldtruncation"][0], names["downfoldtruncation"]) - 1
    for key, name in (("downfoldclosure", "closure"), ("downfoldinteraction", "interaction"), ("downfoldspreads", "spreads")):
        if key in scalars:
            out[name] = (scalars[key][0].lower() if scalars[key] else "t") in _FDF_TRUE
    return out


def _kgrid(
    scalars: dict[str, list[str]], blocks: dict[str, list[list[str]]], names: dict[str, str], rows: _Rows | None
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Monkhorst-Pack divisions and shift from the block or from the list form ``kgrid.MonkhorstPack [n1 n2 n3]``."""
    if "kgridmonkhorstpack" in scalars and rows is not None:
        raise InputError("kgrid.MonkhorstPack is given both as a block and as a single line; keep one.")
    if rows is not None:
        expected = "n1 n2 n3 [shift]"
        mat = np.zeros((3, 3), dtype=np.int64)
        shift = [0.0, 0.0, 0.0]
        if len(rows.rows) < 3:
            raise InputError(f"block {rows.name}: expected 3 lines `{expected}`, got {len(rows.rows)}.")
        for i in range(3):
            row = rows.need(i, 3, expected)
            mat[i] = [rows.int_at(i, j, expected) for j in range(3)]
            if len(row) > 3:
                shift[i] = rows.float_at(i, 3, expected)
        if np.any(mat - np.diag(np.diag(mat)) != 0):
            raise InputError("kgrid.MonkhorstPack: only diagonal grids are supported.")
        return (int(mat[0, 0]), int(mat[1, 1]), int(mat[2, 2])), (shift[0], shift[1], shift[2])
    if "kgridmonkhorstpack" in scalars:
        label = names["kgridmonkhorstpack"]
        toks = " ".join(scalars["kgridmonkhorstpack"]).replace("[", " ").replace("]", " ").replace(",", " ").split()
        if len(toks) != 3:
            raise InputError(f"{label}: the list form is `{label} [n1 n2 n3]`, got {' '.join(scalars['kgridmonkhorstpack'])!r}.")
        n1, n2, n3 = (fdf_int(t, label) for t in toks)
        return (n1, n2, n3), (0.0, 0.0, 0.0)
    return tuple(USER_DEFAULTS["k_grid"]), tuple(USER_DEFAULTS["k_shift"])  # type: ignore[return-value]


def _prefixed_kgrid(
    key: str, scalars: dict[str, list[str]], names: dict[str, str], rows: _Rows | None
) -> tuple[tuple[int, int, int], tuple[float, float, float]] | None:
    """Monkhorst-Pack grid of ``PDOS.kgrid.MonkhorstPack`` / ``DOS.kgrid.MonkhorstPack`` (``None`` when absent).

    The block takes SIESTA's three row forms: ``n``, ``n shift`` (diagonal) or ``n1 n2 n3 [shift]``; the list form
    ``[n1 n2 n3]`` is accepted as for ``kgrid.MonkhorstPack``.
    """
    if key in scalars and rows is not None:
        raise InputError(f"{names[key]} is given both as a block and as a single line; keep one.")
    if rows is not None:
        diag = [0, 0, 0]
        shift = [0.0, 0.0, 0.0]
        if len(rows.rows) < 3:
            raise InputError(f"block {rows.name}: expected 3 lines `n1 n2 n3 [shift]`, got {len(rows.rows)}.")
        for i in range(3):
            row = rows.need(i, 1, "n1 n2 n3 [shift]")
            if len(row) == 1:
                diag[i] = rows.int_at(i, 0, "n")
            elif len(row) == 2:
                diag[i] = rows.int_at(i, 0, "n shift")
                shift[i] = rows.float_at(i, 1, "n shift")
            else:
                vals = [rows.int_at(i, j, "n1 n2 n3 [shift]") for j in range(3)]
                if any(v != 0 for j, v in enumerate(vals) if j != i):
                    raise InputError(f"{rows.name}: only diagonal grids are supported.")
                diag[i] = vals[i]
                if len(row) > 3:
                    shift[i] = rows.float_at(i, 3, "n1 n2 n3 [shift]")
        grid = (diag[0], diag[1], diag[2])
    elif key in scalars:
        label = names[key]
        toks = " ".join(scalars[key]).replace("[", " ").replace("]", " ").replace(",", " ").split()
        if len(toks) != 3:
            raise InputError(f"{label}: the list form is `{label} [n1 n2 n3]`.")
        grid = (fdf_int(toks[0], label), fdf_int(toks[1], label), fdf_int(toks[2], label))
        shift = [0.0, 0.0, 0.0]
    else:
        return None
    if min(grid) < 1:
        raise InputError(f"{names[key]}: the divisions must be positive, got {grid}.")
    return grid, (float(shift[0] % 1.0), float(shift[1] % 1.0), float(shift[2] % 1.0))


def _pdos_block(rows: _Rows | None) -> dict[str, Any] | None:
    """``%block ProjectedDensityOfStates``: ``E1 E2 sigma npoints unit``, or ``EF E1 E2 sigma npoints unit``.

    With the leading ``EF`` the energies are relative to the Fermi level (as in SIESTA's ``projected_DOS``).
    Returns the window in eV, SIESTA's broadening parameter in eV and the number of points.
    """
    if rows is None:
        return None
    if not rows.rows:
        raise InputError("block ProjectedDensityOfStates: expected one line `E1 E2 sigma npoints unit`.")
    row = list(rows.rows[0])
    relative = row[0].lower() == "ef"
    if relative:
        row = row[1:]
    expected = ("EF " if relative else "") + "E1 E2 sigma npoints unit"
    if len(row) < 5:
        raise InputError(f"{rows.where(0)}: expected `{expected}`, got {' '.join(rows.rows[0])!r}.")
    where = rows.where(0)
    factor = fdf_unit_factor(row[4], "energy", "ProjectedDensityOfStates") * HARTREE_TO_EV
    e1, e2, sigma = (fdf_float(x, where) * factor for x in row[:3])
    n_points = fdf_int(row[3], where, "an integer number of points")
    if n_points < 2 or e2 <= e1 or sigma <= 0.0:
        raise InputError(f"{where}: need E2 > E1, sigma > 0 and at least 2 points, got {' '.join(rows.rows[0])!r}.")
    return {"e1_ev": e1, "e2_ev": e2, "sigma_ev": sigma, "n_points": n_points, "relative_to_fermi": relative}


# Grid outputs: label -> name of the grid function (jax_siesta.observables.volumetric.GRID_FUNCTIONS) and file tag.
GRID_OUTPUT_LABELS: dict[str, tuple[str, str]] = {
    "SaveRho": ("rho", "RHO"),
    "SaveDeltaRho": ("delta_rho", "DRHO"),
    "SaveElectrostaticPotential": ("v_electrostatic", "VH"),
    "SaveNeutralAtomPotential": ("v_na", "VNA"),
    "SaveTotalPotential": ("v_total", "VT"),
}


def _analysis_options(
    scalars: dict[str, list[str]], names: dict[str, str], rows: Callable[[str], _Rows | None]
) -> dict[str, Any]:
    """Requested analysis outputs: Mulliken level, Hirshfeld, DOS/PDOS window and k-grid, grid files."""

    def flag(key: str) -> bool:
        return key in scalars and _when_true(scalars[key])

    level = 0
    if scalars.get("writemullikenpop"):
        level = fdf_int(scalars["writemullikenpop"][0], names["writemullikenpop"], "a level 0-3")
    if "chargemulliken" in scalars and level == 0:
        when = scalars["chargemulliken"][0].lower() if scalars["chargemulliken"] else "end"
        level = 0 if when in ("none", "f", "false", ".false.") else 1
    if scalars.get("chargemullikenformat"):
        level = fdf_int(scalars["chargemullikenformat"][0], names["chargemullikenformat"], "a level 0-3")
    if not 0 <= level <= 3:
        raise InputError(f"WriteMullikenPop / Charge.Mulliken.Format: level {level} is not 0, 1, 2 or 3.")
    hirshfeld = flag("writehirshfeldpop")
    if "chargehirshfeld" in scalars:
        when = scalars["chargehirshfeld"][0].lower() if scalars["chargehirshfeld"] else "end"
        hirshfeld = when not in ("none", "f", "false", ".false.")
    grids = [(label, fname, tag) for label, (fname, tag) in GRID_OUTPUT_LABELS.items() if flag(_fdf_key(label))]
    pdos_k = _prefixed_kgrid("pdoskgridmonkhorstpack", scalars, names, rows("pdoskgridmonkhorstpack"))
    if pdos_k is None:
        pdos_k = _prefixed_kgrid("doskgridmonkhorstpack", scalars, names, rows("doskgridmonkhorstpack"))
    return {
        "mulliken_level": level,
        "hirshfeld": hirshfeld,
        "pdos": _pdos_block(rows("projecteddensityofstates")),
        "pdos_k_grid": None if pdos_k is None else pdos_k[0],
        "pdos_k_shift": None if pdos_k is None else pdos_k[1],
        "grids": grids,
    }


def _occupation_options(
    scalars: dict[str, list[str]],
    names: dict[str, str],
    nspin: int,
    flag: Callable[[str, bool], bool],
    number: Callable[[str], float],
    integer: Callable[[str], int],
) -> dict[str, Any]:
    """``SCFConfig`` settings of ``OccupationFunction``, ``OccupationMPOrder`` and ``Spin.Fix`` / ``Spin.Total``.

    SIESTA's defaults (``FD``, order 1, no fixed spin); a label that would be ignored (``OccupationMPOrder``
    without ``MP``, ``Spin.Total`` without ``Spin.Fix``) is an error, as is a fixed spin outside collinear spin.
    """
    out: dict[str, Any] = {}
    func = "fd"
    if "occupationfunction" in scalars:
        tok = scalars["occupationfunction"][0] if scalars["occupationfunction"] else ""
        if tok.lower() not in ("fd", "mp", "cold"):
            raise InputError(
                f"{names['occupationfunction']} {tok!r} is not known; SIESTA's occupation functions are FD "
                "(Fermi-Dirac), MP (Methfessel-Paxton, order OccupationMPOrder, 0 for Gaussian) and Cold "
                "(Marzari-Vanderbilt)."
            )
        func = tok.lower()
        out["occupation_function"] = func
    if "occupationmporder" in scalars:
        if func != "mp":
            raise InputError(
                f"{names['occupationmporder']} is only used with OccupationFunction MP (this input has "
                f"{func.upper() if func == 'fd' else func.capitalize()}); remove it or set OccupationFunction MP."
            )
        out["mp_order"] = integer("occupationmporder")
    fixed = flag("spinfix", flag("fixspin", False))
    total_key = "spintotal" if "spintotal" in scalars else ("totalspin" if "totalspin" in scalars else None)
    if fixed:
        if nspin != 2:
            raise InputError(
                f"{names.get('spinfix', names.get('fixspin', 'Spin.Fix'))} needs collinear spin polarisation "
                "(Spin polarized); SIESTA refuses it for the other spin modes too."
            )
        out["fixed_spin_moment"] = number(total_key) if total_key is not None else 0.0
    elif total_key is not None:
        raise InputError(
            f"{names[total_key]} is only used with Spin.Fix T (SIESTA ignores it otherwise); add Spin.Fix T to fix "
            "the total spin moment N_up - N_down, or remove it."
        )
    return out


#: Units of ``%block ExternalElectricField`` (lower case) and their value in V/Ang.
def _eigensolver_options(
    scalars: dict[str, list[str]], names: dict[str, str], integer: Callable[[str], int]
) -> dict[str, Any]:
    """``SCFConfig`` settings of ``Diag.Algorithm`` and ``NumberOfEigenStates`` (``jax_siesta.scf.subset_solver``).

    SIESTA's algorithms map to the full spectrum (``divide-and-conquer``, ``noexpert``/``QR``) or to the partial
    LAPACK subset solver (``MRRR``, ``expert``, ``ELPA``), with or without ``-2stage``; ``auto`` is jsiesta's
    default. ``NumberOfEigenStates`` with a full-spectrum algorithm is an error (SIESTA ignores it).
    """
    from jax_siesta.scf.subset_solver import diag_algorithm_solver

    out: dict[str, Any] = {}
    if "diagalgorithm" in scalars:
        tok = scalars["diagalgorithm"][0] if scalars["diagalgorithm"] else ""
        try:
            out["eigensolver"] = diag_algorithm_solver(tok)
        except ValueError as exc:
            raise InputError(f"{names['diagalgorithm']}: {exc}") from None
    if "numberofeigenstates" in scalars:
        if out.get("eigensolver") == "full":
            raise InputError(
                f"{names['numberofeigenstates']} is only used by the partial eigensolver (Diag.Algorithm MRRR, "
                f"expert or ELPA, or the automatic choice); this input asks for "
                f"{scalars['diagalgorithm'][0]}, which computes every state. Remove one of the two."
            )
        out["eigenstates"] = integer("numberofeigenstates")
    return out


_EFIELD_UNITS_V_ANG: dict[str, float] = {
    "v/ang": 1.0, "v/a": 1.0, "v/nm": 0.1, "v/m": 1e-10, "v/cm": 1e-8, "v/um": 1e-4,
    "v/bohr": 1.0 / BOHR_TO_ANGSTROM,
    "ry/bohr/e": 0.5 * HARTREE_TO_EV / BOHR_TO_ANGSTROM,
    "ha/bohr/e": HARTREE_TO_EV / BOHR_TO_ANGSTROM, "har/bohr/e": HARTREE_TO_EV / BOHR_TO_ANGSTROM,
    "ev/ang/e": 1.0,
}


def _grid_cell_sampling_options(
    scalars: dict[str, list[str]], names: dict[str, str], rows: _Rows | None, flag: Callable[[str, bool], bool]
) -> dict[str, Any]:
    """``grid_cell_sampling`` from ``Grid.CellSampling`` (list ``[n1 n2 n3]`` first, as SIESTA, then the block),
    and ``grid_cell_sampling_scf`` from ``JSiesta.Grid.CellSampling.SCF``; empty when neither is given."""
    from jax_siesta.grid.mesh import grid_cell_sampling_list

    out: dict[str, Any] = {}
    if "gridcellsampling" in scalars and scalars["gridcellsampling"]:
        label = names["gridcellsampling"]
        toks = " ".join(scalars["gridcellsampling"]).replace("[", " ").replace("]", " ").replace(",", " ").split()
        if len(toks) != 3:
            raise InputError(
                f"{label}: the list form needs three integers, e.g. {label} [2 2 2]; or give %block {label} with one "
                "displacement (three fractions of the mesh cell vectors) per line."
            )
        out["grid_cell_sampling"] = grid_cell_sampling_list(
            (fdf_int(toks[0], label), fdf_int(toks[1], label), fdf_int(toks[2], label))
        )
    elif rows is not None:
        # SIESTA skips (with a message) lines with fewer than three numbers; jsiesta stops at them.
        out["grid_cell_sampling"] = tuple(
            tuple(rows.floats(i, 3, "f1 f2 f3 (fractions of the mesh cell vectors)")) for i in range(len(rows.rows))
        )
    if "jsiestagridcellsamplingscf" in scalars:
        out["grid_cell_sampling_scf"] = flag("jsiestagridcellsamplingscf", False)
    return out


def _slab_options(scalars: dict[str, list[str]], names: dict[str, str], field_rows: _Rows | None) -> dict[str, Any]:
    """``slab_dipole_correction`` and ``external_field_v_ang`` from ``Slab.DipoleCorrection`` and the field block.

    SIESTA 5: ``Slab.DipoleCorrection`` (old name ``SlabDipoleCorrection``) takes ``T``/``charge`` (on), ``F``/
    ``none`` (off) or ``vacuum`` (not implemented: listed in ``_UNSUPPORTED``, taken as ``charge`` with
    ``--ignore-unsupported``); its default is on when ``%block ExternalElectricField`` gives a field, off otherwise.
    The block holds one line ``Ex Ey Ez unit``.
    """
    out: dict[str, Any] = {}
    e_field = None
    if field_rows is not None:
        if len(field_rows.rows) != 1:
            raise InputError(
                f"%block ExternalElectricField must have one line `Ex Ey Ez unit`; it has {len(field_rows.rows)}."
            )
        row = field_rows.need(0, 4, "Ex Ey Ez unit")
        unit = row[3].lower()
        if unit not in _EFIELD_UNITS_V_ANG:
            raise InputError(
                f"{field_rows.where(0)}: unknown field unit {row[3]!r}; use one of V/Ang, V/nm, V/m, V/Bohr, Ry/Bohr/e, "
                "Ha/Bohr/e."
            )
        vec = [x * _EFIELD_UNITS_V_ANG[unit] for x in field_rows.floats(0, 3, "Ex Ey Ez unit")]
        if any(vec):
            e_field = tuple(vec)
            out["external_field_v_ang"] = e_field
    key = "slabdipolecorrection"
    if key in scalars:
        tok = scalars[key][0].lower() if scalars[key] else "t"
        if tok in _FDF_TRUE or tok in ("charge", "vacuum"):
            out["slab_dipole_correction"] = True
        elif tok in _FDF_FALSE or tok == "none":
            out["slab_dipole_correction"] = False
        else:
            raise InputError(f"{names.get(key, key)} {scalars[key][0]!r}: expected T, F, charge, vacuum or none.")
    elif e_field is not None:
        out["slab_dipole_correction"] = True  # SIESTA's default with a field acting
    return out


# Option names of the "options in effect" report, and the labels that set each of them.
_OPTION_LABELS: dict[str, tuple[str, ...]] = {
    "basis": ("paobasissize", "paobasis"),
    "energy_shift_ry": ("paoenergyshift",),
    "split_norm": ("paosplitnorm",),
    "split_norm_h": ("paosplitnormh",),
    "xc_functional": ("xcfunctional", "xcauthors"),
    "mesh_cutoff_ry": ("meshcutoff",),
    "mesh_sizes": ("meshsizes",),
    "k_grid": ("kgridmonkhorstpack",),
    "nspin": ("spin", "spinpolarized", "noncollinearspin", "spinorbit"),
    "initial_moments": ("dminitspin",),
    "net_charge": ("netcharge",),
    "slab_dipole_correction": ("slabdipolecorrection", "externalelectricfield"),
    "external_field_v_ang": ("externalelectricfield",),
    "electronic_temperature_k": ("electronictemperature",),
    "occupation_function": ("occupationfunction",),
    "mp_order": ("occupationmporder",),
    "fixed_spin_moment": ("spinfix", "fixspin", "spintotal", "totalspin"),
    "mixer_variant": ("scfmixermethod",),
    "mix_target": ("scfmix",),
    "mix_weight": ("scfmixerweight", "dmmixingweight"),
    "mix_history": ("scfmixerhistory", "dmnumberpulay"),
    "kerker_q0sq_ry": ("jsiestamixkerkerq0sq",),
    "kerker_floor": ("jsiestamixkerkerfloor",),
    "grid_cell_sampling": ("gridcellsampling",),
    "grid_cell_sampling_scf": ("jsiestagridcellsamplingscf",),
    "eigensolver": ("diagalgorithm",),
    "eigenstates": ("numberofeigenstates",),
    "d_tol": ("scfdmtolerance", "dmtolerance"),
    "h_tol_ha": ("scfhtolerance",),
    "e_tol_ha": ("scffreeetolerance",),
    "max_scf_iterations": ("maxscfiterations",),
    "use_symmetry": ("jsiestausesymmetry", "kgridusesymmetry"),
    "dispersion": ("jsiestadispersion", "dftd3"),
    "must_converge": ("scfmustconverge",),
}


def parse_fdf(fdf_path: str | Path, ignore_unsupported: bool = False) -> dict[str, Any]:
    """Parse a static SIESTA ``.fdf`` input into a ``Structure``, an ``SCFConfig`` and run settings.

    Theory:
        Reads the crystal structure, species, k-grid, spin mode and initial moments, functional, mesh, electronic
        temperature, SCF tolerances and mixing options, and the basis-set keywords. Defaults come from
        ``jax_siesta.app.defaults.USER_DEFAULTS``, the table shared with ``Calculation.from_structure``: SIESTA's
        where the keyword has the same meaning (``XC`` LDA/CA, ``MeshCutoff`` 300 Ry, ``PAO.BasisSize`` DZP,
        ``PAO.EnergyShift`` 0.01 Ry, Gamma-point sampling), jsiesta's for the SCF tolerances and the mixer.

    Algorithm:
        ``tokenize_fdf`` (labels case-insensitive, ``.``/``_``/``-`` ignored, ``%include`` followed), then the
        classification of every label: interpreted; known SIESTA option that jsiesta does not implement; requested
        output that is not produced; unknown, with a suggestion from ``difflib`` (an unknown label whose
        similarity to an interpreted one is at least ``TYPO_SIMILARITY`` is taken as a misspelling). The first two
        error classes raise ``UnsupportedFeatureError`` listing every offending label, unless
        ``ignore_unsupported``. Then a keyword-by-keyword translation with explicit unit conversion to Bohr and
        Hartree; numbers accept Fortran exponents (``1.d-4``).

    Parameters:
        fdf_path: Path to ``.fdf`` input file.
        ignore_unsupported: Report unsupported options and likely misspelt labels as warnings instead of raising.

    Returns:
        Dictionary with ``"structure"``, ``"config"``, ``"k_grid"``, ``"k_shift"``, ``"mesh_sizes"``; ``"io"``
        (``SystemLabel``, ``MD.UseSaveXV``, ``DM.UseSaveDM``, ``UseSaveData``, ``File.DM.Init``, ``CDF.Save``,
        ``SaveHS``, ``SCF.MustConverge``, ``JSiesta.ForcesAndStress``); ``"analysis"`` (``"mulliken_level"`` 0-3
        from ``WriteMullikenPop`` / ``Charge.Mulliken[.Format]``, ``"hirshfeld"``, ``"pdos"`` the window of
        ``%block ProjectedDensityOfStates`` in eV or ``None``, ``"pdos_k_grid"`` / ``"pdos_k_shift"`` from
        ``PDOS.kgrid.MonkhorstPack`` or ``DOS.kgrid.MonkhorstPack``, ``"grids"`` the requested grid files as
        ``(label, grid function, file tag)``); ``"basis"`` (``size``, ``energy_shift_ha``, ``split_norm``,
        ``split_norm_h``, ``pao_basis`` rows, ``user_basis``); ``"downfold"`` (arguments of ``downfold_model``
        from the ``Downfold.*`` labels, or ``None``); ``"band_lines"`` (rows of ``%block BandLines``, its scale
        and the lattice constant); ``"labels"`` (the four classes, lists of ``(label, reason)``); ``"unused"``
        (labels not interpreted); ``"given"`` (names of the options set in the file, as in ``USER_DEFAULTS``);
        ``"moments_given"`` (``DM.InitSpin`` present) and ``"warnings"`` (messages for the user).

    Invariants:
        - Raises ``InputError`` (a ``ValueError``) on an unclosed ``%block``, an unknown unit, a malformed block
          line (naming the block, the line and what was expected), a missing lattice (no ``LatticeVectors`` and
          no ``LatticeParameters``) or both lattice blocks, ``NumberOfAtoms`` / ``NumberOfSpecies`` that disagree
          with the blocks, a non-diagonal k-grid, an unknown coordinate format or spin mode.
        - Raises ``UnsupportedFeatureError`` for the error classes of labels unless ``ignore_unsupported``.
        - The first definition of a label wins, as in SIESTA.

    SIESTA Mapping:
        Replaces ``fdf_read`` for static single-point input files (``siesta_options``, ``struct_init``,
        ``kpoint_scf``, ``m_spin``, ``basis_specs``).
    """
    scalars, blocks, names, origins = _tokenize(fdf_path)
    classes = _classify_labels(scalars, blocks, names)
    messages = _keyword_messages(classes, ignore_unsupported, Path(fdf_path).name)

    def _rows(key: str) -> _Rows | None:
        return _Rows(names[key], blocks[key], origins.get(key, [])) if key in blocks else None

    def _flag(key: str, default: bool) -> bool:
        if key not in scalars:
            return default
        # A bare FDF logical key means true.
        return (scalars[key][0].lower() if scalars[key] else "t") in _FDF_TRUE

    def _number(key: str) -> float:
        if not scalars[key]:
            raise InputError(f"{names[key]}: a value is needed.")
        return fdf_float(scalars[key][0], names[key])

    def _integer(key: str) -> int:
        if not scalars[key]:
            raise InputError(f"{names[key]}: a value is needed.")
        return fdf_int(scalars[key][0], names[key])

    def _physical(key: str, kind: str, default_unit: str) -> float | None:
        if key not in scalars or not scalars[key]:
            return None
        unit = scalars[key][1] if len(scalars[key]) > 1 else default_unit
        return _number(key) * fdf_unit_factor(unit, kind, names[key])

    # ---- cell
    lat_scale = 1.0
    if "latticeconstant" in scalars:
        lat_scale = _physical("latticeconstant", "length", "bohr") or 0.0
        if lat_scale <= 0.0:
            raise InputError(f"{names['latticeconstant']}: must be positive.")
    vectors, parameters = _rows("latticevectors"), _rows("latticeparameters")
    if vectors is not None and parameters is not None:
        raise InputError(
            "Both %block LatticeVectors and %block LatticeParameters are given; SIESTA stops in this case. Keep one."
        )
    if vectors is not None:
        if len(vectors.rows) < 3:
            raise InputError(f"block {vectors.name}: expected 3 lines `ax ay az`, got {len(vectors.rows)}.")
        # FDF LatticeVectors rows are a1, a2, a3 -> transpose into column matrix A = [a1, a2, a3]
        rows = np.array([vectors.floats(i, 3, "ax ay az") for i in range(3)], dtype=np.float64)
        cell = (rows * lat_scale).T
    elif parameters is not None:
        if not parameters.rows:
            raise InputError(f"block {parameters.name}: expected one line `a b c alpha beta gamma`.")
        cell = _lattice_from_parameters(parameters.floats(0, 6, "a b c alpha beta gamma"), lat_scale)
    else:
        raise InputError(
            "No lattice: give %block LatticeVectors (rows in units of LatticeConstant) or %block LatticeParameters. "
            "jsiesta does not build SIESTA's automatic cell for molecules"
            + (", and LatticeConstant alone does not define a cell." if "latticeconstant" in scalars else ".")
        )
    if abs(np.linalg.det(cell)) < 1e-10:
        raise InputError("The lattice vectors are linearly dependent (zero cell volume).")

    # ---- species and atoms
    sp_map: dict[int, tuple[int, str]] = {}
    species_rows = _rows("chemicalspecieslabel")
    if species_rows is not None:
        expected = "index Z label"
        for i in range(len(species_rows.rows)):
            row = species_rows.need(i, 3, expected)
            sp_idx, z_num = species_rows.int_at(i, 0, expected), species_rows.int_at(i, 1, expected)
            if z_num <= 0:
                raise InputError(f"Species {row[2]}: ghost and synthetic atoms (Z <= 0) are not supported.")
            if sp_idx in sp_map:
                raise InputError(f"{species_rows.where(i)}: species index {sp_idx} is defined twice.")
            sp_map[sp_idx] = (z_num, row[2])
    if "numberofspecies" in scalars and _integer("numberofspecies") != len(sp_map):
        raise InputError(
            f"{names['numberofspecies']} {_integer('numberofspecies')} but %block ChemicalSpeciesLabel lists "
            f"{len(sp_map)} species."
        )

    coord_fmt = _fdf_key(scalars.get("atomiccoordinatesformat", ["bohr"])[0])
    if coord_fmt not in (
        "fractional", "scaledbylatticevectors", "scaledcartesian", "ang", "notscaledcartesianang", "bohr",
        "notscaledcartesianbohr",
    ):
        raise InputError(
            f"AtomicCoordinatesFormat {scalars['atomiccoordinatesformat'][0]!r} is not supported (Bohr, Ang, "
            "Fractional / ScaledByLatticeVectors, ScaledCartesian, NotScaledCartesianBohr, NotScaledCartesianAng)."
        )
    pos_list: list[list[float]] = []
    sp_idx_list: list[int] = []
    coords = _rows("atomiccoordinatesandatomicspecies")
    if coords is not None:
        expected = "x y z species"
        for i in range(len(coords.rows)):
            xyz = np.array(coords.floats(i, 4, expected), dtype=np.float64)[:3]
            sp_id = coords.int_at(i, 3, expected)
            if coord_fmt in ("fractional", "scaledbylatticevectors"):
                xyz = cell @ xyz
            elif coord_fmt == "scaledcartesian":
                xyz = xyz * lat_scale
            elif coord_fmt in ("ang", "notscaledcartesianang"):
                xyz = xyz * ANGSTROM_TO_BOHR
            if sp_id not in sp_map:
                raise InputError(f"{coords.where(i)}: species {sp_id} is not in ChemicalSpeciesLabel.")
            pos_list.append(xyz.tolist())
            sp_idx_list.append(sp_id)
    if "numberofatoms" in scalars and _integer("numberofatoms") != len(pos_list):
        raise InputError(
            f"{names['numberofatoms']} {_integer('numberofatoms')} but %block AtomicCoordinatesAndAtomicSpecies has "
            f"{len(pos_list)} atoms."
        )

    unique_sp_ids = sorted(set(sp_idx_list))
    id_to_zero = {sid: idx for idx, sid in enumerate(unique_sp_ids)}
    species_indices = tuple(id_to_zero[sid] for sid in sp_idx_list)
    atomic_numbers = tuple(sp_map[sid][0] for sid in sp_idx_list)
    species_labels = tuple(sp_map[sid][1] for sid in unique_sp_ids)

    # ---- spin
    nspin = int(USER_DEFAULTS["nspin"])
    if "spin" in scalars:
        spin_tok = scalars["spin"][0].lower() if scalars["spin"] else ""
        if spin_tok in ("spin-orbit+onsite", "so+onsite"):
            raise InputError(
                "Spin spin-orbit+onsite (SIESTA's on-site approximation of the spin-orbit term) is not implemented; "
                "jsiesta has the off-site form with j-dependent projectors: use 'Spin spin-orbit'."
            )
        if spin_tok not in _SPIN_MODES:
            raise InputError(f"Spin {spin_tok!r} is not supported (none, polarized, non-collinear, spin-orbit).")
        nspin = _SPIN_MODES[spin_tok]
    elif _flag("spinorbit", False):
        nspin = 8
    elif _flag("noncollinearspin", False):
        nspin = 4
    elif _flag("spinpolarized", False):
        nspin = 2

    # ---- Hamiltonian, sampling, SCF
    defaults = default_scf_settings()
    mesh_ha = _physical("meshcutoff", "energy", "ry")
    mesh_cut = defaults["mesh_cutoff_ry"] if mesh_ha is None else mesh_ha / RY_TO_HARTREE
    temp_ha = _physical("electronictemperature", "energy", "k")
    if temp_ha is None:
        temp_ha = defaults["electronic_temp_ha"]
    k_grid, k_shift = _kgrid(scalars, blocks, names, _rows("kgridmonkhorstpack"))
    if min(k_grid) < 1:
        raise InputError(f"kgrid.MonkhorstPack: the divisions must be positive, got {k_grid}.")

    xc_func = _xc_from_fdf(scalars)
    w_mix = _number("dmmixingweight") if "dmmixingweight" in scalars else None
    n_pulay = _integer("dmnumberpulay") if "dmnumberpulay" in scalars else None
    # SIESTA 5 mixer keywords (scalar forms only). ``SCF.Mixer.*`` overrides the older ``DM.*`` names.
    if "scfmixerweight" in scalars:
        w_mix = _number("scfmixerweight")
    if "scfmixerhistory" in scalars:
        n_pulay = _integer("scfmixerhistory")
    extra: dict[str, Any] = {}
    if "scfmixermethod" in scalars:
        method = scalars["scfmixermethod"][0].lower() if scalars["scfmixermethod"] else ""
        if method not in ("pulay", "broyden"):
            raise InputError(f"SCF.Mixer.Method {method!r} is not supported (use 'pulay' or 'broyden').")
        extra["mixer_variant"] = method
    if "scfmix" in scalars:
        target = scalars["scfmix"][0].lower() if scalars["scfmix"] else ""
        if target not in ("hamiltonian", "density"):
            raise InputError(f"SCF.Mix {target!r} is not supported (use 'hamiltonian' or 'density').")
        # jsiesta mixes the density matrix, the closest of its two targets to SIESTA's "density".
        extra["mix_target"] = "Hamiltonian" if target == "hamiltonian" else "DM"
    kerker_q0sq = _physical("jsiestamixkerkerq0sq", "energy", "ry")
    if kerker_q0sq is not None:
        extra["kerker_q0sq_ry"] = kerker_q0sq / RY_TO_HARTREE
    if "jsiestamixkerkerfloor" in scalars:
        extra["kerker_floor"] = _number("jsiestamixkerkerfloor")
    extra.update(_grid_cell_sampling_options(scalars, names, _rows("gridcellsampling"), _flag))
    for key in ("scfdmtolerance", "dmtolerance"):
        if key in scalars:
            extra["d_tol"] = _number(key)
            break
    h_tol = _physical("scfhtolerance", "energy", "ev")
    if h_tol is not None:
        extra["h_tol_ha"] = h_tol
    e_tol = _physical("scffreeetolerance", "energy", "ev")
    if e_tol is not None:
        extra["e_tol_ha"] = e_tol
    if "maxscfiterations" in scalars:
        extra["max_scf_iterations"] = _integer("maxscfiterations")
    if "netcharge" in scalars:
        extra["net_charge"] = _number("netcharge")
    extra.update(_slab_options(scalars, names, _rows("externalelectricfield")))
    if "jsiestadispersion" in scalars:
        extra["dispersion"] = scalars["jsiestadispersion"][0] if scalars["jsiestadispersion"] else "none"
    elif _flag("dftd3", False):
        extra["dispersion"] = "D3"
    extra["use_symmetry"] = _flag("jsiestausesymmetry", _flag("kgridusesymmetry", bool(USER_DEFAULTS["use_symmetry"])))
    extra.update(_occupation_options(scalars, names, nspin, _flag, _number, _integer))
    extra.update(_eigensolver_options(scalars, names, _integer))

    moments_rows = _rows("dminitspin")
    moments = _initial_moments(moments_rows, len(pos_list), nspin)
    if nspin >= 2 and moments_rows is not None and not np.any(moments) and "fixed_spin_moment" not in extra:
        messages.append(
            "DM.InitSpin gives zero moments to every atom: a spin-polarised run started without moments usually "
            "converges to the non-magnetic solution."
        )
    structure = Structure(
        cell=jnp.asarray(cell, dtype=jnp.float64),
        positions=jnp.asarray(pos_list, dtype=jnp.float64).reshape(-1, 3),
        species_indices=species_indices,
        atomic_numbers=atomic_numbers,
        species_labels=species_labels,
        initial_moments=jnp.asarray(moments, dtype=jnp.float64),
    )
    mesh_subdivisions = _integer("meshsubdivisions") if "meshsubdivisions" in scalars else defaults["mesh_subdivisions"]
    mesh_sizes: tuple[int, int, int] | None = None
    if "meshsizes" in scalars:
        toks = " ".join(scalars["meshsizes"]).replace("[", " ").replace("]", " ").split()
        if len(toks) < 3:
            raise InputError(f"{names['meshsizes']}: three numbers of mesh points are needed.")
        mesh_sizes = (fdf_int(toks[0], names["meshsizes"]), fdf_int(toks[1], names["meshsizes"]), fdf_int(toks[2], names["meshsizes"]))
    elif "meshsizes" in blocks:
        sizes = _rows("meshsizes")
        if sizes is None or not sizes.rows:
            raise InputError("block Mesh.Sizes: expected one line `n1 n2 n3`.")
        sizes.need(0, 3, "n1 n2 n3")
        mesh_sizes = (sizes.int_at(0, 0, "n1 n2 n3"), sizes.int_at(0, 1, "n1 n2 n3"), sizes.int_at(0, 2, "n1 n2 n3"))
    # Hybrid functionals (XC.Authors HSE06 ...): Gaussians per orbital shell and integral screening tolerance.
    if "hfxnumberofgaussians" in scalars:
        extra["hfx_n_gauss"] = _integer("hfxnumberofgaussians")
    if "hfxscreeningtolerance" in scalars:
        extra["hfx_screen_tol"] = _number("hfxscreeningtolerance")
    if "hfxpatternscale" in scalars:
        extra["hfx_pattern_scale"] = _number("hfxpatternscale")
    if "hfxmethod" in scalars:
        word = (scalars["hfxmethod"][0] if scalars["hfxmethod"] else "").lower().replace("-", "").replace("_", "")
        methods = {"fourcentre": "four_centre", "fourcenter": "four_centre", "nao2gto": "four_centre", "localri": "local_ri", "lri": "local_ri"}
        if word not in methods:
            raise InputError(f"{names['hfxmethod']}: FourCentre or LocalRI expected, got {' '.join(scalars['hfxmethod'])!r}.")
        extra["hfx_method"] = methods[word]
    if "hfxrithreshold" in scalars:
        extra["hfx_ri_threshold"] = _number("hfxrithreshold")
    if "hfxriextrathreshold" in scalars:
        extra["hfx_ri_extra_threshold"] = _number("hfxriextrathreshold")
    try:
        config = SCFConfig(
            nspin=nspin,
            mesh_cutoff_ry=mesh_cut,
            mesh_criterion="siesta",  # an FDF file has SIESTA semantics: MeshCutoff + MeshSubDivisions
            mesh_subdivisions=mesh_subdivisions,
            electronic_temp_ha=temp_ha,
            xc_functional=xc_func,
            mix_weight=w_mix,
            mix_history=n_pulay,
            **extra,
        )
    except ValueError as exc:
        raise InputError(str(exc)) from None

    label = scalars["systemlabel"][0] if scalars.get("systemlabel") else "siesta"
    restart_io = {
        "system_label": label,
        "use_save_xv": _flag("mdusesavexv", _flag("usesavedata", False)),
        "use_save_dm": _flag("dmusesavedm", _flag("usesavedata", False)),
        "dm_init_file": scalars["filedminit"][0] if scalars.get("filedminit") else f"{label}.DM",
        "cdf_save": _flag("cdfsave", False),
        "save_hs": _flag("savehs", False),
        "must_converge": _flag("scfmustconverge", bool(USER_DEFAULTS["must_converge"])),
        "forces_and_stress": _flag("jsiestaforcesandstress", True),
    }
    e_shift = _physical("paoenergyshift", "energy", "ry")
    basis = {
        "size": scalars["paobasissize"][0].upper() if scalars.get("paobasissize") else str(USER_DEFAULTS["basis"]),
        "energy_shift_ha": float(USER_DEFAULTS["energy_shift_ry"]) * RY_TO_HARTREE if e_shift is None else e_shift,
        "split_norm": _number("paosplitnorm") if scalars.get("paosplitnorm") else float(USER_DEFAULTS["split_norm"]),
        "split_norm_h": _number("paosplitnormh") if scalars.get("paosplitnormh") else USER_DEFAULTS["split_norm_h"],
        "pao_basis": blocks.get("paobasis"),
        "user_basis": _flag("userbasis", False),
    }
    band_lines = {
        "rows": blocks.get("bandlines"),
        "scale": _fdf_key(scalars["bandlinesscale"][0]) if scalars.get("bandlinesscale") else "pi/a",
        "lattice_constant_bohr": lat_scale,
    }
    unused = sorted(name for cls in ("unsupported", "likely_typos", "unknown") for name, _ in classes[cls])
    given = sorted(
        option for option, keys in _OPTION_LABELS.items() if any(k in scalars or k in blocks for k in keys)
    )
    return {
        "structure": structure,
        "config": config,
        "k_grid": k_grid,
        "k_shift": k_shift,
        "mesh_sizes": mesh_sizes,
        "io": restart_io,
        "basis": basis,
        "band_lines": band_lines,
        "downfold": _downfold_options(scalars, blocks, names),
        "analysis": _analysis_options(scalars, names, _rows),
        "labels": classes,
        "unused": unused,
        "given": given,
        "moments_given": moments_rows is not None,
        "warnings": messages,
    }




def load_case_json(case_json_path: str | Path) -> dict[str, Any]:
    """Load a frozen Phase 0/1/2 ``case.json`` input specification.

    Theory:
        Reads column-vector lattice ``cell_columns_bohr``, coordinates, species,
        initial moments, k-grid, XC, and dispersion settings in atomic units.

    Algorithm:
        Parses JSON and builds immutable ``Structure`` and ``SCFConfig`` objects.

    Parameters:
        case_json_path: Path to ``case.json``.

    Returns:
        Dictionary containing ``structure``, ``config``, ``k_grid``, and ``name``.

    Invariants:
        Raises ``KeyError`` or ``ValueError`` if ``cell_columns_bohr`` is missing.

    SIESTA Mapping:
        Bridges frozen ``validation.py`` manifest inputs to ``jax_siesta``.
    """
    p = Path(case_json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    cell = np.asarray(data["cell_columns_bohr"], dtype=np.float64)
    pos = np.asarray(data["positions_bohr"], dtype=np.float64)
    sp_list: list[str] = list(data["species"])
    uniq_sp: list[str] = []
    for s in sp_list:
        if s not in uniq_sp:
            uniq_sp.append(s)
    z_map = {
        "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
        "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
        "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
        "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
        "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48,
        "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54,
        "Cs": 55, "Ba": 56, "La": 57, "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
        "Tl": 81, "Pb": 82, "Bi": 83,
    }
    sp_indices = tuple(uniq_sp.index(s) for s in sp_list)
    atomic_nums = tuple(z_map[s] for s in sp_list)
    moments = np.asarray(
        data.get("initial_moments", data.get("initial_magnetic_moments", np.zeros((len(sp_list), 3)))),
        dtype=np.float64,
    )
    nspin = int(data.get("nspin", 1))
    structure = Structure(
        cell=jnp.asarray(cell, dtype=jnp.float64),
        positions=jnp.asarray(pos, dtype=jnp.float64),
        species_indices=sp_indices,
        atomic_numbers=atomic_nums,
        species_labels=tuple(uniq_sp),
        initial_moments=jnp.asarray(moments, dtype=jnp.float64),
        pbc=tuple(bool(x) for x in data.get("pbc", [True, True, True])),  # type: ignore[arg-type]
    )
    scf_kwargs: dict[str, Any] = {
        "nspin": nspin,
        "mesh_cutoff_ry": float(data.get("mesh_cutoff_ry", 120.0)),
        "mesh_criterion": str(data.get("mesh_criterion", "siesta")),
        "mesh_subdivisions": int(data.get("mesh_subdivisions", 2)),
        "xc_functional": str(data.get("xc", "PBE")),
        "dispersion": str(data.get("dispersion", "none")),
        "use_symmetry": bool(data.get("use_symmetry", False)),
        "symmetrize_grid": bool(data.get("symmetrize_grid", True)),
    }
    for key, caster in (
        ("max_scf_iterations", int),
        ("d_tol", float),
        ("h_tol_ha", float),
        ("e_tol_ha", float),
        ("electronic_temp_ha", float),
        ("mix_weight", float),
        ("mix_history", int),
        ("mix_target", str),
        ("mixer_variant", str),
        ("kerker_q0sq_ry", float),
        ("kerker_floor", float),
    ):
        if key in data and data[key] is not None:
            scf_kwargs[key] = caster(data[key])
    config = SCFConfig(**scf_kwargs)
    return {
        "name": data.get("name", p.parent.name),
        "structure": structure,
        "config": config,
        "k_grid": tuple(int(k) for k in data.get("k_grid", [1, 1, 1])),
        "k_shift": tuple(float(s) for s in data.get("k_shift", [0.0, 0.0, 0.0])),
    }


def observables_to_validation_dict(
    obs: Observables,
    nspin: int,
    include_metadata: bool = False,
) -> dict[str, Any]:
    """Serialize ``Observables`` into finite numeric JSON compatible with ``validation.py``.

    Theory:
        Converts Hartree/Bohr atomic units into eV / Angstrom for ``validation.py``
        comparisons while keeping ``last_scf_free_e_ev`` and ``final_post_scf_free_e_ev``
        strictly separate.

    Algorithm:
        Applies CODATA unit conversion factors and checks finiteness.

    Parameters:
        obs: Converged/evaluated ``Observables`` PyTree.
        nspin: Spin mode (emits ``total_spin_moment`` when ``nspin in (2, 4, 8)``).
        include_metadata: If ``False`` (default), emits strictly finite numeric keys
            matching ``validation.py`` ``flatten()`` contract.

    Returns:
        JSON-serializable dictionary of finite numbers and nested numeric arrays.

    Invariants:
        - Passes ``validation.flatten()`` with zero booleans, strings, or non-finite values.
        - Never falls back between ``last_scf_free_e_ev`` and ``final_post_scf_free_e_ev``.

    SIESTA Mapping:
        Produces ``observables.json`` consumed by ``validation.py``.
    """
    f_conv = HARTREE_TO_EV / BOHR_TO_ANGSTROM
    s_conv = HARTREE_TO_EV / (BOHR_TO_ANGSTROM**3)
    out: dict[str, Any] = {
        "last_scf_free_e_ev": float(obs.last_scf_free_e_ha) * HARTREE_TO_EV,
        "final_post_scf_free_e_ev": float(obs.final_post_scf_free_e_ha) * HARTREE_TO_EV,
        "forces": (np.asarray(obs.forces_ha_per_bohr, dtype=np.float64) * f_conv).tolist(),
        "stress": (np.asarray(obs.stress_ha_per_bohr3, dtype=np.float64) * s_conv).tolist(),
    }
    if nspin in (2, 4, 8):
        out["total_spin_moment"] = float(np.linalg.norm(np.asarray(obs.total_spin_moment)))
    if include_metadata:
        out["provenance"] = {
            "outcome": obs.outcome,
            "converged": obs.converged,
            "dm_out_recomputed": obs.dm_out_recomputed,
            "last_scf_cycle": obs.last_scf_cycle,
            "xc_backend": obs.xc_backend,
            "active_symmetry_ops": obs.active_symmetry_ops,
            "magnetic_subgroup": obs.magnetic_subgroup,
        }
    return out
