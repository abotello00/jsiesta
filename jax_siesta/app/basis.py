r"""Pseudopotential lookup and basis-set construction for SIESTA-style runs.

Theory:
    A SIESTA run names its species in ``ChemicalSpeciesLabel`` and expects one pseudopotential file per label.
    The basis of confined numerical atomic orbitals is either generated from the pseudopotential
    (``PAO.BasisSize``, ``PAO.EnergyShift``, ``PAO.SplitNorm`` or an explicit ``%block PAO.Basis``) or read from
    the ``.ion.xml`` file of an earlier SIESTA run (``User.Basis``).

Algorithm:
    ``find_pseudopotential`` searches ``<Label>.psml`` in the given directories and in ``SIESTA_PS_PATH``;
    ``parse_pao_basis_block`` turns the rows of ``%block PAO.Basis`` into ``SpeciesBasisSpec`` objects;
    ``build_species`` calls the native generator (``generate_species_from_psml``) or the ``.ion.xml`` reader
    (``PSMLBasisLoader``).

Invariants:
    - Only PSML pseudopotentials are accepted; a ``.psf`` or ``.vps`` file gives an error that says so.
    - A generated basis and its neutral-atom potential always come from the same atomic calculation.

SIESTA Mapping:
    ``basis_specs.f`` (reading of the basis keywords), ``atom.F`` (generation) and ``pseudopotential.f`` (file
    lookup).
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from jax_siesta.app.errors import InputError, JSiestaWarning
from jax_siesta.core.types import RY_TO_HARTREE, SpeciesData
from jax_siesta.species.pao_generator import (
    SOFT_DEFAULT_RI,
    SOFT_DEFAULT_V0_HA,
    ShellBasisSpec,
    SpeciesBasisSpec,
    charge_confinement_potential,
    generate_species_from_psml,
)
from jax_siesta.species.psml import PSMLBasisLoader, psml_relativistic_content

_L_LETTER = "spdfg"


def atomic_xc_name(xc_functional: str) -> str:
    """Functional used for the free-atom calculation that generates the basis.

    Theory:
        SIESTA generates the basis with the functional of the run. The radial atomic solver of jsiesta has the
        Perdew-Zunger and Perdew-Wang LDAs and PBE; other functionals (PBEsol, meta-GGAs, Libxc ids) use the PBE
        atom, which changes the basis functions slightly but not the functional of the crystal calculation.

    Algorithm:
        Name lookup.

    Parameters:
        xc_functional: ``SCFConfig.xc_functional``.

    Returns:
        ``"LDA_PZ"``, ``"LDA_PW92"`` or ``"PBE"``.

    Invariants:
        Never raises; unknown names map to ``"PBE"``.

    SIESTA Mapping:
        The functional passed to ``atom.F`` by ``basis_specs``.
    """
    key = xc_functional.strip().upper().replace("-", "_")
    if key in ("LDA", "LDA_PZ", "PZ", "CA"):
        return "LDA_PZ"
    if key in ("LDA_PW92", "PW92"):
        return "LDA_PW92"
    return "PBE"


def find_pseudopotential(label: str, search_dirs: list[Path] | tuple[Path, ...]) -> Path:
    """Locate ``<label>.psml`` for a species.

    Theory:
        SIESTA looks for the pseudopotential of each species label in the working directory and then in the
        directories of the ``SIESTA_PS_PATH`` environment variable.

    Algorithm:
        First match of ``<label>.psml`` over ``search_dirs`` followed by ``SIESTA_PS_PATH`` (colon-separated).

    Parameters:
        label: Species label of ``ChemicalSpeciesLabel``.
        search_dirs: Directories searched first, in order.

    Returns:
        Path of the PSML file.

    Invariants:
        Raises ``FileNotFoundError`` naming every directory searched; when a ``.psf``/``.vps`` file with that
        label exists the message says that only PSML is supported.

    SIESTA Mapping:
        ``pseudo_read`` in ``pseudopotential.f``.
    """
    dirs = [Path(d) for d in search_dirs]
    dirs += [Path(d) for d in os.environ.get("SIESTA_PS_PATH", "").split(os.pathsep) if d]
    for d in dirs:
        cand = d / f"{label}.psml"
        if cand.is_file():
            return cand
    legacy = [
        str(d / f"{label}{ext}") for d in dirs for ext in (".psf", ".vps") if (d / f"{label}{ext}").is_file()
    ]
    hint = (
        f" Found {', '.join(legacy)}: jsiesta reads PSML files only (PseudoDojo distributes them; SIESTA's psml "
        "tools convert other formats)."
        if legacy
        else ""
    )
    raise FileNotFoundError(
        f"No pseudopotential {label}.psml in {', '.join(str(d) for d in dirs) or 'any directory'}." + hint
    )


_INT_RE = re.compile(r"^[+-]?\d+$")
# fdf's is_value: digits with at most one dot and an optional integer exponent (e, E, d or D)
_VALUE_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
#: Basis types of SIESTA's ``PAO.BasisType`` other than ``split``; jsiesta generates the split basis only.
_OTHER_BASIS_TYPES = ("nodes", "nonodes", "splitgauss", "filteret")


def _is_int(tok: str) -> bool:
    """An fdf integer token."""
    return bool(_INT_RE.match(tok))


def _is_value(tok: str) -> bool:
    """An fdf number token (integer or real)."""
    return bool(_VALUE_RE.match(tok))


def _value(tok: str) -> float:
    """Number of an fdf value token (Fortran ``d`` exponents allowed)."""
    return float(tok.replace("d", "e").replace("D", "e"))


def parse_pao_basis_block(
    rows: list[list[str]],
    xc: str = "PBE",
    energy_shift_ha: float = 0.01 * RY_TO_HARTREE,
    split_norm: float = 0.15,
    split_norm_h: float | None = None,
) -> dict[str, SpeciesBasisSpec]:
    r"""Translate the rows of ``%block PAO.Basis`` into basis specifications, with SIESTA 5.4.2's grammar.

    Theory:
        Each species entry is a line ``Label n_shells [type] [ionic_charge]`` followed, per shell, by a header
        ``[n=<n>] <l> <n_zeta> [P [<n_pol>]] [E <V0 Ry> <ri Bohr>] [Q <Z e> [<lambda 1/Bohr> [<delta Bohr>]]]
        [S <split_norm>] [F <cutoff Ry>]`` (options in any order, letters in either case), a line of cut-off
        radii in Bohr and an optional line of scale factors. A radius 0 is automatic (``PAO.EnergyShift`` for the
        first zeta, the split norm for the others); a negative radius of a higher zeta is minus a fraction of the
        first zeta's radius; with fewer radii than zetas the last one is repeated. ``P`` adds perturbative
        polarisation orbitals of angular momentum ``l + 1`` built from the first zeta; ``E`` is the soft
        confinement of Junquera et al. (SIESTA 5 gives a shell without ``E`` 40 Ry from 0.9 of its radius);
        ``Q`` is the charge confinement :func:`~jax_siesta.species.pao_generator.charge_confinement_potential`
        (defaults lambda = 0, delta = 0.01 Bohr); ``S`` is the split norm of the shell. Without ``n=`` the shell
        takes the ground-state ``n`` of its ``l`` (refused by the generator when the pseudopotential has semicore
        states, as by SIESTA).

    Algorithm:
        Each line is split into fdf tokens (``=`` separates, as in libfdf). The options of a shell header are
        read left to right; the scale-factor line is recognised as SIESTA does, by a first token that is a real
        number (``1.0``, not ``1``): a line of integers after the radii is the next shell. Scale factors of 0 or
        less mean 1. ``F`` (the cut-off of a filteret basis) is accepted with a warning: in SIESTA's split basis it
        is recorded and has no effect on the orbitals (``atom.F``, ``SPLIT`` passes it to ``comBasis`` only).

    Parameters:
        rows: Token rows of the block (from ``tokenize_fdf`` / ``parse_fdf``).
        xc: Functional of the atomic calculation.
        energy_shift_ha: ``PAO.EnergyShift`` in Hartree for shells with automatic radii.
        split_norm: ``PAO.SplitNorm`` for shells with automatic inner radii.
        split_norm_h: ``PAO.SplitNormH``, used instead of ``split_norm`` for a hydrogen pseudopotential.

    Returns:
        Mapping from species label to ``SpeciesBasisSpec``.

    Invariants:
        Raises ``InputError`` (a ``ValueError``) for what SIESTA would refuse (missing values after an option, a
        negative first radius, a block that ends early) and for what jsiesta does not implement or SIESTA would
        silently change: a basis type other than ``split``, scale factors other than 1, a ``P`` that SIESTA turns
        into a non-perturbative polarisation shell (another shell of angular momentum ``l + 1`` in the block),
        ``Q`` with a charge outside [0, 100) e (SIESTA ignores it), unknown or repeated options, extra numbers.

    SIESTA Mapping:
        ``repaobasis`` in ``basis_specs.f`` (SIESTA 5.4.2); ``build_vsoft`` and ``SPLIT`` in ``atom.F`` for the
        meaning of ``E``, ``Q`` and the radii.
    """
    specs: dict[str, SpeciesBasisSpec] = {}
    lines = [" ".join(row).replace("=", " ").split() for row in rows]
    lines = [ln for ln in lines if ln]
    i = 0

    def fail(msg: str) -> InputError:
        return InputError(f"PAO.Basis: {msg}")

    while i < len(lines):
        head = lines[i]
        i += 1
        label = head[0]
        if len(head) < 2 or not _is_int(head[1]):
            raise fail(f"line {' '.join(head)!r}: expected 'Label n_shells [type] [ionic_charge]'.")
        n_shells = int(head[1])
        names = [t for t in head[2:] if not _is_value(t)]
        values = [_value(t) for t in head[2:] if _is_value(t)]
        if len(names) > 1 or len(values) > 1:
            raise fail(
                f"species {label}: expected 'Label n_shells [type] [ionic_charge]', got {' '.join(head)!r}."
            )
        if names and names[0].lower() != "split":
            what = (
                "is not implemented (jsiesta generates the split basis only)"
                if names[0].lower() in _OTHER_BASIS_TYPES
                else "is not a basis type"
            )
            raise fail(f"species {label}: basis type {names[0]!r} {what}.")
        charge = values[0] if values else 0.0
        if label in specs:
            raise fail(f"species {label} appears twice.")
        shells: list[ShellBasisSpec] = []
        polarised: list[
            tuple[int, int, int, float | None]
        ] = []  # (index, l, n_pol, split norm) of each P parent
        for _ in range(n_shells):
            if i >= len(lines):
                raise fail(f"species {label} declares {n_shells} shells but the block ends early.")
            sh = lines[i]
            i += 1
            where = f"species {label}, shell {' '.join(sh)!r}"
            if sh[0].lower() == "n" and len(sh) >= 4 and all(_is_int(t) for t in sh[1:4]):
                n_q, l_q, n_zeta = int(sh[1]), int(sh[2]), int(sh[3])
                j = 4
            elif len(sh) >= 2 and _is_int(sh[0]) and _is_int(sh[1]):
                n_q, l_q, n_zeta = 0, int(sh[0]), int(sh[1])
                j = 2
            else:
                raise fail(f"{where}: expected '[n=<n>] <l> <n_zeta> [options]'.")
            if n_zeta < 1 or l_q < 0 or n_q < 0 or (n_q and n_q <= l_q):
                raise fail(f"{where}: invalid n, l or number of zetas.")
            # a shell without E gets SIESTA 5's default soft confinement (PAO.SoftDefault)
            opts: dict[str, list[float]] = {}
            while j < len(sh):
                key = sh[j].upper()
                if key not in ("P", "E", "Q", "S", "F"):
                    raise fail(f"{where}: unexpected {sh[j]!r} (options are P, E, Q, S, F).")
                if key in opts:
                    raise fail(f"{where}: option {key} given twice.")
                j += 1
                args: list[float] = []
                n_max = {"P": 1, "E": 2, "Q": 3, "S": 1, "F": 1}[key]
                while (
                    j < len(sh) and len(args) < n_max and _is_value(sh[j]) and (key != "P" or _is_int(sh[j]))
                ):
                    args.append(_value(sh[j]))
                    j += 1
                need = {"P": 0, "E": 2, "Q": 1, "S": 1, "F": 1}[key]
                if len(args) < need:
                    expected = {"E": "V0 (Ry) and ri (Bohr)", "Q": "one to three numbers (Z, lambda, delta)",
                                "S": "the split norm", "F": "the filter cut-off"}[key]  # fmt: skip
                    raise fail(f"{where}: {key} needs {expected}.")
                opts[key] = args
            n_pol = int(opts["P"][0]) if opts.get("P") else 1
            if "P" in opts and n_pol < 1:
                raise fail(f"{where}: P needs at least one polarisation zeta.")
            v0_ry, ri = opts.get("E", [2.0 * SOFT_DEFAULT_V0_HA, SOFT_DEFAULT_RI])
            q_args = opts.get("Q", [])
            q_charge = q_args[0] if q_args else 0.0
            q_yukawa = q_args[1] if len(q_args) > 1 else 0.0
            q_width = q_args[2] if len(q_args) > 2 else 0.01
            try:
                charge_confinement_potential(np.zeros(1), q_charge, q_yukawa, q_width)
            except ValueError as exc:
                raise fail(f"{where}: {exc}") from None
            shell_split = opts["S"][0] if "S" in opts else None
            if "F" in opts:
                warnings.warn(
                    f"PAO.Basis, {where}: F (cut-off of the filteret basis type) has no effect in the split basis, in "
                    "jsiesta as in SIESTA.",
                    JSiestaWarning,
                    stacklevel=2,
                )
            if i >= len(lines):
                raise fail(f"{where}: the line of cut-off radii is missing.")
            rc_tokens = lines[i]
            i += 1
            if not all(_is_value(t) for t in rc_tokens):
                raise fail(f"{where}: expected the cut-off radii (Bohr), got {' '.join(rc_tokens)!r}.")
            rc_given = [_value(t) for t in rc_tokens]
            if len(rc_given) > n_zeta:
                raise fail(f"{where}: {len(rc_given)} cut-off radii for {n_zeta} zetas.")
            # with fewer radii than zetas SIESTA repeats the last one
            rcs = tuple(rc_given + [rc_given[-1]] * (n_zeta - len(rc_given)))
            if rcs[0] < 0.0:
                raise fail(
                    f"{where}: the first cut-off radius is negative (only higher zetas take a fraction)."
                )
            # optional scale factors: a line whose first token is a real number (fdf 'r'), as SIESTA decides
            if i < len(lines) and _is_value(lines[i][0]) and not _is_int(lines[i][0]):
                if not all(_is_value(t) for t in lines[i]) or len(lines[i]) > n_zeta:
                    raise fail(f"{where}: bad line of scale factors {' '.join(lines[i])!r}.")
                scale = [_value(t) for t in lines[i]]
                i += 1
                if any(abs(s - 1.0) > 1e-12 for s in scale if s > 0.0):  # SIESTA: a factor <= 0 means 1
                    raise fail(f"{where}: scale (contraction) factors other than 1 are not implemented.")
            shells.append(
                ShellBasisSpec(
                    n=n_q,
                    l=l_q,
                    n_zeta=n_zeta,
                    rc_list=None if all(rc == 0.0 for rc in rcs) else rcs,
                    v0_ha=v0_ry * RY_TO_HARTREE,
                    ri_bohr=ri,
                    split_norm=shell_split,
                    q_charge=q_charge,
                    q_yukawa=q_yukawa,
                    q_width=q_width,
                )
            )
            if "P" in opts:
                polarised.append((len(shells) - 1, l_q, n_pol, shell_split))
        seen = [(s.n, s.l) for s in shells if s.n]
        if len(set(seen)) != len(seen):
            raise fail(f"species {label}: a shell (n, l) appears twice.")
        out: list[ShellBasisSpec] = []
        for i_sh, sh_spec in enumerate(shells):
            out.append(sh_spec)
            pol = [p for p in polarised if p[0] == i_sh]
            if not pol:
                continue
            _, l_q, n_pol, shell_split = pol[0]
            # SIESTA (repaobasis) generates every polarisation orbital of the species non-perturbatively, as an
            # explicit shell, when the angular momentum of one has another shell in the block
            # (PAO.Polarization.NonPerturbative.Fallback)
            others = [s for s in shells if s.l == l_q + 1] + [
                p for p in polarised if p[1] == l_q and p[0] != i_sh
            ]
            if others:
                raise fail(
                    f"species {label}: 'P' on the l={l_q} shell with another l={l_q + 1} shell in the block: SIESTA "
                    "switches to non-perturbative polarisation there, which jsiesta does not implement. Write the "
                    f"polarisation shell explicitly ('n=<n> {l_q + 1} {n_pol}' with the parent's radii and E)."
                )
            out.append(
                ShellBasisSpec(
                    n=sh_spec.n,
                    l=l_q + 1,
                    n_zeta=n_pol,
                    is_polarization=True,
                    polarization_mode="perturbative",
                    parent_l=l_q,
                    split_norm=shell_split,  # POLgen splits with the parent shell's split norm
                )
            )
        shells = out
        specs[label] = SpeciesBasisSpec(
            symbol=label,
            shells=tuple(shells),
            ionic_charge=charge,
            xc=xc,
            energy_shift_ha=energy_shift_ha,
            split_norm=split_norm,
            split_norm_h=split_norm_h,
        )
    return specs


def build_species(
    label: str,
    psml_path: str | Path,
    basis: str | SpeciesBasisSpec = "DZP",
    xc: str = "PBE",
    energy_shift_ha: float = 0.01 * RY_TO_HARTREE,
    split_norm: float = 0.15,
    ion_path: str | Path | None = None,
    spin_orbit: bool = False,
) -> tuple[SpeciesData, dict[str, Any]]:
    """Build the pseudopotential and basis tables of one species.

    Theory:
        The species data hold the Kleinman-Bylander projectors, the neutral-atom potential and the confined
        orbitals. With ``ion_path`` the orbitals are those of a SIESTA run (same basis in both codes, the route
        used for the parity tests); otherwise they are generated from the pseudopotential by jsiesta's own atomic
        solver, which follows SIESTA's recipe (energy shift, split norm, perturbative polarisation) but is a
        separate implementation: radii and energies are close to SIESTA's, not identical. A spin-orbit run needs
        the ``j``-dependent (``lj``) projectors of a fully relativistic file, every other run a set without ``j``
        dependence; ``spin_orbit`` chooses, whatever the order of the sets in the file.

    Algorithm:
        ``PSMLBasisLoader.load_species`` with an ``.ion.xml`` file (``prefer_lj_projectors=spin_orbit``), else
        ``generate_species_from_psml`` (``spin_orbit``).

    Parameters:
        label: Species label (also the key of the species in the calculation).
        psml_path: PSML pseudopotential file.
        basis: Basis size (``"SZ"``, ``"DZP"``, ``"TZ2P"``...) or an explicit ``SpeciesBasisSpec``.
        xc: Functional of the atomic calculation (see ``atomic_xc_name``).
        energy_shift_ha: ``PAO.EnergyShift`` in Hartree (0.01 Ry, the default of SIESTA 5).
        split_norm: ``PAO.SplitNorm``.
        ion_path: SIESTA ``<Label>.ion.xml`` file with the basis to use instead of generating one.
        spin_orbit: Build the species for a spin-orbit run (``nspin`` 8).

    Returns:
        ``(species, info)``: ``info`` has ``"source"`` (``"generated"`` or the ion file), for a generated
        basis the generator's ``"shells"`` (radii and confined eigenvalues), ``"spin_orbit"`` (the argument),
        ``"relativistic"`` (``psml_relativistic_content`` of the file) and ``"build"`` (the arguments, so that
        ``Calculation.with_config`` can rebuild the species for another spin mode).

    Invariants:
        - ``species.symbol == label``.
        - An explicit specification must contain every occupied valence shell of the pseudopotential (SIESTA
          stops on a missing occupied shell, ``repaobasis``); otherwise ``InputError``. Errors of the generator
          about the specification (``ValueError``) are raised as ``InputError``.

    SIESTA Mapping:
        ``atom.F`` (generation) or ``read_ion`` (``User.Basis``).
    """
    common: dict[str, Any] = {
        "spin_orbit": bool(spin_orbit),
        "relativistic": psml_relativistic_content(psml_path),
        "build": {
            "label": label, "psml_path": psml_path, "basis": basis, "xc": xc, "energy_shift_ha": energy_shift_ha,
            "split_norm": split_norm, "ion_path": ion_path,
        },
    }
    if ion_path is not None:
        species = PSMLBasisLoader().load_species(
            label, str(psml_path), ion_path=str(ion_path), prefer_lj_projectors=bool(spin_orbit)
        )
        return replace(species, symbol=label), {"source": str(ion_path), **common}
    try:
        species, diag = generate_species_from_psml(
            psml_path, basis, xc=atomic_xc_name(xc), energy_shift_ha=energy_shift_ha, split_norm=split_norm,
            spin_orbit=bool(spin_orbit),
        )
    except ValueError as exc:
        if isinstance(basis, SpeciesBasisSpec) and not isinstance(exc, InputError):
            raise InputError(f"PAO.Basis, species {label}: {exc}") from exc
        raise
    if isinstance(basis, SpeciesBasisSpec):
        in_basis = {
            (int(d["n"]), int(d["l"])) for d in diag["shells"] if d.get("polarization_mode") != "perturbative"
        }
        occupied = [(int(n), int(lq)) for n, lq, occ in diag["atom_tables"]["shells_occ"] if float(occ) > 0.0]
        missing = [f"n={n} l={lq}" for n, lq in occupied if (n, lq) not in in_basis]
        if missing:
            raise InputError(
                f"PAO.Basis, species {label}: the occupied valence shell(s) {', '.join(missing)} of the "
                "pseudopotential are not in the block (SIESTA stops too: 'Missing occupied shell in PAO.Basis')."
            )
    return replace(species, symbol=label), {
        "source": "generated", "shells": diag["shells"], "projector_set": diag["projector_set"], **common,
    }


SPIN_ORBIT_PREFIX = "spin-orbit projectors: "


def projector_summary(species: SpeciesData, nspin: int) -> str:
    """One phrase saying which Kleinman-Bylander projectors a species uses in a run with ``nspin``.

    Theory:
        Spin-orbit coupling comes only from ``j``-dependent (``lj``) projectors; a species without them has no
        spin-orbit coupling even in an ``nspin`` 8 run, and ``lj`` projectors in a run without spin-orbit are
        averaged over ``j`` (weights :math:`(2j+1)/(2(2l+1))`).

    Algorithm:
        Looks at ``species.kb_j2``.

    Parameters:
        species: Species tables.
        nspin: Spin mode of the run.

    Returns:
        Text such as ``"j-dependent (lj), spin-orbit coupling included"``.

    Invariants:
        Says ``NO spin-orbit coupling`` for an ``nspin`` 8 run exactly when the species has no ``j``-dependent
        projector.

    SIESTA Mapping:
        The ``Using lj projectors in PSML file`` / ``Using scalar-relativistic projectors`` lines of ``atom.F``.
    """
    has_j = any(int(j2) > 0 for j2 in species.kb_j2)
    if nspin == 8:
        return (
            "j-dependent (lj), spin-orbit coupling included" if has_j
            else "without j dependence: NO spin-orbit coupling for this species"
        )  # fmt: skip
    return "j-dependent (lj), averaged over j (no spin-orbit in this run)" if has_j else "without j dependence"


def spin_orbit_messages(
    species: dict[str, SpeciesData], nspin: int, basis_info: dict[str, dict[str, Any]] | None = None
) -> list[str]:
    """Check that the projectors of the species can honour the spin mode; warnings for what is honoured partly.

    Theory:
        Off-site spin-orbit coupling (SIESTA's default ``Spin spin-orbit``, the only one jsiesta has) is the
        ``j`` dependence of the Kleinman-Bylander projectors. Without any ``j``-dependent projector an ``nspin``
        8 run would be a non-collinear run under another name. A scalar-relativistic file among fully
        relativistic ones gives that species no spin-orbit coupling, which is acceptable for light elements.

    Algorithm:
        For ``nspin`` 8: a species without ``j``-dependent projectors is an error when its file is fully
        relativistic (it has spin-orbit information jsiesta does not use: no ``lj`` projectors, or a species built
        for another spin mode) and a warning when the file is scalar-relativistic; no species with ``j``-dependent
        projectors at all is an error that names the files. Without spin-orbit, a species with ``lj`` projectors
        (averaged over ``j``) gives a warning saying where SIESTA differs.

    Parameters:
        species: Species of the calculation by label.
        nspin: Spin mode.
        basis_info: ``Calculation.info["basis"]`` (``build_species`` records ``"relativistic"``,
            ``"spin_orbit"`` and ``"pseudopotential"``); species without an entry are judged by their tables.

    Returns:
        Warning lines, each starting with ``SPIN_ORBIT_PREFIX``.

    Invariants:
        Raises ``InputError`` when an ``nspin`` 8 run cannot have spin-orbit coupling for a species whose file
        provides it, or for any species.

    SIESTA Mapping:
        SIESTA (``get_psml_kbprojs`` in ``atom.F``) stops with ``The PSML file does not contain lj projs`` for any
        species without ``lj`` projectors in an off-site spin-orbit run, scalar-relativistic files included (when
        it builds the projectors from semilocal potentials instead, a scalar-relativistic file gives ``lj``
        projectors without splitting, i.e. no spin-orbit coupling for that species). Without spin-orbit it stops
        for a file with only ``lj`` projectors (``generation of scalar-relativistic part is not available
        yet``); jsiesta averages them over ``j``.
    """
    info = basis_info or {}

    def where(lbl: str) -> str:
        path = info.get(lbl, {}).get("pseudopotential") or info.get(lbl, {}).get("build", {}).get("psml_path")
        return f"{lbl} ({path})" if path else lbl

    with_j = [lbl for lbl, sp in species.items() if any(int(j2) > 0 for j2 in sp.kb_j2)]
    messages: list[str] = []
    if nspin == 8:
        errors: list[str] = []
        scalar_only: list[str] = []
        for lbl in (lbl for lbl in species if lbl not in with_j):
            rel = info.get(lbl, {}).get("relativistic") or {}
            if rel.get("has_lj_projectors"):
                errors.append(
                    f"{where(lbl)}: the file has lj projectors but the species was built for a run without "
                    "spin-orbit; build the calculation with nspin=8 (Spin spin-orbit)"
                )
            elif rel.get("fully_relativistic"):
                errors.append(
                    f"{where(lbl)}: the file is fully relativistic but has no lj projectors (projector sets: "
                    f"{', '.join(rel.get('projector_sets', ())) or 'none'}); jsiesta takes spin-orbit coupling only "
                    "from lj projectors, it does not build them from semilocal potentials or from a spin_orbit set"
                )
            else:
                scalar_only.append(lbl)
        if errors:
            raise InputError("Spin spin-orbit cannot be honoured:\n  " + "\n  ".join(errors))
        if not with_j:
            raise InputError(
                "Spin spin-orbit cannot be honoured: no species has j-dependent (lj) projectors, so the run would be "
                "a non-collinear one without spin-orbit coupling. Use fully relativistic PSML files with lj "
                "projectors (e.g. PseudoDojo nc-fr) for " + ", ".join(where(lbl) for lbl in species) + "."
            )
        for lbl in scalar_only:
            messages.append(
                f"{SPIN_ORBIT_PREFIX}{where(lbl)} has no j-dependent projectors (scalar-relativistic file): it "
                "enters without spin-orbit coupling, a fair approximation for light elements only. SIESTA 5.4.2 "
                "stops here (it needs lj projectors for every species); use a fully relativistic file to include it."
            )
    else:
        for lbl in with_j:
            rel = info.get(lbl, {}).get("relativistic") or {}
            scalar_sets = [s for s in rel.get("projector_sets", ()) if s not in ("lj", "spin_orbit", "spin_difference")]
            if info.get(lbl, {}).get("source") not in (None, "generated"):
                messages.append(
                    f"{SPIN_ORBIT_PREFIX}{where(lbl)}: the .ion.xml file holds lj projectors (written by a spin-orbit "
                    "run); without spin-orbit they are averaged over j with weights (2j+1)/(2(2l+1))"
                )
            elif scalar_sets:
                messages.append(
                    f"{SPIN_ORBIT_PREFIX}{where(lbl)} was built for spin-orbit: its lj projectors are averaged over j "
                    f"instead of using the file's {scalar_sets[0]} set as SIESTA does; rebuild the species for this "
                    "spin mode"
                )
            else:
                messages.append(
                    f"{SPIN_ORBIT_PREFIX}{where(lbl)}: the file has only j-dependent (lj) projectors; without "
                    "spin-orbit they are averaged over j with weights (2j+1)/(2(2l+1)) (the spin-independent part of "
                    "the fully relativistic operator). SIESTA 5.4.2 stops for such a file without Spin spin-orbit."
                )
    return messages


def describe_species(species: SpeciesData, nspin: int | None = None) -> list[str]:
    """Text lines describing the basis and projectors of a species (label, charge, shells with cut-off radii).

    Theory:
        The quality of a numerical-orbital calculation is set by the number of radial functions per angular
        momentum and by their cut-off radii, so a run should show them; whether spin-orbit coupling is in the
        projectors too.

    Algorithm:
        Formats ``pao_n``, ``pao_l``, ``pao_zeta`` and ``pao_rcut``, counts the projectors per ``l`` and, with
        ``nspin``, adds ``projector_summary``.

    Parameters:
        species: Species tables.
        nspin: Spin mode of the run; ``None`` leaves the projector kind out.

    Returns:
        Lines without trailing newlines.

    Invariants:
        One line per radial orbital shell.

    SIESTA Mapping:
        The ``<basis_specs>`` and ``atom:`` sections of a SIESTA output.
    """
    n_orb = sum(2 * l_q + 1 for l_q in species.pao_l)
    lines = [
        f"  {species.symbol}: Z = {species.atomic_number}, valence charge = {species.valence_charge:.2f}, "
        f"{len(species.pao_l)} radial functions, {n_orb} orbitals per atom"
        + (", core correction" if species.has_nlcc else "")
    ]
    for n_q, l_q, zeta, rc in zip(
        species.pao_n, species.pao_l, species.pao_zeta, species.pao_rcut, strict=True
    ):
        lines.append(f"      n={n_q} {_L_LETTER[l_q]}  zeta {zeta}   rc = {rc:8.4f} Bohr")
    kb = ", ".join(f"{species.kb_l.count(l_q)} {_L_LETTER[l_q]}" for l_q in sorted(set(species.kb_l)))
    lines.append(f"      Kleinman-Bylander projectors: {kb}")
    if nspin is not None:
        lines.append(f"      projectors: {projector_summary(species, nspin)}")
    return lines


__all__ = [
    "SPIN_ORBIT_PREFIX",
    "atomic_xc_name",
    "build_species",
    "describe_species",
    "find_pseudopotential",
    "parse_pao_basis_block",
    "projector_summary",
    "spin_orbit_messages",
]
