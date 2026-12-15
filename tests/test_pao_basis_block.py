"""``%block PAO.Basis`` with SIESTA 5.4.2's grammar, the charge confinement ``Q``, and the generator against SIESTA (D-092).

The grammar is that of ``repaobasis`` (``basis_specs.f``): ``[n=<n>] <l> <n_zeta>`` followed by the options
``P [n]``, ``E V0 ri``, ``Q Z [lambda [delta]]``, ``S split_norm`` and ``F cutoff`` in any order, a line of radii
(the last one repeated for missing zetas) and an optional line of scale factors (recognised by a real first token).
What SIESTA would refuse, and what jsiesta does not implement, is an ``InputError``. The charge confinement is
``-Z e^{-lambda r} / sqrt(r^2 + delta^2)`` Ry (``build_vsoft`` in ``atom.F``), applied to the first zeta and
inherited by the split zetas and the perturbative polarisation orbital.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from jax_siesta.app.basis import build_species, parse_pao_basis_block
from jax_siesta.app.errors import InputError, JSiestaWarning
from jax_siesta.core.types import RY_TO_HARTREE
from jax_siesta.species.pao_generator import (
    ShellBasisSpec,
    SpeciesBasisSpec,
    charge_confinement_potential,
    generate_species_from_psml,
)

PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"
_SI_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "psml" / "Si.psml"  # the file of test_basis_grad.py


def _rows(text: str) -> list[list[str]]:
    """Token rows of a block body as ``parse_fdf`` gives them (comments removed)."""
    return [ln.split("#")[0].split() for ln in text.strip().splitlines() if ln.split("#")[0].strip()]


def _shells(spec: SpeciesBasisSpec) -> list[tuple]:
    return [
        (s.n, s.l, s.n_zeta, s.rc_list, s.is_polarization, s.split_norm, s.q_charge, s.q_yukawa, s.q_width)
        for s in spec.shells
    ]


# --------------------------------------------------------------------------------------------------------------------
# Grammar: SIESTA's own example blocks
# --------------------------------------------------------------------------------------------------------------------

#: Tests/00.BasisSets/charge_confinement.fdf of SIESTA 5.4.2
_SIESTA_CHARGE_CONFINEMENT = """
O    3
n=2   0   3   E   50. 8.0
    8.0   3.5   2.0
n=2   1   3   Q   0.0 0.0 0.1  E   10. 8.0
    8.0   3.5   2.0
n=3   2   1   E   50. 9.0 Q  8.5 0.4
    8.0
H    2
n=1   0   3   E   50. 8.0
    8.0   3.5   2.0
n=2   1   1   E   50. 9.0 Q  5.5 0.5
    8.0
"""


def test_siesta_charge_confinement_example() -> None:
    """Q with one, two and three numbers, after or before E; defaults lambda = 0 and delta = 0.01 Bohr."""
    specs = parse_pao_basis_block(_rows(_SIESTA_CHARGE_CONFINEMENT))
    assert _shells(specs["O"]) == [
        (2, 0, 3, (8.0, 3.5, 2.0), False, None, 0.0, 0.0, 0.01),
        (2, 1, 3, (8.0, 3.5, 2.0), False, None, 0.0, 0.0, 0.1),
        (3, 2, 1, (8.0,), False, None, 8.5, 0.4, 0.01),
    ]
    assert _shells(specs["H"])[1] == (2, 1, 1, (8.0,), False, None, 5.5, 0.5, 0.01)
    o_3d = specs["O"].shells[2]
    assert o_3d.v0_ha == pytest.approx(50.0 * RY_TO_HARTREE) and o_3d.ri_bohr == 9.0
    one = parse_pao_basis_block(_rows("X 1\n n=2 1 1 q 3.0\n 6.0"))["X"].shells[0]
    assert (one.q_charge, one.q_yukawa, one.q_width) == (3.0, 0.0, 0.01)


def test_siesta_example_blocks_without_n_mixed_radii_and_scale_lines() -> None:
    """Examples/Fe (no ``n=``, radius 0 for the split zeta, an integer line that is the next shell), custom_softbasis
    (S, ``P 2``, fractional inner radius, a scale line of ones) and a scale factor 0 (SIESTA: 1)."""
    fe = parse_pao_basis_block(_rows("Fe 2\n 0 2 P\n 6.0 0.0\n 2 2\n 0.0 0.0"))["Fe"]
    assert [(s.n, s.l, s.n_zeta, s.rc_list, s.is_polarization) for s in fe.shells] == [
        (0, 0, 2, (6.0, 0.0), False), (0, 1, 1, None, True), (0, 2, 2, None, False)
    ]  # fmt: skip
    soft = parse_pao_basis_block(
        _rows("H 1 0.00\n n=1 0 2 S 0.35 P 2 E 30.0 -0.5 # Split norm, fractional r_inner\n 8.34 0.0\n 1.0 1.0")
    )["H"]
    assert _shells(soft) == [
        (1, 0, 2, (8.34, 0.0), False, 0.35, 0.0, 0.0, 0.01),
        (1, 1, 2, None, True, 0.35, 0.0, 0.0, 0.01),  # the polarisation orbital splits with its parent's norm
    ]
    assert soft.shells[0].ri_bohr == -0.5 and soft.ionic_charge == 0.0
    spaced = parse_pao_basis_block(_rows("Si 1 split -0.2\n n = 3 0 2\n 5.0\n 0.0"))["Si"]
    assert spaced.ionic_charge == -0.2 and spaced.shells[0].rc_list == (5.0, 5.0)  # last radius repeated
    # SIESTA 5's default soft confinement for a shell without E: 40 Ry from 0.9 of the radius
    assert spaced.shells[0].v0_ha == pytest.approx(40.0 * RY_TO_HARTREE) and spaced.shells[0].ri_bohr == -0.9


def test_split_norm_h_reaches_the_species() -> None:
    spec = parse_pao_basis_block(_rows("H 1\n 0 2\n 0.0 0.0"), split_norm=0.15, split_norm_h=0.30)["H"]
    assert (spec.split_norm, spec.split_norm_h) == (0.15, 0.30)


def test_filter_option_warns() -> None:
    """``F``: the filteret cut-off, recorded and unused by SIESTA's split basis; accepted with a warning."""
    with pytest.warns(JSiestaWarning, match="no effect in the split basis"):
        spec = parse_pao_basis_block(_rows("O 1\n n=2 1 1 F 100.0\n 0.0"))["O"]
    assert spec.shells[0].n_zeta == 1


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ("O 1 filteret\n n=2 0 1\n 0.0", "not implemented"),
        ("O 1 nodes\n n=2 0 1\n 0.0", "not implemented"),
        ("O 1 sideways\n n=2 0 1\n 0.0", "not a basis type"),
        ("O 1 0.1 0.2\n n=2 0 1\n 0.0", "ionic_charge"),
        ("O 1\n n=2 0 1 Z 3.0\n 0.0", "unexpected 'Z'"),
        ("O 1\n n=2 0 1 Q\n 0.0", "Q needs"),
        ("O 1\n n=2 0 1 Q 1.0 0.1 0.1 0.1\n 0.0", "unexpected"),
        ("O 1\n n=2 0 1 E 40.0\n 0.0", "E needs"),
        ("O 1\n n=2 0 1 S\n 0.0", "S needs"),
        ("O 1\n n=2 0 1 F\n 0.0", "F needs"),
        ("O 1\n n=2 0 1 E 4 1 E 5 1\n 0.0", "given twice"),
        ("O 1\n n=2 0 1 Q 100.0\n 0.0", r"\[0, 100\)"),
        ("O 1\n n=2 0 1 Q -1.0\n 0.0", r"\[0, 100\)"),
        ("O 1\n n=2 0 1 Q 1.0 -0.1\n 0.0", "must not be negative"),
        ("O 1\n n=2 0 1\n 5.0 4.0", "2 cut-off radii for 1 zetas"),
        ("O 1\n n=2 0 2\n -5.0 4.0", "first cut-off radius is negative"),
        ("O 1\n n=2 0 2\n 5.0 4.0\n 0.9 1.0", "scale"),
        ("O 2\n n=2 0 1\n 5.0", "block ends early"),
        ("O 1\n n=2 0 1\n", "radii is missing"),
        ("O 1\n n=2 0 1\n 0.0\nO 1\n n=2 0 1\n 0.0", "appears twice"),
        ("O 2\n n=2 0 1\n 0.0\n n=2 0 1\n 0.0", "appears twice"),
        ("O 2\n n=2 0 1 P\n 0.0\n n=3 1 1\n 5.0", "non-perturbative"),
        ("Sr 2\n n=4 0 1 P\n 0.0\n n=5 0 1 P\n 0.0", "non-perturbative"),
        ("O 1\n n=2 0 0\n 0.0", "invalid n, l"),
        ("O 1\n two 0 1\n 0.0", r"\[n=<n>\]"),
    ],
)
def test_block_errors(block: str, match: str) -> None:
    """What SIESTA refuses, ignores silently, or turns into something jsiesta does not generate is an ``InputError``."""
    with pytest.raises(InputError, match=match):
        parse_pao_basis_block(_rows(block))


def test_generator_level_errors() -> None:
    """Errors that need the pseudopotential: ``n`` omitted with semicore states, a missing occupied shell, a split
    radius beyond the first one, two identical radii (all stop SIESTA too)."""
    sr_psml = PSEUDOS / "Sr.psml"
    o_psml = PSEUDOS / "O.psml"
    sr = parse_pao_basis_block(_rows("Sr 3\n 0 1\n 0.0\n 1 1\n 0.0\n 0 1\n 0.0"))["Sr"]
    with pytest.raises(InputError, match="semicore"):
        build_species("Sr", sr_psml, sr)
    with pytest.raises(InputError, match="occupied valence shell"):
        build_species("O", o_psml, parse_pao_basis_block(_rows("O 1\n n=2 0 1\n 0.0"))["O"])
    with pytest.raises(InputError, match="exceeds that of the first zeta"):
        build_species("O", o_psml, parse_pao_basis_block(_rows("O 2\n n=2 0 2\n 4.0 4.5\n n=2 1 1\n 0.0"))["O"])
    with pytest.raises(InputError, match="radius of another zeta"):
        build_species("O", o_psml, parse_pao_basis_block(_rows("O 2\n n=2 0 3\n 4.0 3.0 3.0\n n=2 1 1\n 0.0"))["O"])
    pert_q = SpeciesBasisSpec(
        "O",
        (
            ShellBasisSpec(n=2, l=0, n_zeta=1),
            ShellBasisSpec(n=2, l=1, n_zeta=1),
            ShellBasisSpec(n=2, l=2, n_zeta=1, is_polarization=True, polarization_mode="perturbative", q_charge=1.0),
        ),
    )
    with pytest.raises(ValueError, match="charge confinement of its parent"):
        generate_species_from_psml(o_psml, pert_q)


# --------------------------------------------------------------------------------------------------------------------
# Charge confinement: the potential and its effect, checked independently of SIESTA
# --------------------------------------------------------------------------------------------------------------------


def test_charge_confinement_potential_formula() -> None:
    """V_Q = -Z e^{-lambda r} / (2 sqrt(r^2 + delta^2)) Ha; Coulomb tail -Z/(2r) for lambda = 0; finite at r = 0."""
    r = np.array([0.0, 0.5, 2.0, 7.0])
    v = charge_confinement_potential(r, 3.0, 0.4, 0.2)
    assert v == pytest.approx(-1.5 * np.exp(-0.4 * r) / np.sqrt(r**2 + 0.04), rel=1e-15)
    far = charge_confinement_potential(np.array([50.0]), 2.0, 0.0, 0.01)
    assert far[0] == pytest.approx(-1.0 / 50.0, rel=1e-7)
    assert np.all(charge_confinement_potential(r, 0.0, 0.0, 0.01) == 0.0)
    assert np.isfinite(charge_confinement_potential(r, 1.0, 0.0, 0.0)).all()


def test_charge_confinement_enters_the_hamiltonian_at_first_order() -> None:
    """Hellmann-Feynman: d eps / dZ at Z = 0 is the expectation value of V_Q / Z in the unconfined-by-Q orbital.

    The confined O 3d orbital (rc 6 Bohr), eigenvalues at Z = 0, h and 2 h; the slope (4 D(h) - D(2h)) / (2 h)
    removes the quadratic term. With h = 0.1 the measured agreement is 1.6e-4 relative (tolerance 2e-3): sign,
    Rydberg-to-Hartree factor and radial weight of the potential are those of the formula. Smaller steps are limited
    by the eigenvalues of the generator's bisection (``eigh_tridiagonal``), accurate to about 1e-6 Ha on SIESTA's
    grid: with h = 1e-3 the slope is 1.8 % off, with h = 0.02 0.13 %.
    """
    o_psml = PSEUDOS / "O.psml"

    def species(q: float) -> tuple:
        spec = SpeciesBasisSpec(
            "O",
            (
                ShellBasisSpec(n=2, l=0, n_zeta=1),
                ShellBasisSpec(n=2, l=1, n_zeta=1),
                ShellBasisSpec(n=3, l=2, n_zeta=1, rc_list=(6.0,), q_charge=q, q_yukawa=0.4, q_width=0.3),
            ),
        )
        sp, diag = generate_species_from_psml(o_psml, spec)
        eps = next(d["energy_ha"] for d in diag["shells"] if d["l"] == 2)
        return sp, eps

    h = 0.1
    sp0, e0 = species(0.0)
    e1 = species(h)[1]
    e2 = species(2.0 * h)[1]
    slope = (4.0 * (e1 - e0) - (e2 - e0)) / (2.0 * h)
    r = np.asarray(sp0.pao_r)
    rad = np.asarray(sp0.pao_values[list(sp0.pao_l).index(2)])
    expect = float(np.trapezoid(rad**2 * r**2 * charge_confinement_potential(r, 1.0, 0.4, 0.3), r))
    assert expect < 0.0
    assert slope == pytest.approx(expect, rel=2e-3)


def test_charge_confinement_is_inherited_by_split_and_polarisation_orbitals() -> None:
    """Q of a shell changes its split zetas (a parabolic split of the first) and its perturbative polarisation orbital,
    which takes the parent's confinement; the other shells do not change."""
    o_psml = PSEUDOS / "O.psml"
    base = "O 2\n n=2 0 1\n 0.0\n n=2 1 2 P E 20.0 -0.85 {q}\n 5.5 0.0"
    sp0, d0 = build_species("O", o_psml, parse_pao_basis_block(_rows(base.format(q="")))["O"])
    sp1, d1 = build_species("O", o_psml, parse_pao_basis_block(_rows(base.format(q="Q 2.0 0.3 0.2")))["O"])
    values0, values1 = np.asarray(sp0.pao_values), np.asarray(sp1.pao_values)
    changes = [float(np.max(np.abs(a - b))) for a, b in zip(values0, values1, strict=True)]
    assert sp1.pao_l == (0, 1, 1, 2)
    assert changes[0] == 0.0 and min(changes[1:]) > 1e-3
    pol = next(d for d in d1["shells"] if d.get("polarization_mode") == "perturbative")
    assert (pol["q_charge"], pol["q_yukawa"], pol["q_width"]) == (2.0, 0.3, 0.2)


# --------------------------------------------------------------------------------------------------------------------
# Against SIESTA 5.4.2: each code generates its own basis from the same block (frozen references, D-092)
# --------------------------------------------------------------------------------------------------------------------

_WATER = " 0.000  0.000  0.000  1\n 0.800  0.600  0.000  2\n-0.757  0.586  0.050  2\n"
_SRO = " 0.000 0.000 0.000 1\n 2.000 0.000 0.000 2\n"
_SRO_BLOCK = """Sr 4
n=4 0 1
 0.0
n=4 1 1
 0.0
n=5 0 2 E 40 -0.9
 0.0 0.0
n=5 1 1 E 20.0 -0.8 Q 3.0 0.5 0.2
 7.5
O 2
n=2 0 2
 0.0 0.0
n=2 1 2
 0.0 0.0"""
_ANION_BLOCK = """O 3 -0.5
n=2 0 2 S 0.2
  0.0 0.0
n=2 1 2 P Q 2.0 0.3 0.2 E 20.0 -0.85
  5.5 -0.6
n=3 0 1 E 40.0 -0.9 Q 4.0 0.0 0.5
  7.0
H 1
n=1 0 2 P
  0.0 0.0"""

#: case -> (species, coordinates, cubic box in Ang, block with Q). Measured (each code its
#: own basis, SIESTA's mesh; Q - no Q is the effect of the charge confinement on the total energy and the forces):
#:
#: =========  =====================  ======================  ==================  ==========================
#: case       max abs dR, all orbitals  E_j - E_S with / w/o Q  dE(Q) S / j - S     dF(Q) j - S (eV/Ang)
#: =========  =====================  ======================  ==================  ==========================
#: h2o        2.9e-5 (O 2s zeta 3)   +1.77 / +1.83 meV       -821.26 / -0.06 meV  5e-5
#: anion      2.5e-5 (O 2s zeta 2)   +2.30 / +2.12 meV       +1707.55 / +0.18 meV 1.4e-4
#: sro        1.4e-4 (Sr 4p)         -14.73 / -14.79 meV     +297.51 / +0.06 meV  1.1e-3
#: =========  =====================  ======================  ==================  ==========================
#:
#: With SIESTA's own tables (User.Basis) the totals are +1.79, +2.27 and -10.58 meV and the forces differ from SIESTA's
#: by the same 4.2e-2 (H2O) and 6.5e-2 eV/Ang (SrO) as with the generated basis: those are the code's floor for these
#: molecules, not the generator's. The generated Sr changes the SrO energy by 4.2 meV against SIESTA's tables, with
#: or without Q (not traced; the Sr 4p semicore orbital differs most, 1.4e-4).
_SIESTA_CASES: dict[str, tuple] = {
    "h2o": ([(8, "O"), (1, "H")], _WATER, 10.0, _SIESTA_CHARGE_CONFINEMENT.strip()),
    "anion": ([(8, "O"), (1, "H")], _WATER, 10.0, _ANION_BLOCK),
    "sro": ([(38, "Sr"), (8, "O")], _SRO, 12.0, _SRO_BLOCK),
}
_TOL = {  # orbital max |dR|, |dE(Q)_j - dE(Q)_S| (meV), max |dF(Q)_j - dF(Q)_S| (eV/Ang): about 3 x measured
    "h2o": (1e-4, 0.3, 3e-4),
    "anion": (1e-4, 0.6, 5e-4),
    "sro": (3e-4, 0.3, 3e-3),
}


def _without_q(block: str) -> str:
    """The block with every Q option removed."""
    import re

    return "\n".join(re.sub(r"\s[Qq](\s+[-+0-9.eEdD]+){1,3}(?=\s|$)", "", ln) for ln in block.splitlines())


def _case_fdf(label: str, species: list, coords: str, box: float, block: str) -> str:
    spl = "\n".join(f" {i + 1} {z} {s}" for i, (z, s) in enumerate(species))
    return (
        f"SystemLabel {label}\nNumberOfAtoms {len(coords.strip().splitlines())}\nNumberOfSpecies {len(species)}\n"
        f"%block ChemicalSpeciesLabel\n{spl}\n%endblock ChemicalSpeciesLabel\nLatticeConstant 1.0 Ang\n"
        f"%block LatticeVectors\n {box} 0 0\n 0 {box} 0\n 0 0 {box}\n%endblock LatticeVectors\n"
        f"AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n{coords}"
        "%endblock AtomicCoordinatesAndAtomicSpecies\nXC.Functional GGA\nXC.Authors PBE\nMeshCutoff 150 Ry\n"
        "DM.Tolerance 1.e-6\nMaxSCFIterations 200\nElectronicTemperature 10 meV\n"
        f"%block PAO.Basis\n{block}\n%endblock PAO.Basis\n"
    )


def _read_ion_orbitals(path: Path) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    """``(n, l, zeta) -> (r, R(r))`` of the orbitals of a SIESTA ``.ion.xml`` (which stores R / r^l)."""
    import xml.etree.ElementTree as ET

    out = {}
    for orb in ET.parse(path).getroot().findall("paos/orbital"):
        data = np.array(orb.findtext("radfunc/data").split(), dtype=float).reshape(-1, 2)  # type: ignore[union-attr]
        l_q = int(orb.attrib["l"])
        out[(int(orb.attrib["n"]), l_q, int(orb.attrib["z"]))] = (data[:, 0], data[:, 1] * data[:, 0] ** l_q)
    return out


def _run_pair(case: str, tmp_path: Path) -> dict[str, dict]:
    """SIESTA (frozen) and jsiesta with the block with and without Q: energies, forces and the jsiesta species."""
    import jax_siesta as js
    from jax_siesta.testing.frozen_refs import parse_siesta_text
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    species, coords, box, block = _SIESTA_CASES[case]
    out: dict[str, dict] = {}
    for run, blk in (("q", block), ("noq", _without_q(block))):
        work = tmp_path / run
        work.mkdir()
        fdf = _case_fdf(f"{case}_{run}", species, coords, box, blk)
        (work / "c.fdf").write_text(fdf)
        for _, el in species:
            (work / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
        text = run_siesta_directory(
            work, "c.fdf", timeout=1500, reference=f"pao_charge_confinement_{case}/{run}", keep_basis=run == "q"
        ).read_text()
        ref = parse_siesta_text(text)
        js_dir = work / "js"
        js_dir.mkdir()
        (js_dir / "c.fdf").write_text(fdf + f"Mesh.Sizes [{' '.join(str(n) for n in ref['mesh'])}]\n")
        for _, el in species:
            (js_dir / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
        res = js.Calculation.from_fdf(js_dir / "c.fdf").run()
        assert res.converged
        specs = parse_pao_basis_block(_rows(blk))
        out[run] = {
            "e_s": ref["energies"]["final.Total"],
            "f_s": np.asarray(ref["forces"]),
            "e_j": res.energy_ev,
            "f_j": np.asarray(res.forces_ev_ang),
            "species": {el: build_species(el, PSEUDOS / f"{el}.psml", specs[el])[0] for _, el in species},
            "dir": work,
        }
    return out


@pytest.mark.frozen_reference(
    "pao_charge_confinement_h2o", "pao_charge_confinement_anion", "pao_charge_confinement_sro"
)
@pytest.mark.parametrize("case", list(_SIESTA_CASES))
def test_charge_confinement_against_siesta(case: str, tmp_path: Path, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """Each code generates the basis from the same block: radial functions and radii against SIESTA's ``.ion.xml``,
    and the change of the total energy and of the forces that Q causes (Q minus the same block without Q), which
    removes the difference the two codes have with any basis for these molecules (table above).

    Cases: SIESTA's own ``charge_confinement`` water (Q with one to three numbers, Z = 0 included), an O anion
    (charge -0.5) with Q on the 2p shell inherited by its P polarisation orbital and on a diffuse 3s, and SrO with an
    explicit empty Sr 5p with Q next to a double-zeta 5s orthogonalised to the 4s semicore.
    """
    data = _run_pair(case, tmp_path)
    tol_r, tol_e, tol_f = _TOL[case]
    worst_r = 0.0
    for el, sp in data["q"]["species"].items():
        ion = _read_ion_orbitals(data["q"]["dir"] / f"{el}.ion.xml")
        keys = list(zip(sp.pao_n, sp.pao_l, sp.pao_zeta, strict=True))
        assert sorted(keys) == sorted(ion), el
        r_j = np.asarray(sp.pao_r)
        for k, key in enumerate(keys):
            r_s, rad_s = ion[key]
            assert abs(sp.pao_rcut[k] - r_s[-1]) < 1e-4, (el, key)
            rad_j = np.where(r_s < sp.pao_rcut[k], CubicSpline(r_j, np.asarray(sp.pao_values[k]))(r_s), 0.0)
            if np.trapezoid(rad_s * rad_j * r_s**2, r_s) < 0.0:  # the sign of an orbital is a convention
                rad_j = -rad_j
            worst_r = max(worst_r, float(np.max(np.abs(rad_s - rad_j))))
    q, noq = data["q"], data["noq"]
    d_e = 1e3 * ((q["e_j"] - noq["e_j"]) - (q["e_s"] - noq["e_s"]))
    d_f = float(np.max(np.abs((q["f_j"] - noq["f_j"]) - (q["f_s"] - noq["f_s"]))))
    resid = {"orbital_max_abs": worst_r, "q_energy_effect_mev": abs(d_e), "q_force_effect_ev_ang": d_f}
    tol = {"orbital_max_abs": tol_r, "q_energy_effect_mev": tol_e, "q_force_effect_ev_ang": tol_f}
    record_residuals(resid, tol)
    for key in resid:
        assert resid[key] < tol[key], (key, resid[key])


# --------------------------------------------------------------------------------------------------------------------
# Gradient decision: Q is a fixed constant of a shell; its radii and soft confinement stay differentiable
# --------------------------------------------------------------------------------------------------------------------

_Q_SI = (2.0, 0.5, 0.2)
_THETA_Q = np.array([5.406, 3.795, 10.0, 2.5, 6.693, 4.808, 10.0, 3.0])


@pytest.fixture(scope="module")
def si_atom_q():  # type: ignore[no-untyped-def]
    from jax_siesta.species.basis_grad import ContinuousShell, atom_reference

    return atom_reference(
        _SI_FIXTURE,
        (ContinuousShell(3, 0, 2), ContinuousShell(3, 1, 2, 1, *_Q_SI)),
        xc="PBE",
    )


def test_continuous_generator_with_q_reproduces_the_numpy_generator(si_atom_q) -> None:  # type: ignore[no-untyped-def]
    """Si 3s, 3p with Q and P: the continuous generator of the gradient gives the NumPy generator's orbitals, the 3d
    included (both solve it at SIESTA's ePAO with the parent's charge confinement). Same bound as without Q in
    ``test_basis_grad.py`` (overlap 1 - 2e-6)."""
    from jax_siesta.species.basis_grad import continuous_species

    spec = SpeciesBasisSpec(
        symbol="Si",
        shells=(
            ShellBasisSpec(n=3, l=0, n_zeta=2, rc_list=(5.4, 3.8), v0_ha=10.0, ri_bohr=2.5),
            ShellBasisSpec(n=3, l=1, n_zeta=2, rc_list=(6.7, 4.8), v0_ha=10.0, ri_bohr=3.0, q_charge=_Q_SI[0],
                           q_yukawa=_Q_SI[1], q_width=_Q_SI[2]),  # fmt: skip
            ShellBasisSpec(n=3, l=2, n_zeta=1, is_polarization=True, polarization_mode="perturbative", parent_l=1),
        ),
        xc="PBE",
    )
    sp_np, diag = generate_species_from_psml(_SI_FIXTURE, basis_spec=spec, xc="PBE")
    theta = _THETA_Q.copy()
    theta[[0, 1, 4, 5]] = [s["rc_bohr"] for s in diag["shells"][:4]]
    sp, _ = continuous_species(si_atom_q, theta)
    assert sp.pao_l == sp_np.pao_l == (0, 0, 1, 1, 2)
    r = np.asarray(sp_np.pao_r)
    for o in range(5):
        a = np.interp(r, np.asarray(sp.pao_r), np.asarray(sp.pao_values[o]))
        b = np.asarray(sp_np.pao_values[o])
        overlap = np.trapezoid(a * b * r**2, r) / np.sqrt(np.trapezoid(a * a * r**2, r) * np.trapezoid(b * b * r**2, r))
        assert overlap > 1.0 - 2e-6, o


def test_tangents_of_a_shell_with_q_are_the_derivatives_of_its_tables(si_atom_q) -> None:  # type: ignore[no-untyped-def]
    """Forward-mode tangents against central differences for every parameter of a species whose 3p shell (and its
    3d polarisation orbital) has a charge confinement; bound of ``test_basis_grad.py`` (1e-4 of the largest tangent).
    Q itself is not among the parameters."""
    from jax_siesta.species.basis_grad import continuous_species

    assert len(si_atom_q.param_names) == 8 and not any("q" in n.split("_")[-1] for n in si_atom_q.param_names)
    _, tan = continuous_species(si_atom_q, _THETA_Q, with_tangents=True)
    assert tan is not None
    h = 1e-3
    for k in range(8):
        t_p, t_m = _THETA_Q.copy(), _THETA_Q.copy()
        t_p[k] += h
        t_m[k] -= h
        sp_p, sp_m = continuous_species(si_atom_q, t_p)[0], continuous_species(si_atom_q, t_m)[0]
        for name, t_k in (("pao_values", tan["pao"][:, :, k]), ("rho_na", tan["rho_na"][:, k]), ("v_na", tan["v_na"][:, k])):
            fd = (np.asarray(getattr(sp_p, name)) - np.asarray(getattr(sp_m, name))) / (2.0 * h)
            scale = max(float(np.max(np.abs(t_k))), 1e-12)
            err = float(np.max(np.abs(fd - t_k))) / scale
            assert err < 1e-4, (si_atom_q.param_names[k], name, err)


def test_optimiser_carries_q_as_a_fixed_constant() -> None:
    """``ShellOptConfig`` has the Q fields (fixed, not parameters) and the exported block writes Q, which parses
    back to the same values."""
    from jax_siesta.species.basis_opt import ShellOptConfig, format_pao_basis_block

    cfg = ShellOptConfig(n=3, l=1, n_zeta=2, q_charge=2.0, q_yukawa=0.5, q_width=0.2)
    assert (cfg.q_charge, cfg.q_yukawa, cfg.q_width) == (2.0, 0.5, 0.2)
    spec = SpeciesBasisSpec(
        "Si",
        (
            ShellBasisSpec(n=3, l=0, n_zeta=1, rc_list=(5.0,), v0_ha=10.0, ri_bohr=2.5),
            ShellBasisSpec(n=3, l=1, n_zeta=2, rc_list=(6.0, 4.0), v0_ha=10.0, ri_bohr=3.0, q_charge=2.0,
                           q_yukawa=0.5, q_width=0.2),  # fmt: skip
        ),
    )
    block = format_pao_basis_block({"Si": spec})
    again = parse_pao_basis_block(_rows("\n".join(block.splitlines()[1:-1])))["Si"].shells[1]
    assert (again.q_charge, again.q_yukawa, again.q_width, again.rc_list) == (2.0, 0.5, 0.2, (6.0, 4.0))
