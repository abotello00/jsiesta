"""Choice of the Kleinman-Bylander projector set of a PSML file for the spin mode, and its guards.

A fully relativistic PSML file may list a ``scalar_relativistic`` projector set before its ``lj`` set; before the
fix the generated-basis route took the first block, so ``Spin spin-orbit`` ran without spin-orbit coupling and
without a message (a Bi atom: the same energy with ``nspin`` 4 and 8). The fixture ``tests/fixtures/psml_fr/Bi.psml``
is libpsml's ``83_Bi_r.psml`` reduced by ``tests/fixtures/reduce_fr_psml.py`` (scalar-relativistic set first);
the other variants are made from it in ``tmp_path``.

What is checked: the choice does not depend on the order of the blocks (species tables and energies identical);
with ``lj`` projectors the spin-orbit energy of a Bi atom is 0.67 eV below the non-collinear one; the ``lj`` set
averaged over ``j`` reproduces the scalar-relativistic set of the same file to 1.3e-5 eV (an independent identity:
ONCVPSP builds the two sets separately); the ``InputError`` when no species can have spin-orbit coupling, the warning
for a scalar-relativistic species among fully relativistic ones, and the projector line of the output. These are
self-consistency and identity tests; the comparison with SIESTA is not here (see ``logs/DECISIONS.md``).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from jax_siesta.app import Calculation, make_structure
from jax_siesta.app.basis import describe_species, projector_summary
from jax_siesta.app.errors import InputError, JSiestaWarning
from jax_siesta.species.pao_generator import generate_species_from_psml
from jax_siesta.species.psml import PSMLBasisLoader, psml_relativistic_content, select_psml_set

REPO_ROOT = Path(__file__).resolve().parent.parent
BI_DIR = REPO_ROOT / "tests" / "fixtures" / "psml_fr"
H_PSML = REPO_ROOT / "examples" / "pseudos" / "H.psml"
NS = "http://esl.cecam.org/PSML/ns/1.1"
Q = f"{{{NS}}}"
# Bi atom in a box: SZ, PBE, 60 Ry, 0.01 Ha electronic temperature (about 15 s for the first run, 3 s after)
RUN = {"basis": "SZ", "mesh_cutoff_ry": 60.0, "xc_functional": "PBE", "electronic_temp_ha": 0.01, "max_scf_iterations": 100}


def _variant(tmp_path: Path, name: str, mutate) -> Path:  # noqa: ANN001
    """Directory with a ``Bi.psml`` made from the fixture by ``mutate(root)``."""
    ET.register_namespace("", NS)
    tree = ET.parse(BI_DIR / "Bi.psml")
    mutate(tree.getroot())
    out = tmp_path / name
    out.mkdir()
    tree.write(out / "Bi.psml", encoding="UTF-8", xml_declaration=True)
    return out


def _lj_first(root: ET.Element) -> None:
    blocks = root.findall(Q + "nonlocal-projectors")
    lj = next(b for b in blocks if b.get("set") == "lj")
    root.remove(lj)
    root.insert(list(root).index(blocks[0]), lj)


def _drop_set(*names: str):  # noqa: ANN202
    def mutate(root: ET.Element) -> None:
        for b in root.findall(Q + "nonlocal-projectors"):
            if b.get("set") in names:
                root.remove(b)
    return mutate


def _scalar_file(root: ET.Element) -> None:
    _drop_set("lj")(root)
    spec = root.find(Q + "pseudo-atom-spec")
    assert spec is not None
    spec.set("relativity", "scalar")


def _bi_atom():  # noqa: ANN202
    return make_structure(np.eye(3) * 8.0, ["Bi"], [[4.0, 4.0, 4.0]], initial_moments=[[0.0, 0.0, 1.0]])


def test_projector_set_does_not_depend_on_block_order(tmp_path: Path) -> None:
    """The set chosen per spin mode, and the generated species, are the same with the ``lj`` block first or last."""
    reordered = _variant(tmp_path, "lj_first", _lj_first)
    for path in (BI_DIR / "Bi.psml", reordered / "Bi.psml"):
        root = ET.parse(path).getroot()
        for el in root.iter():
            el.tag = el.tag.split("}", 1)[-1]
        assert select_psml_set(root, "nonlocal-projectors", spin_orbit=True)[1] == "lj"
        assert select_psml_set(root, "nonlocal-projectors", spin_orbit=False)[1] == "scalar_relativistic"
        assert psml_relativistic_content(path)["has_lj_projectors"]
    species = {}
    for so in (False, True):
        a, diag = generate_species_from_psml(BI_DIR / "Bi.psml", "SZ", spin_orbit=so)
        b, _ = generate_species_from_psml(reordered / "Bi.psml", "SZ", spin_orbit=so)
        assert a.kb_l == b.kb_l and a.kb_j2 == b.kb_j2
        np.testing.assert_array_equal(np.asarray(a.kb_projectors), np.asarray(b.kb_projectors))
        np.testing.assert_array_equal(np.asarray(a.pao_values), np.asarray(b.pao_values))
        assert a.has_spin_orbit is so
        assert diag["projector_set"] == ("lj" if so else "scalar_relativistic")
        species[so] = a
    # 2 s + 4 p + 4 d + 4 f lj projectors against 2 + 3 + 3 + 2 scalar-relativistic ones
    assert len(species[True].kb_l) == 14 and len(species[False].kb_l) == 10
    # the orbitals and the neutral-atom tables are those of the scalar operator in both modes
    np.testing.assert_array_equal(np.asarray(species[True].pao_values), np.asarray(species[False].pao_values))
    np.testing.assert_array_equal(np.asarray(species[True].v_na), np.asarray(species[False].v_na))
    # the loader of the parity tests (PSML projectors, prefer_lj_projectors) takes the lj set whatever the order
    loader = PSMLBasisLoader()
    for path in (BI_DIR / "Bi.psml", reordered / "Bi.psml"):
        sp = loader.load_species("Bi", str(path), prefer_lj_projectors=True)
        assert sp.has_spin_orbit and len(sp.kb_l) == 14
        assert not loader.load_species("Bi", str(path)).has_spin_orbit


def test_bi_atom_spin_orbit_energy_and_block_order(tmp_path: Path) -> None:
    """Bi atom: spin-orbit lowers the energy by 0.67 eV; the reordered file and the ASE calculator give the same.

    Measured (SZ, PBE, 60 Ry, 8 Ang box, 0.01 Ha): non-collinear -2106.5321 eV (moment 2.73), spin-orbit
    -2107.2025 eV (moment 0), difference -0.6703 eV. Before the fix the spin-orbit run read the first,
    scalar-relativistic, block, i.e. the non-collinear species, and gave the non-collinear energy to all digits
    (-2116.9265 eV for both: the generator also cut every projector at 2 Bohr then, 10.4 eV for this atom).
    """
    from ase import Atoms

    from jax_siesta.interop.ase import JSiesta

    lines: list[str] = []
    noncollinear = Calculation.from_structure(_bi_atom(), BI_DIR, nspin=4, **RUN).run()
    spin_orbit = Calculation.from_structure(_bi_atom(), BI_DIR, nspin=8, **RUN).run(log=lines.append)
    assert noncollinear.converged and spin_orbit.converged
    delta = spin_orbit.energies_ev["total"] - noncollinear.energies_ev["total"]
    assert -0.75 < delta < -0.60, delta
    assert spin_orbit.info["projectors"] == {"Bi": "j-dependent (lj), spin-orbit coupling included"}
    assert noncollinear.info["projectors"] == {"Bi": "without j dependence"}
    assert "      projectors: j-dependent (lj), spin-orbit coupling included" in lines

    reordered = _variant(tmp_path, "lj_first", _lj_first)
    atoms = Atoms("Bi", positions=[[4.0, 4.0, 4.0]], cell=np.eye(3) * 8.0, pbc=True)
    atoms.set_initial_magnetic_moments([[0.0, 0.0, 1.0]])
    atoms.calc = JSiesta(pseudo_dir=str(reordered), nspin=8, **RUN)
    atoms.get_potential_energy()
    res = atoms.calc.jsiesta_results
    assert res is not None and res.info["projectors"] == {"Bi": "j-dependent (lj), spin-orbit coupling included"}
    assert res.energies_ev["total"] == pytest.approx(spin_orbit.energies_ev["total"], abs=1e-6)


def test_lj_only_file_averaged_over_j_without_spin_orbit(tmp_path: Path) -> None:
    """A file with only ``lj`` projectors, ``nspin`` 4: averaged over ``j``, it gives the energy of the file's own
    scalar-relativistic set to 3e-5 eV (measured 1.3e-5), with a warning (SIESTA stops on such a file)."""
    lj_only = _variant(tmp_path, "lj_only", _drop_set("scalar_relativistic"))
    with pytest.warns(JSiestaWarning, match="only j-dependent"):
        calc = Calculation.from_structure(_bi_atom(), lj_only, nspin=4, **RUN)
    assert projector_summary(calc.species["Bi"], 4) == "j-dependent (lj), averaged over j (no spin-orbit in this run)"
    reference = Calculation.from_structure(_bi_atom(), BI_DIR, nspin=4, **RUN)
    np.testing.assert_array_equal(np.asarray(calc.species["Bi"].pao_values), np.asarray(reference.species["Bi"].pao_values))
    e_lj = calc.run().energies_ev["total"]
    e_sr = reference.run().energies_ev["total"]
    assert e_lj == pytest.approx(e_sr, abs=3e-5)


def test_spin_orbit_without_lj_projectors_is_an_input_error(tmp_path: Path) -> None:
    """``nspin`` 8 with no species able to carry spin-orbit coupling is refused, naming the file; so is a fully
    relativistic file without ``lj`` projectors, which has spin-orbit information jsiesta cannot use."""
    scalar = _variant(tmp_path, "scalar", _scalar_file)
    with pytest.raises(InputError, match=r"no species has j-dependent.*Bi \(.*scalar/Bi\.psml\)"):
        Calculation.from_structure(_bi_atom(), scalar, nspin=8, **RUN)
    no_lj = _variant(tmp_path, "no_lj", _drop_set("lj"))
    with pytest.raises(InputError, match=r"fully relativistic but has no lj projectors"):
        Calculation.from_structure(_bi_atom(), no_lj, nspin=8, **RUN)
    # the same through an input file
    fdf = tmp_path / "bi.fdf"
    fdf.write_text(
        "SystemLabel bi\nLatticeConstant 4.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
        "%block ChemicalSpeciesLabel\n 1 83 Bi\n%endblock ChemicalSpeciesLabel\nAtomicCoordinatesFormat Ang\n"
        "%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.0 2.0 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "PAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\nSpin spin-orbit\n"
    )
    with pytest.raises(InputError, match="no species has j-dependent"):
        Calculation.from_fdf(fdf, pseudo_dir=scalar)
    # without spin-orbit the scalar-relativistic file is fine and silent about projectors
    with warnings.catch_warnings():
        warnings.simplefilter("error", JSiestaWarning)
        Calculation.from_structure(_bi_atom(), scalar, nspin=4, **RUN)


def test_partial_spin_orbit_warns_and_with_config_rebuilds(tmp_path: Path) -> None:
    """Bi (``lj``) with H (scalar-relativistic file): a warning names H; ``with_config`` across ``nspin`` 8 rebuilds
    the species with the other projector set, and the species lines say which set each species uses."""
    pseudo = tmp_path / "pp"
    pseudo.mkdir()
    shutil.copy(BI_DIR / "Bi.psml", pseudo / "Bi.psml")
    shutil.copy(H_PSML, pseudo / "H.psml")
    st = make_structure(np.eye(3) * 8.0, ["Bi", "H"], [[4.0, 4.0, 4.0], [4.0, 4.0, 7.4]])
    with pytest.warns(JSiestaWarning, match=r"H \(.*H\.psml\) has no j-dependent projectors"):
        calc = Calculation.from_structure(st, pseudo, nspin=8, **RUN)
    assert calc.species["Bi"].has_spin_orbit and not calc.species["H"].has_spin_orbit
    assert describe_species(calc.species["H"], 8)[-1] == (
        "      projectors: without j dependence: NO spin-orbit coupling for this species"
    )
    noncollinear = calc.with_config(nspin=4)
    assert not noncollinear.species["Bi"].has_spin_orbit and len(noncollinear.species["Bi"].kb_l) == 10
    assert not any(w.startswith("spin-orbit projectors") for w in noncollinear.info["warnings"])
    with pytest.warns(JSiestaWarning, match="H"):
        back = noncollinear.with_config(nspin=8)
    assert back.species["Bi"].kb_j2 == calc.species["Bi"].kb_j2
    np.testing.assert_array_equal(np.asarray(back.species["Bi"].kb_projectors), np.asarray(calc.species["Bi"].kb_projectors))
    # a calculation assembled by hand with species built for another spin mode is refused at run time
    with pytest.raises(InputError, match="built for a run without spin-orbit"):
        Calculation(st, noncollinear.species, back.config, info={"basis": noncollinear.info["basis"]}).check()


_BI_FDF = """SystemLabel bi
NumberOfSpecies 1
%block ChemicalSpeciesLabel
  1 83 Bi
%endblock ChemicalSpeciesLabel
LatticeConstant 8.0 Ang
%block LatticeVectors
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
%endblock LatticeVectors
AtomicCoordinatesFormat Fractional
%block AtomicCoordinatesAndAtomicSpecies
 0.5 0.5 0.5 1
%endblock AtomicCoordinatesAndAtomicSpecies
XC.Functional GGA
XC.Authors PBE
PAO.BasisSize SZ
MeshCutoff 60 Ry
ElectronicTemperature 0.1 eV
SCF.DM.Tolerance 1e-6
SCF.H.Tolerance 1e-5 eV
MaxSCFIterations 200
%block DM.InitSpin
 1 1.0 0.0 0.0
%endblock DM.InitSpin
"""


@pytest.mark.frozen_reference("bi_atom_spin_orbit")
def test_bi_spin_orbit_energy_change_against_siesta(tmp_path: Path) -> None:
    """Spin-orbit energy change of a Bi atom, file with the ``lj`` block first, against SIESTA 5.4.2 with its basis.

    SIESTA runs ``Spin non-collinear`` and ``Spin spin-orbit`` (live, or replayed from
    ``tests/fixtures/references/siesta/bi_atom_spin_orbit.json``); jsiesta reads the ``.ion.xml`` file of the
    spin-orbit run (``User.Basis``; same orbitals as the non-collinear run, SIESTA's ``lj`` projectors, averaged over
    ``j`` for the non-collinear run) on SIESTA's mesh. Measured 2026-12-15: SIESTA E(SO) - E(NC) = -0.764614 eV,
    jsiesta -0.764624 eV (1.0e-5); each energy 21.0 meV above SIESTA's in both modes (not traced; the same offset
    with SIESTA's scalar-relativistic projectors, so not from the spin-orbit term); spin moment 2.05972 against
    2.05974 Bohr magnetons. With the projectors of the PSML file instead (the route without ``.ion.xml``
    projectors) the change is -0.764226 eV (3.9e-4).
    """
    from jax_siesta.testing.frozen_refs import parse_siesta_text
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    reordered = _variant(tmp_path, "lj_first", _lj_first) / "Bi.psml"
    siesta: dict[str, dict] = {}
    for mode, spin in (("noncollinear", "non-collinear"), ("spin_orbit", "spin-orbit")):
        work = tmp_path / mode
        work.mkdir()
        shutil.copy(reordered, work / "Bi.psml")
        (work / "bi.fdf").write_text(_BI_FDF + f"Spin {spin}\n")
        out = run_siesta_directory(
            work, "bi.fdf", timeout=900, reference=f"bi_atom_spin_orbit/{mode}", keep_basis=(mode == "spin_orbit")
        )
        siesta[mode] = parse_siesta_text(out.read_text())
    mesh = " ".join(str(n) for n in siesta["spin_orbit"]["mesh"])
    jsiesta = {}
    for mode, spin in (("noncollinear", "non-collinear"), ("spin_orbit", "spin-orbit")):
        run = tmp_path / f"js_{mode}"
        run.mkdir()
        shutil.copy(reordered, run / "Bi.psml")
        shutil.copy(tmp_path / "spin_orbit" / "Bi.ion.xml", run / "Bi.ion.xml")
        (run / "bi.fdf").write_text(_BI_FDF + f"Spin {spin}\nUser.Basis T\nMesh.Sizes [{mesh}]\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", JSiestaWarning)  # lj projectors averaged over j (non-collinear)
            jsiesta[mode] = Calculation.from_fdf(run / "bi.fdf").run()
    assert jsiesta["spin_orbit"].info["projectors"] == {"Bi": "j-dependent (lj), spin-orbit coupling included"}
    d_siesta = siesta["spin_orbit"]["energies"]["Etot"] - siesta["noncollinear"]["energies"]["Etot"]
    d_jsiesta = jsiesta["spin_orbit"].energies_ev["total"] - jsiesta["noncollinear"].energies_ev["total"]
    assert d_siesta == pytest.approx(-0.7646, abs=1e-3)
    assert d_jsiesta == pytest.approx(d_siesta, abs=5e-5)
    assert np.linalg.norm(jsiesta["spin_orbit"].spin_moment) == pytest.approx(siesta["spin_orbit"]["spin_moment"], abs=1e-3)
