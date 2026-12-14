"""Density of states, projected DOS and frontier levels (``jax_siesta.observables.dos``, ``Results.dos/pdos``).

Self-consistency checks on Si (2 atoms, SZ, 2x2x2), the H atom spin polarised (nspin 2) and non-collinear
(nspin 4), and the CLI with ``%block ProjectedDensityOfStates``: normalisation, PDOS = DOS pointwise,
independence of the k batch size, PDOS integrated to the Fermi level = Mulliken populations, the moment
projections of spinors, and the layout of the ``.DOS`` / ``.PDOS`` files (written from SIESTA's source, not
compared with a SIESTA-written file).
"""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.app.cli import main as jsiesta_main
from jax_siesta.app.outputs import fortran_e, write_dos, write_pdos
from jax_siesta.io import parse_fdf
from jax_siesta.observables.dos import frontier_levels, gaussian

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"


@pytest.fixture(scope="module")
def si() -> js.Results:
    st = js.make_structure(
        np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * 5.43, ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], fractional=True,
    )
    calc = js.Calculation.from_structure(st, PSEUDOS, basis="SZ", k_grid=(2, 2, 2), mesh_cutoff_ry=60.0)
    return calc.run(compute_forces_stress=False)


def _h_atom(nspin: int, moment: list[float]) -> js.Results:
    st = js.make_structure(np.eye(3) * 6.0, ["H"], [[3.0, 3.0, 3.0]])
    calc = js.Calculation.from_structure(
        st, PSEUDOS, basis="SZ", xc_functional="LDA", mesh_cutoff_ry=80.0, nspin=nspin, initial_moments=[moment]
    )
    return calc.run(compute_forces_stress=False)


def _all_bands_window(res: js.Results) -> np.ndarray:
    """Energies covering every band with a 0.01 eV step (sigma = 0.1 eV is then integrated exactly)."""
    e = res.eigenvalues_ev()
    lo, hi = e.min() - 3.0, e.max() + 3.0
    return np.linspace(lo, hi, int((hi - lo) / 0.01) + 1)


def test_gaussian_is_siesta_convention() -> None:
    """exp(-x^2/sigma^2)/(sigma sqrt(pi)): unit integral, standard deviation sigma/sqrt(2)."""
    x = np.linspace(-5.0, 5.0, 20001)
    g = gaussian(x, 0.3)
    dx = x[1] - x[0]
    assert g.sum() * dx == pytest.approx(1.0, abs=1e-10)
    assert np.sqrt((g * x * x).sum() * dx) == pytest.approx(0.3 / np.sqrt(2.0), rel=1e-8)


def test_si_dos_normalisation_and_pdos_sum(si: js.Results) -> None:
    """Full integral = 2 x 8 bands; to E_F = 8 electrons; PDOS sum = DOS; independent of the k batch size."""
    e = _all_bands_window(si)
    dos = si.dos(energies=e, broadening_ev=0.1)
    assert dos.values.shape == (1, e.size) and dos.channels == ("total",)
    assert len(dos.k_weights) == 8  # the full 2x2x2 grid
    assert dos.integrated()[0, -1] == pytest.approx(16.0, abs=1e-6)
    assert dos.states_below() == pytest.approx(8.0, abs=1e-3)
    pdos = si.pdos(energies=e, broadening_ev=0.1, k_batch_size=3)
    np.testing.assert_allclose(pdos.total, dos.values, atol=1e-10 * dos.values.max())
    np.testing.assert_allclose(si.dos(energies=e, broadening_ev=0.1, k_batch_size=1).values, dos.values, atol=1e-12)
    np.testing.assert_allclose(si.pdos(energies=e, broadening_ev=0.1, k_batch_size=8).values, pdos.values, atol=1e-12)
    # groupings add up; the two Si atoms are equivalent
    by_atom = pdos.by_atom()
    np.testing.assert_allclose(by_atom[0] + by_atom[1], pdos.total, atol=1e-12)
    np.testing.assert_allclose(by_atom[0], by_atom[1], atol=1e-4 * pdos.total.max())
    by_l = pdos.by_l()
    assert set(by_l) == {"s", "p"}
    np.testing.assert_allclose(by_l["s"] + by_l["p"], pdos.total, atol=1e-12)
    np.testing.assert_allclose(pdos.by_species()["Si"], pdos.total, atol=1e-12)
    # integrated to E_F, the PDOS of each orbital is its Mulliken population (same k-points: the SCF grid)
    occ = e <= si.fermi_level_ev
    dE = e[1] - e[0]
    q_pdos = pdos.values[0][:, occ].sum(axis=1) * dE
    np.testing.assert_allclose(q_pdos, si.mulliken().orbital_populations, atol=2e-3)
    # a denser non-self-consistent grid keeps the normalisation
    dense = si.dos(k_grid=(3, 3, 3), energies=e, broadening_ev=0.1)
    assert len(dense.k_weights) == 27 and dense.integrated()[0, -1] == pytest.approx(16.0, abs=1e-6)
    d = json.loads(json.dumps(pdos.to_dict()))
    assert len(d["orbitals"]) == 8 and d["orbitals"][1]["l"] == 1


def test_si_frontier_levels_and_report_line(si: js.Results) -> None:
    """HOMO/LUMO from the SCF eigenvalues; gap <= smallest direct gap; the report line states it."""
    lv = si.frontier_levels()
    e = si.eigenvalues_ev()
    assert not lv.metallic and lv.n_kpoints == 8
    assert lv.homo_ev == pytest.approx(e[0, :, 3].max())  # SZ: 8 bands, 4 occupied
    assert lv.lumo_ev == pytest.approx(e[0, :, 4].min())
    assert lv.gap_ev == pytest.approx(lv.lumo_ev - lv.homo_ev) and lv.gap_ev > 0.0
    assert lv.direct_gap_ev >= lv.gap_ev - 1e-12
    assert lv.direct_gap_ev == pytest.approx((e[0, :, 4] - e[0, :, 3]).min())
    lines = js.app.report.frontier_lines(lv)
    assert "Frontier levels (8 SCF k-points): HOMO" in lines[0] and ("indirect" in lines[0]) == (not lv.is_direct)
    assert si.to_dict()["frontier_levels"]["gap_ev"] == pytest.approx(lv.gap_ev)


def test_frontier_levels_metal_and_direct_cases() -> None:
    """Synthetic eigenvalues: a fractionally occupied state makes a metal; a gap at one k-point is direct."""
    k = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    metal = frontier_levels(np.array([[[-1.0, 0.0], [-1.0, 1.0]]]), k, fermi_level_ev=0.0, temperature_ev=0.025)
    assert metal.metallic and metal.gap_ev is None and metal.n_partial == 1
    lines = js.app.report.frontier_lines(metal)
    assert "metallic or fractionally occupied" in lines[0] and "no gap" in lines[0]
    ins = frontier_levels(np.array([[[-1.0, 2.0], [-0.5, 1.0]]]), k, fermi_level_ev=0.2, temperature_ev=0.025)
    assert not ins.metallic and ins.is_direct and ins.gap_ev == pytest.approx(1.5) and ins.homo_k == (0.5, 0.0, 0.0)
    ind = frontier_levels(np.array([[[-1.0, 1.0], [-0.5, 2.0]]]), k, fermi_level_ev=0.2, temperature_ev=0.025)
    assert not ind.is_direct and ind.gap_ev == pytest.approx(1.5) and ind.direct_gap_ev == pytest.approx(2.0)


def test_spin_polarised_dos_channels_and_noncollinear_moment_projection(tmp_path: Path) -> None:
    """nspin 2: up/down channels, 1 state each; nspin 4: the mx, my, mz PDOS integrate to the atomic moment."""
    res2 = _h_atom(2, [1.0])
    e = _all_bands_window(res2)
    dos = res2.dos(energies=e, broadening_ev=0.1)
    assert dos.channels == ("up", "down")
    np.testing.assert_allclose(dos.integrated()[:, -1], [1.0, 1.0], atol=1e-6)
    occ = e <= res2.fermi_level_ev
    dE = e[1] - e[0]
    np.testing.assert_allclose(dos.values[:, occ].sum(axis=1) * dE, [1.0, 0.0], atol=1e-3)
    pdos = res2.pdos(energies=e, broadening_ev=0.1)
    assert pdos.components == ("up", "down")
    np.testing.assert_allclose(pdos.total, dos.values, atol=1e-12)

    theta, phi = np.radians(90.0), np.radians(45.0)
    res4 = _h_atom(4, [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    e4 = _all_bands_window(res4)
    pd4 = res4.pdos(energies=e4, broadening_ev=0.1)
    dos4 = res4.dos(energies=e4, broadening_ev=0.1)
    assert pd4.components == ("total", "mx", "my", "mz") and dos4.channels == ("total",)
    np.testing.assert_allclose(pd4.total[0], dos4.values[0], atol=1e-12)
    assert dos4.integrated()[0, -1] == pytest.approx(2.0, abs=1e-6)  # two spinor bands
    occ4 = e4 <= res4.fermi_level_ev
    dE4 = e4[1] - e4[0]
    integrated = pd4.total[:, occ4].sum(axis=1) * dE4
    assert integrated[0] == pytest.approx(1.0, abs=1e-3)
    np.testing.assert_allclose(integrated[1:], res4.atomic_spin_moments[0], atol=1e-3)

    # nspin 4 .DOS: energy and the four columns UU DD X Y (UU + DD = total, X = mx, Y = my)
    write_dos(tmp_path / "h.DOS", pd4)
    rows = np.loadtxt(tmp_path / "h.DOS")
    assert rows.shape == (e4.size, 5)
    np.testing.assert_allclose(rows[:, 1] + rows[:, 2], pd4.total[0], atol=2e-5)
    np.testing.assert_allclose(rows[:, 3], pd4.total[1], atol=1e-5)
    np.testing.assert_allclose(rows[:, 1] - rows[:, 2], pd4.total[3], atol=2e-5)


def test_dos_and_pdos_files_layout(si: js.Results, tmp_path: Path) -> None:
    """.DOS columns per spin (nspin 1); .PDOS parses as XML, orbitals sum to the DOS, attributes as SIESTA's."""
    e = np.linspace(si.fermi_level_ev - 15.0, si.fermi_level_ev + 5.0, 201)
    pdos = si.pdos(energies=e, broadening_ev=0.2)
    write_dos(tmp_path / "si.DOS", pdos)
    write_pdos(tmp_path / "si.PDOS", pdos, si)
    rows = np.loadtxt(tmp_path / "si.DOS")
    assert rows.shape == (201, 2)
    np.testing.assert_allclose(rows[:, 0], e, atol=1e-5)
    np.testing.assert_allclose(rows[:, 1], 0.5 * pdos.total[0], atol=1e-5)  # SIESTA's nspin 1 DOS is per spin
    first = (tmp_path / "si.DOS").read_text().splitlines()[0]
    assert len(first) == 40  # (2f20.5)
    root = ET.parse(tmp_path / "si.PDOS").getroot()
    assert root.tag == "pdos" and root.findtext("nspin") == "1" and root.findtext("norbitals") == "8"
    assert float(root.findtext("fermi_energy")) == pytest.approx(si.fermi_level_ev, abs=1e-6)
    np.testing.assert_allclose(np.array(root.findtext("energy_values").split(), dtype=float), e, rtol=1e-8)
    orbs = root.findall("orbital")
    assert len(orbs) == 8
    a = orbs[1].attrib
    assert (a["index"], a["atom_index"], a["species"], a["Z"], a["n"], a["l"], a["z"], a["P"]) == (
        "2", "1", "Si", "14", "3", "1", "1", "false"
    )
    assert len(a["position"].split()) == 3
    data = np.array([np.array(o.findtext("data").split(), dtype=float) for o in orbs])
    np.testing.assert_allclose(data.sum(axis=0), rows[:, 1], atol=1e-5)
    raw = (tmp_path / "si.PDOS").read_text().splitlines()
    assert raw[:3] == ["<pdos>", "<nspin>1</nspin>", "<norbitals>8</norbitals>"]
    assert raw[raw.index("<orbital ") + 1] == ' index="1" '
    assert fortran_e(-10.87559) == " -0.108755900E+02" and fortran_e(0.0) == "  0.000000000E+00"
    assert fortran_e(9.9999999999) == "  0.100000000E+02"


def test_pdos_block_and_kgrid_keywords_are_parsed(tmp_path: Path) -> None:
    """%block ProjectedDensityOfStates (absolute and EF-relative, units) and PDOS.kgrid.MonkhorstPack."""
    base = (
        "SystemLabel h2\nLatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
        "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\nAtomicCoordinatesFormat Ang\n"
        "%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
    )
    fdf = tmp_path / "a.fdf"
    fdf.write_text(
        base + "%block ProjectedDensityOfStates\n -1.0 0.5 0.01 300 Ry\n%endblock ProjectedDensityOfStates\n"
        "%block PDOS.kgrid.MonkhorstPack\n 4 0 0 0.5\n 0 3 0 0.0\n 0 0 2 0.0\n%endblock PDOS.kgrid.MonkhorstPack\n"
    )
    an = parse_fdf(fdf)["analysis"]
    spec = an["pdos"]
    assert spec["e1_ev"] == pytest.approx(-13.605693, rel=1e-6) and spec["sigma_ev"] == pytest.approx(0.13605693, rel=1e-6)
    assert spec["n_points"] == 300 and not spec["relative_to_fermi"]
    assert an["pdos_k_grid"] == (4, 3, 2) and an["pdos_k_shift"] == (0.5, 0.0, 0.0)
    fdf.write_text(
        base + "%block ProjectedDensityOfStates\n EF -5 5 0.1 101 eV\n%endblock ProjectedDensityOfStates\n"
        "%block DOS.kgrid.MonkhorstPack\n 2\n 2\n 2 0.5\n%endblock DOS.kgrid.MonkhorstPack\n"
    )
    an = parse_fdf(fdf)["analysis"]
    assert an["pdos"]["relative_to_fermi"] and an["pdos"]["e1_ev"] == -5.0
    assert an["pdos_k_grid"] == (2, 2, 2) and an["pdos_k_shift"] == (0.0, 0.0, 0.5)
    for bad in (" -5 5 0.1 1 eV\n", " 5 -5 0.1 100 eV\n", " -5 5 0.1 100\n"):
        fdf.write_text(base + "%block ProjectedDensityOfStates\n" + bad + "%endblock ProjectedDensityOfStates\n")
        with pytest.raises(js.InputError, match="ProjectedDensityOfStates"):
            parse_fdf(fdf)


def test_cli_writes_dos_pdos_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI with %block ProjectedDensityOfStates writes .DOS, .PDOS and .pdos.json and says so."""
    monkeypatch.chdir(tmp_path)
    fdf = tmp_path / "h2.fdf"
    fdf.write_text(
        "SystemLabel h2\nLatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
        "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\nAtomicCoordinatesFormat Ang\n"
        "%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "PAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\nMeshCutoff 80 Ry\nJSiesta.ForcesAndStress F\n"
        "%block ProjectedDensityOfStates\n EF -20 10 0.2 301 eV\n%endblock ProjectedDensityOfStates\n"
    )
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 0
    out = capsys.readouterr().out
    assert "ProjectedDensityOfStates: h2.DOS and h2.PDOS written (1 k-points" in out
    assert "not produced" not in out and "Forces and stress were not computed" in out
    rows = np.loadtxt(tmp_path / "h2.DOS")
    assert rows.shape == (301, 2)
    # SZ H2: the bonding level is in the window (E_F - 20 to E_F + 10 eV), the antibonding one 14.5 eV above E_F
    # is not: one state per spin
    assert np.trapezoid(rows[:, 1], rows[:, 0]) == pytest.approx(1.0, abs=1e-3)
    pd = json.loads((tmp_path / "h2.pdos.json").read_text())
    assert pd["components"] == ["total"] and len(pd["orbitals"]) == 2 and len(pd["energies"]) == 301
    rec = json.loads((tmp_path / "h2.json").read_text())
    assert rec["forces_computed"] is False and rec["forces"] is None and not (tmp_path / "h2.FA").exists()
