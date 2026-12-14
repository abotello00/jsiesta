"""Fields on the mesh (``jax_siesta.observables.volumetric``) and their cube / XSF files (``jax_siesta.io.cube``).

File checks are pure NumPy: a round trip through jsiesta's reader and through ASE's ``read_cube`` / ``read_xsf``
with a non-orthogonal cell and an array whose three axes differ, so a wrong loop order or voxel vector fails.
Physics checks on H2 (SZ, 80 Ry, Gamma) and the spin-polarised H atom: the density integrates to the electron
count, delta_rho to zero, the spin density to the moment, the Hartree potential solves the discrete Poisson
equation; and the CLI ``Save*`` keywords write the cube files and say so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.app.cli import main as jsiesta_main
from jax_siesta.core.types import BOHR_TO_ANGSTROM
from jax_siesta.io import read_cube, write_cube, write_xsf

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"

_CELL_ROWS = np.array([[6.0, 0.0, 0.0], [2.0, 5.0, 0.0], [1.0, 1.5, 7.0]])  # Bohr, triclinic
_SHAPE = (3, 4, 5)


def _asymmetric() -> np.ndarray:
    i, j, k = np.meshgrid(*(np.arange(n) for n in _SHAPE), indexing="ij")
    return 100.0 * i + 10.0 * j + k + 0.25


def test_cube_round_trip_non_orthogonal_cell_and_loop_order(tmp_path: Path) -> None:
    """jsiesta and ASE read back the values, voxel vectors a_i/N_i, atoms and the i1-outer / i3-inner order."""
    from ase.io.cube import read_cube as ase_read_cube

    data = _asymmetric()
    pos = np.array([[0.5, 0.5, 0.5], [3.0, 2.0, 1.0]])
    write_cube(tmp_path / "f.cube", data, _CELL_ROWS, (8, 1), pos, comment="test field", nuclear_charges=(6.0, 1.0))
    back = read_cube(tmp_path / "f.cube")
    np.testing.assert_array_equal(back["values"].shape, _SHAPE)
    np.testing.assert_allclose(back["values"], data, rtol=1e-6)
    np.testing.assert_allclose(back["cell_rows_bohr"], _CELL_ROWS, atol=1e-6)
    np.testing.assert_allclose(back["positions_bohr"], pos, atol=1e-6)
    assert tuple(back["atomic_numbers"]) == (8, 1) and tuple(back["nuclear_charges"]) == (6.0, 1.0)
    assert back["comments"][0] == "test field" and back["comments"][1].startswith("OUTER LOOP: X, MIDDLE LOOP: Y")
    with (tmp_path / "f.cube").open() as fh:
        ase = ase_read_cube(fh)
    np.testing.assert_allclose(ase["data"], data, rtol=1e-6)
    np.testing.assert_allclose(ase["spacing"], _CELL_ROWS / np.array(_SHAPE)[:, None] * BOHR_TO_ANGSTROM, atol=1e-6)
    np.testing.assert_allclose(ase["atoms"].positions, pos * BOHR_TO_ANGSTROM, atol=1e-6)
    assert list(ase["atoms"].numbers) == [8, 1]
    # the data block: one record per (i1, i2) run, at most six values per line
    lines = (tmp_path / "f.cube").read_text().splitlines()
    body = lines[2 + 1 + 3 + 2:]
    assert len(body) == 3 * 4 and len(body[0].split()) == 5
    assert float(body[0].split()[1]) == pytest.approx(data[0, 0, 1]) and float(body[1].split()[0]) == data[0, 1, 0]


def test_xsf_round_trip_with_ase(tmp_path: Path) -> None:
    """XSF general grid: periodic copy of the first plane; ASE reads the same values (Angstrom cell)."""
    from ase.io.xsf import read_xsf

    data = _asymmetric()
    write_xsf(tmp_path / "f.xsf", data, _CELL_ROWS, (14,), np.array([[0.0, 0.0, 0.0]]))
    with (tmp_path / "f.xsf").open() as fh:
        grid, origin, span, atoms = read_xsf(fh, read_data=True)
    assert grid.shape == tuple(n + 1 for n in _SHAPE)
    np.testing.assert_allclose(grid[:-1, :-1, :-1], data, rtol=1e-6)
    np.testing.assert_allclose(grid[-1, :-1, :-1], data[0], rtol=1e-6)
    np.testing.assert_allclose(span, _CELL_ROWS * BOHR_TO_ANGSTROM, atol=1e-6)
    np.testing.assert_allclose(atoms.cell[:], _CELL_ROWS * BOHR_TO_ANGSTROM, atol=1e-6)


@pytest.fixture(scope="module")
def h2() -> js.Results:
    st = js.make_structure(np.eye(3) * 5.0, ["H", "H"], [[2.0, 2.5, 2.5], [2.75, 2.5, 2.5]])
    calc = js.Calculation.from_structure(st, PSEUDOS, basis="SZ", xc_functional="PBE", mesh_cutoff_ry=80.0)
    return calc.run(compute_forces_stress=False)


def test_h2_density_integrals_and_delta_rho(h2: js.Results, tmp_path: Path) -> None:
    """int rho = 2, int rho_atoms = 2, int delta_rho = 0 (mesh accuracy); delta_rho = rho - rho_atoms exactly."""
    f = h2.grid_functions("rho", "rho_atoms", "delta_rho")
    rho, atoms, drho = f["rho"], f["rho_atoms"], f["delta_rho"]
    assert rho.components == ("total",) and rho.units == "e/Bohr^3" and rho.mesh_shape == h2.mesh_shape
    assert rho.integral()[0] == pytest.approx(2.0, abs=1e-3)
    assert atoms.integral()[0] == pytest.approx(2.0, abs=1e-3)
    assert drho.integral()[0] == pytest.approx(0.0, abs=1e-3)
    np.testing.assert_allclose(drho.values, rho.values - atoms.values, atol=1e-14)
    assert h2.density().integral()[0] == pytest.approx(rho.integral()[0], abs=1e-12)
    # cube of the run: values and atoms as written
    paths = rho.write_cube(tmp_path / "h2.RHO.cube")
    assert paths == [tmp_path / "h2.RHO.cube"]
    back = read_cube(paths[0])
    np.testing.assert_allclose(back["values"], rho.values[0], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(back["positions_bohr"], np.asarray(h2.structure.positions), atol=1e-6)
    assert rho.to_dict()["integral"][0] == pytest.approx(rho.integral()[0])


def test_h2_hartree_potential_solves_discrete_poisson(h2: js.Results) -> None:
    """G^2 V_H(G) = 4 pi delta_rho(G) for G != 0, V_H(0) = 0; v_electrostatic = v_na + v_hartree."""
    f = h2.grid_functions("rho", "delta_rho", "v_hartree", "v_na", "v_electrostatic", "v_total")
    drho, vh = f["delta_rho"].values[0], f["v_hartree"].values[0]
    cell_rows = f["v_hartree"].cell_rows_bohr
    b = 2.0 * np.pi * np.linalg.inv(cell_rows).T  # reciprocal vectors as rows
    n = drho.shape
    m = [np.fft.fftfreq(ni, 1.0 / ni) for ni in n]
    m1, m2, m3 = np.meshgrid(*m, indexing="ij")
    g = m1[..., None] * b[0] + m2[..., None] * b[1] + m3[..., None] * b[2]
    g2 = (g * g).sum(axis=-1)
    vk, rk = np.fft.fftn(vh), np.fft.fftn(drho)
    nz = g2 > 1e-12
    np.testing.assert_allclose(g2[nz] * vk[nz], 4.0 * np.pi * rk[nz], atol=1e-8 * np.abs(4.0 * np.pi * rk).max())
    assert abs(vk[0, 0, 0]) / vh.size < 1e-12
    assert f["v_hartree"].units == "Ha"
    np.testing.assert_allclose(f["v_electrostatic"].values, f["v_na"].values + f["v_hartree"].values, atol=1e-14)
    vt = f["v_total"].values[0]
    assert vt.shape == n and np.all(np.isfinite(vt))
    # the exchange-correlation part (v_total - v_electrostatic) is negative where the density is largest
    vxc = vt - f["v_electrostatic"].values[0]
    assert vxc.flat[np.argmax(f["rho"].values[0])] < -0.1


def test_spin_density_integrates_to_moment_and_components_are_written(tmp_path: Path) -> None:
    """nspin 2 H atom: up - down integrates to the Mulliken moment; one cube file per spin component."""
    st = js.make_structure(np.eye(3) * 6.0, ["H"], [[3.0, 3.0, 3.0]])
    res = js.Calculation.from_structure(
        st, PSEUDOS, basis="SZ", xc_functional="LDA", mesh_cutoff_ry=80.0, nspin=2, initial_moments=[1.0]
    ).run(compute_forces_stress=False)
    rho = res.density()
    assert rho.components == ("up", "down")
    up, down = rho.integral()
    assert up + down == pytest.approx(1.0, abs=1e-3)
    assert up - down == pytest.approx(res.atomic_spin_moments[0, 2], abs=1e-3)
    paths = rho.write_cube(tmp_path / "h.RHO.cube")
    assert [p.name for p in paths] == ["h.RHO.up.cube", "h.RHO.down.cube"]
    np.testing.assert_allclose(read_cube(paths[1])["values"], rho.component("down"), rtol=1e-6, atol=1e-12)
    vt = res.grid_function("v_total")
    assert vt.components == ("up", "down")
    with pytest.raises(ValueError, match="unknown grid function"):
        res.grid_function("rho_xc")


def test_noncollinear_total_potential_rotates_with_the_moment() -> None:
    """nspin 4 H atom along z and along y: the exchange field b = dE_xc/dm of the y run equals the z run's
    b_z pointwise (b_y component, others zero), and the scalar potentials agree; the density moment as well."""
    st = js.make_structure(np.eye(3) * 6.0, ["H"], [[3.0, 3.0, 3.0]])

    def run(moment: list[float]) -> js.Results:
        return js.Calculation.from_structure(
            st, PSEUDOS, basis="SZ", xc_functional="LDA", mesh_cutoff_ry=80.0, nspin=4, initial_moments=[moment]
        ).run(compute_forces_stress=False)

    along_z, along_y = run([0.0, 0.0, 1.0]), run([0.0, 1.0, 0.0])
    vz, vy = along_z.grid_function("v_total"), along_y.grid_function("v_total")
    assert vz.components == ("scalar", "bx", "by", "bz")
    rho = along_z.density().component("total")
    mask = rho > 1e-3
    bz = vz.component("bz")[mask]
    assert bz.max() < -1e-2  # the field lowers the energy along the moment (+z): b antiparallel to m
    scale = np.abs(bz).max()
    np.testing.assert_allclose(vy.component("by")[mask], bz, atol=1e-4 * scale)
    np.testing.assert_allclose(vy.component("bx")[mask], 0.0, atol=1e-4 * scale)
    np.testing.assert_allclose(vy.component("bz")[mask], 0.0, atol=1e-4 * scale)
    np.testing.assert_allclose(vy.component("scalar")[mask], vz.component("scalar")[mask], atol=1e-4 * scale)
    m_y = along_y.density().integral()
    assert m_y[2] == pytest.approx(1.0, abs=1e-3) and abs(m_y[1]) < 1e-3 and abs(m_y[3]) < 1e-3


def test_cli_save_keywords_write_cube_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SaveRho, SaveDeltaRho, SaveElectrostaticPotential, SaveTotalPotential: cube files and one line each."""
    monkeypatch.chdir(tmp_path)
    fdf = tmp_path / "h2.fdf"
    fdf.write_text(
        "SystemLabel h2\nLatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
        "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\nAtomicCoordinatesFormat Ang\n"
        "%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "PAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\nMeshCutoff 80 Ry\nJSiesta.ForcesAndStress F\n"
        "SaveRho T\nSaveDeltaRho T\nSaveElectrostaticPotential T\nSaveTotalPotential T\nSaveNeutralAtomPotential T\n"
    )
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 0
    out = capsys.readouterr().out
    assert "SaveRho: written as h2.RHO.cube (cube format; SIESTA's binary .RHO is not written)" in out
    for tag in ("RHO", "DRHO", "VH", "VT", "VNA"):
        assert (tmp_path / f"h2.{tag}.cube").is_file()
    assert "not produced" not in out
    back = read_cube(tmp_path / "h2.RHO.cube")
    dvol = abs(np.linalg.det(back["cell_rows_bohr"])) / back["values"].size
    assert back["values"].sum() * dvol == pytest.approx(2.0, abs=1e-3)
