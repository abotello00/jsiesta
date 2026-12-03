"""Interface of the down-folding (Stage 8 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``): driver, model object, files.

The driver is compared with the chain of building blocks written out by hand without symmetry reduction, and with
the Kohn-Sham bands. The files are read back by readers written here from the format definitions (Wannier90
``_hr.dat``; HDF5 through ``h5py``), not by the functions of the library. The index order of the TRIQS interaction
arrays is tested through the interaction energy of a mean-field state, evaluated once from the four-index array
with the operator order of TRIQS and once from the Hartree and exchange potentials. A round trip through TRIQS
itself runs only where TRIQS is installed (``test_triqs_reads_the_files``); it was done by hand with TRIQS 3.3.1 and
``tests/fixtures/triqs/check_model_files.py`` (D-071).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.app.cli import main as jsiesta_main
from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from jax_siesta.downfold import (
    DownfoldedModel,
    PlaneWaveMatrices,
    StaticResponse,
    coulomb_integrals,
    orbital_index,
    pair_densities,
    project_target_space,
    read_downfolded_model,
    read_hr,
    reduce_wavevectors,
    screening_matrix,
    uniform_kmesh,
)
from jax_siesta.io import parse_fdf

h5py = pytest.importorskip("h5py")

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
DIVISIONS = (2, 2, 2)
CUTOFF = 2.5
ORBITALS = [(0, 0, 0), (0, 1, -1), (0, 1, 0), (0, 1, 1)]


@pytest.fixture(scope="module")
def silicon():
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    structure = make_structure(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a)
    res = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZP", k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=60.0, label="si"
    ).run()
    assert res.converged
    return res


@pytest.fixture(scope="module")
def model(silicon) -> DownfoldedModel:
    lines: list[str] = []
    out = silicon.downfold(
        ORBITALS, bands=range(4), k_divisions=DIVISIONS, cutoff_ha=CUTOFF, density_cutoff_ha=12.0,
        interaction_vectors=[[1, 0, 0]], log=lines.append,
    )
    assert any("wavevector" in line for line in lines)
    return out


def _read_hr_independently(path: Path):
    """Reader written from the Wannier90 format: the first orbital index runs fastest and is the row."""
    rows = path.read_text().splitlines()
    n_w, n_r = int(rows[1]), int(rows[2])
    n_deg = (n_r + 14) // 15
    deg = np.array(" ".join(rows[3 : 3 + n_deg]).split(), dtype=int)
    data = np.loadtxt(rows[3 + n_deg :]).reshape(n_r, n_w, n_w, 7)  # [R, m, n]
    assert np.all(data[0, 0, :, 3] == np.arange(1, n_w + 1)) and np.all(data[0, :, 0, 4] == np.arange(1, n_w + 1))
    return data[:, 0, 0, :3].astype(int), deg, np.swapaxes(data[..., 5] + 1j * data[..., 6], 1, 2)


def test_driver_against_building_blocks_and_bands(silicon, model) -> None:
    """The driver (with symmetry reduction) gives the integrals of the chain written out by hand (without)."""
    res = silicon
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[0]
    overlap = np.asarray(res.overlap)
    response = StaticResponse(
        res.structure, pw, res.pattern, h, overlap, DIVISIONS, float(res.scf_state.fermi_level_ha),
        temperature_ha=float(res.config.electronic_temp_ha),
    )
    trial = [orbital_index(res.basis, *o) for o in ORBITALS]
    target = project_target_space(
        res.structure, res.basis, pw, overlap, DIVISIONS, response.energies, response.coefficients, range(4), trial
    )
    densities = pair_densities(target, pw, 12.0)
    q_int, *_ = reduce_wavevectors(DIVISIONS)
    screening = [screening_matrix(response, q, CUTOFF, exclude_bands=range(4)) for q in q_int]
    r = [[0, 0, 0], [1, 0, 0]]
    assert np.array_equal(model.interaction_vectors, r)
    assert np.abs(model.bare - coulomb_integrals(densities, r)).max() < 1e-12
    reference = coulomb_integrals(densities, r, screening)
    # the real-space mesh does not have the full symmetry of the crystal (measured 1.3e-5 Ha of 0.06 at 60 Ry; the
    # same error as in tests/test_downfold_interaction.py)
    assert np.abs(model.screened - reference).max() < 5e-5
    u, u_inter, j_hund = model.kanamori()
    u_bare = model.kanamori(screened=False)[0]
    assert 0.0 < j_hund < u_inter < u < u_bare

    # one-body part: the bands of the model at the mesh are the Kohn-Sham valence bands
    kpoints = uniform_kmesh(DIVISIONS)
    ks = res.eigenvalues_ev(kpoints)[0][:, :4]
    assert np.abs(model.bands(kpoints) * HARTREE_TO_EV - ks).max() < 1e-8
    assert np.isclose(np.trace(model.occupations).real, 8.0, atol=1e-8)
    assert model.orbital_labels == ("atom1_s", "atom1_py", "atom1_pz", "atom1_px")
    assert np.all(np.isfinite(model.spreads)) and model.spreads.min() > 0.0
    text = "\n".join(model.summary_lines())
    assert "screened" in text and "atom1_pz" in text and "V(1, 0, 0)" in text

    with pytest.raises(ValueError, match="exactly one"):
        res.downfold(ORBITALS, bands=range(4), window_ev=(-20.0, 0.0), interaction=False)
    with pytest.raises(ValueError, match="trial orbitals"):
        res.downfold(ORBITALS[:3], bands=range(4), k_divisions=DIVISIONS, interaction=False)
    by_window = res.downfold(ORBITALS, window_ev=(-20.0, 0.0), k_divisions=DIVISIONS, interaction=False, spreads=False)
    assert not by_window.has_interaction and np.abs(by_window.hopping - model.hopping).max() < 1e-12
    with pytest.raises(ValueError, match="not computed"):
        by_window.kanamori()


def test_interaction_conventions(model) -> None:
    """TRIQS index order and mean field: the interaction energy of a mean-field state, by two routes."""
    u4 = model.triqs_u_matrix()
    charge = model.screened[0]
    n_w = model.n_orbitals
    for i, j in ((0, 1), (2, 3), (1, 1)):
        assert np.isclose(u4[i, j, i, j], charge[i, i, j, j]) and np.isclose(u4[i, j, j, i], charge[i, j, j, i])
    equal, opposite = model.density_density()
    assert np.abs(np.diag(equal)).max() < 1e-14 and np.abs(opposite - np.einsum("ijij->ij", u4).real).max() < 1e-14
    assert np.abs(equal - (opposite - np.einsum("ijji->ij", u4).real)).max() < 1e-14

    # <1/2 sum U_ijkl c+_i,s c+_j,s' c_l,s' c_k,s> with <c+_i,s c_k,s> = n_ki / 2 (Wick), spin sums done
    n = model.occupations
    wick = 0.5 * (np.einsum("ijkl,ki,lj->", u4, n, n) - 0.5 * np.einsum("ijkl,li,kj->", u4, n, n))
    hartree, exchange = model.mean_field()
    # Hermitian for the bare interaction; for the screened one to the error of the screening matrices (the mesh
    # error of the symmetry and the small wavevector that stands for q = 0; measured 2.5e-6 Ha)
    assert max(np.abs(x - x.conj().T).max() for x in model.mean_field(screened=False)) < 1e-12
    assert max(np.abs(x - x.conj().T).max() for x in (hartree, exchange)) < 1e-5
    assert np.isclose(wick, 0.5 * np.einsum("ij,ji->", hartree + exchange, n), rtol=1e-12)
    assert wick.real > 0.0

    # one orbital with occupation n: U n and -U n / 2
    single = DownfoldedModel(
        label="one", cell=np.eye(3), orbital_labels=("a",), centres=np.zeros((1, 3)), spreads=np.ones(1),
        hopping_vectors=np.zeros((1, 3), dtype=int), hopping_degeneracy=np.ones(1, dtype=int),
        hopping=np.zeros((1, 1, 1), dtype=complex), occupations=np.array([[0.7]]), fermi_level_ha=0.0,
        interaction_vectors=np.zeros((1, 3), dtype=int), screened=np.full((1, 1, 1, 1, 1), 0.3 + 0j),
        bare=np.full((1, 1, 1, 1, 1), 0.6 + 0j), info={},
    )
    hartree, exchange = single.mean_field()
    assert np.isclose(hartree[0, 0], 0.21) and np.isclose(exchange[0, 0], -0.105)
    assert n_w == 4


def test_files_round_trip(silicon, model, tmp_path: Path) -> None:
    """``_hr.dat`` and the HDF5 file, read back by independent readers and by the library."""
    hr = tmp_path / "si_hr.dat"
    model.write_hr(hr)
    vectors, degeneracy, t = _read_hr_independently(hr)
    assert np.array_equal(vectors, model.hopping_vectors) and np.array_equal(degeneracy, model.hopping_degeneracy)
    assert np.abs(t - model.hopping * HARTREE_TO_EV).max() < 1e-9
    # the Hamiltonian rebuilt from the file gives the Kohn-Sham bands, also at a point that is not in the mesh
    kpoints = np.vstack([uniform_kmesh(DIVISIONS), [[0.5, 0.5, 0.0]]])
    phase = np.exp(2j * np.pi * (kpoints @ vectors.T)) / degeneracy[None, :]
    bands = np.linalg.eigvalsh(np.einsum("kr,rij->kij", phase, t))
    assert np.abs(bands - silicon.eigenvalues_ev(kpoints)[0][:, :4]).max() < 1e-7
    for mine, theirs in zip(read_hr(hr), (vectors, degeneracy, t), strict=True):
        assert np.array_equal(mine, theirs)
    hr.write_text("\n".join(hr.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="header"):
        read_hr(hr)

    path = tmp_path / "si.downfold.h5"
    model.write_hdf5(path)
    with h5py.File(path, "r") as f:
        assert f.attrs["energy_unit"] == "eV" and f.attrs["length_unit"] == "Ang"
        assert np.allclose(f["cell"][...], silicon.cell_ang)
        # complex arrays in the layout of the TRIQS archive: real and imaginary part on a last axis
        raw = f["interaction/triqs/U"]
        assert raw.shape == (4, 4, 4, 4, 2) and raw.attrs["__complex__"] == "1"
        u4 = raw[..., 0] + 1j * raw[..., 1]
        assert np.allclose(u4[0, 1, 0, 1], model.screened[0][0, 0, 1, 1] * HARTREE_TO_EV)
        assert np.allclose(f["interaction/triqs/U_opposite_spin_bare"][...], np.einsum("iijj->ij", model.bare[0]).real * HARTREE_TO_EV)
        assert np.allclose(f["hopping/t"][..., 0] + 1j * f["hopping/t"][..., 1], t) and np.isclose(f["fermi_level"][()], silicon.fermi_level_ev)
        assert np.allclose(f["orbitals/centres"][...], model.centres * BOHR_TO_ANGSTROM)
        assert f["orbitals/labels"].dtype.kind == "S" and [x.decode() for x in f["orbitals/labels"][...]] == list(model.orbital_labels)
        assert list(f["parameters"].attrs["k_divisions"]) == list(DIVISIONS)
        assert np.allclose(f["mean_field/hartree"][..., 0], model.mean_field()[0].real * HARTREE_TO_EV)
    again = read_downfolded_model(path)
    for name in ("cell", "centres", "spreads", "hopping", "occupations", "screened", "bare"):
        assert np.allclose(getattr(again, name), getattr(model, name), rtol=1e-12, atol=1e-13), name
    assert again.orbital_labels == model.orbital_labels and again.interaction_orbitals == ()
    assert np.array_equal(again.interaction_vectors, model.interaction_vectors)
    assert again.info["k_divisions"] == list(DIVISIONS) and np.isclose(again.fermi_level_ha, model.fermi_level_ha)
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["x"] = 1.0
    with pytest.raises(ValueError, match="not a file"):
        read_downfolded_model(tmp_path / "other.h5")


def test_entangled_model_with_correlated_orbitals(silicon, tmp_path: Path) -> None:
    """Outer bands, frozen valence bands, interaction of two of the eight orbitals, both constrained methods."""
    res = silicon
    orbitals = [(atom, ell, m) for atom in (0, 1) for ell, m in ((0, 0), (1, -1), (1, 0), (1, 1))]
    results = {}
    for method in ("disentanglement", "weighted"):
        results[method] = res.downfold(
            orbitals, outer_bands=range(13), frozen_window_ev=(-20.0, 0.1), method=method, correlated=(0, 4),
            k_divisions=DIVISIONS, cutoff_ha=CUTOFF, density_cutoff_ha=12.0, spreads=False,
        )
    model = results["disentanglement"]
    kpoints = uniform_kmesh(DIVISIONS)
    assert model.n_orbitals == 8 and model.screened.shape == (1, 2, 2, 2, 2) and model.interaction_orbitals == (0, 4)
    assert np.abs(model.bands(kpoints)[:, :4] * HARTREE_TO_EV - res.eigenvalues_ev(kpoints)[0][:, :4]).max() < 1e-8
    assert np.all(np.isnan(model.spreads)) and model.mean_field()[0].shape == (2, 2)
    assert np.abs(results["weighted"].bare - model.bare).max() < 1e-12  # same orbitals, other screening
    for other in results.values():
        u, u_bare = other.kanamori()[0], other.kanamori(screened=False)[0]
        assert 0.0 < u < u_bare
    assert abs(results["weighted"].kanamori()[0] - model.kanamori()[0]) > 1e-6
    path = tmp_path / "dis.h5"
    model.write_hdf5(path)
    again = read_downfolded_model(path)
    assert again.interaction_orbitals == (0, 4) and np.allclose(again.screened, model.screened)
    assert again.info["method"] == "disentanglement"
    with pytest.raises(ValueError, match="unknown method"):
        res.downfold(orbitals, outer_bands=range(13), method="other", interaction=False)
    with pytest.raises(ValueError, match="outer_bands"):
        res.downfold(ORBITALS, bands=range(4), correlated=(0,), interaction=False)


_SI_FDF = """
SystemLabel sidf
%block ChemicalSpeciesLabel
  1 14 Si
%endblock ChemicalSpeciesLabel
LatticeConstant 5.43 Ang
%block LatticeVectors
  0.0 0.5 0.5
  0.5 0.0 0.5
  0.5 0.5 0.0
%endblock LatticeVectors
AtomicCoordinatesFormat Fractional
%block AtomicCoordinatesAndAtomicSpecies
  0.00 0.00 0.00 1
  0.25 0.25 0.25 1
%endblock AtomicCoordinatesAndAtomicSpecies
PAO.BasisSize SZ
XC.Functional GGA
XC.Authors PBE
MeshCutoff 60 Ry
%block kgrid.MonkhorstPack
  2 0 0 0.0
  0 2 0 0.0
  0 0 2 0.0
%endblock kgrid.MonkhorstPack
%block Downfold.Orbitals
  1 0 0
  1 1 -1
  1 1 0
  1 1 1 1
%endblock Downfold.Orbitals
Downfold.Bands 1 4
Downfold.Cutoff 4 Ry
Downfold.DensityCutoff 6 Ha
"""


def test_fdf_keys_and_command(tmp_path: Path, capsys, monkeypatch) -> None:
    """``Downfold.*`` labels: units and counting from one; the ``jsiesta`` command writes the two files."""
    full = tmp_path / "full.fdf"
    full.write_text(
        _SI_FDF.replace("Downfold.Bands 1 4\n", "")
        + "Downfold.OuterBands 1 8\nDownfold.FrozenWindow -0.5 0.1 Ry\nDownfold.Window -20 1\nDownfold.Method weighted\n"
        "Downfold.Correlated 2 4\nDownfold.kgrid 4 4 2\nDownfold.InteractionRange 4.0 Ang\nDownfold.Truncation 3\n"
        "Downfold.Frequency 27.211386 eV\nDownfold.Closure F\nDownfold.MinProjection 1d-6\nDownfold.ScreeningStates 3 4\n"
    )
    parsed = parse_fdf(full)
    options = parsed["downfold"]
    assert not [name for name in parsed["unused"] if name.lower().startswith("downfold")]
    assert options["orbitals"] == [(0, 0, 0), (0, 1, -1), (0, 1, 0), (0, 1, 1, 1)]
    assert options["outer_bands"] == tuple(range(8)) and options["correlated"] == (1, 2, 3)
    assert options["screening_states"] == (2, 3) and options["k_divisions"] == (4, 4, 2)
    assert np.allclose(options["frozen_window_ev"], (-0.5 * 13.605693, 0.1 * 13.605693), rtol=1e-6)
    assert options["window_ev"] == (-20.0, 1.0) and options["method"] == "weighted" and options["truncation"] == 2
    assert np.isclose(options["cutoff_ha"], 2.0) and np.isclose(options["density_cutoff_ha"], 6.0)
    assert np.isclose(options["frequency_ha"], 1.0, rtol=1e-6) and options["closure"] is False
    assert np.isclose(options["interaction_range_bohr"], 4.0 / BOHR_TO_ANGSTROM) and options["min_projection"] == 1e-6
    plain = tmp_path / "plain.fdf"
    plain.write_text(_SI_FDF.split("%block Downfold.Orbitals")[0])
    assert parse_fdf(plain)["downfold"] is None
    wrong = tmp_path / "wrong.fdf"
    wrong.write_text(_SI_FDF.replace("Downfold.Bands 1 4", "Downfold.Bands 4 1"))
    with pytest.raises(ValueError, match="Downfold.Bands"):
        parse_fdf(wrong)

    monkeypatch.chdir(tmp_path)
    fdf = tmp_path / "si.fdf"
    fdf.write_text(_SI_FDF)
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 0
    out = capsys.readouterr().out
    assert "downfold: screened" in out and "sidf_hr.dat" in out and "sidf.downfold.h5" in out and "Job completed" in out
    vectors, degeneracy, t = _read_hr_independently(tmp_path / "sidf_hr.dat")
    model = read_downfolded_model(tmp_path / "sidf.downfold.h5")
    assert np.abs(t - model.hopping * HARTREE_TO_EV).max() < 1e-9 and model.info["k_divisions"] == [2, 2, 2]
    assert np.isclose(model.info["cutoff_ha"], 2.0) and model.screened.shape == (1, 4, 4, 4, 4)
    u_printed = float(out.split("downfold: screened U =")[1].split()[0])
    assert np.isclose(u_printed, model.kanamori()[0] * HARTREE_TO_EV, atol=1e-4)

    fdf.write_text(_SI_FDF.replace("Downfold.Bands 1 4", "Downfold.Bands 1 5"))
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 2
    assert "error in the down-folding" in capsys.readouterr().err


def test_triqs_reads_the_files(model, tmp_path: Path) -> None:
    """Round trip through TRIQS, where it is installed: hopping parser, archive, interaction Hamiltonian."""
    pytest.importorskip("triqs")
    from h5 import HDFArchive
    from triqs.lattice.utils import parse_hopping_from_wannier90_hr_dat
    from triqs.operators.util.hamiltonians import h_int_slater
    from triqs.operators.util.U_matrix import reduce_4index_to_2index

    model.write_hr(tmp_path / "si_hr.dat")
    model.write_hdf5(tmp_path / "si.downfold.h5")
    hoppings, n_w = parse_hopping_from_wannier90_hr_dat(str(tmp_path / "si_hr.dat"))
    assert n_w == model.n_orbitals
    home = int(np.flatnonzero(np.all(model.hopping_vectors == 0, axis=1))[0])
    # TRIQS takes the slower orbital index of the file as the row: the transposed matrix
    assert np.abs(hoppings[(0, 0, 0)] - model.hopping[home].T * HARTREE_TO_EV).max() < 1e-9
    with HDFArchive(str(tmp_path / "si.downfold.h5"), "r") as archive:
        u4 = np.asarray(archive["interaction"]["triqs"]["U"])
        opposite = np.asarray(archive["interaction"]["triqs"]["U_opposite_spin"])
        equal = np.asarray(archive["interaction"]["triqs"]["U_equal_spin"])
    assert np.abs(u4 - model.triqs_u_matrix() * HARTREE_TO_EV).max() < 1e-12
    u_same, u_other = reduce_4index_to_2index(u4)
    assert np.abs(u_same - equal).max() < 1e-12 and np.abs(u_other - opposite).max() < 1e-12
    h_int_slater(["up", "down"], n_w, u4.real, off_diag=True)
