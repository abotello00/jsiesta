"""Input handling of the user interface: errors instead of silently different calculations.

Parser-level tests need no SCF. The few runs use the H2 molecule of ``test_app_interface.py`` (SZ, 80 Ry, Gamma)
with two SCF iterations where convergence does not matter. These are self-consistency tests of the interface
(behaviour, messages, files), not physics validations.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import warnings

import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.app import USER_DEFAULTS, report
from jax_siesta.app.cli import main as jsiesta_main
from jax_siesta.core.types import ANGSTROM_TO_BOHR, KB_HARTREE_PER_KELVIN
from jax_siesta.io import parse_fdf

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"

_CELL = "LatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
_ATOMS = (
    "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\n"
    "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n"
    "%endblock AtomicCoordinatesAndAtomicSpecies\n"
)
_H2 = "SystemLabel h2\n" + _CELL + _ATOMS + "PAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\nMeshCutoff 80 Ry\n"


def _write(tmp_path: Path, text: str, name: str = "in.fdf") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------------------------------- units, lattice


@pytest.mark.parametrize(
    ("line", "label", "unit"),
    [("LatticeConstant 5.0 A", "LatticeConstant", "A"), ("MeshCutoff 100 Ryd", "MeshCutoff", "Ryd"),
     ("ElectronicTemperature 300 Kel", "ElectronicTemperature", "Kel"), ("SCF.H.Tolerance 1 mRyd", "SCF.H.Tolerance", "mRyd")],
)
def test_unknown_unit_is_an_error_naming_keyword_unit_and_accepted_units(tmp_path: Path, line: str, label: str, unit: str) -> None:
    # the first definition of a label wins: replace the one of the template
    text = "\n".join(ln for ln in _H2.splitlines() if not ln.startswith(label + " ")) + "\n" + line + "\n"
    with pytest.raises(js.InputError, match=rf"{re.escape(label)}: unknown (length|energy) unit '{unit}'; accepted") as err:
        parse_fdf(_write(tmp_path, text))
    assert ("ang" in str(err.value)) if label == "LatticeConstant" else ("ry" in str(err.value))
    # units are case-insensitive, as in SIESTA
    assert parse_fdf(_write(tmp_path, _H2.replace("5.0 Ang", "5.0 ANGSTROM")))["structure"].cell[0, 0] == pytest.approx(
        5.0 * ANGSTROM_TO_BOHR
    )


def test_lattice_is_required_and_only_one_lattice_block_is_allowed(tmp_path: Path) -> None:
    no_cell = _H2.replace(_CELL, "")
    with pytest.raises(js.InputError, match="No lattice.*automatic cell for molecules") as err:
        parse_fdf(_write(tmp_path, no_cell))
    assert "LatticeConstant alone" not in str(err.value)
    with pytest.raises(js.InputError, match="LatticeConstant alone does not define a cell"):
        parse_fdf(_write(tmp_path, no_cell + "LatticeConstant 5.47 Ang\n"))
    both = _H2 + "%block LatticeParameters\n 1 1 1 90 90 90\n%endblock LatticeParameters\n"
    with pytest.raises(js.InputError, match="Both %block LatticeVectors and %block LatticeParameters"):
        parse_fdf(_write(tmp_path, both))


def test_fortran_exponents_are_read_everywhere(tmp_path: Path) -> None:
    text = (
        _H2.replace("MeshCutoff 80 Ry", "MeshCutoff 0.8D2 Ry").replace(" 2.75 2.5 2.5 1", " 2.75d0 2.5D0 2.5 1")
        + "SCF.DM.Tolerance 1.d-4\nElectronicTemperature 2.5d1 meV\nSpin polarized\n"
        "%block DM.InitSpin\n 1 1.5d0\n 2 -0.5D0\n%endblock DM.InitSpin\n"
    )
    p = parse_fdf(_write(tmp_path, text))
    cfg = p["config"]
    assert cfg.mesh_cutoff_ry == pytest.approx(80.0) and cfg.d_tol == pytest.approx(1e-4)
    assert cfg.electronic_temp_ha == pytest.approx(0.025 / 27.211386245988, rel=1e-6)
    assert float(p["structure"].positions[1, 0]) == pytest.approx(2.75 * ANGSTROM_TO_BOHR)
    np.testing.assert_allclose(np.asarray(p["structure"].initial_moments)[:, 2], [1.5, -0.5])


@pytest.mark.parametrize(
    ("old", "new", "pattern"),
    [
        (" 2.75 2.5 2.5 1", " 2.75 2.5 1",
         r"block AtomicCoordinatesAndAtomicSpecies, line 2 \(in\.fdf:\d+\): expected `x y z species`, got 3 field"),
        (" 2.75 2.5 2.5 1", " 2.75 2.5 2.5 one",
         r"block AtomicCoordinatesAndAtomicSpecies, line 2 \(in\.fdf:\d+\): expected numbers in `x y z species`, "
         r"got 'one'"),
        (" 1 1 H\n", " 1 H\n", r"block ChemicalSpeciesLabel, line 1 \(in\.fdf:\d+\): expected `index Z label`"),
        (" 0 0 1\n%endblock LatticeVectors", "%endblock LatticeVectors", r"block LatticeVectors: expected 3 lines"),
        (" 2.75 2.5 2.5 1", " 2.75 2.5 2.5 2", r"line 2 \(in\.fdf:\d+\): species 2 is not in ChemicalSpeciesLabel"),
    ],
)
def test_malformed_blocks_name_the_block_the_line_and_what_was_expected(tmp_path: Path, old: str, new: str, pattern: str) -> None:
    with pytest.raises(js.InputError, match=pattern):
        parse_fdf(_write(tmp_path, _H2.replace(old, new)))


def test_atom_and_species_counts_are_checked(tmp_path: Path) -> None:
    assert parse_fdf(_write(tmp_path, _H2 + "NumberOfAtoms 2\nNumberOfSpecies 1\n"))["structure"].n_atoms == 2
    with pytest.raises(js.InputError, match="NumberOfAtoms 3 but .* has 2 atoms"):
        parse_fdf(_write(tmp_path, _H2 + "NumberOfAtoms 3\n"))
    with pytest.raises(js.InputError, match="NumberOfSpecies 2 but .* lists 1 species"):
        parse_fdf(_write(tmp_path, _H2 + "NumberOfSpecies 2\n"))


def test_kgrid_list_form_is_read_not_ignored(tmp_path: Path) -> None:
    assert parse_fdf(_write(tmp_path, _H2 + "kgrid.MonkhorstPack [3 4 5]\n"))["k_grid"] == (3, 4, 5)
    assert parse_fdf(_write(tmp_path, _H2 + "kgrid_Monkhorst_Pack 2 2 1\n"))["k_grid"] == (2, 2, 1)
    with pytest.raises(js.InputError, match="list form"):
        parse_fdf(_write(tmp_path, _H2 + "kgrid.MonkhorstPack [3 4]\n"))
    block = "%block kgrid.MonkhorstPack\n 2 0 0 0.5\n 0 2 0 0.5\n 0 0 2 0.5\n%endblock kgrid.MonkhorstPack\n"
    with pytest.raises(js.InputError, match="both as a block and as a single line"):
        parse_fdf(_write(tmp_path, _H2 + block + "kgrid.MonkhorstPack [3 3 3]\n"))
    with pytest.raises(js.UnsupportedFeatureError, match="kgrid.Cutoff"):
        parse_fdf(_write(tmp_path, _H2 + "kgrid.Cutoff 10 Ang\n"))


# ---------------------------------------------------------------------------------------------------- keyword classes


def test_unsupported_options_are_errors_listed_at_once_unless_ignored(tmp_path: Path) -> None:
    extra = (
        "SolutionMethod OrderN\n%block DFTU.proj\n O 1\n%endblock DFTU.proj\n%block Slab.DipoleCorrection.Origin\n 0 0 1 Ang\n"
        "%endblock Slab.DipoleCorrection.Origin\nSlab.DipoleCorrection vacuum\nSpin.OrbitStrength 2\nDM.InitSpinAF T\n"
        "MD.TypeOfRun CG\n"
        "MD.Steps 10\nAtomicCoordinatesOrigin 0 0 1\nUseStructFile T\n%block BandPoints\n 0 0 0\n%endblock BandPoints\n"
        "PDOS.kgrid.Cutoff 10 Ang\nTS.Voltage 1 eV\n"
        "SCF.Mix.First F\nSCF.Mixer.Kick 5\nMD.VariableCell T\nkgrid.File k.dat\n%block Zmatrix\n%endblock Zmatrix\n"
    )
    with pytest.raises(js.UnsupportedFeatureError) as err:
        parse_fdf(_write(tmp_path, _H2 + extra))
    expected = {
        "SolutionMethod", "DFTU.proj", "Slab.DipoleCorrection.Origin", "Slab.DipoleCorrection", "Spin.OrbitStrength",
        "DM.InitSpinAF", "MD.TypeOfRun", "AtomicCoordinatesOrigin", "UseStructFile", "BandPoints", "PDOS.kgrid.Cutoff",
        "TS.Voltage", "SCF.Mix.First", "SCF.Mixer.Kick", "MD.VariableCell", "kgrid.File", "Zmatrix",
    }
    assert set(err.value.labels) == expected
    message = str(err.value)
    assert "--ignore-unsupported" in message and "DFT+U is not implemented" in message
    assert isinstance(err.value, ValueError)  # existing `except ValueError` still catches it

    p = parse_fdf(_write(tmp_path, _H2 + extra), ignore_unsupported=True)
    ignored = [w for w in p["warnings"] if "ignored (--ignore-unsupported)" in w]
    assert len(ignored) == len(expected) and set(p["unused"]) == expected

    # SIESTA's defaults of the same options are accepted silently
    harmless = "SolutionMethod diagon\nMD.TypeOfRun CG\nMD.Steps 0\nSlab.DipoleCorrection F\nOccupationFunction FD\n"
    q = parse_fdf(_write(tmp_path, _H2 + harmless + "WriteForces T\nLongOutput T\nDiag.ParallelOverK T\nMD.MaxForceTol 0.01 eV/Ang\n"))
    assert q["warnings"] == [] and q["unused"] == []


def test_outputs_not_produced_are_reported_in_one_line(tmp_path: Path) -> None:
    p = parse_fdf(_write(tmp_path, _H2 + "SaveRhoXC T\nSaveHS T\nMullikenInSCF T\nSaveBaderCharge F\nCOOP.Write\n"))
    lines = [w for w in p["warnings"] if w.startswith("requested but not produced")]
    assert len(lines) == 1
    assert "SaveRhoXC (.RHOXC)" in lines[0] and "SaveHS (.HSX; use CDF.Save for H and S)" in lines[0]
    assert "MullikenInSCF" in lines[0] and "COOP.Write" in lines[0] and "SaveBaderCharge" not in lines[0]
    # the analysis outputs jsiesta now writes are not in that line
    q = parse_fdf(_write(tmp_path, _H2 + "SaveRho T\nSaveDeltaRho T\nWriteMullikenPop 1\nWriteHirshfeldPop T\n"))
    assert not any(w.startswith("requested but not produced") for w in q["warnings"]) and q["unused"] == []
    assert q["analysis"]["mulliken_level"] == 1 and q["analysis"]["hirshfeld"]
    assert [g[0] for g in q["analysis"]["grids"]] == ["SaveRho", "SaveDeltaRho"]


def test_unknown_labels_warn_and_likely_typos_are_errors(tmp_path: Path) -> None:
    p = parse_fdf(_write(tmp_path, _H2 + "FooBarBaz 3\nWriteForce T\n"))
    assert any("FooBarBaz is not used" in w and "did you mean" not in w for w in p["warnings"])
    assert any("WriteForce is not used" in w and "did you mean WriteForces?" in w for w in p["warnings"])
    for typo, meant in (("MeshCutof 100 Ry", "MeshCutoff"), ("SpinPolarised T", "SpinPolarized"),
                        ("XC.Author PBE", "XC.Authors")):
        with pytest.raises(js.UnsupportedFeatureError, match=rf"did you mean {re.escape(meant)}\?") as err:
            parse_fdf(_write(tmp_path, _H2 + typo + "\n"))
        assert err.value.labels == (typo.split()[0],)
        q = parse_fdf(_write(tmp_path, _H2 + typo + "\n"), ignore_unsupported=True)
        assert any(meant in w for w in q["warnings"])
    with pytest.raises(js.UnsupportedFeatureError, match="LatticeVectors: must be given as a %block"):
        parse_fdf(_write(tmp_path, _H2.replace(_CELL, "") + "LatticeVectors 1 0 0\n"))


def test_warnings_reach_info_json_and_python_warnings(tmp_path: Path) -> None:
    fdf = _write(tmp_path, _H2 + "FooBarBaz 3\nSaveHS T\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc = js.Calculation.from_fdf(fdf, pseudo_dir=PSEUDOS)
    messages = [str(w.message) for w in caught if issubclass(w.category, js.JSiestaWarning)]
    assert len(calc.info["warnings"]) == 2 and messages == calc.info["warnings"]
    header = report.header_lines(calc)
    assert sum("WARNING: input label FooBarBaz" in line for line in header) == 1
    assert "jsiesta: options in effect (* = default):" in header


# ---------------------------------------------------------------------------------------------------- functional, CLI


def test_functional_is_resolved_at_input_time(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    bad = _write(tmp_path, _H2.replace("XC.Authors PBE", "XC.Authors revPBE"))
    with pytest.raises(js.InputError, match="XC functional 'revPBE' is not available in jsiesta"):
        js.Calculation.from_fdf(bad, pseudo_dir=PSEUDOS)
    assert jsiesta_main([str(bad), "--pseudo-dir", str(PSEUDOS), "--check"]) == 2
    err = capsys.readouterr().err
    assert "error in the input: XC functional 'revPBE'" in err and "Traceback" not in err
    vdw = _write(tmp_path, _H2.replace("XC.Functional GGA\nXC.Authors PBE", "XC.Functional VDW\nXC.Authors DRSLL"))
    assert jsiesta_main([str(vdw), "--pseudo-dir", str(PSEUDOS)]) == 2
    err = capsys.readouterr().err
    assert "vdW-DF functionals" in err and "JSiesta.Dispersion RVV10" in err
    h2 = js.make_structure(np.eye(3) * 5.0, ["H", "H"], [[2.0, 2.5, 2.5], [2.75, 2.5, 2.5]])
    with pytest.raises(js.InputError, match="vdW-DF"):
        js.Calculation.from_structure(h2, PSEUDOS, basis="SZ", xc_functional="LMKLL")
    calc = js.Calculation.from_structure(h2, PSEUDOS, basis="SZ")
    with pytest.raises(js.InputError, match="revPBE"):
        calc.with_config(xc_functional="revPBE")


def test_cli_maps_failures_to_exit_codes_without_tracebacks(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    fdf = _write(tmp_path, _H2)
    with_unsupported = _write(tmp_path, _H2 + "DFTU.ProjectorGenerationMethod 2\n", "u.fdf")
    assert jsiesta_main([str(with_unsupported), "--pseudo-dir", str(PSEUDOS), "--check"]) == 2
    err = capsys.readouterr().err
    assert "DFTU.ProjectorGenerationMethod: DFT+U" in err and "Traceback" not in err
    assert jsiesta_main([str(with_unsupported), "--pseudo-dir", str(PSEUDOS), "--check", "--ignore-unsupported"]) == 0
    captured = capsys.readouterr()
    assert "ignored (--ignore-unsupported)" in captured.out and "ignored (--ignore-unsupported)" in captured.err

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(js.Calculation, "run", boom)
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 3
    err = capsys.readouterr().err
    assert "internal error: RuntimeError: boom" in err and "--traceback" in err and "Traceback (most" not in err
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS), "--traceback"]) == 3
    assert "Traceback (most recent call last)" in capsys.readouterr().err

    def breakdown(*_args, **_kwargs):
        raise js.NumericalBreakdownError("SCF failed: numerical_breakdown after 3 iterations.")

    monkeypatch.setattr(js.Calculation, "run", breakdown)
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 3
    assert "numerical_breakdown" in capsys.readouterr().err

    monkeypatch.setenv("JSIESTA_FFI_LIB", str(tmp_path / "missing.so"))
    with pytest.raises(js.InstallationError, match="JSIESTA_FFI_LIB=.*is not a file"):
        js.Calculation.from_fdf(fdf, pseudo_dir=PSEUDOS)
    assert jsiesta_main([str(fdf), "--pseudo-dir", str(PSEUDOS)]) == 2
    assert "error in the installation" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------- defaults, settings


def test_python_and_fdf_resolve_the_same_defaults(tmp_path: Path) -> None:
    fdf = _write(tmp_path, "SystemLabel h2\n" + _CELL + _ATOMS + "PAO.BasisSize SZ\nSpin polarized\n")
    from_file = js.Calculation.from_fdf(fdf, pseudo_dir=PSEUDOS)
    h2 = js.make_structure(np.eye(3) * 5.0, ["H", "H"], [[2.0, 2.5, 2.5], [2.75, 2.5, 2.5]])
    from_python = js.Calculation.from_structure(h2, PSEUDOS, basis="SZ", nspin=2)
    assert from_file.config == from_python.config
    assert from_python.config.xc_functional == USER_DEFAULTS["xc_functional"] == "LDA_PZ"
    assert from_python.config.mesh_cutoff_ry == USER_DEFAULTS["mesh_cutoff_ry"] == 300.0
    assert from_python.config.electronic_temp_ha == pytest.approx(300.0 * KB_HARTREE_PER_KELVIN)
    assert (from_file.k_grid, from_file.k_shift) == (from_python.k_grid, from_python.k_shift)
    np.testing.assert_allclose(np.asarray(from_python.structure.initial_moments), np.asarray(from_file.structure.initial_moments))
    np.testing.assert_allclose(np.asarray(from_python.structure.initial_moments)[:, 2], 1.0)
    assert from_file.species["H"].pao_rcut == from_python.species["H"].pao_rcut
    ignore = ("initial_moments", "must_converge", "nspin")  # spelled differently, compared above
    s_file, s_py = from_file.settings_in_effect(), from_python.settings_in_effect()
    assert {k: v["value"] for k, v in s_file.items() if k not in ignore} == {
        k: v["value"] for k, v in s_py.items() if k not in ignore
    }
    assert s_py["mesh_cutoff_ry"]["source"] == "default" and s_py["basis"]["source"] == "input"
    assert "default seed" in s_py["initial_moments"]["value"] and s_py["initial_moments"]["source"] == "default"
    # the documentation lists every default of the shared table
    doc = (REPO_ROOT / "docs" / "user_guide" / "python_interface.rst").read_text()
    assert all(f"``{key}``" in doc for key in USER_DEFAULTS)


def test_setting_names_aliases_and_zero_moments(tmp_path: Path) -> None:
    h2 = js.make_structure(np.eye(3) * 5.0, ["H", "H"], [[2.0, 2.5, 2.5], [2.75, 2.5, 2.5]])
    with pytest.raises(js.InputError, match="unknown setting 'mesh_cutof_ry'; did you mean 'mesh_cutoff_ry'"):
        js.Calculation.from_structure(h2, PSEUDOS, basis="SZ", mesh_cutof_ry=100.0)
    calc = js.Calculation.from_structure(h2, PSEUDOS, basis="SZ", electronic_temperature_k=1000.0)
    assert calc.config.electronic_temp_ha == pytest.approx(1000.0 * KB_HARTREE_PER_KELVIN)
    assert calc.settings_in_effect()["electronic_temperature_k"]["source"] == "input"
    with pytest.raises(js.InputError, match="did you mean 'xc_functional'"):
        calc.with_config(xc_funcional="PBE")
    with pytest.raises(js.InputError, match="not both"):
        calc.with_config(electronic_temperature_k=10.0, electronic_temp_ha=0.1)
    assert calc.with_config(electronic_temperature_k=600.0).config.electronic_temp_ha == pytest.approx(
        600.0 * KB_HARTREE_PER_KELVIN
    )
    spin = calc.with_config(nspin=2)  # switching to spin polarisation seeds the default moments
    np.testing.assert_allclose(np.asarray(spin.structure.initial_moments)[:, 2], 1.0)
    with pytest.warns(js.JSiestaWarning, match="all initial moments are zero"):
        zero = js.Calculation.from_structure(h2, PSEUDOS, basis="SZ", nspin=2, initial_moments=0)
    assert not np.any(np.asarray(zero.structure.initial_moments)) and zero.info["warnings"]


# ---------------------------------------------------------------------------------------------------- check


def test_check_reports_the_set_up_and_rejects_overlapping_atoms(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    calc = js.Calculation.from_fdf(_write(tmp_path, _H2), pseudo_dir=PSEUDOS)
    rep = calc.check()
    assert rep.n_atoms == 2 and rep.n_orbitals == 2 and rep.n_electrons == pytest.approx(2.0)
    assert rep.min_distance_ang == pytest.approx(0.75) and rep.closest_pair == (1, 2)
    assert rep.volume_ang3 == pytest.approx(125.0) and rep.n_kpoints == 1 and rep.n_edges > 0
    assert rep.mesh_cutoff_ry >= 80.0 and rep.functional.startswith("PBE")
    mem = rep.memory_bytes
    assert mem["total"] == mem["dense"] + mem["grid"] + mem["grid_plan"] + mem["sparse"] > 0
    assert json.dumps(rep.to_dict())
    assert jsiesta_main([str(tmp_path / "in.fdf"), "--pseudo-dir", str(PSEUDOS), "--check"]) == 0
    out = capsys.readouterr().out
    for field in ("unit cell vectors", "cell volume", "closest atoms", "orbitals, projectors", "electrons",
                  "sparse pattern", "k-points", "mesh", "compiled library", "Libxc", "peak memory (estimate)",
                  "formula", "no SCF was run"):
        assert field in out, field

    close = _H2.replace(" 2.75 2.5 2.5 1", " 2.4 2.5 2.5 1")  # 0.4 Ang: a warning
    with pytest.warns(js.JSiestaWarning, match="only 0.400 Ang apart"):
        assert "0.400 Ang" in " ".join(js.Calculation.from_fdf(_write(tmp_path, close), pseudo_dir=PSEUDOS).check().warnings)
    overlap = _H2.replace(" 2.75 2.5 2.5 1", " 2.1 2.5 2.5 1")  # 0.1 Ang: an error
    with pytest.raises(js.InputError, match="atoms 1 and 2 are 0.100 Ang apart"):
        js.Calculation.from_fdf(_write(tmp_path, overlap), pseudo_dir=PSEUDOS).check()
    assert jsiesta_main([str(tmp_path / "in.fdf"), "--pseudo-dir", str(PSEUDOS), "--check"]) == 2


# ---------------------------------------------------------------------------------------------------- runs


def test_must_converge_and_one_run_directory(tmp_path: Path, capsys, monkeypatch) -> None:
    """Non-converged runs raise with the partial results; restart files are read from the run directory."""
    inputs, work = tmp_path / "inputs", tmp_path / "work"
    inputs.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    short = _write(inputs, _H2 + "MaxSCFIterations 2\nFooBarBaz 1\n", "h2.fdf")
    with pytest.warns(js.JSiestaWarning, match="FooBarBaz"):
        calc = js.Calculation.from_fdf(short, pseudo_dir=PSEUDOS)
    assert calc.info["run_dir"] == str(work.resolve())
    with pytest.raises(js.SCFConvergenceError) as err:
        calc.run()
    assert err.value.results is not None and err.value.results.converged is False
    assert err.value.results.forces_ev_ang.shape == (2, 3)
    assert calc.run(must_converge=False).converged is False
    relaxed = js.Calculation.from_fdf(_write(inputs, _H2 + "MaxSCFIterations 2\nSCF.MustConverge F\n", "h2.fdf"), pseudo_dir=PSEUDOS)
    assert relaxed.run().converged is False  # SCF.MustConverge F maps onto run(must_converge=False)

    # the command run from another directory writes there and restarts from there
    _write(inputs, _H2 + "FooBarBaz 1\n", "h2.fdf")
    assert jsiesta_main(["../inputs/h2.fdf", "--pseudo-dir", str(PSEUDOS)]) == 0
    capsys.readouterr()
    assert (work / "h2.DM").is_file() and not (inputs / "h2.DM").exists()
    summary = json.loads((work / "h2.json").read_text())
    assert any("FooBarBaz" in w for w in summary["warnings"])
    assert summary["settings"]["mesh_cutoff_ry"] == {"value": 80.0, "source": "input"}
    assert summary["settings"]["max_scf_iterations"]["source"] == "default"
    _write(inputs, _H2 + "DM.UseSaveDM T\n", "h2.fdf")
    assert jsiesta_main(["../inputs/h2.fdf", "--pseudo-dir", str(PSEUDOS)]) == 0
    assert f"density matrix read from {work.resolve() / 'h2.DM'}" in capsys.readouterr().out
    other = tmp_path / "other"
    assert jsiesta_main(["../inputs/h2.fdf", "--pseudo-dir", str(PSEUDOS), "--out-dir", str(other)]) == 0
    captured = capsys.readouterr()
    assert f"DM.UseSaveDM: {other.resolve() / 'h2.DM'} not found" in captured.out  # the full path searched
    assert (other / "h2.DM").is_file()
