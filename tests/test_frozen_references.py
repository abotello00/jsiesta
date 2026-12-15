"""The frozen-reference mechanism (``jax_siesta.testing.frozen_refs``) and the stored references themselves.

These tests need no program and no jax: they check that every stored case is complete (basis tables present and
matching their SHA-256, the stored numbers being the parse of the stored output excerpt, no private strings), that
every stored case belongs to a test that uses it, and that a replay refuses a changed input and a live run that
drifted from the stored one.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil

import pytest

from jax_siesta.testing import frozen_refs as fr
from jax_siesta.testing import freeze_references

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_every_stored_case_is_complete_and_private() -> None:
    cases = fr.stored_cases()
    assert cases, "no frozen references in tests/fixtures/references/siesta"
    problems = [p for case in cases for p in fr.verify_case(case)]
    assert not problems, problems
    for rel in fr.referenced_basis_files():
        assert (fr.REFERENCES_DIR / rel).is_file(), rel
    assert freeze_references.main(["--check"]) == 0


def test_stored_cases_and_marked_tests_match() -> None:
    """Every stored case names existing tests that declare it; every declared case is stored."""
    declared: set[str] = set()
    for path in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        for args in re.findall(r"@pytest\.mark\.frozen_reference\(([^)]*)\)", text):
            declared.update(re.findall(r"\"([A-Za-z0-9_.+-]+)\"", args))
        if "frozen_reference(*CASES)" in text:  # parametrised over a CASES dictionary
            declared.update(re.findall(r"^    \"([a-z0-9_]+)\": \{", text, re.MULTILINE))
    stored = set(fr.stored_cases())
    assert stored == declared, (sorted(stored - declared), sorted(declared - stored))
    for case in stored:
        data = fr.load_case(case)
        assert data is not None and data["tests"], case
        for test in data["tests"]:
            file, _, name = test.partition("::")
            assert re.search(rf"^def {re.escape(name)}\b", (REPO_ROOT / file).read_text(), re.MULTILINE), test


def test_stored_runs_record_inputs_program_and_basis() -> None:
    """Each stored run has its input text, pseudopotential hashes with the repository copy, the program version."""
    for case in fr.stored_cases():
        data = fr.load_case(case)
        assert data is not None
        for run, rec in data["runs"].items():
            assert rec["program"]["version"] != "unknown" and rec["program"]["build"], (case, run)
            assert rec["inputs"]["fdf"].strip() and rec["inputs"]["pseudopotentials"], (case, run)
            for entry in rec["inputs"]["pseudopotentials"].values():
                assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), (case, run)
            assert rec["results"]["energies"], (case, run)
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", rec["frozen_on"]), (case, run)


def _prepare(tmp_path: Path, name: str) -> tuple[Path, dict]:
    """A run directory with the stored input of ``name`` and its pseudopotentials from the repository."""
    rec = fr.stored_run(name)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / rec["inputs"]["fdf_name"]).write_text(rec["inputs"]["fdf"], encoding="utf-8")
    for fname, entry in rec["inputs"]["pseudopotentials"].items():
        assert entry["repo_path"], fname
        shutil.copy2(REPO_ROOT / entry["repo_path"], tmp_path / fname)
    return tmp_path, rec


def _small_case() -> str:
    """Name of a stored run whose pseudopotentials are in the repository and which stores basis tables."""
    for case in fr.stored_cases():
        data = fr.load_case(case) or {"runs": {}}
        for run, rec in data["runs"].items():
            if rec["basis"] and all(e["repo_path"] for e in rec["inputs"]["pseudopotentials"].values()):
                return f"{case}/{run}"
    pytest.fail("no stored run with basis tables and repository pseudopotentials")


def test_replay_writes_the_run_and_refuses_another_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(fr.MODE_ENV, "frozen")
    name = _small_case()
    work, rec = _prepare(tmp_path / "ok", name)
    fdf = rec["inputs"]["fdf_name"]
    out, mode = fr.obtain_reference_run(name, work, fdf, lambda: pytest.fail("a frozen replay must not run"))
    assert mode == "frozen" and out.is_file()
    assert fr.parse_siesta_text(out.read_text()) == rec["results"]
    for fname, entry in rec["basis"].items():
        assert fr._sha256((work / fname).read_bytes()) == entry["sha256"]

    # a changed number of the input
    work2, _ = _prepare(tmp_path / "num", name)
    text = (work2 / fdf).read_text()
    m = re.search(r"\d+\.\d+", text)
    assert m is not None
    (work2 / fdf).write_text(text[: m.start()] + str(float(m.group()) + 0.001) + text[m.end():])
    with pytest.raises(fr.StaleReferenceError, match="differs"):
        fr.replay_run(name, work2, fdf, "x.out")
    # a different pseudopotential
    work3, _ = _prepare(tmp_path / "psml", name)
    psml = sorted(work3.glob("*.psml"))[0]
    psml.write_bytes(psml.read_bytes() + b"\n")
    with pytest.raises(fr.StaleReferenceError, match="pseudopotentials"):
        fr.replay_run(name, work3, fdf, "x.out")
    with pytest.raises(fr.StaleReferenceError, match="no frozen reference"):
        fr.stored_run("no_such_case/main")


def test_live_run_is_checked_for_drift(tmp_path: Path) -> None:
    """A live output equal to the stored one passes the drift check; a moved total energy does not."""
    name = _small_case()
    work, rec = _prepare(tmp_path, name)
    fdf, stdout = rec["inputs"]["fdf_name"], rec["outputs"]["stdout_name"]
    fr.replay_run(name, work, fdf, stdout)  # stands in for the live run
    fr.check_drift(name, work, fdf, stdout)
    text = (work / stdout).read_text()
    moved = re.sub(r"(siesta:\s+Total =\s+)([-0-9.]+)", lambda m: m.group(1) + f"{float(m.group(2)) + 1e-4:.6f}", text)
    assert moved != text
    (work / stdout).write_text(moved)
    with pytest.raises(fr.ReferenceDriftError, match="final.Total"):
        fr.check_drift(name, work, fdf, stdout)
    fr.check_drift(name, work, fdf, stdout, drift_atol=2e-4)


def test_private_strings_are_refused_and_names_validated() -> None:
    with pytest.raises(ValueError, match="private"):
        fr.assert_private_free(f"Executable : {Path.home()}/siesta", "header")
    fr.assert_private_free("Version : 5.4.2", "header")
    assert fr.split_reference("case") == ("case", "main") and fr.split_reference("a/b.c") == ("a", "b.c")
    with pytest.raises(ValueError):
        fr.split_reference("../x")


def test_excerpt_keeps_what_the_parser_reads() -> None:
    text = "\n".join([
        "Executable      : /somewhere/siesta", "Version         : 5.4.2", "* Directory : /somewhere", "",
        "WELCOME TO SIESTA", "siesta: Program's energy decomposition (eV):", "siesta: Ekin    =       10.000000",
        "siesta: Etot    =       -5.000000", "", "noise line", "siesta: Final energy (eV):",
        "siesta:         Total =      -5.000000", "siesta:         Fermi =      -1.500000",
        "siesta: Atomic forces (eV/Ang):", "siesta:      1    0.100000   -0.200000    0.300000", "",
        "InitMesh: MESH = 10 x 12 x 14 = 1680", ">> End of run:  14-DEC-2026  20:11:49", "Job completed",
    ])  # fmt: skip
    ex = fr.output_excerpt(text)
    assert "noise line" not in ex and not any("/somewhere" in ln or "End of run" in ln for ln in ex)
    full, cut = fr.parse_siesta_text(text), fr.parse_siesta_text("\n".join(ex))
    assert full == cut
    assert cut["energies"] == {"Ekin": 10.0, "Etot": -5.0, "final.Total": -5.0, "final.Fermi": -1.5}
    assert cut["forces"] == [[0.1, -0.2, 0.3]] and cut["mesh"] == [10, 12, 14]
    assert fr.compare_results(cut, full, 0.0) == []
    assert fr.compare_results({"a": [1.0, 2.0]}, {"a": [1.0, 2.1]}, 0.05) == ["a.1: 2.0 vs 2.1"]
