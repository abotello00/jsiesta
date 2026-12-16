"""Provenance of a run and the command-line conveniences (``--info``, ``--quiet``, ``--threads``, the cache).

Self-consistency tests of the interface: the record has its keys, is JSON, never raises (no git, minimal mode); the
report and ``<label>.json`` carry it; the command's flags do what they say. The two runs use the H2 molecule of
``test_input_validation.py`` (SZ, 80 Ry, Gamma, two SCF iterations); nothing here validates physics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import pytest

from jax_siesta.app import cli
from jax_siesta.app.provenance import (
    ENVIRONMENT_VARIABLES,
    JSON_SCHEMA_VERSION,
    collect_provenance,
    expected_cpp_threads,
    provenance_lines,
    source_info,
)
from jax_siesta.core.compilation import CACHE_ENV, cache_is_disabled, default_cache_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
_H2 = (
    "SystemLabel h2\nLatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
    "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\n"
    "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n"
    "%endblock AtomicCoordinatesAndAtomicSpecies\n"
    "PAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\nMeshCutoff 80 Ry\nMaxSCFIterations 2\nSCF.MustConverge F\n"
)
_KEYS = {
    "mode", "jsiesta_version", "source", "date_utc", "host", "platform", "python", "python_executable", "versions",
    "library", "devices", "threads", "compilation_cache", "environment", "input", "pseudopotentials", "basis_files",
    "invocation",
}


def test_record_has_its_keys_and_is_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JSIESTA_PROVENANCE", raising=False)
    prov = collect_provenance(input_file=PSEUDOS / "H.psml", pseudopotentials={"H": str(PSEUDOS / "H.psml")})
    assert set(prov) == _KEYS
    json.loads(json.dumps(prov))  # only JSON types
    assert prov["mode"] == "full" and prov["host"]
    assert set(prov["versions"]) == {"jax", "jaxlib", "numpy", "scipy", "spglib"}
    assert prov["versions"]["jax"] == jax.__version__
    assert "path" in prov["library"] and isinstance(prov["library"]["libxc"], bool)
    assert len(prov["input"]["sha256"]) == 64 and prov["pseudopotentials"]["H"]["sha256"] == prov["input"]["sha256"]
    assert prov["date_utc"].endswith("Z")
    lines = provenance_lines(prov)
    assert 6 <= len(lines) <= 10 and lines[0].startswith("jsiesta: provenance")


def test_minimal_mode_drops_host_and_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JSIESTA_PROVENANCE", "minimal")
    prov = collect_provenance(input_file=PSEUDOS / "H.psml", invocation="test")
    assert prov["mode"] == "minimal" and prov["host"] is None and prov["python_executable"] is None
    assert prov["input"] == {"file": "H.psml", "sha256": prov["input"]["sha256"]}
    assert "/" not in prov["library"].get("path", "") and prov["source"]["package_dir"] is None
    json.dumps(prov)


def test_source_info_never_raises_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "plain" / "jax_siesta"
    pkg.mkdir(parents=True)
    info = source_info(pkg)  # no .git above: installed or unknown, never an exception
    assert info["git_commit"] is None and info["kind"] in ("installed", "unknown")
    # a checkout without a git executable: the commit is read from the files of .git
    checkout = tmp_path / "checkout"
    (checkout / "jax_siesta").mkdir(parents=True)
    (checkout / ".git" / "refs" / "heads").mkdir(parents=True)
    (checkout / ".git" / "HEAD").write_text("ref: refs/heads/topic\n")
    (checkout / ".git" / "refs" / "heads" / "topic").write_text("0123456789abcdef0123456789abcdef01234567\n")
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin"))
    info = source_info(checkout / "jax_siesta")
    assert info["kind"] == "git checkout" and info["git_commit"].startswith("0123456789ab") and info["git_dirty"] is None


def test_cpp_thread_rule_matches_threading_hpp() -> None:
    assert expected_cpp_threads("", 16) == 8  # unset: at most 8
    assert expected_cpp_threads("3", 16) == 3
    assert expected_cpp_threads("32", 16) == 16  # capped by the hardware threads
    assert expected_cpp_threads("4abc", 16) == 4  # std::atoi reads the leading integer
    assert expected_cpp_threads("abc", 4) == 4 and expected_cpp_threads("0", 4) == 4  # invalid: default rule
    assert expected_cpp_threads("", 0) == 1  # unknown hardware


def test_header_json_and_quiet_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    fdf = tmp_path / "h2.fdf"
    fdf.write_text(_H2)
    assert cli.main([str(fdf), "--pseudo-dir", str(PSEUDOS), "--out-dir", "full"]) == 0
    out = capsys.readouterr().out
    assert "jsiesta: provenance (full record in <label>.json" in out
    assert f"  input       {fdf.resolve()} (sha256 " in out
    assert "jsiesta: Wall-clock time from the start of the process (s):" in out
    assert "jsiesta: Peak resident memory:" in out and "SCF: 2 iterations, the first" in out
    summary = json.loads((tmp_path / "full" / "h2.json").read_text())
    assert summary["schema_version"] == JSON_SCHEMA_VERSION
    assert set(summary["provenance"]) == _KEYS and summary["provenance"]["invocation"] == "jsiesta command"
    assert summary["provenance"]["input"]["path"] == str(fdf.resolve())
    assert {"input_and_basis", "scf_first_iteration", "scf_later_iterations_mean", "total"} <= set(summary["timings_s"])

    assert cli.main([str(fdf), "--pseudo-dir", str(PSEUDOS), "--out-dir", "quiet", "--quiet"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("jsiesta: Total = ") and "NOT converged after 2" in lines[0]
    assert (tmp_path / "quiet" / "h2.json").is_file()


def test_info_prints_the_installation(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv(CACHE_ENV, "off")
    assert cli.main(["--info"]) == 0
    out = capsys.readouterr().out
    assert "jsiesta: capabilities:" in out and "jsiesta: compiled library lookup" in out and "<- loaded" in out
    assert "jsiesta: compilation cache of the command: off" in out
    for name, _where, _effect in ENVIRONMENT_VARIABLES:
        assert f"  {name}" in out


def test_environment_table_is_documented() -> None:
    text = (REPO_ROOT / "docs" / "user_guide" / "running.rst").read_text(encoding="utf-8")
    for name, _where, _effect in ENVIRONMENT_VARIABLES:
        for part in name.split(", "):
            assert f"``{part}``" in text, f"{part} is missing from the environment table of running.rst"


def test_threads_flag_is_applied_before_the_library_loads(tmp_path: Path) -> None:
    script = (
        "import os\n"
        "import jax_siesta.core.ffi as ffi\n"
        "seen = []\n"
        "_load = ffi.load_ffi_library\n"
        "def load():\n"
        "    seen.append(os.environ.get('OMP_NUM_THREADS'))\n"
        "    return _load()\n"
        "ffi.load_ffi_library = load\n"
        "from jax_siesta.app import cli, provenance\n"
        "rc = cli.main(['--threads', '3', '--info'])\n"
        "print('RESULT', rc, seen[0], os.environ['JSIESTA_FFT_THREADS'], sorted(set(provenance.blas_threads().values())))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    env[CACHE_ENV] = "off"
    # The subprocess runs in tmp_path: put the repository first on its path, so that it imports this checkout's
    # jax_siesta whether or not the package is installed (A100 job 30625541: not installed, ModuleNotFoundError).
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), os.environ.get("PYTHONPATH")) if p)
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=tmp_path,
                         timeout=300, check=False)
    result = [ln for ln in res.stdout.splitlines() if ln.startswith("RESULT")]
    assert result, res.stdout + res.stderr
    _, rc, omp, fft, blas = result[0].split(" ", 4)
    assert (rc, omp, fft) == ("0", "3", "3")
    assert blas in ("[]", "[3]")  # every OpenBLAS found was set to three threads
    assert "C++ kernels 3 (expected)" in res.stdout


def test_cache_directory_and_opt_outs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the suite itself never uses the command's default cache (tests/conftest.py), unless a directory was chosen
    assert os.environ.get(CACHE_ENV) is not None
    import jaxlib.version

    from jax_siesta import __version__

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    expected = tmp_path / "xdg" / "jsiesta" / "compilation" / f"jsiesta-{__version__}_jaxlib-{jaxlib.version.__version__}"
    assert default_cache_dir() == expected
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert default_cache_dir() == tmp_path / "home" / ".cache" / "jsiesta" / "compilation" / expected.name
    assert all(cache_is_disabled(v) for v in ("off", "OFF", "0", "no", "false", " none "))
    assert not cache_is_disabled(None) and not cache_is_disabled(str(tmp_path))

    saved = {k: getattr(jax.config, k) for k in (
        "jax_compilation_cache_dir", "jax_persistent_cache_min_compile_time_secs",
        "jax_persistent_cache_min_entry_size_bytes",
    )}
    try:
        monkeypatch.setenv(CACHE_ENV, "off")
        assert cli._configure_cache(False)["state"].startswith("off")
        assert jax.config.jax_compilation_cache_dir is None
        monkeypatch.delenv(CACHE_ENV)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        assert cli._configure_cache(True)["state"] == "off (--no-cache)"
        on = cli._configure_cache(False)  # the command's default: on, below XDG_CACHE_HOME
        assert on["state"].startswith("on (default") and on["directory"] == str(expected)
        assert jax.config.jax_compilation_cache_dir == str(expected) and expected.is_dir()
        monkeypatch.setenv(CACHE_ENV, str(tmp_path / "chosen"))
        assert cli._configure_cache(False)["directory"] == str((tmp_path / "chosen").resolve())
        assert cli._would_be_cache(True)["state"] == "off"
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)
