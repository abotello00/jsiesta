"""Packaging: where the compiled library is looked for, the build configuration, and (opt-in) a real install.

The fast tests check the lookup order of ``find_ffi_library`` with fake directories, the error texts, the
packaging metadata of ``pyproject.toml`` (no licence, only ``jax_siesta`` in the wheel, the sdist carries ``cpp/``)
and the Libxc rule of ``cpp/CMakeLists.txt`` (CMake configure only, about a second; skipped without CMake).

``JSIESTA_TEST_PACKAGING=1`` enables the slow test: build a wheel from this checkout, install it in a new virtual
environment and run ``examples/si_bulk`` outside the repository (needs ``uv``, a C++17 compiler, CMake, network
access to PyPI or a filled cache, and Libxc through ``LIBXC_ROOT``, ``CMAKE_PREFIX_PATH`` or pkg-config).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import pytest

import jax_siesta.core.ffi as ffi

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
SI_TOTAL_EV = -229.758552  # examples/si_bulk with the development environment (jax 0.12.1, Libxc 6.2.2; the same with jax 0.4.38)


def _fake_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    pkg, src = tmp_path / "pkg" / "_lib", tmp_path / "src" / "cpp" / "build"
    pkg.mkdir(parents=True)
    src.mkdir(parents=True)
    monkeypatch.setattr(ffi, "PACKAGE_LIB_DIR", pkg)
    monkeypatch.setattr(ffi, "SOURCE_BUILD_DIR", src)
    monkeypatch.delenv("JSIESTA_FFI_LIB", raising=False)
    return pkg, src


def test_lookup_order_env_then_package_then_source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg, src = _fake_dirs(tmp_path, monkeypatch)
    (src / "libjsiesta_ffi.so").write_bytes(b"")
    assert ffi.find_ffi_library() == (src / "libjsiesta_ffi.so").resolve()  # development set-up
    (pkg / "libjsiesta_ffi.so").write_bytes(b"")
    assert ffi.find_ffi_library() == (pkg / "libjsiesta_ffi.so").resolve()  # an installed package wins
    explicit = tmp_path / "elsewhere.so"
    explicit.write_bytes(b"")
    monkeypatch.setenv("JSIESTA_FFI_LIB", str(explicit))
    assert ffi.find_ffi_library() == explicit.resolve()  # the variable wins over both
    origins = [origin for origin, _ in ffi.ffi_library_candidates()]
    assert origins == ["JSIESTA_FFI_LIB", "package", "package", "source tree", "source tree"]


def test_lookup_errors_name_what_was_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg, src = _fake_dirs(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError) as err:
        ffi.find_ffi_library()
    text = str(err.value)
    assert str(pkg / "libjsiesta_ffi.so") in text and str(src / "libjsiesta_ffi.so") in text
    assert "pip install" in text and "make ffi" in text and "JSIESTA_FFI_LIB" in text
    monkeypatch.setenv("JSIESTA_FFI_LIB", str(tmp_path / "missing.so"))
    with pytest.raises(FileNotFoundError, match="JSIESTA_FFI_LIB=.*missing.so is not a file"):
        ffi.find_ffi_library()


def test_pyproject_declares_no_licence() -> None:
    project = PYPROJECT["project"]
    assert "license" not in project and "license-files" not in project
    assert not [c for c in project.get("classifiers", []) if c.startswith("License ::")]
    assert PYPROJECT["tool"]["scikit-build"]["wheel"]["license-files"] == []  # AUTHORS* is not a licence file
    assert not list(REPO_ROOT.glob("LICEN[CS]E*")) and not list(REPO_ROOT.glob("COPYING*"))


def test_build_configuration() -> None:
    build = PYPROJECT["build-system"]
    assert build["build-backend"] == "scikit_build_core.build"
    jaxlib_reqs = [r for r in build["requires"] if r.startswith("jaxlib")]
    # the oldest supported jaxlib's FFI header: the library then works with every later jaxlib
    assert any(r.startswith("jaxlib>=0.4.38,<0.5;") for r in jaxlib_reqs)
    runtime = [d for d in PYPROJECT["project"]["dependencies"] if d.startswith("jaxlib")]
    assert runtime == ["jaxlib>=0.4.38"]
    skb = PYPROJECT["tool"]["scikit-build"]
    assert skb["cmake"]["source-dir"] == "cpp" and skb["wheel"]["packages"] == ["jax_siesta"]
    assert "/cpp/**" in skb["sdist"]["include"] and skb["sdist"]["inclusion-mode"] == "explicit"
    assert not any(p.startswith(("/tests", "/docs", "/kg", "/logs")) for p in skb["sdist"]["include"])
    editable = [o for o in skb["overrides"] if o.get("if", {}).get("state") == "editable"]
    assert editable and editable[0]["wheel"]["cmake"] is False  # the dev set-up builds cpp/build with make ffi


def _cmake_configure(tmp_path: Path, env_extra: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    import jaxlib

    include = Path(jaxlib.__file__).parent / "include"
    env = {k: v for k, v in os.environ.items()
           if k not in ("LIBXC_ROOT", "JSIESTA_USE_LIBXC", "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH")}
    env.update(env_extra)
    build = tmp_path / f"build{len(list(tmp_path.iterdir()))}"
    return subprocess.run(
        ["cmake", "-S", str(REPO_ROOT / "cpp"), "-B", str(build), f"-DXLA_FFI_INCLUDE_DIR={include}", *args],
        capture_output=True, text=True, env=env, timeout=300, check=False,
    )


@pytest.mark.skipif(shutil.which("cmake") is None, reason="CMake not installed")
def test_cmake_requires_libxc_unless_opted_out(tmp_path: Path) -> None:
    res = _cmake_configure(tmp_path, {"LIBXC_ROOT": str(tmp_path / "no-libxc")})
    assert res.returncode != 0 and "does not contain Libxc" in res.stdout + res.stderr
    res = _cmake_configure(tmp_path, {})  # Libxc only where the system provides it
    text = res.stdout + res.stderr
    if res.returncode == 0:
        assert "Linked Libxc" in text
    else:
        assert "Libxc was not found, and JSIESTA_USE_LIBXC is ON" in text and "JSIESTA_USE_LIBXC=OFF" in text
    res = _cmake_configure(tmp_path, {"JSIESTA_USE_LIBXC": "OFF"})  # the explicit opt-out
    assert res.returncode == 0, res.stdout + res.stderr
    assert "JSIESTA_USE_LIBXC=OFF: built without Libxc" in res.stdout
    # The record of this third configure (build2): where the system has Libxc, the second one wrote a record too.
    record = tmp_path / "build2" / "jsiesta_ffi_build.json"
    info = ffi.read_build_info(record.parent / "libjsiesta_ffi.so")
    assert info is not None and info["libxc"] is False and info["build_type"] == "Release"


@pytest.mark.skipif(os.environ.get("JSIESTA_TEST_PACKAGING") != "1", reason="set JSIESTA_TEST_PACKAGING=1 (slow)")
@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not installed")
def test_wheel_install_runs_outside_the_checkout(tmp_path: Path) -> None:
    """Wheel from this checkout -> new venv -> ``jsiesta`` on ``examples/si_bulk`` with the packaged library."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "JSIESTA_FFI_LIB", "VIRTUAL_ENV")}
    env["JSIESTA_COMPILATION_CACHE"] = "off"
    run = {"env": env, "capture_output": True, "text": True, "check": False, "timeout": 1800}
    dist, venv = tmp_path / "dist", tmp_path / "venv"
    res = subprocess.run(["uv", "build", "--wheel", "-o", str(dist), str(REPO_ROOT)], **run)  # type: ignore[call-overload]
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    wheel = next(dist.glob("jsiesta-*.whl"))
    constraints = tmp_path / "constraints.txt"
    pins = [ln for ln in (REPO_ROOT / "requirements-dev.txt").read_text().splitlines()
            if ln.split("==")[0] in ("jax", "jaxlib", "numpy", "scipy", "spglib", "lxml", "ml_dtypes", "opt_einsum")]
    constraints.write_text("\n".join(pins) + "\n")
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    for cmd in (["uv", "venv", "-q", "--python", py, str(venv)],
                ["uv", "pip", "install", "-q", "--python", str(venv / "bin" / "python"), "-c", str(constraints),
                 str(wheel)]):
        res = subprocess.run(cmd, **run)  # type: ignore[call-overload]
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    work = tmp_path / "work"
    shutil.copytree(REPO_ROOT / "examples" / "si_bulk", work / "si_bulk")
    shutil.copytree(REPO_ROOT / "examples" / "pseudos", work / "pseudos")
    res = subprocess.run([str(venv / "bin" / "jsiesta"), "si_bulk/si.fdf", "--pseudo-dir", "pseudos", "--out-dir",
                          "out"], cwd=work, **run)  # type: ignore[call-overload]
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    compiled = next(ln for ln in res.stdout.splitlines() if ln.startswith("  compiled "))
    assert str(venv) in compiled and "jax_siesta/_lib/libjsiesta_ffi.so" in compiled  # the packaged library
    total = next(ln for ln in res.stdout.splitlines() if "Total =" in ln)
    assert float(total.split("=")[1]) == pytest.approx(SI_TOTAL_EV, abs=2e-6)
