r"""Provenance of a run: which code, libraries, machine, threads and input files produced the numbers.

Theory:
    A total energy is reproducible only with the program version, the versions of the numerical libraries, the
    build of the compiled kernels (with or without Libxc, which release), the thread counts, the environment
    variables that change the algorithm, and the exact input files. SIESTA prints part of this in its header
    (version, compiler, host); jsiesta records it as a plain dictionary, prints a compact block at the top of the
    report and stores the full dictionary in ``<label>.json``.

Algorithm:
    :func:`collect_provenance` gathers the record without ever raising: every probe (git, the compiled library,
    the JAX devices, OpenBLAS) is wrapped and reports a ``None`` or an ``"error"`` entry instead. Git is asked with
    a short timeout and ``--no-optional-locks`` (no index refresh); without a checkout the record says how the
    package was installed (``direct_url.json`` of the distribution). Thread counts of the C++ kernels follow the
    rule of ``cpp/include/jsiesta/threading.hpp`` evaluated in Python and are labelled "expected"; the OpenBLAS
    counts are read from the loaded libraries. :func:`provenance_lines` formats the compact block,
    :func:`info_lines` the output of ``jsiesta --info``.

Invariants:
    - The dictionary contains only JSON types.
    - ``JSIESTA_PROVENANCE=minimal`` drops the host name and every directory: paths become bare file names and the
      values of path-valued environment variables become ``"(set)"``.
    - The user name is never recorded.

SIESTA Mapping:
    The header of a SIESTA output (``siesta_version_info``: version, compiler flags, host, date) and the
    ``Libxc`` line.
"""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jax_siesta.app.calculation import Calculation

#: Version of the layout of ``<label>.json`` (``Results.to_dict``); raised when a key changes meaning or is removed.
JSON_SCHEMA_VERSION = 1
#: Environment variable selecting the provenance detail: ``minimal`` drops host name and paths.
PROVENANCE_ENV = "JSIESTA_PROVENANCE"

#: Environment variables recorded when they are set (plus every ``JAX_*``).
RECORDED_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "JSIESTA_FFT_THREADS",
    "JSIESTA_K_BATCH",
    "JSIESTA_GRID_DENSE_BLOCK_LIMIT",
    "JSIESTA_COMPILATION_CACHE",
    "JSIESTA_FFI_LIB",
    "JSIESTA_PROVENANCE",
    "SIESTA_PS_PATH",
    "CUDA_VISIBLE_DEVICES",
    "XLA_FLAGS",
    "XDG_CACHE_HOME",
)
_PATH_ENV = frozenset({"JSIESTA_COMPILATION_CACHE", "JSIESTA_FFI_LIB", "SIESTA_PS_PATH", "XDG_CACHE_HOME"})

#: The environment variables jsiesta honours: ``(name, read by, effect)``. The same table is in
#: ``docs/user_guide/running.rst`` (``tests/test_provenance.py`` checks that every name is there).
ENVIRONMENT_VARIABLES: tuple[tuple[str, str, str], ...] = (
    ("OMP_NUM_THREADS", "C++ kernels", "threads of the C++ kernels (capped by the hardware threads; default: at most 8)"),
    ("JSIESTA_FFT_THREADS", "down-folding", "threads of the plane-wave FFTs (scipy.fft workers; default -1 = all cores)"),
    ("JSIESTA_K_BATCH", "eigensolver", "k-points per chunk of the k-point loop (0 = all; default from a 64 MiB budget)"),
    ("JSIESTA_COMPILATION_CACHE", "compilation", "directory of the persistent compilation cache, or off; the jsiesta "
     "command defaults to $XDG_CACHE_HOME/jsiesta, the Python interface to no cache"),
    ("XDG_CACHE_HOME", "compilation", "base of the default cache directory of the jsiesta command (default ~/.cache)"),
    ("JSIESTA_FFI_LIB", "library lookup", "path of libjsiesta_ffi.so, searched before the package and cpp/build"),
    ("JSIESTA_PROVENANCE", "provenance", "minimal: no host name and no directories in the report and <label>.json"),
    ("SIESTA_PS_PATH", "pseudopotentials", "directories searched for <Label>.psml after --pseudo-dir and the input's"),
    ("JSIESTA_GRID_PLAN_VERBOSE", "C++ kernels", "print the size of the mesh plan when it is built (diagnostics)"),
    ("JSIESTA_GRID_DENSE_BLOCK_LIMIT", "C++ kernels", "entries of the atom-pair table above which the mesh plan uses "
     "a hash (default 64e6)"),
    ("JSIESTA_CUDA_*", "GPU build", "tuning of the CUDA mesh plan (PLAN_STREAM, PLAN_PIN, PLAN_OVERLAP, "
     "PLAN_CHUNK_MB, PLAN_CHUNK_VALS, PLAN_VERBOSE, GRID_LEGACY, XC_LIBXC), for A/B runs"),
    ("CUDA_VISIBLE_DEVICES, XLA_FLAGS, JAX_*", "JAX", "JAX's own settings (devices, XLA options); recorded in the provenance"),
    ("LIBXC_ROOT, JSIESTA_USE_LIBXC, JSIESTA_ENABLE_CUDA", "build", "Libxc location, Libxc opt-out (OFF) and the GPU "
     "kernels, for pip install and make ffi"),
    ("JSIESTA_<KEY>, JSIESTA_SIESTA_REF_CACHE", "test suite", "external references of the tests "
     "(tests/external_refs.toml) and the replay cache of SIESTA runs"),
)

#: Optional Python packages and the feature each one enables (``jsiesta --info``).
OPTIONAL_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("ase", "ase", "ASE calculator, relaxations, ASE file formats"),
    ("netCDF4", "netCDF4", ".nc files (CDF.Save)"),
    ("h5py", "h5py", ".downfold.h5 files"),
    ("dftd3", "dftd3", "DFT-D3 dispersion"),
    ("matplotlib", "matplotlib", "plots"),
    ("pybobyqa", "Py-BOBYQA", "derivative-free basis optimisation"),
)

_LIBXC_FAMILIES = (
    "with Libxc: LDA and GGA through Libxc, meta-GGAs (SCAN, R2SCAN, R2SCAN01, TPSS), hybrids (HSE06, PBE0, B3LYP) "
    "and LIBXC-<x>+<c>"
)
_BUILTIN_FAMILIES = "without Libxc: built-in LDA (CA/PZ, PW92) and GGA (PBE, PBEsol) only; no meta-GGAs or hybrids"


def provenance_mode() -> str:
    """``"minimal"`` when ``JSIESTA_PROVENANCE=minimal``, else ``"full"``.

    Theory:
        Host names and directories can be private; a minimal record keeps everything else.

    Algorithm:
        Case-insensitive comparison of the environment variable.

    Returns:
        ``"minimal"`` or ``"full"``.

    Invariants:
        Any other value means ``"full"``.

    SIESTA Mapping:
        None.
    """
    return "minimal" if os.environ.get(PROVENANCE_ENV, "").strip().lower() == "minimal" else "full"


def expected_cpp_threads(omp_num_threads: str | None = None, hardware_threads: int | None = None) -> int:
    """Threads the C++ kernels use for large work, by the rule of ``jsiesta::threading::thread_count``.

    Theory:
        The C++ library does not report its thread count; the rule is simple enough to evaluate here.

    Algorithm:
        ``OMP_NUM_THREADS`` (when it parses to an integer >= 1) capped by the hardware threads; otherwise the
        hardware threads capped at 8. Small work (below 512 items) runs on one thread in the kernels.

    Parameters:
        omp_num_threads: Value of ``OMP_NUM_THREADS`` (default: the environment).
        hardware_threads: Hardware threads (default ``os.cpu_count()``, like ``std::thread::hardware_concurrency``).

    Returns:
        Thread count, at least 1.

    Invariants:
        Same result as ``thread_count(work >= 512)`` of ``cpp/include/jsiesta/threading.hpp``.

    SIESTA Mapping:
        ``OMP_NUM_THREADS`` of SIESTA's OpenMP build.
    """
    env = os.environ.get("OMP_NUM_THREADS") if omp_num_threads is None else omp_num_threads
    hc = (os.cpu_count() or 0) if hardware_threads is None else hardware_threads
    if env:
        match = re.match(r"\s*([+-]?\d+)", env)  # std::atoi: the leading integer, 0 when there is none
        n = int(match.group(1)) if match else 0
        if n >= 1:
            return n if hc == 0 else min(n, hc)
    return 1 if hc == 0 else min(hc, 8)


def _openblas_libraries() -> list[tuple[str, Any]]:
    """The OpenBLAS libraries loaded in this process (from ``/proc/self/maps``), as ``(path, CDLL)``."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            paths = sorted({line.split()[-1] for line in fh if "openblas" in line.lower() and ".so" in line})
    except OSError:
        return []
    out = []
    for path in paths:
        try:
            out.append((path, ctypes.CDLL(path)))
        except OSError:
            continue
    return out


_BLAS_GET = ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads", "openblas_get_num_threads64_",
             "openblas_get_num_threads")
_BLAS_SET = ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads", "openblas_set_num_threads64_",
             "openblas_set_num_threads")


def blas_threads() -> dict[str, int]:
    """Thread count of each loaded OpenBLAS (numpy's, scipy's; jaxlib's CPU LAPACK uses scipy's).

    Theory:
        The dense eigensolver runs in LAPACK; its thread count is a property of the loaded BLAS, not of jsiesta.

    Algorithm:
        Calls the ``*_get_num_threads`` symbol of each OpenBLAS mapped into the process (Linux).

    Returns:
        ``{library file name: threads}``; empty when none is found or on other systems.

    Invariants:
        Read-only; never raises.

    SIESTA Mapping:
        None.
    """
    out: dict[str, int] = {}
    for path, lib in _openblas_libraries():
        for sym in _BLAS_GET:
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn.restype = ctypes.c_int
                out[Path(path).name] = int(fn())
                break
    return out


def limit_blas_threads(n_threads: int) -> dict[str, int]:
    """Set the thread count of every loaded OpenBLAS (``jsiesta --threads``).

    Theory:
        OpenBLAS reads ``OPENBLAS_NUM_THREADS`` when it is loaded, which happens on ``import numpy``, before the
        command parses its arguments; its run-time setter still applies.

    Algorithm:
        Calls ``*_set_num_threads(n)`` of each OpenBLAS mapped into the process, then reads the counts back.

    Parameters:
        n_threads: Threads (>= 1).

    Returns:
        The counts after the call, as :func:`blas_threads`.

    Invariants:
        Never raises; does nothing where no OpenBLAS is found.

    SIESTA Mapping:
        None.
    """
    for _path, lib in _openblas_libraries():
        for sym in _BLAS_SET:
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn.argtypes = [ctypes.c_int]
                fn(int(n_threads))
                break
    return blas_threads()


def sha256_file(path: str | os.PathLike[str]) -> str | None:
    """SHA-256 of a file's bytes as a hexadecimal string, or ``None`` when it cannot be read.

    Theory:
        A digest identifies the exact input; two runs with equal digests read the same text.

    Algorithm:
        ``hashlib.sha256`` over the file in 1 MiB blocks.

    Parameters:
        path: File.

    Returns:
        64 hexadecimal digits or ``None``.

    Invariants:
        Never raises.

    SIESTA Mapping:
        None.
    """
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    """Output of ``git -C root --no-optional-locks <args>`` (5 s timeout), or ``None``."""
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "--no-optional-locks", *args], capture_output=True, text=True, timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def _head_from_files(git_dir: Path) -> str | None:
    """Commit of ``HEAD`` read from the files of a ``.git`` directory (when ``git`` cannot be run)."""
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(None, 1)[1]
        ref_file = git_dir / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()
        for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except (OSError, IndexError):
        return None
    return None


def source_info(package_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Where the running jsiesta comes from: a git checkout (commit, dirty) or an installed distribution.

    Theory:
        A version number does not identify development code; a commit with a dirty flag does. An installed wheel
        has no repository, but its installer records how it was installed.

    Algorithm:
        When the directory above the package has ``.git``: ``git rev-parse HEAD`` and ``git status --porcelain
        --untracked-files=no`` (dirty when not empty), falling back to the files of ``.git`` without the dirty flag.
        Otherwise ``direct_url.json`` of the ``jsiesta`` distribution (editable or not, and from where).

    Parameters:
        package_dir: Directory of the ``jax_siesta`` package (default: the running one).

    Returns:
        ``{"kind": "git checkout" | "installed" | "unknown", "git_commit", "git_dirty", "install", "package_dir"}``.

    Invariants:
        Never raises; missing information is ``None``.

    SIESTA Mapping:
        The ``Compilation`` lines of SIESTA's header.
    """
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent.parent
    root = pkg.parent
    out: dict[str, Any] = {"kind": "unknown", "git_commit": None, "git_dirty": None, "install": None,
                           "package_dir": str(pkg)}
    git_entry = root / ".git"
    if git_entry.exists():
        out["kind"] = "git checkout"
        commit = _git(root, "rev-parse", "HEAD")
        if commit:
            status = _git(root, "status", "--porcelain", "--untracked-files=no")
            out["git_commit"] = commit
            out["git_dirty"] = None if status is None else bool(status)
        elif git_entry.is_dir():
            out["git_commit"] = _head_from_files(git_entry)
    try:
        # A stale jsiesta.egg-info in the current directory can shadow the installed metadata: prefer the
        # distribution that has a direct_url.json, then one that lists the package files.
        dists = list(importlib.metadata.distributions(name="jsiesta"))
        text = None
        installed_here = False
        for dist in dists:
            text = dist.read_text("direct_url.json")
            if text:
                break
        for dist in dists:
            installed_here = installed_here or any(str(f).startswith("jax_siesta/") for f in (dist.files or []))
        if text:
            data = json.loads(text)
            editable = bool(data.get("dir_info", {}).get("editable"))
            how = "editable install" if editable else "installed"
            out["install"] = f"{how} from {data.get('url', '?')}"
        elif installed_here:
            out["install"] = "installed (no direct_url.json: from an index or a wheel file)"
        if out["kind"] == "unknown" and (installed_here or text):
            out["kind"] = "installed"
    except (ValueError, OSError):
        pass
    return out


def _versions() -> dict[str, str | None]:
    """Installed versions of the numerical dependencies (``None`` when absent)."""
    out: dict[str, str | None] = {}
    for name in ("jax", "jaxlib", "numpy", "scipy", "spglib"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _library() -> dict[str, Any]:
    """``ffi_backend_info()`` of the compiled library, or ``{"error": ...}`` when it cannot be loaded."""
    try:
        from jax_siesta.core.ffi import ffi_backend_info

        info = ffi_backend_info()
    except Exception as exc:  # noqa: BLE001 - provenance must not fail the run
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "path": info["library_path"], "ffi_version": info["ffi_version"], "libxc": info["has_libxc"],
        "libxc_version": info.get("libxc_version"), "cuda": info["has_cuda"], "build": info.get("build"),
    }


def _devices() -> dict[str, Any]:
    """Default JAX backend and its devices."""
    try:
        import jax

        return {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()]}
    except Exception as exc:  # noqa: BLE001
        return {"backend": None, "devices": [], "error": f"{type(exc).__name__}: {exc}"}


def _threads() -> dict[str, Any]:
    """Thread counts: C++ kernels and XLA expected by rule, OpenBLAS read from the libraries."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count() or 1
    fft = os.environ.get("JSIESTA_FFT_THREADS", "-1")
    return {
        "cpp_kernels_expected": expected_cpp_threads(),
        "cpp_rule": "OMP_NUM_THREADS capped by the hardware threads, else at most 8 (cpp/include/jsiesta/threading.hpp)",
        "hardware_threads": os.cpu_count(),
        "xla_cpu_expected": affinity,
        "fft_workers": fft,
        "openblas": blas_threads(),
    }


def _environment(minimal: bool) -> dict[str, str]:
    """The recorded environment variables that are set (path values hidden in minimal mode)."""
    names = list(RECORDED_ENV) + sorted(k for k in os.environ if k.startswith("JAX_"))
    out = {}
    for name in names:
        if name in os.environ:
            out[name] = "(set)" if minimal and name in _PATH_ENV else os.environ[name]
    return out


def _file_record(path: str | os.PathLike[str] | None, minimal: bool) -> dict[str, Any] | None:
    """``{"path" | "file": ..., "sha256": ...}`` for a file, or ``None``."""
    if path is None or str(path).startswith("<"):
        return None if path is None else {"path": str(path), "sha256": None}
    p = Path(path)
    return {("file" if minimal else "path"): (p.name if minimal else str(p.resolve())), "sha256": sha256_file(p)}


def collect_provenance(
    calc: Calculation | None = None,
    *,
    input_file: str | os.PathLike[str] | None = None,
    pseudopotentials: dict[str, str] | None = None,
    invocation: str = "Python interface",
) -> dict[str, Any]:
    """The provenance record of a run as a plain dictionary (JSON types only).

    Theory:
        See the module docstring: what is needed to say where a number came from and to reproduce it.

    Algorithm:
        Version, source (:func:`source_info`), UTC date, host, platform, Python, dependency versions, the compiled
        library (``ffi_backend_info`` and its build record), JAX backend and devices, thread counts, the persistent
        compilation cache, recorded environment variables, and the SHA-256 of the input file and of every
        pseudopotential (and ``.ion.xml`` basis file) of ``calc``. ``JSIESTA_PROVENANCE=minimal`` drops host and
        directories.

    Parameters:
        calc: The calculation (input file and pseudopotentials are taken from its ``info``).
        input_file: Input file, overriding ``calc.info["input_file"]``.
        pseudopotentials: ``{label: path}``, overriding those of ``calc``.
        invocation: How the run was started (``"jsiesta command"`` or ``"Python interface"``).

    Returns:
        Dictionary with the keys ``mode``, ``jsiesta_version``, ``source``, ``date_utc``, ``host``, ``platform``,
        ``python``, ``versions``, ``library``, ``devices``, ``threads``, ``compilation_cache``, ``environment``,
        ``input``, ``pseudopotentials``, ``basis_files`` and ``invocation``.

    Invariants:
        Never raises; JSON-serialisable.

    SIESTA Mapping:
        The header of a SIESTA output.
    """
    from jax_siesta import __version__

    minimal = provenance_mode() == "minimal"
    info = calc.info if calc is not None else {}
    if input_file is None:
        input_file = info.get("input_file")
    basis = info.get("basis", {}) if isinstance(info.get("basis"), dict) else {}
    if pseudopotentials is None:
        pseudopotentials = {lbl: b["pseudopotential"] for lbl, b in basis.items() if b.get("pseudopotential")}
    basis_files = {lbl: b["source"] for lbl, b in basis.items() if b.get("source") not in (None, "generated")}
    source = source_info()
    library = _library()
    try:
        import jax

        cache_dir = getattr(jax.config, "jax_compilation_cache_dir", None)
    except Exception:  # noqa: BLE001
        cache_dir = None
    if minimal:
        source["package_dir"] = None
        if source.get("install"):
            source["install"] = source["install"].split(" from ")[0]
        if "path" in library:
            library["path"] = Path(library["path"]).name
            if isinstance(library.get("build"), dict):
                library["build"] = {k: v for k, v in library["build"].items() if k != "libxc_location"}
        if cache_dir:
            cache_dir = "(on)"
    return {
        "mode": "minimal" if minimal else "full",
        "jsiesta_version": __version__,
        "source": source,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": None if minimal else socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": None if minimal else os.path.realpath(sys.executable),
        "versions": _versions(),
        "library": library,
        "devices": _devices(),
        "threads": _threads(),
        "compilation_cache": cache_dir,
        "environment": _environment(minimal),
        "input": _file_record(input_file, minimal),
        "pseudopotentials": {lbl: _file_record(p, minimal) for lbl, p in pseudopotentials.items()},
        "basis_files": {lbl: _file_record(p, minimal) for lbl, p in basis_files.items()},
        "invocation": invocation,
    }


def _short(digest: str | None) -> str:
    """First 12 hexadecimal digits of a digest."""
    return "-" if not digest else digest[:12]


def _source_text(source: dict[str, Any]) -> str:
    """One-line description of where the code comes from."""
    if source.get("git_commit"):
        dirty = source.get("git_dirty")
        flag = " (uncommitted changes)" if dirty else ("" if dirty is False else " (dirty: unknown)")
        return f"git {source['git_commit'][:12]}{flag}"
    return source.get("install") or source.get("kind") or "unknown"


def _library_text(lib: dict[str, Any]) -> str:
    """One-line description of the compiled library."""
    if "error" in lib:
        return f"not loaded ({lib['error']})"
    build = lib.get("build") or {}
    libxc = f"Libxc {lib.get('libxc_version') or 'yes'}" if lib.get("libxc") else "no Libxc"
    extra = ""
    if build:
        extra = f", {build.get('build_type') or '?'} build, {build.get('compiler', '?')}, FFI header of jaxlib " \
                f"{build.get('jaxlib_headers', '?')}"
    return f"{lib.get('path')} ({libxc}, CUDA {'yes' if lib.get('cuda') else 'no'}{extra})"


def provenance_lines(prov: dict[str, Any]) -> list[str]:
    """The compact provenance block printed at the top of the report (8 to 10 lines).

    Theory:
        Enough to identify the code, the libraries, the machine and the inputs at a glance; the full record is in
        ``<label>.json``.

    Algorithm:
        Formats the dictionary of :func:`collect_provenance`; digests are shortened to 12 hexadecimal digits.

    Parameters:
        prov: Result of :func:`collect_provenance`.

    Returns:
        Lines without trailing newlines.

    Invariants:
        Never raises for a record with missing entries.

    SIESTA Mapping:
        The header of a SIESTA output.
    """
    v = prov.get("versions", {})
    th = prov.get("threads", {})
    dev = prov.get("devices", {})
    env = prov.get("environment", {})
    blas = th.get("openblas") or {}
    blas_text = ", OpenBLAS " + "/".join(str(n) for n in blas.values()) if blas else ""
    host = prov.get("host") or "(host not recorded)"
    lines = [
        "jsiesta: provenance (full record in <label>.json; JSIESTA_PROVENANCE=minimal drops host and paths):",
        f"  code        jsiesta {prov.get('jsiesta_version')}, {_source_text(prov.get('source', {}))}",
        f"  run         {prov.get('date_utc')} on {host}, {prov.get('platform')}, Python {prov.get('python')}",
        f"  libraries   jax {v.get('jax')}, jaxlib {v.get('jaxlib')}, numpy {v.get('numpy')}, scipy {v.get('scipy')}, "
        f"spglib {v.get('spglib')}",
        f"  compiled    {_library_text(prov.get('library', {}))}",
        f"  devices     {dev.get('backend')}: {', '.join(dev.get('devices', [])) or '-'}",
        f"  threads     C++ kernels {th.get('cpp_kernels_expected')} (expected), XLA CPU {th.get('xla_cpu_expected')} "
        f"(expected){blas_text}; compilation cache {prov.get('compilation_cache') or 'off'}",
    ]
    if env:
        lines.append("  environment " + ", ".join(f"{k}={val}" for k, val in env.items()))
    inp = prov.get("input")
    pseudos = prov.get("pseudopotentials", {})
    if inp:
        name = inp.get("path") or inp.get("file")
        lines.append(f"  input       {name} (sha256 {_short(inp.get('sha256'))})")
    if pseudos:
        lines.append("  pseudos     " + ", ".join(
            f"{lbl} {Path(rec.get('path') or rec.get('file') or '?').name} ({_short(rec.get('sha256'))})"
            for lbl, rec in pseudos.items() if rec
        ))
    return lines


def capabilities() -> dict[str, Any]:
    """What this installation can do: Libxc and the functional families, CUDA, the optional Python packages.

    Theory:
        Meta-GGAs and hybrids need Libxc in the compiled library; some outputs need optional packages.

    Algorithm:
        ``ffi_backend_info`` and ``importlib.util.find_spec`` (the packages are not imported).

    Returns:
        ``{"libxc", "libxc_version", "functionals", "cuda", "optional": {module: version or None}}``.

    Invariants:
        Never raises.

    SIESTA Mapping:
        None.
    """
    lib = _library()
    optional: dict[str, str | None] = {}
    for module, dist, _what in OPTIONAL_PACKAGES:
        found = importlib.util.find_spec(module) is not None
        version = None
        if found:
            try:
                version = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                version = "installed"
        optional[module] = version
    has_libxc = bool(lib.get("libxc"))
    return {
        "libxc": has_libxc,
        "libxc_version": lib.get("libxc_version"),
        "functionals": _LIBXC_FAMILIES if has_libxc else _BUILTIN_FAMILIES,
        "cuda": bool(lib.get("cuda")),
        "optional": optional,
    }


def info_lines(prov: dict[str, Any], cache: dict[str, Any] | None = None) -> list[str]:
    """What ``jsiesta --info`` prints: provenance, capabilities, library lookup, cache and environment variables.

    Theory:
        One command that answers "what is installed, where is it, and what does the environment change".

    Algorithm:
        :func:`provenance_lines`, :func:`capabilities`, ``ffi_library_candidates`` with the one found marked,
        the compilation cache (directory, state and size) and the table ``ENVIRONMENT_VARIABLES``.

    Parameters:
        prov: Result of :func:`collect_provenance`.
        cache: ``{"directory": str | None, "state": str, "size_bytes": int}`` of the command's cache.

    Returns:
        Lines without trailing newlines.

    Invariants:
        Never raises.

    SIESTA Mapping:
        ``siesta --version``-like output.
    """
    from jax_siesta.core.ffi import ffi_library_candidates

    caps = capabilities()
    found = prov.get("library", {}).get("path")
    lines = provenance_lines(prov)
    lines += [
        "",
        "jsiesta: capabilities:",
        f"  Libxc       {'yes, ' + str(caps['libxc_version']) if caps['libxc'] else 'no'}",
        f"  functionals {caps['functionals']}",
        f"  CUDA        {'yes' if caps['cuda'] else 'no'} (JAX backend {prov.get('devices', {}).get('backend')})",
        "  optional    " + ", ".join(
            f"{name} {ver}" if ver else f"{name} (not installed: {what})"
            for (name, _dist, what), ver in zip(OPTIONAL_PACKAGES, caps["optional"].values(), strict=True)
        ),
        "",
        "jsiesta: compiled library lookup (first existing file wins):",
    ]
    try:
        candidates = ffi_library_candidates()
    except Exception:  # noqa: BLE001
        candidates = []
    found_resolved = str(Path(found).resolve()) if found and Path(found).is_absolute() else found
    for i, (origin, path) in enumerate(candidates, start=1):
        exists = path.is_file()
        mark = "  <- loaded" if exists and str(path.resolve()) == found_resolved else ("" if exists else "  (absent)")
        lines.append(f"  {i}. {origin:<16s}{path}{mark}")
    if cache is not None:
        size = cache.get("size_bytes", 0) / 1024.0**2
        lines += ["", f"jsiesta: compilation cache of the command: {cache.get('state')}"
                  + (f", {cache['directory']} ({size:.1f} MiB; delete the directory to clear it)"
                     if cache.get("directory") else "")]
    lines += ["", "jsiesta: environment variables (docs/user_guide/running.rst):"]
    for name, where, effect in ENVIRONMENT_VARIABLES:
        value = os.environ.get(name) if name.isidentifier() else None
        now = f"  [set: {value}]" if value is not None else ""
        lines.append(f"  {name}{now}")
        lines.append(f"      {where}: {effect}")
    return lines


__all__ = [
    "ENVIRONMENT_VARIABLES",
    "JSON_SCHEMA_VERSION",
    "OPTIONAL_PACKAGES",
    "PROVENANCE_ENV",
    "RECORDED_ENV",
    "blas_threads",
    "capabilities",
    "collect_provenance",
    "expected_cpp_threads",
    "info_lines",
    "limit_blas_threads",
    "provenance_lines",
    "provenance_mode",
    "sha256_file",
    "source_info",
]
