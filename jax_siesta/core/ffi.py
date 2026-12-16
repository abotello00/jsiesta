"""Loader and registration helper for compiled C++/CUDA XLA FFI kernels.

Theory:
    Bridges JAX XLA compilation with compiled C++/CUDA kernels in
    ``libjsiesta_ffi`` for performance-critical bounded-sphere mesh loops
    and exchange-correlation evaluations.

Algorithm:
    Locates ``libjsiesta_ffi.so`` / ``libjsiesta_ffi.dylib`` (``JSIESTA_FFI_LIB``, else ``jax_siesta/_lib`` of
    an installed package, else ``cpp/build`` of the source tree), caches the ``ctypes.CDLL`` handle, and registers
    requested FFI symbols once with ``jax.extend.ffi`` (or ``jax.ffi``).

Invariants:
    - Idempotent target registration across repeated imports or JIT traces.
    - Exposes compile-time ``has_libxc`` and ``ffi_version`` metadata.

SIESTA Mapping:
    Infrastructure bridge for ``rhoofd``, ``vmat``, ``dfscf``, and ``libxc``.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import jax

try:
    from jax import ffi as _jax_ffi  # type: ignore[attr-defined]
except ImportError:
    from jax.extend import ffi as _jax_ffi  # type: ignore[no-redef,attr-defined,unused-ignore]


_REGISTERED_TARGETS: set[str] = set()
_CACHED_LIB: ctypes.CDLL | None = None


#: Library file names, in the order they are tried in each directory.
LIBRARY_NAMES = ("libjsiesta_ffi.so", "libjsiesta_ffi.dylib")
#: Directory of the library inside an installed package (``pip install .`` puts it there).
PACKAGE_LIB_DIR = Path(__file__).resolve().parent.parent / "_lib"
#: ``cpp/build`` of the source tree this module belongs to (the development set-up, ``make ffi``).
SOURCE_BUILD_DIR = Path(__file__).resolve().parent.parent.parent / "cpp" / "build"

_NOT_FOUND_HINT = (
    "Compiled jsiesta C++ FFI library (libjsiesta_ffi) not found. Looked for: {looked}. "
    "Install the package with `pip install <path to the jsiesta source>` (builds the library; needs CMake, a "
    "C++17 compiler and Libxc), or in a source tree build it with `LIBXC_ROOT=/path/to/libxc make ffi`, or set "
    "JSIESTA_FFI_LIB to the path of libjsiesta_ffi.so."
)


def ffi_library_candidates() -> list[tuple[str, Path]]:
    """The places searched for the compiled library, in order, as ``(origin, path)`` pairs.

    Theory:
        The library can come from three places: an explicit path, the installed package, or the build tree of a
        source checkout. Listing them lets ``jsiesta --info`` and error messages show exactly what was searched.

    Algorithm:
        ``("JSIESTA_FFI_LIB", path)`` when the variable is set, then ``("package", PACKAGE_LIB_DIR/name)`` and
        ``("source tree", SOURCE_BUILD_DIR/name)`` for each name of ``LIBRARY_NAMES``.

    Returns:
        Ordered list of candidates; the paths need not exist.

    Invariants:
        Pure function of the environment and of the module constants (tests monkeypatch them).

    SIESTA Mapping:
        None.
    """
    out: list[tuple[str, Path]] = []
    env_path = os.environ.get("JSIESTA_FFI_LIB")
    if env_path:
        out.append(("JSIESTA_FFI_LIB", Path(env_path)))
    out += [("package", PACKAGE_LIB_DIR / name) for name in LIBRARY_NAMES]
    out += [("source tree", SOURCE_BUILD_DIR / name) for name in LIBRARY_NAMES]
    return out


def find_ffi_library() -> Path:
    """Locate the compiled ``jsiesta_ffi`` shared library.

    Theory:
        Resolves the compiled C++ FFI shared library without hardcoding build trees.

    Algorithm:
        ``JSIESTA_FFI_LIB`` when it is set (an error if it is not a file), else the library installed in the
        package (``jax_siesta/_lib``, put there by ``pip install``), else ``cpp/build`` of the source tree
        (``make ffi``); see ``ffi_library_candidates``.

    Returns:
        Absolute path to the shared library.

    Invariants:
        Raises ``FileNotFoundError`` if no compiled FFI library is found; the message lists the paths searched.

    SIESTA Mapping:
        Analogous to runtime plugin/library discovery for C++ FFI kernels.
    """
    env_path = os.environ.get("JSIESTA_FFI_LIB")
    if env_path:
        candidate = Path(env_path).resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"JSIESTA_FFI_LIB={env_path} is not a file.")
    candidates = ffi_library_candidates()
    for _origin, candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(_NOT_FOUND_HINT.format(looked=", ".join(str(p) for _, p in candidates)))


def load_ffi_library() -> ctypes.CDLL:
    """Load and cache the ``jsiesta_ffi`` shared library via ``ctypes``.

    Theory:
        Provides direct ABI access for version checks and FFI capsule registration.

    Algorithm:
        Caches the loaded ``CDLL`` singleton for the process lifetime.

    Returns:
        Loaded ``ctypes.CDLL`` handle.

    Invariants:
        Returned handle exposes ``jsiesta_ffi_version`` and ``jsiesta_has_libxc``.

    SIESTA Mapping:
        FFI library bootstrapper.
    """
    global _CACHED_LIB
    if _CACHED_LIB is None:
        lib = ctypes.CDLL(str(find_ffi_library()))
        lib.jsiesta_ffi_version.restype = ctypes.c_int32
        lib.jsiesta_has_libxc.restype = ctypes.c_int32
        if hasattr(lib, "jsiesta_has_cuda"):
            lib.jsiesta_has_cuda.restype = ctypes.c_int32
        _CACHED_LIB = lib
    return _CACHED_LIB


def register_target(
    symbol_name: str,
    platform: str = "cpu",
    c_symbol: str | None = None,
) -> None:
    """Idempotently register an exported C/CUDA XLA FFI symbol with JAX.

    Theory:
        Binds a C++ ``XLA_FFI_Handler*`` symbol to an XLA custom call target name.

    Algorithm:
        Extracts the symbol pointer via ``ctypes`` and wraps it in ``ffi.pycapsule``.

    Parameters:
        symbol_name: Registered XLA FFI target name.
        platform: Target XLA platform (``"cpu"`` or ``"CUDA"``).
        c_symbol: Optional exported C symbol name in ``libjsiesta_ffi`` (defaults
            to ``symbol_name``).

    Invariants:
        Safe to call repeatedly across multiple JIT compilations.

    SIESTA Mapping:
        Registers FFI handlers for ``rhoofd``, ``vmat``, ``dfscf_grad``, ``na_grid``,
        and ``xc_eval``.
    """
    c_sym = c_symbol or symbol_name
    key = f"{platform}:{symbol_name}:{c_sym}"
    if key in _REGISTERED_TARGETS:
        return
    lib = load_ffi_library()
    fn = getattr(lib, c_sym)
    _jax_ffi.register_ffi_target(symbol_name, _jax_ffi.pycapsule(fn), platform=platform)
    _REGISTERED_TARGETS.add(key)


def register_grid_xc_target(target_name: str) -> None:
    """Register an FFI handler for CPU and (when compiled with CUDA) CUDA GPU backends.

    Theory:
        Binds both host CPU and device CUDA XLA FFI symbols under identical target names
        so JAX traces and executes seamlessly on either backend without Python branching.

    Algorithm:
        Registers ``target_name`` on ``platform="cpu"`` unconditionally and registers
        ``<target_name>_cuda`` on ``platform="CUDA"`` when ``jsiesta_has_cuda() == 1``.

    Parameters:
        target_name: Canonical XLA FFI target name (e.g. ``"jsiesta_rhoofd_f64"``).

    Invariants:
        Idempotent; never invokes CUDA registration on CPU-only builds.

    SIESTA Mapping:
        Unified CPU/CUDA FFI registration for real-space grid and XC evaluators.
    """
    register_target(target_name, platform="cpu")
    lib = load_ffi_library()
    cuda_sym = f"{target_name}_cuda"
    if hasattr(lib, "jsiesta_has_cuda") and bool(lib.jsiesta_has_cuda()) and hasattr(lib, cuda_sym):
        register_target(target_name, platform="CUDA", c_symbol=cuda_sym)


def ffi_ping(x: jax.Array) -> jax.Array:
    """Execute the C++ XLA FFI ``jsiesta_ffi_ping`` round-trip health kernel.

    Theory:
        Evaluates :math:`y = 2x + 1` in compiled C++ via XLA FFI.

    Algorithm:
        Ensures ``jsiesta_ffi_ping`` is registered and dispatches ``ffi_call``.

    Parameters:
        x: 1D float64 JAX array.

    Returns:
        1D float64 JAX array equal to ``2 * x + 1``.

    Invariants:
        Shape and float64 dtype are preserved.

    SIESTA Mapping:
        Infrastructure verification call for the XLA FFI bridge.
    """
    register_target("jsiesta_ffi_ping", platform="cpu")
    call = _jax_ffi.ffi_call(
        "jsiesta_ffi_ping",
        jax.ShapeDtypeStruct(x.shape, x.dtype),
    )
    return call(x)


def ffi_backend_info() -> dict[str, Any]:
    """Return compiled FFI library version and backend capabilities.

    Theory:
        Reports compile-time backend configuration (libxc linkage, FFI ABI version).

    Algorithm:
        Queries ``jsiesta_ffi_version``, ``jsiesta_has_libxc``, ``jsiesta_has_cuda`` and ``jsiesta_libxc_version``
        through the C ABI, and reads the build record ``jsiesta_ffi_build.json`` that CMake writes next to the
        library (absent for libraries configured before that record existed).

    Returns:
        Dictionary with ``ffi_version``, ``has_libxc``, ``has_cuda``, ``libxc_version`` (``"major.minor.micro"`` or
        ``None``), ``library_path`` and ``build`` (the build record, or ``None``).

    Invariants:
        Pure read-only metadata query.

    SIESTA Mapping:
        Replaces compile-time feature reporting in ``siesta_version_info``.
    """
    lib = load_ffi_library()
    has_cuda = bool(lib.jsiesta_has_cuda()) if hasattr(lib, "jsiesta_has_cuda") else False
    path = find_ffi_library()
    libxc_version: str | None = None
    query = getattr(lib, "jsiesta_libxc_version", None)
    if query is not None:
        a, b, c = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
        if query(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)) == 0:
            libxc_version = f"{a.value}.{b.value}.{c.value}"
    return {
        "ffi_version": int(lib.jsiesta_ffi_version()),
        "has_libxc": bool(lib.jsiesta_has_libxc()),
        "has_cuda": has_cuda,
        "libxc_version": libxc_version,
        "library_path": str(path),
        "build": read_build_info(path),
    }


def read_build_info(library_path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The build record ``jsiesta_ffi_build.json`` written by CMake next to a compiled library, or ``None``.

    Theory:
        Results depend on how the kernels were built (Libxc release, build type, compiler, the jaxlib whose FFI
        header was used); the record keeps that with the library.

    Algorithm:
        Reads the JSON file in the directory of ``library_path``; a missing or unreadable file gives ``None``.

    Parameters:
        library_path: Path of ``libjsiesta_ffi``.

    Returns:
        The parsed record or ``None``.

    Invariants:
        Never raises for a missing or malformed file.

    SIESTA Mapping:
        The compilation details of SIESTA's ``version_info`` header.
    """
    record = Path(library_path).parent / "jsiesta_ffi_build.json"
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
