r"""Persistent compilation cache for jsiesta's compiled functions.

Theory:
    XLA compiles every distinct (function, array shapes, static settings) once per process. A persistent cache keyed
    on the lowered program lets later processes load the executable instead of compiling it again; the program does
    not depend on the geometry (D-046: geometry enters as arguments), so every run with the same shapes hits.

Algorithm:
    Points ``jax_compilation_cache_dir`` at a directory and lowers the thresholds to zero, so that the many short
    compilations of a run are cached too (JAX's default keeps only compilations longer than one second).
    :func:`enable_compilation_cache` is called on import of :mod:`jax_siesta` when ``JSIESTA_COMPILATION_CACHE`` names
    a directory; it can also be called directly. The ``jsiesta`` command turns the cache on by default in
    :func:`default_cache_dir` (``$XDG_CACHE_HOME/jsiesta`` or ``~/.cache/jsiesta``, one subdirectory per jsiesta and
    jaxlib version); ``--no-cache`` or ``JSIESTA_COMPILATION_CACHE=off`` turn it off.

Invariants:
    Opt-in for the Python interface: without the environment variable or an explicit call, JAX's configuration is
    left unchanged (a library does not write to the home directory unasked). Results do not depend on whether an
    executable came from the cache. JAX's cache key already contains the compiled program, the compile options
    and the jaxlib version; the versioned directory keeps executables of different releases apart as well, so an
    upgrade starts from an empty directory and the old one can be deleted.

SIESTA Mapping:
    None; SIESTA is compiled ahead of time.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax

#: Environment variable naming the persistent compilation cache directory (created if missing).
CACHE_ENV = "JSIESTA_COMPILATION_CACHE"
#: Values of ``JSIESTA_COMPILATION_CACHE`` that turn the cache off (case-insensitive).
OFF_VALUES = frozenset({"off", "0", "no", "false", "none", "disable", "disabled"})


def cache_is_disabled(value: str | None) -> bool:
    """Whether a value of ``JSIESTA_COMPILATION_CACHE`` turns the cache off (``off``, ``0``, ``no``, ``false``...).

    Theory:
        The variable either names a directory or switches the cache off; an unset variable is neither.

    Algorithm:
        Case-insensitive comparison with ``OFF_VALUES`` after stripping blanks.

    Parameters:
        value: The value of the variable, or ``None`` when it is unset.

    Returns:
        ``True`` for an off value, ``False`` otherwise (unset included).

    Invariants:
        Pure function.

    SIESTA Mapping:
        None.
    """
    return value is not None and value.strip().lower() in OFF_VALUES


def default_cache_dir() -> Path:
    """Directory of the compilation cache that the ``jsiesta`` command uses by default.

    Theory:
        Executables compiled by one jsiesta / jaxlib pair must not be offered to another; one directory per pair
        makes that explicit (JAX's own key also contains the jaxlib version and the program).

    Algorithm:
        ``$XDG_CACHE_HOME/jsiesta`` (``~/.cache/jsiesta`` when the variable is unset or empty), then the
        subdirectory ``compilation/jsiesta-<version>_jaxlib-<version>``.

    Returns:
        The directory (not created).

    Invariants:
        Depends only on the environment and the installed versions.

    SIESTA Mapping:
        None.
    """
    import jaxlib.version

    from jax_siesta import __version__

    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    name = f"jsiesta-{__version__}_jaxlib-{jaxlib.version.__version__}"
    return Path(base).expanduser() / "jsiesta" / "compilation" / name


def cache_size_bytes(path: str | os.PathLike[str]) -> int:
    """Total size in bytes of the files below ``path`` (0 when it does not exist).

    Theory:
        JAX does not bound the cache without the optional ``filelock`` package, so its size is reported instead.

    Algorithm:
        Sum of ``stat().st_size`` over ``Path.rglob("*")``.

    Parameters:
        path: Cache directory.

    Returns:
        Size in bytes.

    Invariants:
        Never raises for a missing directory or a file removed during the walk.

    SIESTA Mapping:
        None.
    """
    root = Path(path)
    total = 0
    if not root.is_dir():
        return 0
    for item in root.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def enable_compilation_cache(path: str | os.PathLike[str] | None = None) -> Path | None:
    """Enable JAX's persistent compilation cache for every compilation of the process.

    Theory:
        See the module docstring: compiled executables are reused across processes with the same shapes.

    Algorithm:
        Resolves the directory (argument, else ``$JSIESTA_COMPILATION_CACHE``; an off value such as ``off`` or
        ``0`` in the variable disables it), creates it, and sets
        ``jax_compilation_cache_dir``, ``jax_persistent_cache_min_compile_time_secs = 0`` and
        ``jax_persistent_cache_min_entry_size_bytes = 0``.

    Parameters:
        path: Cache directory; ``None`` uses ``$JSIESTA_COMPILATION_CACHE``.

    Returns:
        The cache directory, or ``None`` when no directory was given or configured, or the variable says ``off``
        (nothing is changed then).

    Invariants:
        Idempotent; affects only compilations after the call.

    SIESTA Mapping:
        None.
    """
    value = os.fspath(path) if path is not None else os.environ.get(CACHE_ENV)
    if not value or (path is None and cache_is_disabled(value)):
        return None
    cache_dir = Path(value).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return cache_dir
