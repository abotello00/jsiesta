r"""The ``jsiesta`` command: run a SIESTA input file.

Theory:
    SIESTA is driven by one input file and writes a text log plus files named after ``SystemLabel``. The command
    reproduces that way of working for the static single-point scope of jsiesta, so existing inputs can be tried
    without writing Python.

Algorithm:
    ``Calculation.from_fdf`` -> ``Calculation.run`` (log to standard output) -> ``write_outputs``. As with
    SIESTA the input may be given on standard input (``jsiesta < in.fdf > out``); it may also be a file argument.
    The run directory, where restart files are read and output files written, is ``--out-dir`` or the current
    directory; ``%include`` files and pseudopotentials are looked up next to the input file.

Invariants:
    - Exit status 0 for a converged run (or a successful ``--check``); 1 when the SCF did not converge and
      ``SCF.MustConverge`` is true (the default, as in SIESTA); 2 for errors in the input (including options
      jsiesta does not implement, unless ``--ignore-unsupported``) and for a missing compiled library; 3 for a
      numerical breakdown of the SCF or an internal error.
    - No failure prints a Python traceback unless ``--traceback`` is given; each is reported in one message on
      standard error.
    - Warnings are printed in the header, repeated at the end of the output and written to standard error.
    - Output files are written in the run directory, never next to the package; forces, eigenvalues and bands of
      a run that did not converge get the suffix ``.unconverged``.
    - The persistent compilation cache is on by default for the command (``default_cache_dir``), off with
      ``--no-cache`` or ``JSIESTA_COMPILATION_CACHE=off``; the Python interface leaves it off unless asked.
    - The report starts with the provenance block and ends with the wall time measured from the start of the
      process (imports included) and the peak resident memory.

SIESTA Mapping:
    The ``siesta`` executable for ``MD.TypeOfRun`` single point.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import traceback
from typing import Any
import warnings

from jax_siesta.app import report
from jax_siesta.app.calculation import Calculation, Results
from jax_siesta.app.errors import InputError, InstallationError, JSiestaWarning, NumericalBreakdownError
from jax_siesta.app.outputs import write_outputs
from jax_siesta.app.provenance import collect_provenance, info_lines, limit_blas_threads
from jax_siesta.core.compilation import (
    CACHE_ENV,
    cache_is_disabled,
    cache_size_bytes,
    default_cache_dir,
    enable_compilation_cache,
)

_INPUT_ERRORS = (InputError, ValueError, FileNotFoundError, KeyError, IndexError)
_QUIET = False


def _say(line: str) -> None:
    """Print a log line immediately (the SCF table should appear as it is computed); nothing with ``--quiet``."""
    if not _QUIET:
        print(line, flush=True)


def _seconds_since_process_start() -> float | None:
    """Seconds since the interpreter process started (Linux ``/proc``), or ``None`` elsewhere."""
    try:
        with open("/proc/self/stat", encoding="ascii") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        with open("/proc/uptime", encoding="ascii") as fh:
            uptime = float(fh.read().split()[0])
        return max(0.0, uptime - int(fields[19]) / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return None


def _peak_rss_mib() -> float:
    """Peak resident memory of the process in MiB (``ru_maxrss``: KiB on Linux, bytes on macOS)."""
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def _apply_threads(n_threads: int) -> None:
    """``--threads N``: thread counts of the C++ kernels, the plane-wave FFTs and the loaded OpenBLAS libraries.

    The C++ kernels read ``OMP_NUM_THREADS`` on every call and the FFT module reads ``JSIESTA_FFT_THREADS`` when it
    is first imported (after this point); OpenBLAS was loaded with numpy, so its run-time setter is used. XLA's own
    CPU thread pool is not controlled (it follows the CPUs the process may run on, e.g. ``taskset``).
    """
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["JSIESTA_FFT_THREADS"] = str(n_threads)
    planewaves = sys.modules.get("jax_siesta.downfold.planewaves")
    if planewaves is not None:  # imported by an embedding program before main(): update its copy too
        planewaves._FFT_THREADS = n_threads  # type: ignore[attr-defined]
    limit_blas_threads(n_threads)


def _configure_cache(no_cache: bool) -> dict[str, Any]:
    """Turn the persistent compilation cache on or off for this run; describe the choice.

    Default for the command: on, in ``default_cache_dir()``. ``JSIESTA_COMPILATION_CACHE=<dir>`` uses that
    directory, ``JSIESTA_COMPILATION_CACHE=off`` or ``--no-cache`` turns it off. Must run before the first
    compilation (JAX decides whether to use the cache at its first compilation).
    """
    import jax

    env = os.environ.get(CACHE_ENV)
    if no_cache or cache_is_disabled(env):
        jax.config.update("jax_compilation_cache_dir", None)
        why = "--no-cache" if no_cache else f"{CACHE_ENV}={env}"
        return {"state": f"off ({why})", "directory": None, "size_bytes": 0}
    try:
        if env:
            directory = enable_compilation_cache()
            state = f"on ({CACHE_ENV})"
        else:
            directory = enable_compilation_cache(default_cache_dir())
            state = "on (default of the jsiesta command; --no-cache or JSIESTA_COMPILATION_CACHE=off to disable)"
    except OSError as exc:
        print(f"jsiesta: WARNING: compilation cache not available ({exc}); continuing without it", file=sys.stderr)
        return {"state": "off (directory not writable)", "directory": None, "size_bytes": 0}
    return {"state": state, "directory": str(directory), "size_bytes": cache_size_bytes(directory or "")}


def _error(kind: str, exc: BaseException) -> None:
    """One error message on standard error."""
    print(f"jsiesta: {kind}: {exc}", file=sys.stderr, flush=True)


def _stderr_warnings(messages: list[str]) -> None:
    """Copy the warnings of the run to standard error."""
    for msg in messages:
        print(f"jsiesta: WARNING: {msg}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``jsiesta`` command (also ``python -m jax_siesta``).

    Theory:
        One static calculation per invocation: energies, forces and stress of the geometry in the input file.

    Algorithm:
        Parses the arguments, reads the input file (or standard input), runs, prints the report and writes
        ``<SystemLabel>.XV``, ``.DM``, ``.FA`` (unless ``JSiesta.ForcesAndStress F``), ``.EIG``, ``.json`` (and
        ``.bands`` with ``%block BandLines``, ``.DOS``, ``.PDOS`` and ``.pdos.json`` with
        ``%block ProjectedDensityOfStates``, ``.RHO.cube``, ``.DRHO.cube``, ``.VH.cube``, ``.VNA.cube``,
        ``.VT.cube`` with ``SaveRho``... , ``.nc`` with ``CDF.Save T``, ``_hr.dat`` and ``.downfold.h5`` with
        ``%block Downfold.Orbitals``) in the run directory. ``--check`` performs the whole set-up (compiled library, functional, basis, sparse pattern,
        k-points, mesh, memory estimate) and stops before the SCF. ``--info`` prints the installation (provenance,
        capabilities, library lookup, cache, environment variables) without an input; ``--quiet`` reduces the
        output to one final line; ``--threads N`` sets the threads of the C++ kernels, the FFTs and OpenBLAS
        before the compiled library is loaded; ``--no-cache`` turns off the persistent compilation cache that the
        command otherwise keeps in ``default_cache_dir()``.

    Parameters:
        argv: Command-line arguments (default ``sys.argv[1:]``).

    Returns:
        Exit status: 0 converged (or ``--check`` passed), 1 not converged with ``SCF.MustConverge``, 2 input error
        or missing compiled library, 3 numerical breakdown or internal error.

    Invariants:
        Errors are reported on standard error without a traceback (``--traceback`` shows it for status 3).

    SIESTA Mapping:
        ``siesta < input.fdf > output``.
    """
    parser = argparse.ArgumentParser(
        prog="jsiesta",
        description="Static Kohn-Sham calculation (energy, forces, stress) from a SIESTA .fdf input file and "
        "PSML pseudopotentials.",
        epilog="Pseudopotentials <Label>.psml are searched in --pseudo-dir, next to the input file and in "
        "SIESTA_PS_PATH. Exit status: 0 converged, 1 SCF not converged, 2 input error, 3 numerical or internal "
        "error. Documentation: https://abotello00.github.io/jsiesta/",
    )
    parser.add_argument("input", nargs="?", help="input .fdf file (read from standard input when omitted)")
    parser.add_argument("--pseudo-dir", type=Path, default=None, help="directory with <Label>.psml files")
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="run directory: restart files are read from it and output files written to it (default: current)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="do the whole set-up (library, functional, basis, sparse pattern, k-points, mesh), report it with a "
        "memory estimate and stop before the SCF",
    )
    parser.add_argument(
        "--ignore-unsupported", action="store_true",
        help="continue without input options jsiesta does not implement and without misspelt labels (they are "
        "reported as warnings instead of errors)",
    )
    parser.add_argument("--traceback", action="store_true", help="show the Python traceback of an internal error")
    parser.add_argument(
        "--quiet", action="store_true",
        help="print only errors, warnings (standard error) and one final line with the total energy",
    )
    parser.add_argument(
        "--threads", type=int, default=None, metavar="N",
        help="threads of the C++ kernels (sets OMP_NUM_THREADS), of the plane-wave FFTs and of OpenBLAS; XLA's own "
        "thread pool follows the CPUs the process may use",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="do not use the persistent compilation cache (default: on, in $XDG_CACHE_HOME/jsiesta or "
        "~/.cache/jsiesta; JSIESTA_COMPILATION_CACHE=<dir> or off overrides it)",
    )
    parser.add_argument(
        "--info", action="store_true",
        help="print the installation (versions, compiled library and its lookup, Libxc, CUDA, optional packages, "
        "compilation cache, environment variables) and exit",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    args = parser.parse_args(argv)

    if args.version:
        from jax_siesta import __version__

        print(f"jsiesta {__version__}")
        return 0
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    try:
        with warnings.catch_warnings():
            # The command prints the warnings itself (header, final block, standard error).
            warnings.simplefilter("ignore", JSiestaWarning)
            return _main(args, parser)
    except Exception as exc:  # noqa: BLE001 - every failure must end in a message, not a traceback
        if args.traceback:
            traceback.print_exc()
        print(f"jsiesta: internal error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if not args.traceback:
            print("jsiesta: rerun with --traceback to see where it happened, and report it with the input file",
                  file=sys.stderr)
        return 3


def _main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """The body of ``main``; exceptions it does not handle become exit status 3."""
    global _QUIET
    t_main = time.perf_counter()
    startup = _seconds_since_process_start()
    _QUIET = bool(args.quiet)
    try:
        return _run(args, parser, t_main, startup)
    finally:
        _QUIET = False


def _info(cache: dict[str, Any]) -> int:
    """``jsiesta --info``: 0 when the compiled library loads, 2 otherwise (everything is printed either way)."""
    prov = collect_provenance(invocation="jsiesta --info")
    for line in info_lines(prov, cache):
        print(line)
    return 2 if "error" in prov.get("library", {}) else 0


def _would_be_cache(no_cache: bool) -> dict[str, Any]:
    """The cache a run would use, without enabling it (for ``--info``)."""
    env = os.environ.get(CACHE_ENV)
    if no_cache or cache_is_disabled(env):
        return {"state": "off", "directory": None, "size_bytes": 0}
    directory = Path(env).expanduser() if env else default_cache_dir()
    origin = CACHE_ENV if env else "default of the jsiesta command"
    return {"state": f"on ({origin})", "directory": str(directory), "size_bytes": cache_size_bytes(directory)}


def _wall_time_lines(
    results: Results, stages: dict[str, float], startup: float | None, t_main: float, t_end: float
) -> list[str]:
    """The wall-time block at the end of the command's output: stages from the start of the process."""
    tm = results.timings
    run_total = stages["run"]
    known = sum(tm.get(k, 0.0) for k in ("setup", "scf", "forces_and_stress", "final_energy", "analysis"))
    first, later = tm.get("scf_first_iteration"), tm.get("scf_later_iterations_mean")
    scf_note = f"{results.n_iterations} iterations"
    if first is not None:
        scf_note += f"; first {first:.2f} s" + (
            f", the others {later:.3f} s on average: the difference is compilation or cache loading"
            if later else ""
        )
    rows: list[tuple[str, float | None, str]] = [
        ("start-up and imports", startup, "" if startup is not None else "(not measurable on this system)"),
        ("input and basis", stages["input"], "reading the input and pseudopotentials, generating the basis"),
        ("set-up", tm.get("setup"), "neighbour lists, two-centre integrals, symmetry"),
        ("SCF", tm.get("scf"), scf_note),
        (
            "forces and stress" if "forces_and_stress" in tm else "final energy",
            tm.get("forces_and_stress", tm.get("final_energy")), "",
        ),
        ("analysis and files", tm.get("analysis", 0.0) + stages["outputs"], "populations, levels, bands, files"),
        ("other", max(run_total - known, 0.0), "report, overlap conditioning"),
    ]
    total = (t_end - t_main) + (startup or 0.0)
    lines = ["", "jsiesta: Wall-clock time from the start of the process (s):"]
    for name, sec, note in rows:
        value = f"{sec:10.2f}" if sec is not None else f"{'-':>10s}"
        lines.append(f"jsiesta:   {name:<22s}{value}" + (f"   {note}" if note else ""))
    lines.append(f"jsiesta:   {'total':<22s}{total:10.2f}")
    lines.append(f"jsiesta: Peak resident memory: {_peak_rss_mib():.1f} MiB")
    return lines


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser, t_main: float, startup: float | None) -> int:
    """Threads, cache, then the input check or the calculation."""
    if args.threads is not None:
        _apply_threads(int(args.threads))
    if args.info:
        return _info(_would_be_cache(bool(args.no_cache)))
    _configure_cache(bool(args.no_cache))
    run_dir = (args.out_dir if args.out_dir is not None else Path.cwd()).resolve()
    stdin_copy: Path | None = None
    try:
        if args.input is None:
            if sys.stdin.isatty():
                parser.print_usage(sys.stderr)
                print("jsiesta: error: no input file (give one as argument or on standard input)", file=sys.stderr)
                return 2
            # An input on standard input is stored in the current directory so that %include and
            # pseudopotential lookups resolve as they do for SIESTA.
            with tempfile.NamedTemporaryFile("w", suffix=".fdf", prefix=".jsiesta_stdin_", dir=".", delete=False) as fh:
                fh.write(sys.stdin.read())
                stdin_copy = Path(fh.name)
            fdf = stdin_copy
        else:
            fdf = Path(args.input)
            if not fdf.is_file():
                print(f"jsiesta: error: input file {fdf} not found", file=sys.stderr)
                return 2
        t_input = time.perf_counter()
        try:
            calc = Calculation.from_fdf(
                fdf, pseudo_dir=args.pseudo_dir, run_dir=run_dir, ignore_unsupported=args.ignore_unsupported
            )
            stages = {"input": time.perf_counter() - t_input}
        except InstallationError as exc:
            _error("error in the installation", exc)
            return 2
        except _INPUT_ERRORS as exc:
            _error("error in the input", exc)
            return 2
    finally:
        if stdin_copy is not None:
            stdin_copy.unlink(missing_ok=True)
    if stdin_copy is not None:
        calc.info["input_file"] = "<standard input>"
    calc.info["invocation"] = "jsiesta command"

    if args.check:
        try:
            rep = calc.check()
        except InstallationError as exc:
            _error("error in the installation", exc)
            return 2
        except _INPUT_ERRORS as exc:
            _error("error in the input", exc)
            return 2
        prov = collect_provenance(calc, invocation="jsiesta --check")
        for line in report.header_lines(calc, list(rep.warnings), provenance=prov) + report.check_lines(rep):
            _say(line)
        _stderr_warnings(list(rep.warnings))
        if _QUIET:
            print("jsiesta: --check: the input is valid; no SCF was run", flush=True)
        return 0

    t_run = time.perf_counter()
    try:
        results = calc.run(log=_say, must_converge=False)
    except InstallationError as exc:
        _error("error in the installation", exc)
        return 2
    except InputError as exc:
        _error("error in the input", exc)
        return 2
    except NumericalBreakdownError as exc:
        _error("error", exc)
        return 3
    stages["run"] = time.perf_counter() - t_run
    t_out = time.perf_counter()
    # Stages measured outside Calculation.run, stored with the others in <label>.json (the time to write the files
    # is printed below but cannot be in the file it is writing).
    if startup is not None:
        results.timings["startup"] = startup
    results.timings["input_and_basis"] = stages["input"]
    io = calc.info["io"]
    formats = ("XV", "DM", "nc") if io.get("cdf_save") else ("XV", "DM")
    run_warnings = list(results.info.get("warnings", []))
    notes: list[str] = []
    analysis = calc.info.get("analysis")
    try:
        written = write_outputs(
            results, run_dir, restart_formats=formats, band_lines=calc.info["band_lines"], analysis=analysis,
            notes=notes,
        )
    except ImportError as exc:
        print(f"jsiesta: WARNING: {exc}; writing without the .nc file", file=sys.stderr)
        notes.clear()
        written = write_outputs(
            results, run_dir, restart_formats=("XV", "DM"), band_lines=calc.info["band_lines"], analysis=analysis,
            notes=notes,
        )
    if notes:
        _say("")
        for line in notes:
            _say(f"jsiesta: {line}")
    downfold = calc.info.get("downfold")
    if downfold and results.converged:
        _say("")
        try:
            options = dict(downfold)
            model = results.downfold(options.pop("orbitals"), log=_say, **options)
        except (ValueError, NotImplementedError) as exc:
            _error("error in the down-folding", exc)
            return 2
        for line in model.summary_lines():
            _say(line)
        model.write_hr(run_dir / f"{results.label}_hr.dat")
        written["hr"] = run_dir / f"{results.label}_hr.dat"
        try:
            model.write_hdf5(run_dir / f"{results.label}.downfold.h5")
            written["downfold"] = run_dir / f"{results.label}.downfold.h5"
        except ImportError as exc:
            print(f"jsiesta: WARNING: {exc}", file=sys.stderr)
    elif downfold:
        print("jsiesta: WARNING: the SCF did not converge; the down-folding was skipped", file=sys.stderr)
    _say("")
    _say("jsiesta: files written: " + ", ".join(str(p) for p in written.values()))
    stages["outputs"] = time.perf_counter() - t_out
    for line in _wall_time_lines(results, stages, startup, t_main, time.perf_counter()):
        _say(line)
    if _QUIET:
        e = results.energies_ev
        status = (f"converged in {results.n_iterations} SCF iterations" if results.converged
                  else f"NOT converged after {results.n_iterations} SCF iterations")
        print(f"jsiesta: Total = {e['total']:.6f} eV, FreeEng = {e['free']:.6f} eV ({status})", flush=True)
    _stderr_warnings(run_warnings)
    if not results.converged:
        _say("jsiesta: the SCF did not converge: forces, eigenvalues and bands were written with the suffix "
             ".unconverged; the restart files allow continuing")
        if io.get("must_converge", True):
            print("jsiesta: SCF did not converge (SCF.MustConverge is true): exit status 1", file=sys.stderr)
            return 1
    _say("")
    _say("Job completed")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
