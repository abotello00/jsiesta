r"""Regenerate, list and check the frozen SIESTA references of the parity tests (``tests/fixtures/references/siesta``).

Theory:
    The parity tests compare jsiesta with reference runs stored in the repository
    (:mod:`jax_siesta.testing.frozen_refs`). The inputs of those runs are written by the tests themselves, so the
    tests are the single source of the inputs: regenerating a reference means running its test with the program
    available and ``JSIESTA_REFS_MODE=freeze``, which reruns the program and rewrites the stored run, then compares
    jsiesta with it as usual.

Algorithm:
    ``--case NAME`` (repeatable) or ``--all`` runs pytest on ``tests/`` with ``-m frozen_reference``,
    ``--frozen-case`` for each case and ``JSIESTA_REFS_MODE=freeze``. Every run frozen is logged; afterwards the
    runs of a regenerated case that no test made any more are dropped (a case whose tests were skipped is left as
    it was), and stored basis tables no run uses are deleted. ``--list`` prints
    the stored cases with their runs and program versions; ``--check`` verifies every stored case (basis files
    present and matching their SHA-256, excerpt parsing to the stored numbers, no private strings) and needs no
    program. Extra arguments after ``--`` go to pytest (for example a memory-capped runner is the caller's choice).

    Usage from the repository root, with SIESTA configured (``JSIESTA_SIESTA_BIN`` or
    ``tests/external_refs.local.toml``)::

        python -m jax_siesta.testing.freeze_references --all
        python -m jax_siesta.testing.freeze_references --case v_bcc_szp --case sro_rocksalt
        python -m jax_siesta.testing.freeze_references --list
        python -m jax_siesta.testing.freeze_references --check

Invariants:
    Freezing refuses to run without the program of the selected tests (``siesta_bin``); ``--check`` and
    ``--list`` never write.

SIESTA Mapping:
    Runs ``siesta`` through the parity tests (``run_siesta_directory``/``run_siesta_reference`` with a
    ``reference`` name).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from jax_siesta.testing.external_refs import ref_available
from jax_siesta.testing.frozen_refs import (
    BASIS_DIR,
    FREEZE_LOG_ENV,
    MODE_ENV,
    REFERENCES_DIR,
    case_file,
    dumps_compact,
    load_case,
    referenced_basis_files,
    stored_cases,
    verify_case,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def prune_basis() -> list[str]:
    """Delete stored basis tables that no stored run uses; return their paths relative to the references directory.

    Theory:
        Basis tables are stored once per content and shared; regenerating can leave orphans.

    Algorithm:
        Set difference between the files in ``basis/`` and :func:`referenced_basis_files`.

    Returns:
        Removed paths.

    Invariants:
        A table used by some stored run is never removed.

    SIESTA Mapping:
        None (test-harness utility).
    """
    used = referenced_basis_files()
    removed = []
    for path in sorted(BASIS_DIR.glob("*.xz")) if BASIS_DIR.is_dir() else []:
        rel = path.relative_to(REFERENCES_DIR).as_posix()
        if rel not in used:
            path.unlink()
            removed.append(rel)
    return removed


def _list() -> int:
    """Print the stored cases."""
    total = 0
    for case in stored_cases():
        data = load_case(case) or {"runs": {}, "tests": []}
        size = case_file(case).stat().st_size
        total += size
        runs = data["runs"]
        versions = sorted({r["program"]["version"] for r in runs.values()})
        dates = sorted({r["frozen_on"] for r in runs.values()})
        print(f"{case}: {len(runs)} run(s) {', '.join(runs)}; program {', '.join(versions)}; frozen {', '.join(dates)}; "
              f"{size / 1024:.1f} kB")
        for test in data.get("tests", []):
            print(f"    {test}")
    basis = sum(p.stat().st_size for p in BASIS_DIR.glob("*.xz")) if BASIS_DIR.is_dir() else 0
    print(f"total: case files {total / 1024:.1f} kB, basis tables {basis / 1024:.1f} kB")
    return 0


def _check() -> int:
    """Verify every stored case; print the problems."""
    problems = [p for case in stored_cases() for p in verify_case(case)]
    used = referenced_basis_files()
    for rel in used:
        if not (REFERENCES_DIR / rel).is_file():
            problems.append(f"basis table {rel} is used but missing")
    for line in problems:
        print(line)
    print(f"{len(stored_cases())} case(s) checked, {len(problems)} problem(s)")
    return 1 if problems else 0


def _freeze(cases: list[str], all_cases: bool, pytest_args: list[str]) -> int:
    """Run the parity tests of the selected cases in freeze mode."""
    if not ref_available("siesta_bin"):
        print("freezing needs the SIESTA executable: set JSIESTA_SIESTA_BIN or tests/external_refs.local.toml",
              file=sys.stderr)
        return 2
    log = Path(tempfile.mkstemp(prefix="jsiesta_freeze_", suffix=".log")[1])
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-m", "frozen_reference", "-p", "no:cacheprovider"]
    if not all_cases:
        for case in cases:
            cmd += ["--frozen-case", case]
    cmd += [*pytest_args, str(_REPO_ROOT / "tests")]
    env = {**os.environ, MODE_ENV: "freeze", FREEZE_LOG_ENV: str(log)}
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=_REPO_ROOT, env=env, check=False).returncode
    frozen: dict[str, set[str]] = {}
    for line in log.read_text(encoding="utf-8").split():
        case, _, run = line.partition("/")
        frozen.setdefault(case, set()).add(run)
    log.unlink()
    for case, runs in sorted(frozen.items()):
        data = load_case(case)
        if data is None:
            continue
        stale = sorted(set(data["runs"]) - runs)
        if stale:
            data["runs"] = {k: v for k, v in data["runs"].items() if k in runs}
            case_file(case).write_text(dumps_compact(data), encoding="utf-8")
            print(f"{case}: dropped runs no test makes any more: {', '.join(stale)}")
        print(f"{case}: froze {len(runs)} run(s)")
    for rel in prune_basis():
        print(f"removed unused basis table {rel}")
    missing = [c for c in cases if not case_file(c).is_file()]
    if missing:
        print(f"no test froze case(s) {', '.join(missing)} (unknown name?)", file=sys.stderr)
        rc = rc or 1
    return int(rc)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (see the module docstring).

    Theory:
        See the module docstring.

    Algorithm:
        Parses the arguments and dispatches to list, check or freeze.

    Parameters:
        argv: Arguments (default ``sys.argv[1:]``); arguments after ``--`` are passed to pytest.

    Returns:
        Exit status (0 on success).

    Invariants:
        Only the freeze action writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    pytest_args: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, pytest_args = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(prog="python -m jax_siesta.testing.freeze_references", description=__doc__.split("\n\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--all", action="store_true", help="regenerate every frozen reference (needs SIESTA)")
    action.add_argument("--case", action="append", default=[], metavar="NAME", help="regenerate one case (repeatable)")
    action.add_argument("--list", action="store_true", help="list the stored cases")
    action.add_argument("--check", action="store_true", help="verify the stored cases (no program needed)")
    args = parser.parse_args(argv)
    if args.list:
        return _list()
    if args.check:
        return _check()
    return _freeze(args.case, args.all, pytest_args)


if __name__ == "__main__":
    sys.exit(main())
