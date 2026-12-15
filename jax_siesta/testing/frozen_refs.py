r"""Frozen SIESTA references: reference runs stored in the repository, replayed where no binary is installed.

Theory:
    A cross-code parity test compares jsiesta with a run of another program on the same input. The reference
    run is a pure function of its input file, its pseudopotentials and the program build, so its results can be
    stored once and compared with jsiesta on any machine. Stored results can rot silently, however: an input
    changed in a test, a different pseudopotential, a new program version. Every stored run therefore records
    its exact input, the SHA-256 of each pseudopotential and the program's version and build lines, and is
    checked against the input the test builds before it is used. Where the program is installed, the test runs
    it and checks that the live output still equals the stored one ("drift" check), so a stored reference
    cannot disagree with the program it claims to come from.

Algorithm:
    A reference is named ``case/run`` (``run`` defaults to ``main``). Each case is one JSON file
    ``tests/fixtures/references/siesta/<case>.json`` holding, per run, the input file text, the pseudopotential
    identities, the program identity, an excerpt of the text output (the lines the tests and
    :func:`parse_siesta_text` read: energies, forces, stress, Fermi level, dipole, mesh, k-points, SCF lines),
    small output files (``.FA``, ``.EIG``, ``.KP``), the parsed numbers and the basis tables SIESTA wrote
    (``<Species>.ion.xml``, stored once per content in ``tests/fixtures/references/siesta/basis`` with xz compression).

    The mode comes from ``JSIESTA_REFS_MODE``:

    * ``auto`` (default) runs the program when its executable is configured (live), otherwise replays (frozen);
    * ``frozen`` always replays the stored run;
    * ``live`` always runs the program (an error without it);
    * ``freeze`` runs the program and (re)writes the stored run (``python -m jax_siesta.testing.freeze_references``).

    A replay writes the stored output excerpt, output files and basis tables into the run directory, so a test
    reads them exactly as it reads a live run. A missing stored run or an input that differs from the stored one
    is an error (:class:`StaleReferenceError`), never a skip: the frozen data are part of the repository.

Invariants:
    A replay only happens for an input whose text equals the stored one (numbers to a relative 1e-12) and whose
    pseudopotentials have the stored SHA-256. A live run passes only if its parsed numbers and output files are
    within ``drift_atol`` of the stored ones and its basis tables within a relative 1e-6. Stored files contain no
    user name, host name, home directory or run directory.

SIESTA Mapping:
    Replaces running ``siesta`` (``Src/siesta``) in the parity tests; the excerpt keeps the lines written by
    ``siesta_analysis``/``write_energies`` (``siesta: ...``), ``InitMesh`` and the SCF loop, and the files written
    by ``iofa`` (``.FA``), ``ioeig`` (``.EIG``), ``kpoint_grid`` (``.KP``) and ``atom`` (``.ion.xml``).
"""

from __future__ import annotations

from datetime import datetime, timezone
import getpass
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import socket
from typing import Any, Callable

from jax_siesta.testing.external_refs import ref_available

_REPO_ROOT = Path(__file__).resolve().parents[2]
#: Directory of the frozen SIESTA references (one JSON file per case, basis tables in ``basis/``).
REFERENCES_DIR = _REPO_ROOT / "tests" / "fixtures" / "references" / "siesta"
BASIS_DIR = REFERENCES_DIR / "basis"
#: Environment variable selecting the mode: ``auto`` (default), ``frozen``, ``live`` or ``freeze``.
MODE_ENV = "JSIESTA_REFS_MODE"
MODES = ("auto", "frozen", "live", "freeze")
#: Environment variable naming a file to which every frozen run name is appended (used by ``freeze_references``).
FREEZE_LOG_ENV = "JSIESTA_FREEZE_LOG"
SCHEMA_VERSION = 1
#: Default tolerance of the drift check on parsed numbers and output files (printed units: eV, eV/Ang, eV/Ang^3,
#: e Bohr). SIESTA prints six decimals; a rebuild of the same version on another machine moves the last digits.
DRIFT_ATOL = 1.0e-5
#: Relative and absolute tolerance of the drift check on the numbers of the basis tables (``.ion.xml``).
ION_RTOL = 1.0e-6
ION_ATOL = 1.0e-9
_FDF_RTOL = 1.0e-12
#: Output files stored by default (``.FA``: forces as SIESTA writes them); ``.EIG`` and ``.KP`` on request.
DEFAULT_OUTPUT_FILES = (".FA",)
_AUX_MAX_BYTES = 64_000
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?"
_NUM_RE = re.compile(rf"^{_NUM}$")
_FLOAT_RE = re.compile(_NUM)

# Header lines of the SIESTA output kept as the program identity (no paths, no dates).
_BUILD_LINE = re.compile(
    r"^(Version|Architecture|Compiler version|Compiler flags|Parallelisations)\s*:|"
    r"^(NetCDF|Lua|ELSI|DFT-D3|Libxc|PEXSI|ELPA|OpenMP|MPI|FFTW|GPU|CUDA|Wannier|.*support).*$|"
    r"^\* Running "
)
# Lines of the output kept in the excerpt.
_EXCERPT_LINE = re.compile(
    r"^siesta:|^\s*scf:\s+\d+|^InitMesh:|spin moment|^\s*mulliken:|Job completed|"
    r"^SCF cycle converged|^redata: (Spin configuration|Number of spin)|"
    r"^Mulliken Atomic Populations:|^Atom #|^\s*\d+(\s+[-+]?\d+\.\d+)+\s+[A-Za-z][A-Za-z0-9_.-]*\s*$|^\s*Total\s+[-+]?\d"
)
# Lines of which only the last occurrence is kept (one per SCF iteration).
_LAST_ONLY = re.compile(r"^\s*scf:\s+\d+|spin moment")
_DECOMPOSITION = "siesta: Program's energy decomposition (eV):"
_ION_FILE = re.compile(r"^(?P<label>.+)\.ion\.xml$")


class StaleReferenceError(AssertionError):
    """The frozen reference is missing or was made from another input than the one the test builds.

    Theory:
        A stored run is valid only for the input it was made from; replaying it for another input would compare
        jsiesta with the wrong reference.

    Algorithm:
        Raised by :func:`replay_run` when the run is missing, the fdf text differs (numbers at relative 1e-12)
        or a pseudopotential's SHA-256 differs. An ``AssertionError``, so the test fails instead of skipping.

    Invariants:
        The message names the reference and the regeneration command.

    SIESTA Mapping:
        None (test-harness utility).
    """


class ReferenceDriftError(AssertionError):
    """A live run of the reference program no longer reproduces the frozen reference.

    Theory:
        The frozen run stands for the program; a live run that disagrees with it means another program build or a
        stored run that is out of date, and either must be looked at before the frozen run is trusted again.

    Algorithm:
        Raised by :func:`check_drift` when parsed numbers differ by more than ``DRIFT_ATOL``, a stored output file
        differs token-wise, or a basis table differs by more than ``ION_RTOL``.

    Invariants:
        The message lists every difference found and the regeneration command.

    SIESTA Mapping:
        None (test-harness utility).
    """


def reference_mode(executable_key: str = "siesta_bin") -> str:
    """Return the mode in which a frozen reference is used (``frozen``, ``live`` or ``freeze``).

    Theory:
        Live runs keep the stored references honest; frozen replays let every machine run the comparison.

    Algorithm:
        Reads ``JSIESTA_REFS_MODE``; ``auto`` (or unset) becomes ``live`` when the executable resolved by
        ``executable_key`` exists and ``frozen`` otherwise.

    Parameters:
        executable_key: External-reference key of the program (``siesta_bin``, ``honpas_bin``, ...).

    Returns:
        ``"frozen"``, ``"live"`` or ``"freeze"``.

    Raises:
        ValueError: For an unknown value of ``JSIESTA_REFS_MODE``.

    Invariants:
        Pure function of the environment and the configuration files.

    SIESTA Mapping:
        None (test-harness utility).
    """
    mode = os.environ.get(MODE_ENV, "auto").strip().lower() or "auto"
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {', '.join(MODES)}")
    if mode == "auto":
        return "live" if ref_available(executable_key) else "frozen"
    return mode


def split_reference(name: str) -> tuple[str, str]:
    """Split a reference name ``case/run`` into its case and run (``run`` defaults to ``main``).

    Theory:
        One case file groups the runs of one test (for example a calculation with and without a correction).

    Algorithm:
        Splits at the first ``/`` and checks both parts against ``[A-Za-z0-9_.+-]+``.

    Parameters:
        name: Reference name.

    Returns:
        ``(case, run)``.

    Raises:
        ValueError: For an empty part, a part starting with a dot or a character outside the allowed set.

    Invariants:
        ``split_reference("x") == ("x", "main")``.

    SIESTA Mapping:
        None (test-harness utility).
    """
    case, _, run = name.partition("/")
    run = run or "main"
    for part in (case, run):
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", part) or part.startswith("."):
            raise ValueError(f"invalid reference name {name!r} (case/run, letters, digits, _ . + -)")
    return case, run


def case_file(case: str) -> Path:
    """Return the path of the JSON file of a frozen case.

    Theory:
        One file per case keeps the stored references readable and reviewable.

    Algorithm:
        ``tests/fixtures/references/siesta/<case>.json``.

    Parameters:
        case: Case name.

    Returns:
        Path (which may not exist).

    Invariants:
        Always inside :data:`REFERENCES_DIR`.

    SIESTA Mapping:
        None (test-harness utility).
    """
    return REFERENCES_DIR / f"{case}.json"


def load_case(case: str) -> dict[str, Any] | None:
    """Load the JSON of a frozen case, or ``None`` if the case has not been frozen.

    Theory:
        See the module docstring.

    Algorithm:
        Reads ``case_file(case)`` and checks the schema version.

    Parameters:
        case: Case name.

    Returns:
        The case dictionary (``runs`` maps run names to stored runs) or ``None``.

    Raises:
        StaleReferenceError: If the file has another schema version.

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    path = case_file(case)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA_VERSION:
        raise StaleReferenceError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA_VERSION}")
    return data


# --------------------------------------------------------------------------------------------------- parsing


def _floats(text: str) -> list[float]:
    """All numbers of ``text`` (Fortran ``D`` exponents accepted)."""
    return [float(x.replace("D", "e").replace("d", "e")) for x in _FLOAT_RE.findall(text)]


def parse_siesta_text(text: str) -> dict[str, Any]:
    """Parse the numbers a parity test compares from SIESTA's text output (full output or stored excerpt).

    Theory:
        The final energy decomposition, Fermi level(s), forces, static stress, electric dipole, total spin,
        mesh and k-point count of a single-point SIESTA run identify its result; the same parser applied to a
        live run and to the stored excerpt is the drift check.

    Algorithm:
        Regular expressions anchored on SIESTA's output markers; for repeated blocks the last occurrence
        (the final one) is taken. ``energies`` holds every ``siesta: <name> = <value>`` line of the last
        ``Program's energy decomposition`` and of ``Final energy`` (prefixed ``final.``).

    Parameters:
        text: SIESTA standard output.

    Returns:
        Dictionary with ``energies`` (eV), and when present ``forces`` (eV/Ang, ``(n_atoms, 3)``),
        ``stress_static`` (eV/Ang^3, 3x3), ``dipole_au`` (e Bohr), ``mesh``, ``n_kpoints``, ``spin_moment``
        (mu_B, last SCF line) and ``mulliken_atoms`` (the numbers of each row of the ``Mulliken Atomic
        Populations`` table: charge and valence population, e); ``version`` is the program version.

    Invariants:
        A stored excerpt parses to the same dictionary as the full output it was cut from.

    SIESTA Mapping:
        ``write_energies`` (``m_energies``), ``siesta_analysis``, ``InitMesh``, ``kpoint_grid``.
    """
    out: dict[str, Any] = {}
    lines = text.splitlines()
    ver = re.search(r"^Version\s*:\s*(\S+)", text, re.MULTILINE)
    if ver:
        out["version"] = ver.group(1)
    energies: dict[str, float] = {}
    for marker, prefix in (("siesta: Program's energy decomposition (eV):", ""), ("siesta: Final energy (eV):", "final.")):
        starts = [i for i, ln in enumerate(lines) if ln.strip() == marker]
        if not starts:
            continue
        for ln in lines[starts[-1] + 1:]:
            m = re.match(rf"^siesta:\s+(.+?)\s*=\s*({_NUM})\s*$", ln)
            if not m:
                break
            energies[prefix + re.sub(r"\s+", " ", m.group(1).strip())] = float(m.group(2))
    for name in ("Fermi", "Fermi_up", "Fermi_dn"):
        hits = re.findall(rf"^siesta:\s+{name}\s*=\s*({_NUM})", text, re.MULTILINE)
        if hits:
            energies[f"final.{name}"] = float(hits[-1])
    out["energies"] = energies
    blocks = re.findall(r"siesta: Atomic forces \(eV/Ang\):\n((?:siesta:\s+\d+\s+.*\n)+)", text + "\n")
    if blocks:
        out["forces"] = [_floats(ln.split(None, 2)[2])[:3] for ln in blocks[-1].strip().splitlines()]
    stress = re.findall(
        r"siesta: Stress tensor \(static\) \(eV/Ang\*\*3\):\s*\n" + r"\s*\n".join([r"siesta:((?:\s+" + _NUM + "){3})"] * 3),
        text,
    )
    if stress:
        out["stress_static"] = [_floats(row) for row in stress[-1]]
    dip = re.findall(r"siesta: Electric dipole \(a\.u\.\)\s*=((?:\s+" + _NUM + "){3})", text)
    if dip:
        out["dipole_au"] = _floats(dip[-1])
    mesh = re.findall(r"InitMesh:\s+MESH\s*=\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)", text)
    if mesh:
        out["mesh"] = [int(x) for x in mesh[-1]]
    nk = re.findall(r"siesta: k-grid: Number of k-points\s*=\s*(\d+)", text)
    if nk:
        out["n_kpoints"] = int(nk[-1])
    mull = text.rsplit("Mulliken Atomic Populations:", 1)
    if len(mull) == 2:
        rows = []
        for ln in mull[1].splitlines()[1:]:
            if ln.startswith("Atom #") or not ln.strip():
                continue
            if not re.match(r"^\s*\d+\s", ln):
                break
            rows.append(_floats(ln)[1:])
        out["mulliken_atoms"] = rows
    spin = re.findall(r"spin moment:[^\n]*\}\s+([-+0-9.eE]+)", text)
    if spin:
        out["spin_moment"] = float(spin[-1])
    return out


def output_excerpt(text: str) -> list[str]:
    """Return the lines of a SIESTA output that are stored: program identity and the lines the tests read.

    Theory:
        Storing the whole output would store paths, dates and timings; the excerpt keeps what a test or
        :func:`parse_siesta_text` reads, in the original order, so regular expressions written for the full
        output work on the replayed excerpt.

    Algorithm:
        Keeps the build lines of the header and every line that starts with ``siesta:`` or ``InitMesh:``,
        the Mulliken summary table and the spin and SCF lines; of the SCF and spin lines only the last, of the
        energy decompositions only the final one. Trailing blanks are stripped.

    Parameters:
        text: Full SIESTA standard output.

    Returns:
        List of lines.

    Invariants:
        ``parse_siesta_text("\\n".join(output_excerpt(t)))`` equals ``parse_siesta_text(t)`` without ``version``
        differences.
        ``output_excerpt`` is idempotent: the excerpt of an excerpt (a replayed run) is the excerpt.

    SIESTA Mapping:
        Output of ``siesta`` (header of ``siesta_init``, ``write_energies``, ``siesta_analysis``).
    """
    lines = text.splitlines()
    out: list[str] = []
    in_header = True
    for ln in lines:
        if in_header:
            if "WELCOME TO SIESTA" in ln:
                in_header = False
                continue
            if _BUILD_LINE.search(ln):
                out.append(ln.rstrip())
                continue
            if not _EXCERPT_LINE.search(ln):
                continue
            in_header = False  # an excerpt has no banner: its first program line ends the header
        if _EXCERPT_LINE.search(ln):
            out.append(ln.rstrip())
    # one SCF line and one spin line (the last), one energy decomposition (the final one)
    for pattern in (_LAST_ONLY,):
        hits = [i for i, ln in enumerate(out) if pattern.search(ln)]
        drop = set(hits[:-1])
        out = [ln for i, ln in enumerate(out) if i not in drop]
    starts = [i for i, ln in enumerate(out) if ln.strip() == _DECOMPOSITION]
    drop = set()
    for i in starts[:-1]:
        drop.add(i)
        k = i + 1
        while k < len(out) and re.match(rf"^siesta:\s+.+?=\s*{_NUM}\s*$", out[k]):
            drop.add(k)
            k += 1
    return [ln for i, ln in enumerate(out) if i not in drop]


def program_identity(text: str) -> dict[str, Any]:
    """Program version and build lines from the header of a SIESTA (or HONPAS) output.

    Theory:
        A stored reference must say which program produced it; the header names version, compiler and
        parallelisation, but also the executable path and run directory, which are not stored.

    Algorithm:
        Header lines before ``WELCOME TO SIESTA`` that match the build-line patterns.

    Parameters:
        text: Program standard output.

    Returns:
        ``{"version": str, "build": [lines]}``.

    Invariants:
        Contains no path of the machine that ran the program (checked by :func:`assert_private_free`).

    SIESTA Mapping:
        Header printed by ``siesta_init`` (``prversion``).
    """
    head = text.split("WELCOME TO SIESTA", 1)[0]
    build = [ln.rstrip() for ln in head.splitlines() if _BUILD_LINE.search(ln)]
    ver = re.search(r"^Version\s*:\s*(\S+)", head, re.MULTILINE)
    return {"version": ver.group(1) if ver else "unknown", "build": build}


def private_strings(extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Strings that must not appear in a stored reference: home directory, user name, host name, ``extra``.

    Theory:
        Frozen references are committed and shared; program outputs carry the run directory and the
        executable path, which name the user and the machine.

    Algorithm:
        ``Path.home()``, ``getpass.getuser()``, ``socket.gethostname()`` and the given strings, ignoring
        empty ones and ones shorter than three characters.

    Parameters:
        extra: Further strings (for example the run directory).

    Returns:
        Tuple of strings.

    Invariants:
        Pure function of the environment.

    SIESTA Mapping:
        None (test-harness utility).
    """
    cands: list[str] = [str(Path.home()), *extra]
    for getter in (getpass.getuser, socket.gethostname):
        try:
            cands.append(getter())
        except Exception:  # noqa: BLE001 (no user or host name: nothing to hide)
            pass
    return tuple(c for c in cands if c and len(c) >= 3)


def assert_private_free(text: str, where: str, extra: tuple[str, ...] = ()) -> None:
    """Raise ``ValueError`` if ``text`` contains a user name, host name, home or run directory.

    Theory:
        See :func:`private_strings`.

    Algorithm:
        Substring search for each private string.

    Parameters:
        text: Text to be stored.
        where: Description used in the error message.
        extra: Further private strings.

    Raises:
        ValueError: Naming the kind of string found (not the string).

    Invariants:
        Never modifies ``text``.

    SIESTA Mapping:
        None (test-harness utility).
    """
    for s in private_strings(extra):
        if s in text:
            raise ValueError(f"{where}: refusing to store text that contains a private string (length {len(s)})")


# --------------------------------------------------------------------------------------------------- comparison


def _sha256(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _tokens_equivalent(a: str, b: str, rtol: float, atol: float) -> str | None:
    """``None`` if the whitespace-separated tokens of ``a`` and ``b`` agree (numbers within tolerance), else why."""
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return f"{len(ta)} tokens against {len(tb)}"
    worst = 0.0
    for x, y in zip(ta, tb, strict=True):
        if x == y:
            continue
        if _NUM_RE.match(x) and _NUM_RE.match(y):
            fx, fy = float(x.replace("D", "e").replace("d", "e")), float(y.replace("D", "e").replace("d", "e"))
            if abs(fx - fy) > atol + rtol * abs(fy):
                return f"number {x} against {y}"
            worst = max(worst, abs(fx - fy))
            continue
        return f"token {x!r} against {y!r}"
    return None


def _xml_numbers_equivalent(a: str, b: str) -> str | None:
    """``None`` if two ``.ion.xml`` texts have the same tags and numbers within ``ION_RTOL``/``ION_ATOL``."""
    return _tokens_equivalent(re.sub(r"([<>])", r" \1 ", a), re.sub(r"([<>])", r" \1 ", b), ION_RTOL, ION_ATOL)


def compare_results(live: Any, frozen: Any, atol: float, path: str = "") -> list[str]:
    """List the differences between two parsed results beyond ``atol`` (empty when they agree).

    Theory:
        The drift check of a live run: the same parser on the same program must give the same numbers.

    Algorithm:
        Recursive comparison of dictionaries (same keys), lists (same length) and numbers (absolute
        difference); strings compare equal or not.

    Parameters:
        live: Result of the live run (:func:`parse_siesta_text`).
        frozen: Stored result.
        atol: Absolute tolerance in the printed units.
        path: Prefix of the reported keys.

    Returns:
        Messages ``key: live vs frozen``.

    Invariants:
        ``compare_results(x, x, 0.0) == []``.

    SIESTA Mapping:
        None (test-harness utility).
    """
    if isinstance(frozen, dict) and isinstance(live, dict):
        msgs = [f"{path}{k}: missing in the live run" for k in frozen if k not in live]
        msgs += [f"{path}{k}: not in the frozen reference" for k in live if k not in frozen]
        for k in frozen:
            if k in live:
                msgs += compare_results(live[k], frozen[k], atol, f"{path}{k}.")
        return msgs
    if isinstance(frozen, list) and isinstance(live, list):
        if len(frozen) != len(live):
            return [f"{path.rstrip('.')}: length {len(live)} vs {len(frozen)}"]
        msgs = []
        for i, (x, y) in enumerate(zip(live, frozen, strict=True)):
            msgs += compare_results(x, y, atol, f"{path}{i}.")
        return msgs
    if isinstance(frozen, (int, float)) and isinstance(live, (int, float)) and not isinstance(frozen, bool):
        return [] if abs(float(live) - float(frozen)) <= atol else [f"{path.rstrip('.')}: {live} vs {frozen}"]
    return [] if live == frozen else [f"{path.rstrip('.')}: {live!r} vs {frozen!r}"]


# --------------------------------------------------------------------------------------------------- records


def _input_record(workdir: Path, fdf_name: str) -> dict[str, Any]:
    """Input text and pseudopotential identities of a run directory (``*.out.psf`` are SIESTA outputs: skipped)."""
    files = {}
    for psml in sorted(workdir.glob("*.psml")) + sorted(workdir.glob("*.psf")):
        if psml.name.endswith(".out.psf"):
            continue
        data = psml.read_bytes()
        files[psml.name] = {"sha256": _sha256(data), "bytes": len(data), "repo_path": _repo_copy(data)}
    return {"fdf_name": fdf_name, "fdf": (workdir / fdf_name).read_text(encoding="utf-8"), "pseudopotentials": files}


def _repo_copy(data: bytes) -> str | None:
    """Repository path of a pseudopotential file with the same bytes, if there is one."""
    digest = _sha256(data)
    for folder in ("examples/pseudos", "tests/fixtures/psml"):
        for cand in sorted((_REPO_ROOT / folder).glob("*.ps*")):
            if cand.stat().st_size == len(data) and _sha256(cand.read_bytes()) == digest:
                return f"{folder}/{cand.name}"
    return None


def _check_inputs(stored: dict[str, Any], current: dict[str, Any], name: str) -> None:
    """Raise :class:`StaleReferenceError` if the current input differs from the stored one."""
    hint = f"regenerate with `python -m jax_siesta.testing.freeze_references --case {split_reference(name)[0]}`"
    if stored["fdf_name"] != current["fdf_name"]:
        raise StaleReferenceError(f"{name}: input file {current['fdf_name']} vs stored {stored['fdf_name']}; {hint}")
    a, b = current["fdf"].splitlines(), stored["fdf"].splitlines()
    if len(a) != len(b):
        raise StaleReferenceError(f"{name}: the input has {len(a)} lines, the stored one {len(b)}; {hint}")
    for i, (la, lb) in enumerate(zip(a, b, strict=True)):
        why = _tokens_equivalent(la, lb, _FDF_RTOL, 0.0)
        if why is not None:
            raise StaleReferenceError(f"{name}: input line {i + 1} differs ({why}):\n  now:    {la}\n  stored: {lb}\n{hint}")
    ps_now = {k: v["sha256"] for k, v in current["pseudopotentials"].items()}
    ps_old = {k: v["sha256"] for k, v in stored["pseudopotentials"].items()}
    if ps_now != ps_old:
        raise StaleReferenceError(f"{name}: pseudopotentials {sorted(ps_now)} differ from the stored ones; {hint}")


def _aux_files(workdir: Path, suffixes: tuple[str, ...]) -> dict[str, str]:
    """Small text output files of a run with the given suffixes (``.FA``, ``.EIG``, ``.KP``)."""
    out = {}
    for path in sorted(workdir.iterdir()):
        if path.is_file() and path.suffix in suffixes and path.stat().st_size <= _AUX_MAX_BYTES:
            out[path.name] = path.read_text(encoding="utf-8", errors="replace")
    return out


def _ion_files(workdir: Path) -> dict[str, bytes]:
    """Basis tables written by the run (``<Species>.ion.xml``)."""
    return {p.name: p.read_bytes() for p in sorted(workdir.glob("*.ion.xml"))}


def _store_ion(name: str, data: bytes) -> dict[str, Any]:
    """Store one basis table (xz, content addressed) and return its record."""
    digest = _sha256(data)
    label = _ION_FILE.match(name)
    stem = label.group("label") if label else name
    rel = f"basis/{stem}.{digest[:16]}.ion.xml.xz"
    target = REFERENCES_DIR / rel
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
    return {"sha256": digest, "bytes": len(data), "stored": rel}


def read_stored_basis(record: dict[str, Any]) -> bytes:
    """Return the bytes of a stored basis table, checked against its SHA-256.

    Theory:
        The basis tables are part of the reference input of jsiesta in the parity tests (``User.Basis``).

    Algorithm:
        Decompresses the xz file named in the record and compares the SHA-256 of the result.

    Parameters:
        record: Entry of a stored run's ``basis`` dictionary.

    Returns:
        File bytes.

    Raises:
        StaleReferenceError: If the file is missing or its content does not match.

    Invariants:
        Returns exactly the bytes SIESTA wrote.

    SIESTA Mapping:
        ``<Species>.ion.xml`` written by ``atom``/``ion`` (``WriteIonPlotFiles`` or by default in SIESTA 5).
    """
    path = REFERENCES_DIR / record["stored"]
    if not path.is_file():
        raise StaleReferenceError(f"stored basis table {record['stored']} is missing")
    data = lzma.decompress(path.read_bytes())
    if _sha256(data) != record["sha256"]:
        raise StaleReferenceError(f"stored basis table {record['stored']} does not match its SHA-256")
    return data


def make_run_record(
    workdir: Path,
    fdf_name: str,
    stdout_name: str,
    executable_key: str,
    *,
    keep_basis: bool,
    output_files: tuple[str, ...] = DEFAULT_OUTPUT_FILES,
    note: str = "",
) -> dict[str, Any]:
    """Build the stored record of a completed live run in ``workdir`` (basis tables are written to disk).

    Theory:
        See the module docstring: input, program identity, output excerpt, small files, parsed numbers, basis.

    Algorithm:
        Reads the input and output files, cuts the excerpt, parses it, stores the ``.ion.xml`` files (if
        ``keep_basis``) and checks every stored text for private strings.

    Parameters:
        workdir: Run directory of a finished run.
        fdf_name: Input file name.
        stdout_name: Standard-output file name.
        executable_key: External-reference key of the program.
        keep_basis: Store the basis tables (needed when the test feeds SIESTA's basis to jsiesta).
        output_files: Suffixes of the output files to store (each at most 64 kB).
        note: Free text stored with the run.

    Returns:
        The run record (JSON-serialisable).

    Raises:
        ValueError: If a text to be stored contains a private string.

    Invariants:
        ``parse_siesta_text`` of the stored excerpt equals the record's ``results``.

    SIESTA Mapping:
        Output of a ``siesta`` run (see the module docstring).
    """
    text = (workdir / stdout_name).read_text(encoding="utf-8", errors="replace")
    excerpt = output_excerpt(text)
    record: dict[str, Any] = {
        "frozen_on": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "program": {
            **program_identity(text),
            "executable_key": executable_key,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "inputs": _input_record(workdir, fdf_name),
        "outputs": {"stdout_name": stdout_name, "stdout_excerpt": excerpt, "files": _aux_files(workdir, output_files)},
        "results": parse_siesta_text("\n".join(excerpt)),
        "basis": {},
    }
    if note:
        record["note"] = note
    extra = (str(workdir.resolve()), str(workdir))
    assert_private_free(json.dumps(record), f"reference run in {workdir.name}", extra)
    if keep_basis:
        for name, data in _ion_files(workdir).items():
            assert_private_free(data.decode("utf-8", errors="replace"), name, extra)
            record["basis"][name] = _store_ion(name, data)
    return record


def write_run_record(name: str, record: dict[str, Any], test_id: str | None = None) -> Path:
    """Insert or replace one run of a frozen case and write the case file.

    Theory:
        A case file is rewritten run by run as the freezing test runs them.

    Algorithm:
        Loads the case (or starts one), sets ``runs[run] = record``, adds ``test_id`` to ``tests`` and writes
        JSON with sorted runs; appends ``case/run`` to the file named by ``JSIESTA_FREEZE_LOG`` if set.

    Parameters:
        name: Reference name ``case/run``.
        record: Record from :func:`make_run_record`.
        test_id: Node id of the test that froze it.

    Returns:
        Path of the case file.

    Invariants:
        Other runs of the case are kept.

    SIESTA Mapping:
        None (test-harness utility).
    """
    case, run = split_reference(name)
    data = load_case(case) or {"schema": SCHEMA_VERSION, "case": case, "tests": [], "runs": {}}
    if test_id and test_id not in data["tests"]:
        data["tests"] = sorted([*data["tests"], test_id])
    data["runs"][run] = record
    data["runs"] = dict(sorted(data["runs"].items()))
    path = case_file(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_compact(data), encoding="utf-8")
    log = os.environ.get(FREEZE_LOG_ENV)
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"{case}/{run}\n")
    return path


def dumps_compact(data: Any) -> str:
    """JSON text with one-space indentation and lists of numbers on one line (smaller, still diff-friendly).

    Theory:
        Stored references are reviewed in diffs; numbers of one vector or matrix row belong on one line.

    Algorithm:
        ``json.dumps(indent=1)``, then every list holding only numbers is joined onto one line.

    Parameters:
        data: JSON-serialisable object.

    Returns:
        Text ending in a newline; ``json.loads`` of it equals ``data``.

    Invariants:
        Lossless (floats keep their ``repr``).

    SIESTA Mapping:
        None (test-harness utility).
    """
    text = json.dumps(data, indent=1, ensure_ascii=False)
    text = re.sub(r"\[\s*((?:-?[0-9][0-9.eE+-]*,\s*)*-?[0-9][0-9.eE+-]*)\s*\]",
                  lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    return text + "\n"


def replay_run(name: str, workdir: Path, fdf_name: str, stdout_name: str) -> Path:
    """Write a frozen run into ``workdir`` after checking that the input there is the stored one.

    Theory:
        See the module docstring (frozen mode).

    Algorithm:
        Loads the run, compares input text and pseudopotential hashes, writes the output excerpt as
        ``stdout_name``, the stored output files and the basis tables.

    Parameters:
        name: Reference name ``case/run``.
        workdir: Directory holding the input file and pseudopotentials the test prepared.
        fdf_name: Input file name.
        stdout_name: Name the test reads the standard output from.

    Returns:
        Path of the replayed standard output.

    Raises:
        StaleReferenceError: If the run is not stored or the input differs.

    Invariants:
        Writes only into ``workdir``.

    SIESTA Mapping:
        Stands in for a ``siesta`` run.
    """
    record = stored_run(name)
    _check_inputs(record["inputs"], _input_record(workdir, fdf_name), name)
    out = workdir / stdout_name
    out.write_text("\n".join(record["outputs"]["stdout_excerpt"]) + "\n", encoding="utf-8")
    for fname, text in record["outputs"]["files"].items():
        (workdir / fname).write_text(text, encoding="utf-8")
    for fname, entry in record["basis"].items():
        (workdir / fname).write_bytes(read_stored_basis(entry))
    return out


def stored_run(name: str) -> dict[str, Any]:
    """Return the stored record of a reference run.

    Theory:
        See the module docstring.

    Algorithm:
        :func:`load_case` and lookup of the run.

    Parameters:
        name: Reference name ``case/run``.

    Returns:
        The run record.

    Raises:
        StaleReferenceError: If the case or run is not stored.

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    case, run = split_reference(name)
    data = load_case(case)
    if data is None or run not in data["runs"]:
        raise StaleReferenceError(
            f"no frozen reference {case}/{run} in {REFERENCES_DIR.relative_to(_REPO_ROOT)}; with the program "
            f"available run `python -m jax_siesta.testing.freeze_references --case {case}`"
        )
    return data["runs"][run]


def check_drift(name: str, workdir: Path, fdf_name: str, stdout_name: str, *, drift_atol: float = DRIFT_ATOL) -> None:
    """Compare a live run in ``workdir`` with the frozen one; raise if the input or the results differ.

    Theory:
        Live runs keep the frozen references honest: same input, same program, same numbers.

    Algorithm:
        Compares input (as :func:`replay_run`), program version, parsed numbers (absolute ``drift_atol``),
        stored output files token by token (``drift_atol``) and basis tables (identical bytes, or numbers
        within ``ION_RTOL``).

    Parameters:
        name: Reference name ``case/run``.
        workdir: Directory of the finished live run.
        fdf_name: Input file name.
        stdout_name: Standard-output file name.
        drift_atol: Absolute tolerance in printed units.

    Raises:
        StaleReferenceError: If the reference is missing or was made from another input.
        ReferenceDriftError: If the program or its results changed.

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    record = stored_run(name)
    _check_inputs(record["inputs"], _input_record(workdir, fdf_name), name)
    text = (workdir / stdout_name).read_text(encoding="utf-8", errors="replace")
    problems: list[str] = []
    version = program_identity(text)["version"]
    if version != record["program"]["version"]:
        problems.append(f"program version {version} vs frozen {record['program']['version']}")
    problems += compare_results(parse_siesta_text("\n".join(output_excerpt(text))), record["results"], drift_atol)
    for fname, stored_text in record["outputs"]["files"].items():
        path = workdir / fname
        if not path.is_file():
            problems.append(f"{fname}: not written by the live run")
            continue
        why = _tokens_equivalent(path.read_text(encoding="utf-8", errors="replace"), stored_text, 0.0, drift_atol)
        if why is not None:
            problems.append(f"{fname}: {why}")
    for fname, entry in record["basis"].items():
        path = workdir / fname
        if not path.is_file():
            problems.append(f"{fname}: not written by the live run")
            continue
        data = path.read_bytes()
        if _sha256(data) != entry["sha256"]:
            why = _xml_numbers_equivalent(data.decode("utf-8", "replace"), read_stored_basis(entry).decode("utf-8", "replace"))
            if why is not None:
                problems.append(f"{fname}: {why}")
    if problems:
        raise ReferenceDriftError(
            f"live run of {name} differs from the frozen reference (atol {drift_atol:g}):\n  "
            + "\n  ".join(problems[:20])
            + f"\nIf the change is intended, regenerate: python -m jax_siesta.testing.freeze_references --case "
            f"{split_reference(name)[0]}"
        )


def obtain_reference_run(
    name: str,
    workdir: Path,
    fdf_name: str,
    run_live: Callable[[], Path],
    *,
    executable_key: str = "siesta_bin",
    stdout_name: str = "siesta.out",
    keep_basis: bool = True,
    output_files: tuple[str, ...] = DEFAULT_OUTPUT_FILES,
    drift_atol: float = DRIFT_ATOL,
    test_id: str | None = None,
) -> tuple[Path, str]:
    """Run, replay or freeze a reference run according to :func:`reference_mode`.

    Theory:
        One entry point for the parity tests: the same test body works with a live program, without one
        (frozen replay) and to regenerate the stored references.

    Algorithm:
        ``frozen``: :func:`replay_run`. ``live``: ``run_live()``, then :func:`check_drift`. ``freeze``:
        ``run_live()``, :func:`make_run_record`, :func:`write_run_record`.

    Parameters:
        name: Reference name ``case/run``.
        workdir: Prepared run directory (input file and pseudopotentials).
        fdf_name: Input file name.
        run_live: Callable that runs the program in ``workdir`` and returns the standard-output path.
        executable_key: External-reference key of the program.
        stdout_name: Standard-output file name.
        keep_basis: Store the basis tables when freezing.
        output_files: Suffixes of the output files stored when freezing.
        drift_atol: Tolerance of the drift check (live mode).
        test_id: Test node id recorded when freezing (default ``PYTEST_CURRENT_TEST``).

    Returns:
        ``(standard-output path, mode)``.

    Raises:
        StaleReferenceError: Missing or stale frozen reference (frozen and live modes).
        ReferenceDriftError: Live output differs from the frozen one.

    Invariants:
        In frozen mode no program is run.

    SIESTA Mapping:
        Stands in for a ``siesta`` run.
    """
    mode = reference_mode(executable_key)
    if mode == "frozen":
        return replay_run(name, workdir, fdf_name, stdout_name), mode
    out = run_live()
    if mode == "freeze":
        if test_id is None:
            current = os.environ.get("PYTEST_CURRENT_TEST", "")
            test_id = current.rsplit(" (", 1)[0].split("[", 1)[0] or None
        record = make_run_record(
            workdir, fdf_name, stdout_name, executable_key, keep_basis=keep_basis, output_files=output_files
        )
        write_run_record(name, record, test_id)
    else:
        check_drift(name, workdir, fdf_name, stdout_name, drift_atol=drift_atol)
    return out, mode


def verify_case(case: str) -> list[str]:
    """Check a stored case: schema, basis files present and matching, excerpt parses to the stored results.

    Theory:
        The repository check behind ``freeze_references --check`` and ``tests/test_frozen_references.py``.

    Algorithm:
        For every run: decompress and hash each basis table, re-parse the excerpt, look for private strings.

    Parameters:
        case: Case name.

    Returns:
        Problems found (empty if none).

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    problems: list[str] = []
    try:
        data = load_case(case)
    except (StaleReferenceError, json.JSONDecodeError) as exc:
        return [f"{case}: {exc}"]
    if data is None:
        return [f"{case}: not stored"]
    text = case_file(case).read_text(encoding="utf-8")
    try:
        assert_private_free(text, case)
    except ValueError as exc:
        problems.append(str(exc))
    for run, rec in data["runs"].items():
        for key in ("frozen_on", "program", "inputs", "outputs", "results", "basis"):
            if key not in rec:
                problems.append(f"{case}/{run}: missing {key!r}")
        if problems:
            continue
        if parse_siesta_text("\n".join(rec["outputs"]["stdout_excerpt"])) != rec["results"]:
            problems.append(f"{case}/{run}: stored results are not the parse of the stored excerpt")
        for fname, entry in rec["basis"].items():
            try:
                read_stored_basis(entry)
            except StaleReferenceError as exc:
                problems.append(f"{case}/{run}: {fname}: {exc}")
        for fname, entry in rec["inputs"]["pseudopotentials"].items():
            repo = entry.get("repo_path")
            if repo and _sha256((_REPO_ROOT / repo).read_bytes()) != entry["sha256"]:
                problems.append(f"{case}/{run}: {fname}: {repo} no longer has the stored SHA-256")
    return problems


def stored_cases() -> list[str]:
    """Names of all stored cases (JSON files in :data:`REFERENCES_DIR`).

    Theory:
        See the module docstring.

    Algorithm:
        Directory listing.

    Returns:
        Sorted case names.

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    return sorted(p.stem for p in REFERENCES_DIR.glob("*.json")) if REFERENCES_DIR.is_dir() else []


def referenced_basis_files() -> set[str]:
    """Stored basis files (paths relative to :data:`REFERENCES_DIR`) that some stored run uses.

    Theory:
        Basis tables are shared between runs; unused ones can be pruned after a regeneration.

    Algorithm:
        Union over all runs of all cases.

    Returns:
        Set of relative paths.

    Invariants:
        Never writes.

    SIESTA Mapping:
        None (test-harness utility).
    """
    used: set[str] = set()
    for case in stored_cases():
        data = load_case(case) or {"runs": {}}
        for rec in data["runs"].values():
            used.update(entry["stored"] for entry in rec.get("basis", {}).values())
    return used
