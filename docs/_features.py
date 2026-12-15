"""Feature list of jsiesta: validated data, the Features page, the landing-page summary and the README table.

``docs/features.toml`` is the only place where the capabilities of the code, their validation status and what is
missing are written down. This module checks that file and renders it:

* ``docs/_generated/features.inc``: body of the Features page (``docs/features/index.rst``),
* ``docs/_generated/features_summary.inc``: the short table of ``docs/index.rst``,
* the block of ``README.md`` between ``<!-- features:begin -->`` and ``<!-- features:end -->``.

``docs/conf.py`` calls :func:`write_docs` on every Sphinx build, so a mistake in the data fails the build. From the
repository root::

    python docs/_features.py            # validate the data only
    python docs/_features.py --readme   # rewrite the README block (also: make features)
    python docs/_features.py --check    # exit status 1 if the README block is stale

Text fields may use RST inline literals (````code````), which the README rendering turns into Markdown ones.
The module needs only the standard library (no jax import).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
DATA_FILE = DOCS_DIR / "features.toml"
README_FILE = REPO_ROOT / "README.md"
FDF_READER = REPO_ROOT / "jax_siesta" / "io" / "fdf.py"
BLOB_URL = "https://github.com/abotello00/jsiesta/blob/main/"
SITE_URL = "https://abotello00.github.io/jsiesta/"
README_BEGIN = "<!-- features:begin -->"
README_END = "<!-- features:end -->"

#: Status values in legend order: (meaning for the legend, meaning for the README).
STATUSES: dict[str, tuple[str, str]] = {
    "validated": (
        "A test compares it with an external code or with published values; the reference and the tolerance are "
        "in the *Compared with* column.",
        "a test compares it with an external code or published values",
    ),
    "self-consistent": (
        "Checked by identities, finite differences and round trips within jsiesta only. Comparisons made by hand "
        "outside the test suite are named, marked *by hand*.",
        "checked by identities, finite differences and round trips only",
    ),
    "experimental": (
        "Works in the cases tried; the limitations listed are known and open.",
        "works in the cases tried, with known open limitations",
    ),
    "planned": ("On the roadmap; see *Roadmap* for the phase.", "on the roadmap"),
    "not-planned": ("Not implemented and no plan to do so; a workaround is given where one exists.", "no plan"),
}
IMPLEMENTED = ("validated", "self-consistent", "experimental")
SPIN_MODES = (1, 2, 4, 8)

_COMMON = {"id", "name", "category", "summary", "status", "docs", "limitations", "since"}
_IMPLEMENTED_FIELDS = {
    "reference", "tolerance", "tests", "fdf", "python", "spin", "forces_stress", "gpu", "glance", "frozen_reference",
}
#: Marker of a test whose external reference runs are stored in the repository (tests/fixtures/references) and replayed
#: without the reference program, so the comparison runs everywhere, CI included.
FROZEN_MARKER = "frozen_reference("
ALLOWED_FIELDS = _COMMON | _IMPLEMENTED_FIELDS | {"phase", "workaround"}
REQUIRED_FIELDS: dict[str, set[str]] = {
    "validated": {"id", "name", "category", "summary", "status", "since", "reference", "tolerance", "tests"},
    "self-consistent": {"id", "name", "category", "summary", "status", "since", "tests"},
    "experimental": {"id", "name", "category", "summary", "status", "since"},
    "planned": {"id", "name", "category", "summary", "status", "phase", "workaround"},
    "not-planned": {"id", "name", "category", "summary", "status", "workaround"},
}
_LIST_FIELDS = ("tests", "fdf", "python", "docs", "limitations")


class FeatureDataError(ValueError):
    """``docs/features.toml`` is inconsistent with itself or with the repository."""


@dataclass(frozen=True)
class Category:
    """One section of the Features page."""

    id: str
    name: str
    short: str
    intro: str = ""


@dataclass(frozen=True)
class Feature:
    """One capability (or missing capability) of the code."""

    id: str
    name: str
    category: str
    summary: str
    status: str
    reference: str = ""
    tolerance: str = ""
    tests: tuple[str, ...] = ()
    fdf: tuple[str, ...] = ()
    python: tuple[str, ...] = ()
    spin: tuple[int, ...] | None = None
    forces_stress: bool | str | None = None
    gpu: bool | str | None = None
    glance: bool = False
    frozen_reference: bool | str | None = None
    docs: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    since: str = ""
    phase: int | None = None
    workaround: str = ""

    @property
    def implemented(self) -> bool:
        return self.status in IMPLEMENTED


@dataclass(frozen=True)
class FeatureData:
    """The validated content of ``docs/features.toml``."""

    categories: tuple[Category, ...]
    phases: dict[int, str]
    features: tuple[Feature, ...]
    by_category: dict[str, list[Feature]] = field(default_factory=dict)

    def implemented(self, category: str | None = None) -> list[Feature]:
        return [f for f in self.features if f.implemented and (category is None or f.category == category)]

    def with_status(self, *statuses: str) -> list[Feature]:
        return [f for f in self.features if f.status in statuses]


# --------------------------------------------------------------------------------------------------- checks


def _fdf_keys(name: str) -> str:
    """FDF label normalised as SIESTA does: case-insensitive, ``.``, ``_`` and ``-`` ignored."""
    return re.sub(r"[._-]", "", name).lower()


#: Module-level tuples of ``jax_siesta/io/fdf.py`` that list the labels the reader interprets (the older layout
#: had ``_FDF_USED``, and the restart flags in ``_FDF_IGNORED``).
_FDF_LABEL_SETS = ("_SUPPORTED_SCALAR_LABELS", "_SUPPORTED_BLOCK_LABELS", "_FDF_USED", "_FDF_IGNORED")


def known_fdf_labels() -> set[str]:
    """Normalised labels the FDF reader of ``jax_siesta/io/fdf.py`` interprets (string literals of its label tuples)."""
    tree = ast.parse(FDF_READER.read_text(encoding="utf-8"))
    labels: set[str] = set()
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else getattr(node, "target", None)
        if isinstance(target, ast.Name) and target.id in _FDF_LABEL_SETS and node.value is not None:  # type: ignore[attr-defined]
            labels.update(
                _fdf_keys(c.value)
                for c in ast.walk(node.value)  # type: ignore[attr-defined]
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
            )
    if not labels:
        raise FeatureDataError(f"{FDF_READER}: none of the label tuples {_FDF_LABEL_SETS} found")
    return labels


def _source_words() -> set[str]:
    """Every identifier-like word of the Python sources of ``jax_siesta``."""
    words: set[str] = set()
    for py in (REPO_ROOT / "jax_siesta").rglob("*.py"):
        words.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", py.read_text(encoding="utf-8")))
    return words


def _check_test(ref: str) -> str | None:
    """Error message for a test reference ``tests/file.py[::name[::name]]`` that does not exist, else ``None``."""
    path, *names = ref.split("::")
    if not path.startswith("tests/") or not path.endswith(".py"):
        return f"test reference {ref!r} must look like tests/<file>.py[::test_name]"
    file = REPO_ROOT / path
    if not file.is_file():
        return f"test file {path} does not exist"
    text = file.read_text(encoding="utf-8")
    for name in names:
        name = name.split("[", 1)[0]
        if not re.search(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(name)}\b", text, re.MULTILINE):
            return f"{name!r} is not defined in {path}"
    return None


def _check_doc(docname: str) -> str | None:
    """Error message for a Sphinx document name that has no source in ``docs/``, else ``None``."""
    if docname.startswith("/") or docname.endswith((".rst", ".ipynb", ".md")):
        return f"doc {docname!r}: give the document name relative to docs/, without suffix or leading slash"
    if any((DOCS_DIR / f"{docname}{suffix}").is_file() for suffix in (".rst", ".ipynb")):
        return None
    generated = re.fullmatch(r"_generated/theory_(\w+)", docname)
    if generated and (DOCS_DIR / "theory" / f"{generated.group(1)}.md").is_file():
        return None  # generated from docs/theory/<name>.md by conf.py
    return f"doc {docname!r} does not exist under docs/"


def _identifiers(expr: str) -> list[str]:
    """Identifiers of a Python setting or API name, with string literals and ``...`` removed."""
    expr = re.sub(r"\"[^\"]*\"|'[^']*'|\.\.\.", " ", expr)
    return [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr) if w not in ("True", "False", "None")]


def _as_tuple(value: Any, key: str, fid: str, errors: list[str]) -> tuple[Any, ...]:
    if isinstance(value, str):
        return (value,) if key == "python" else _bad(errors, fid, f"{key} must be a list")
    if not isinstance(value, list):
        return _bad(errors, fid, f"{key} must be a list")
    return tuple(value)


def _bad(errors: list[str], fid: str, message: str) -> tuple[()]:
    errors.append(f"feature {fid!r}: {message}")
    return ()


def load_features(path: Path = DATA_FILE, *, check_repository: bool = True) -> FeatureData:
    """Read and validate ``docs/features.toml``; raise :class:`FeatureDataError` listing every problem found.

    With ``check_repository`` the cited tests, documents, FDF labels and Python names are checked against the
    repository as well as the internal consistency of the data.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []

    categories = []
    for entry in raw.get("category", []):
        missing = {"id", "name", "short"} - set(entry)
        if missing:
            errors.append(f"category {entry.get('id', '?')!r}: missing {sorted(missing)}")
            continue
        categories.append(Category(entry["id"], entry["name"], entry["short"], entry.get("intro", "")))
    category_ids = [c.id for c in categories]
    if len(set(category_ids)) != len(category_ids):
        errors.append(f"duplicate category ids in {category_ids}")
    phases = {int(p["id"]): str(p["name"]) for p in raw.get("phase", [])}

    fdf_labels = known_fdf_labels() if check_repository else set()
    words = _source_words() if check_repository else set()
    features: list[Feature] = []
    seen: set[str] = set()
    for entry in raw.get("feature", []):
        fid = str(entry.get("id", "?"))
        status = entry.get("status")
        if status not in STATUSES:
            errors.append(f"feature {fid!r}: unknown status {status!r} (allowed: {', '.join(STATUSES)})")
            continue
        if fid in seen:
            errors.append(f"duplicate feature id {fid!r}")
        seen.add(fid)
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", fid):
            errors.append(f"feature {fid!r}: the id must be a lower-case slug")
        if ";" in str(entry.get("name", "")):
            errors.append(f"feature {fid!r}: the name must not contain ';' (it separates names in the summaries)")
        unknown = set(entry) - ALLOWED_FIELDS
        if unknown:
            errors.append(f"feature {fid!r}: unknown fields {sorted(unknown)}")
        empty = sorted(k for k in REQUIRED_FIELDS[status] if not entry.get(k))
        if empty:
            errors.append(f"feature {fid!r} ({status}): missing or empty {empty}")
        if entry.get("category") not in category_ids:
            errors.append(f"feature {fid!r}: unknown category {entry.get('category')!r}")
        values: dict[str, Any] = {k: v for k, v in entry.items() if k in ALLOWED_FIELDS}
        for key in _LIST_FIELDS:
            if key in values:
                values[key] = _as_tuple(values[key], key, fid, errors)
        if status in IMPLEMENTED:
            if "workaround" in values or "phase" in values:
                errors.append(f"feature {fid!r}: 'workaround' and 'phase' are for planned and not-planned entries")
            if status == "validated" and not values.get("tests"):
                errors.append(f"feature {fid!r}: 'validated' needs at least one test")
            if values.get("glance") and any(k not in values for k in ("spin", "forces_stress", "gpu")):
                errors.append(f"feature {fid!r}: an 'At a glance' row needs spin, forces_stress and gpu")
        else:
            present = sorted(_IMPLEMENTED_FIELDS & set(values))
            if present:
                errors.append(f"feature {fid!r} ({status}): fields {present} are for implemented features")
            if status == "planned" and values.get("phase") not in phases:
                errors.append(f"feature {fid!r}: phase {values.get('phase')!r} is not one of {sorted(phases)}")
        if "spin" in values:
            spin = values["spin"]
            if not isinstance(spin, list) or not spin or any(s not in SPIN_MODES for s in spin):
                errors.append(f"feature {fid!r}: spin must be a non-empty list of values in {SPIN_MODES}")
            else:
                values["spin"] = tuple(sorted(spin))
        for key in ("forces_stress", "gpu", "frozen_reference"):
            if key in values and not isinstance(values[key], (bool, str)):
                errors.append(f"feature {fid!r}: {key} must be true, false or a short text")
        if values.get("frozen_reference") and status != "validated":
            errors.append(f"feature {fid!r}: 'frozen_reference' is for validated features")
        if check_repository:
            for ref in values.get("tests", ()):
                problem = _check_test(ref)
                if problem:
                    errors.append(f"feature {fid!r}: {problem}")
            if values.get("frozen_reference") and not any(
                (REPO_ROOT / ref.split("::")[0]).is_file()
                and FROZEN_MARKER in (REPO_ROOT / ref.split("::")[0]).read_text(encoding="utf-8")
                for ref in values.get("tests", ())
            ):
                errors.append(f"feature {fid!r}: 'frozen_reference' needs a cited test marked {FROZEN_MARKER}...)")
            for doc in values.get("docs", ()):
                problem = _check_doc(doc)
                if problem:
                    errors.append(f"feature {fid!r}: {problem}")
            for keyword in values.get("fdf", ()):
                label = keyword.removeprefix("%block ").split()[0]
                if _fdf_keys(label) not in fdf_labels:
                    errors.append(f"feature {fid!r}: FDF label {label!r} is not known to jax_siesta/io/fdf.py")
            for expr in values.get("python", ()):
                absent = [w for w in _identifiers(expr) if w not in words]
                if absent:
                    errors.append(f"feature {fid!r}: Python name(s) {absent} of {expr!r} not found in jax_siesta/")
        if not any(e.startswith(f"feature {fid!r}") for e in errors):
            features.append(Feature(**values))

    if errors:
        raise FeatureDataError(f"{path}:\n  " + "\n  ".join(errors))
    by_category = {c.id: [f for f in features if f.category == c.id] for c in categories}
    return FeatureData(tuple(categories), phases, tuple(features), by_category)


# --------------------------------------------------------------------------------------------------- RST


def _badge(status: str) -> str:
    return f":st-{status}:`{status}`"


def _test_link(ref: str) -> str:
    path, *names = ref.split("::")
    label = names[-1] if names else Path(path).name
    return f"`{label} <{BLOB_URL}{path}>`__"


def _support(value: bool | str | None) -> str:
    if isinstance(value, str):
        return value
    return "n/a" if value is None else ("yes" if value else "no")


def _cell(lines: list[str], indent: str = "       ") -> list[str]:
    """Lines of a list-table cell: the first starts after ``- ``, the rest are indented under it."""
    out: list[str] = []
    for i, line in enumerate(lines):
        out.append(line if i == 0 else (indent + line if line else ""))
    return out


def _row(cells: list[list[str]]) -> list[str]:
    out: list[str] = []
    for i, cell in enumerate(cells):
        body = _cell(cell or [""])
        out.append(("   * - " if i == 0 else "     - ") + body[0])
        out.extend(body[1:])
    return out


def _compared_with(f: Feature) -> list[str]:
    lines: list[str] = []
    if f.reference:
        lines.append(f"**{f.reference}**")
    if f.tolerance:
        lines.extend([""] if lines else [])
        lines.append(f.tolerance)
    if f.frozen_reference:
        lines.extend([""] if lines else [])
        detail = f" ({f.frozen_reference})" if isinstance(f.frozen_reference, str) else ""
        lines.append(f"*Frozen reference{detail}:* the reference runs are stored in the repository "
                     "(``tests/fixtures/references``) and the comparison runs without the reference program, in CI included.")
    return lines or ["Not compared with an external code."]


def _inputs(f: Feature) -> list[str]:
    lines: list[str] = []
    if f.fdf:
        lines.append(", ".join(f"``{k}``" for k in f.fdf))
    if f.python:
        lines.extend([""] if lines else [])
        lines.append("Python: " + ", ".join(f"``{p}``" for p in f.python))
    return lines or ["—"]


def _notes(f: Feature) -> list[str]:
    lines: list[str] = [f.summary]
    supports = []
    if f.spin is not None:
        supports.append("``nspin`` " + ", ".join(str(s) for s in f.spin))
    if f.forces_stress is not None:
        supports.append(f"forces and stress: {_support(f.forces_stress)}")
    if f.gpu is not None:
        supports.append(f"GPU: {_support(f.gpu)}")
    if supports:
        lines.extend(["", "*Supports:* " + "; ".join(supports) + "."])
    if f.limitations:
        lines.append("")
        lines.extend(f"* {lim}" for lim in f.limitations)
    if f.docs:
        lines.extend(["", "*Docs:* " + ", ".join(f":doc:`/{d}`" for d in f.docs)])
    if f.tests:
        lines.extend(["", "*Tests:* " + ", ".join(_test_link(t) for t in f.tests)])
    return lines


def _heading(text: str, char: str) -> list[str]:
    return [text, char * len(text), ""]


def render_page(data: FeatureData) -> str:
    """Body of the Features page (included by ``docs/features/index.rst``)."""
    out = [".. Generated from docs/features.toml by docs/_features.py; edit the data file, not this one.", ""]
    for status in STATUSES:
        out.extend([f".. role:: st-{status}", f"   :class: jsb jsb-{status}", ""])

    out.extend(_heading("Status values", "-"))
    out.extend([".. list-table::", "   :class: jsiesta-features", "   :widths: 18 82", ""])
    for status, (meaning, _) in STATUSES.items():
        out.extend(_row([[_badge(status)], [meaning]]))
    out.append("")
    out.extend(
        [
            "A *validated* entry marked *Frozen reference* has its reference runs stored in the repository",
            "(``tests/fixtures/references``, with the exact input, the SHA-256 of the pseudopotentials and the program version):",
            "its comparison runs on every machine and in continuous integration, and where the reference program is",
            "installed the test also checks that the program still reproduces the stored run. Other validated entries",
            "need the reference program or data on the machine and are skipped without them.",
            "",
        ]
    )

    out.extend(_heading("At a glance", "-"))
    out.extend(
        [
            "Support per spin mode (``nspin`` 1, 2, 4 non-collinear, 8 spin-orbit), forces and stress, and GPU",
            "execution of the main physical features. *n/a*: the question does not apply.",
            "",
            ".. list-table::",
            "   :class: jsiesta-features jsiesta-glance",
            "   :header-rows: 1",
            "   :widths: 30 8 8 11 10 11 12 10",
            "",
        ]
    )
    out.extend(
        _row(
            [["Feature"], ["nspin 1"], ["nspin 2"], ["Non-collinear"], ["Spin-orbit"], ["Forces & stress"], ["GPU"],
             ["Status"]]
        )
    )
    for cat in data.categories:
        for f in data.by_category[cat.id]:
            if not (f.implemented and f.glance):
                continue
            spin = f.spin or ()
            marks = [["✓" if s in spin else "–"] for s in SPIN_MODES]
            out.extend(
                _row([[f":ref:`{f.name} <features-{cat.id}>`"], *marks, [_support(f.forces_stress)],
                      [_support(f.gpu)], [_badge(f.status)]])
            )
    out.append("")

    for cat in data.categories:
        features = data.implemented(cat.id)
        if not features:
            continue
        out.extend([f".. _features-{cat.id}:", ""])
        out.extend(_heading(cat.name, "-"))
        if cat.intro:
            out.extend([cat.intro, ""])
        out.extend(
            [".. list-table::", "   :class: jsiesta-features", "   :header-rows: 1", "   :widths: 17 11 22 20 30", ""]
        )
        out.extend(_row([["Feature"], ["Status"], ["Compared with"], ["Input keyword / Python"], ["Notes"]]))
        for f in features:
            out.extend(_row([[f"**{f.name}**"], [_badge(f.status)], _compared_with(f), _inputs(f), _notes(f)]))
        out.append("")

    names = {c.id: c.short for c in data.categories}
    out.extend([".. _features-not-implemented:", ""])
    out.extend(_heading("Not implemented", "-"))
    out.extend(
        [
            "What jsiesta does not do. Entries with a phase are on the roadmap below; the others have no plan.",
            "",
            ".. list-table::",
            "   :class: jsiesta-features",
            "   :header-rows: 1",
            "   :widths: 24 12 34 30",
            "",
        ]
    )
    out.extend(_row([["Feature"], ["Area"], ["Workaround"], ["Plan"]]))
    for f in sorted(data.with_status("not-planned", "planned"), key=lambda f: (f.status != "not-planned", f.phase or 0)):
        plan = [_badge(f.status) + (f" phase {f.phase}" if f.phase else "")]
        workaround = [f.workaround] + (["", "*Docs:* " + ", ".join(f":doc:`/{d}`" for d in f.docs)] if f.docs else [])
        out.extend(_row([[f"**{f.name}**", "", f.summary], [names[f.category]], workaround, plan]))
    out.append("")

    out.extend([".. _features-roadmap:", ""])
    out.extend(_heading("Roadmap", "-"))
    for phase, title in sorted(data.phases.items()):
        planned = [f for f in data.with_status("planned") if f.phase == phase]
        if not planned:
            continue
        out.extend(_heading(f"Phase {phase}: {title}", "^"))
        for f in planned:
            out.append(f"* **{f.name}** ({names[f.category]}). {f.summary}")
        out.append("")
    return "\n".join(out) + "\n"


def render_summary(data: FeatureData) -> str:
    """The table of ``docs/index.rst``: one line of implemented features per category."""
    out = [
        ".. Generated from docs/features.toml by docs/_features.py; edit the data file, not this one.",
        "",
        ".. list-table::",
        "   :widths: 25 75",
        "",
    ]
    for cat in data.categories:
        features = data.implemented(cat.id)
        if features:
            out.extend(_row([[f":ref:`{cat.short} <features-{cat.id}>`"], ["; ".join(f.name for f in features)]]))
    return "\n".join(out) + "\n"


def summary_names(summary_rst: str) -> list[str]:
    """Feature names listed in a summary rendered by :func:`render_summary` (for the tests)."""
    names: list[str] = []
    for line in summary_rst.splitlines():
        if line.startswith("     - "):
            names.extend(n.strip() for n in line[len("     - "):].split(";"))
    return names


# --------------------------------------------------------------------------------------------------- README


def _markdown(text: str) -> str:
    return text.replace("``", "`").replace("|", "\\|")


def render_readme_block(data: FeatureData) -> str:
    """The README block between the markers, markers included."""
    out = [
        README_BEGIN,
        "<!-- Generated from docs/features.toml by `python docs/_features.py --readme` (make features). -->",
        "",
        "| Area | Capability |",
        "|---|---|",
    ]
    for cat in data.categories:
        features = data.implemented(cat.id)
        if features:
            out.append(f"| {cat.short} | " + "; ".join(f"{_markdown(f.name)} — {f.status}" for f in features) + " |")
    planned = "; ".join(f"{_markdown(f.name)} — phase {f.phase}" for f in data.with_status("planned"))
    out.append(f"| Planned | {planned} |")
    out.append("| Not implemented | " + "; ".join(_markdown(f.name) for f in data.with_status("not-planned")) + " |")
    legend = "; ".join(f"*{s}*: {STATUSES[s][1]}" for s in IMPLEMENTED)
    out.extend(
        [
            "",
            f"{legend}. References, tolerances, the tests that check each item, input keywords and limitations are on "
            f"the [Features]({SITE_URL}features/index.html) page of the documentation.",
            README_END,
        ]
    )
    return "\n".join(out)


def updated_readme(data: FeatureData, readme: str) -> str:
    """README text with the block between the markers replaced by the generated one."""
    begin, end = readme.find(README_BEGIN), readme.find(README_END)
    if begin < 0 or end < begin:
        raise FeatureDataError(f"{README_FILE}: markers {README_BEGIN} ... {README_END} not found")
    return readme[:begin] + render_readme_block(data) + readme[end + len(README_END):]


# --------------------------------------------------------------------------------------------------- entry points


def _write_if_changed(path: Path, text: str) -> None:
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def write_docs(gen_dir: Path) -> FeatureData:
    """Validate the data and write the Features page body and the landing-page summary into ``gen_dir``."""
    data = load_features()
    gen_dir.mkdir(parents=True, exist_ok=True)
    _write_if_changed(gen_dir / "features.inc", render_page(data))
    _write_if_changed(gen_dir / "features_summary.inc", render_summary(data))
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--readme", action="store_true", help="rewrite the feature block of README.md")
    mode.add_argument("--check", action="store_true", help="exit with status 1 if the README block is stale")
    args = parser.parse_args(argv)
    try:
        data = load_features()
        readme = README_FILE.read_text(encoding="utf-8")
        new = updated_readme(data, readme)
    except FeatureDataError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.readme:
        _write_if_changed(README_FILE, new)
        print(f"{README_FILE.name}: feature block {'unchanged' if new == readme else 'rewritten'}")
    elif args.check and new != readme:
        print(f"{README_FILE.name}: the feature block is stale; run `python docs/_features.py --readme`", file=sys.stderr)
        return 1
    elif not args.readme:
        counts = {s: len(data.with_status(s)) for s in STATUSES}
        print(f"{DATA_FILE.name}: {len(data.features)} entries OK ({', '.join(f'{v} {k}' for k, v in counts.items())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
