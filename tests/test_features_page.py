"""The feature list (``docs/features.toml``) behind the Features page, the front-page summary and the README table.

The data go through the same validator as the documentation build (``docs/_features.py``, no jax import), so
these tests are fast. They check that the data are valid and consistent with their status, that the validator
rejects broken data, that the README block is the generated one, and that the front page shows the generated
summary.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CATEGORY_ORDER = [
    "Calculations and observables",
    "Spin and relativity",
    "Exchange-correlation functionals",
    "Basis sets and pseudopotentials",
    "k-points and symmetry",
    "Self-consistency",
    "Files and interoperability",
    "Beyond DFT",
    "Hardware and performance",
]


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("jsiesta_docs_features", REPO_ROOT / "docs" / "_features.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


features = _load_module()


@pytest.fixture(scope="module")
def data():
    return features.load_features()


def test_feature_data_is_valid_and_ordered(data) -> None:
    assert [c.name for c in data.categories] == CATEGORY_ORDER
    assert all(data.implemented(c.id) for c in data.categories), "every category lists implemented features"
    assert data.with_status("planned") and data.with_status("not-planned")
    assert sorted(data.phases) == [1, 2, 3]


def test_status_values_are_used_consistently(data) -> None:
    for f in data.features:
        if f.status == "validated":
            assert f.reference and f.tolerance and f.tests, f.id
            # at least one cited test must reach outside jsiesta: a gated external reference, a frozen reference run
            # (tests/fixtures/references), a frozen fixture of another code, or a reference library
            texts = [(REPO_ROOT / t.split("::")[0]).read_text(encoding="utf-8") for t in f.tests]
            markers = ("external_refs", "frozen_reference", "fixtures", "pyscf")
            assert any(m in text for text in texts for m in markers), f.id
        if f.status == "self-consistent":
            assert f.tests, f.id
            if f.reference:  # a comparison outside the tests must say so
                assert any(m in f.reference for m in ("by hand", "not by the tests", "CPU path")), f.id
        if f.status in ("planned", "not-planned"):
            assert f.workaround, f.id
            assert (f.phase is not None) == (f.status == "planned"), f.id
        if f.glance:
            assert f.implemented and f.spin and f.forces_stress is not None and f.gpu is not None, f.id


_MINIMAL = """
[[category]]
id = "calculations"
name = "Calculations"
short = "Calculations"

[[phase]]
id = 1
name = "usability"

[[feature]]
id = "total-energy"
name = "Total energy"
category = "calculations"
summary = "Energy."
status = "validated"
reference = "SIESTA"
tolerance = "2 meV"
tests = ["tests/test_siesta_parity.py::test_siesta_total_and_free_energy_parity"]
fdf = ["MeshCutoff"]
python = ["mesh_cutoff_ry"]
docs = ["user_guide/running"]
since = "0.1.0"
"""


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('status = "validated"', 'status = "verified"', "unknown status"),
        ('category = "calculations"\nsummary', 'category = "physics"\nsummary', "unknown category"),
        ("test_siesta_parity.py::", "test_does_not_exist.py::", "does not exist"),
        ("::test_siesta_total_and_free_energy_parity", "::test_no_such_test", "is not defined"),
        ('docs = ["user_guide/running"]', 'docs = ["user_guide/no_such_page"]', "does not exist under docs"),
        ('fdf = ["MeshCutoff"]', 'fdf = ["Mesh.NoSuchLabel"]', "not known to jax_siesta/io/fdf.py"),
        ('python = ["mesh_cutoff_ry"]', 'python = ["no_such_setting_xyz"]', "not found in jax_siesta"),
        ('reference = "SIESTA"\n', "", "missing or empty ['reference']"),
        ('since = "0.1.0"', 'since = "0.1.0"\nphase = 1', "'workaround' and 'phase'"),
        ('since = "0.1.0"', 'since = "0.1.0"\nspin = [3]', "spin must be"),
        ('since = "0.1.0"', 'since = "0.1.0"\nvalidated_by = "me"', "unknown fields"),
    ],
)
def test_validator_rejects_broken_data(tmp_path: Path, old: str, new: str, message: str) -> None:
    good = tmp_path / "good.toml"
    good.write_text(_MINIMAL, encoding="utf-8")
    assert [f.id for f in features.load_features(good).features] == ["total-energy"]
    assert old in _MINIMAL
    bad = tmp_path / "bad.toml"
    bad.write_text(_MINIMAL.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(features.FeatureDataError, match=re.escape(message)):
        features.load_features(bad)


def test_validator_rejects_duplicates_and_planned_without_phase(tmp_path: Path) -> None:
    dup = tmp_path / "dup.toml"
    dup.write_text(_MINIMAL + _MINIMAL[_MINIMAL.index("[[feature]]"):], encoding="utf-8")
    with pytest.raises(features.FeatureDataError, match="duplicate feature id 'total-energy'"):
        features.load_features(dup)
    planned = tmp_path / "planned.toml"
    planned.write_text(
        _MINIMAL + '\n[[feature]]\nid = "ase"\nname = "ASE"\ncategory = "calculations"\nsummary = "x"\n'
        'status = "planned"\nworkaround = "y"\n',
        encoding="utf-8",
    )
    with pytest.raises(features.FeatureDataError, match=r"missing or empty \['phase'\]"):
        features.load_features(planned)


def test_readme_block_is_generated_from_the_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "docs" / "_features.py"), "--check"], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr + "\nRun `python docs/_features.py --readme` (make features)."
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.count(features.README_BEGIN) == 1 and readme.count(features.README_END) == 1
    stale = tmp_path / "README.md"
    stale.write_text(readme.replace(" — validated", " — tested", 1), encoding="utf-8")
    monkeypatch.setattr(features, "README_FILE", stale)
    assert features.main(["--check"]) == 1
    assert features.main(["--readme"]) == 0
    assert stale.read_text(encoding="utf-8") == readme


def test_front_page_summary_names_features_of_the_data(data) -> None:
    index = (REPO_ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    assert ".. include:: _generated/features_summary.inc" in index
    assert ":doc:`features/index`" in index
    toctree = index[index.index(".. toctree::"):].split()
    assert toctree[toctree.index("getting_started/index") + 1] == "features/index"  # second tab
    page = (REPO_ROOT / "docs" / "features" / "index.rst").read_text(encoding="utf-8")
    assert ".. include:: ../_generated/features.inc" in page

    summary = features.render_summary(data)
    names = features.summary_names(summary)
    implemented = {f.name for f in data.features if f.implemented}
    assert names and set(names) <= implemented, set(names) - implemented
    assert set(names) == implemented, "every implemented feature is on the front page"
