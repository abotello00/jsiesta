"""Reduce a fully relativistic ONCVPSP PSML file to a small test fixture (``tests/fixtures/psml_fr/Bi.psml``).

Theory:
    The spin-orbit tests need a heavy atom whose PSML file carries both a ``scalar_relativistic`` and an ``lj``
    projector set, in that order (the order that hid the spin-orbit projectors before the fix of the projector
    selection). libpsml's example ``83_Bi_r.psml`` (ONCVPSP 3.3.0, PBE, fully relativistic, BSD licence of
    libpsml) is such a file; it is 335 kB.

Algorithm:
    Keeps the header, the valence and pseudo-core charges, the local potential, the ``scalar_relativistic``
    semilocal potentials and the ``scalar_relativistic`` and ``lj`` projector sets; drops the ONCVPSP input and
    the ``spin_orbit`` and ``lj`` semilocal sets and the ``spin_orbit`` projector set; keeps every second point
    of the radial grid and of every table (11 significant digits).

Invariants:
    The result is a valid PSML 1.1 file with the same physics up to the coarser radial tables.

SIESTA Mapping:
    None (test data).

Usage: ``python tests/fixtures/reduce_fr_psml.py <83_Bi_r.psml> tests/fixtures/psml_fr/Bi.psml``
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

NS = "http://esl.cecam.org/PSML/ns/1.1"


def _thin(text: str) -> tuple[str, int]:
    """Every second number of a whitespace-separated table, 11 significant digits, four per line."""
    vals = [float(x) for x in text.split()][::2]
    items = [f"{v:.11g}" for v in vals]
    lines = ["  ".join(items[i : i + 4]) for i in range(0, len(items), 4)]
    return "\n" + "\n".join(lines) + "\n", len(vals)


def reduce_psml(src: str, dst: str) -> None:
    """Write the reduced fixture ``dst`` from the full file ``src`` (see the module description)."""
    ET.register_namespace("", NS)
    tree = ET.parse(src)
    root = tree.getroot()
    q = f"{{{NS}}}"
    root.attrib.pop("uuid", None)  # not the original file any more
    prov = root.find(q + "provenance")
    if prov is not None:
        for child in list(prov):
            if child.tag == q + "input-file":
                prov.remove(child)
        note = ET.SubElement(prov, q + "annotation")
        note.set(
            "jsiesta-fixture",
            "reduced from libpsml examples/83_Bi_r.psml by tests/fixtures/reduce_fr_psml.py: every second grid "
            "point; spin_orbit and lj semilocal sets, spin_orbit projector set and ONCVPSP input removed",
        )
    for tag, set_name in (("semilocal-potentials", "spin_orbit"), ("semilocal-potentials", "lj"),
                          ("nonlocal-projectors", "spin_orbit")):  # fmt: skip
        for blk in root.findall(q + tag):
            if blk.get("set") == set_name:
                root.remove(blk)
    grid = root.find(q + "grid")
    assert grid is not None
    gd = grid.find(q + "grid-data")
    assert gd is not None and gd.text
    gd.text, n = _thin(gd.text)
    grid.set("npts", str(n))
    for data in root.iter(q + "data"):
        if data.text and data.text.strip():
            data.text, n = _thin(data.text)
            if data.get("npts") is not None:
                data.set("npts", str(n))
    tree.write(dst, encoding="UTF-8", xml_declaration=True)


if __name__ == "__main__":
    reduce_psml(sys.argv[1], sys.argv[2])
