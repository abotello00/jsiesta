"""Electric dipole moment of cells with vacuum (``jax_siesta.observables.multipoles``).

What is checked, and against what. Against the literature: the PBE dipole of water, with the basis-set error of
the default DZP basis measured and SIESTA's value for the same input. Against symmetry: zero for H2 and for a
mirror-symmetric slab whose centre lies on a mesh plane. Against itself: invariance under a rigid translation
across the cell boundary, undefined (NaN) components in periodic directions. Against a different estimator: the
sign of the Mulliken point-charge dipole. Against SIESTA 5.4.2 (gated): the dipole SIESTA prints for the same
input and basis.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest

from jax_siesta.app import report
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.grid.electrostatics import E_BOHR_TO_DEBYE
from jax_siesta.core.types import BOHR_TO_ANGSTROM

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
H2O_FDF = REPO_ROOT / "examples" / "h2o" / "h2o.fdf"
#: examples/h2o: experimental geometry (O-H 0.957 Ang, 104.5 deg), C2 axis along +y (from O towards the H atoms).
H2O_POS = np.array([[4.000, 4.000, 4.000], [4.757, 4.586, 4.000], [3.243, 4.586, 4.000]])


def _h2o(shift: np.ndarray | None = None, box: float = 8.0) -> object:
    pos = H2O_POS + (box - 8.0) / 2.0
    if shift is not None:
        pos = np.mod(pos + shift, box)  # wrapped into the cell: the molecule straddles the boundary
    return make_structure(np.eye(3) * box, ["O", "H", "H"], pos)


def _run_h2o(structure: object, **settings: object):  # type: ignore[no-untyped-def]
    opts = {"basis": "DZP", "xc_functional": "PBE", "mesh_cutoff_ry": 150.0, **settings}
    return Calculation.from_structure(structure, pseudo_dir=PSEUDOS, **opts).run(compute_forces_stress=False)


def test_water_dipole_direction_magnitude_and_basis_convergence(tmp_path: Path, record_residuals) -> None:
    """Water, PBE: the dipole lies along the C2 axis, points from O to the H atoms, and has the magnitude of the basis.

    Literature: PBE at the complete-basis limit 1.80 D (experiment 1.855 D). The NAO basis converges to it from
    below: measured 1.4287 D (DZP, PAO.EnergyShift 0.01 Ry, the SIESTA default; SIESTA 5.4.2 prints 1.4301 D for
    the same input with its own basis), 1.5685 D (DZP, 0.002 Ry), 1.7511 D (TZ2P, 0.001 Ry, 12 Ang box). A mesh of
    300 instead of 150 Ry changes the DZP value by 1e-4 D. Tolerances: components normal to C2 below 1e-6 D
    (mirror symmetry of the molecule and of the mesh); DZP within 0.03 D of 1.43 D; TZ2P within 0.1 D of 1.80 D.
    The dipole is in the report, ``Results.to_dict()`` and the ASE ``dipole`` property (e Ang).
    """
    res = _run_h2o(_h2o())
    p = res.dipole_debye
    assert res.dipole is not None and res.dipole.vacuum.shape == "molecule"
    assert np.all(np.isfinite(p))
    assert abs(p[0]) < 1e-6 and abs(p[2]) < 1e-6 and p[1] > 0.0, p  # along +y: towards the H atoms
    np.testing.assert_allclose(res.dipole_e_ang * (E_BOHR_TO_DEBYE / BOHR_TO_ANGSTROM), p, rtol=1e-12)
    big = _run_h2o(_h2o(box=12.0), basis="TZ2P", energy_shift_ry=0.001)
    p_big = float(np.linalg.norm(big.dipole_debye))
    record_residuals({"dzp_debye_vs_1.43": abs(p[1] - 1.43), "tz2p_debye_vs_pbe_1.80": abs(p_big - 1.80)},
                     {"dzp_debye_vs_1.43": 0.03, "tz2p_debye_vs_pbe_1.80": 0.1})  # fmt: skip
    assert abs(p[1] - 1.43) < 0.03 and abs(p_big - 1.80) < 0.1 and p_big > p[1], (p, p_big)

    lines = report.dipole_lines(res)
    assert lines and "Electric dipole (Debye)" in lines[0] and f"{p[1]:12.6f}" in lines[0]
    rec = json.loads(json.dumps(res.to_dict()))
    assert rec["dipole"]["vector_debye"][1] == pytest.approx(p[1], abs=1e-12)
    assert rec["dipole"]["vacuum"]["shape"] == "molecule"
    pytest.importorskip("ase")
    from jax_siesta.interop.ase import _ase_properties

    np.testing.assert_allclose(_ase_properties(res, periodic=True)["dipole"], res.dipole_e_ang, rtol=1e-14)


def test_dipole_is_invariant_under_translation_across_the_cell_boundary(record_residuals) -> None:
    """The same water molecule shifted by (3.9, 3.7, 3.95) Ang and wrapped into the 8 Ang cell, so that its atoms sit
    on both sides of the boundary along a1 and a2: the cut moves with it and the dipole is unchanged up to the
    egg-box variation of the mesh (measured 2.9e-4 D at 150 Ry, against 1.43 D). Tolerance 1e-3 D."""
    ref = _run_h2o(_h2o())
    shifted = _run_h2o(_h2o(shift=np.array([3.9, 3.7, 3.95])))
    pos = np.asarray(shifted.structure.positions) * BOHR_TO_ANGSTROM
    assert np.ptp(pos, axis=0).max() > 4.0  # the wrapped molecule is split across the boundary
    diff = float(np.max(np.abs(shifted.dipole_debye - ref.dipole_debye)))
    record_residuals({"translation_debye": diff}, {"translation_debye": 1e-3})
    assert diff < 1e-3, (shifted.dipole_debye, ref.dipole_debye)


def test_mulliken_point_charges_give_the_same_sign() -> None:
    """The Mulliken point-charge dipole sum_I q_I R_I (charges positive on H, negative on O) points the same way as
    the dipole of the density, within 10 degrees, and has the same order of magnitude.

    SZ basis: with DZP the Mulliken charges of water have the unphysical sign (measured O +0.118 e: the H
    polarisation orbitals take the O population, the known basis dependence of Mulliken charges), while SZ gives
    O -0.645 e: point-charge dipole 1.816 D against 2.116 D from the density, the same direction."""
    res = _run_h2o(_h2o(), basis="SZ")
    q = res.mulliken().atom_charges
    assert q[0] < 0.0 < q[1] and q[2] > 0.0
    pos = np.asarray(res.structure.positions)
    p_mull = (q[:, None] * (pos - pos.mean(axis=0))).sum(axis=0) * E_BOHR_TO_DEBYE
    p = res.dipole_debye
    cos = float(p_mull @ p / (np.linalg.norm(p_mull) * np.linalg.norm(p)))
    assert cos > np.cos(np.radians(10.0)), (p_mull, p)
    assert 0.3 < np.linalg.norm(p_mull) / np.linalg.norm(p) < 3.0, (p_mull, p)


def test_zero_for_h2_and_a_symmetric_slab_and_undefined_in_bulk() -> None:
    """H2 (8 Ang box) with its centre on a mesh point, and a layer of H2 molecules standing along z with their centres on a
    mesh plane (mirror symmetric through that plane): the dipole vanishes to rounding (measured 5e-14 and 5e-15 D;
    tolerance 1e-8 D). The slab has no dipole in the plane (NaN, ``None`` in the JSON) and the ASE ``dipole`` has
    NaN there; bulk Si has no dipole at all (no lines in the report, no ASE property)."""
    mol = Calculation.from_structure(
        make_structure(np.eye(3) * 8.0, ["H", "H"], [[4.0 - 0.37, 4.0, 4.0], [4.0 + 0.37, 4.0, 4.0]]),
        pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=100.0, mesh_shape=(40, 40, 40),
    ).run(compute_forces_stress=False)
    assert mol.dipole is not None and mol.dipole.vacuum.shape == "molecule"
    assert float(np.max(np.abs(mol.dipole_debye))) < 1e-8, mol.dipole_debye

    slab = Calculation.from_structure(
        make_structure(np.diag([3.0, 3.0, 12.0]), ["H", "H"], [[1.5, 1.5, 6.0 - 0.37], [1.5, 1.5, 6.0 + 0.37]]),
        pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=100.0, mesh_shape=(16, 16, 64),
        k_grid=(2, 2, 1),
    ).run(compute_forces_stress=False)
    d = slab.dipole
    assert d is not None and d.vacuum.shape == "slab" and d.vacuum.axes == (2,)
    assert np.isnan(slab.dipole_debye[0]) and np.isnan(slab.dipole_debye[1])
    assert abs(slab.dipole_debye[2]) < 1e-8, slab.dipole_debye
    rec = slab.to_dict()["dipole"]
    assert rec["vector_debye"][0] is None and rec["normal_debye"][2] is not None
    assert any("defined along the vacuum direction(s) a3 only" in line for line in report.dipole_lines(slab))

    si = Calculation.from_structure(
        make_structure(np.array([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]), ["Si", "Si"],
                       [[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]]),
        pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=60.0, k_grid=(2, 2, 2),
    ).run(compute_forces_stress=False)
    assert si.dipole is not None and si.dipole.vacuum.shape == "bulk" and not si.dipole.defined
    assert np.all(np.isnan(si.dipole_e_ang)) and report.dipole_lines(si) == []
    pytest.importorskip("ase")
    from jax_siesta.interop.ase import _ase_properties

    assert "dipole" not in _ase_properties(si, periodic=True)
    p_slab = _ase_properties(slab, periodic=False)["dipole"]
    assert np.isnan(p_slab[0]) and abs(p_slab[2]) < 1e-8


@pytest.mark.frozen_reference("h2o_dipole")
def test_water_dipole_against_siesta(tmp_path: Path, record_residuals) -> None:
    """examples/h2o (PBE, DZP, 8 Ang box, 150 Ry) in SIESTA 5.4.2 and in jsiesta with SIESTA's basis
    (``User.Basis T`` with the ``.ion.xml`` files SIESTA wrote) on SIESTA's 60^3 mesh.

    Measured by hand: SIESTA ``Electric dipole (a.u.)`` (0, 0.562631, 0), jsiesta (0, 0.562651, 0) e Bohr, a
    difference of 2.0e-5 e Bohr (5e-5 D). Tolerance 2e-4 e Bohr.
    """
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    fdf = H2O_FDF.read_text() + "SCF.DM.Tolerance 1e-6\nSCF.H.Tolerance 1e-5 eV\n"
    (tmp_path / "h2o.fdf").write_text(fdf)
    for el in ("O", "H"):
        (tmp_path / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
    out = run_siesta_directory(tmp_path, "h2o.fdf", timeout=900, reference="h2o_dipole").read_text()
    num = r"\s+([-+0-9.eE]+)"
    p_s = np.array([float(x) for x in re.findall(r"siesta: Electric dipole \(a\.u\.\)\s+=" + num * 3, out)[-1]])
    run = tmp_path / "js"
    run.mkdir()
    (run / "h2o.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [60 60 60]\n")
    for name in ("O.psml", "H.psml", "O.ion.xml", "H.ion.xml"):
        (run / name).write_bytes((tmp_path / name).read_bytes())
    res = Calculation.from_fdf(run / "h2o.fdf").run(compute_forces_stress=False)
    p_js = res.dipole_e_ang / BOHR_TO_ANGSTROM
    err = float(np.max(np.abs(p_js - p_s)))
    record_residuals({"dipole_e_bohr": err}, {"dipole_e_bohr": 2e-4})
    assert err < 2e-4, (p_js, p_s)
