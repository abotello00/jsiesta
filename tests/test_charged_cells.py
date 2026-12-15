"""Charged cells: compensating background, Madelung correction of isolated ions, warnings elsewhere.

What is checked, and against what. Against the literature: the Madelung constants of the simple, body-centred and
face-centred cubic lattices (Makov and Payne 1995; SIESTA's ``madelung.f`` in Rydberg). Against electrostatics: an
ion (H3O+) in cubic boxes of increasing edge L, at the same mesh spacing: the uncorrected energy goes as
-q^2 alpha / (2L) (fitted slope) and the corrected energy is flat up to the 1/L^3 term; the ionisation potential of
water converges faster with the correction. Against SIESTA 5.4.2 (gated): ``Emadel`` and the total energy of H3O+ in
an SC cell with the same basis. The report and the JSON say that a compensating background is implied; a charged
bulk cell gets a warning and no correction.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pytest

from jax_siesta.app import JSiestaWarning, report
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from jax_siesta.grid.electrostatics import MADELUNG_CUBIC, cubic_cell_type, ewald_madelung_energy

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
_CT, _ST = 0.26994, 0.96288  # H-O-H 113 deg, O-H 0.98 Ang (pyramidal H3O+)
H3O = np.array([[0.0, 0.0, 0.0]] + [[0.98 * _ST * np.cos(f), 0.98 * _ST * np.sin(f), 0.98 * _CT]
                                    for f in np.radians([0.0, 120.0, 240.0])])  # fmt: skip
H2O = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
SPACING = 0.2  # Ang


def _ion(pos: np.ndarray, labels: list[str], edge: float, charge: float, nspin: int = 1):  # type: ignore[no-untyped-def]
    st = make_structure(np.eye(3) * edge, labels, pos + edge / 2.0)
    return Calculation.from_structure(
        st, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=100.0, net_charge=charge,
        nspin=nspin, mesh_shape=(int(round(edge / SPACING)),) * 3, d_tol=1e-7, h_tol_ha=1e-7,
    ).run(compute_forces_stress=False)


def test_madelung_constants_of_cubic_lattices() -> None:
    """Ewald energy of unit charges in a neutralising background, E_M = -alpha / (2L), L the conventional cube edge:
    alpha = 2.837297 (SC), 3.639233 (BCC), 4.584862 (FCC) to 1e-6 (measured 2.8372975, 3.6392334, 4.5848621); the
    same for any edge (scaling 1/L) and independent of the Ewald splitting (relative tolerance 1e-10 changes the
    result by 4e-15 Ha). SIESTA's Rydberg constants are twice these. ``cubic_cell_type`` recognises the primitive
    cells as SIESTA's ``typecell`` does."""
    for edge in (7.3, 18.9):
        cells = {
            "sc": np.eye(3) * edge,
            "fcc": 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T,
            "bcc": 0.5 * edge * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]).T,
        }
        for name, cell in cells.items():
            alpha = -2.0 * edge * ewald_madelung_energy(cell)
            assert alpha == pytest.approx(MADELUNG_CUBIC[name], abs=1e-6), (name, alpha)
            kind = cubic_cell_type(cell)
            assert kind is not None and kind[0] == name and kind[1] == pytest.approx(edge, rel=1e-12)
    ortho = np.diag([10.0, 12.0, 15.0])
    assert ewald_madelung_energy(ortho) == pytest.approx(ewald_madelung_energy(ortho, tol=1e-12), abs=1e-13)
    assert cubic_cell_type(ortho) is None
    # A tetragonal cell (SIESTA has no constant for it) lies between the cubes of its two edges.
    e_tet = ewald_madelung_energy(np.diag([10.0, 10.0, 12.0]))
    assert ewald_madelung_energy(np.eye(3) * 10.0) < e_tet < ewald_madelung_energy(np.eye(3) * 12.0) < 0.0


def test_madelung_slope_and_corrected_energy_of_an_ion(record_residuals) -> None:
    """H3O+ (SZ, LDA) in cubic boxes of 9, 11, 13, 15 Ang at a mesh spacing of 0.2 Ang.

    Measured: uncorrected total -483.25939, -482.89667, -482.63460, -482.43770 eV (spread 0.82 eV). The fit
    a + b/L + c/L^3 gives b = -20.467 eV Ang against -q^2 alpha / 2 = -20.428 eV Ang (0.19 %). The corrected total
    (Madelung term 2.2698 ... 1.3619 eV added) varies by 0.086 eV and follows a + c/L^3 with residuals below 1.4e-4 eV
    (the quadrupole term of Makov and Payne, not corrected). Tolerances: fitted slope within 1 % of q^2 alpha / 2,
    residual of the 1/L^3 fit of the corrected energy below 1e-3 eV, corrected spread below 0.15 of the uncorrected.
    """
    edges = np.array([9.0, 11.0, 13.0, 15.0])
    unc, cor, mad = [], [], []
    for edge in edges:
        res = _ion(H3O, ["O", "H", "H", "H"], float(edge), 1.0)
        e = res.energies_ev
        assert res.observables.madelung_applied and e["madelung_correction"] > 0.0
        unc.append(e["total_uncorrected"])
        cor.append(e["total"])
        mad.append(e["madelung_correction"])
        assert e["total"] == pytest.approx(e["total_uncorrected"] + e["madelung_correction"], abs=1e-9)
    unc_a, cor_a = np.array(unc), np.array(cor)
    np.testing.assert_allclose(np.array(mad) * edges, MADELUNG_CUBIC["sc"] / 2.0 * HARTREE_TO_EV * BOHR_TO_ANGSTROM,
                               rtol=1e-6)  # fmt: skip
    x = np.stack([np.ones_like(edges), 1.0 / edges, 1.0 / edges**3], axis=1)
    coef = np.linalg.lstsq(x, unc_a, rcond=None)[0]
    slope_expected = -MADELUNG_CUBIC["sc"] / 2.0 * HARTREE_TO_EV * BOHR_TO_ANGSTROM  # eV Ang, q = 1
    xc = np.stack([np.ones_like(edges), 1.0 / edges**3], axis=1)
    coef_c = np.linalg.lstsq(xc, cor_a, rcond=None)[0]
    resid = {
        "slope_rel": abs(coef[1] / slope_expected - 1.0),
        "corrected_cubic_fit_ev": float(np.max(np.abs(cor_a - xc @ coef_c))),
        "spread_ratio": float(np.ptp(cor_a) / np.ptp(unc_a)),
    }
    tol = {"slope_rel": 0.01, "corrected_cubic_fit_ev": 1e-3, "spread_ratio": 0.15}
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid


def test_ionisation_potential_converges_faster_with_the_correction(record_residuals) -> None:
    """IP of water, E(H2O+, doublet) - E(H2O), in boxes of 9, 12, 15 Ang (SZ, LDA).

    Measured (9, 11, 13, 15 Ang): uncorrected 10.999, 11.378, 11.648, 11.849 eV; corrected 13.269, 13.235, 13.219,
    13.211 eV. Test: over 9, 12, 15 Ang the spread of the corrected IP is below 0.15 of the uncorrected one (measured
    0.068; corrected spread 0.058 eV)."""
    ip_unc, ip_cor = [], []
    for edge in (9.0, 12.0, 15.0):
        neutral = _ion(H2O, ["O", "H", "H"], edge, 0.0)
        cation = _ion(H2O, ["O", "H", "H"], edge, 1.0, nspin=2)
        assert "madelung_correction" not in neutral.energies_ev
        ip_unc.append(cation.energies_ev["total_uncorrected"] - neutral.energy_ev)
        ip_cor.append(cation.energy_ev - neutral.energy_ev)
    ratio = float(np.ptp(ip_cor) / np.ptp(ip_unc))
    record_residuals({"ip_spread_ratio": ratio, "ip_corrected_spread_ev": float(np.ptp(ip_cor))},
                     {"ip_spread_ratio": 0.15})  # fmt: skip
    assert ratio < 0.15 and 12.5 < ip_cor[-1] < 14.0, (ip_unc, ip_cor)


def test_background_is_reported_and_bulk_gets_a_warning_and_no_correction() -> None:
    """A charged cell says that a compensating background is implied (options block, notes, JSON). Bulk Si with one
    electron removed: no Madelung correction (``madelung_correction`` 0, ``total`` equals ``total_uncorrected``) and a
    warning that names the would-be correction; an isolated ion prints the Madelung line."""
    si = Calculation.from_structure(
        make_structure(np.array([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]), ["Si", "Si"],
                       [[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]]),
        pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=60.0, k_grid=(2, 2, 2), net_charge=1.0,
    )
    lines: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = si.run(log=lines.append, compute_forces_stress=False)
    text = "\n".join(lines)
    assert any(issubclass(w.category, JSiestaWarning) and "no finite-size correction" in str(w.message) for w in caught)
    assert "uniform compensating background of -1 e" in text and "no finite-size correction" in text
    e = res.energies_ev
    assert e["madelung_correction"] == 0.0 and e["total"] == e["total_uncorrected"]
    rec = res.to_dict()
    assert rec["electrostatics"]["net_charge"] == 1.0 and not rec["electrostatics"]["madelung_applied"]
    assert any("compensating background" in n for n in rec["electrostatics"]["notes"])
    assert rec["settings"]["net_charge"]["value"] == 1.0

    ion = _ion(H3O, ["O", "H", "H", "H"], 9.0, 1.0)
    final = "\n".join(report.final_lines(ion))
    assert "Madelung =" in final and "Total without Madelung correction" in final
    assert ion.to_dict()["electrostatics"]["madelung_applied"]


@pytest.mark.frozen_reference("h3o_charged")
def test_charged_molecule_against_siesta(tmp_path: Path, record_residuals) -> None:
    """H3O+ in a 10 Ang SC cell (SZ, LDA, 100 Ry, ``NetCharge 1``) in SIESTA 5.4.2 and in jsiesta with SIESTA's basis
    on its 64^3 mesh.

    Measured by hand: ``Emadel`` 2.042804 eV in SIESTA and 2.0428039 eV in jsiesta; Total -481.205148 and -481.203669
    eV (1.5 meV, the neutral-atom tables, decision D-025, as for neutral molecules). Tolerances 1e-5 eV for the
    Madelung term, 5e-3 eV for the total.
    """
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    rows = "\n".join(f"  {p[0] + 5:.6f} {p[1] + 5:.6f} {p[2] + 5:.6f} {1 if i == 0 else 2}" for i, p in enumerate(H3O))
    fdf = (
        "SystemLabel h3o\n%block ChemicalSpeciesLabel\n  1 8 O\n  2 1 H\n%endblock ChemicalSpeciesLabel\n"
        "LatticeConstant 10.0 Ang\n%block LatticeVectors\n  1.0 0.0 0.0\n  0.0 1.0 0.0\n  0.0 0.0 1.0\n"
        "%endblock LatticeVectors\nAtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n"
        f"{rows}\n%endblock AtomicCoordinatesAndAtomicSpecies\nNetCharge 1.0\nPAO.BasisSize SZ\nXC.Functional LDA\n"
        "XC.Authors PZ\nMeshCutoff 100 Ry\nSCF.DM.Tolerance 1e-7\nSCF.H.Tolerance 1e-6 eV\n"
    )
    (tmp_path / "h3o.fdf").write_text(fdf)
    for el in ("O", "H"):
        (tmp_path / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
    out = run_siesta_directory(tmp_path, "h3o.fdf", timeout=900, reference="h3o_charged").read_text()
    num = r"\s+([-+0-9.eE]+)"
    mad_s = float(re.findall(r"siesta: Emadel\s+=" + num, out)[-1])
    e_s = float(re.findall(r"siesta:\s+Total =" + num, out)[-1])
    run = tmp_path / "js"
    run.mkdir()
    (run / "h3o.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [64 64 64]\n")
    for name in ("O.psml", "H.psml", "O.ion.xml", "H.ion.xml"):
        (run / name).write_bytes((tmp_path / name).read_bytes())
    res = Calculation.from_fdf(run / "h3o.fdf").run(compute_forces_stress=False)
    resid = {"madelung_ev": abs(res.energies_ev["madelung_correction"] - mad_s), "total_ev": abs(res.energy_ev - e_s)}
    tol = {"madelung_ev": 1e-5, "total_ev": 5e-3}
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
