"""Slab dipole correction and external field along the slab normal (``jax_siesta.grid.electrostatics``).

What is checked, and against what. Against electrostatics: a polar layer (one water molecule per 3.6 x 3.6 Ang
cell, C2 axis along z) in cells with 8 to 20 Ang of vacuum. Without the correction the vacuum potential has the
slope 4 pi p / Omega of the periodic images and the energy converges as 1/L with the slope -2 pi p^2 / A; with it
the vacuum potential is flat on both sides, the step is 4 pi p / A, and the energy no longer depends on the vacuum.
Against finite differences: forces and stress with the correction and with a field. Against symmetry: a mirror-
symmetric slab is unchanged, the symmetry route gives the same numbers. Against SIESTA 5.4.2 (gated): the energy
of the correction (``DUext``), the dipole and the change of the energy and of the forces it causes, with the same
basis and mesh. Errors for inputs the correction cannot honour.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

from jax_siesta.app import InputError
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from jax_siesta.grid.electrostatics import planar_average

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
A_LAYER = 3.6  # Ang, in-plane lattice constant
SPACING = 0.2  # Ang, mesh spacing along z (the in-plane mesh is 18 x 18): the same for every vacuum
LAYER_FDF = """SystemLabel layer
%block ChemicalSpeciesLabel
  1 8 O
  2 1 H
%endblock ChemicalSpeciesLabel
LatticeConstant 1.0 Ang
%block LatticeVectors
  3.6 0.0 0.0
  0.0 3.6 0.0
  0.0 0.0 12.0
%endblock LatticeVectors
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies
  1.800  1.800  2.000  1
  2.557  1.800  1.414  2
  1.043  1.800  1.414  2
%endblock AtomicCoordinatesAndAtomicSpecies
PAO.BasisSize SZ
XC.Functional LDA
XC.Authors PZ
MeshCutoff 100 Ry
%block kgrid.MonkhorstPack
 2 0 0 0.0
 0 2 0 0.0
 0 0 1 0.0
%endblock kgrid.MonkhorstPack
SCF.DM.Tolerance 1e-7
SCF.H.Tolerance 1e-6 eV
"""


def _layer(lz: float, dz: float = 0.0, strain: np.ndarray | None = None) -> object:
    """Water layer: O at z = 2 Ang (+ dz), the H atoms 0.586 Ang below it; the dipole points along -z."""
    pos = np.array([[0.0, 0.0, dz], [0.757, 0.0, -0.586], [-0.757, 0.0, -0.586]]) + [A_LAYER / 2, A_LAYER / 2, 2.0]
    cell = np.diag([A_LAYER, A_LAYER, lz])
    if strain is not None:
        cell, pos = cell @ strain.T, pos @ strain.T
    return make_structure(cell, ["O", "H", "H"], pos)


def _calc(structure: object, lz: float, **settings: object) -> Calculation:
    return Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=100.0, k_grid=(2, 2, 1),
        mesh_shape=(18, 18, int(round(lz / SPACING))), d_tol=1e-8, h_tol_ha=1e-8, e_tol_ha=1e-10, **settings,
    )


def _vacuum_profile(res, lz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    """Planar average of the electrostatic potential (eV) in the vacuum below and above the cut plane."""
    v = res.grid_functions("v_electrostatic")["v_electrostatic"].values[0]
    prof = planar_average(v, 2) * HARTREE_TO_EV
    z = np.arange(prof.size) * SPACING
    z_cut = res.electrostatics.vacuum.cuts[2] * lz
    above = (z > 5.2) & (z < z_cut - 0.3)  # between the top of the layer (orbitals end near 5 Ang) and the cut
    below = (z > z_cut + 0.3) & (z < lz - 0.6)  # between the cut and the bottom of the layer (wrapped)
    return z, prof, np.array([above, below])


def test_vacuum_convergence_flat_potential_and_step(record_residuals) -> None:
    """Vacuum lengths L = 12, 16, 20, 24 Ang at the same mesh spacing.

    Measured. Without the correction: vacuum slope -0.4973, -0.3692, -0.2936, -0.2436 eV/Ang, equal to
    4 pi p / Omega of each run to 1e-4 eV/Ang; total energy -474.23207, -474.20578, -474.19026, -474.18001 eV, whose
    fit a + b/L + c/L^2 gives b = -1.1735 eV Ang against -2 pi p^2 / A = -1.1760 eV Ang (0.2 %) and a = -474.13006,
    4.6e-5 eV from the corrected energy. With the correction: energy -474.1300142 ... -474.1300134 eV (spread
    7.8e-7 eV: the layer and its mesh are the same, only the vacuum changes); slopes on both sides below 9e-5 eV/Ang;
    step 5.73050 eV against 4 pi |p| / A = 5.73047 eV (4.3e-5 eV); uncorrected slopes within 3.6e-4 of
    4 pi p / Omega; dipole -0.775591 e Bohr in every cell (without: -0.8076 to
    -0.7914, enhanced by the spurious field). Tolerances: corrected energies within 1e-5 eV, slopes below 5e-4
    eV/Ang, step within 1e-3 eV, fitted slope within 2 %, uncorrected slope within 1 % of 4 pi p / Omega.
    """
    lengths = (12.0, 16.0, 20.0, 24.0)
    e_unc, e_cor, p_cor = [], [], []
    slope_err, flat, step_err = 0.0, 0.0, 0.0
    area = (A_LAYER / BOHR_TO_ANGSTROM) ** 2
    for lz in lengths:
        for corr in (False, True):
            res = _calc(_layer(lz), lz, slab_dipole_correction=corr).run(compute_forces_stress=False)
            assert res.converged and res.dipole is not None and res.dipole.vacuum.axes == (2,)
            p = float(res.dipole_e_ang[2]) / BOHR_TO_ANGSTROM
            z, prof, (above, below) = _vacuum_profile(res, lz)
            s_above = np.polyfit(z[above], prof[above], 1)[0]
            s_below = np.polyfit(z[below], prof[below], 1)[0]
            if not corr:
                e_unc.append(res.energy_ev)
                vol = area * lz / BOHR_TO_ANGSTROM
                expected = 4.0 * np.pi * p / vol * HARTREE_TO_EV / BOHR_TO_ANGSTROM
                slope_err = max(slope_err, abs(s_above / expected - 1.0), abs(s_below / expected - 1.0))
            else:
                e_cor.append(res.energy_ev)
                p_cor.append(p)
                assert "dipole_correction" in res.energies_ev
                flat = max(flat, abs(s_above), abs(s_below))
                step = abs(prof[below].mean() - prof[above].mean())
                step_err = max(step_err, abs(step - 4.0 * np.pi * abs(p) / area * HARTREE_TO_EV))
    inv_l = 1.0 / np.array(lengths)
    c2, c1, c0 = np.polyfit(inv_l, np.array(e_unc), 2)
    p_inf = float(np.mean(p_cor))
    b_expected = -2.0 * np.pi * p_inf**2 / area * HARTREE_TO_EV * BOHR_TO_ANGSTROM  # eV Ang
    resid = {
        "corrected_energy_spread_ev": float(np.ptp(e_cor)), "flat_slope_ev_ang": flat, "step_ev": step_err,
        "uncorrected_slope_rel": slope_err, "fit_slope_rel": abs(c1 / b_expected - 1.0),
        "extrapolated_vs_corrected_ev": abs(c0 - np.mean(e_cor)), "uncorrected_spread_ev": float(np.ptp(e_unc)),
    }
    tol = {
        "corrected_energy_spread_ev": 1e-5, "flat_slope_ev_ang": 5e-4, "step_ev": 1e-3, "uncorrected_slope_rel": 0.01,
        "fit_slope_rel": 0.02, "extrapolated_vs_corrected_ev": 1e-3,
    }
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
    assert resid["uncorrected_spread_ev"] > 0.03  # the uncorrected energy does depend on the vacuum
    assert p_inf < 0.0  # H atoms below O: positive charge at lower z


def _fd_force_and_stress(**settings: object) -> dict[str, float]:
    """Analytic F_z(O), sigma_xx, sigma_zz of the 12 Ang layer and their central differences of the free energy."""
    lz, h, eps = 12.0, 5e-4, 1e-3
    res = _calc(_layer(lz), lz, **settings).run()
    out = {"fz": float(res.forces_ev_ang[0, 2]), "sxx": float(res.stress_ev_ang3[0, 0]),
           "szz": float(res.stress_ev_ang3[2, 2])}  # fmt: skip
    e_p = _calc(_layer(lz, dz=h), lz, **settings).run(compute_forces_stress=False).free_energy_ev
    e_m = _calc(_layer(lz, dz=-h), lz, **settings).run(compute_forces_stress=False).free_energy_ev
    out["fz_fd"] = -(e_p - e_m) / (2.0 * h)
    vol = A_LAYER * A_LAYER * lz
    for name, (i, j) in (("sxx", (0, 0)), ("szz", (2, 2))):
        e_s = []
        for s in (eps, -eps):
            m = np.eye(3)
            m[i, j] += s
            e_s.append(_calc(_layer(lz, strain=m), lz, **settings).run(compute_forces_stress=False).free_energy_ev)
        out[name + "_fd"] = (e_s[0] - e_s[1]) / (2.0 * eps) / vol
    return out


def test_forces_and_stress_against_finite_differences(record_residuals) -> None:
    """F_z on O (step 5e-4 Ang) and sigma_xx (in plane), sigma_zz (strain 1e-3) of the 12 Ang layer, mesh fixed,
    without the correction, with it, and with it plus a field of 0.5 V/Ang along +z.

    The force on O is large (7 eV/Ang: the layer is compressed) and its central difference has an error of the same
    size with and without the correction: measured 2.17e-4, 2.20e-4, 2.22e-4 eV/Ang (off, on, field; 4.9e-4 to
    5.1e-4 at a step of 1e-3 Ang). The test therefore also compares the change caused by the correction and by the
    field (analytic 0.0290 and 0.0826 eV/Ang), which is free of that error: residuals 2.9e-6 and 5.6e-6 eV/Ang.
    Stress residuals 2.2e-6 to 3.0e-6 eV/Ang^3, changes 8e-8 to 4.9e-7. Tolerances: 5e-4 eV/Ang for each force,
    5e-5 eV/Ang for the changes, 2e-5 eV/Ang^3 for the stress and its changes.
    """
    off = _fd_force_and_stress(slab_dipole_correction=False)
    on = _fd_force_and_stress(slab_dipole_correction=True)
    field = _fd_force_and_stress(slab_dipole_correction=True, external_field_v_ang=(0.0, 0.0, 0.5))
    resid: dict[str, float] = {}
    for tag, d in (("off", off), ("on", on), ("field", field)):
        resid[f"{tag}_fz"] = abs(d["fz"] - d["fz_fd"])
        resid[f"{tag}_sxx"] = abs(d["sxx"] - d["sxx_fd"])
        resid[f"{tag}_szz"] = abs(d["szz"] - d["szz_fd"])
    for tag, d in (("on", on), ("field", field)):
        for k in ("fz", "sxx", "szz"):
            resid[f"change_{tag}_{k}"] = abs((d[k] - off[k]) - (d[k + "_fd"] - off[k + "_fd"]))
    tol = {k: (5e-4 if k.endswith("_fz") and not k.startswith("change") else 5e-5 if k.endswith("fz") else 2e-5)
           for k in resid}  # fmt: skip
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
    assert abs(on["fz"] - off["fz"]) > 0.01 and abs(field["fz"] - on["fz"]) > 0.01  # the terms are resolved


def test_symmetric_slab_is_unchanged_and_symmetry_route_agrees(record_residuals) -> None:
    """A layer of H2 molecules standing along z, centred on a mesh plane: with the correction the energy, forces and
    stress are those without it to rounding (measured 9e-13 eV, 1.3e-8 eV/Ang, 7e-11 eV/Ang^3; the dipole is
    -1.8e-6 e Bohr, the origin dependence of the mesh charge of 1e-6 e). The water layer with use_symmetry=True
    (4 operations) gives the energy and forces of the run without symmetry (measured 0 and 2e-12; stress 1.6e-6
    eV/Ang^3 from the symmetrisation of the off-diagonal noise), and moving it by half a cell along z moves the cut with
    it (energy unchanged, measured 0). Tolerances 1e-8 eV, 1e-6 eV/Ang, 1e-5 eV/Ang^3."""

    def h2(corr: bool):  # type: ignore[no-untyped-def]
        st = make_structure(np.diag([3.0, 3.0, 12.0]), ["H", "H"], [[1.5, 1.5, 6.0 - 0.37], [1.5, 1.5, 6.0 + 0.37]])
        return Calculation.from_structure(
            st, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ", mesh_cutoff_ry=100.0, mesh_shape=(16, 16, 64),
            k_grid=(2, 2, 1), slab_dipole_correction=corr,
        ).run()

    a, b = h2(False), h2(True)
    lz = 12.0
    plain = _calc(_layer(lz), lz, slab_dipole_correction=True).run()
    sym = _calc(_layer(lz), lz, slab_dipole_correction=True, use_symmetry=True).run()
    pos = np.asarray(_layer(lz).positions) * BOHR_TO_ANGSTROM + [0.0, 0.0, 6.0]
    moved = _calc(make_structure(np.diag([A_LAYER, A_LAYER, lz]), ["O", "H", "H"], pos), lz,
                  slab_dipole_correction=True).run()  # fmt: skip
    assert sym.observables.active_symmetry_ops > 1
    resid = {
        "symmetric_energy_ev": abs(b.energy_ev - a.energy_ev),
        "symmetric_force": float(np.max(np.abs(b.forces_ev_ang - a.forces_ev_ang))),
        "symmetric_stress": float(np.max(np.abs(b.stress_ev_ang3 - a.stress_ev_ang3))),
        "symmetry_energy_ev": abs(sym.energy_ev - plain.energy_ev),
        "symmetry_force": float(np.max(np.abs(sym.forces_ev_ang - plain.forces_ev_ang))),
        "symmetry_stress": float(np.max(np.abs(sym.stress_ev_ang3 - plain.stress_ev_ang3))),
        "moved_energy_ev": abs(moved.energy_ev - plain.energy_ev),
    }
    tol = {k: 1e-8 if k.endswith("_ev") else 1e-6 if k.endswith("force") else 1e-5 for k in resid}
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
    assert moved.electrostatics.vacuum.cuts[2] != plain.electrostatics.vacuum.cuts[2]


def test_inputs_the_correction_cannot_honour_are_errors() -> None:
    """The correction and the field need exactly one vacuum direction, normal to the other two lattice vectors, and a
    neutral cell; the field must point along the normal. Each case raises ``InputError`` before the SCF."""
    lz = 12.0
    molecule = make_structure(np.eye(3) * 9.0, ["O", "H", "H"], [[4.5, 4.5, 4.5], [5.257, 5.086, 4.5], [3.743, 5.086, 4.5]])
    with pytest.raises(InputError, match="vacuum along exactly one lattice vector"):
        Calculation.from_structure(molecule, pseudo_dir=PSEUDOS, basis="SZ", mesh_cutoff_ry=60.0,
                                   slab_dipole_correction=True).check()  # fmt: skip
    tilted = make_structure(np.array([[A_LAYER, 0.0, 0.0], [0.0, A_LAYER, 0.0], [0.5, 0.0, lz]]), ["O", "H", "H"],
                            np.asarray(_layer(lz).positions) * BOHR_TO_ANGSTROM)  # fmt: skip
    with pytest.raises(InputError, match="must be orthogonal"):
        _calc(tilted, lz, slab_dipole_correction=True).check()
    with pytest.raises(InputError, match="net charge"):
        _calc(_layer(lz), lz, slab_dipole_correction=True, net_charge=1.0).check()
    with pytest.raises(InputError, match="in the plane of the slab"):
        _calc(_layer(lz), lz, external_field_v_ang=(0.1, 0.0, 0.5)).check()
    with pytest.raises(InputError, match="use_symmetry"):
        _calc(_layer(lz), lz, external_field_v_ang=(0.0, 0.0, 0.5), use_symmetry=True).check()


def test_fdf_keywords_follow_siesta(tmp_path: Path) -> None:
    """``Slab.DipoleCorrection`` (T, charge, F, none; old name ``SlabDipoleCorrection``) and
    ``%block ExternalElectricField`` (one line ``Ex Ey Ez unit``) as in SIESTA 5: the correction is on by default when
    a field is given. ``vacuum`` mode and the origin block are listed as not implemented. The options block of the
    report shows both settings."""
    from jax_siesta.app import UnsupportedFeatureError, report
    from jax_siesta.io.fdf import parse_fdf

    def cfg(extra: str):  # type: ignore[no-untyped-def]
        path = tmp_path / "in.fdf"
        path.write_text(LAYER_FDF + extra)
        return parse_fdf(path)["config"]

    assert not cfg("").slab_dipole_correction and cfg("").external_field_v_ang is None
    for text, value in (("T", True), ("charge", True), ("F", False), ("none", False), (".true.", True)):
        assert cfg(f"Slab.DipoleCorrection {text}\n").slab_dipole_correction is value
    assert cfg("SlabDipoleCorrection T\n").slab_dipole_correction
    field = "%block ExternalElectricField\n 0.0 0.0 {v} {u}\n%endblock ExternalElectricField\n"
    c = cfg(field.format(v=0.5, u="V/Ang"))
    assert c.slab_dipole_correction and c.external_field_v_ang == pytest.approx((0.0, 0.0, 0.5))
    c = cfg(field.format(v=1.0, u="Ry/Bohr/e") + "Slab.DipoleCorrection F\n")
    assert not c.slab_dipole_correction
    assert c.external_field_v_ang[2] == pytest.approx(0.5 * HARTREE_TO_EV / BOHR_TO_ANGSTROM, rel=1e-12)
    assert cfg(field.format(v=0.05, u="V/nm")).external_field_v_ang[2] == pytest.approx(0.005)
    with pytest.raises(InputError, match="unknown field unit"):
        cfg(field.format(v=1.0, u="kV/furlong"))
    with pytest.raises(InputError, match="one line"):
        cfg("%block ExternalElectricField\n 0 0 1 V/Ang\n 0 0 2 V/Ang\n%endblock ExternalElectricField\n")
    with pytest.raises(InputError, match="expected T, F, charge"):
        cfg("Slab.DipoleCorrection maybe\n")
    with pytest.raises(UnsupportedFeatureError, match="vacuum") as err:
        cfg("Slab.DipoleCorrection vacuum\n%block Slab.DipoleCorrection.Vacuum\n direction 0 0 1\n"
            "%endblock Slab.DipoleCorrection.Vacuum\n")  # fmt: skip
    assert set(err.value.labels) == {"Slab.DipoleCorrection", "Slab.DipoleCorrection.Vacuum"}
    path = tmp_path / "in.fdf"
    path.write_text(LAYER_FDF + "Slab.DipoleCorrection T\n")
    calc = Calculation.from_fdf(path, pseudo_dir=PSEUDOS)
    opts = "\n".join(report.options_lines(calc.settings_in_effect()))
    assert "dipole correction on, external field - *" in opts
    assert calc.settings_in_effect()["slab_dipole_correction"]["source"] == "input"


@pytest.mark.frozen_reference("water_layer_dipole_correction")
def test_dipole_correction_against_siesta(tmp_path: Path, record_residuals) -> None:
    """The 12 Ang water layer (SZ, LDA, 100 Ry, k 2 x 2 x 1) in SIESTA 5.4.2 with ``Slab.DipoleCorrection F`` and
    ``T``, and in jsiesta with SIESTA's basis (``User.Basis T``) on SIESTA's 24 x 24 x 80 mesh.

    Measured by hand: DUext 0.098133 eV in both; dipole -0.776129 (SIESTA) and -0.776130 (jsiesta) e Bohr with the
    correction, -0.808109 and -0.808110 without; field of the correction 0.477871 eV/Ang/e in both; change of the
    total energy by the correction 0.102196 eV in both (the totals differ by 2.8 meV, the same with and without the
    correction: the neutral-atom tables, decision D-025); change of the forces 0.022195 eV/Ang on O. Residuals of the
    test: DUext 1.7e-7 eV, dipole 1.2e-6 and 5.1e-7 e Bohr, energy change 5.0e-7 eV, force change 4.5e-6 eV/Ang.
    Tolerances: 1e-5 eV for DUext, 1e-4 e Bohr for the dipole, 1e-4 eV for the energy change,
    1e-3 eV/Ang for the change of the forces.
    """
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    num = r"\s+([-+0-9.eE]+)"
    got: dict[str, dict[str, object]] = {}
    for flag in ("F", "T"):
        d = tmp_path / flag
        d.mkdir()
        fdf = LAYER_FDF + f"Slab.DipoleCorrection {flag}\n"
        (d / "layer.fdf").write_text(fdf)
        for el in ("O", "H"):
            (d / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
        out = run_siesta_directory(
            d, "layer.fdf", timeout=900, reference=f"water_layer_dipole_correction/{flag}"
        ).read_text()
        forces = re.findall(r"siesta: Atomic forces \(eV/Ang\):\n((?:siesta:\s+\d+.*\n)+)", out)[-1]
        f_s = np.array([[float(x) for x in line.split()[2:5]] for line in forces.strip().splitlines()])
        js_dir = d / "js"
        js_dir.mkdir()
        (js_dir / "layer.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [24 24 80]\n")
        for name in ("O.psml", "H.psml", "O.ion.xml", "H.ion.xml"):
            (js_dir / name).write_bytes((d / name).read_bytes())
        res = Calculation.from_fdf(js_dir / "layer.fdf").run()
        got[flag] = {
            "e_s": float(re.findall(r"siesta:\s+Total =" + num, out)[-1]),
            "duext_s": float(re.findall(r"siesta: DUext\s+=" + num, out)[-1]),
            "p_s": float(re.findall(r"siesta: Electric dipole \(a\.u\.\)\s+=" + num * 3, out)[-1][2]),
            "f_s": f_s, "e_js": res.energy_ev, "duext_js": res.energies_ev.get("dipole_correction", 0.0),
            "p_js": float(res.dipole_e_ang[2]) / BOHR_TO_ANGSTROM, "f_js": res.forces_ev_ang,
        }
    s, j = got["T"], got["F"]
    resid = {
        "duext_ev": abs(float(s["duext_js"]) - float(s["duext_s"])),  # type: ignore[arg-type]
        "dipole_on_e_bohr": abs(float(s["p_js"]) - float(s["p_s"])),  # type: ignore[arg-type]
        "dipole_off_e_bohr": abs(float(j["p_js"]) - float(j["p_s"])),  # type: ignore[arg-type]
        "energy_change_ev": abs((float(s["e_js"]) - float(j["e_js"])) - (float(s["e_s"]) - float(j["e_s"]))),  # type: ignore[arg-type]
        "force_change_ev_ang": float(np.max(np.abs((s["f_js"] - j["f_js"]) - (s["f_s"] - j["f_s"])))),  # type: ignore[operator]
    }
    tol = {"duext_ev": 1e-5, "dipole_on_e_bohr": 1e-4, "dipole_off_e_bohr": 1e-4, "energy_change_ev": 1e-4,
           "force_change_ev_ang": 1e-3}  # fmt: skip
    record_residuals(resid, tol)
    assert all(resid[k] < tol[k] for k in tol), resid
    assert float(j["duext_s"]) == 0.0 and float(s["duext_s"]) > 0.05  # type: ignore[arg-type]
