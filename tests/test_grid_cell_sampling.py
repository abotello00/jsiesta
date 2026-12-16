"""Grid-cell sampling (SIESTA's ``Grid.CellSampling``) against the egg-box effect.

Mesh integrals change when all atoms move rigidly by a fraction of a mesh cell. Grid-cell sampling averages the mesh
terms over such rigid displacements (``SCFConfig.grid_cell_sampling``, in units of the mesh cell vectors). jsiesta
averages them inside the SCF by default (``grid_cell_sampling_scf``), so the forces and stress stay derivatives of
the reported energy; SIESTA's way (``grdsam``: averages at the density matrix of the undisplaced mesh) is the option
``grid_cell_sampling_scf=False``.

The parser tests need no SCF. The physics tests use an O atom (8 Ang box, DZP, PBE, 150 Ry: the egg-box force on a
lone atom is the whole force), H2O (100 Ry) and bulk Si (2x2x2 k-points): the egg-box amplitude must drop, the
forces and stress must remain derivatives of the energy (central differences), a displacement by a whole mesh cell
must change nothing, and the empty sampling must be the default calculation. The comparison with SIESTA 5.4.2 (same
basis tables, same mesh, SIESTA's mode) replays a frozen reference.
"""

from __future__ import annotations

from pathlib import Path
import re

import jax
import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import BOHR_TO_ANGSTROM, SCFConfig
from jax_siesta.grid.mesh import (
    check_grid_cell_sampling,
    choose_mesh_dimensions,
    grid_cell_displacements,
    grid_cell_sampling_list,
)
from jax_siesta.io import parse_fdf
from device_equality import assert_bitwise_on_cpu

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"
CENTRE = ((0.5, 0.5, 0.5),)


# ---------------------------------------------------------------------------------------------------- set-up, parser


def test_list_form_and_displacements_follow_siesta() -> None:
    """``[n1 n2 n3]`` gives SIESTA's points (x fastest, origin left out, [1 1 1] -> the cell centre); a point is a
    fraction of the mesh cell vectors a_i / N_i."""
    pts = grid_cell_sampling_list((2, 2, 2))
    assert pts == ((0.5, 0, 0), (0, 0.5, 0), (0.5, 0.5, 0), (0, 0, 0.5), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert grid_cell_sampling_list((1, 1, 1)) == CENTRE == grid_cell_sampling_list((0, 0, 0))
    assert len(grid_cell_sampling_list((3, 1, 2))) == 5
    cell = np.array([[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]])  # columns: fcc vectors, Bohr
    mesh = (10, 20, 25)
    d = grid_cell_displacements(cell, mesh, ((1.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
    assert d.shape == (3, 3) and np.all(d[0] == 0.0)
    np.testing.assert_allclose(d[1], cell[:, 0] / 10, rtol=0, atol=1e-15)
    np.testing.assert_allclose(d[2], 0.5 * (cell[:, 0] / 10 + cell[:, 1] / 20 + cell[:, 2] / 25), rtol=0, atol=1e-15)


_CELL = "LatticeConstant 5.0 Ang\n%block LatticeVectors\n 1 0 0\n 0 1 0\n 0 0 1\n%endblock LatticeVectors\n"
_H2 = (
    "SystemLabel h2\n" + _CELL + "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\n"
    "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n 2.0 2.5 2.5 1\n 2.75 2.5 2.5 1\n"
    "%endblock AtomicCoordinatesAndAtomicSpecies\nPAO.BasisSize SZ\nXC.Functional GGA\nXC.Authors PBE\n"
    "MeshCutoff 80 Ry\n"
)


def _parse(tmp_path: Path, extra: str) -> dict:  # type: ignore[type-arg]
    path = tmp_path / "in.fdf"
    path.write_text(_H2 + extra)
    return parse_fdf(path)


def test_fdf_block_list_and_mode(tmp_path: Path) -> None:
    assert _parse(tmp_path, "")["config"].grid_cell_sampling == ()
    block = "%block Grid.CellSampling\n 0.5 0.5 0.0\n 0.5 0.0 0.5\n 0.0 0.5 0.5\n%endblock Grid.CellSampling\n"
    parsed = _parse(tmp_path, block)
    cfg = parsed["config"]
    assert cfg.grid_cell_sampling == ((0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
    assert cfg.grid_cell_sampling_scf is True  # jsiesta's default: averaged in the SCF
    assert "grid_cell_sampling" in parsed["given"] and not parsed["unused"]
    # SIESTA's spelling without the dot, the list form, and SIESTA's mode
    cfg = _parse(tmp_path, "GridCellSampling [2 2 1]\nJSiesta.Grid.CellSampling.SCF F\n")["config"]
    assert cfg.grid_cell_sampling == grid_cell_sampling_list((2, 2, 1)) and cfg.grid_cell_sampling_scf is False
    assert _parse(tmp_path, "%block GridCellSampling\n%endblock GridCellSampling\n")["config"].grid_cell_sampling == ()
    with pytest.raises(js.InputError, match=r"block Grid.CellSampling, line 2 .*expected `f1 f2 f3"):
        _parse(tmp_path, "%block Grid.CellSampling\n 0.5 0.5 0.5\n 0.5 0.5\n%endblock Grid.CellSampling\n")
    with pytest.raises(js.InputError, match="three integers"):
        _parse(tmp_path, "Grid.CellSampling [2 2]\n")


def test_unsupported_combinations_raise(tmp_path: Path) -> None:
    """Combinations that would give wrong or untested numbers stop with a message, from the file and from Python."""
    block = "%block Grid.CellSampling\n 0.5 0.5 0.5\n%endblock Grid.CellSampling\n"
    for extra, pattern in (
        ("JSiesta.UseSymmetry T\n", "use_symmetry"),
        ("Spin non-collinear\n", "nspin 1 and 2"),
        ("Slab.DipoleCorrection T\n", "slab dipole correction"),
        ("JSiesta.Mix.Kerker.q0sq 0.3 Ry\n", "Kerker"),
    ):
        with pytest.raises(js.InputError, match=pattern):
            _parse(tmp_path, block + extra)
    # Kerker with SIESTA's (post-SCF) mode is fine: the SCF is the usual one
    assert _parse(tmp_path, block + "JSiesta.Mix.Kerker.q0sq 0.3 Ry\nJSiesta.Grid.CellSampling.SCF F\n")["config"]
    with pytest.raises(ValueError, match="three finite numbers"):
        SCFConfig(grid_cell_sampling=((0.5, 0.5),))
    with pytest.raises(ValueError, match="hybrid"):
        check_grid_cell_sampling("HSE06")
    with pytest.raises(ValueError, match="meta-GGA"):
        check_grid_cell_sampling("SCAN")
    check_grid_cell_sampling("PBE")
    h2 = make_structure(np.eye(3) * 5.0, ["H", "H"], [[2.0, 2.5, 2.5], [2.75, 2.5, 2.5]])
    with pytest.raises(js.InputError, match="hybrid"):
        Calculation.from_structure(
            h2, PSEUDOS, basis="SZ", xc_functional="HSE06", grid_cell_sampling=CENTRE
        ).check()


# ---------------------------------------------------------------------------------------------------- physics


def _o_atom(offset_ang: np.ndarray) -> object:
    return make_structure(8.0 * np.eye(3), ["O"], [np.array([0.1, 0.2, 0.3]) + offset_ang])


@pytest.fixture(scope="module")
def o_calc() -> Calculation:
    calc = Calculation.from_structure(
        _o_atom(np.zeros(3)), PSEUDOS, basis="DZP", xc_functional="PBE", mesh_cutoff_ry=150.0,
        d_tol=1e-7, h_tol_ha=1e-8,
    )  # fmt: skip
    return calc.with_config(mesh_shape=tuple(int(n) for n in choose_mesh_dimensions(calc.structure.cell, 150.0)))


def test_egg_box_amplitude_is_reduced(o_calc: Calculation, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """O atom moved rigidly along the diagonal of one mesh cell (0.133 Ang per component, 4 positions): spread of
    the energy and of the force (the whole force of a lone atom is egg-box), without and with one sampling point.

    Measured (8 positions): energy 2.57 -> 0.085 meV, force 0.121 -> 0.004 eV/Ang peak to peak; with SIESTA's
    [2 2 2] (7 points) 0.001 meV and 6e-5 eV/Ang.
    """
    diag_ang = np.asarray(o_calc.structure.cell) @ (1.0 / np.asarray(o_calc.mesh_shape)) * BOHR_TO_ANGSTROM
    spreads = {}
    for name, calc in (("off", o_calc), ("sampled", o_calc.with_config(grid_cell_sampling=CENTRE))):
        e, f = [], []
        for t in (0.0, 0.25, 0.5, 0.75):
            res = calc.with_structure(_o_atom(t * diag_ang)).run()
            e.append(res.energies_ev["free"])
            f.append(res.forces_ev_ang[0])
            if name == "sampled":
                assert res.observables.grid_cell_samples == 2 and res.observables.grid_cell_sampling_mode == "scf"
        spreads[f"energy_{name}_mev"] = 1e3 * (max(e) - min(e))
        spreads[f"force_{name}_ev_ang"] = float(np.max(np.ptp(np.asarray(f), axis=0)))
    ratio_e = spreads["energy_off_mev"] / spreads["energy_sampled_mev"]
    ratio_f = spreads["force_off_ev_ang"] / spreads["force_sampled_ev_ang"]
    record_residuals({**spreads, "energy_ratio": ratio_e, "force_ratio": ratio_f})
    print("EGGBOX", spreads, ratio_e, ratio_f)
    assert spreads["force_off_ev_ang"] > 0.05  # the effect is there to be reduced
    assert ratio_e > 10.0 and ratio_f > 8.0


def test_off_is_the_default_and_a_whole_mesh_cell_changes_nothing(o_calc: Calculation, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """No sampling: mode "off", same numbers whatever the mode flag. A displacement by a whole mesh cell vector maps
    the mesh onto itself, so sampling with it must give the unsampled energy and force (rounding only)."""
    base = o_calc.run()
    assert base.observables.grid_cell_sampling_mode == "off" and base.observables.grid_cell_samples == 1
    assert base.observables.grid_cell_force_spread_ha_per_bohr is None
    flag = o_calc.with_config(grid_cell_sampling_scf=False).run()
    # Bitwise on the CPU. On the GPU (CUDA mesh kernels sum with atomics) the energy terms of two runs differed by up
    # to 5.8e-12 eV (xc; free energy 1.1e-12 eV) in three A100 runs (reports/perf/job30625541): 1e-9 eV is a margin
    # of ~170. Forces and stress were never reached there; the bounds are those of the CPU-GPU agreement table of
    # that report (max 2.7e-11 eV/Ang and 9.3e-12 eV/Ang^3 over its cases) times ~40 and ~10.
    assert_bitwise_on_cpu(flag.energies_ev, base.energies_ev, gpu_atol=1e-9, err_msg="energies_ev")
    assert_bitwise_on_cpu(flag.forces_ev_ang, base.forces_ev_ang, gpu_atol=1e-9, err_msg="forces_ev_ang")
    assert_bitwise_on_cpu(flag.stress_ev_ang3, base.stress_ev_ang3, gpu_atol=1e-10, err_msg="stress_ev_ang3")
    whole = o_calc.with_config(grid_cell_sampling=((1.0, 0.0, 0.0), (0.0, 1.0, 1.0))).run()
    d_e = abs(whole.energies_ev["free"] - base.energies_ev["free"])
    d_f = float(np.max(np.abs(whole.forces_ev_ang - base.forces_ev_ang)))
    d_s = float(np.max(np.abs(whole.stress_ev_ang3 - base.stress_ev_ang3)))
    record_residuals({"energy_ev": d_e, "force_ev_ang": d_f, "stress_ev_ang3": d_s},
                     {"energy_ev": 1e-7, "force_ev_ang": 1e-6, "stress_ev_ang3": 1e-8})  # fmt: skip
    assert d_e < 1e-7 and d_f < 1e-6 and d_s < 1e-8
    assert whole.observables.grid_cell_force_spread_ha_per_bohr < 1e-7


def _h2o(dy_ang: float = 0.0) -> object:
    pos = np.array([[0.0, 0.0, 0.0], [0.757, 0.586 + dy_ang, 0.0], [-0.757, 0.586, 0.0]]) + np.array([0.1, 0.2, 0.3])
    return make_structure(8.0 * np.eye(3), ["O", "H", "H"], pos)


def _fd_force(calc: Calculation, make: object, h_ang: float) -> float:
    e = [calc.with_structure(make(s * h_ang)).run(compute_forces_stress=False).energies_ev["free"] for s in (1, -1)]  # type: ignore[operator]
    return -(e[0] - e[1]) / (2.0 * h_ang)


_TIGHT = {"d_tol": 1e-9, "h_tol_ha": 1e-9, "e_tol_ha": 1e-10, "max_scf_iterations": 200}


def test_sampled_forces_are_derivatives_of_the_sampled_energy(record_residuals) -> None:  # type: ignore[no-untyped-def]
    """H2O at 100 Ry, one sampling point, F_y of an H atom against a central difference (h = 1e-3 Ang).

    Measured: in the SCF 5.9e-6 eV/Ang (unsampled 5.6e-6); SIESTA's mode (after the SCF) 2.6e-3 eV/Ang, about
    the size of the egg-box force it removes, which is why it is not jsiesta's default.
    """
    calc = Calculation.from_structure(
        _h2o(), PSEUDOS, basis="DZP", xc_functional="PBE", mesh_cutoff_ry=100.0, split_norm_h=0.5,
        grid_cell_sampling=CENTRE, **_TIGHT,
    )  # fmt: skip
    calc = calc.with_config(mesh_shape=tuple(int(n) for n in choose_mesh_dimensions(calc.structure.cell, 100.0)))
    res = calc.run()
    f_y = float(res.forces_ev_ang[1, 1])
    fd = _fd_force(calc, _h2o, 1e-3)
    post = calc.with_config(grid_cell_sampling_scf=False).run()
    assert post.observables.grid_cell_sampling_mode == "post_scf"
    resid = {"force_vs_fd_ev_ang": abs(f_y - fd), "post_scf_minus_scf_ev_ang": abs(float(post.forces_ev_ang[1, 1]) - f_y)}
    record_residuals(resid, {"force_vs_fd_ev_ang": 5e-5})
    print("H2O", f_y, fd, resid)
    assert resid["force_vs_fd_ev_ang"] < 5e-5


def _o2(dx_ang: float = 0.0) -> object:
    pos = np.array([[0.1, 0.2, 0.3], [1.35 + dx_ang, 0.25, 0.3]])
    return make_structure(8.0 * np.eye(3), ["O", "O"], pos)


def test_spin_polarised_force_is_a_derivative(record_residuals) -> None:  # type: ignore[no-untyped-def]
    """nspin 2: O2 triplet (bond 1.25 Ang, slightly tilted), 100 Ry, one sampling point; F_x of the second atom
    against the Richardson extrapolation of central differences with h = 1e-3 and 5e-4 Ang.

    The stiff bond makes the step error of a single difference large: with sampling 7.2e-5 (h = 1e-3) and 2.3e-5
    eV/Ang (h = 5e-4), without 3.7e-5 and 1.3e-5; it falls as h^2, so it is truncation, not inconsistency.
    Extrapolated: 7.0e-6 eV/Ang.
    """
    calc = Calculation.from_structure(
        _o2(), PSEUDOS, basis="DZP", xc_functional="PBE", mesh_cutoff_ry=100.0, nspin=2, grid_cell_sampling=CENTRE,
        **_TIGHT,
    )  # fmt: skip
    calc = calc.with_config(mesh_shape=tuple(int(n) for n in choose_mesh_dimensions(calc.structure.cell, 100.0)))
    res = calc.run()
    assert abs(float(np.linalg.norm(res.spin_moment)) - 2.0) < 1e-3
    f_x = float(res.forces_ev_ang[1, 0])
    fd = (4.0 * _fd_force(calc, _o2, 5e-4) - _fd_force(calc, _o2, 1e-3)) / 3.0
    record_residuals({"force_vs_fd_ev_ang": abs(f_x - fd)}, {"force_vs_fd_ev_ang": 2e-5})
    print("O2 spin", f_x, fd)
    assert abs(f_x - fd) < 2e-5


def _si(strain: float = 0.0) -> object:
    a = 5.43
    m = np.diag([1.0 + strain, 1.0, 1.0])
    cell = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) @ m.T
    frac = np.array([[0.0, 0.0, 0.0], [0.26, 0.245, 0.25]])
    return make_structure(cell, ["Si", "Si"], frac, fractional=True)


def test_sampled_stress_is_the_strain_derivative_with_k_points(record_residuals) -> None:  # type: ignore[no-untyped-def]
    """Bulk Si (one atom displaced), 2x2x2 k-points, 100 Ry, one sampling point: sigma_xx against a central
    difference of the energy in strain (eps = 1e-4, same mesh; the displacements strain with the cell, as fixed
    fractions of the mesh cell). Measured: 1.7e-7 eV/Ang^3."""
    calc = Calculation.from_structure(
        _si(), PSEUDOS, basis="DZP", xc_functional="PBE", mesh_cutoff_ry=100.0, k_grid=(2, 2, 2),
        grid_cell_sampling=CENTRE, **_TIGHT,
    )  # fmt: skip
    calc = calc.with_config(mesh_shape=tuple(int(n) for n in choose_mesh_dimensions(calc.structure.cell, 100.0)))
    res = calc.run()
    eps = 1e-4
    vol = abs(np.linalg.det(np.asarray(_si().cell))) * BOHR_TO_ANGSTROM**3
    e = [calc.with_structure(_si(s * eps)).run(compute_forces_stress=False).energies_ev["free"] for s in (1, -1)]
    fd = (e[0] - e[1]) / (2.0 * eps * vol)
    sigma = float(res.stress_ev_ang3[0, 0])
    # the sum of the forces is what is left of the egg-box effect (recorded, not asserted: 8.1e-4 eV/Ang measured)
    net = float(np.max(np.abs(np.sum(res.forces_ev_ang, axis=0))))
    record_residuals({"stress_vs_fd_ev_ang3": abs(sigma - fd), "net_force_ev_ang": net}, {"stress_vs_fd_ev_ang3": 5e-6})
    print("Si stress", sigma, fd, net)
    assert abs(sigma - fd) < 5e-6


def test_report_says_what_was_averaged(o_calc: Calculation) -> None:
    lines: list[str] = []
    o_calc.with_config(grid_cell_sampling=CENTRE, grid_cell_sampling_scf=False).run(log=lines.append)
    text = "\n".join(lines)
    assert re.search(r"grid-cell sampling\s+1 displacement\(s\) \+ origin, averaged after the SCF", text)
    assert "NOT derivatives of the energy" in text and "max |sampled mesh force - average|" in text
    lines.clear()
    o_calc.with_config(grid_cell_sampling=CENTRE).run(log=lines.append)
    assert "in every SCF iteration; forces and stress are derivatives of this energy" in "\n".join(lines)



# ---------------------------------------------------------------------------------------------------- SIESTA


_H2O_FDF = """SystemLabel h2o_gcs
NumberOfSpecies 2
%block ChemicalSpeciesLabel
  1 8 O
  2 1 H
%endblock ChemicalSpeciesLabel
LatticeConstant 8.0 Ang
%block LatticeVectors
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
%endblock LatticeVectors
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies
  0.100  0.200  0.300 1
  0.857  0.786  0.300 2
 -0.657  0.786  0.330 2
%endblock AtomicCoordinatesAndAtomicSpecies
XC.Functional GGA
XC.Authors PBE
PAO.BasisSize DZP
PAO.SplitNormH 0.5
MeshCutoff 100 Ry
SCF.DM.Tolerance 1e-6
SCF.H.Tolerance 1e-5 eV
MaxSCFIterations 200
"""
_GCS_BLOCK = "%block Grid.CellSampling\n 0.5 0.5 0.5\n%endblock Grid.CellSampling\n"


@pytest.mark.frozen_reference("h2o_grid_cell_sampling")
def test_post_scf_sampling_changes_energy_and_forces_as_siesta(tmp_path: Path, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """H2O (PBE, DZP, 8 Ang box, 100 Ry, SIESTA's 50^3 mesh) without and with one sampling point, in SIESTA 5.4.2
    (``grdsam``) and in jsiesta with SIESTA's basis tables and SIESTA's mode (``JSiesta.Grid.CellSampling.SCF F``).

    The absolute forces of the two codes differ by up to 0.063 eV/Ang here (the neutral-atom table of H2O, see the
    forces entry of the features page), so the test compares what sampling changes. Measured: the change of the
    forces (up to 0.067 eV/Ang) agrees to 1.7e-4 eV/Ang and the change of the total energy (-1.112 meV) to 2e-8 eV.
    jsiesta's default (averaged in the SCF) changes the forces by up to 6e-3 eV/Ang differently: the price of
    forces that are derivatives of the energy.
    """
    from jax_siesta.testing.frozen_refs import parse_siesta_text
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    got: dict[str, tuple[np.ndarray, float, np.ndarray, float]] = {}
    for name, extra in (("off", ""), ("gcs", _GCS_BLOCK)):
        sdir = tmp_path / name
        sdir.mkdir()
        fdf = _H2O_FDF + extra
        (sdir / "h2o.fdf").write_text(fdf)
        for el in ("O", "H"):
            (sdir / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
        out = run_siesta_directory(sdir, "h2o.fdf", timeout=900, reference=f"h2o_grid_cell_sampling/{name}")
        ref = parse_siesta_text(out.read_text())
        assert ref["mesh"] == [50, 50, 50]
        jdir = tmp_path / f"js_{name}"
        jdir.mkdir()
        (jdir / "h2o.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [50 50 50]\nJSiesta.Grid.CellSampling.SCF F\n")
        for f in ("O.psml", "H.psml", "O.ion.xml", "H.ion.xml"):
            (jdir / f).write_bytes((sdir / f).read_bytes())
        res = Calculation.from_fdf(jdir / "h2o.fdf").run()
        assert res.observables.grid_cell_sampling_mode == ("post_scf" if name == "gcs" else "off")
        got[name] = (res.forces_ev_ang, res.energies_ev["total"], np.asarray(ref["forces"]),
                     float(ref["energies"]["final.Total"]))  # fmt: skip
    (fj0, ej0, fs0, es0), (fj1, ej1, fs1, es1) = got["off"], got["gcs"]
    d_force = float(np.max(np.abs((fj1 - fj0) - (fs1 - fs0))))
    d_energy = abs((ej1 - ej0) - (es1 - es0))
    change = float(np.max(np.abs(fs1 - fs0)))
    record_residuals({"force_change_ev_ang": d_force, "energy_change_ev": d_energy, "siesta_force_change_ev_ang": change},
                     {"force_change_ev_ang": 1e-3, "energy_change_ev": 2e-5})  # fmt: skip
    print("SIESTA", d_force, d_energy, change, ej1 - ej0, es1 - es0)
    assert change > 0.03  # sampling does something measurable here
    assert d_force < 1e-3 and d_energy < 2e-5
