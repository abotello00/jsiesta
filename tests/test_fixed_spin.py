"""Fixed spin moment (``SCFConfig.fixed_spin_moment``, SIESTA's ``Spin.Fix`` / ``Spin.Total``).

With the moment m = N_up - N_down fixed, each collinear channel has its own Fermi level. Tested: the two-level search
gives exactly (N + m)/2 and (N - m)/2 electrons with every occupation function; fixing m at the moment of an
unconstrained run reproduces that run (and then mu_up = mu_down); F(m) is smallest at the unconstrained moment and
dF/dm = (mu_up - mu_down)/2; forcing a moment on a non-magnetic metal raises the energy; forces and stress at fixed
m are derivatives of F; symmetry and the chunked k loop give the same answer; input checks and both generations of
SIESTA's keywords.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_siesta as js
import jax_siesta.scf.driver as drv
import jax_siesta.scf.eigensolver as es
from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.io import parse_fdf
from jax_siesta.io.fdf import load_case_json
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent
PSEUDOS = ROOT.parent / "examples" / "pseudos"
EV_PER_K = 8.617333262e-5


A_MAGNETIC = 2.85  # Ang: sc H, F(m) has its minimum at m = 0.960 (and a maximum at m = 0)
A_NON_MAGNETIC = 2.6  # Ang: F(m) increases from m = 0


def _sc_h(a_ang: float, fixed: float | None = None, **settings):  # type: ignore[no-untyped-def]
    """Simple cubic H, one SZ orbital, LDA, k 12^3, smearing 0.2 eV, nspin 2."""
    structure = make_structure(np.eye(3) * a_ang, ["H"], [[0.0, 0.0, 0.0]])
    opts = {"k_grid": (12, 12, 12), "electronic_temperature_k": 0.2 / EV_PER_K, "d_tol": 1e-9, "h_tol_ha": 1e-9,
            "max_scf_iterations": 300} | settings  # fmt: skip
    return Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="LDA_PZ",
                                      mesh_cutoff_ry=80.0, nspin=2, fixed_spin_moment=fixed, **opts)  # fmt: skip


@pytest.fixture(scope="module")
def free_run():  # type: ignore[no-untyped-def]
    """Unconstrained sc H at a = 2.85 Ang, started from the density matrix of a run at fixed m = 0.93: a partly
    polarised metal, measured m = 0.9600 Bohr magnetons.

    (From the default seed of 1 Bohr magneton the unconstrained SCF of this system ends at m = 0, the non-magnetic
    stationary point, which the fixed-moment scan shows to be a maximum of F(m): -12.8490 eV at m = 0 against
    -12.9337 eV at m = 0.96. The fixed-moment run gives a start in the basin of the minimum.)
    """
    seed = _sc_h(A_MAGNETIC, 0.93).run(compute_forces_stress=False)
    res = _sc_h(A_MAGNETIC).run(compute_forces_stress=False, initial_dm=seed.scf_state.dm_out)
    assert res.converged and seed.free_energy_ev > res.free_energy_ev
    return res


# ---------------------------------------------------------------------------------------------------------------------
# the two-level search
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "order"), [("fd", 0), ("mp", 0), ("mp", 1), ("cold", 0)])
def test_two_fermi_levels_give_the_channel_counts(kind: str, order: int, record_residuals) -> None:
    """Bulk Si at Gamma with nspin 2, m = 0.7, sigma = 0.02 Ha: sum(w f) of each channel is (N +- m)/2 to 1e-10,
    mu_up > mu_down, ``fermi_ha`` is their mean, and the count error returned is the larger channel residual.
    Measured channel residuals up to 1.3e-14 electrons (MP1)."""
    case = load_case_json(ROOT / "manifests" / "cases" / "si_bulk" / "case.json")
    structure = case["structure"]
    config = replace(case["config"], mesh_cutoff_ry=60.0, xc_functional="LDA", nspin=2)
    loader = PSMLBasisLoader()
    basis = loader.build_basis(structure, {"Si": loader.load_species("Si", str(ROOT / "fixtures" / "psml" / "Si.psml"))})
    pattern = build_sparse_pattern(structure, basis)
    tc = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    kmesh = drv.build_monkhorst_pack_mesh((1, 1, 1))
    h = drv.build_h0_sparse(tc, 2)
    n_el, m = float(basis.total_valence_electrons), 0.7
    st = es.GeneralizedEigenSolver().eigen_states(h, tc.overlap, pattern, kmesh, n_el, 0.02, 2, occupation=(kind, order),
                                                  spin_moment=m)  # fmt: skip
    per_channel = np.asarray(st.w_occ).sum(axis=(0, 2, 3))
    err = np.abs(per_channel - np.array([(n_el + m) / 2, (n_el - m) / 2]))
    mu = np.asarray(st.fermi_spin_ha)
    record_residuals({"channel_count": float(err.max())}, {"channel_count": 1e-10})
    assert err.max() < 1e-10 and mu[0] > mu[1] and float(st.fermi_ha) == pytest.approx(mu.mean(), abs=1e-15)
    assert abs(float(st.count_error)) == pytest.approx(err.max(), abs=1e-13)
    dm, _ = es.GeneralizedEigenSolver().density_from_states(st, pattern, kmesh, 2, signed=(kind, order) == ("mp", 1))
    moment = float(jnp.sum((dm[0] - dm[1]) * tc.overlap))
    assert abs(moment - m) < 1e-10


# ---------------------------------------------------------------------------------------------------------------------
# self-consistent runs
# ---------------------------------------------------------------------------------------------------------------------


def test_fixing_the_free_moment_reproduces_the_free_run(free_run, record_residuals) -> None:
    """Fixed m = the moment of the unconstrained run: same free energy and density matrix; mu_up = mu_down = the
    unconstrained Fermi level. Measured: |dF| = 1.8e-15 eV, |mu_up - mu_down| = 1.0e-9 eV, max |dD| = 1.4e-11.
    Tolerances 1e-7 eV, 1e-6 eV and 1e-6."""
    m = float(free_run.spin_moment[2])
    assert 0.9 < m < 0.99  # partly polarised: both channels metallic
    fixed = _sc_h(A_MAGNETIC, m).run(compute_forces_stress=False)
    levels = fixed.fermi_levels_ev
    assert levels is not None and free_run.fermi_levels_ev is None
    d_f = abs(fixed.free_energy_ev - free_run.free_energy_ev)
    d_mu = abs(levels[0] - levels[1])
    d_dm = float(np.max(np.abs(np.asarray(fixed.scf_state.dm_out) - np.asarray(free_run.scf_state.dm_out))))
    record_residuals({"dF_ev": d_f, "mu_split_ev": d_mu, "dm": d_dm}, {"dF_ev": 1e-7, "mu_split_ev": 1e-6})
    assert d_f < 1e-7 and d_mu < 1e-6 and d_dm < 1e-6, (d_f, d_mu, d_dm)
    assert abs(fixed.fermi_level_ev - free_run.fermi_level_ev) < 1e-6
    assert abs(float(fixed.spin_moment[2]) - m) < 1e-8
    out = fixed.to_dict()
    json.dumps(out)
    assert out["fixed_spin_moment"] == pytest.approx(m) and out["fermi_levels_spin"] == pytest.approx(list(levels))
    assert fixed.info["settings"]["fixed_spin_moment"]["value"] == pytest.approx(m)


def test_free_energy_is_smallest_at_the_free_moment_and_its_slope_is_half_the_level_splitting(free_run, record_residuals) -> None:
    """F(m) at m0 - 0.1, m0 - 0.04, m0, m0 + 0.03 (m0 the free moment): the minimum is at m0. Convention: m = N_up - N_down
    (Bohr magnetons), then dF/dm = (mu_up - mu_down)/2 (the up channel gains dm/2 electrons at mu_up, the down
    channel loses dm/2 at mu_down); mu_up - mu_down = 2B is the field that would hold m without the constraint.

    Central difference at m = 0.5 with h = 0.02: measured dF/dm = -0.1224 eV per Bohr magneton, and
    (mu_up - mu_down)/2 at m = 0.5 agrees to 3.7e-5 eV. Tolerance 2e-4 eV.
    """
    m0 = float(free_run.spin_moment[2])
    f0 = free_run.free_energy_ev
    for dm in (-0.1, -0.04, 0.03):
        assert _sc_h(A_MAGNETIC, m0 + dm).run(compute_forces_stress=False).free_energy_ev > f0 + 1e-5
    m, h = 0.5, 0.02
    mid = _sc_h(A_MAGNETIC, m).run(compute_forces_stress=False)
    f_p = _sc_h(A_MAGNETIC, m + h).run(compute_forces_stress=False).free_energy_ev
    f_m = _sc_h(A_MAGNETIC, m - h).run(compute_forces_stress=False).free_energy_ev
    slope_fd = (f_p - f_m) / (2.0 * h)
    levels = mid.fermi_levels_ev
    assert levels is not None
    slope = 0.5 * (levels[0] - levels[1])
    record_residuals({"dFdm_ev": slope_fd, "dFdm_minus_half_split_ev": abs(slope_fd - slope)}, {"dFdm_minus_half_split_ev": 2e-4})
    assert slope_fd < -0.05 and abs(slope_fd - slope) < 2e-4, (slope_fd, slope)


def test_forcing_a_moment_on_a_non_magnetic_metal_raises_the_energy(record_residuals) -> None:
    """sc H at a = 2.6 Ang is not magnetic (free run: |m| < 1e-6); m = 0.2 raises F (measured 4.7e-3 eV), with
    mu_up > mu_down (the constraint pulls electrons into the up channel)."""
    free = _sc_h(A_NON_MAGNETIC).run(compute_forces_stress=False)
    assert abs(float(free.spin_moment[2])) < 1e-6
    forced = _sc_h(A_NON_MAGNETIC, 0.2).run(compute_forces_stress=False)
    rise = forced.free_energy_ev - free.free_energy_ev
    levels = forced.fermi_levels_ev
    assert levels is not None
    record_residuals({"rise_ev": rise})
    assert rise > 1e-3 and levels[0] > levels[1] and abs(float(forced.spin_moment[2]) - 0.2) < 1e-8


def test_forces_and_stress_at_fixed_moment_are_derivatives_of_the_free_energy(record_residuals) -> None:
    """Two H atoms (2.4 x 2.4 x 4.8 Ang, a metal), nspin 2, m fixed at 0.5, MP order 1 at 0.2 eV, k 4 x 4 x 2: force
    and sigma_zz against central differences of F (1e-3 Ang, strain 1e-3) at the same fixed mesh.
    Measured 1.5e-5 eV/Ang (force 0.38 eV/Ang) and 3.0e-6 eV/Ang^3. The force residual is that of the
    unconstrained nspin 2 run of the same cell (1.46e-5 at the same step) and falls with the step (1.6e-6 at
    5e-4 Ang, 4.0e-5 at 2e-3), so it is not caused by the constraint. Tolerances 3e-5 eV/Ang and 5e-5 eV/Ang^3."""
    cell, pos = np.diag([2.4, 2.4, 4.8]), np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 2.6]])
    base = Calculation.from_structure(
        make_structure(cell, ["H", "H"], pos), pseudo_dir=PSEUDOS, basis="SZ", k_grid=(4, 4, 2), xc_functional="LDA_PZ",
        mesh_cutoff_ry=80.0, electronic_temperature_k=0.2 / EV_PER_K, occupation_function="mp", nspin=2,
        fixed_spin_moment=0.5, d_tol=1e-10, h_tol_ha=1e-10, e_tol_ha=1e-12,
    )
    res = base.run()
    base = base.with_config(mesh_shape=tuple(int(n) for n in res.mesh_shape))
    assert res.converged and abs(float(res.spin_moment[2]) - 0.5) < 1e-8
    h = 1e-3
    dz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, h]])
    f_p = base.with_structure(make_structure(cell, ["H", "H"], pos + dz)).run(compute_forces_stress=False).free_energy_ev
    f_m = base.with_structure(make_structure(cell, ["H", "H"], pos - dz)).run(compute_forces_stress=False).free_energy_ev
    force_fd = -(f_p - f_m) / (2.0 * h)
    eps = 1e-3
    s_pm = []
    for sign in (1.0, -1.0):
        strain = np.diag([1.0, 1.0, 1.0 + sign * eps])
        s_pm.append(base.with_structure(make_structure(cell @ strain, ["H", "H"], pos @ strain))
                    .run(compute_forces_stress=False).free_energy_ev)  # fmt: skip
    stress_fd = (s_pm[0] - s_pm[1]) / (2.0 * eps) / float(np.linalg.det(cell))
    err_f = abs(float(res.forces_ev_ang[1, 2]) - force_fd)
    err_s = abs(float(res.stress_ev_ang3[2, 2]) - stress_fd)
    record_residuals({"force_fd_ev_ang": err_f, "stress_fd_ev_ang3": err_s}, {"force_fd_ev_ang": 3e-5, "stress_fd_ev_ang3": 5e-5})
    assert abs(force_fd) > 0.1 and err_f < 3e-5 and err_s < 5e-5, (err_f, err_s)


def test_symmetry_and_chunked_k_loop_give_the_same_fixed_moment_run(free_run, monkeypatch: pytest.MonkeyPatch, record_residuals) -> None:
    """m = 0.6 on sc H (2.85 Ang) with MP order 1: with symmetry (the cubic group; ferromagnetic seed, so no operation with
    time reversal), and with the k loop in chunks of 7 k-points (``JSIESTA_K_BATCH``), the free energy and the two
    Fermi levels equal the plain run. Measured differences 2.0e-14 and 8.9e-15 eV. Tolerance 1e-7 eV."""
    plain = _sc_h(A_MAGNETIC, 0.6, occupation_function="mp").run(compute_forces_stress=False)
    sym = _sc_h(A_MAGNETIC, 0.6, occupation_function="mp", use_symmetry=True).run(compute_forces_stress=False)
    monkeypatch.setenv(es.K_BATCH_ENV, "7")
    chunked = _sc_h(A_MAGNETIC, 0.6, occupation_function="mp").run(compute_forces_stress=False)
    assert sym.observables.active_symmetry_ops > 1
    diffs = {}
    for name, other in (("symmetry", sym), ("chunked", chunked)):
        assert other.fermi_levels_ev is not None and plain.fermi_levels_ev is not None
        diffs[name] = max(abs(other.free_energy_ev - plain.free_energy_ev),
                          *(abs(a - b) for a, b in zip(other.fermi_levels_ev, plain.fermi_levels_ev)))  # fmt: skip
    record_residuals(diffs, {"symmetry": 1e-7, "chunked": 1e-7})
    assert diffs["symmetry"] < 1e-7 and diffs["chunked"] < 1e-7, diffs
    assert abs(float(sym.spin_moment[2]) - 0.6) < 1e-8


def test_report_lines_name_both_fermi_levels(free_run) -> None:
    """The energy block of the text report gives Fermi_up, Fermi_dn and their difference; the options line the moment.
    ``Results.downfold`` refuses a fixed-moment run."""
    from jax_siesta.app import report

    fixed = _sc_h(A_MAGNETIC, 0.6).run(compute_forces_stress=False)
    lines = "\n".join(report.final_lines(fixed))
    assert "Fermi_up" in lines and "Fermi_dn" in lines and "2B" in lines and "E(sigma->0)" in lines
    opts = "\n".join(report.options_lines(fixed.info["settings"]))
    assert "fixed moment N_up - N_down = 0.6" in opts and "Fermi-Dirac (FD) *" in opts
    assert "Fermi_up" not in "\n".join(report.final_lines(free_run))
    with pytest.raises(js.InputError, match="Fermi-Dirac occupations at the common Fermi level"):
        fixed.downfold([0], bands=(0,))  # the down-folding rebuilds Fermi-Dirac occupations: refused


# ---------------------------------------------------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------------------------------------------------


def test_fixed_moment_needs_collinear_spin_and_a_possible_count() -> None:
    """InputError for nspin 1, 4 and 8, and for a moment larger than the electrons or orbitals allow."""
    structure = make_structure(np.eye(3) * 2.8, ["H"], [[0.0, 0.0, 0.0]], units="Bohr")
    for nspin in (1, 4, 8):
        with pytest.raises(js.InputError, match="nspin=2"):
            Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="SZ", nspin=nspin, fixed_spin_moment=1.0)
    with pytest.raises(ValueError, match="nspin=2"):
        SCFConfig(nspin=4, fixed_spin_moment=0.0)
    calc = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="SZ", nspin=2, fixed_spin_moment=1.0,
                                      mesh_cutoff_ry=60.0)  # fmt: skip
    with pytest.raises(js.InputError, match="nspin=2"):
        calc.with_config(nspin=1)
    with pytest.raises(ValueError, match="each channel must hold"):
        calc.with_config(fixed_spin_moment=1.5).run(compute_forces_stress=False)


_FDF = (
    "SystemLabel h\nLatticeConstant 1.0 Bohr\n%block LatticeVectors\n 2.8 0 0\n 0 2.8 0\n 0 0 2.8\n%endblock LatticeVectors\n"
    "%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\n"
    "%block AtomicCoordinatesAndAtomicSpecies\n 0 0 0 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
)


def _parse(tmp_path: Path, text: str):  # type: ignore[no-untyped-def]
    path = tmp_path / "in.fdf"
    path.write_text(_FDF + text)
    return parse_fdf(path)


@pytest.mark.parametrize(
    ("text", "moment"),
    [("Spin polarized\nSpin.Fix T\nSpin.Total 0.6\n", 0.6), ("SpinPolarized T\nFixSpin T\nTotalSpin 0.4\n", 0.4),
     ("Spin polarized\nFixSpin T\nSpin.Total 1.0\n", 1.0), ("Spin polarized\nSpin.Fix\n", 0.0),
     ("Spin polarized\nFixSpin T\nSpin.Fix F\nSpin.Total 2\n", "error"), ("Spin polarized\nSpin.Total 2\n", "error"),
     ("Spin polarized\nSpin.Fix F\n", None), ("Spin.Fix T\nSpin.Total 1\n", "error"),
     ("Spin non-collinear\nSpin.Fix T\n", "error")],
)  # fmt: skip
def test_fdf_fixed_spin_keywords_of_both_generations(tmp_path: Path, text: str, moment) -> None:  # type: ignore[no-untyped-def]
    """``Spin.Fix`` / ``Spin.Total`` and the older ``FixSpin`` / ``TotalSpin`` (the newer name wins, as in SIESTA's
    ``read_options``); ``Spin.Total`` defaults to 0 with ``Spin.Fix``; ``Spin.Total`` without ``Spin.Fix`` (ignored by
    SIESTA) and a fixed spin outside collinear spin are errors."""
    if moment == "error":
        with pytest.raises(js.InputError):
            _parse(tmp_path, text)
        return
    parsed = _parse(tmp_path, text)
    assert parsed["config"].fixed_spin_moment == moment
    if moment is not None:
        assert "fixed_spin_moment" in parsed["given"] and parsed["unused"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("OccupationFunction FD\n", ("fd", 1)), ("OccupationFunction MP\n", ("mp", 1)),
     ("OccupationFunction mp\nOccupationMPOrder 2\n", ("mp", 2)), ("OccupationFunction MP\nOccupationMPOrder 0\n", ("mp", 0)),
     ("OccupationFunction Cold\n", ("cold", 1)), ("OccupationFunction Gaussian\n", "error"),
     ("OccupationMPOrder 2\n", "error"), ("OccupationFunction Cold\nOccupationMPOrder 2\n", "error"),
     ("OccupationFunction MP\nOccupationMPOrder 11\n", "error")],
)  # fmt: skip
def test_fdf_occupation_keywords(tmp_path: Path, text: str, expected) -> None:  # type: ignore[no-untyped-def]
    """SIESTA's ``OccupationFunction`` (FD, MP, Cold; default FD) and ``OccupationMPOrder`` (default 1, only with MP)."""
    if expected == "error":
        with pytest.raises(js.InputError):
            _parse(tmp_path, text)
        return
    cfg = _parse(tmp_path, text)["config"]
    assert (cfg.occupation_function, cfg.mp_order) == expected


@pytest.mark.frozen_reference("h_sc_fixed_spin")
def test_fixed_spin_moment_against_siesta(tmp_path: Path, record_residuals) -> None:
    """sc H (2.85 Ang, SZ, LDA, k 12^3, MP order 1 at 0.2 eV), ``Spin polarized``, ``Spin.Fix T``, ``Spin.Total 0.6``
    in SIESTA 5.4.2 and in jsiesta with SIESTA's basis (``User.Basis T``) on the same 16^3 mesh.

    Measured: Total and FreeEng differ by 1.8e-5 eV, Fermi_up by 1.2e-5 eV and Fermi_dn by 1.8e-5 eV (the
    splitting Fermi_up - Fermi_dn = -0.392 eV agrees to 6e-6 eV). Tolerance 1e-4 eV.
    """
    import re

    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    fdf = (
        "SystemLabel h\n%block ChemicalSpeciesLabel\n  1 1 H\n%endblock ChemicalSpeciesLabel\nLatticeConstant 2.85 Ang\n"
        "%block LatticeVectors\n  1.0 0.0 0.0\n  0.0 1.0 0.0\n  0.0 0.0 1.0\n%endblock LatticeVectors\n"
        "AtomicCoordinatesFormat Fractional\n%block AtomicCoordinatesAndAtomicSpecies\n  0.0 0.0 0.0 1\n"
        "%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "PAO.BasisSize SZ\nXC.Functional LDA\nXC.Authors PZ\nMeshCutoff 80 Ry\nElectronicTemperature 0.2 eV\n"
        "OccupationFunction MP\nSpin polarized\nSpin.Fix T\nSpin.Total 0.6\n%block kgrid.MonkhorstPack\n 12 0 0 0.0\n"
        " 0 12 0 0.0\n 0 0 12 0.0\n%endblock kgrid.MonkhorstPack\nSCF.DM.Tolerance 1e-7\nSCF.H.Tolerance 1e-6 eV\n"
    )
    (tmp_path / "h.fdf").write_text(fdf)
    (tmp_path / "H.psml").write_bytes((PSEUDOS / "H.psml").read_bytes())
    out = run_siesta_directory(tmp_path, "h.fdf", timeout=600, reference="h_sc_fixed_spin").read_text()
    num = r"([-+0-9.eE]+)"

    def last(label: str) -> float:
        return float(re.findall(r"siesta:\s+" + label + r"\s*=\s+" + num, out)[-1])

    run = tmp_path / "js"
    run.mkdir()
    (run / "h.fdf").write_text(fdf + "User.Basis T\nMesh.Sizes [16 16 16]\n")
    for name in ("H.psml", "H.ion.xml"):
        (run / name).write_bytes((tmp_path / name).read_bytes())
    res = Calculation.from_fdf(run / "h.fdf").run(compute_forces_stress=False)
    levels = res.fermi_levels_ev
    assert levels is not None
    resid = {"total_ev": abs(res.energy_ev - last("Total")), "free_ev": abs(res.free_energy_ev - last("FreeEng")),
             "fermi_up_ev": abs(levels[0] - last("Fermi_up")), "fermi_dn_ev": abs(levels[1] - last("Fermi_dn"))}  # fmt: skip
    record_residuals(resid, dict.fromkeys(resid, 1e-4))
    assert max(resid.values()) < 1e-4, resid
    assert abs(float(res.spin_moment[2]) - 0.6) < 1e-8
