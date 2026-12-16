"""Kerker preconditioner of Hamiltonian mixing (``jax_siesta.scf.preconditioner``).

The filter's identities need no reference. The SCF tests use a bare Si(001) slab of eight layers with 10 Ang of
vacuum (metallic surface states; 15 iterations with the default mixer, 12 with the recipe, in the benchmark of the
decision log; four layers gain nothing): the converged
energy and forces must not depend on the mixer, the preconditioned run must need fewer iterations, and the option
switched off must be the default run bit for bit.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.scf.preconditioner import apply_kerker, kerker_filter
from device_equality import on_gpu

jax.config.update("jax_enable_x64", True)

PSEUDOS = Path(__file__).resolve().parent.parent / "examples" / "pseudos"


def _si001_slab(layers: int = 8, vacuum_ang: float = 10.0):  # type: ignore[no-untyped-def]
    """Bare Si(001) 1x1 slab: one atom per layer, a / 4 between layers, vacuum along z."""
    a = 5.43
    offsets = [(0.0, 0.0), (a / 4, a / 4), (0.0, a / 2), (a / 4, 3 * a / 4)]
    pos = np.array([[*offsets[j % 4], j * a / 4] for j in range(layers)])
    pos[:, 2] += vacuum_ang / 2
    cell = np.array([[a / 2, a / 2, 0.0], [-a / 2, a / 2, 0.0], [0.0, 0.0, (layers - 1) * a / 4 + vacuum_ang]])
    return make_structure(cell, ["Si"] * layers, pos)


def _slab_calc(**settings):  # type: ignore[no-untyped-def]
    return Calculation.from_structure(
        _si001_slab(), PSEUDOS, basis="DZ", k_grid=(6, 6, 1), mesh_cutoff_ry=100.0,
        electronic_temperature_k=1000.0, **settings,
    )  # fmt: skip


def test_kerker_filter_identities() -> None:
    cell = jnp.asarray(np.diag([6.0, 7.0, 30.0]))
    mesh = (12, 14, 60)
    p = np.asarray(kerker_filter(cell, mesh, 0.5, 0.1))
    assert p.shape == (12, 14, 31)
    assert p[0, 0, 0] == 1.0
    assert np.all(p >= 0.1 - 1e-15) and np.all(p <= 1.0)
    # longest non-zero wavelength along z: q^2 = (2 pi / 30)^2
    q2 = (2 * np.pi / 30.0) ** 2
    assert p[0, 0, 1] == pytest.approx((q2 + 0.05) / (q2 + 0.5), rel=1e-12)
    rng = np.random.default_rng(0)
    f = jnp.asarray(rng.normal(size=(2, 12 * 14 * 60)))
    ones = jnp.ones_like(jnp.asarray(p))
    assert float(jnp.max(jnp.abs(apply_kerker(f, ones, mesh) - f))) < 1e-12  # identity filter
    pf = apply_kerker(f, jnp.asarray(p), mesh)
    assert pf.dtype == f.dtype and pf.shape == f.shape
    # mean kept (P(0) = 1), linear, and a real filter even in G keeps the field real (irfftn) and damps it
    assert np.allclose(np.mean(np.asarray(pf), axis=1), np.mean(np.asarray(f), axis=1), atol=1e-12)
    assert float(jnp.linalg.norm(pf)) < float(jnp.linalg.norm(f))
    lin = apply_kerker(2.0 * f[0] - f[1], jnp.asarray(p), mesh)
    assert float(jnp.max(jnp.abs(lin - (2.0 * pf[0] - pf[1])))) < 1e-12


def test_kerker_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="mix_target"):
        SCFConfig(kerker_q0sq_ry=0.5, mix_target="DM")
    with pytest.raises(ValueError, match="adiis"):
        SCFConfig(kerker_q0sq_ry=0.5, mixer_variant="adiis")
    with pytest.raises(ValueError, match="nspin"):
        SCFConfig(kerker_q0sq_ry=0.5, nspin=4)
    with pytest.raises(ValueError, match=">= 0"):
        SCFConfig(kerker_q0sq_ry=-1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        SCFConfig(kerker_q0sq_ry=0.5, kerker_floor=1.0)
    assert SCFConfig().kerker_q0sq_ry == 0.0 and SCFConfig().kerker_floor == 0.0


@pytest.fixture(scope="module")
def slab_runs():  # type: ignore[no-untyped-def]
    default = _slab_calc().run(log=lambda _line: None)
    off = _slab_calc(kerker_q0sq_ry=0.0, kerker_floor=0.0).run(log=lambda _line: None)
    kerker = _slab_calc(kerker_q0sq_ry=KERKER_Q0SQ).run(log=lambda _line: None)
    return default, off, kerker


#: The recipe of docs/user_guide/troubleshooting.rst (the weight is then KERKER_MIX_WEIGHT = 0.7).
KERKER_Q0SQ = 0.3


def test_switched_off_is_the_default_bit_for_bit(slab_runs) -> None:  # type: ignore[no-untyped-def]
    default, off, _ = slab_runs
    if on_gpu():
        # The default IS the switched-off configuration, so here this test compares two runs of one configuration.
        # On the GPU the CUDA mesh kernels sum with atomics and two such runs are not reproducible: on this metal
        # slab they took 15 and 12 iterations in one A100 run and differed by 7.2e-9 and 2.5e-9 eV at equal counts in
        # two others (reports/perf/job30625541). Iteration counts, H and DM are then not comparable. What remains is
        # that the configurations are the same and that both runs reach the same fixed point within the SCF
        # tolerances. Worst pair of six repeated A100 runs of this configuration (12 to 15 iterations, job 30634584):
        # 1.4e-6 eV, 1.0e-4 eV/Ang, 5.5e-7 eV/Ang^3; the bounds are 14, 10 and 36 times that.
        assert default.config == off.config
        assert default.converged and off.converged
        assert abs(default.energy_ev - off.energy_ev) < 2e-5
        assert float(np.max(np.abs(default.forces_ev_ang - off.forces_ev_ang))) < 1e-3
        assert float(np.max(np.abs(default.stress_ev_ang3 - off.stress_ev_ang3))) < 2e-5
        return
    assert default.n_iterations == off.n_iterations
    assert default.energy_ev == off.energy_ev
    assert np.array_equal(np.asarray(default.scf_state.h_sparse), np.asarray(off.scf_state.h_sparse))
    assert np.array_equal(np.asarray(default.scf_state.dm_out), np.asarray(off.scf_state.dm_out))
    assert np.array_equal(default.forces_ev_ang, off.forces_ev_ang)


def test_same_end_point_and_forces_with_the_preconditioner(slab_runs, record_residuals) -> None:  # type: ignore[no-untyped-def]
    default, _, kerker = slab_runs
    assert default.converged and kerker.converged
    d_e = abs(kerker.energy_ev - default.energy_ev)
    d_f = float(np.max(np.abs(kerker.forces_ev_ang - default.forces_ev_ang)))
    d_s = float(np.max(np.abs(kerker.stress_ev_ang3 - default.stress_ev_ang3)))
    record_residuals(
        {"energy_ev": d_e, "forces_ev_ang": d_f, "stress_ev_ang3": d_s},
        {"energy_ev": 1e-5, "forces_ev_ang": 2e-4, "stress_ev_ang3": 2e-5},
    )
    # SCF tolerances dDmax 1e-5, dHmax 1e-5 Ha: both runs stop within them of the same fixed point
    assert d_e < 1e-5
    assert d_f < 2e-4
    assert d_s < 2e-5


def test_fewer_iterations_on_the_slab(slab_runs) -> None:  # type: ignore[no-untyped-def]
    default, _, kerker = slab_runs
    assert kerker.n_iterations <= default.n_iterations - KERKER_GAIN, (default.n_iterations, kerker.n_iterations)


#: Conservative lower bound of the iterations saved on this slab (measured: see the decision log).
KERKER_GAIN = 2


def test_fdf_keywords_report_and_hint(tmp_path: Path) -> None:
    from jax_siesta.app import report
    from jax_siesta.core.types import HARTREE_TO_EV
    from jax_siesta.io.fdf import parse_fdf
    from jax_siesta.scf.driver import _sloshing_hint

    fdf = tmp_path / "in.fdf"
    fdf.write_text(
        "%block ChemicalSpeciesLabel\n 1 14 Si\n%endblock ChemicalSpeciesLabel\n"
        "%block LatticeVectors\n 4 0 0\n 0 4 0\n 0 0 20\n%endblock LatticeVectors\n"
        "%block AtomicCoordinatesAndAtomicSpecies\n 0 0 0 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "JSiesta.Mix.Kerker.q0sq 4.081 eV\nJSiesta.Mix.Kerker.Floor 0.05\n"
    )
    cfg = parse_fdf(fdf)["config"]
    assert cfg.kerker_q0sq_ry == pytest.approx(4.081 / (0.5 * HARTREE_TO_EV), rel=1e-12)
    assert cfg.kerker_floor == 0.05
    calc = Calculation.from_fdf(fdf, pseudo_dir=PSEUDOS)
    settings = calc.settings_in_effect()
    assert settings["kerker_q0sq_ry"]["source"] == "input" and settings["kerker_floor"]["source"] == "input"
    assert any("Kerker on the mesh potential, q0^2 0.29" in line for line in report.options_lines(settings))
    plain = Calculation.from_structure(_si001_slab(), PSEUDOS, basis="SZ")
    assert any(line.strip() == "preconditioner     none *" for line in report.options_lines(plain.settings_in_effect()))

    # the hint of a run that hit the iteration cap: long cells without the preconditioner only
    assert _sloshing_hint(SCFConfig(), 40.0, kerker_on=False) is not None
    assert _sloshing_hint(SCFConfig(), 20.0, kerker_on=False) is None
    assert _sloshing_hint(SCFConfig(kerker_q0sq_ry=0.3), 40.0, kerker_on=True) is None
    assert _sloshing_hint(SCFConfig(mix_target="DM"), 40.0, kerker_on=False) is None
