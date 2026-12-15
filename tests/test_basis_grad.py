"""Tests of the continuous orbital generator and of the analytic gradient of the basis enthalpy (D-075).

All of them are self-consistency tests: the generator against the NumPy generator of the same code, the
tangents and the gradient against finite differences. None compares with another code.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.core.types import ANGSTROM_TO_BOHR, SCFConfig, Structure
from jax_siesta.scf.driver import build_monkhorst_pack_mesh
from jax_siesta.species.basis_grad import (
    AtomReference,
    ContinuousShell,
    atom_reference,
    basis_enthalpy_and_gradient,
    continuous_species,
)
from jax_siesta.species.basis_opt import (
    BasisEnthalpyGradientObjective,
    BasisTrainingStructure,
    MappedBasisSpace,
    ShellOptConfig,
    optimize_basis_enthalpy,
)
from jax_siesta.species.pao_generator import ShellBasisSpec, SpeciesBasisSpec, generate_species_from_psml

_SI_PSML = Path(__file__).resolve().parent / "fixtures" / "psml" / "Si.psml"
# Radii chosen (with the tables 1/60 Bohr apart, before D-083) between the points of the orbital and neutral-atom tables:
# where a radius passes a table point the energy has a step, which a finite difference across it would pick up.
_THETA = np.array([5.406, 3.795, 10.0, 2.5, 6.693, 4.808, 10.0, 3.0])


@pytest.fixture(scope="module")
def si_atom() -> AtomReference:
    return atom_reference(_SI_PSML, (ContinuousShell(3, 0, 2), ContinuousShell(3, 1, 2)), xc="PBE")


def _si_diamond() -> Structure:
    a = 5.43 * ANGSTROM_TO_BOHR
    cell = jnp.array(
        [[0.0, 0.5 * a, 0.5 * a], [0.5 * a, 0.0, 0.5 * a], [0.5 * a, 0.5 * a, 0.0]], dtype=jnp.float64
    )
    frac = jnp.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=jnp.float64)
    return Structure(
        cell=cell,
        positions=frac @ cell.T,
        species_indices=(0, 0),
        atomic_numbers=(14, 14),
        species_labels=("Si",),
        initial_moments=jnp.zeros((2, 3), dtype=jnp.float64),
    )


def test_continuous_generator_reproduces_the_numpy_generator(si_atom: AtomReference) -> None:
    """At the radii the NumPy generator snaps to, both generators give the same orbitals (overlap 1 to 3e-7)."""
    spec = SpeciesBasisSpec(
        symbol="Si",
        shells=(
            ShellBasisSpec(n=3, l=0, n_zeta=2, rc_list=(5.4, 3.8), v0_ha=10.0, ri_bohr=2.5),
            ShellBasisSpec(n=3, l=1, n_zeta=2, rc_list=(6.7, 4.8), v0_ha=10.0, ri_bohr=3.0),
        ),
        xc="PBE",
    )
    sp_np, diag = generate_species_from_psml(_SI_PSML, basis_spec=spec, xc="PBE")
    theta = np.array([5.4, 3.8, 10.0, 2.5, 6.7, 4.8, 10.0, 3.0])
    theta[[0, 1, 4, 5]] = [s["rc_bohr"] for s in diag["shells"]]
    sp, _ = continuous_species(si_atom, theta)
    assert sp.pao_l == sp_np.pao_l and sp.pao_zeta == sp_np.pao_zeta
    assert np.allclose(sp.pao_rcut, sp_np.pao_rcut)
    r = np.asarray(sp_np.pao_r)
    for o in range(4):
        a = np.interp(r, np.asarray(sp.pao_r), np.asarray(sp.pao_values[o]))
        b = np.asarray(sp_np.pao_values[o])
        norm_a = np.trapezoid(a * a * r**2, r)
        overlap = np.trapezoid(a * b * r**2, r) / np.sqrt(norm_a * np.trapezoid(b * b * r**2, r))
        assert abs(norm_a - 1.0) < 2e-4
        assert overlap > 1.0 - 2e-6
        assert np.all(np.asarray(sp.pao_values[o])[np.asarray(sp.pao_r) >= sp.pao_rcut[o]] == 0.0)
    r_na = np.asarray(sp.r_grid)
    assert abs(np.trapezoid(4.0 * np.pi * r_na**2 * np.asarray(sp.rho_na), r_na) - sp.valence_charge) < 1e-10


def test_tangent_tables_are_the_derivatives_of_the_tables(si_atom: AtomReference) -> None:
    """Forward-mode tangents of orbitals and neutral-atom tables against central differences, every parameter."""
    _, tan = continuous_species(si_atom, _THETA, with_tangents=True)
    assert tan is not None
    assert tan["pao"].shape[2] == len(si_atom.param_names) == 8
    # an orbital does not depend on the parameters of the other shell
    assert np.all(tan["pao"][:2, :, 4:] == 0.0) and np.all(tan["pao"][2:, :, :4] == 0.0)
    h = 1e-3
    for k in range(8):
        t_p, t_m = _THETA.copy(), _THETA.copy()
        t_p[k] += h
        t_m[k] -= h
        sp_p, sp_m = continuous_species(si_atom, t_p)[0], continuous_species(si_atom, t_m)[0]
        for name, t_k in (
            ("pao_values", tan["pao"][:, :, k]),
            ("rho_na", tan["rho_na"][:, k]),
            ("v_na", tan["v_na"][:, k]),
        ):
            fd = (np.asarray(getattr(sp_p, name)) - np.asarray(getattr(sp_m, name))) / (2.0 * h)
            scale = max(float(np.max(np.abs(t_k))), 1e-12)
            # measured: 2e-7 (orbitals), 1e-7 (density), 4e-6 (potential, in the taper at the largest radius)
            assert float(np.max(np.abs(fd - t_k))) < 1e-4 * scale, (si_atom.param_names[k], name)


def test_soft_confinement_and_ordered_radii_are_required(si_atom: AtomReference) -> None:
    """A shell without soft confinement is refused (D-074), as are radii that are not ordered or beyond the table."""
    for bad in ({2: 0.0}, {1: 5.5}, {4: 8.5}, {3: 5.5}):
        theta = _THETA.copy()
        for k, v in bad.items():
            theta[k] = v
        with pytest.raises(ValueError):
            continuous_species(si_atom, theta)


def test_basis_enthalpy_gradient_matches_finite_differences_of_the_scf(si_atom: AtomReference) -> None:
    """Analytic gradient (one extended matrix build) against central differences of the SCF enthalpy, 8 parameters.

    Si diamond, DZ, PBE, 60 Ry, 2x2x2 shifted k, 0.2 GPa. Measured differences (2026-12-15, radial on-site kinetic
    elements, D-088): 4.5e-4 of the value (3s rc_2, a gradient of 0.0055 eV/Bohr), 1.5e-4 (3p rc_1), 9e-5 (3p ri),
    4e-5 (3s rc_1), below 6e-6 for the others. With the Fourier-Bessel on-site elements of before: 6.8e-4 (3s rc_1),
    3.3e-4 (3s rc_2), 6e-5 (3p rc_1). A tangent closed at its radius instead of open (the first fix of D-088) gave 1 %
    for 3s rc_1 (0.2120 against 0.2099 eV/Bohr).
    """
    struct = _si_diamond()
    cfg = SCFConfig(
        nspin=1, xc_functional="PBE", mesh_cutoff_ry=60.0, max_scf_iterations=200, d_tol=1e-9, h_tol_ha=1e-9,
        mix_weight=0.3, mix_history=6, use_symmetry=False,
    )  # fmt: skip
    kmesh = build_monkhorst_pack_mesh((2, 2, 2), (0.5, 0.5, 0.5))

    def run(theta: np.ndarray, grad: bool):  # type: ignore[no-untyped-def]
        return basis_enthalpy_and_gradient(
            struct, {"Si": si_atom}, {"Si": theta}, kmesh, cfg, pressure_gpa=0.2, compute_gradient=grad
        )

    h_ref, grad, details = run(_THETA, True)
    g = grad["Si"]
    assert details["n_orb"] == 16 and details["n_orb_extended"] == 72
    assert abs(h_ref - details["energy_ev"] - 0.2 * 9.2489e-4 * details["volume_bohr3"]) < 1e-4
    parts = details["gradient_parts_ha"]
    # the two neutral-atom parts cancel to a large extent for a radius: neither may be left out
    assert abs(parts["na_mesh"][0]) > 2.0 * abs(parts["orbital"][0])
    steps = np.array([0.003, 0.003, 0.015, 0.003, 0.003, 0.003, 0.015, 0.003])
    for k, name in enumerate(si_atom.param_names):
        t_p, t_m = _THETA.copy(), _THETA.copy()
        t_p[k] += steps[k]
        t_m[k] -= steps[k]
        fd = (run(t_p, False)[0] - run(t_m, False)[0]) / (2.0 * steps[k])
        assert abs(g[k]) > 3e-3, name  # eV per Bohr or per Ha: no parameter is at a stationary point
        assert abs(g[k] - fd) < 1e-3 * abs(g[k]), (name, g[k], fd)


@pytest.fixture(scope="module")
def si_atom_dzp() -> AtomReference:
    return atom_reference(
        _SI_PSML, (ContinuousShell(3, 0, 2), ContinuousShell(3, 1, 2, n_polarization=1)), xc="PBE"
    )


def test_polarisation_orbital_reproduces_the_numpy_generator_and_has_tangents(
    si_atom_dzp: AtomReference,
) -> None:
    """The perturbative 3d orbital of Si equals the NumPy generator's (overlap 1 to 1e-7) and depends on the 3p shell only."""
    spec = SpeciesBasisSpec(
        symbol="Si",
        shells=(
            ShellBasisSpec(n=3, l=0, n_zeta=2, rc_list=(5.4, 3.8), v0_ha=10.0, ri_bohr=2.5),
            ShellBasisSpec(n=3, l=1, n_zeta=2, rc_list=(6.7, 4.8), v0_ha=10.0, ri_bohr=3.0),
            ShellBasisSpec(
                n=3, l=2, n_zeta=1, is_polarization=True, polarization_mode="perturbative", parent_l=1
            ),
        ),
        xc="PBE",
    )
    sp_np, diag = generate_species_from_psml(_SI_PSML, basis_spec=spec, xc="PBE")
    theta = np.array([5.4, 3.8, 10.0, 2.5, 6.7, 4.8, 10.0, 3.0])
    theta[[0, 1, 4, 5]] = [s["rc_bohr"] for s in diag["shells"][:4]]
    sp, _ = continuous_species(si_atom_dzp, theta)
    assert sp.pao_l == sp_np.pao_l == (0, 0, 1, 1, 2)
    assert np.allclose(sp.pao_rcut, sp_np.pao_rcut) and sp.pao_rcut[4] == sp.pao_rcut[2]
    r = np.asarray(sp_np.pao_r)
    a = np.interp(r, np.asarray(sp.pao_r), np.asarray(sp.pao_values[4]))
    b = np.asarray(sp_np.pao_values[4])
    norm_a = np.trapezoid(a * a * r**2, r)
    assert abs(norm_a - 1.0) < 2e-4
    assert np.trapezoid(a * b * r**2, r) / np.sqrt(norm_a * np.trapezoid(b * b * r**2, r)) > 1.0 - 2e-6

    _, tan = continuous_species(si_atom_dzp, _THETA, with_tangents=True)
    assert tan is not None
    t_pol = tan["pao"][4]
    # parameters: 3s (rc1, rc2, V0, ri), 3p (rc1, rc2, V0, ri). The 3d orbital follows rc1, V0 and ri of 3p.
    assert np.all(t_pol[:, [0, 1, 2, 3, 5]] == 0.0)
    for k in (4, 6, 7):
        t_p, t_m = _THETA.copy(), _THETA.copy()
        t_p[k] += 1e-3
        t_m[k] -= 1e-3
        fd = (
            np.asarray(continuous_species(si_atom_dzp, t_p)[0].pao_values[4])
            - np.asarray(continuous_species(si_atom_dzp, t_m)[0].pao_values[4])
        ) / 2e-3
        assert float(np.max(np.abs(fd - t_pol[:, k]))) < 1e-5 * float(np.max(np.abs(t_pol[:, k])))


def test_basis_enthalpy_gradient_with_a_polarisation_shell(si_atom_dzp: AtomReference) -> None:
    """DZP gradient against central differences of the SCF enthalpy, for the parameters the 3d orbital depends on.

    Si diamond, 26 orbitals (extended to 112), 0.2 GPa. Measured relative differences: 2e-5 (radius of the 3p first
    zeta at h = 0.001 Bohr; 1e-2 at h = 0.003, an error of the finite difference), 1e-7 (V0), 1e-6 (ri), 2e-5 (3s rc_2).
    """
    struct = _si_diamond()
    cfg = SCFConfig(
        nspin=1, xc_functional="PBE", mesh_cutoff_ry=60.0, max_scf_iterations=200, d_tol=1e-9, h_tol_ha=1e-9,
        mix_weight=0.3, mix_history=6, use_symmetry=False,
    )  # fmt: skip
    kmesh = build_monkhorst_pack_mesh((2, 2, 2), (0.5, 0.5, 0.5))

    def run(theta: np.ndarray, grad: bool):  # type: ignore[no-untyped-def]
        return basis_enthalpy_and_gradient(
            struct, {"Si": si_atom_dzp}, {"Si": theta}, kmesh, cfg, pressure_gpa=0.2, compute_gradient=grad
        )

    _, grad, details = run(_THETA, True)
    g = grad["Si"]
    assert details["n_orb"] == 26 and details["n_orb_extended"] == 112
    # five radial functions per atom count in the basis volume: the 3d orbital has the radius of the 3p first zeta
    assert abs(details["volume_bohr3"] - 2 * 4.0 * np.pi / 3.0 * np.sum(_THETA[[0, 1, 4, 5, 4]] ** 3)) < 1e-9
    for k, h in ((4, 0.001), (6, 0.015), (7, 0.003), (1, 0.003)):
        t_p, t_m = _THETA.copy(), _THETA.copy()
        t_p[k] += h
        t_m[k] -= h
        fd = (run(t_p, False)[0] - run(t_m, False)[0]) / (2.0 * h)
        assert abs(g[k]) > 1e-2, si_atom_dzp.param_names[k]
        # 5e-5 eV per unit: the SCF energies scatter by 1e-7 eV, which the 3s rc_2 difference (0.019 eV/Bohr) feels
        # (measured 2.7e-5 at h = 0.003 and 2.0e-4 at h = 0.001)
        assert abs(g[k] - fd) < 1e-3 * abs(g[k]) + 5e-5, (si_atom_dzp.param_names[k], g[k], fd)


# ---------------------------------------------------------------------------------------------------------------------
# Connection with the optimiser (D-077): smooth bounded mapping, objective over a MappedBasisSpace, L-BFGS-B
# ---------------------------------------------------------------------------------------------------------------------

_C_PSML = _SI_PSML.with_name("C.psml")
_SHELLS = {
    "Si": ((3, 0, (5.406, 3.795), 2.5), (3, 1, (6.693, 4.808), 3.0)),
    "C": ((2, 0, (4.206, 3.105), 2.2), (2, 1, (5.007, 3.404), 2.3)),
}


def _space(labels: tuple[str, ...], optimize_q: bool = False) -> MappedBasisSpace:
    shells = {
        lbl: tuple(
            ShellOptConfig(
                n=n, l=ang, n_zeta=2, rc_guess=rcs[0], rc_initials=rcs, v0_initial_ha=10.0, ri_initial_bohr=ri,
                optimize_soft_confinement=True,
            )
            for n, ang, rcs, ri in _SHELLS[lbl]
        )
        for lbl in labels
    }  # fmt: skip
    return MappedBasisSpace.from_species_configs(shells, xc="PBE", optimize_q=optimize_q)


def _sic() -> Structure:
    a = 4.36 * ANGSTROM_TO_BOHR
    cell = jnp.array(
        [[0.0, 0.5 * a, 0.5 * a], [0.5 * a, 0.0, 0.5 * a], [0.5 * a, 0.5 * a, 0.0]], dtype=jnp.float64
    )
    frac = jnp.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=jnp.float64)
    return Structure(
        cell=cell,
        positions=frac @ cell.T,
        species_indices=(0, 1),
        atomic_numbers=(14, 6),
        species_labels=("Si", "C"),
        initial_moments=jnp.zeros((2, 3), dtype=jnp.float64),
    )


_CFG = SCFConfig(
    nspin=1, xc_functional="PBE", mesh_cutoff_ry=60.0, max_scf_iterations=200, d_tol=1e-9, h_tol_ha=1e-9,
    mix_weight=0.3, mix_history=6, use_symmetry=False,
)  # fmt: skip


def test_smooth_mapping_round_trip_bounds_and_jacobian() -> None:
    """The smooth mapping inverts its encoding, stays inside the ordering constraints and has the stated Jacobian."""
    space = _space(("Si", "C"))
    start = {sp.name: sp.initial for sp in space.specs}
    u0 = space.encode_smooth(start)
    params, jac = space.decode_smooth(u0)
    for name in space.active_names:
        assert abs(params[name] - start[name]) < 1e-10, name
    rng = np.random.default_rng(3)
    u = u0 + rng.normal(scale=0.7, size=u0.size)
    params, jac = space.decode_smooth(u)
    for lbl in ("Si", "C"):
        for n, ang, _, _ in _SHELLS[lbl]:
            pre = f"{lbl}_{n}{'spd'[ang]}"
            assert params[f"{pre}_rc_z1"] > params[f"{pre}_rc_z2"] > params[f"{pre}_ri"] > 0.0
            assert params[f"{pre}_v0_ha"] > 0.0
    h = 1e-6
    for j in range(u.size):
        u_p, u_m = u.copy(), u.copy()
        u_p[j] += h
        u_m[j] -= h
        p_p, _ = space.decode_smooth(u_p)
        p_m, _ = space.decode_smooth(u_m)
        for name in space.active_names:
            fd = (p_p[name] - p_m[name]) / (2.0 * h)
            assert abs(jac[name][j] - fd) < 1e-7 * max(1.0, abs(fd)), (name, j)


def test_gradient_objective_refuses_what_the_gradient_does_not_cover() -> None:
    """The species charge is not a differentiated parameter: a space in which it is active is refused."""
    with pytest.raises(ValueError, match="optimize_q=False"):
        BasisEnthalpyGradientObjective(_space(("Si",), optimize_q=True), {"Si": _SI_PSML}, [], _CFG)


def test_two_species_objective_gradient_in_the_mapped_coordinates() -> None:
    """SiC, DZ on both species, 16 parameters: the gradient in ``u`` against central differences along two directions.

    One direction is the gradient itself, the other is random, so that an error in one species or in the Jacobian of
    the mapping cannot hide in a projection.
    """
    target = BasisTrainingStructure(_sic(), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5))
    objective = BasisEnthalpyGradientObjective(
        _space(("Si", "C")), {"Si": _SI_PSML, "C": _C_PSML}, [target], _CFG, pressure_gpa=0.2
    )
    assert objective.space.ndim == 16
    u0 = objective.initial_u() + 0.013  # off the table points of the starting radii
    h0, grad = objective.value_and_gradient(u0)
    assert np.all(np.abs(grad) > 1e-4)
    rng = np.random.default_rng(11)
    for direction in (grad / np.linalg.norm(grad), rng.normal(size=16) / 4.0):
        step = 2e-3
        fd = (objective(u0 + step * direction) - objective(u0 - step * direction)) / (2.0 * step)
        an = float(grad @ direction)
        assert abs(an - fd) < 2e-3 * abs(an), (an, fd)
    assert objective.n_evaluations == 5 and objective.n_gradients == 1
    assert objective.best_enthalpy_ev <= h0


def test_lbfgs_lowers_the_basis_enthalpy_of_silicon() -> None:
    """L-BFGS-B from the starting basis lowers the enthalpy of Si (DZ) and stops on the enthalpy criterion.

    With a threshold of 1 eV over one iteration the run ends after its second iteration; a restart from the best
    point continues the history.
    """
    target = BasisTrainingStructure(_si_diamond(), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5))
    objective = BasisEnthalpyGradientObjective(
        _space(("Si",)), {"Si": _SI_PSML}, [target], _CFG, pressure_gpa=0.2
    )
    with pytest.raises(ValueError, match="lbfgs"):
        optimize_basis_enthalpy(objective, method="nm", enthalpy_tol_ev=1e-3)
    with pytest.raises(ValueError, match="threshold"):
        optimize_basis_enthalpy(objective, method="lbfgs", max_evaluations=None)
    assert objective.n_evaluations == 0
    result = optimize_basis_enthalpy(
        objective, method="lbfgs", max_evaluations=None, enthalpy_tol_ev=1.0, tol_iterations=1
    )
    assert result.message.startswith("converged") and "(2 iterations)" in result.message
    first = result.history[0]["enthalpy_ev"]
    assert result.best_enthalpy_ev < first - 0.05
    spec = result.best_species_specs["Si"]
    for shell in spec.shells:
        assert shell.v0_ha > 0.0 and shell.rc_list[0] > shell.rc_list[1] > shell.ri_bohr
    n_first = result.n_evaluations
    again = optimize_basis_enthalpy(objective, method="lbfgs", max_evaluations=2, initial_u=result.best_u)
    assert again.history[n_first]["enthalpy_ev"] == pytest.approx(result.best_enthalpy_ev, abs=1e-6)
    assert again.best_enthalpy_ev <= result.best_enthalpy_ev


def test_bobyqa_lowers_the_basis_enthalpy_of_silicon() -> None:
    """BOBYQA over the four cut-off radii of Si (DZ) builds its model on nine points and then lowers the enthalpy.

    The objective is the smooth one of the continuous generator, called for the value only.
    """
    pytest.importorskip("pybobyqa")
    shells = {
        "Si": tuple(
            ShellOptConfig(
                n=n, l=ang, n_zeta=2, rc_guess=rcs[0], rc_initials=rcs, v0_initial_ha=10.0, ri_initial_bohr=ri,
                optimize_soft_confinement=True,
            )
            for n, ang, rcs, ri in _SHELLS["Si"]
        )
    }  # fmt: skip
    space = MappedBasisSpace.from_species_configs(
        shells, xc="PBE", optimize_v0=False, optimize_ri=False, optimize_q=False
    )
    assert space.ndim == 4
    target = BasisTrainingStructure(_si_diamond(), k_grid=(2, 2, 2), k_shifts=(0.5, 0.5, 0.5))
    objective = BasisEnthalpyGradientObjective(space, {"Si": _SI_PSML}, [target], _CFG, pressure_gpa=0.2)
    with pytest.raises(ValueError, match="bobyqa"):
        optimize_basis_enthalpy(objective, method="nm", method_options={"rhobeg": 0.1})
    result = optimize_basis_enthalpy(
        objective, method="bobyqa", max_evaluations=16, method_options={"rhobeg": 0.2, "rhoend": 1e-2}
    )
    assert result.message.startswith("bobyqa") and result.n_evaluations <= 16
    assert objective.n_gradients == 0
    first = result.history[0]["enthalpy_ev"]
    assert min(h["enthalpy_ev"] for h in result.history[:9]) > result.best_enthalpy_ev
    assert result.best_enthalpy_ev < first - 0.02
    rcs = [shell.rc_list for shell in result.best_species_specs["Si"].shells]
    assert all(rc[0] > rc[1] for rc in rcs)
