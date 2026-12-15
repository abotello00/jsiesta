"""Forces of bcc V (semicore 3s 3p, NLCC, PBE) are derivatives of the energy on the mesh (no external references).

The grid kernels spline each orbital table and set the orbital to zero beyond its cut radius. With the cut radius
between two table nodes the orbital jumped there (by about half a table spacing times its slope), so the density on
the mesh, and the energy, jumped whenever a mesh point crossed a cut sphere. The analytic force cannot see the
jumps; a finite difference does, more and more as the step shrinks (bcc V SZ, 200 Ry: 9.5e-4 eV/Ang at h = 0.005 Ang,
1.9e-3 at h = 0.00025 Ang). ``grid/mesh.py::_pack_basis_grid_buffers`` now cuts at the first zero node of the table.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.app import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.grid.mesh import (
    _pack_basis_grid_buffers,
    _pack_na_buffers,
    choose_mesh_dimensions,
    neutral_atom_grid_differentiable,
    rhoofd_differentiable,
)
from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.species.pao_generator import generate_species_from_psml
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern

jax.config.update("jax_enable_x64", True)
V_PSML = Path(__file__).resolve().parents[1] / "examples" / "pseudos" / "V.psml"
CUTOFF_RY = 100.0
SCF_CUTOFF_RY = 150.0
# bcc V SZ, 2x2x2 k, 150 Ry, h = 2.5e-4 Ang: |F - FD| = 5.9e-5 eV/Ang; with the former cut 1.8e-3.
FORCE_TOL_EV_ANG = 1.5e-4
FD_STEP_ANG = 2.5e-4
HARTREE_EV = 27.211386245988
# Same settings, eps = 1e-4: |sigma_xx - FD| = 3.1e-7 eV/Ang^3; with the former cut 1.6e-5 (eps = 2e-4: 1.3e-5 and
# 5.4e-5; bcc V SZ 4x4x4 200 Ry, eps = 5e-5: 9e-7 and 3.2e-4).
STRAIN_STEP = 1.0e-4
STRESS_TOL_EV_ANG3 = 5.0e-6
N_STEPS = 30


def _v_bcc(disp_ang: np.ndarray) -> object:
    a = 2.98
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * a
    pos[1] += disp_ang
    return make_structure(a * np.eye(3), ["V", "V"], pos, fractional=False)


@pytest.fixture(scope="module")
def v_species() -> object:
    return generate_species_from_psml(str(V_PSML), "SZ")[0]


def test_grid_cut_radius_is_a_zero_node_of_the_table(v_species) -> None:
    """The cut of every shell is a table node from which the table is zero, at most one spacing beyond rc."""
    st = _v_bcc(np.zeros(3))
    basis = PSMLBasisLoader().build_basis(st, {"V": v_species})
    packed = _pack_basis_grid_buffers(basis, build_sparse_pattern(st, basis))
    vals = np.asarray(packed["pao_values"])
    n_pts = vals.shape[1]
    for s, (rc, r_max) in enumerate(zip(np.asarray(packed["pao_rcut"]), np.asarray(packed["pao_r_max"]))):
        dr = r_max / (n_pts - 1)
        k = int(round(rc / dr))
        assert abs(rc / dr - k) < 1e-9 and np.all(vals[s, k:] == 0.0)
        assert 0.0 <= rc - float(v_species.pao_rcut[s]) < dr
    shell = np.asarray(packed["orb_g_shell"])
    np.testing.assert_array_equal(np.asarray(packed["orb_rcut"]), np.asarray(packed["pao_rcut"])[shell])


def test_orbital_density_on_the_mesh_is_continuous_in_the_positions(v_species, record_residuals) -> None:
    """rho(D, R) on the mesh has no jumps as an atom moves (D = S, any fixed matrix would do), and the derivative of
    a linear functional of it matches finite differences down to steps far below the mesh spacing."""
    st = _v_bcc(np.array([0.03, 0.02, 0.01]))
    basis = PSMLBasisLoader().build_basis(st, {"V": v_species})
    pattern = build_sparse_pattern(st, basis)
    config = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=CUTOFF_RY)
    overlap = jnp.asarray(TwoCenterEvaluator().evaluate(st, basis, pattern, config).overlap)
    dm = overlap[None, :] if overlap.ndim == 1 else overlap
    mesh = tuple(int(x) for x in choose_mesh_dimensions(st.cell, CUTOFF_RY))
    packed = _pack_basis_grid_buffers(basis, pattern)

    def rho(p: np.ndarray) -> np.ndarray:
        return np.asarray(rhoofd_differentiable(dm, jnp.asarray(p), st.cell, packed, mesh, 1)[0]).ravel()

    # Scan: 30 steps of 2e-5 Bohr. Jumps show as a second difference far above the (smooth) median of a point;
    # with the former cut (pao_rcut) the largest was 1.4e-7 (at the 3s, 3p and 3d cut spheres), now 2.4e-10.
    pos0 = np.array(st.positions)
    step = 2.0e-5
    series = []
    for k in range(N_STEPS):
        p = pos0.copy()
        p[1, 1] += k * step
        series.append(rho(p))
    d2 = np.diff(np.asarray(series), n=2, axis=0)
    jump = float(np.max(np.abs(d2 - np.median(d2, axis=0))))

    # Derivative of sum_p V_NA(p) rho_p against a central difference with h = 1.25e-4 Bohr: relative difference
    # 1.8e-6 (former cut 2.7e-4).
    w = neutral_atom_grid_differentiable(st.positions, st.cell, _pack_na_buffers(st, basis), mesh)[1]

    def functional(p: jax.Array) -> jax.Array:
        return jnp.sum(rhoofd_differentiable(dm, p, st.cell, packed, mesh, 1)[0] * w)

    g = float(jax.grad(functional)(st.positions)[1, 1])
    h = 1.25e-4
    fd = (
        float(functional(jnp.asarray(pos0 + _unit(1, 1, h))))
        - float(functional(jnp.asarray(pos0 - _unit(1, 1, h))))
    ) / (2.0 * h)
    rel = abs(fd - g) / abs(g)
    record_residuals({"rho_jump": jump, "functional_rel": rel}, {"rho_jump": 1e-8, "functional_rel": 3e-5})
    assert jump < 1e-8
    assert rel < 3e-5


def _unit(atom: int, axis: int, h: float) -> np.ndarray:
    """Displacement array (2 atoms) with ``h`` at ``(atom, axis)``."""
    u = np.zeros((2, 3))
    u[atom, axis] = h
    return u


def _scf_config() -> SCFConfig:
    return SCFConfig(
        nspin=1, xc_functional="PBE", mesh_cutoff_ry=SCF_CUTOFF_RY, d_tol=1e-9, h_tol_ha=1e-9, e_tol_ha=1e-10,
        electronic_temp_ha=0.1 / HARTREE_EV, use_symmetry=False, max_scf_iterations=200,
    )  # fmt: skip


D0_ANG = np.array([0.03, 0.02, 0.01])
K_GRID = (2, 2, 2)


def _free_energy(structure: object, species: object, mesh_shape: tuple[int, int, int]) -> float:
    calc = Calculation(
        structure, {"V": species}, _scf_config(), K_GRID, (0.0, 0.0, 0.0), mesh_shape=mesh_shape
    )
    return float(calc.run(compute_forces_stress=False).energies_ev["free"])


@pytest.fixture(scope="module")
def v_reference(v_species) -> object:
    return Calculation(_v_bcc(D0_ANG), {"V": v_species}, _scf_config(), K_GRID, (0.0, 0.0, 0.0)).run()


def test_v_force_matches_finite_difference_of_the_free_energy(
    v_species, v_reference, record_residuals
) -> None:
    """Self-consistent check: F_y of the displaced atom against -(F(+h) - F(-h)) / 2h, h = 2.5e-4 Ang.

    Small steps are the sensitive ones: a jump of the energy enters a finite difference as jump / h. With a
    continuous (but not differentiable) cut the remaining scatter comes from the kinks of the orbitals at their cut
    radius and stays within a few 1e-5 eV/Ang.
    """
    f_y = float(np.asarray(v_reference.forces_ev_ang)[1, 1])
    energies = []
    for sign in (1.0, -1.0):
        d = D0_ANG.copy()
        d[1] += sign * FD_STEP_ANG
        energies.append(_free_energy(_v_bcc(d), v_species, v_reference.mesh_shape))
    fd = -(energies[0] - energies[1]) / (2.0 * FD_STEP_ANG)
    record_residuals({"force_vs_fd_ev_ang": abs(f_y - fd)}, {"force_vs_fd_ev_ang": FORCE_TOL_EV_ANG})
    assert abs(f_y - fd) < FORCE_TOL_EV_ANG, (f_y, fd)


def test_v_stress_matches_finite_difference_of_the_free_energy(
    v_species, v_reference, record_residuals
) -> None:
    """sigma_xx against (F(+eps) - F(-eps)) / (2 eps V), eps = 1e-4, cell and positions strained, same mesh."""
    sigma = float(np.asarray(v_reference.stress_ev_ang3)[0, 0])
    eps = STRAIN_STEP
    energies = []
    for sign in (1.0, -1.0):
        m = np.diag([1.0 + sign * eps, 1.0, 1.0])
        pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * 2.98
        pos[1] += D0_ANG
        st = make_structure(2.98 * np.eye(3) @ m.T, ["V", "V"], pos @ m.T, fractional=False)
        energies.append(_free_energy(st, v_species, v_reference.mesh_shape))
    fd = (energies[0] - energies[1]) / (2.0 * eps * 2.98**3)
    record_residuals({"stress_vs_fd_ev_ang3": abs(sigma - fd)}, {"stress_vs_fd_ev_ang3": STRESS_TOL_EV_ANG3})
    assert abs(sigma - fd) < STRESS_TOL_EV_ANG3, (sigma, fd)
