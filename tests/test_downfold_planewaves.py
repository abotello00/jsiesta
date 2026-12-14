"""Plane-wave matrix elements between Bloch states (Stage 1 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

Independent checks: the on-site elements against one-dimensional radial integrals, and the overlap from the
two-centre integrals. Identities: transposition, shift of ``q`` by a reciprocal vector, conjugation of the matrix
elements, and the agreement of the two routes (sparse matrices on the pattern, Bloch states on the mesh). No other
code is compared here; the ABINIT comparison belongs to Stage 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import spherical_jn

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import (
    PlaneWaveMatrices,
    pair_matrix_elements,
    pair_matrix_elements_from_mesh,
    plane_wave_vectors,
    uniform_kmesh,
)
from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.observables import band_energies, band_states
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern

PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"
MESH = (16, 16, 16)


def _system(cell_ang, symbols, positions_ang, basis: str):
    structure = make_structure(np.asarray(cell_ang), symbols, np.asarray(positions_ang))
    calc = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis=basis, xc_functional="PBE", mesh_cutoff_ry=150.0)
    orbitals = PSMLBasisLoader().build_basis(structure, calc.species)
    pattern = build_sparse_pattern(structure, orbitals)
    two_center = TwoCenterEvaluator().evaluate(structure, orbitals, pattern, calc.config)
    return structure, orbitals, pattern, np.asarray(two_center.overlap), np.asarray(two_center.kinetic)


@pytest.fixture(scope="module")
def silicon():
    """Two displaced Si atoms in the fcc cell, SZP basis; the kinetic matrix stands in for a Hamiltonian."""
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T
    return _system(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.27, 0.25, 0.25]]) * a, "SZP")


def test_band_states_solve_the_eigenproblem(silicon) -> None:
    """``H C = S C eps``, ``C^+ S C = 1`` and the energies of ``band_energies`` at general k-points."""
    structure, orbitals, pattern, s, t = silicon
    kpts = np.array([[0.0, 0.0, 0.0], [0.1, 0.3, -0.2], [0.5, 0.0, 0.25]])
    energies, coeffs = band_states(t[None, :], s, pattern, kpts, 1)
    assert coeffs.shape == (1, 3, orbitals.n_orb, orbitals.n_orb)
    assert np.abs(energies - band_energies(t[None, :], s, pattern, kpts, 1)).max() < 1e-12
    pw = PlaneWaveMatrices(structure, orbitals, pattern, MESH)
    for ik, k in enumerate(kpts):
        s_k = np.asarray(pw.bloch(s[None, :], k))[0]
        t_k = np.asarray(pw.bloch(t[None, :], k))[0]
        c = coeffs[0, ik]
        assert np.abs(c.conj().T @ s_k @ c - np.eye(orbitals.n_orb)).max() < 1e-10
        assert np.abs(t_k @ c - s_k @ c * energies[0, ik][None, :]).max() < 1e-9


def test_sparse_plane_wave_matrices(silicon) -> None:
    """Overlap at ``Q = 0`` (two-centre integrals), transposition identity, and ``q`` shifted by a reciprocal vector."""
    structure, orbitals, pattern, s, _ = silicon
    pw = PlaneWaveMatrices(structure, orbitals, pattern, MESH)
    a0 = pw.sparse([0.0, 0.0, 0.0], [[0, 0, 0]])[0]
    assert np.abs(a0.imag).max() < 1e-14
    assert np.abs(a0.real - s).max() < 1e-4  # mesh quadrature against the Fourier-space two-centre integrals

    q = np.array([0.25, 0.0, 0.5])
    g_int, qg = plane_wave_vectors(structure.cell, q, 1.5)
    assert len(g_int) > 10 and np.all(np.diff(np.linalg.norm(qg, axis=1)) > -1e-9)
    a_q = pw.sparse(q, g_int, batch=7)
    shifts = np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)]
    transposed = a_q[:, np.asarray(pattern.transpose_edge_idx)]
    assert np.abs(transposed - a_q * np.exp(2j * np.pi * (shifts @ q))[None, :]).max() < 1e-13
    g0 = np.array([1, -1, 0])
    assert np.abs(pw.sparse(q + g0, g_int[:5] - g0) - a_q[:5]).max() < 1e-13


def test_on_site_elements_against_radial_integrals() -> None:
    """One Si atom in a box: on-site elements of s and p shells equal ``int R^2 j0(Qr) r^2 dr`` (trace over ``m``)."""
    box = 7.0
    structure, orbitals, pattern, _, _ = _system(np.eye(3) * box, ["Si"], [[0.3, 0.2, 0.1]], "SZ")
    pw = PlaneWaveMatrices(structure, orbitals, pattern, (40, 40, 40))
    species = orbitals.species[0]
    r = np.asarray(species.pao_r)
    src, dst = np.asarray(pattern.src_orb), np.asarray(pattern.dst_unit_orb)
    home = np.all(np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)] == 0, axis=1)
    q = np.array([0.3, -0.2, 0.1])
    g_int = np.array([[0, 0, 0], [1, 0, 0], [1, 1, -1], [2, 0, 1]])
    qg = (g_int + q) @ (2.0 * np.pi * np.linalg.inv(np.asarray(structure.cell)).T).T
    a_q = pw.sparse(q, g_int)
    tau = np.asarray(structure.positions)[0]
    for shell, ang in enumerate(species.pao_l):
        orbs = [mu for mu in range(orbitals.n_orb) if int(orbitals.orb_shell[mu]) == shell]
        assert len(orbs) == 2 * ang + 1
        radial = np.asarray(species.pao_values)[shell]
        for ig in range(len(g_int)):
            trace = sum(a_q[ig, home & (src == mu) & (dst == mu)][0] for mu in orbs)
            # sum_m |Y_lm|^2 = (2l + 1)/(4 pi); the plane wave is centred on the atom after removing its phase
            expected = (2 * ang + 1) * np.trapezoid(radial**2 * spherical_jn(0, np.linalg.norm(qg[ig]) * r) * r**2, r)
            assert abs(trace * np.exp(1j * qg[ig] @ tau) - expected) < 2e-4


def test_matrix_elements_two_routes_and_symmetries(silicon) -> None:
    """Sparse route against Bloch states on the mesh; conjugation symmetry; ``M(k, 0, 0) = 1``; Bessel inequality."""
    structure, orbitals, pattern, s, t = silicon
    pw = PlaneWaveMatrices(structure, orbitals, pattern, MESH)
    kmesh = uniform_kmesh((2, 2, 2))
    assert kmesh.shape == (8, 3) and np.all(kmesh[0] == 0)
    k, q = np.array([0.1, 0.3, -0.2]), kmesh[5]
    g_int, _ = plane_wave_vectors(structure.cell, q, 1.5)
    _, coeffs = band_states(t[None, :], s, pattern, np.stack([k, k + q]), 1)
    c_k, c_kq = coeffs[0, 0], coeffs[0, 1]

    m = np.asarray(pair_matrix_elements(pw.bloch(pw.sparse(q, g_int), k + q), c_k, c_kq))
    psi_k, psi_kq = pw.states_on_mesh(k, c_k), pw.states_on_mesh(k + q, c_kq)
    m_mesh = pair_matrix_elements_from_mesh(psi_k, psi_kq, q, g_int, MESH, pw.dvol)
    assert np.abs(m).max() > 0.1
    assert np.abs(m - m_mesh).max() < 1e-12

    # <n k| e^{-iQr} |m k+q>^* = <m k+q| e^{+iQr} |n k>
    m_back = np.asarray(pair_matrix_elements(pw.bloch(pw.sparse(-q, -g_int), k), c_kq, c_k))
    assert np.abs(np.conj(m) - np.swapaxes(m_back, 1, 2)).max() < 1e-12

    m_zero = np.asarray(pair_matrix_elements(pw.bloch(pw.sparse([0, 0, 0], [[0, 0, 0]]), k), c_k, c_k))[0]
    assert np.abs(m_zero - np.eye(orbitals.n_orb)).max() < 1e-3  # orthonormal up to the mesh error of the overlap

    # sum_m |M_nm|^2 = <n| e^{-iQr} P e^{iQr} |n> <= 1 for the projector P on the basis at k+q
    assert np.sum(np.abs(m) ** 2, axis=2).max() < 1.0 + 1e-3
    # the periodic part of a Bloch state: psi exp(-i k r) is unchanged when k moves by a reciprocal vector
    assert np.abs(pw.states_on_mesh(k + np.array([1, 0, -2]), c_k) - psi_k).max() < 1e-12
