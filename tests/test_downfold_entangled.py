"""Entangled bands (Stage 5 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``): disentanglement and weighted method.

Identity tests on silicon with eight atom-centred ``s`` and ``p`` trial orbitals. With as many outer bands as
orbitals both methods must give the constrained polarisation of separated bands. With more outer bands the subspace
is orthonormal, frozen bands are reproduced, the rotation of the states is unitary, and the removed polarisation has
a definite sign. The literature case (SrVO3 d-p model) is too large for the suite and is recorded in
``logs/DECISIONS.md`` (D-067).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import (
    Disentanglement,
    PlaneWaveMatrices,
    StaticResponse,
    orbital_index,
    plane_wave_vectors,
    project_target_space,
    uniform_kmesh,
)
from jax_siesta.observables.bands import band_states

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
N_K = 2
Q = np.array([0.5, 0.0, 0.0])


@pytest.fixture(scope="module")
def silicon():
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T
    structure = make_structure(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a)
    calc = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZP", k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=60.0
    )
    res = calc.run()
    assert res.converged
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[:1]
    overlap = np.asarray(res.overlap)
    energies, coeffs = band_states(h, overlap, res.pattern, uniform_kmesh((N_K,) * 3), 1)
    energies, coeffs = np.asarray(energies[0]), np.asarray(coeffs[0])
    trial = [orbital_index(res.basis, atom, ell, m) for atom in (0, 1) for ell, m in ((0, 0), (1, -1), (1, 0), (1, 1))]
    g_int, _ = plane_wave_vectors(res.structure.cell, Q, 2.5)
    fermi = float(res.scf_state.fermi_level_ha)

    def response(transform=None):
        return StaticResponse(res.structure, pw, res.pattern, h, overlap, (N_K,) * 3, fermi, state_transform=transform)

    return res, pw, overlap, energies, coeffs, trial, g_int, response


def test_separated_limit_of_both_methods(silicon) -> None:
    """As many outer bands as orbitals: the subspace is the band set and both methods exclude exactly these bands."""
    res, pw, overlap, energies, coeffs, trial, g_int, response = silicon
    bands = range(8)
    dis = Disentanglement(res.structure, res.basis, pw, overlap, bands, trial)
    reference = project_target_space(res.structure, res.basis, pw, overlap, (N_K,) * 3, energies, coeffs, bands, trial)
    target = dis.target_space((N_K,) * 3, energies, coeffs)
    assert np.abs(target.rotation - reference.rotation).max() < 1e-12
    assert dis.model_bands == tuple(bands)
    for ik, k in enumerate(uniform_kmesh((N_K,) * 3)):
        e_new, _ = dis.states(k, energies[ik], coeffs[ik])
        assert np.abs(e_new - energies[ik]).max() < 1e-10
        p = dis.probabilities(k, energies[ik], coeffs[ik])
        assert np.abs(p[:8] - 1.0).max() < 1e-12 and np.abs(p[8:]).max() == 0.0

    plain = response()
    expected = plain.polarisation(Q, g_int, exclude_bands=bands)
    full = plain.polarisation(Q, g_int)
    assert np.abs(expected - full).max() > 1e-3 * np.abs(full).max()  # the constraint removes something
    weighted = plain.polarisation(Q, g_int, exclude_probability=dis.probabilities)
    disentangled = response(dis.states).polarisation(Q, g_int, exclude_bands=dis.model_bands)
    scale = np.abs(expected).max()
    assert np.abs(weighted - expected).max() < 1e-10 * scale
    assert np.abs(disentangled - expected).max() < 1e-10 * scale


def test_entangled_subspace_and_constrained_polarisations(silicon) -> None:
    """More outer bands than orbitals, valence bands frozen."""
    res, pw, overlap, energies, coeffs, trial, g_int, response = silicon
    outer = range(13)
    valence_top = energies[:, 3].max()
    dis = Disentanglement(
        res.structure, res.basis, pw, overlap, outer, trial, frozen_window=(energies.min() - 1.0, valence_top + 1e-6)
    )
    target = dis.target_space((N_K,) * 3, energies, coeffs)
    t = target.rotation
    assert t.shape[1:] == (13, 8)
    assert np.abs(np.einsum("kni,knj->kij", t.conj(), t) - np.eye(8)).max() < 1e-12
    model = np.linalg.eigvalsh(target.hamiltonian_k())
    assert np.abs(model[:, :4] - energies[:, :4]).max() < 1e-10  # frozen bands
    assert model.min() >= energies[:, 0].min() - 1e-10 and model.max() <= energies[:, 12].max() + 1e-10
    part = target.select((0, 4))
    assert np.abs(part.hamiltonian_k() - target.hamiltonian_k()[:, [0, 4]][:, :, [0, 4]]).max() < 1e-14
    assert part.n_orbitals == 2 and np.allclose(part.centres_guess, target.centres_guess[[0, 4]])
    r, _, hop = target.hopping()
    assert np.abs(hop.imag).max() < 1e-10
    assert np.isclose(np.trace(target.occupations((energies < valence_top + 1e-6).astype(float))).real, 8.0)

    for ik, k in enumerate(uniform_kmesh((N_K,) * 3)):
        e_new, c_new = dis.states(k, energies[ik], coeffs[ik])
        s_k = np.asarray(pw.bloch(overlap.reshape(1, -1), k))[0]
        assert np.abs(c_new.conj().T @ s_k @ c_new - np.eye(c_new.shape[1])).max() < 1e-9
        assert np.isclose(e_new[:13].sum(), energies[ik, :13].sum()) and np.abs(e_new[13:] - energies[ik, 13:]).max() == 0.0
        assert np.abs(np.sort(e_new[list(dis.model_bands)]) - model[ik]).max() < 1e-10
        p = dis.probabilities(k, energies[ik], coeffs[ik])
        assert p.min() >= 0.0 and p.max() <= 1.0 + 1e-12 and np.isclose(p.sum(), 8.0)
        assert np.abs(p[:4] - 1.0).max() < 1e-10
        # the subspace does not depend on the phases of the eigenvectors
        phases = np.exp(1j * np.arange(coeffs.shape[2]))
        p_again = dis.probabilities(k, energies[ik], coeffs[ik] * phases[None, :])
        assert np.abs(p_again - p).max() < 1e-10

    plain = response()
    full = plain.polarisation(Q, g_int)
    weighted = plain.polarisation(Q, g_int, exclude_probability=dis.probabilities)
    rotated = response(dis.states)
    full_rotated = rotated.polarisation(Q, g_int)
    disentangled = rotated.polarisation(Q, g_int, exclude_bands=dis.model_bands)
    scale = np.abs(full).max()
    for constrained, total in ((weighted, full), (disentangled, full_rotated)):
        assert np.abs(constrained - constrained.conj().T).max() < 1e-10 * scale
        removed = np.linalg.eigvalsh(total - constrained)  # the model polarisation, negative semi-definite
        assert removed.max() < 1e-8 * scale and removed.min() < -1e-3 * scale
        assert np.linalg.eigvalsh(constrained).max() < 1e-8 * scale
    # both leave the screening by the states outside the model: of the same size, not equal
    assert 0.3 < np.trace(weighted).real / np.trace(disentangled).real < 3.0

    correlated = Disentanglement(
        res.structure, res.basis, pw, overlap, outer, trial, frozen_window=dis.frozen_window, correlated=(0, 4)
    )
    p = correlated.probabilities(np.zeros(3), energies[0], coeffs[0])
    assert np.isclose(p.sum(), 2.0)


def test_refusals(silicon) -> None:
    """Too few bands, too many frozen bands, and combined exclusions are refused."""
    res, pw, overlap, energies, coeffs, trial, g_int, response = silicon
    with pytest.raises(ValueError, match="outer bands"):
        Disentanglement(res.structure, res.basis, pw, overlap, range(6), trial)
    narrow = Disentanglement(res.structure, res.basis, pw, overlap, range(13), trial, window=(-100.0, energies[:, 3].max()))
    with pytest.raises(ValueError, match="usable bands"):
        narrow.subspace(np.zeros(3), energies[0], coeffs[0])
    frozen = Disentanglement(res.structure, res.basis, pw, overlap, range(13), trial, frozen_window=(-100.0, 100.0))
    with pytest.raises(ValueError, match="frozen bands"):
        frozen.subspace(np.zeros(3), energies[0], coeffs[0])
    with pytest.raises(ValueError, match="not both"):
        response().polarisation(Q, g_int, exclude_bands=range(4), exclude_probability=narrow.probabilities)
