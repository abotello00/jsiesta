"""Layers (Stage 6 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``): truncated Coulomb interaction.

Independent references: the analytic self-interaction of a Gaussian charge and the interaction of two Gaussian
charges, which the truncated sum with its singular term must reach for any cell height. Identity on graphene (SZ
basis): with the truncated interaction the bare and the constrained-RPA interaction of the ``pz`` model do not
depend on the height of the cell, and without it they do. The comparison with published graphene values is too
large for the suite and is recorded in ``logs/DECISIONS.md`` (D-068).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.downfold import (
    Disentanglement,
    PairDensities,
    PlaneWaveMatrices,
    ScreeningMatrix,
    StaticResponse,
    coulomb_integrals,
    coulomb_kernel,
    map_screening_matrix,
    orbital_index,
    pair_densities,
    plane_wave_vectors,
    reduce_wavevectors,
    screening_matrix,
    singular_term_weight,
)
from jax_siesta.symmetry.spacegroup import extract_space_group

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
HA_EV = 27.211386
N_K = 4
CUTOFF = 2.0


def test_truncated_kernel() -> None:
    """Limits of the truncated interaction and its refusal of an oblique normal."""
    height = 20.0
    cell = np.array([[4.0, 2.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, height]])
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 3))
    q[:, 2] = 2.0 * np.pi / height * rng.integers(-5, 6, size=50)
    plain = coulomb_kernel(cell, q)
    assert np.allclose(plain, 4.0 * np.pi / np.sum(q * q, axis=1))
    cut = coulomb_kernel(cell, q, truncation=2)
    assert cut.min() >= 0.0 and np.all(cut <= 2.0 * plain + 1e-12)
    small = np.array([[1e-4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0 * np.pi / height], [0.0, 0.0, 4.0 * np.pi / height]])
    v = coulomb_kernel(cell, small, truncation=2)
    # expansion in q L / 2, with the next term pi L^3 q / 12
    assert abs(v[0] - (2.0 * np.pi * height / 1e-4 - 0.5 * np.pi * height**2 + np.pi * height**3 * 1e-4 / 12.0)) < 1e-3
    assert v[1] == 0.0 and np.isclose(v[2], 8.0 * np.pi / small[2, 2] ** 2) and abs(v[3]) < 1e-12
    oblique = cell.copy()
    oblique[0, 2] = 1.0
    with pytest.raises(ValueError, match="perpendicular"):
        coulomb_kernel(oblique, q, truncation=2)
    with pytest.raises(ValueError, match="one division"):
        singular_term_weight(cell, (2, 2, 2), truncation=2)


def test_gaussian_charges_in_a_layer_cell() -> None:
    """An isolated Gaussian charge and a pair of them: the truncated sum does not depend on the cell height."""
    a, side = 1.0, 5.0
    exact = np.array([np.sqrt(2.0 * a / np.pi), erf(side * np.sqrt(a / 2.0)) / side])
    values = {}
    for height in (8.0, 12.0):
        cell = np.diag([side, side, height])
        for n_k in (4, 8):
            divisions = (n_k, n_k, 1)
            m_int, q = plane_wave_vectors(cell * np.array(divisions)[None, :], [0.0, 0.0, 0.0], 40.0)
            rho = np.exp(-np.sum(q * q, axis=1) / (4.0 * a)).astype(np.complex128).reshape(1, 1, -1)
            densities = PairDensities(cell=cell, k_divisions=divisions, m_int=m_int, values=rho)
            r = [[0, 0, 0], [1, 0, 0]]
            values[height, n_k] = coulomb_integrals(densities, r, truncation=2)[:, 0, 0, 0, 0].real
            if n_k == 8:
                periodic = coulomb_integrals(densities, r)[:, 0, 0, 0, 0].real
                # measured 4.9e-4 and 3.3e-4 for the two heights: without truncation the layers interact
                assert abs(periodic[0] - exact[0]) > 2e-4
    for n_k, bound in ((4, (1e-3, 8e-3)), (8, (1.2e-4, 1e-3))):
        # measured -7.2e-4, 6.9e-3 and -8.8e-5, 8.1e-4: the remainder is the interaction with the periodic images
        # in the plane, which decreases with the size of the supercell
        assert abs(values[8.0, n_k][0] - exact[0]) < bound[0] and abs(values[8.0, n_k][1] - exact[1]) < bound[1]
        assert np.abs(values[8.0, n_k] - values[12.0, n_k]).max() < 5e-6


@pytest.fixture(scope="module")
def graphene():
    a = 2.47
    out = {}
    for height in (9.0, 12.0):
        cell = np.array([[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, height]])  # rows
        positions = np.array([(cell[0] + cell[1]) / 3.0, 2.0 * (cell[0] + cell[1]) / 3.0])
        structure = make_structure(cell, ["C", "C"], positions)
        calc = Calculation.from_structure(
            structure, pseudo_dir=PSEUDOS, basis="SZ", k_grid=(6, 6, 1), xc_functional="PBE", mesh_cutoff_ry=100.0
        )
        res = calc.run()
        assert res.converged
        out[height] = res
    return out


def _pz_interaction(res, truncation):
    """Bare and constrained-RPA on-site and nearest-neighbour interaction of the ``pz`` model, in eV."""
    divisions = (N_K, N_K, 1)
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[:1]
    overlap = np.asarray(res.overlap)
    fermi = float(res.scf_state.fermi_level_ha)
    trial = [orbital_index(res.basis, atom, 1, 0) for atom in (0, 1)]
    dis = Disentanglement(
        res.structure, res.basis, pw, overlap, range(res.basis.n_orb), trial, min_projection=1e-6
    )
    plain = StaticResponse(res.structure, pw, res.pattern, h, overlap, divisions, fermi)
    target = dis.target_space(divisions, plain.energies, plain.coefficients)
    response = StaticResponse(res.structure, pw, res.pattern, h, overlap, divisions, fermi, state_transform=dis.states)
    group = extract_space_group(res.structure, SCFConfig())
    q_int, source, operation, reverse = reduce_wavevectors(divisions, group.rotations_frac)
    known = {
        int(i): screening_matrix(response, q_int[i], CUTOFF, exclude_bands=dis.model_bands, truncation=truncation)
        for i in np.unique(source)
    }
    screening = [
        map_screening_matrix(
            known[int(source[j])], q_int[j], divisions, res.structure.cell, CUTOFF,
            group.rotations_frac[operation[j]], group.translations_frac[operation[j]], bool(reverse[j]),
        )
        for j in range(len(q_int))
    ]
    densities = pair_densities(target, pw, 12.0)
    r = [[0, 0, 0]]
    bare = coulomb_integrals(densities, r, truncation=truncation)[0].real * HA_EV
    screened = coulomb_integrals(densities, r, screening, truncation=truncation)[0].real * HA_EV
    pick = lambda u: np.array([u[0, 0, 0, 0], u[0, 0, 1, 1]])  # noqa: E731
    return dis, plain, target, known[0], pick(bare), pick(screened)


def test_graphene_pz_interaction_is_independent_of_the_vacuum(graphene) -> None:
    """With the truncated interaction two cell heights give the same model; without it they do not."""
    results = {(height, trunc): _pz_interaction(res, trunc) for height, res in graphene.items() for trunc in (2, None)}
    dis, plain, target, head, bare, screened = results[9.0, 2]
    # the two bands with a pz component are the model, whatever their position among the other bands
    assert target.rotation.shape[1:] == (graphene[9.0].basis.n_orb, 2)
    model = np.linalg.eigvalsh(target.hamiltonian_k())
    for ik in range(model.shape[0]):
        distance = np.abs(model[ik][:, None] - plain.energies[ik][None, :]).min(axis=1)
        assert distance.max() < 1e-9
    assert np.isclose(np.trace(target.occupations(plain.occupations)).real, 1.0 * 2, atol=1e-6)

    bare_other, screened_other = results[12.0, 2][4:]
    assert np.abs(bare - bare_other).max() < 5e-3
    assert np.abs(screened - screened_other).max() < 2e-2
    assert np.all(screened < bare) and np.all(screened > 0.3 * bare)
    # a layer does not screen at long wavelength: the head of the inverse dielectric matrix tends to one
    assert 0.97 < 1.0 + head.matrix[0, 0].real < 1.0 and head.small_q > 0.0
    # without truncation the periodic images screen, and the result depends on the height
    periodic = [results[height, None] for height in (9.0, 12.0)]
    assert 1.0 + periodic[0][3].matrix[0, 0].real < 0.9
    assert np.abs(periodic[0][5] - periodic[1][5]).max() > 5.0 * np.abs(screened - screened_other).max()


def test_refusals(graphene) -> None:
    """A wavevector out of the plane, a mesh along the normal and a head without its wavevector are refused."""
    res = graphene[9.0]
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[:1]
    fermi = float(res.scf_state.fermi_level_ha)
    response = StaticResponse(res.structure, pw, res.pattern, h, np.asarray(res.overlap), (2, 2, 2), fermi)
    with pytest.raises(ValueError, match="plane of the layer"):
        screening_matrix(response, (0, 0, 1), CUTOFF, truncation=2)
    cell = np.asarray(res.structure.cell)
    m_int, q = plane_wave_vectors(cell * np.array([2, 2, 1])[None, :], [0.0, 0.0, 0.0], 4.0)
    rho = np.exp(-np.sum(q * q, axis=1)).astype(np.complex128).reshape(1, 1, -1)
    densities = PairDensities(cell=cell, k_divisions=(2, 2, 1), m_int=m_int, values=rho)
    q_int, *_ = reduce_wavevectors((2, 2, 1))
    screening = []
    for qi in q_int:
        g_int, _ = plane_wave_vectors(cell, qi / np.array([2, 2, 1]), 1.0)
        screening.append(ScreeningMatrix(q_int=qi, g_int=g_int, matrix=np.zeros((len(g_int),) * 2, dtype=np.complex128)))
    with pytest.raises(ValueError, match="small wavevector"):
        coulomb_integrals(densities, [[0, 0, 0]], screening, truncation=2)
    plain = coulomb_integrals(densities, [[0, 0, 0]], truncation=2)
    screening[0] = ScreeningMatrix(screening[0].q_int, screening[0].g_int, screening[0].matrix, small_q=1e-3)
    assert np.abs(coulomb_integrals(densities, [[0, 0, 0]], screening, truncation=2) - plain).max() < 1e-14
