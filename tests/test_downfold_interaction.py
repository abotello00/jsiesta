"""Coulomb integrals between localised orbitals (Stage 4 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

Independent references: the analytic self-interaction of a Gaussian charge (the Coulomb sum and its singular term)
and the radial Slater integral of one hydrogen orbital in a box (the pair densities and the bare integral). The rest
are identities on silicon: the symmetry mapping of the screening matrices against direct calculations (including a
glide operation and time reversal), the symmetry-reduced sum against the sum over all wavevectors, the bare limit, and
the constrained polarisation. The comparison with published values (SrVO3) is recorded in ``logs/DECISIONS.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.core.types import SCFConfig
from jax_siesta.downfold import (
    PairDensities,
    PlaneWaveMatrices,
    ScreeningMatrix,
    StaticResponse,
    coulomb_integrals,
    kanamori_parameters,
    map_screening_matrix,
    orbital_index,
    pair_densities,
    pair_matrix_elements_from_mesh,
    plane_wave_vectors,
    project_target_space,
    reduce_wavevectors,
    screening_matrix,
    singular_term_weight,
    uniform_kmesh,
)
from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.observables.bands import band_states
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.symmetry.spacegroup import extract_space_group

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
N_K = 2
CUTOFF = 2.5


def test_gaussian_charge_and_singular_term() -> None:
    """Self-interaction of a Gaussian charge, ``sqrt(2 a / pi)``: the sum with its singular term converges to it."""
    cell, a = np.eye(3) * 6.0, 1.0
    exact = np.sqrt(2.0 * a / np.pi)
    errors = []
    for n_k in (2, 4):
        m_int, q = plane_wave_vectors(cell * n_k, [0.0, 0.0, 0.0], 40.0)
        rho = np.exp(-np.sum(q * q, axis=1) / (4.0 * a)).astype(np.complex128).reshape(1, 1, -1)
        densities = PairDensities(cell=cell, k_divisions=(n_k,) * 3, m_int=m_int, values=rho)
        value = coulomb_integrals(densities, [[0, 0, 0]])[0, 0, 0, 0, 0].real
        other = coulomb_integrals(densities, [[0, 0, 0]], alpha=0.25)[0, 0, 0, 0, 0].real
        assert abs(value - other) < 1e-10  # independent of the width of the auxiliary function
        without = value - 4.0 * np.pi * singular_term_weight(cell, (n_k,) * 3)
        assert abs(without - exact) > 0.1  # the singular term is 15 to 30 % of the value here
        errors.append(abs(value - exact))
    # measured 3.6e-3 and 4.5e-4: the remainder decreases as the inverse volume of the supercell
    assert errors[0] < 5e-3 and errors[1] < 6e-4 and errors[1] < errors[0] / 6.0


def test_hydrogen_orbital_against_radial_slater_integral() -> None:
    """One H orbital in a box: the bare ``(00|00)`` equals the radial integral ``F0`` of the orbital density."""
    box = 6.5
    structure = make_structure(np.eye(3) * box, ["H"], np.array([[0.2, 0.1, 0.3]]))
    calc = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="PBE", mesh_cutoff_ry=150.0)
    basis = PSMLBasisLoader().build_basis(structure, calc.species)
    pattern = build_sparse_pattern(structure, basis)
    overlap = np.asarray(TwoCenterEvaluator().evaluate(structure, basis, pattern, calc.config).overlap)
    assert basis.n_orb == 1
    pw = PlaneWaveMatrices(structure, basis, pattern, (36, 36, 36))
    divisions = (2, 2, 2)
    energies, coeffs = band_states(overlap[None, :], overlap, pattern, uniform_kmesh(divisions), 1)
    target = project_target_space(
        structure, basis, pw, overlap, divisions, np.asarray(energies[0]), np.asarray(coeffs[0]), [0], [0]
    )
    densities = pair_densities(target, pw, 30.0)
    value = coulomb_integrals(densities, [[0, 0, 0]])[0, 0, 0, 0, 0].real

    species = basis.species[0]
    r = np.asarray(species.pao_r)
    density = np.asarray(species.pao_values)[0] ** 2 * r**2
    assert abs(np.trapezoid(density, r) - 1.0) < 1e-3
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(r))])  # charge inside r
    over_r = density / np.maximum(r, 1e-12)
    outer = np.trapezoid(over_r, r) - np.concatenate([[0.0], np.cumsum(0.5 * (over_r[1:] + over_r[:-1]) * np.diff(r))])
    slater = np.trapezoid(density * (inner / np.maximum(r, 1e-12) + outer), r)
    # measured 0.62947 against 0.62897 Ha (8e-4): mesh quadrature and the remainder of the singular term
    assert abs(value / slater - 1.0) < 5e-3


@pytest.fixture(scope="module")
def silicon():
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T
    structure = make_structure(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a)
    calc = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZP", k_grid=(N_K,) * 3, xc_functional="PBE", mesh_cutoff_ry=60.0
    )
    res = calc.run()
    assert res.converged
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[0]
    response = StaticResponse(
        res.structure, pw, res.pattern, h, np.asarray(res.overlap), (N_K,) * 3, float(res.scf_state.fermi_level_ha)
    )
    cell, pos = np.asarray(res.structure.cell), np.asarray(res.structure.positions)
    trial = []
    for shift in [(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]:
        bond = pos[1] + cell @ np.array(shift, dtype=float) - pos[0]
        u = bond / np.linalg.norm(bond)
        terms = []
        for atom, sign, where in ((0, 1.0, (0, 0, 0)), (1, -1.0, shift)):
            terms.append((orbital_index(res.basis, atom, 0, 0), where, 0.5))
            for m, component in ((1, 0), (-1, 1), (0, 2)):
                terms.append((orbital_index(res.basis, atom, 1, m), where, sign * 0.5 * np.sqrt(3.0) * u[component]))
        trial.append(terms)
    target = project_target_space(
        res.structure, res.basis, pw, np.asarray(res.overlap), (N_K,) * 3, response.energies, response.coefficients,
        range(4), trial,
    )  # fmt: skip
    group = extract_space_group(res.structure, SCFConfig())
    return res, pw, response, target, group


def test_pair_densities_against_matrix_elements(silicon) -> None:
    """The Fourier coefficients of the orbital products equal the k average of the matrix elements of the rotated states."""
    _, pw, response, target, _ = silicon
    densities = pair_densities(target, pw, 12.0)
    assert np.abs(densities.values[:, :, 0] - np.eye(4)).max() < 1e-4  # mesh error of the overlap
    q_int = np.array([1, 0, 1])
    g_int = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 1], [1, 1, -1]])
    n = np.asarray(target.k_divisions)
    reference = np.zeros((4, 4, len(g_int)), dtype=np.complex128)
    for ik, k in enumerate(target.kpoints):
        idx = np.mod(np.round(k * n).astype(int) + q_int, n)
        jk = (idx[0] * n[1] + idx[1]) * n[2] + idx[2]
        m = pair_matrix_elements_from_mesh(
            pw.states_on_mesh(k, target.coefficients[ik]), pw.states_on_mesh(k + q_int / n, target.coefficients[jk]),
            q_int / n, g_int, pw.mesh_shape, pw.dvol,
        )  # fmt: skip
        reference += m.transpose(1, 2, 0) / len(target.kpoints)
    pos = densities.lookup(q_int, g_int)
    assert np.all(pos >= 0) and densities.lookup(q_int, [[40, 0, 0]])[0] == -1
    assert np.abs(densities.values[:, :, pos] - reference).max() < 1e-12
    with pytest.raises(ValueError, match="exceeds"):
        pair_densities(target, pw, 500.0)


def test_symmetry_mapping_of_screening_matrices(silicon) -> None:
    """Mapped matrices equal directly computed ones, for symmorphic and glide operations and for time reversal."""
    res, _, response, _, group = silicon
    cell = res.structure.cell
    q_int, source, op, reverse = reduce_wavevectors((N_K,) * 3, group.rotations_frac)
    irreducible = np.unique(source)
    assert len(q_int) == 8 and len(irreducible) == 3  # Gamma, L, X
    assert np.all(source[irreducible] == irreducible)
    direct = [screening_matrix(response, q, CUTOFF, closure=False) for q in q_int]
    seen_glide = False
    for j in range(len(q_int)):
        translation = group.translations_frac[op[j]]
        seen_glide |= bool(np.abs(translation - np.round(translation)).max() > 0.1)
        mapped = map_screening_matrix(
            direct[source[j]], q_int[j], (N_K,) * 3, cell, CUTOFF, group.rotations_frac[op[j]], translation, bool(reverse[j])
        )
        assert np.array_equal(mapped.g_int, direct[j].g_int)
        if j != 0:  # at q = 0 the matrix belongs to one direction of the small wavevector
            assert np.abs(mapped.matrix - direct[j].matrix).max() < 1e-4  # mesh error of the symmetry (3e-5 at 60 Ry)
    # a glide operation applied to a general wavevector of the 2x2x2 mesh (the reduction above may not pick one)
    glides = np.flatnonzero(np.abs(group.translations_frac - np.round(group.translations_frac)).max(axis=1) > 0.1)
    w = group.rotations_frac[glides[0]]
    image = np.mod(np.rint(np.linalg.inv(w.astype(float)).T).astype(int) @ q_int[1], N_K)
    j = int(np.flatnonzero(np.all(q_int == image, axis=1))[0])
    mapped = map_screening_matrix(direct[1], q_int[j], (N_K,) * 3, cell, CUTOFF, w, group.translations_frac[glides[0]], False)
    assert np.abs(mapped.matrix - direct[j].matrix).max() < 1e-4
    assert seen_glide or len(glides) > 0
    # time reversal alone: -q is q on this mesh, so the map is the complex conjugate with G -> -G
    conj = map_screening_matrix(direct[3], q_int[3], (N_K,) * 3, cell, CUTOFF, np.eye(3, dtype=int), np.zeros(3), True)
    assert np.abs(conj.matrix - direct[3].matrix).max() < 1e-4
    with pytest.raises(ValueError, match="does not take"):
        map_screening_matrix(direct[1], q_int[2], (N_K,) * 3, cell, CUTOFF, np.eye(3, dtype=int), np.zeros(3), False)


def test_coulomb_integrals_limits_and_symmetry_reduction(silicon) -> None:
    """Bare limit, Hermitian symmetry, screening lowers the integrals, reduced sum equals the sum over all wavevectors."""
    res, pw, response, target, group = silicon
    cell = res.structure.cell
    densities = pair_densities(target, pw, 12.0)
    r_list = np.array([[0, 0, 0], [1, 0, 0]])
    bare = coulomb_integrals(densities, r_list)
    assert np.abs(bare - np.conj(bare.transpose(0, 2, 1, 4, 3))).max() < 1e-12
    u, u_inter, j_hund = kanamori_parameters(bare[0])
    assert u > u_inter > j_hund > 0.0
    assert np.ptp(np.einsum("iiii->i", bare[0]).real) < 1e-4 * u  # four equivalent bond orbitals

    q_int, source, op, reverse = reduce_wavevectors((N_K,) * 3, group.rotations_frac)
    zero = [ScreeningMatrix(q, *(lambda g: (g, np.zeros((len(g), len(g)))))(plane_wave_vectors(cell, q / N_K, CUTOFF)[0])) for q in q_int]
    assert np.abs(coulomb_integrals(densities, r_list, zero) - bare).max() < 1e-14
    with pytest.raises(ValueError, match="one screening matrix per wavevector"):
        coulomb_integrals(densities, r_list, zero[:3])

    direct = [screening_matrix(response, q, CUTOFF, closure=False) for q in q_int]
    full = coulomb_integrals(densities, r_list, direct)
    reduced = [
        map_screening_matrix(
            direct[source[j]], q_int[j], (N_K,) * 3, cell, CUTOFF, group.rotations_frac[op[j]],
            group.translations_frac[op[j]], bool(reverse[j]),
        )
        for j in range(len(q_int))
    ]  # fmt: skip
    assert np.abs(coulomb_integrals(densities, r_list, reduced) - full).max() < 1e-5
    assert np.abs(full - np.conj(full.transpose(0, 2, 1, 4, 3))).max() < 1e-5
    screened_u = kanamori_parameters(full[0])[0]
    assert 0.1 * u < screened_u < 0.5 * u  # measured: about a quarter of the bare value on this coarse mesh


def test_constrained_polarisation(silicon) -> None:
    """Excluding every band removes the polarisation; excluding filled bands changes nothing; a mixed set removes weight."""
    res, _, response, _, _ = silicon
    q = np.array([0.5, 0.0, 0.0])
    g_int, _ = plane_wave_vectors(res.structure.cell, q, CUTOFF)
    p = response.polarisation(q, g_int)
    n_bands = response.energies.shape[1]
    assert np.abs(response.polarisation(q, g_int, exclude_bands=range(n_bands))).max() < 1e-14
    assert np.abs(response.polarisation(q, g_int, exclude_bands=range(4)) - p).max() < 1e-14
    p_rest = response.polarisation(q, g_int, exclude_bands=range(2, 6))
    removed = np.linalg.eigvalsh(p - p_rest)  # the polarisation of the transitions inside the set: negative
    assert removed.min() < -1e-4 and removed.max() < 1e-10
