"""Target space, projected localised orbitals and hopping integrals (Stage 3 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

These are identity tests on the valence bands of silicon with four bond orbitals: the model reproduces the bands, the
rotation is unitary and independent of the phases of the eigenvectors, the hopping integrals are real and Hermitian,
and the four orbitals are equivalent. The comparison with published values (SrVO3) is too large for the suite and is
recorded in ``logs/DECISIONS.md`` (D-065).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import (
    PlaneWaveMatrices,
    bands_in_window,
    orbital_index,
    project_target_space,
    uniform_kmesh,
    wigner_seitz_vectors,
)
from jax_siesta.observables.bands import band_states

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
N_K = 4
HA_EV = 27.211386


def _bond_orbitals(basis, structure):
    """sp3 bond orbitals between atom 0 and its four neighbours (atom 1 in four cells)."""
    cell, pos = np.asarray(structure.cell), np.asarray(structure.positions)
    trial = []
    for shift in [(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]:
        bond = pos[1] + cell @ np.array(shift, dtype=float) - pos[0]
        u = bond / np.linalg.norm(bond)
        terms = []
        for atom, sign, where in ((0, 1.0, (0, 0, 0)), (1, -1.0, shift)):
            terms.append((orbital_index(basis, atom, 0, 0), where, 0.5))
            for m, component in ((1, 0), (-1, 1), (0, 2)):  # x, y, z
                terms.append((orbital_index(basis, atom, 1, m), where, sign * 0.5 * np.sqrt(3.0) * u[component]))
        trial.append(terms)
    return trial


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
    h = np.asarray(res.scf_state.h_sparse)[:1]
    energies, coeffs = band_states(h, np.asarray(res.overlap), res.pattern, uniform_kmesh((N_K,) * 3), 1)
    energies, coeffs = np.asarray(energies[0]), np.asarray(coeffs[0])
    trial = _bond_orbitals(res.basis, res.structure)
    target = project_target_space(
        res.structure, res.basis, pw, np.asarray(res.overlap), (N_K,) * 3, energies, coeffs, range(4), trial
    )
    return res, pw, h, energies, coeffs, trial, target


def test_wigner_seitz_vectors() -> None:
    """Weights add up to the number of k-points; the set is inversion symmetric; a cubic 2x2x2 case is known."""
    r, degeneracy = wigner_seitz_vectors(np.eye(3) * 7.0, (2, 2, 2))
    assert len(r) == 27 and np.isclose((1.0 / degeneracy).sum(), 8.0)
    assert sorted(set(degeneracy.tolist())) == [1, 2, 4, 8]
    cell = 5.0 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T
    r, degeneracy = wigner_seitz_vectors(cell, (4, 3, 2))
    assert np.isclose((1.0 / degeneracy).sum(), 24.0)
    assert {tuple(v) for v in r.tolist()} == {tuple(v) for v in (-r).tolist()}


def test_orbital_index_and_window(silicon) -> None:
    """Orbital lookup by atom, l, m and zeta; an energy window gives the bands only when they are separated."""
    res, _, _, energies, *_ = silicon
    basis = res.basis
    i = orbital_index(basis, 1, 1, -1)
    assert (basis.orb_atom[i], basis.orb_l[i], basis.orb_m[i]) == (1, 1, -1)
    with pytest.raises(ValueError):
        orbital_index(basis, 0, 3, 0)
    with pytest.raises(ValueError):
        orbital_index(basis, 0, 0, 0, zeta=2)
    fermi = float(res.scf_state.fermi_level_ha)
    assert bands_in_window(energies, energies.min() - 0.1, fermi) == (0, 1, 2, 3)
    with pytest.raises(ValueError):
        bands_in_window(energies, energies.min() - 0.1, fermi + 0.15)


def test_bands_reproduced_and_symmetries(silicon) -> None:
    """Unitary rotation; bands of the model equal the target bands; real, Hermitian hoppings; filled orbitals."""
    res, _, h, energies, _, _, target = silicon
    t_k = target.rotation
    assert np.abs(np.einsum("kni,knj->kij", t_k.conj(), t_k) - np.eye(4)).max() < 1e-12
    assert target.singular_values.min() > 1.0  # measured 1.22: the bond orbitals span the valence bands well

    r, degeneracy, t = target.hopping()
    assert np.isclose((1.0 / degeneracy).sum(), N_K**3)
    assert np.abs(t.imag).max() < 1e-12  # real trial orbitals and time reversal
    for i, vec in enumerate(r):
        j = np.flatnonzero(np.all(r == -vec, axis=1))[0]
        assert np.abs(t[i] - t[j].conj().T).max() < 1e-12
    assert np.abs(target.interpolate(target.kpoints) - target.energies).max() < 1e-12

    # the four bond orbitals are equivalent: equal on-site energies and equal hoppings between bonds sharing atom 0
    onsite = t[np.flatnonzero(np.all(r == 0, axis=1))[0]].real
    assert np.ptp(np.diag(onsite)) * HA_EV < 2e-3
    assert np.ptp(onsite[~np.eye(4, dtype=bool)]) * HA_EV < 2e-3
    assert -1.5 < onsite[0, 1] * HA_EV < -1.0  # measured -1.25 eV

    occupations = (energies < float(res.scf_state.fermi_level_ha)).astype(float)
    assert np.abs(target.occupations(occupations) - 2.0 * np.eye(4)).max() < 1e-12

    # between the mesh points the model interpolates; measured 0.26 eV at 4x4x4 (0.11 at 6x6x6, 0.05 at 8x8x8)
    shifted = target.kpoints + 0.5 / N_K
    exact, _ = band_states(h, np.asarray(res.overlap), res.pattern, shifted, 1)
    error = np.abs(target.interpolate(shifted) - np.asarray(exact[0])[:, :4]).max() * HA_EV
    assert 0.05 < error < 0.4


def test_gauge_independence_and_errors(silicon) -> None:
    """Random phases of the eigenvectors do not change the rotated states; bad trial sets are refused."""
    res, pw, _, energies, coeffs, trial, target = silicon
    rng = np.random.default_rng(3)
    phases = np.exp(2j * np.pi * rng.random((coeffs.shape[0], 1, coeffs.shape[2])))
    args = (res.structure, res.basis, pw, np.asarray(res.overlap), (N_K,) * 3, energies)
    again = project_target_space(*args, coeffs * phases, range(4), trial)
    assert np.abs(again.coefficients - target.coefficients).max() < 1e-10
    assert np.abs(again.hopping()[2] - target.hopping()[2]).max() < 1e-12
    with pytest.raises(ValueError, match="as many trial orbitals"):
        project_target_space(*args, coeffs, range(4), trial[:3])
    with pytest.raises(ValueError, match="do not span"):
        project_target_space(*args, coeffs, range(4), [trial[0], trial[0], trial[1], trial[2]])


def test_orbitals_on_mesh_centres_and_spreads(silicon) -> None:
    """Norm one on the mesh, centres at the bond centres, four equal spreads, orthogonal to the orbital of a neighbour cell."""
    _, pw, _, _, _, _, target = silicon
    centres, spreads, norms = target.centres_and_spreads(pw)
    assert np.abs(norms - 1.0).max() < 1e-4  # mesh error of the overlap
    assert np.abs(centres - target.centres_guess).max() < 5e-3
    assert np.ptp(spreads) < 5e-3 and 6.0 < spreads.mean() < 8.0  # measured 6.9 Bohr^2 at 4x4x4 (7.7 at 6x6x6)
    w0 = target.orbitals_on_mesh(pw, 0)
    w1 = target.orbitals_on_mesh(pw, 1)
    assert abs(np.vdot(w0, w1)) * pw.dvol < 1e-4
    assert abs(np.vdot(w0, np.roll(w0, 1, axis=0))) * pw.dvol < 1e-4  # the same orbital one lattice vector away
