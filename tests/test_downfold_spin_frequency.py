"""Spin-polarised screening and imaginary frequencies (Stage 7 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

Identities: a non-magnetic crystal computed with two spin channels gives the interaction of the unpolarised
calculation; a triplet molecule gives spin-dependent orbitals with a common screening; the polarisation at an
imaginary frequency is continuous at zero, decreases monotonically and falls as the inverse square of the frequency.
The external reference for the frequency dependence (ABINIT, silicon) is in ``tests/test_downfold_polarisation.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import (
    PlaneWaveMatrices,
    StaticResponse,
    coulomb_integrals,
    orbital_index,
    pair_densities,
    plane_wave_vectors,
    project_target_space,
    reduce_wavevectors,
    screening_matrix,
    uniform_kmesh,
)
from jax_siesta.observables.bands import band_states

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
N_K = 2
CUTOFF = 2.5


def _silicon(nspin: int):
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    structure = make_structure(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a)
    calc = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZP", k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=60.0, nspin=nspin
    )
    res = calc.run()
    assert res.converged
    return res


def _channels(res, divisions, bands, trial):
    """Response and pair densities of every spin channel; ``bands`` is a set of bands or a function of the energies."""
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)
    overlap = np.asarray(res.overlap)
    fermi = float(res.scf_state.fermi_level_ha)
    out = []
    for spin in range(h.shape[0]):
        response = StaticResponse(
            res.structure, pw, res.pattern, h[spin], overlap, divisions, fermi, spin_degeneracy=2.0 / h.shape[0]
        )
        energies, coeffs = band_states(h[spin : spin + 1], overlap, res.pattern, uniform_kmesh(divisions), 1)
        chosen = bands(np.asarray(energies[0])) if callable(bands) else bands
        target = project_target_space(
            res.structure, res.basis, pw, overlap, divisions, np.asarray(energies[0]), np.asarray(coeffs[0]), chosen, trial
        )
        out.append((response, pair_densities(target, pw, 12.0), chosen))
    return out


@pytest.fixture(scope="module")
def silicon():
    return _silicon(1)


def test_spin_degenerate_limit(silicon) -> None:
    """Two equal spin channels with degeneracy one give the interaction of the unpolarised calculation."""
    divisions = (N_K,) * 3
    bands = range(4)
    q_int, *_ = reduce_wavevectors(divisions)
    results = {}
    for nspin, res in ((1, silicon), (2, _silicon(2))):
        # bond orbitals would be the physical choice; four atomic orbitals of one atom span the valence bands too
        trial = [orbital_index(res.basis, 0, ell, m) for ell, m in ((0, 0), (1, -1), (1, 0), (1, 1))]
        channels = _channels(res, divisions, bands, trial)
        assert len(channels) == nspin
        responses = [c[0] for c in channels]
        screening = [
            screening_matrix(responses if nspin == 2 else responses[0], q, CUTOFF, exclude_bands=[bands] * 2 if nspin == 2 else bands)
            for q in q_int
        ]
        integrals = [
            coulomb_integrals(channels[0][1], [[0, 0, 0]], screening, densities_right=channels[s][1])[0] for s in range(nspin)
        ]
        results[nspin] = (screening, integrals)
    scale = np.abs(results[1][0][0].matrix).max()
    for x1, x2 in zip(results[1][0], results[2][0], strict=True):
        assert np.abs(x1.matrix - x2.matrix).max() < 1e-5 * scale
    u = results[1][1][0]
    for other in results[2][1]:  # same spin and opposite spin
        diag = np.einsum("iijj->ij", other).real
        assert np.abs(diag - np.einsum("iijj->ij", u).real).max() < 1e-5
    assert np.einsum("iiii->i", u).real.min() > 0.05


def test_triplet_molecule_spin_resolved_interaction() -> None:
    """O2 triplet: the two spin channels have different orbitals and share the screening."""
    box = 5.5
    positions = np.array([[0.0, 0.0, -0.605], [0.0, 0.0, 0.605]]) + box / 2
    structure = make_structure(np.eye(3) * box, ["O", "O"], positions, initial_moments=[1.0, 1.0])
    res = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="DZ", k_grid=(1, 1, 1), xc_functional="PBE", mesh_cutoff_ry=80.0, nspin=2
    ).run()
    assert res.converged and abs(abs(float(np.asarray(res.observables.total_spin_moment)[2])) - 2.0) < 1e-3
    divisions = (1, 1, 1)
    # bonding and antibonding pi orbitals. The antibonding pair (bands 5 and 6) is filled in the majority channel
    # only, so the transitions inside the target space are those of the minority channel. The bonding pair is the
    # degenerate one among the bands 2 to 4; its position differs between the channels.
    def pi_bands(energies):
        first = 2 if abs(energies[0, 2] - energies[0, 3]) < 1e-6 else 3
        assert abs(energies[0, first] - energies[0, first + 1]) < 1e-6
        return (first, first + 1, 5, 6)

    trial = [orbital_index(res.basis, atom, 1, m) for atom in (0, 1) for m in (1, -1)]
    channels = _channels(res, divisions, pi_bands, trial)
    channels.sort(key=lambda c: -c[0].occupations[0, 5:7].sum())  # majority first
    (up, rho_up, bands_up), (down, rho_down, bands_down) = channels
    bands = [bands_up, bands_down]
    assert up.occupations[0, 5:7].sum() == 2.0 and down.occupations[0, 5:7].sum() == 0.0

    both = screening_matrix([up, down], (0, 0, 0), CUTOFF, exclude_bands=bands, closure=False)
    full = screening_matrix([up, down], (0, 0, 0), CUTOFF, closure=False)
    one = screening_matrix(up, (0, 0, 0), CUTOFF, exclude_bands=bands_up, closure=False)
    assert np.abs(both.matrix - both.matrix.conj().T).max() < 1e-10
    # body of the screening (the head belongs to the small wavevector): more channels and more transitions screen more
    trace = [np.trace(x.matrix[1:, 1:]).real for x in (one, both, full)]
    assert trace[2] < trace[1] < trace[0] < 0.0

    r = [[0, 0, 0]]
    bare = {
        (a, b): coulomb_integrals(da, r, densities_right=db)[0]
        for a, da in (("u", rho_up), ("d", rho_down))
        for b, db in (("u", rho_up), ("d", rho_down))
    }
    screened = {
        (a, b): coulomb_integrals(da, r, [both], densities_right=db)[0]
        for a, da in (("u", rho_up), ("d", rho_down))
        for b, db in (("u", rho_up), ("d", rho_down))
    }
    assert np.abs(bare["u", "u"] - coulomb_integrals(rho_up, r)[0]).max() < 1e-14
    for table, tolerance in ((bare, 1e-10), (screened, 2e-3)):
        # (ij|W|kl) = (kl|W|ij) for a static interaction, also between different spins. For the screened one it
        # holds to first order in the small wavevector that stands for q = 0 (measured 3.4e-4 Ha of 0.75)
        assert np.abs(table["u", "d"] - table["d", "u"].transpose(2, 3, 0, 1)).max() < tolerance
        direct = {key: np.einsum("iijj->ij", value).real for key, value in table.items()}
        assert all(value.min() > 0.0 for value in direct.values())
        # the two pi orbitals are equivalent in each channel
        for value in direct.values():
            assert abs(value[0, 0] - value[1, 1]) < 1e-6
    u_bare = {key: np.einsum("iiii->i", value).real[0] for key, value in bare.items()}
    u_scr = {key: np.einsum("iiii->i", value).real[0] for key, value in screened.items()}
    # the orbitals of the two channels differ: so do their interactions, and the mixed one lies between them
    assert abs(u_bare["u", "u"] - u_bare["d", "d"]) > 1e-4
    low, high = sorted((u_bare["u", "u"], u_bare["d", "d"]))
    assert low - 1e-6 < u_bare["u", "d"] < high + 1e-6
    assert all(u_scr[key] < u_bare[key] for key in u_bare)

    with pytest.raises(ValueError, match="per response"):
        screening_matrix([up, down], (0, 0, 0), CUTOFF, exclude_bands=[bands_up])


def test_imaginary_frequency_identities(silicon) -> None:
    """Continuity at zero, monotonic decrease, inverse-square tail, and the interaction between static and bare."""
    res = silicon
    divisions = (N_K,) * 3
    bands = range(4)
    trial = [orbital_index(res.basis, 0, ell, m) for ell, m in ((0, 0), (1, -1), (1, 0), (1, 1))]
    ((response, densities, _),) = _channels(res, divisions, bands, trial)
    q = np.array([0.5, 0.0, 0.0])
    g_int, _ = plane_wave_vectors(res.structure.cell, q, CUTOFF)
    for closure in (False, True):
        static = response.polarisation(q, g_int, closure=closure)
        scale = np.abs(static).max()
        assert np.abs(response.polarisation(q, g_int, closure=closure, frequency_ha=1e-5) - static).max() < 1e-6 * scale
        previous = static
        for omega in (0.2, 1.0, 5.0):
            p = response.polarisation(q, g_int, closure=closure, frequency_ha=omega)
            assert np.abs(p - p.conj().T).max() < 1e-12 * scale
            assert np.linalg.eigvalsh(p).max() < 1e-10 * scale
            assert np.linalg.eigvalsh(p - previous).min() > -1e-10 * scale  # weaker at higher frequency
            previous = p
        far = [response.polarisation(q, g_int, closure=closure, frequency_ha=w) for w in (40.0, 80.0)]
        assert abs(np.trace(far[0]).real / np.trace(far[1]).real - 4.0) < 0.05
    with pytest.raises(ValueError, match="frequency"):
        response.polarisation(q, g_int, frequency_ha=-1.0)
    with pytest.raises(ValueError, match="frequency"):
        response.polarisation(q, g_int, frequency_ha=1.0, time_reversal=False)

    q_int, *_ = reduce_wavevectors(divisions)
    bare = np.einsum("iiii->i", coulomb_integrals(densities, [[0, 0, 0]])[0]).real.mean()
    values = []
    for omega in (0.0, 0.5, 3.0, 50.0):
        screening = [screening_matrix(response, qi, CUTOFF, exclude_bands=None, frequency_ha=omega) for qi in q_int]
        values.append(np.einsum("iiii->i", coulomb_integrals(densities, [[0, 0, 0]], screening)[0]).real.mean())
    # W(i omega) of the full RPA rises from the static value to the bare interaction
    assert values[0] < values[1] < values[2] < values[3] < bare
    assert bare - values[3] < 0.01 * bare and values[0] < 0.8 * bare
