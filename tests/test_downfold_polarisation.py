"""Static polarisation and RPA dielectric matrix (Stage 2 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

External reference: ABINIT 10.9.0 for silicon (``tests/fixtures/abinit_rpa``), the same pseudopotential, lattice and
k-mesh; the remaining differences are the basis-set error of the numerical orbitals, and the bounds below pin the
measured values. Identities: hermiticity, sign, time reversal, shift of ``q`` by a reciprocal vector, the long
wavelength limit, and the sign of the completeness correction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import (
    PlaneWaveMatrices,
    StaticResponse,
    inverse_dielectric_matrix,
    plane_wave_vectors,
    symmetrised_dielectric_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
REFERENCE = ROOT / "tests" / "fixtures" / "abinit_rpa" / "si_rpa_reference.npz"


def _silicon(basis: str, n_k: int, mesh_cutoff_ry: float):
    a = 5.43
    cell = a * 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]).T
    structure = make_structure(cell, ["Si", "Si"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a)
    calc = Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis=basis, k_grid=(n_k,) * 3, xc_functional="PBE", mesh_cutoff_ry=mesh_cutoff_ry
    )
    res = calc.run()
    assert res.converged
    return res


def _response(res, n_k: int, **kwargs) -> StaticResponse:
    pw = PlaneWaveMatrices(res.structure, res.basis, res.pattern, res.mesh_shape)
    h = np.asarray(res.scf_state.h_sparse)[0]
    fermi = kwargs.pop("fermi_level_ha", float(res.scf_state.fermi_level_ha))
    return StaticResponse(res.structure, pw, res.pattern, h, np.asarray(res.overlap), (n_k,) * 3, fermi, **kwargs)


@pytest.fixture(scope="module")
def small():
    """Si, SZP basis, 2x2x2 k-points, coarse mesh: enough for the identities."""
    return _silicon("SZP", 2, 60.0)


def test_polarisation_identities(small) -> None:
    """Hermitian, negative, the same with and without time reversal, periodic in ``q``; dielectric matrix >= 1."""
    resp = _response(small, 2)
    cell = small.structure.cell
    assert set(np.round(resp.occupations.sum(axis=1), 12)) == {4.0}
    q = np.array([0.5, 0.0, 0.0])
    g_int, _ = plane_wave_vectors(cell, [0.0, 0.0, 0.0], 2.0)
    p = resp.polarisation(q, g_int)
    assert np.abs(p - p.conj().T).max() < 1e-14
    assert np.linalg.eigvalsh(0.5 * (p + p.conj().T)).max() < 1e-12
    assert np.abs(p - resp.polarisation(q, g_int, time_reversal=False)).max() < 1e-13
    g0 = np.array([0, 1, -1])
    assert np.abs(resp.polarisation(q + g0, g_int - g0) - p).max() < 1e-13
    eps = symmetrised_dielectric_matrix(p, cell, q, g_int)
    assert np.linalg.eigvalsh(0.5 * (eps + eps.conj().T)).min() > 1.0
    inv = inverse_dielectric_matrix(p, cell, q, g_int)
    assert np.abs(inv @ eps - np.eye(len(g_int))).max() < 1e-10
    assert 0.0 < inv[0, 0].real < 1.0


def test_long_wavelength_limit_and_overlap_correction(small) -> None:
    """The limit ``q -> 0`` is stable with the overlap correction and is not without it."""
    resp = _response(small, 2)
    g_int, _ = plane_wave_vectors(small.structure.cell, [0.0, 0.0, 0.0], 2.0)
    eps_a = resp.dielectric_constant(g_int, q_length=1e-3)
    eps_b = resp.dielectric_constant(g_int, q_length=1e-4)
    assert eps_a[0] < eps_a[1] and eps_a[0] > 5.0  # local fields reduce the screening
    assert abs(eps_a[0] / eps_b[0] - 1.0) < 2e-3
    # a cubic crystal: the same along another direction
    assert abs(resp.dielectric_constant(g_int, direction=(1.0, 0.0, 0.0), q_length=1e-3)[0] / eps_a[0] - 1.0) < 2e-3
    # without the correction the mesh error of the overlap, divided by |q|, takes over
    raw = resp.dielectric_constant(g_int, q_length=1e-5, correct_overlap="none")
    assert abs(raw[0] / eps_a[0] - 1.0) > 0.05


def test_partial_occupations_and_closure_sign(small) -> None:
    """Fractional occupations (both time-reversal paths agree); the completeness correction only adds screening."""
    cell = small.structure.cell
    g_int, _ = plane_wave_vectors(cell, [0.0, 0.0, 0.0], 2.0)
    q = np.array([0.5, 0.5, 0.0])
    resp = _response(small, 2)
    hot = _response(small, 2, fermi_level_ha=float(resp.energies[:, 3].max()) - 0.01, temperature_ha=0.02)
    partial = (hot.occupations > 1e-6) & (hot.occupations < 1.0 - 1e-6)
    assert partial.sum() > 4
    p_hot = hot.polarisation(q, g_int)
    assert np.abs(p_hot - hot.polarisation(q, g_int, time_reversal=False)).max() < 1e-13
    assert np.linalg.eigvalsh(0.5 * (p_hot + p_hot.conj().T)).max() < 1e-12

    p = resp.polarisation(q, g_int)
    extra = resp.polarisation(q, g_int, closure=True) - p
    assert np.abs(extra - extra.conj().T).max() < 1e-14
    assert np.linalg.eigvalsh(0.5 * (extra + extra.conj().T)).max() < 1e-12
    assert np.abs(extra).max() > 1e-4  # an SZP basis misses a visible part of the screening
    with pytest.raises(ValueError):
        resp.polarisation(q, g_int, closure=True, time_reversal=False)


def test_silicon_dielectric_matrix_against_abinit() -> None:
    """Si DZP, 4x4x4 k: dielectric constant and one finite ``q`` against ABINIT; bounds are the measured basis error."""
    ref = np.load(REFERENCE)
    res = _silicon("DZP", 4, 100.0)
    resp = _response(res, 4)
    cell = res.structure.cell
    g_int, _ = plane_wave_vectors(cell, [0.0, 0.0, 0.0], 6.0)
    assert len(g_int) == 181  # the product basis of the reference
    pos = np.array([np.flatnonzero(np.all(g_int == g, axis=1))[0] for g in ref["k4_g"]])

    with_lf, without_lf = resp.dielectric_constant(g_int)
    # measured: 21.29 and 23.50 against 22.08 and 24.27 (3.6 and 3.1 % low: the basis lacks f functions)
    assert abs(with_lf / ref["k4_eps_macro"][2] - 0.9642) < 0.004
    assert abs(without_lf / ref["k4_eps_macro_no_local_fields"][2] - 0.9685) < 0.004

    iq = 1  # q = (1/4, 0, 0)
    q, em1_ref = ref["k4_q"][iq], ref["k4_epsm1"][iq]
    screening_ref = 1.0 - np.diag(em1_ref).real
    errors = {}
    for closure in (False, True):
        em1 = inverse_dielectric_matrix(resp.polarisation(q, g_int, closure=closure), cell, q, g_int)[np.ix_(pos, pos)]
        # the index order of ABINIT's file is (G, G'): off the diagonal the transposed comparison is several times worse
        off = ~np.eye(len(pos), dtype=bool)
        assert np.abs(em1 - em1_ref)[off].max() < 0.5 * np.abs(em1 - em1_ref.T)[off].max()
        rel = np.abs((1.0 - np.diag(em1).real) - screening_ref) / screening_ref
        errors[closure] = (abs(em1[0, 0].real / em1_ref[0, 0].real - 1.0), rel[1:].max())
    # measured: head 2.3 % -> 1.5 %; screening of the other plane waves 18.5 % -> 3.5 %
    assert errors[False][0] < 0.03 and 0.12 < errors[False][1] < 0.22
    assert errors[True][0] < 0.02 and errors[True][1] < 0.05

    # imaginary frequencies (ABINIT with contour-deformation frequencies 0.3 and 3 Ha, ``scr_k4_imfreq.abi``)
    ref_w = np.load(REFERENCE.with_name("si_rpa_imfreq_reference.npz"))
    assert np.abs(ref_w["k4_epsm1"][:, 0] - ref["k4_epsm1"]).max() < 1e-7 and np.all(ref_w["k4_g"] == ref["k4_g"])
    for iw, bound_without, bound_with in ((2, (0.20, 0.30), 0.045), (4, (0.40, 0.55), 0.065)):
        omega = float(ref_w["k4_frequencies_ha"][iw])
        em1_ref = ref_w["k4_epsm1"][iq, iw]
        screening_ref = 1.0 - np.diag(em1_ref).real
        for closure in (False, True):
            p = resp.polarisation(q, g_int, closure=closure, frequency_ha=omega)
            em1 = inverse_dielectric_matrix(p, cell, q, g_int)[np.ix_(pos, pos)]
            rel = (np.abs((1.0 - np.diag(em1).real) - screening_ref) / screening_ref)[1:].max()
            # measured without closure 25.0 % (0.3 Ha) and 47.2 % (3 Ha): the states missing in the basis carry
            # the high-frequency response; with closure 3.4 % and 5.3 %
            assert (rel < bound_with) if closure else (bound_without[0] < rel < bound_without[1])
            assert abs(em1[0, 0].real - em1_ref[0, 0].real) < 0.005
