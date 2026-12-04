"""Tests of the basis assessment helpers (D-078): equation-of-state fit and band comparison.

The fit and the comparison are tested on constructed data; the drivers on bulk Si with a small basis, where the
pressure of the fitted equation of state is compared with the pressure from the stress tensor (an independent
route to the same derivative).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.app import (
    band_energies_on,
    birch_murnaghan,
    compare_bands,
    equation_of_state,
    fit_equation_of_state,
)
from jax_siesta.app.assessment import EV_PER_ANG3_TO_GPA
from jax_siesta.core.types import SCFConfig

_PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"


def test_fit_recovers_a_birch_murnaghan_curve() -> None:
    """Energies generated from the formula give back its four parameters."""
    vol = np.linspace(34.0, 48.0, 9)
    ene = birch_murnaghan(vol, -230.0, 40.9, 88.0 / EV_PER_ANG3_TO_GPA, 4.3)
    eos = fit_equation_of_state(vol, ene)
    assert abs(eos.e0_ev + 230.0) < 1e-7 and abs(eos.v0_ang3 - 40.9) < 1e-6
    assert abs(eos.b0_gpa - 88.0) < 1e-4 and abs(eos.bp - 4.3) < 1e-5 and eos.residual_mev < 1e-5
    assert abs(float(eos.energy_ev(40.9)) + 230.0) < 1e-7
    with pytest.raises(ValueError):
        fit_equation_of_state(vol[:4], ene[:4])


def test_compare_bands_alignment_window_and_refusals() -> None:
    """A rigid shift gives zero deviation; a change inside the window is counted, one outside is not."""
    k = np.linspace(0.0, 1.0, 11)
    ref = np.stack([-12.0 + k, -3.0 + 2.0 * k, -1.0 * k, 1.0 + k, 4.5 + 3.0 * k, 20.0 + k], axis=1)  # 3 occupied bands
    same = compare_bands(ref + 7.3, ref, n_electrons=6.0)
    assert same.rms_ev < 1e-12 and abs(same.reference_gap_ev - 1.0) < 1e-12 and abs(same.fermi_ev - 0.5) < 1e-12
    # window: |E - 0.5| <= 5 -> band 1 (11 values), band 2 (11), band 3 (11), band 4 where 4.5 + 3k <= 5.5 (4 values)
    assert same.n_values == 37
    moved = ref.copy()
    moved[:, 3] += 0.1  # conduction band inside the window
    moved[:, 0] += 5.0  # deep band outside the window
    cmp = compare_bands(moved, ref, n_electrons=6.0)
    assert abs(cmp.rms_ev - 0.1 * np.sqrt(11 / 37)) < 1e-12 and abs(cmp.max_ev - 0.1) < 1e-12
    assert abs(cmp.gap_ev - 1.1) < 1e-12
    with pytest.raises(ValueError, match="beyond"):
        compare_bands(ref[:, :4], ref, n_electrons=6.0)  # the window needs band 5, which is missing
    with pytest.raises(ValueError, match="more bands"):
        compare_bands(ref, ref[:, :5], n_electrons=6.0)  # the highest reference band is inside the window
    metal = ref.copy()
    metal[:, 3] -= 1.5
    with pytest.raises(NotImplementedError):
        compare_bands(ref, metal, n_electrons=6.0)


def test_equation_of_state_pressure_agrees_with_the_stress() -> None:
    """Si, DZP, 4x4x4 k-points: -dE/dV of the fitted curve against the pressure of the stress tensor at the central volume."""
    a = 5.43
    cell = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    structure = js.make_structure(cell, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]], fractional=True)
    config = SCFConfig(nspin=1, xc_functional="PBE", mesh_cutoff_ry=100.0, use_symmetry=True)
    calc = js.Calculation.from_structure(structure, _PSEUDOS, basis="DZP", xc_functional="PBE", mesh_cutoff_ry=100.0)
    scales = (0.96, 0.98, 1.0, 1.02, 1.04)
    eos = equation_of_state(structure, calc.species, config, (4, 4, 4), scales)
    assert eos.volumes_ang3.shape == (5,) and abs(eos.volumes_ang3[2] - a**3 / 4.0) < 1e-6
    assert 5.4 < (4.0 * eos.v0_ang3) ** (1.0 / 3.0) < 5.6 and 70.0 < eos.b0_gpa < 110.0
    res = js.Calculation(structure, calc.species, config, (4, 4, 4)).run()
    h = 1e-3 * eos.volumes_ang3[2]
    p_fit = -(eos.energy_ev(eos.volumes_ang3[2] + h) - eos.energy_ev(eos.volumes_ang3[2] - h)) / (2.0 * h) * EV_PER_ANG3_TO_GPA
    assert abs(p_fit - res.pressure_gpa) < 0.5, (p_fit, res.pressure_gpa)

    kpts = np.asarray(res.kmesh.kpoints_frac)
    bands, n_electrons = band_energies_on(structure, calc.species, config, (4, 4, 4), kpts)
    assert n_electrons == 8.0 and np.allclose(bands, np.asarray(res.eigenvalues_ev())[0], atol=1e-6)
    assert compare_bands(bands, bands + 1.0, n_electrons, window_ev=3.0).rms_ev < 1e-12
