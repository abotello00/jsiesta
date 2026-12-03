"""Charge self-consistency with a solver of the down-folded model (``jax_siesta/downfold/charge.py``).

No many-body solver is needed for these identities. The sparse density matrix rebuilt from the Bloch states equals
the one of the SCF cycle. A change of the occupations with zero trace conserves the charge. And the cycle itself is
tested with a "solver" whose answer is known: Fermi-Dirac occupations of the model bands at another temperature. The
fixed point of the cycle run at the temperature ``T1`` must then be the ordinary calculation at ``T2``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.downfold import correlated_subspace, read_occupation_change, sparse_from_bloch

h5py = pytest.importorskip("h5py")

ROOT = Path(__file__).resolve().parents[1]
PSEUDOS = ROOT / "examples" / "pseudos"
T1, T2 = 0.01, 0.04  # Hartree


def _hydrogen(temperature: float) -> Calculation:
    """Simple cubic hydrogen, one orbital per cell: one half-filled band."""
    structure = make_structure(np.eye(3) * 2.4, ["H"], [[0.0, 0.0, 0.0]])
    return Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZ", k_grid=(4, 4, 4), xc_functional="PBE", mesh_cutoff_ry=80.0,
        electronic_temp_ha=temperature, d_tol=1e-8, h_tol_ha=1e-8,
    )


def _occupations_at(energies: np.ndarray, temperature: float, n_per_spin: float) -> np.ndarray:
    """Fermi-Dirac occupations of one spin with the chemical potential that gives ``n_per_spin`` per k-point."""
    fermi = lambda mu: 1.0 / (1.0 + np.exp(np.clip((energies - mu) / temperature, -500.0, 500.0)))  # noqa: E731
    mu = brentq(lambda m: fermi(m).mean() * energies.shape[1] - n_per_spin, energies.min() - 1.0, energies.max() + 1.0, xtol=1e-14)
    return fermi(mu)


def test_cycle_with_a_known_answer(tmp_path: Path) -> None:
    """Occupations of another temperature as the answer of the solver: the fixed point is the calculation at that temperature."""
    calc = _hydrogen(T1)
    reference = _hydrogen(T2).run()
    res = calc.run()
    assert res.converged and reference.converged
    d_ref = np.asarray(reference.scf_state.dm_out)
    start = np.abs(np.asarray(res.scf_state.dm_out) - d_ref).max()
    assert start > 1e-3  # the two temperatures give different density matrices

    history = []
    for iteration in range(8):
        sub = correlated_subspace(res, [(0, 0, 0)], bands=(0,))
        if iteration == 0:
            # the density matrix of the SCF cycle, rebuilt from the states of the subspace (here all states)
            a = sub.target.coefficients
            rebuilt = 2.0 * sparse_from_bloch(np.einsum("kmi,kij,knj->kmn", a, sub.occupations_k, a.conj()), sub.target.kpoints, sub.pattern)
            assert np.abs(rebuilt.imag).max() < 1e-12 and np.abs(rebuilt.real - np.asarray(res.scf_state.dm_out)[0]).max() < 1e-10
            assert np.isclose(sub.n_electrons, 1.0, atol=1e-10)
            sub.write(tmp_path / "sub.h5")
            with h5py.File(tmp_path / "sub.h5", "r") as f:
                h_k = f["h_k"][..., 0] + 1j * f["h_k"][..., 1]
                assert np.allclose(h_k[:, 0, 0].real, sub.target.energies[:, 0] * 27.211386, atol=1e-8)
                assert np.isclose(f["n_electrons"][()], 1.0) and np.isclose(f["temperature"][()], T1 * 27.211386)
        # the "solver": the model bands occupied at the temperature T2 with the same number of electrons
        energies = np.linalg.eigvalsh(sub.target.hamiltonian_k())
        new = _occupations_at(energies, T2, 0.5)[:, :, None]
        delta = new - sub.occupations_k
        assert abs(delta.sum()) < 1e-10
        with h5py.File(tmp_path / "out.h5", "w") as f:
            f["delta_n_k"] = delta.astype(np.complex128)
        correction = sub.density_matrix_correction(read_occupation_change(tmp_path / "out.h5"))
        # the charge of the crystal is conserved
        assert abs(np.sum(correction[0] * np.asarray(res.overlap))) < 1e-10
        res = calc.run(dm_correction=correction, initial_dm=np.asarray(res.scf_state.dm_out))
        assert res.converged
        history.append(np.abs(np.asarray(res.scf_state.dm_out) - d_ref).max())
        if history[-1] < 1e-6:
            break
    # measured: the difference is 0.097 at the start, 1.1e-4 after one cycle and 5.6e-8 after two
    assert history[-1] < 1e-6 < start, history
    assert np.abs(np.asarray(res.scf_state.h_sparse) - np.asarray(reference.scf_state.h_sparse)).max() < 1e-5
    # the Kohn-Sham energy is a functional of the density matrix: equal; the free energy contains the entropy of T1
    assert abs(res.energy_ev - reference.energy_ev) < 1e-4
    assert np.isclose(np.sum(np.asarray(res.scf_state.dm_out)[0] * np.asarray(res.overlap)), 1.0, atol=1e-8)

    with pytest.raises(ValueError, match="shape"):
        sub.density_matrix_correction(np.zeros((3, 1, 1)))
    odd = np.zeros_like(sub.occupations_k)
    odd[1] = 0.1  # one k-point without its partner -k: not time-reversal symmetric
    odd[2] = -0.1
    with pytest.raises(ValueError, match="time-reversal"):
        sub.density_matrix_correction(odd)
