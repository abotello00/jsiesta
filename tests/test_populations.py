"""Mulliken and Hirshfeld populations of a converged state (``jax_siesta.observables.populations``).

Self-consistency checks on the smallest systems: H2O (DZ, 80 Ry, Gamma), Si (2 atoms, SZ, 2x2x2) and the H atom
spin polarised (nspin 2) and non-collinear (nspin 4). The populations are compared with an independent
evaluation from the eigenvectors, with the electron count, with the symmetry of the system and with the
existing spin-moment code. No SIESTA reference numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import jax_siesta as js
from jax_siesta.core.types import HARTREE_TO_EV
from jax_siesta.observables import band_states
from jax_siesta.observables.dos import bloch_overlap, mulliken_state_weights
from jax_siesta.observables.populations import orbital_labels

REPO_ROOT = Path(__file__).resolve().parent.parent
PSEUDOS = REPO_ROOT / "examples" / "pseudos"


def _h2o() -> js.Structure:
    return js.make_structure(
        np.eye(3) * 6.0, ["O", "H", "H"], [[3.0, 3.0, 3.0], [3.757, 3.586, 3.0], [2.243, 3.586, 3.0]]
    )


@pytest.fixture(scope="module")
def h2o() -> js.Results:
    calc = js.Calculation.from_structure(_h2o(), PSEUDOS, basis="DZ", xc_functional="PBE", mesh_cutoff_ry=80.0)
    return calc.run(compute_forces_stress=False)


@pytest.fixture(scope="module")
def si() -> js.Results:
    st = js.make_structure(
        np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * 5.43, ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], fractional=True,
    )
    calc = js.Calculation.from_structure(st, PSEUDOS, basis="SZ", k_grid=(2, 2, 2), mesh_cutoff_ry=60.0)
    return calc.run(compute_forces_stress=False)


def _h_atom(nspin: int, moment: list[float]) -> js.Results:
    st = js.make_structure(np.eye(3) * 6.0, ["H"], [[3.0, 3.0, 3.0]])
    calc = js.Calculation.from_structure(
        st, PSEUDOS, basis="SZ", xc_functional="LDA", mesh_cutoff_ry=80.0, nspin=nspin, initial_moments=[moment]
    )
    return calc.run(compute_forces_stress=False)


def _occupations(res: js.Results, energies_ha: np.ndarray) -> np.ndarray:
    kt = res.config.electronic_temp_ha
    x = (energies_ha - res.fermi_level_ev / HARTREE_TO_EV) / kt
    return 1.0 / (1.0 + np.exp(np.clip(x, -500, 500)))


def _populations_from_eigenvectors(res: js.Results) -> np.ndarray:
    """q_mu = sum_k w_k sum_n s f_nk Re[c* (S(k) c)]_mu: the Mulliken charge of the eigenstates (nspin 1)."""
    kpts = np.asarray(res.kmesh.kpoints_frac)
    w = np.asarray(res.kmesh.weights) / np.sum(res.kmesh.weights)
    e, c = band_states(res.scf_state.h_sparse, res.overlap, res.pattern, kpts, res.config.nspin)
    e, c = np.asarray(e), np.asarray(c)
    s_k = bloch_overlap(res.overlap, res.pattern, kpts)
    q = np.zeros(res.pattern.n_orb)
    for ik in range(len(kpts)):
        f = _occupations(res, e[0, ik])
        q += 2.0 * w[ik] * mulliken_state_weights(c[0, ik], s_k[ik], 1)[0] @ f
    return q


def test_h2o_mulliken_sums_signs_and_agrees_with_eigenvector_projection(h2o: js.Results) -> None:
    """Populations sum to N; O negative, the two H equal and positive; equal to the eigenvector projection."""
    pop = h2o.mulliken()
    assert pop.n_electrons == pytest.approx(8.0, abs=1e-6)
    q = pop.atom_charges
    assert q.sum() == pytest.approx(0.0, abs=1e-6)
    assert q[0] < -0.2 and q[1] > 0.1 and q[1] == pytest.approx(q[2], abs=1e-6)
    # independent route: occupied eigenvectors at Gamma projected with S
    np.testing.assert_allclose(pop.orbital_populations, _populations_from_eigenvectors(h2o), atol=1e-6)
    # orbitals grouped: O 2s + 2p x DZ = 8 orbitals, H 1s x DZ = 2 orbitals each
    labels = orbital_labels(h2o.basis)
    assert labels["atom"].count(0) == 8 and labels["atom"].count(1) == 2
    shells = pop.shells()
    assert sum(s["population"] for s in shells) == pytest.approx(8.0, abs=1e-6)
    for ia in range(3):
        assert sum(s["population"] for s in shells if s["atom"] == ia) == pytest.approx(
            pop.atom_populations[ia], abs=1e-12
        )
    assert {(s["atom"], s["n"], s["l"], s["zeta"]) for s in shells if s["atom"] == 0} == {
        (0, 2, 0, 1), (0, 2, 0, 2), (0, 2, 1, 1), (0, 2, 1, 2)
    }
    names = pop.orbital_names()
    assert names[0].startswith("2s") and any(n.startswith("2p") for n in names)
    # cached in run() and JSON-serialisable
    assert h2o.info["mulliken"] is pop
    d = json.loads(json.dumps(pop.to_dict()))
    assert len(d["orbitals"]) == 12 and d["atom_charges"][0] == pytest.approx(q[0])
    rec = h2o.to_dict()
    assert rec["mulliken"]["atom_charges"] == pytest.approx(list(q))


def test_h2o_overlap_populations_add_up_and_hirshfeld_is_consistent(h2o: js.Results) -> None:
    """Bond populations sum to Tr[DS]; O-H bonds equal and positive; Hirshfeld sums to the mesh integral."""
    bonds = h2o.overlap_populations()
    assert sum(b["population"] for b in bonds) == pytest.approx(h2o.mulliken().n_electrons, abs=1e-10)
    oh = [b for b in bonds if {b["atom_i"], b["atom_j"]} in ({0, 1}, {0, 2}) and tuple(b["shift"]) == (0, 0, 0)]
    assert len(oh) == 2 and oh[0]["population"] > 0.2
    assert oh[0]["population"] == pytest.approx(oh[1]["population"], abs=1e-6)
    assert oh[0]["distance_bohr"] == pytest.approx(0.9578 / 0.529177210903, rel=1e-3)

    hir = h2o.hirshfeld()
    assert hir.atom_populations.sum() == pytest.approx(hir.density_integral, abs=1e-10)
    assert hir.density_integral == pytest.approx(8.0, abs=2e-2)
    q = hir.atom_charges
    assert q[0] < 0.0 and q[1] > 0.0 and q[1] == pytest.approx(q[2], abs=1e-4)
    # Hirshfeld charges are smaller than Mulliken's for water (the usual ordering)
    assert abs(q[0]) < abs(h2o.mulliken().atom_charges[0])


def test_si_equivalent_atoms_are_neutral_and_k_projection_agrees(si: js.Results) -> None:
    """Both Si atoms neutral (equivalent by inversion); Mulliken = k-sum of eigenvector projections."""
    pop = si.mulliken()
    np.testing.assert_allclose(pop.atom_charges, [0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(pop.orbital_populations, _populations_from_eigenvectors(si), atol=1e-6)
    shells = {(s["atom"], s["l"]): s["population"] for s in pop.shells()}
    assert 1.0 < shells[(0, 0)] < 2.0 and 2.0 < shells[(0, 1)] < 3.0
    assert shells[(0, 0)] + shells[(0, 1)] == pytest.approx(4.0, abs=1e-4)


@pytest.mark.parametrize("nspin", [2, 4])
def test_spin_polarised_h_atom_moments_match_spin_moment_code(nspin: int) -> None:
    """Mulliken moments equal Results.atomic_spin_moments (the forces-module code) and the total moment is 1."""
    theta, phi = np.radians(90.0), np.radians(45.0)
    direction = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    res = _h_atom(nspin, [1.0] if nspin == 2 else direction)
    pop = res.mulliken()
    np.testing.assert_allclose(pop.atom_moments, res.atomic_spin_moments, atol=1e-10)
    np.testing.assert_allclose(pop.atom_moments.sum(axis=0), res.spin_moment, atol=1e-10)
    assert np.linalg.norm(pop.atom_moments[0]) == pytest.approx(1.0, abs=1e-3)
    assert pop.n_electrons == pytest.approx(1.0, abs=1e-6)
    if nspin == 2:
        ud = pop.orbital_spin_populations
        np.testing.assert_allclose(ud.sum(axis=1), pop.orbital_populations, atol=1e-12)
        assert ud[0, 0] == pytest.approx(1.0, abs=1e-3) and ud[0, 1] == pytest.approx(0.0, abs=1e-3)
    else:
        # the moment stays along the initial direction
        m = pop.atom_moments[0] / np.linalg.norm(pop.atom_moments[0])
        np.testing.assert_allclose(m, direction, atol=1e-3)
    hir = res.hirshfeld()
    assert hir.atom_populations[0] == pytest.approx(1.0, abs=2e-2)
    np.testing.assert_allclose(hir.atom_moments[0], pop.atom_moments[0], atol=2e-2)
