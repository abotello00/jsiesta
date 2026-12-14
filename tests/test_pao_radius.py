"""Cut-off radius of an energy shift: widened bracket, no silent default radius (the former 6.0 Bohr fallback)."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest

from jax_siesta.species.pao_generator import (
    ShellBasisSpec,
    SpeciesBasisSpec,
    _energy_shift_radius,
    _make_siesta_log_grid,
    _solve_radial_state,
    generate_species_from_psml,
    orbital_radii_lines,
)

jax.config.update("jax_enable_x64", True)
_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "psml"
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "pseudos"


@pytest.mark.parametrize("root", [0.8, 1.7, 5.0, 13.3, 15.5])
def test_search_finds_roots_inside_and_outside_the_first_bracket(root: float) -> None:
    """A decreasing model shift(rc) with its root below, inside and above [2, 12] Bohr."""
    r = _make_siesta_log_grid(r_max=20.0)[0]
    calls: list[float] = []

    def err(rc: float) -> float:
        calls.append(rc)
        return float(np.exp(-0.5 * rc) - np.exp(-0.5 * root))

    rc = _energy_shift_radius(r, err, -0.1, 0.005, "X", 1, 0)
    assert abs(rc - root) < 2e-4
    assert len(calls) < 40


def test_search_without_a_root_raises() -> None:
    r = _make_siesta_log_grid(r_max=20.0)[0]
    with pytest.raises(ValueError, match=r"Species X, shell 2p \(n=2, l=1\).*no cut-off radius up to 16\.0"):
        _energy_shift_radius(r, lambda rc: float(np.exp(-rc) - np.exp(-18.0)), -0.1, 0.005, "X", 2, 1)
    with pytest.raises(ValueError, match=r"below 0\.5 Bohr"):
        _energy_shift_radius(r, lambda rc: float(np.exp(-rc) - np.exp(-0.3)), -0.1, 0.005, "X", 2, 1)


def test_root_above_12_bohr_is_the_energy_shift_radius() -> None:
    """Fixture H at 0.0005 Ry: the root (13.7 Bohr) lies beyond the former bracket, which gave 6.0 Bohr for it."""
    e_shift = 0.5 * 0.0005
    spec = SpeciesBasisSpec(
        symbol="H", shells=(ShellBasisSpec(n=1, l=0, n_zeta=1, energy_shift_ha=e_shift),), energy_shift_ha=e_shift
    )
    species, diag = generate_species_from_psml(_FIXTURES / "H.psml", basis_spec=spec)
    shell = diag["shells"][0]
    rc = shell["rc_bohr"]
    assert shell["rc_source"] == "energy_shift" and 12.0 < rc < 16.0
    assert species.pao_rcut == (rc,)
    # independent check: the hard-wall eigenvalue at the returned grid point is raised by the energy shift
    tab = diag["atom_tables"]
    r, drdi, a, _ = _make_siesta_log_grid(r_max=20.0)
    np.testing.assert_array_equal(r, tab["r"])
    v, kb = tab["v_loc"] + tab["v_scr"], tab["kb_by_l"].get(0)
    e_free = _solve_radial_state(r, drdi, a, 0, 0, v, len(r) - 1, kb_projs=kb)[0]
    k = int(np.argmin(np.abs(r - rc)))
    rel = [(_solve_radial_state(r, drdi, a, 0, 0, v, k + j, kb_projs=kb)[0] - e_free) / e_shift for j in (-3, 0, 3)]
    assert rel[0] > 1.0 > rel[2]  # the root lies within three grid points of the radius
    assert abs(rel[1] - 1.0) < 0.01


def test_unbound_shell_without_radius_raises() -> None:
    """The fixture Si 3p is not bound in the free atom; it used to get 6.0 Bohr silently."""
    with pytest.raises(ValueError, match=r"Species Si, shell 3p \(n=3, l=1\).*not bound.*PAO\.Basis"):
        generate_species_from_psml(_FIXTURES / "Si.psml", basis_spec="SZ")
    # an explicit radius for that shell is accepted, the bound 3s still takes its radius from the energy shift
    spec = SpeciesBasisSpec(
        symbol="Si", shells=(ShellBasisSpec(n=3, l=0, n_zeta=1), ShellBasisSpec(n=3, l=1, n_zeta=1, rc_list=(6.5,)))
    )
    _, diag = generate_species_from_psml(_FIXTURES / "Si.psml", basis_spec=spec)
    assert [s["rc_source"] for s in diag["shells"]] == ["energy_shift", "explicit"]


def test_radii_lines_of_a_generated_species() -> None:
    species, diag = generate_species_from_psml(_EXAMPLES / "Si.psml", basis_spec="DZP")
    lines = orbital_radii_lines(species)
    assert [ln.split(":")[0] for ln in lines] == ["Si 3s", "Si 3p", "Si 3d"]
    rc_3s = [s["rc_bohr"] for s in diag["shells"] if (s["n"], s["l"]) == (3, 0)]
    assert lines[0].startswith("Si 3s: rc = " + " ".join(f"{x:.4f}" for x in rc_3s) + " Bohr")
    assert [s["rc_source"] for s in diag["shells"] if s["zeta"] == 1] == ["energy_shift", "energy_shift", "parent"]
