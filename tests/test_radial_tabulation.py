"""Tabulation of generated species on the uniform tables of the kernels (D-083).

``generate_species_from_psml`` solves the atom on SIESTA's logarithmic grid and hands the kernels uniform tables. The
tables are cubic splines of the log-grid functions on their own support, the orbitals at most 0.005 Bohr apart and the
neutral-atom tables 0.01 Bohr; the neutral-atom potential is built on the logarithmic grid. Before D-083 the tables were
linear interpolations on 401 points and ``V_H[rho_NA]`` a trapezoid integral on the table, which put the energy 22 meV
per molecule too low for H2O and 96 meV per atom for bcc V. The tolerances below are a few times the measured values;
the old tabulation fails each of the first three tests.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from jax_siesta.core.types import HARTREE_TO_EV
from jax_siesta.integrals.two_center import _eval_st_subset, neutral_atom_self_energy
from jax_siesta.species.basis_grad import ContinuousShell, atom_reference, continuous_species
from jax_siesta.species.pao_generator import (
    NA_TABLE_SPACING_BOHR,
    PAO_TABLE_SPACING_BOHR,
    ShellBasisSpec,
    SpeciesBasisSpec,
    generate_species_from_psml,
)

PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"
# Si and O: valence only; V: 3s and 3p semicore (radii 2.7 and 3.0 Bohr) next to a 4s of 7.3 Bohr
_CASES = (("Si", "DZP"), ("O", "DZP"), ("V", "SZP"))


@pytest.fixture(scope="module")
def tabulations() -> dict[str, tuple]:
    out = {}
    for el, size in _CASES:
        psml = PSEUDOS / f"{el}.psml"
        default = generate_species_from_psml(psml, size)[0]
        fine = generate_species_from_psml(
            psml, size,
            pao_table_spacing_bohr=PAO_TABLE_SPACING_BOHR / 4, na_table_spacing_bohr=NA_TABLE_SPACING_BOHR / 4,
        )[0]  # fmt: skip
        out[el] = (default, fine)
    return out


def _on_site_overlap_and_kinetic(sp) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    """On-site ``S`` and ``T`` of every radial function from the C++ two-centre kernel (Hartree)."""
    vals = np.ascontiguousarray(np.asarray(sp.pao_values, dtype=np.float64))
    n = vals.shape[0]
    idx = np.arange(n, dtype=np.int32)
    m0 = np.zeros(n, dtype=np.int32)
    s, t, _, _ = _eval_st_subset(
        vals.shape[1], np.full(n, float(sp.pao_r[-1])), np.asarray(sp.pao_rcut, dtype=np.float64),
        np.asarray(sp.pao_l, dtype=np.int32), vals, idx, m0, idx, m0, np.zeros((n, 3)),
    )  # fmt: skip
    return s, t


def test_orbital_tables_are_normalised_and_converged(tabulations: dict[str, tuple]) -> None:
    """On-site overlap 1 and kinetic energy independent of the table spacing, through the C++ kernel.

    Measured: |S - 1| at most 2.1e-9 (linear tables on 401 points: 3e-7 to 4.4e-7, independent of the point count);
    T at the default spacing against a four times finer one at most 1.1e-7 Ha (before: 8e-7 for Si and O, 1.6e-5
    for V). The trapezoid norm on the table is 1 to 2e-11.
    """
    for el, (default, fine) in tabulations.items():
        s, t = _on_site_overlap_and_kinetic(default)
        _, t_fine = _on_site_overlap_and_kinetic(fine)
        assert float(np.max(np.abs(s - 1.0))) < 1e-8, el
        assert float(np.max(np.abs(t - t_fine))) < 5e-7, el
        r = np.asarray(default.pao_r)
        assert float(np.diff(r).max()) <= PAO_TABLE_SPACING_BOHR + 1e-12
        for row, rc in zip(np.asarray(default.pao_values), default.pao_rcut, strict=True):
            assert abs(np.trapezoid((row * r) ** 2, r) - 1.0) < 1e-9, el
            assert np.all(row[r >= rc] == 0.0), el


def test_neutral_atom_tables_are_converged(tabulations: dict[str, tuple]) -> None:
    """The one-centre neutral-atom constant from the default tables against tables four times finer.

    It is the most sensitive quantity of the neutral-atom tables (the energy of an isolated atom moves with it).
    Measured: 0.007 (Si), 0.015 (O), 0.070 meV (V). Before D-083: -0.56, -22.9 and -96.5 meV, the errors of the
    total energy of Si, H2O and bcc V of the same tables.
    """
    for el, (default, fine) in tabulations.items():
        d_mev = 1e3 * HARTREE_TO_EV * (neutral_atom_self_energy(default) - neutral_atom_self_energy(fine))
        assert abs(d_mev) < 0.25, (el, d_mev)
        r_na = np.asarray(default.r_grid)
        assert abs(np.trapezoid(4.0 * np.pi * r_na**2 * np.asarray(default.rho_na), r_na) - default.valence_charge) < 1e-10


def test_neutral_atom_potential_ends_at_the_largest_radius(tabulations: dict[str, tuple]) -> None:
    """``V_NA`` is zero from ``rcut_na`` on, and what the cut removes is negligible.

    Beyond the neutral-atom density ``V_NA = V_loc + Z / r``, which for these pseudopotentials is below 2e-6 Ha at the
    largest radius (measured: Si 1e-15, O 2e-6, V 2e-15 Ha). Si DZP with the 3p radius scanned from 6.70 to 6.83 Bohr:
    the energy with and without the cut differs by at most 6 micro-eV; D-075's 1.1 meV per 0.02 Bohr came from the
    synthetic test pseudopotential, whose remainder is 1e-4 Ha there.
    """
    for el, (default, _) in tabulations.items():
        r = np.asarray(default.r_grid)
        v_na = np.asarray(default.v_na)
        assert default.rcut_na == pytest.approx(max(default.pao_rcut))
        assert np.all(v_na[r >= default.rcut_na] == 0.0), el
        assert abs(float(v_na[r < default.rcut_na][-1])) < 1e-5, el


def test_numpy_and_continuous_generators_agree() -> None:
    """At the radii the NumPy generator snaps to, the continuous generator of ``basis_grad`` gives the same tables.

    Si DZP of the preset (soft confinement 20 Ha from 0.9 rc). The two generators solve the radial equation on
    different grids, so they agree to the accuracy of the solvers rather than of the tables. Measured: 1 - overlap of
    the orbitals 9e-10 to 3.6e-7 (the polarisation orbital); ``rho_NA`` 1.0e-5 (peak 0.058); ``V_NA`` 8e-5 Ha below
    0.2 Bohr from the largest radius (the continuous generator tapers it over that width, the NumPy one cuts it);
    ``V_loc`` equal. Si diamond with a displaced atom, 6x6x6 k, 200 Ry: total energies 0.38 meV apart, forces
    2.1e-4 eV/Ang, the same as with the old tables (0.39 meV), so the difference is the solvers' (D-083).
    """
    from scipy.interpolate import CubicSpline

    psml = PSEUDOS / "Si.psml"
    spec = SpeciesBasisSpec(
        symbol="Si",
        shells=(
            ShellBasisSpec(n=3, l=0, n_zeta=2, rc_list=(5.3923, 3.8468), v0_ha=20.0, ri_bohr=4.8531),
            ShellBasisSpec(n=3, l=1, n_zeta=2, rc_list=(6.8440, 4.9521), v0_ha=20.0, ri_bohr=6.1596),
            ShellBasisSpec(n=3, l=2, n_zeta=1, is_polarization=True, polarization_mode="perturbative", parent_l=1),
        ),
        xc="PBE",
    )
    sp_np, diag = generate_species_from_psml(psml, basis_spec=spec, xc="PBE")
    rc = [s["rc_bohr"] for s in diag["shells"]]
    theta = np.array([rc[0], rc[1], 20.0, 4.8531, rc[2], rc[3], 20.0, 6.1596])
    atom = atom_reference(psml, (ContinuousShell(3, 0, 2, 0), ContinuousShell(3, 1, 2, 1)), xc="PBE")
    sp, _ = continuous_species(atom, theta)
    assert sp.pao_l == sp_np.pao_l
    r = np.asarray(sp_np.pao_r)
    for o in range(len(sp.pao_l)):
        a = CubicSpline(np.asarray(sp.pao_r), np.asarray(sp.pao_values[o]))(r)
        b = np.asarray(sp_np.pao_values[o])
        overlap = np.trapezoid(a * b * r**2, r) / np.sqrt(np.trapezoid(a * a * r**2, r) * np.trapezoid(b * b * r**2, r))
        assert overlap > 1.0 - 2e-6, o
    r_na = np.asarray(sp_np.r_grid)

    def on_np_grid(x):  # type: ignore[no-untyped-def]
        return CubicSpline(np.asarray(sp.r_grid), np.asarray(x))(r_na)

    assert float(np.max(np.abs(on_np_grid(sp.rho_na) - np.asarray(sp_np.rho_na)))) < 5e-5
    inner = r_na < max(rc) - 0.2
    assert float(np.max(np.abs(on_np_grid(sp.v_na)[inner] - np.asarray(sp_np.v_na)[inner]))) < 4e-4
    assert float(np.max(np.abs(on_np_grid(sp.v_local)[1:] - np.asarray(sp_np.v_local)[1:]))) < 1e-8


_SI_DZP_FDF = """
SystemLabel si_dzp
NumberOfAtoms 2
NumberOfSpecies 1
%block ChemicalSpeciesLabel
  1 14 Si
%endblock ChemicalSpeciesLabel
LatticeConstant 1.0 Ang
%block LatticeVectors
  0.000000  2.735000  2.735000
  2.735000  0.000000  2.735000
  2.735000  2.735000  0.000000
%endblock LatticeVectors
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies
  0.000000  0.000000  0.000000  1
  1.367500  1.367500  1.367500  1
%endblock AtomicCoordinatesAndAtomicSpecies
PAO.BasisSize DZP
%block Kgrid_Monkhorst_Pack
  6  0  0  0.0
  0  6  0  0.0
  0  0  6  0.0
%endblock Kgrid_Monkhorst_Pack
XC.Functional GGA
XC.Authors PBE
MaxSCFIterations 100
DM.Tolerance 1.e-6
MeshCutoff 200 Ry
ElectronicTemperature 25 meV
"""


@pytest.mark.frozen_reference("si_dzp_generated_basis")
def test_generated_si_dzp_against_siesta(tmp_path: Path, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """The default Si DZP generated by each code from the same PSML, same input: total energy.

    jsiesta is 5.35 meV per cell below SIESTA 5.4.2 (D-092; 4.98 after D-083, 5.25 before). With SIESTA's own ``.ion.xml`` tables the
    difference is 5.19 meV, unchanged by tables two and four times finer: it is in the neutral-atom terms, 5.0 meV
    from the two-centre neutral-atom energy (SIESTA's local charge for the PSML file and the one implied by its
    ``V_NA`` table differ; jsiesta uses one consistent pair, see D-025) and 0.4 meV from SIESTA's printed ``Ena``.
    The tolerance is the measured difference plus 1 meV.
    """
    import jax_siesta as js
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    (tmp_path / "si.fdf").write_text(_SI_DZP_FDF)
    (tmp_path / "Si.psml").write_bytes((PSEUDOS / "Si.psml").read_bytes())
    out = run_siesta_directory(
        tmp_path, "si.fdf", timeout=900, reference="si_dzp_generated_basis", keep_basis=False
    ).read_text()
    e_siesta = float(re.findall(r"siesta:\s+Total =\s+([-+0-9.eE]+)", out)[-1])
    res = js.Calculation.from_fdf(tmp_path / "si.fdf").run()
    diff_mev = 1e3 * (res.energy_ev - e_siesta)
    resid = {"total_energy_mev": abs(diff_mev + 5.35)}
    tol = {"total_energy_mev": 1.0}
    record_residuals(resid, tol)
    assert resid["total_energy_mev"] < tol["total_energy_mev"], diff_mev
