"""Exact exchange in the local resolution of the identity (``jax_siesta.hfx.local_ri``, ``HFX.Method LocalRI``).

References: the integral kernels against the four-centre engine (itself validated against PySCF, ``test_eri.py``);
the contraction against the dense product of the stored factors; the exchange matrix and the self-consistent
energies against the four-centre route (``Nao2GtoExchange``, validated against PySCF and HONPAS), with the accuracy
budget of the method (1 meV/atom in the energy, 5 meV in the eigenvalues); the lattice sums by the supercell
identity. The external comparison with HONPAS is the gated test at the end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation, make_structure
from jax_siesta.app.errors import InputError
from jax_siesta.core.ffi import ffi_backend_info
from jax_siesta.hfx import LocalRIExchange, Nao2GtoExchange, build_exact_exchange
from jax_siesta.hfx.local_ri import AuxShell, _library, _ShellTable, _three_center_raw, _two_center, auxiliary_basis
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.xc.functional import ExactExchangeSpec, exact_exchange_spec

PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"
HARTREE_EV = 27.211386245988
WATER = (["O", "H", "H"], [[4.0, 4.0, 4.0], [4.757, 4.586, 4.0], [3.243, 4.586, 4.0]])
needs_libxc = pytest.mark.skipif(not ffi_backend_info().get("has_libxc", False), reason="hybrids need Libxc")


def _setup(cell_ang, symbols, positions_ang, basis: str):
    structure = make_structure(np.asarray(cell_ang), symbols, np.asarray(positions_ang))
    calc = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis=basis, xc_functional="PBE", mesh_cutoff_ry=150.0)
    orbitals = PSMLBasisLoader().build_basis(structure, calc.species)
    return structure, orbitals, build_sparse_pattern(structure, orbitals)


def _random_dm(pattern, rng: np.random.Generator, n: int, symmetric: bool) -> np.ndarray:
    raw = rng.standard_normal((n, int(pattern.src_orb.shape[0])))
    return 0.5 * (raw + raw[:, np.asarray(pattern.transpose_edge_idx)]) if symmetric else raw


def test_three_and_two_centre_integrals_against_the_quartet_engine() -> None:
    """``(ab|X)`` and ``(X|Y)`` equal the four-centre integrals with the constant function as the fourth shell.

    The auxiliary kernels pair every auxiliary shell with an s shell of exponent zero; this checks the layout
    (offsets, strides, displacements) and the kernel parameters against ``jsiesta_eri_quartet`` called directly,
    for several angular momenta and the screened, full-range and mixed kernels.
    """
    from test_eri import _eri

    rng = np.random.default_rng(4)
    lib = _library()
    const = (0, np.array([0.0]), np.array([np.sqrt(4.0 * np.pi)]), np.zeros(3))
    orb = [(0, np.array([1.3, 0.4]), np.array([0.7, 0.5])), (1, np.array([0.8]), np.array([1.0])), (2, np.array([0.6, 2.0]), np.array([0.4, -0.3]))]
    aux = [(0, np.array([0.9]), np.array([1.0])), (2, np.array([0.5, 1.7]), np.array([0.6, 0.2])), (4, np.array([1.1]), np.array([1.0]))]
    n_aux_fn = sum(2 * s[0] + 1 for s in aux)
    centres = rng.uniform(-1.5, 1.5, (3, 3))
    for kernel in [(0.0, 0.25, 0.11), (1.0, 0.0, 0.0), (0.2, 0.3, 0.3)]:
        for sa, sb in [(0, 1), (2, 1), (1, 1)]:
            na, nb = 2 * orb[sa][0] + 1, 2 * orb[sb][0] + 1
            out = _three_center_raw(lib, _ShellTable(orb), _ShellTable(aux), np.array([[sa, sb, 0, len(aux)]]), centres.reshape(1, 9),
                                    np.array([0]), np.array([[nb * n_aux_fn, n_aux_fn]]), na * nb * n_aux_fn, kernel)  # fmt: skip
            got = out.reshape(na, nb, n_aux_fn)
            x0 = 0
            for s in aux:
                ref = _eri([(orb[sa][0], orb[sa][1], orb[sa][2], centres[0]), (orb[sb][0], orb[sb][1], orb[sb][2], centres[1]),
                            (s[0], s[1], s[2], centres[2]), const], *kernel)[..., 0]  # fmt: skip
                n_x = 2 * s[0] + 1
                assert np.max(np.abs(got[:, :, x0 : x0 + n_x] - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))
                x0 += n_x
        disp = centres[2] - centres[0]
        blocks, _ = _two_center(lib, _ShellTable(aux), np.array([[0, len(aux), 0, len(aux)]]), disp[None, :], np.array([[n_aux_fn, n_aux_fn]]), kernel)
        v = blocks.reshape(n_aux_fn, n_aux_fn)
        r0 = 0
        for s in aux:
            c0 = 0
            for t in aux:
                ref = _eri([(s[0], s[1], s[2], np.zeros(3)), const, (t[0], t[1], t[2], disp), const], *kernel)[:, 0, :, 0]
                assert np.max(np.abs(v[r0 : r0 + 2 * s[0] + 1, c0 : c0 + 2 * t[0] + 1] - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))
                c0 += 2 * t[0] + 1
            r0 += 2 * s[0] + 1


def test_auxiliary_basis_is_orthonormal_in_the_coulomb_metric() -> None:
    """The auxiliary functions of a species are Coulomb-orthonormal and shrink monotonically with the threshold.

    Definition check of ``auxiliary_basis``: the one-centre Coulomb matrix of the contracted functions is the
    identity in each channel, and a looser threshold gives fewer functions.
    """
    _, orbitals, _ = _setup(np.eye(3) * 8.0, ["O"], [[4.0, 4.0, 4.0]], "DZP")
    from jax_siesta.hfx import fit_species

    shells = tuple(fit_species(orbitals.species[0], 3))
    tight, loose = auxiliary_basis(shells, 1e-5), auxiliary_basis(shells, 1e-2)
    assert sum(2 * a.l + 1 for a in loose) < sum(2 * a.l + 1 for a in tight)
    lib = _library()
    for l_ch in sorted({a.l for a in tight}):
        chan: list[AuxShell] = [a for a in tight if a.l == l_ch]
        table = _ShellTable([(a.l, a.exponents, a.coefficients) for a in chan])
        n = len(chan)
        m = 2 * l_ch + 1
        blocks, _ = _two_center(lib, table, np.array([[0, n, 0, n]]), np.zeros((1, 3)), np.array([[n * m, n * m]]), (1.0, 0.0, 0.0))
        gram = blocks.reshape(n, m, n, m)[:, 0, :, 0]
        assert np.max(np.abs(gram - np.eye(n))) < 1e-8


@pytest.mark.parametrize("symmetric", [True, False], ids=["symmetric", "general"])
def test_contraction_equals_the_dense_factorised_integrals(symmetric: bool) -> None:
    """The blocked contraction equals ``sum_bd P_bd (C V C^T)_{ab,cd}`` built densely from the stored factors.

    Internal identity for the four terms of the contraction, the half weight of the on-site coefficients and the
    split of a general (non-symmetric) density matrix: a water dimer, every orbital pair present, random P.
    """
    cell = np.eye(3) * 12.0
    pos = np.array(WATER[1]) + 2.0
    symbols = WATER[0] * 2
    positions = np.concatenate([pos, pos + np.array([2.9, 0.3, 0.2])])
    structure, orbitals, pattern = _setup(cell, symbols, positions, "SZ")
    ri = LocalRIExchange(structure, orbitals, pattern, ExactExchangeSpec(0.0, 0.25, 0.11), n_gauss=3, prim_tol=0.0)
    n = int(orbitals.n_orb)
    src, dst = np.asarray(pattern.src_orb), np.asarray(pattern.dst_unit_orb)
    assert src.shape[0] == n * n
    off = np.asarray(orbitals.atom_orb_offsets)
    xo = np.concatenate([[0], np.cumsum(ri.n_x)])
    pair_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ri.op_a, ri.op_b))}

    def la(i: int) -> np.ndarray:
        a, b = ri.op_a[i], ri.op_b[i]
        size = ri.n_o[a] * ri.n_o[b] * ri.n_x[a]
        return ri.la_flat[ri.la_off[i] : ri.la_off[i] + size].reshape(ri.n_o[a], ri.n_o[b], ri.n_x[a])

    c = np.zeros((n, n, int(xo[-1])))
    for (a, b), i in pair_of.items():
        sa, sb = slice(off[a], off[a] + ri.n_o[a]), slice(off[b], off[b] + ri.n_o[b])
        c[sa, sb, xo[a] : xo[a + 1]] += la(i)
        c[sa, sb, xo[b] : xo[b + 1]] += la(pair_of[(b, a)]).transpose(1, 0, 2)
    v = np.zeros((int(xo[-1]), int(xo[-1])))
    for q in range(len(ri.pp_a)):
        a, d = ri.pp_a[q], ri.pp_d[q]
        k = ri._idx["pp_v"][q]
        v[xo[a] : xo[a + 1], xo[d] : xo[d + 1]] = ri.v_flat[ri.v_off[k] : ri.v_off[k] + ri.n_x[a] * ri.n_x[d]].reshape(ri.n_x[a], ri.n_x[d])
    p = _random_dm(pattern, np.random.default_rng(1), 1, symmetric)[0]
    p_dense = np.zeros((n, n))
    np.add.at(p_dense, (src, dst), p)
    k_dense = np.einsum("abx,xy,cdy,bd->ac", c, v, c, p_dense, optimize=True)
    k_ri = ri.exchange_matrices(p[None])[0]
    assert np.max(np.abs(k_ri - k_dense[src, dst])) <= 1e-12 * np.max(np.abs(k_dense))


def test_lattice_sums_are_consistent_with_a_supercell() -> None:
    """A translation-invariant density matrix gives the same ``K`` in the unit cell and in a 2x1x1 supercell.

    Independent identity for the periodic bookkeeping (pairs over translations, shared coefficient and kernel
    blocks): a short hydrogen chain where several images contribute. Also symmetry and linearity.
    """
    spec = ExactExchangeSpec(0.0, 0.25, 0.11)
    a = 1.6
    cell = np.diag([a, 3.0 * a, 3.0 * a])
    structure, orbitals, pattern = _setup(cell, ["H"], [[0.1, 0.2, 0.3]], "SZ")
    stage = LocalRIExchange(structure, orbitals, pattern, spec, n_gauss=3)
    rng = np.random.default_rng(11)
    dm = _random_dm(pattern, rng, 2, True)
    k_unit = stage.exchange_matrices(dm)
    t_idx = np.asarray(pattern.transpose_edge_idx)
    scale = np.max(np.abs(k_unit))
    assert np.max(np.abs(k_unit - k_unit[:, t_idx])) <= 1e-12 * scale
    k_sum = stage.exchange_matrices((dm[0] + 0.3 * dm[1])[None, :])[0]
    assert np.max(np.abs(k_sum - (k_unit[0] + 0.3 * k_unit[1]))) <= 1e-12 * scale

    cell2 = np.diag([2.0 * a, 3.0 * a, 3.0 * a])
    structure2, orbitals2, pattern2 = _setup(cell2, ["H", "H"], [[0.1, 0.2, 0.3], [0.1 + a, 0.2, 0.3]], "SZ")
    stage2 = LocalRIExchange(structure2, orbitals2, pattern2, spec, n_gauss=3)
    shifts = np.rint(np.asarray(pattern.cell_shifts)).astype(int)
    unit_edge = {(int(s), int(d), *shifts[int(c)]): e for e, (s, d, c) in enumerate(zip(np.asarray(pattern.src_orb), np.asarray(pattern.dst_unit_orb), np.asarray(pattern.edge_cell_idx)))}
    shifts2 = np.rint(np.asarray(pattern2.cell_shifts)).astype(int)
    src2, dst2, cel2 = (np.asarray(x) for x in (pattern2.src_orb, pattern2.dst_unit_orb, pattern2.edge_cell_idx))
    n_per = int(orbitals.n_orb)
    mapping = np.empty(src2.shape[0], dtype=int)
    for e in range(src2.shape[0]):
        g = shifts2[int(cel2[e])]
        c_src, c_dst = int(src2[e]) // n_per, int(dst2[e]) // n_per
        mapping[e] = unit_edge[(int(src2[e]) % n_per, int(dst2[e]) % n_per, 2 * g[0] + c_dst - c_src, g[1], g[2])]
    k_super = stage2.exchange_matrices(dm[:, mapping])
    assert np.max(np.abs(k_super - k_unit[:, mapping])) <= 1e-10 * scale
    assert stage2.sizes["n_coefficient_blocks"] == stage.sizes["n_coefficient_blocks"]  # shared by displacement


@pytest.fixture(scope="module")
def water_dimer_pbe():
    """A PBE water dimer (DZP): geometry, orbitals, pattern and the self-consistent density matrix."""
    pos = np.array(WATER[1])
    structure = make_structure(np.eye(3) * 12.0, WATER[0] * 2, np.concatenate([pos + 2.0, pos + np.array([4.9, 2.3, 2.2])]))
    res = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="DZP", mesh_cutoff_ry=80.0, xc_functional="PBE").run(
        compute_forces_stress=False
    )
    return res.structure, res.basis, res.pattern, np.asarray(res.scf_state.dm_out)


@needs_libxc
@pytest.mark.parametrize("xc", ["HSE06", "PBE0"])
def test_exchange_of_a_water_dimer_against_the_four_centre_route(water_dimer_pbe, xc: str) -> None:
    """``E_x`` and ``H_x`` of a water dimer (DZP, PBE density matrix) agree with the four-centre route.

    Reference: ``Nao2GtoExchange`` with the same Gaussians and tight screening (validated against PySCF). Budget at
    the default auxiliary thresholds: 1 meV/atom in ``E_x`` and 5 meV in ``H_x``; measured values are on the
    hybrids page (``docs/theory/hybrid_functionals.md``).
    """
    structure, orbitals, pattern, dm = water_dimer_pbe
    spec = exact_exchange_spec(xc)
    four = Nao2GtoExchange(structure, orbitals, pattern, spec, n_gauss=3, screen_tol=1e-11)
    ri = LocalRIExchange(structure, orbitals, pattern, spec, n_gauss=3)
    h4, e4 = four.matrix_and_energy(dm, 1)
    hr, er = ri.matrix_and_energy(dm, 1)
    assert abs(float(e4)) * HARTREE_EV > 5.0
    assert abs(float(er) - float(e4)) * HARTREE_EV * 1e3 / int(structure.n_atoms) < 1.0
    assert np.max(np.abs(np.asarray(hr) - np.asarray(h4))) * HARTREE_EV * 1e3 < 5.0


def _water_scf(method: str, xc: str, **extra):
    structure = make_structure(np.eye(3) * 8.0, *WATER)
    return Calculation.from_structure(
        structure, pseudo_dir=PSEUDOS, basis="SZ", mesh_cutoff_ry=80.0, xc_functional=xc, hfx_n_gauss=3,
        hfx_screen_tol=1e-10, hfx_method=method, **extra,
    ).run(compute_forces_stress=False)  # fmt: skip


@needs_libxc
@pytest.mark.parametrize("xc", ["HSE06", "PBE0"])
def test_self_consistent_water_against_the_four_centre_route(xc: str) -> None:
    """Self-consistent water with both routes: total energy within 1 meV/atom, eigenvalues within 5 meV.

    Reference: the four-centre route (validated against PySCF and HONPAS). Also the bookkeeping of the new route
    in the SCF: the Kohn-Sham and Harris energies agree at convergence, which requires ``dE_x/dP = H_x``.
    """
    four, ri = _water_scf("four_centre", xc), _water_scf("local_ri", xc)
    assert four.converged and ri.converged
    assert ri.energies_ev["exact_exchange"] != four.energies_ev["exact_exchange"]  # two different routes ran
    assert ri.energies_ev["harris"] == pytest.approx(ri.energies_ev["total"], abs=1e-4)
    assert abs(ri.energies_ev["total"] - four.energies_ev["total"]) / 3 < 1e-3
    d_eig = np.asarray(ri.eigenvalues_ev()) - np.asarray(four.eigenvalues_ev())
    assert np.max(np.abs(d_eig)) < 5e-3


@needs_libxc
def test_spin_polarised_oxygen_molecule_against_the_four_centre_route() -> None:
    """Triplet O2 with HSE06 (``nspin = 2``, fixed moment 2): energy within 1 meV/atom, eigenvalues within 5 meV."""
    structure = make_structure(np.eye(3) * 7.0, ["O", "O"], [[3.5, 3.5, 2.9], [3.5, 3.5, 4.1]])
    runs = {
        method: Calculation.from_structure(
            structure, pseudo_dir=PSEUDOS, basis="SZ", mesh_cutoff_ry=80.0, xc_functional="HSE06", hfx_n_gauss=3,
            hfx_screen_tol=1e-10, hfx_method=method, nspin=2, fixed_spin_moment=2.0,
        ).run(compute_forces_stress=False)
        for method in ("four_centre", "local_ri")
    }  # fmt: skip
    four, ri = runs["four_centre"], runs["local_ri"]
    assert four.converged and ri.converged
    assert abs(ri.energies_ev["total"] - four.energies_ev["total"]) / 2 < 1e-3
    assert np.max(np.abs(np.asarray(ri.eigenvalues_ev()) - np.asarray(four.eigenvalues_ev()))) < 5e-3


def test_selection_and_what_is_refused() -> None:
    """``SCFConfig.hfx_method`` selects the route; unknown names and forces with the RI route raise ``InputError``."""
    from dataclasses import replace

    structure, orbitals, pattern = _setup(np.eye(3) * 8.0, *WATER, "SZ")
    calc = Calculation.from_structure(structure, pseudo_dir=PSEUDOS, basis="SZ", xc_functional="HSE06", hfx_n_gauss=3)
    config = calc.config
    assert config.hfx_method == "four_centre"
    stage = build_exact_exchange(structure, orbitals, pattern, replace(config, hfx_method="local_ri"))
    assert isinstance(stage, LocalRIExchange)
    with pytest.raises(InputError, match="hfx_method"):
        build_exact_exchange(structure, orbitals, pattern, replace(config, hfx_method="ri_v"))
    with pytest.raises(InputError, match="Forces and stress"):
        build_exact_exchange(structure, orbitals, pattern, replace(config, hfx_method="local_ri"), forces=True)
    with pytest.raises(InputError, match="Forces and stress"):
        stage.forces_and_strain_derivative(np.zeros((1, stage.n_edges)), 1)


def test_fdf_keys_of_the_local_ri_route(tmp_path: Path) -> None:
    """``HFX.Method``, ``HFX.RI.Threshold`` and ``HFX.RI.ExtraThreshold`` reach ``SCFConfig``; a bad method raises."""
    import shutil

    base = (
        "SystemLabel w\nNumberOfAtoms 1\nNumberOfSpecies 1\n%block ChemicalSpeciesLabel\n 1 1 H\n%endblock ChemicalSpeciesLabel\n"
        "LatticeConstant 6.0 Ang\n%block LatticeVectors\n1 0 0\n0 1 0\n0 0 1\n%endblock LatticeVectors\n"
        "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n 3.0 3.0 3.0 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "XC.functional GGA\nXC.authors HSE06\nPAO.BasisSize SZ\n"
    )
    shutil.copy(PSEUDOS / "H.psml", tmp_path / "H.psml")
    fdf = tmp_path / "in.fdf"
    fdf.write_text(base + "HFX.Method LocalRI\nHFX.RI.Threshold 1e-5\nHFX.RI.ExtraThreshold 0.1\n")
    config = Calculation.from_fdf(fdf).config
    assert (config.hfx_method, config.hfx_ri_threshold, config.hfx_ri_extra_threshold) == ("local_ri", 1e-5, 0.1)
    fdf.write_text(base + "HFX.Method FourCentre\n")
    assert Calculation.from_fdf(fdf).config.hfx_method == "four_centre"
    fdf.write_text(base + "HFX.Method RI-V\n")
    with pytest.raises(InputError, match="HFX.Method"):
        Calculation.from_fdf(fdf)


@needs_libxc
@pytest.mark.external_refs("honpas_bin")
def test_hse06_silicon_with_local_ri_against_honpas(tmp_path: Path) -> None:
    """HSE06 for bulk Si with a displaced atom: the local RI route against HONPAS (four-centre integrals).

    External reference, set up as ``test_hfx_scf.py::test_hse06_silicon_against_honpas`` (same orbitals, same
    Gaussians, D-059): the change from PBE to HSE06 of the total energy and of the band energies, and the
    exact-exchange energy. The tolerances are the measured error of the factorisation for Si (hybrids page), not
    the 1 meV/atom budget, which bulk Si misses.
    """
    import shutil

    from test_hfx_scf import _HONPAS_SI, _honpas_results

    from jax_siesta.hfx import fit_species
    from jax_siesta.testing.siesta_adapter import run_siesta_directory

    n_gauss = 3
    runs = {}
    for name in ("honpas_pbe", "honpas_hse", "jsiesta"):
        (tmp_path / name).mkdir()
        shutil.copy(PSEUDOS / "Si.psml", tmp_path / name / "Si.psml")
    (tmp_path / "honpas_pbe" / "in.fdf").write_text(_HONPAS_SI.format(xc="PBE"))
    run_siesta_directory(tmp_path / "honpas_pbe", "in.fdf", executable_key="honpas_bin", timeout=900)
    runs["honpas_pbe"] = _honpas_results(tmp_path / "honpas_pbe")
    shutil.copy(tmp_path / "honpas_pbe" / "Si.ion.xml", tmp_path / "jsiesta" / "Si.ion.xml")
    species = PSMLBasisLoader().load_species("Si", str(tmp_path / "jsiesta" / "Si.psml"), ion_path=str(tmp_path / "jsiesta" / "Si.ion.xml"))
    lines, zeta = ["%block NAO2GTO", f"Si {len(species.pao_l)}"], {}
    for shell, fit in enumerate(fit_species(species, n_gauss)):
        key = (int(species.pao_n[shell]), fit.l)
        zeta[key] = zeta.get(key, 0) + 1
        lines.append(f"{key[0]} {fit.l} {zeta[key]} {len(fit.exponents)}")
        lines += [f"{a:.16e} {c:.16e}" for a, c in zip(fit.exponents, fit.coefficients)]
    lines += ["%endblock NAO2GTO", "HFX.UseFittedNAOs false", "HFX.FarField false"]
    lines += [f"HFX.{key}Tolerance 1e-8" for key in ("Schwarz", "PairList", "StoreERIs", "FarField")]
    (tmp_path / "honpas_hse" / "in.fdf").write_text(_HONPAS_SI.format(xc="HSE06") + "\n".join(lines) + "\n")
    run_siesta_directory(tmp_path / "honpas_hse", "in.fdf", executable_key="honpas_bin", timeout=3000)
    runs["honpas_hse"] = _honpas_results(tmp_path / "honpas_hse")

    for xc in ("PBE", "HSE06"):
        fdf = tmp_path / "jsiesta" / f"{xc}.fdf"
        fdf.write_text(_HONPAS_SI.format(xc=xc) + f"User.Basis T\nHFX.NumberOfGaussians {n_gauss}\nHFX.Method LocalRI\nJSiesta.ForcesAndStress F\n")
        res = Calculation.from_fdf(fdf).run()
        assert res.converged
        eig = np.asarray(res.eigenvalues_ev()).reshape(-1, res.basis.n_orb)
        runs[f"jsiesta_{xc}"] = {"total": res.energies_ev["total"], "exact_exchange": res.energies_ev["exact_exchange"], "band_min": eig.min(axis=0), "band_max": eig.max(axis=0)}
    j_pbe, j_hse, h_pbe, h_hse = runs["jsiesta_PBE"], runs["jsiesta_HSE06"], runs["honpas_pbe"], runs["honpas_hse"]
    d_ex = j_hse["exact_exchange"] - h_hse["exact_exchange"]
    d_total = (j_hse["total"] - j_pbe["total"]) - (h_hse["total"] - h_pbe["total"])
    d_band = max(float(np.max(np.abs(j_hse[k] - h_hse[k]))) for k in ("band_min", "band_max"))
    print(f"local RI - HONPAS: E_x {d_ex * 1e3:.2f} meV, total (HSE06 - PBE) {d_total * 1e3:.2f} meV, bands {d_band * 1e3:.2f} meV")
    assert h_hse["exact_exchange"] < -5.0
    assert abs(d_ex) < 0.015 and abs(d_total) < 0.015  # per cell of two atoms; measured: see the hybrids page
    assert d_band < 0.02
