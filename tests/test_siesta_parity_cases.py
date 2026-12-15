r"""SIESTA 5.4.2 parity for more elements and bonding types, with SIESTA's basis, against frozen references.

Each case runs in SIESTA (live when ``siesta_bin`` is configured, otherwise replayed from
``tests/fixtures/references/siesta/<case>.json``) and in jsiesta with the ``.ion.xml`` tables SIESTA wrote (``User.Basis T``)
on SIESTA's mesh, so the comparison isolates the Hamiltonian, the energy terms, forces and stress from the basis
generation. Compared: total and free energy, the components (kinetic, non-local, Hartree ``DUscf``, exchange and
correlation, neutral atom ``Ena + DEna - Eions``), Fermi level (metals only; in a gap it is arbitrary), forces with
a displaced atom, static stress, eigenvalues at SIESTA's k-points, spin moment (O2), Mulliken charges (SrO).

The tolerances come from the residuals measured on 2026-12-14 (SIESTA 5.4.2, GNU, serial; jsiesta of the same
day): ``_MEASURED`` holds the residuals measured again on 2026-12-15 after jsiesta's on-site kinetic elements became
the radial integral (D-088), ``_TOL`` the bounds with the rule and the analysis of the large ones (the neutral-atom
pair term of D-025 and D-083, SIESTA's tabulated kinetic energy). The V forces and diagonal stress are kept at
SIESTA's looser level by a strict xfail: SIESTA's forces there are not the derivative of its energy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jax_siesta.app.calculation import Calculation
from jax_siesta.core.types import BOHR_TO_ANGSTROM
from jax_siesta.testing.frozen_refs import parse_siesta_text
from jax_siesta.testing.siesta_adapter import run_siesta_directory

PSEUDOS = Path(__file__).resolve().parents[1] / "examples" / "pseudos"

_COMMON = """XC.Functional GGA
XC.Authors PBE
SCF.DM.Tolerance 1e-6
SCF.H.Tolerance 1e-5 eV
MaxSCFIterations 200
WriteMullikenPop 1
"""


def _fdf(label: str, species: list[tuple[int, str]], lattice: str, coords: str, extra: str) -> str:
    """Input text of one case (fractional coordinates, PBE, tight SCF)."""
    rows = "\n".join(f"  {i + 1} {z} {s}" for i, (z, s) in enumerate(species))
    return (
        f"SystemLabel {label}\nNumberOfSpecies {len(species)}\n%block ChemicalSpeciesLabel\n{rows}\n"
        f"%endblock ChemicalSpeciesLabel\n{lattice}AtomicCoordinatesFormat Fractional\n"
        f"%block AtomicCoordinatesAndAtomicSpecies\n{coords}%endblock AtomicCoordinatesAndAtomicSpecies\n"
        + _COMMON
        + extra
    )


def _kgrid(n1: int, n2: int, n3: int) -> str:
    return f"%block kgrid.MonkhorstPack\n {n1} 0 0 0.0\n 0 {n2} 0 0.0\n 0 0 {n3} 0.0\n%endblock kgrid.MonkhorstPack\n"


_CUBIC = "LatticeConstant {a} Ang\n%block LatticeVectors\n 1.0 0.0 0.0\n 0.0 1.0 0.0\n 0.0 0.0 1.0\n%endblock LatticeVectors\n"
_FCC = "LatticeConstant {a} Ang\n%block LatticeVectors\n 0.0 0.5 0.5\n 0.5 0.0 0.5\n 0.5 0.5 0.0\n%endblock LatticeVectors\n"
# fcc doubled along a1 + a2 - a3 = (0, 0, 1) a ... two atoms: the second at (1/2, 1/2, 0) a of the cubic cell.
_FCC2 = "LatticeConstant {a} Ang\n%block LatticeVectors\n 0.0 0.5 0.5\n 0.5 0.0 0.5\n 1.0 1.0 0.0\n%endblock LatticeVectors\n"

#: Case name -> (species, lattice, fractional coordinates with species index, extra input, metal).
CASES: dict[str, dict[str, object]] = {
    # bcc V, cubic two-atom cell, PseudoDojo V with 3s 3p semicore and NLCC; SZP (DZP does not fit 4 GB here).
    "v_bcc_szp": {
        "species": [(23, "V")],
        "fdf": _fdf(
            "v_bcc", [(23, "V")], _CUBIC.format(a=3.00),
            " 0.00 0.00 0.00 1\n 0.51 0.505 0.49 1\n",
            "PAO.BasisSize SZP\nMeshCutoff 200 Ry\nElectronicTemperature 0.1 eV\n" + _kgrid(4, 4, 4),
        ),
        "metal": True,
    },
    # fcc Sr (4s 4p semicore), two atoms in a doubled cell, one displaced; SZP.
    "sr_fcc_szp": {
        "species": [(38, "Sr")],
        "fdf": _fdf(
            "sr_fcc", [(38, "Sr")], _FCC2.format(a=6.02),
            " 0.00 0.00 0.00 1\n 0.51 0.50 0.505 1\n",
            "PAO.BasisSize SZP\nMeshCutoff 150 Ry\nElectronicTemperature 0.1 eV\n" + _kgrid(5, 5, 3),
        ),
        "metal": True,
    },
    # O2 triplet in an 8 Ang box, bond 1.25 Ang (stretched: non-zero forces), spin polarised, DZP.
    "o2_triplet_dzp": {
        "species": [(8, "O")],
        "fdf": _fdf(
            "o2", [(8, "O")], _CUBIC.format(a=8.0),
            " 0.0 0.0 0.0 1\n 0.15625 0.0 0.0 1\n",
            "PAO.BasisSize DZP\nMeshCutoff 200 Ry\nSpin polarized\nElectronicTemperature 0.01 eV\n"
            "%block DM.InitSpin\n 1 +1.0\n 2 +1.0\n%endblock DM.InitSpin\n",
        ),
        "metal": False,
        "nspin": 2,
    },
    # SrO rock salt (primitive cell), O displaced; DZP: semicore Sr and the hard O of PseudoDojo.
    "sro_rocksalt_dzp": {
        "species": [(38, "Sr"), (8, "O")],
        "fdf": _fdf(
            "sro", [(38, "Sr"), (8, "O")], _FCC.format(a=5.19),
            " 0.00 0.00 0.00 1\n 0.51 0.495 0.50 2\n",
            "PAO.BasisSize DZP\nMeshCutoff 200 Ry\n" + _kgrid(4, 4, 4),
        ),
        "metal": False,
    },
    # Diamond C, one atom displaced; DZP.
    "c_diamond_dzp": {
        "species": [(6, "C")],
        "fdf": _fdf(
            "c_diamond", [(6, "C")], _FCC.format(a=3.57),
            " 0.00 0.00 0.00 1\n 0.26 0.245 0.25 1\n",
            "PAO.BasisSize DZP\nMeshCutoff 200 Ry\n" + _kgrid(4, 4, 4),
        ),
        "metal": False,
    },
}

#: Residuals (absolute; eV, eV/Ang, eV/Ang^3, mu_B, e) against the SIESTA run frozen on 2026-12-14, measured on
#: 2026-12-15 with the radial on-site kinetic elements (D-088). Signed jsiesta - SIESTA in meV, 2026-12-14 -> 2026-12-15:
#: total V -1.21 -> +2.57, Sr -0.57 -> +0.73, O2 -1.19 -> -0.39, SrO -0.37 -> +0.92, C -4.75 -> -4.69; kinetic V -8.53 ->
#: -2.68, Sr -0.73 -> +0.89, O2 -1.70 -> +1.57, SrO -1.89 -> +1.28, C -0.20 -> -0.06; neutral atom O2 -0.42 -> -1.89.
#: The largest force and stress residuals changed by at most 2e-4 eV/Ang (O2) and 8e-6 eV/Ang^3 (C).
_MEASURED: dict[str, dict[str, float]] = {
    "v_bcc_szp": {"total_ev": 2.570e-3, "free_ev": 2.570e-3, "neutral_atom_ev": 6.330e-3, "forces_ev_ang": 1.295e-3,
                  "stress_ev_ang3": 3.246e-4, "kinetic_ev": 2.678e-3, "nonlocal_ev": 1.459e-3, "hartree_ev": 2.078e-5,
                  "xc_ev": 3.569e-4, "fermi_ev": 3.865e-5, "eigenvalues_ev": 2.598e-4, "mulliken_population_e": 3.9e-7},
    "sr_fcc_szp": {"total_ev": 7.332e-4, "free_ev": 7.332e-4, "neutral_atom_ev": 4.185e-5, "forces_ev_ang": 4.796e-5,
                   "stress_ev_ang3": 9.171e-6, "kinetic_ev": 8.860e-4, "nonlocal_ev": 2.389e-4, "hartree_ev": 4.943e-6,
                   "xc_ev": 1.319e-4, "fermi_ev": 3.656e-6, "eigenvalues_ev": 1.600e-4, "mulliken_population_e": 6.1e-7},
    "o2_triplet_dzp": {"total_ev": 3.936e-4, "free_ev": 3.936e-4, "neutral_atom_ev": 1.893e-3, "forces_ev_ang": 1.381e-2,
                       "stress_ev_ang3": 3.269e-5, "kinetic_ev": 1.572e-3, "nonlocal_ev": 7.049e-5,
                       "hartree_ev": 1.467e-5, "xc_ev": 1.571e-4, "eigenvalues_ev": 2.117e-4, "spin_moment_mub": 2.2e-16},
    "sro_rocksalt_dzp": {"total_ev": 9.216e-4, "free_ev": 9.216e-4, "neutral_atom_ev": 3.605e-4,
                         "forces_ev_ang": 4.236e-4, "stress_ev_ang3": 1.023e-4, "kinetic_ev": 1.280e-3,
                         "nonlocal_ev": 1.857e-5, "hartree_ev": 2.198e-5, "xc_ev": 5.981e-6, "eigenvalues_ev": 2.156e-4,
                         "mulliken_population_e": 4.1e-5},
    "c_diamond_dzp": {"total_ev": 4.689e-3, "free_ev": 4.689e-3, "neutral_atom_ev": 5.480e-3, "forces_ev_ang": 1.783e-3,
                      "stress_ev_ang3": 6.943e-4, "kinetic_ev": 6.422e-5, "nonlocal_ev": 8.605e-4,
                      "hartree_ev": 1.519e-5, "xc_ev": 2.056e-5, "eigenvalues_ev": 9.149e-5,
                      "mulliken_population_e": 2.7e-7},
}

#: Tolerances: 1.5 x the residual measured on 2026-12-14 rounded up to the steps 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^n,
#: with floors of 1e-5 eV (energies, eigenvalues), 1e-4 eV/Ang, 1e-5 eV/Ang^3, 1e-5 e and 1e-6 mu_B (convergence of the
#: SCF). Widened by the same rule on 2026-12-15, where the radial on-site kinetic energy (D-088) took the residual past
#: the bound: V total and free (2e-3 -> 4e-3), O2 neutral atom (8e-4 -> 3e-3), SrO total and free (6e-4 -> 1.5e-3), SrO
#: Mulliken (1.5e-5 -> 8e-5), C Hartree (1e-5 -> 2.5e-5). The others were not tightened where the residual fell.
#: What the large ones are (D-025, D-083 and the 2026-12-14 trace):
#:
#: * Definitions of the neutral-atom pair term. SIESTA's ``naefs + dnaefs`` is
#:   :math:`J[\rho_{NA},\rho_{NA}] + Z^2/R - J[\rho_{chl},\rho_{chl}]` with :math:`\rho_{NA}` from the ``vna`` table
#:   and :math:`\rho_{chl}` the ``chlocal`` table (``atom.F``: a finite-difference Laplacian of ``vlocal``, cut where
#:   :math:`|r V_{loc} + 2Z| < 10^{-5}` Ry and renormalised to Z). jsiesta's (``_neutral_atom_pair_terms``) is
#:   :math:`Z^2/R - J[n,n] + 2J[\rho_{NA}, n]` with n the PAO density; it never forms a Laplacian. They agree only if
#:   ``chlocal`` is the local charge of the ``vlocal``/``vna`` SIESTA uses elsewhere; it is not, and
#:   :math:`U_S - U_J = J[\rho_L',\rho_L'] - J[\rho_{chl},\rho_{chl}]` with :math:`\rho_L' = \rho_{NA} - n`
#:   (C: 2.9e-5 Ha at 2 Bohr). Summed over the cell (SIESTA minus jsiesta): diamond +5.20 meV and diagonal stress
#:   -6.2e-4 eV/Ang^3, forces 2e-5 eV/Ang (measured -4.7 meV, +5.9e-4 to +7.0e-4, mesh-independent 120-600 Ry);
#:   Si (PseudoDojo) +5.0 meV, -4.1e-4; V -4.7 meV, +2.4e-4; O2 +1.3 meV, forces 1.2e-3 eV/Ang. For C the part from
#:   ``chlocal`` against ``vlocal`` is +6.4 meV, the cut of the ``vna`` tail -1.2 meV.
#: * Tabulated pair term (SIESTA's printed ``Ena`` at +-h against the exact formula, ``matel`` tables on 0.0314 Bohr):
#:   O2 forces 1.42e-2 eV/Ang (measured 1.40e-2); diamond forces: the whole 1.8e-3 eV/Ang (E_jsiesta - E_SIESTA plus
#:   SIESTA's Ena error is flat to 3 ueV over +-0.02 Ang); V 2.4e-4 eV/Ang and -1.0e-4 eV/Ang^3.
#: * Tabulated kinetic energy, SIESTA's. On-site T against the radial integral
#:   :math:`\tfrac12\int (R'^2 r^2 + l(l+1) R^2) dr`: SIESTA's ``matel`` tables (radial FFT on 0.0314 Bohr, q <= 100
#:   inverse Bohr), emulated: +0.29 meV (V 3s), +0.16 (V 3p), -0.15 (Sr 4s, O 2s); for V, Tr(D_SIESTA dT) = -3.3 meV.
#:   jsiesta's on-site elements are the radial integral since 2026-12-15 (``tests/test_onsite_kinetic.py``); its
#:   Fourier-Bessel sum to k = 60 inverse Bohr had missed -0.32 (V 3s), -0.20 (V 3p), -0.14 (Sr 4s), -0.13 (O 2s),
#:   -0.27 (O 3d) meV, which for Sr 4s and O 2s cancelled most of SIESTA's error: SrO total -0.37 -> +0.92 meV, Mulliken
#:   7e-6 -> 4.1e-5 e; C Hartree 2e-6 -> 1.5e-5 eV (the density follows the kinetic matrix). The V 3s 3p bands moved
#:   from 7.1e-4 to 2.6e-4 eV of SIESTA's. Overlaps agree to 2e-6, KB to 0.1 meV in Tr(D V_KB). Independent of
#:   MeshCutoff.
#: * V total (jsiesta - SIESTA) +2.6 meV = +4.7 (pair definition) - 3.3 (SIESTA's kinetic table) + 1.2 not traced
#:   (-1.2 = +4.7 - 6.7 + 0.8 before, with jsiesta's -3.4 of the Fourier-Bessel sum; the change of jsiesta's energy,
#:   +3.78 meV, is larger than its first-order estimate). O2 neutral atom -1.9 meV, of which -1.3 is the pair
#:   definition (it was -0.42: a density-dependent part of DEna of +0.9 cancelled it).
#:   V forces and diagonal stress: see ``test_v_bcc_forces_and_stress_siesta_not_variational``.
_TOL: dict[str, dict[str, float]] = {
    "v_bcc_szp": {"total_ev": 4.0e-03, "free_ev": 4.0e-03, "neutral_atom_ev": 1.5e-02, "forces_ev_ang": 2.0e-03,
                  "stress_ev_ang3": 5.0e-04, "kinetic_ev": 1.5e-02, "nonlocal_ev": 6.0e-03, "hartree_ev": 2.0e-04,
                  "xc_ev": 1.5e-03, "fermi_ev": 2.0e-04, "eigenvalues_ev": 1.5e-03, "mulliken_population_e": 1.0e-05},
    "sr_fcc_szp": {"total_ev": 1.0e-03, "free_ev": 1.0e-03, "neutral_atom_ev": 8.0e-04, "forces_ev_ang": 1.0e-04,
                   "stress_ev_ang3": 1.5e-05, "kinetic_ev": 1.5e-03, "nonlocal_ev": 1.0e-03, "hartree_ev": 1.0e-05,
                   "xc_ev": 4.0e-04, "fermi_ev": 2.0e-05, "eigenvalues_ev": 2.0e-04, "mulliken_population_e": 1.0e-05},
    "o2_triplet_dzp": {"total_ev": 2.0e-03, "free_ev": 2.0e-03, "neutral_atom_ev": 3.0e-03, "forces_ev_ang": 2.5e-02,
                       "stress_ev_ang3": 5.0e-05, "kinetic_ev": 3.0e-03, "nonlocal_ev": 1.0e-03, "hartree_ev": 2.0e-05,
                       "xc_ev": 6.0e-04, "eigenvalues_ev": 2.5e-04, "spin_moment_mub": 1.0e-06},
    "sro_rocksalt_dzp": {"total_ev": 1.5e-03, "free_ev": 1.5e-03, "neutral_atom_ev": 2.5e-03, "forces_ev_ang": 8.0e-04,
                         "stress_ev_ang3": 2.0e-04, "kinetic_ev": 3.0e-03, "nonlocal_ev": 4.0e-04,
                         "hartree_ev": 3.0e-05, "xc_ev": 6.0e-04, "eigenvalues_ev": 2.5e-04,
                         "mulliken_population_e": 8.0e-05},
    "c_diamond_dzp": {"total_ev": 8.0e-03, "free_ev": 8.0e-03, "neutral_atom_ev": 8.0e-03, "forces_ev_ang": 3.0e-03,
                      "stress_ev_ang3": 1.5e-03, "kinetic_ev": 4.0e-04, "nonlocal_ev": 1.0e-03, "hartree_ev": 2.5e-05,
                      "xc_ev": 6.0e-05, "eigenvalues_ev": 1.5e-04, "mulliken_population_e": 1.0e-05},
}

_COMPONENTS = {  # jsiesta energies_ev key -> SIESTA decomposition
    "kinetic": ("Ekin",),
    "nonlocal": ("Enl", "Eso"),
    "hartree": ("DUscf",),
    "xc": ("Exc",),
}


def _read_eig(path: Path) -> tuple[float, np.ndarray]:
    """SIESTA ``.EIG``: Fermi level and eigenvalues ``(n_spin, n_k, n_bands)`` in eV."""
    tok = path.read_text().split()
    e_f, nb, ns, nk = float(tok[0]), int(tok[1]), int(tok[2]), int(tok[3])
    vals, pos = [], 4
    for _ in range(nk):
        pos += 1  # k index
        vals.append([float(x) for x in tok[pos: pos + nb * ns]])
        pos += nb * ns
    return e_f, np.asarray(vals).reshape(nk, ns, nb).transpose(1, 0, 2)


def _read_kp(path: Path) -> np.ndarray:
    """SIESTA ``.KP``: k-points ``(n_k, 3)`` in Cartesian 1/Bohr."""
    lines = path.read_text().split("\n")
    nk = int(lines[0].split()[0])
    return np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[1: 1 + nk]])


_RESULTS: dict[str, tuple[dict[str, float], dict[str, np.ndarray]]] = {}


def _compare(case: str, tmp_path: Path) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Run one case in SIESTA (or replay it) and in jsiesta; residuals and the signed differences (cached per case)."""
    if case in _RESULTS:
        return _RESULTS[case]
    spec = CASES[case]
    fdf = str(spec["fdf"])
    labels = [s for _, s in spec["species"]]  # type: ignore[attr-defined]
    (tmp_path / f"{case}.fdf").write_text(fdf)
    for el in labels:
        (tmp_path / f"{el}.psml").write_bytes((PSEUDOS / f"{el}.psml").read_bytes())
    out = run_siesta_directory(
        tmp_path, f"{case}.fdf", timeout=1500, reference=case, output_files=(".FA", ".EIG", ".KP")
    ).read_text()
    ref = parse_siesta_text(out)
    e = ref["energies"]

    run = tmp_path / "js"
    run.mkdir()
    mesh = " ".join(str(n) for n in ref["mesh"])
    (run / f"{case}.fdf").write_text(fdf + f"User.Basis T\nMesh.Sizes [{mesh}]\n")
    for el in labels:
        for suffix in (".psml", ".ion.xml"):
            (run / f"{el}{suffix}").write_bytes((tmp_path / f"{el}{suffix}").read_bytes())
    res = Calculation.from_fdf(run / f"{case}.fdf").run()
    assert res.converged
    j = res.energies_ev

    d_forces = res.forces_ev_ang - np.asarray(ref["forces"])
    d_stress = res.stress_ev_ang3 - np.asarray(ref["stress_static"])
    resid: dict[str, float] = {
        "total_ev": abs(j["total"] - e["final.Total"]),
        "free_ev": abs(j["free"] - e["FreeEng"]),
        "neutral_atom_ev": abs(j["neutral_atom"] - (e["Ena"] + e["DEna"] - e["Eions"])),
        "forces_ev_ang": float(np.max(np.abs(d_forces))),
        "stress_ev_ang3": float(np.max(np.abs(d_stress))),
    }
    for key, names in _COMPONENTS.items():
        resid[f"{key}_ev"] = abs(j[key] - sum(e[n] for n in names))
    if spec.get("nspin", 1) == 2:
        resid["spin_moment_mub"] = abs(float(np.linalg.norm(res.spin_moment)) - abs(ref["spin_moment"]))
    resid["fermi_ev"] = abs(res.fermi_level_ev - e["final.Fermi"])

    # Eigenvalues at SIESTA's k-points, no alignment (both codes put the average electrostatic potential at zero),
    # for the bands up to 5 eV above SIESTA's Fermi level; all bands of the basis are recorded, not asserted: the
    # highest ones (100+ eV up) are sensitive to the orbital tails and differ by up to 0.12 eV (diamond).
    e_f_s, eig_s = _read_eig(tmp_path / f"{fdf.split()[1]}.EIG")
    kcart = _read_kp(tmp_path / f"{fdf.split()[1]}.KP")
    cell_bohr = res.cell_ang / BOHR_TO_ANGSTROM  # rows
    kfrac = (cell_bohr @ kcart.T).T / (2.0 * np.pi)
    eig_j = np.asarray(res.eigenvalues_ev(kfrac))
    window = eig_s <= e_f_s + 5.0
    resid["eigenvalues_ev"] = float(np.max(np.abs(eig_j - eig_s)[window]))
    resid["eigenvalues_all_bands_ev"] = float(np.max(np.abs(eig_j - eig_s)))

    if spec.get("nspin", 1) == 1:  # SIESTA's table: charge, valence population per atom
        q_s = np.array([row[1] for row in ref["mulliken_atoms"]])
        resid["mulliken_population_e"] = float(np.max(np.abs(res.mulliken().atom_populations - q_s)))
    signed = {"total_ev": np.asarray(j["total"] - e["final.Total"]), "forces_ev_ang": d_forces,
              "stress_ev_ang3": d_stress}
    _RESULTS[case] = (resid, signed)
    return resid, signed


@pytest.mark.frozen_reference(*CASES)
@pytest.mark.parametrize("case", list(CASES))
def test_siesta_parity_with_siesta_basis(case: str, tmp_path: Path, record_residuals) -> None:  # type: ignore[no-untyped-def]
    """One case of ``CASES``: SIESTA and jsiesta with SIESTA's basis on SIESTA's mesh (see the module docstring).

    Asserted against ``_TOL``; recorded only: the Fermi level of an insulator (arbitrary in the gap) and the
    eigenvalues of all bands (the window up to 5 eV above the Fermi level is asserted).
    """
    resid, signed = _compare(case, tmp_path)
    tol: dict[str, float | None] = {k: _TOL[case].get(k) for k in resid}
    tol["eigenvalues_all_bands_ev"] = None
    if not CASES[case]["metal"]:
        tol["fermi_ev"] = None
    missing = [k for k, v in tol.items() if v is None and k not in ("eigenvalues_all_bands_ev", "fermi_ev")]
    assert not missing, f"no tolerance for {missing}"
    record_residuals(resid, {k: v for k, v in tol.items() if v is not None})
    print(f"RESIDUALS {case}: " + ", ".join(f"{k}={v:.3e}" for k, v in resid.items()))
    bad = {k: (v, tol[k]) for k, v in resid.items() if tol[k] is not None and v > tol[k]}  # type: ignore[operator]
    assert not bad, bad


@pytest.mark.frozen_reference("v_bcc_szp")
@pytest.mark.xfail(
    strict=True,
    reason="SIESTA side (traced 2026-12-14): bcc V, SZP, 200 Ry, SIESTA's basis and mesh. SIESTA's forces are not "
    "the derivative of its energy (atom 2 y, analytic minus central difference h = 1e-3 Ang: +8.0e-4 / -5.7e-4 / "
    "+5.3e-4 eV/Ang at 120 / 200 / 400 Ry; jsiesta <= 8e-5), and its stress is off its strain derivative by "
    "+3.5e-5 / +1.1e-4 / -5.9e-5 eV/Ang^3 (jsiesta +5e-5 / +4e-5 / +2e-6, difference noise 4e-5). Of the force "
    "difference 1.29e-3 at 200 Ry, 5.7e-4 is SIESTA's non-variational part, 2.4e-4 its tabulated pair term, 0.6e-4 "
    "the pair-term definition (chlocal); the energy surfaces differ by a further mesh-dependent -4e-4 / +4e-4 / "
    "+1.5e-4 eV/Ang (3-5 % of either code's own change of the force between 200 and 400 Ry, 9.4e-3 eV/Ang). Diagonal "
    "stress: the definitional (-2.4e-4) and tabulated (-1.0e-4) pair terms give -3.4e-4, measured -3.2e-4 analytic, "
    "-2.5e-4 from both codes' strain derivatives; at 120 / 400 Ry those derivatives agree to 0.5e-5 / 5.6e-5, so a "
    "mesh-dependent part of the same size is not identified.",
)
def test_v_bcc_forces_and_stress_siesta_not_variational(tmp_path: Path) -> None:
    """V forces and diagonal stress within the pair-term bound (fails: SIESTA's V forces are not variational).

    The bound is the pair-term part measured with SIESTA's printed ``Ena`` at +-h (2.4e-4 eV/Ang, 1.0e-4 eV/Ang^3)
    with 50 % margin. The loose ``_TOL["v_bcc_szp"]`` (1.5 x measured) covers SIESTA's side. If this passes (strict
    xfail turns it into a failure), recheck SIESTA's forces against its own energy before tightening anything.
    """
    _, signed = _compare("v_bcc_szp", tmp_path)
    assert float(np.max(np.abs(signed["forces_ev_ang"]))) <= 4.0e-4
    assert float(np.max(np.abs(np.diag(signed["stress_ev_ang3"])))) <= 1.5e-4
