r"""Assessment of a basis set by what a user computes with it: the equation of state and the bands.

Theory:
    The basis enthalpy that the optimiser minimises is a means. Whether a basis is good is decided by physical
    results compared with a calculation that has no atomic-orbital basis (plane waves with the same
    pseudopotentials). Two results are used here. The equation of state :math:`E(V)` gives the equilibrium
    volume, the bulk modulus and its pressure derivative, which test how the basis error changes with the
    volume. The band energies in a window around the Fermi level test the Hamiltonian itself.

Algorithm:
    ``equation_of_state`` runs one calculation per scaled cell and fits the third-order Birch-Murnaghan form;
    ``band_energies_on`` gives the bands of one calculation at given k-points; ``compare_bands`` aligns two sets
    of bands and returns the root-mean-square deviation in the window. None of this is used inside the
    optimisation.

Invariants:
    - Energies in eV, volumes in cubic Angstrom, bulk moduli in GPa.
    - Nothing here adds physics; every number comes from ``Calculation.run``.

SIESTA Mapping:
    No counterpart; the comparison of a basis with a plane-wave reference is normally done by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from jax_siesta.app.calculation import Calculation
from jax_siesta.core.types import BOHR_TO_ANGSTROM, SCFConfig, Structure

EV_PER_ANG3_TO_GPA: float = 160.21766208


def birch_murnaghan(volume: Any, e0: float, v0: float, b0: float, bp: float) -> Any:
    r"""Third-order Birch-Murnaghan energy as a function of the volume.

    Theory:
        :math:`E(V) = E_0 + \tfrac{9 V_0 B_0}{16}\left[(x - 1)^3 B_0' + (x - 1)^2 (6 - 4x)\right]` with
        :math:`x = (V_0 / V)^{2/3}`.

    Algorithm:
        Direct evaluation; works on scalars and arrays.

    Parameters:
        volume: Volume or volumes, in the unit of ``v0``.
        e0: Energy at the minimum.
        v0: Volume at the minimum.
        b0: Bulk modulus in energy per volume, in the units of ``e0`` and ``v0``.
        bp: Pressure derivative of the bulk modulus (dimensionless).

    Returns:
        Energy or energies in the unit of ``e0``.

    Invariants:
        ``birch_murnaghan(v0, e0, v0, b0, bp) == e0``.

    SIESTA Mapping:
        No counterpart.
    """
    x = (v0 / np.asarray(volume, dtype=np.float64)) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((x - 1.0) ** 3 * bp + (x - 1.0) ** 2 * (6.0 - 4.0 * x))


@dataclass(frozen=True)
class EquationOfState:
    r"""Energies on a set of volumes and their Birch-Murnaghan fit.

    Theory:
        The fit parameters summarise :math:`E(V)`; the equilibrium volume and the bulk modulus are the two
        numbers usually compared between basis sets and codes.

    Algorithm:
        Built by :func:`fit_equation_of_state`.

    Parameters:
        volumes_ang3: Cell volumes in cubic Angstrom, shape ``(n,)``.
        energies_ev: Total energies in eV, shape ``(n,)``.
        e0_ev: Fitted minimum energy in eV.
        v0_ang3: Fitted equilibrium volume in cubic Angstrom.
        b0_gpa: Fitted bulk modulus in GPa.
        bp: Fitted pressure derivative of the bulk modulus.
        residual_mev: Largest absolute deviation of the fit from the energies, in meV.

    Invariants:
        ``volumes_ang3`` and ``energies_ev`` have the same length, at least five.

    SIESTA Mapping:
        No counterpart.
    """

    volumes_ang3: np.ndarray
    energies_ev: np.ndarray
    e0_ev: float
    v0_ang3: float
    b0_gpa: float
    bp: float
    residual_mev: float

    def energy_ev(self, volumes_ang3: Any) -> Any:
        """Energy of the fitted curve.

        Theory:
            The Birch-Murnaghan form with the fitted parameters.

        Algorithm:
            ``birch_murnaghan`` with the bulk modulus converted from GPa to eV per cubic Angstrom.

        Parameters:
            volumes_ang3: Volume or volumes in cubic Angstrom.

        Returns:
            Energy or energies in eV.

        Invariants:
            ``energy_ev(v0_ang3) == e0_ev``.

        SIESTA Mapping:
            No counterpart.
        """
        return birch_murnaghan(volumes_ang3, self.e0_ev, self.v0_ang3, self.b0_gpa / EV_PER_ANG3_TO_GPA, self.bp)


def fit_equation_of_state(volumes_ang3: Any, energies_ev: Any) -> EquationOfState:
    r"""Fit the third-order Birch-Murnaghan equation of state to energies on a set of volumes.

    Theory:
        Four parameters, :math:`E_0`, :math:`V_0`, :math:`B_0` and :math:`B_0'`, by least squares.

    Algorithm:
        ``scipy.optimize.curve_fit`` started from the lowest point, a bulk modulus of 100 GPa and
        :math:`B_0' = 4`.

    Parameters:
        volumes_ang3: Cell volumes in cubic Angstrom, shape ``(n,)`` with ``n >= 5``.
        energies_ev: Total energies in eV, shape ``(n,)``.

    Returns:
        :class:`EquationOfState`.

    Invariants:
        The minimum of the fit should lie inside the range of the volumes; a fit whose ``v0_ang3`` is outside
        is an extrapolation and the caller should widen the scan.

    SIESTA Mapping:
        No counterpart.
    """
    vol = np.asarray(volumes_ang3, dtype=np.float64)
    ene = np.asarray(energies_ev, dtype=np.float64)
    if vol.shape != ene.shape or vol.size < 5:
        raise ValueError("An equation-of-state fit needs at least five volumes and as many energies.")
    i_min = int(np.argmin(ene))
    guess = (float(ene[i_min]), float(vol[i_min]), 100.0 / EV_PER_ANG3_TO_GPA, 4.0)
    (e0, v0, b0, bp), _ = curve_fit(birch_murnaghan, vol, ene, p0=guess, maxfev=20000)
    residual = float(np.max(np.abs(birch_murnaghan(vol, e0, v0, b0, bp) - ene)))
    return EquationOfState(vol, ene, float(e0), float(v0), float(b0 * EV_PER_ANG3_TO_GPA), float(bp), 1000.0 * residual)


def _scaled(structure: Structure, scale: float) -> Structure:
    """The structure with all lengths multiplied by ``scale`` (fractional coordinates unchanged)."""
    return replace(structure, cell=structure.cell * scale, positions=structure.positions * scale)


def equation_of_state(
    structure: Structure,
    species: dict[str, Any],
    config: SCFConfig,
    k_grid: tuple[int, int, int],
    scales: Any = (0.94, 0.955, 0.97, 0.985, 1.0, 1.015, 1.03, 1.045, 1.06),
    k_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> EquationOfState:
    r"""Equation of state of a crystal with a given basis, by uniform scaling of the cell.

    Theory:
        The orbitals do not change with the cell, so the completeness of the basis does: the fitted volume and
        bulk modulus contain the volume dependence of the basis error, which a single energy does not show.

    Algorithm:
        One ``Calculation`` per scale factor with the same species, settings and k-grid, then
        :func:`fit_equation_of_state`.

    Parameters:
        structure: Reference structure; lengths are multiplied by each scale factor.
        species: ``SpeciesData`` per species label (for example ``Calculation.species`` or the
            ``best_species_data`` of a basis optimisation).
        config: Settings of the calculations.
        k_grid: Monkhorst-Pack divisions.
        scales: Linear scale factors, at least five.
        k_shift: Shift of the k-grid in units of the grid spacing.

    Returns:
        :class:`EquationOfState`; its volumes are the cell volumes of the scaled structures.

    Invariants:
        The mesh cut-off is fixed, so the number of mesh points changes with the volume; the scatter this
        causes shows in ``residual_mev``.

    SIESTA Mapping:
        A series of runs with different ``LatticeConstant``.
    """
    volumes, energies = [], []
    for scale in np.asarray(scales, dtype=np.float64):
        st = _scaled(structure, float(scale))
        res = Calculation(st, species, config, tuple(k_grid), tuple(k_shift)).run()  # type: ignore[arg-type]
        if not res.converged:
            raise RuntimeError(f"SCF not converged at scale {scale:.4f}.")
        volumes.append(float(st.volume) * BOHR_TO_ANGSTROM**3)
        energies.append(float(res.energy_ev))
    return fit_equation_of_state(volumes, energies)


def band_energies_on(
    structure: Structure,
    species: dict[str, Any],
    config: SCFConfig,
    k_grid: tuple[int, int, int],
    kpoints_frac: Any,
    k_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, float]:
    r"""Band energies of one self-consistent calculation at given k-points.

    Theory:
        Eigenvalues of the converged Hamiltonian at k-points that need not belong to the SCF mesh, for
        example the k-points of a band structure computed with another code.

    Algorithm:
        ``Calculation.run`` followed by ``Results.eigenvalues_ev``.

    Parameters:
        structure: Crystal structure.
        species: ``SpeciesData`` per species label.
        config: Settings of the calculation (``nspin = 1``).
        k_grid: Monkhorst-Pack divisions of the SCF.
        kpoints_frac: k-points ``(n_k, 3)`` in units of the reciprocal lattice vectors.
        k_shift: Shift of the SCF k-grid.

    Returns:
        ``(energies_ev, n_electrons)`` with ``energies_ev`` of shape ``(n_k, n_bands)``.

    Invariants:
        Energies ascend in the band index; the zero of energy is that of the calculation.

    SIESTA Mapping:
        ``%block BandPoints``.
    """
    if config.nspin != 1:
        raise NotImplementedError("band_energies_on is written for nspin = 1.")
    res = Calculation(structure, species, config, tuple(k_grid), tuple(k_shift)).run()  # type: ignore[arg-type]
    if not res.converged:
        raise RuntimeError("SCF not converged.")
    n_electrons = float(res.basis.total_valence_electrons - config.net_charge)
    return np.asarray(res.eigenvalues_ev(np.asarray(kpoints_frac, dtype=np.float64)))[0], n_electrons


@dataclass(frozen=True)
class BandComparison:
    r"""Deviation of a band structure from a reference in an energy window around the Fermi level.

    Theory:
        Both band structures are shifted to a common zero, the valence-band maximum over the k-points
        compared, and the Fermi level is placed in the middle of the gap of the reference.

    Algorithm:
        Built by :func:`compare_bands`.

    Parameters:
        rms_ev: Root-mean-square deviation in eV over the band energies in the window.
        max_ev: Largest absolute deviation in eV.
        n_values: Number of band energies in the window.
        gap_ev: Gap of the compared bands on these k-points in eV.
        reference_gap_ev: Gap of the reference on these k-points in eV.
        energies_ev: Compared bands relative to their valence-band maximum, shape ``(n_k, n_bands)``.
        reference_ev: Reference bands relative to their valence-band maximum, shape ``(n_k, n_bands_ref)``.
        fermi_ev: Fermi level used for the window, relative to the valence-band maximum.

    Invariants:
        The gaps are those on the k-points given, not the gaps of the crystal.

    SIESTA Mapping:
        No counterpart.
    """

    rms_ev: float
    max_ev: float
    n_values: int
    gap_ev: float
    reference_gap_ev: float
    energies_ev: np.ndarray
    reference_ev: np.ndarray
    fermi_ev: float


def compare_bands(energies_ev: Any, reference_ev: Any, n_electrons: float, window_ev: float = 5.0) -> BandComparison:
    r"""Root-mean-square deviation of bands from a reference within a window around the Fermi level.

    Theory:
        Total energies of two codes have different zeros, so band energies are compared after alignment. For
        a system with a gap both sets are shifted to their valence-band maximum and the Fermi level is the
        middle of the reference gap. The deviation is taken over all reference band energies within
        ``window_ev`` of that level, band by band, which requires the same number of valence electrons in
        both calculations (the same pseudopotentials).

    Algorithm:
        ``n_electrons / 2`` occupied bands; shift; mask on the reference energies; mean of the squares.

    Parameters:
        energies_ev: Bands to assess, shape ``(n_k, n_bands)``.
        reference_ev: Reference bands on the same k-points, shape ``(n_k, n_bands_ref)``.
        n_electrons: Number of valence electrons per cell (even; spin-degenerate bands).
        window_ev: Half width of the energy window in eV.

    Returns:
        :class:`BandComparison`.

    Invariants:
        Bands above the number common to both sets are ignored; if the window contains reference bands beyond
        the bands available, a ``ValueError`` is raised instead of comparing a truncated set.

    SIESTA Mapping:
        No counterpart.
    """
    ene = np.asarray(energies_ev, dtype=np.float64)
    ref = np.asarray(reference_ev, dtype=np.float64)
    if ene.ndim != 2 or ref.ndim != 2 or ene.shape[0] != ref.shape[0]:
        raise ValueError("Both band arrays must have shape (n_k, n_bands) with the same k-points.")
    n_occ = int(round(n_electrons / 2.0))
    if abs(n_electrons - 2 * n_occ) > 1e-6 or n_occ < 1 or n_occ >= min(ene.shape[1], ref.shape[1]):
        raise ValueError("compare_bands needs an even number of electrons and at least one empty band in both sets.")
    ene = ene - ene[:, :n_occ].max()
    ref = ref - ref[:, :n_occ].max()
    gap, ref_gap = float(ene[:, n_occ].min()), float(ref[:, n_occ].min())
    if ref_gap <= 0.0:
        raise NotImplementedError("compare_bands aligns at the valence-band maximum and needs a gap in the reference.")
    fermi = 0.5 * ref_gap
    mask = np.abs(ref - fermi) <= window_ev
    n_common = min(ene.shape[1], ref.shape[1])
    if mask[:, n_common:].any():
        raise ValueError("The window contains reference bands beyond the bands of the calculation to assess.")
    if mask[:, ref.shape[1] - 1].any():
        raise ValueError("The highest reference band enters the window; the reference needs more bands.")
    diff = (ene[:, :n_common] - ref[:, :n_common])[mask[:, :n_common]]
    return BandComparison(
        rms_ev=float(np.sqrt(np.mean(diff**2))),
        max_ev=float(np.max(np.abs(diff))),
        n_values=int(diff.size),
        gap_ev=gap,
        reference_gap_ev=ref_gap,
        energies_ev=ene,
        reference_ev=ref,
        fermi_ev=fermi,
    )
