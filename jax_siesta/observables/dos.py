r"""Density of states, Mulliken-projected density of states and frontier levels of a converged Hamiltonian.

Theory:
    With the self-consistent :math:`H` and :math:`S` fixed, the density of states on any k-point set
    (non-self-consistent, as SIESTA's ``ProjectedDensityOfStates``) is

    .. math::
        g(E) = s \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n \delta_\sigma(E - \varepsilon_{n\mathbf{k}}), \qquad
        \delta_\sigma(x) = \frac{e^{-x^2/\sigma^2}}{\sigma\sqrt{\pi}},

    with :math:`\sum_{\mathbf{k}} w_{\mathbf{k}} = 1` and :math:`s = 2` for ``nspin`` 1 (both spins in one channel),
    :math:`s = 1` per channel for ``nspin`` 2 and for the spinor bands of ``nspin`` 4 and 8: the integral over all
    energies is the number of states per cell. :math:`\sigma` is SIESTA's broadening parameter (the standard
    deviation of the Gaussian is :math:`\sigma/\sqrt{2}`). The Mulliken projection distributes each state over the
    orbitals with :math:`w_{n\mathbf{k},\mu} = \mathrm{Re}[c^*_{\mu n}(\mathbf{k}) (S(\mathbf{k}) c_n(\mathbf{k}))_\mu]`,
    which sum to one over the orbitals (:math:`c^\dagger S c = 1`), so the PDOS summed over the orbitals is the DOS
    at every energy. For spinors the components are the charge and the magnetisation
    :math:`(m_x, m_y, m_z)` projections, :math:`\langle\sigma\rangle` resolved by orbital.

Algorithm:
    Eigenvalues (and, for the projection, eigenvectors) from ``jax_siesta.observables.band_states``,
    ``k_batch_size`` k-points at a time, so that the eigenvectors of only one batch are held. ``S(k)`` is
    assembled here from the edges, ``S(k)[src, dst] += exp(2 pi i k.T) S_e``, the convention of the
    eigensolver (checked by the normalisation of the weights). Each state adds a Gaussian on the energy grid,
    the projection one matrix product per k-point.

Invariants:
    - The PDOS summed over the orbitals equals the DOS pointwise (to rounding).
    - The DOS integrated over an energy range containing all bands gives the number of states; up to the
      Fermi level it gives the electron count within the broadening error.
    - Results do not depend on ``k_batch_size``.

SIESTA Mapping:
    ``projected_DOS.F90``, ``pdos.F90``, ``pdosk.F90`` (Gaussian broadening, ``<SystemLabel>.DOS`` and
    ``.PDOS``), ``kpoint_pdos.F90`` (``PDOS.kgrid.MonkhorstPack``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jax_siesta.core.types import HARTREE_TO_EV, SparsePattern
from jax_siesta.observables.bands import band_energies, band_states

_L_LETTER = "spdfghi"


def gaussian(x: Any, sigma: float) -> np.ndarray:
    r"""SIESTA's broadening function :math:`e^{-x^2/\sigma^2} / (\sigma\sqrt{\pi})`.

    Theory:
        A normalised Gaussian of standard deviation :math:`\sigma/\sqrt{2}`.

    Algorithm:
        Direct evaluation.

    Parameters:
        x: Energy differences (same unit as ``sigma``).
        sigma: Width parameter, positive.

    Returns:
        Array of the shape of ``x`` (per unit of energy).

    Invariants:
        Integrates to one.

    SIESTA Mapping:
        The ``gauss`` factor of ``pdosk.F90``.
    """
    xs = np.asarray(x, dtype=np.float64) / sigma
    return np.exp(-xs * xs) / (sigma * np.sqrt(np.pi))


def bloch_overlap(overlap: Any, pattern: SparsePattern, kpoints_frac: Any) -> np.ndarray:
    r"""Bloch sums :math:`S(\mathbf{k})_{\mu\nu} = \sum_{e:(\mu,\nu)} e^{2\pi i\mathbf{k}\cdot\mathbf{T}_e} S_e`.

    Theory:
        The overlap of the Bloch orbitals in the phase convention of the eigensolver (lattice vector only).

    Algorithm:
        ``numpy.bincount`` of the phased edge values over ``src * n + dst``, per k-point.

    Parameters:
        overlap: Overlap ``(n_edges,)``.
        pattern: ``SparsePattern``.
        kpoints_frac: k-points ``(n_k, 3)``, fractional.

    Returns:
        Complex array ``(n_k, n_orb, n_orb)``.

    Invariants:
        Hermitian; equal to the overlap the eigensolver uses (``C^dagger S(k) C = 1`` for its eigenvectors).

    SIESTA Mapping:
        The ``Saux`` assembly of ``pdosk.F90``.
    """
    n = int(pattern.n_orb)
    src = np.asarray(pattern.src_orb, dtype=np.int64)
    dst = np.asarray(pattern.dst_unit_orb, dtype=np.int64)
    shifts = np.asarray(pattern.cell_shifts, dtype=np.float64)[np.asarray(pattern.edge_cell_idx, dtype=np.int64)]
    s = np.asarray(overlap, dtype=np.float64).reshape(-1)
    idx = src * n + dst
    kpts = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
    out = np.empty((kpts.shape[0], n, n), dtype=np.complex128)
    for ik, k in enumerate(kpts):
        val = np.exp(2j * np.pi * (shifts @ k)) * s
        re = np.bincount(idx, weights=val.real, minlength=n * n)
        im = np.bincount(idx, weights=val.imag, minlength=n * n)
        out[ik] = (re + 1j * im).reshape(n, n)
    return out


def mulliken_state_weights(coeffs: np.ndarray, s_k: np.ndarray, nspin: int) -> np.ndarray:
    r"""Mulliken weights of eigenstates on the orbitals, for one k-point.

    Theory:
        :math:`w_{\mu n} = \mathrm{Re}[c^*_{\mu n} (S c)_{\mu n}]` for collinear spin. For spinors
        :math:`c = (c^\uparrow, c^\downarrow)`: charge :math:`w^{\uparrow\uparrow} + w^{\downarrow\downarrow}`,
        :math:`m_z = w^{\uparrow\uparrow} - w^{\downarrow\downarrow}`,
        :math:`m_x = \mathrm{Re}[c^{\uparrow *}(Sc^\downarrow) + c^{\downarrow *}(Sc^\uparrow)]`,
        :math:`m_y = \mathrm{Im}[c^{\uparrow *}(Sc^\downarrow) - c^{\downarrow *}(Sc^\uparrow)]` (SIESTA's
        ``pdos2k`` combinations), whose orbital sums are :math:`\langle\sigma_{x,y,z}\rangle` of the state.

    Algorithm:
        One matrix product ``S c`` per spin block and elementwise products.

    Parameters:
        coeffs: Eigenvectors ``(n_basis, n_bands)`` (columns), ``n_basis = n_orb`` or ``2 n_orb`` (up block first).
        s_k: ``S(k)`` ``(n_orb, n_orb)``.
        nspin: Spin mode.

    Returns:
        ``(n_comp, n_orb, n_bands)``: one component (charge) for ``nspin`` 1 and 2, four
        (charge, mx, my, mz) for ``nspin`` 4 and 8.

    Invariants:
        The charge component sums to one over the orbitals for every state.

    SIESTA Mapping:
        The ``Haux = psi^* (S psi)`` step of ``pdosk.F90`` / ``pdos2k.F90``.
    """
    n = s_k.shape[0]
    if nspin in (1, 2):
        return np.real(np.conj(coeffs) * (s_k @ coeffs))[None]
    up, dn = coeffs[:n], coeffs[n:]
    s_up, s_dn = s_k @ up, s_k @ dn
    w_uu = np.real(np.conj(up) * s_up)
    w_dd = np.real(np.conj(dn) * s_dn)
    a = np.conj(up) * s_dn
    b = np.conj(dn) * s_up
    return np.stack([w_uu + w_dd, np.real(a + b), np.imag(a - b), w_uu - w_dd])


@dataclass(frozen=True)
class DensityOfStates:
    """Total density of states on an energy grid.

    Theory:
        See the module description (Gaussian of SIESTA's width parameter, ``2`` states per band for ``nspin`` 1).

    Algorithm:
        Produced by ``Results.dos`` / ``density_of_states``; plain NumPy arrays.

    Invariants:
        - ``energies_ev`` are absolute (not shifted to the Fermi level); ``fermi_level_ev`` is carried along.
        - ``values`` has shape ``(n_channels, n_energies)`` in states/eV per cell; channels ``("total",)`` for
          ``nspin`` 1, 4 and 8, ``("up", "down")`` for ``nspin`` 2.

    SIESTA Mapping:
        ``<SystemLabel>.DOS`` (whose ``nspin`` 1 column is per spin, i.e. half of ``values``).
    """

    energies_ev: np.ndarray
    values: np.ndarray
    channels: tuple[str, ...]
    fermi_level_ev: float
    broadening_ev: float
    kpoints_frac: np.ndarray
    k_weights: np.ndarray
    nspin: int
    n_electrons: float

    @property
    def total(self) -> np.ndarray:
        """DOS summed over the channels ``(n_energies,)``, states/eV."""
        return self.values.sum(axis=0)

    def integrated(self) -> np.ndarray:
        """Cumulative integral of each channel from the first energy (trapezoidal rule), states.

        Theory:
            :math:`N(E) = \\int_{E_1}^{E} g(E')\\,dE'`.

        Algorithm:
            Cumulative trapezoidal sum.

        Returns:
            Array ``(n_channels, n_energies)``.

        Invariants:
            Starts at zero; ends at the number of states in the window.

        SIESTA Mapping:
            None.
        """
        e = self.energies_ev
        steps = 0.5 * (self.values[:, 1:] + self.values[:, :-1]) * np.diff(e)[None]
        return np.concatenate([np.zeros((self.values.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)

    def states_below(self, energy_ev: float | None = None) -> float:
        """Number of states below ``energy_ev`` (default the Fermi level), all channels.

        Theory:
            Up to the Fermi level this is the electron count, to within the broadening error.

        Algorithm:
            Trapezoidal integral of ``total`` up to the energy (linear interpolation of the last interval).

        Parameters:
            energy_ev: Upper limit (eV).

        Returns:
            States.

        Invariants:
            Monotonic in ``energy_ev``.

        SIESTA Mapping:
            None.
        """
        e_max = self.fermi_level_ev if energy_ev is None else float(energy_ev)
        cum = self.integrated().sum(axis=0)
        return float(np.interp(e_max, self.energies_ev, cum))

    def to_dict(self) -> dict[str, Any]:
        """The DOS as plain Python types (for JSON).

        Theory:
            Machine-readable form.

        Algorithm:
            Lists of the arrays.

        Returns:
            ``{"units", "energies", "channels", "dos", "fermi_level", "broadening", "n_kpoints", "nspin"}``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        return {
            "units": {"energy": "eV", "dos": "states/eV per cell"},
            "energies": self.energies_ev.tolist(), "channels": list(self.channels), "dos": self.values.tolist(),
            "fermi_level": self.fermi_level_ev, "broadening": self.broadening_ev,
            "n_kpoints": int(len(self.k_weights)), "nspin": self.nspin,
        }

    def plot(self, ax: Any | None = None, shift_to_fermi: bool = True, **line_kwargs: Any) -> Any:
        """Plot the DOS with matplotlib (second spin channel drawn negative).

        Theory:
            DOS against energy, the Fermi level marked.

        Algorithm:
            One line per channel.

        Parameters:
            ax: Matplotlib axes (a new figure when ``None``).
            shift_to_fermi: Energies relative to the Fermi level.
            **line_kwargs: Passed to ``ax.plot``.

        Returns:
            The axes.

        Invariants:
            Needs ``matplotlib``; raises ``ImportError`` with an install hint otherwise.

        SIESTA Mapping:
            What a plotting program does with a ``.DOS`` file.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("DensityOfStates.plot needs matplotlib (pip install matplotlib).") from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(5.0, 3.5))
        e = self.energies_ev - (self.fermi_level_ev if shift_to_fermi else 0.0)
        for ich, name in enumerate(self.channels):
            sign = -1.0 if name == "down" else 1.0
            ax.plot(e, sign * self.values[ich], label=name if len(self.channels) > 1 else None, **line_kwargs)
        ax.axvline(0.0 if shift_to_fermi else self.fermi_level_ev, color="0.3", lw=0.6, ls=":")
        ax.set_xlabel("E − E$_F$ (eV)" if shift_to_fermi else "E (eV)")
        ax.set_ylabel("DOS (states/eV)")
        if len(self.channels) > 1:
            ax.legend()
        return ax


@dataclass(frozen=True)
class ProjectedDensityOfStates:
    """Mulliken-projected density of states per orbital, with grouping by atom, species, shell and ``l``.

    Theory:
        See the module description; ``values.sum(axis=1)`` is the total DOS.

    Algorithm:
        Produced by ``Results.pdos`` / ``density_of_states(project=True)``.

    Invariants:
        - ``values`` has shape ``(n_components, n_orb, n_energies)`` in states/eV per cell; components
          ``("total",)`` for ``nspin`` 1 (2 states per band), ``("up", "down")`` for ``nspin`` 2,
          ``("total", "mx", "my", "mz")`` for ``nspin`` 4 and 8 (charge and magnetisation projections).
        - Orbital labels as in ``jax_siesta.observables.populations.orbital_labels``; atoms from zero.

    SIESTA Mapping:
        ``<SystemLabel>.PDOS``.
    """

    energies_ev: np.ndarray
    values: np.ndarray
    components: tuple[str, ...]
    fermi_level_ev: float
    broadening_ev: float
    nspin: int
    orbital_atom: tuple[int, ...]
    orbital_n: tuple[int, ...]
    orbital_l: tuple[int, ...]
    orbital_m: tuple[int, ...]
    orbital_zeta: tuple[int, ...]
    atom_species: tuple[str, ...]
    kpoints_frac: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    @property
    def total(self) -> np.ndarray:
        """Sum over the orbitals ``(n_components, n_energies)``: the DOS (and its magnetisation for spinors)."""
        return self.values.sum(axis=1)

    def select(
        self,
        atoms: Any | None = None,
        species: str | None = None,
        l: int | None = None,  # noqa: E741 - the quantum number
        m: int | None = None,
        n: int | None = None,
        zeta: int | None = None,
    ) -> np.ndarray:
        """Sum of the PDOS over the orbitals matching all given labels.

        Theory:
            Projections onto sets of orbitals add, because the Mulliken weights are additive.

        Algorithm:
            Boolean mask over the orbital labels.

        Parameters:
            atoms: Atom index or indices (from zero).
            species: Species label.
            l: Angular momentum.
            m: Magnetic quantum number.
            n: Principal quantum number of the shell.
            zeta: Zeta index (from one).

        Returns:
            ``(n_components, n_energies)``.

        Invariants:
            With no argument, equal to ``total``.

        SIESTA Mapping:
            What ``fmpdos`` does with a ``.PDOS`` file.
        """
        mask = np.ones(len(self.orbital_atom), dtype=bool)
        oa = np.asarray(self.orbital_atom)
        if atoms is not None:
            mask &= np.isin(oa, np.atleast_1d(np.asarray(atoms)))
        if species is not None:
            mask &= np.array([self.atom_species[a] == species for a in oa], dtype=bool)
        for value, labels in ((l, self.orbital_l), (m, self.orbital_m), (n, self.orbital_n), (zeta, self.orbital_zeta)):
            if value is not None:
                mask &= np.asarray(labels) == value
        return self.values[:, mask, :].sum(axis=1)

    def by_atom(self) -> dict[int, np.ndarray]:
        """PDOS summed per atom, ``{atom: (n_components, n_energies)}``.

        Theory:
            Atom-resolved DOS.

        Algorithm:
            ``select(atoms=i)`` for each atom.

        Returns:
            Dictionary keyed by the atom index (from zero).

        Invariants:
            The values add up to ``total``.

        SIESTA Mapping:
            ``fmpdos`` with an atom selection.
        """
        return {i: self.select(atoms=i) for i in range(len(self.atom_species))}

    def by_species(self) -> dict[str, np.ndarray]:
        """PDOS summed per species label.

        Theory:
            Species-resolved DOS.

        Algorithm:
            ``select(species=...)``.

        Returns:
            Dictionary keyed by the species label.

        Invariants:
            The values add up to ``total``.

        SIESTA Mapping:
            ``fmpdos`` with a species selection.
        """
        return {s: self.select(species=s) for s in dict.fromkeys(self.atom_species)}

    def by_l(self, atoms: Any | None = None, species: str | None = None) -> dict[str, np.ndarray]:
        """PDOS summed per angular momentum (``"s"``, ``"p"``, ...), optionally restricted to atoms or a species.

        Theory:
            Shell-resolved DOS.

        Algorithm:
            ``select(l=..., atoms=..., species=...)``.

        Parameters:
            atoms: Optional atom index or indices.
            species: Optional species label.

        Returns:
            Dictionary keyed by the letter of ``l``.

        Invariants:
            Without restriction the values add up to ``total``.

        SIESTA Mapping:
            ``fmpdos`` with an ``l`` selection.
        """
        return {_L_LETTER[lq]: self.select(atoms=atoms, species=species, l=lq) for lq in sorted(set(self.orbital_l))}

    def to_dict(self) -> dict[str, Any]:
        """The PDOS as plain Python types (for JSON), one record per orbital.

        Theory:
            Machine-readable form.

        Algorithm:
            Lists of the arrays.

        Returns:
            ``{"units", "energies", "components", "fermi_level", "broadening", "nspin", "orbitals"}`` with
            ``orbitals`` a list of ``{"index", "atom", "species", "n", "l", "m", "zeta", "pdos"}`` (index and
            atom from zero; ``pdos`` per component).

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            The contents of ``<SystemLabel>.PDOS``.
        """
        return {
            "units": {"energy": "eV", "pdos": "states/eV per cell"},
            "energies": self.energies_ev.tolist(), "components": list(self.components),
            "fermi_level": self.fermi_level_ev, "broadening": self.broadening_ev, "nspin": self.nspin,
            "orbitals": [
                {"index": i, "atom": int(a), "species": self.atom_species[a], "n": int(n), "l": int(lq), "m": int(m),
                 "zeta": int(z), "pdos": self.values[:, i, :].tolist()}
                for i, (a, n, lq, m, z) in enumerate(zip(
                    self.orbital_atom, self.orbital_n, self.orbital_l, self.orbital_m, self.orbital_zeta, strict=True
                ))
            ],
        }

    def plot(self, ax: Any | None = None, group: str = "species", shift_to_fermi: bool = True) -> Any:
        """Plot the PDOS grouped by ``"species"``, ``"atom"`` or ``"l"`` (charge component), with the total.

        Theory:
            Projected curves under the total DOS.

        Algorithm:
            ``by_species`` / ``by_atom`` / ``by_l`` and one line each.

        Parameters:
            ax: Matplotlib axes (a new figure when ``None``).
            group: Grouping.
            shift_to_fermi: Energies relative to the Fermi level.

        Returns:
            The axes.

        Invariants:
            Needs ``matplotlib``. For ``nspin`` 2 the sum of both channels is drawn.

        SIESTA Mapping:
            What ``fmpdos`` plus a plotting program do.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ProjectedDensityOfStates.plot needs matplotlib (pip install matplotlib).") from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(5.0, 3.5))
        e = self.energies_ev - (self.fermi_level_ev if shift_to_fermi else 0.0)
        if group not in ("species", "atom", "l"):
            raise ValueError(f"plot: group must be 'species', 'atom' or 'l', got {group!r}.")
        groups: dict[Any, np.ndarray] = (
            dict(self.by_species()) if group == "species" else dict(self.by_atom()) if group == "atom" else dict(self.by_l())
        )

        def charge(v: np.ndarray) -> np.ndarray:
            return v.sum(axis=0) if self.nspin == 2 else v[0]

        ax.plot(e, charge(self.total), color="0.2", lw=1.0, label="total")
        for key, v in groups.items():
            ax.plot(e, charge(v), lw=1.0, label=str(key))
        ax.axvline(0.0 if shift_to_fermi else self.fermi_level_ev, color="0.3", lw=0.6, ls=":")
        ax.set_xlabel("E − E$_F$ (eV)" if shift_to_fermi else "E (eV)")
        ax.set_ylabel("PDOS (states/eV)")
        ax.legend()
        return ax


def density_of_states(
    h_sparse: Any,
    overlap: Any,
    pattern: SparsePattern,
    kpoints_frac: Any,
    k_weights: Any,
    nspin: int,
    energies_ev: Any,
    broadening_ev: float,
    project: bool = False,
    k_batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray | None]:
    r"""DOS and (optionally) the Mulliken PDOS of a sparse Hamiltonian on a k-point set.

    Theory:
        See the module description.

    Algorithm:
        For every batch of ``k_batch_size`` k-points: ``band_energies`` (or ``band_states`` and
        ``bloch_overlap`` with ``project``), then per k-point and channel the Gaussians of the states that
        reach the window (within ``6 sigma``) and, with ``project``, ``weights @ gaussians``. Only one batch of
        eigenvectors is held.

    Parameters:
        h_sparse: Hamiltonian ``(n_spin_mat, n_edges)`` in Hartree.
        overlap: Overlap ``(n_edges,)``.
        pattern: Sparse pattern.
        kpoints_frac: k-points ``(n_k, 3)``, fractional.
        k_weights: Weights ``(n_k,)`` (normalised here to sum to one).
        nspin: Spin mode.
        energies_ev: Energy grid (eV).
        broadening_ev: SIESTA's Gaussian width parameter (eV).
        project: Compute the PDOS too.
        k_batch_size: k-points diagonalised at once.

    Returns:
        ``(dos, pdos)``: ``dos`` ``(n_channels, n_E)``; ``pdos`` ``(n_comp, n_orb, n_E)`` or ``None``; states/eV,
        with the factor 2 of ``nspin`` 1 included.

    Invariants:
        ``pdos[c_charge].sum(axis=0) == dos`` (charge components) to rounding; independent of ``k_batch_size``.

    SIESTA Mapping:
        ``pdosk.F90`` / ``pdos2k.F90``.
    """
    if broadening_ev <= 0.0:
        raise ValueError(f"the broadening must be positive, got {broadening_ev} eV.")
    e_grid = np.asarray(energies_ev, dtype=np.float64).reshape(-1)
    kpts = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
    w = np.asarray(k_weights, dtype=np.float64).reshape(-1)
    w = w / w.sum()
    n_ch = 2 if nspin == 2 else 1
    spin_factor = 2.0 if nspin == 1 else 1.0
    n_orb = int(pattern.n_orb)
    dos = np.zeros((n_ch, e_grid.size))
    n_comp = 4 if nspin in (4, 8) else n_ch
    pdos = np.zeros((n_comp, n_orb, e_grid.size)) if project else None
    lo, hi = e_grid.min() - 6.0 * broadening_ev, e_grid.max() + 6.0 * broadening_ev
    step = max(int(k_batch_size), 1)
    for start in range(0, kpts.shape[0], step):
        kb = kpts[start : start + step]
        if project:
            e_ha, coeffs = band_states(h_sparse, overlap, pattern, kb, nspin, k_batch_size=step)
            s_k = bloch_overlap(overlap, pattern, kb)
        else:
            e_ha, coeffs = band_energies(h_sparse, overlap, pattern, kb, nspin, k_batch_size=step), None
        e_ev = np.asarray(e_ha) * HARTREE_TO_EV
        for ik in range(kb.shape[0]):
            wk = w[start + ik] * spin_factor
            for ich in range(n_ch):
                eps = e_ev[ich, ik]
                sel = (eps >= lo) & (eps <= hi)
                if not np.any(sel):
                    continue
                g = gaussian(e_grid[None, :] - eps[sel, None], broadening_ev) * wk  # (n_sel, n_E)
                dos[ich] += g.sum(axis=0)
                if pdos is not None:
                    assert coeffs is not None
                    weights = mulliken_state_weights(coeffs[ich, ik][:, sel], s_k[ik], nspin)  # (n_c, n_orb, n_sel)
                    if nspin == 2:
                        pdos[ich] += weights[0] @ g
                    else:
                        for c in range(weights.shape[0]):
                            pdos[c] += weights[c] @ g
    return dos, pdos


@dataclass(frozen=True)
class FrontierLevels:
    """Highest occupied and lowest unoccupied levels on a k-point set, and the gap.

    Theory:
        With Fermi-Dirac occupations a state is occupied when :math:`f > 1/2`, with the other occupation functions
        when it lies below the Fermi level. The system is reported as metallic (or fractionally occupied) when some
        state has :math:`\\min(|f|, |1 - f|) > 10^{-3}` (for Fermi-Dirac :math:`10^{-3} < f < 1 - 10^{-3}`); otherwise the
        gap is :math:`\\varepsilon_{\\mathrm{LUMO}} - \\varepsilon_{\\mathrm{HOMO}}`, direct when both are at the same
        k-point. ``direct_gap_ev`` is the smallest gap at a single k-point.

    Algorithm:
        Produced by ``frontier_levels``.

    Invariants:
        Energies in eV, k-points fractional; ``gap_ev`` is ``None`` for a metal or when there is no empty state.

    SIESTA Mapping:
        None in SIESTA's output (it prints the Fermi level only).
    """

    homo_ev: float | None
    lumo_ev: float | None
    gap_ev: float | None
    direct_gap_ev: float | None
    homo_k: tuple[float, float, float] | None
    lumo_k: tuple[float, float, float] | None
    direct_k: tuple[float, float, float] | None
    metallic: bool
    n_partial: int
    n_kpoints: int

    @property
    def is_direct(self) -> bool:
        """The gap is at one k-point (HOMO and LUMO at the same k-point)."""
        return self.homo_k is not None and self.homo_k == self.lumo_k

    def to_dict(self) -> dict[str, Any]:
        """The levels as plain Python types (for JSON).

        Theory:
            Machine-readable form.

        Algorithm:
            Field values.

        Returns:
            Dictionary of the fields plus ``"is_direct"`` and ``"units"``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for key in ("homo_k", "lumo_k", "direct_k"):
            out[key] = list(out[key]) if out[key] is not None else None
        out["is_direct"] = self.is_direct
        out["units"] = {"energy": "eV", "k": "fractional"}
        return out


def frontier_levels(
    eigenvalues_ev: Any,
    kpoints_frac: Any,
    fermi_level_ev: float,
    temperature_ev: float,
    occupation_function: str = "fd",
    mp_order: int = 1,
    fermi_levels_ev: tuple[float, float] | None = None,
) -> FrontierLevels:
    """HOMO, LUMO and gap from eigenvalues on a k-point set.

    Theory:
        See ``FrontierLevels``. Methfessel-Paxton occupations leave :math:`[0, 1]` and cold occupations exceed
        one, so "partial" is measured as the distance of :math:`f` from both 0 and 1, and "occupied" as
        :math:`\\varepsilon < \\mu` (the same as :math:`f > 1/2` for Fermi-Dirac).

    Algorithm:
        Occupations of every eigenvalue with the run's occupation function (Fermi-Dirac exactly as before:
        occupied when :math:`f > 1/2`); maximum of the occupied and minimum of the empty ones over all channels
        and k-points; the direct gap per k-point.

    Parameters:
        eigenvalues_ev: ``(n_channels, n_k, n_bands)`` in eV.
        kpoints_frac: k-points ``(n_k, 3)``.
        fermi_level_ev: Fermi level (eV).
        temperature_ev: Electronic temperature ``k_B T`` (eV), positive: the smearing width.
        occupation_function: ``SCFConfig.occupation_function`` (default Fermi-Dirac).
        mp_order: Methfessel-Paxton order (with ``"mp"``).
        fermi_levels_ev: Fermi level of each of two collinear channels (a fixed spin moment), or ``None``.

    Returns:
        ``FrontierLevels``.

    Invariants:
        ``direct_gap_ev >= gap_ev`` when both are given (the direct gap is never smaller than the gap).

    SIESTA Mapping:
        None.
    """
    e = np.asarray(eigenvalues_ev, dtype=np.float64)
    k = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
    kt = max(float(temperature_ev), 1e-12)
    mu: Any = fermi_level_ev
    if fermi_levels_ev is not None and e.shape[0] == 2:
        mu = np.asarray(fermi_levels_ev, dtype=np.float64)[:, None, None]
    if occupation_function.lower() in ("fd", "fermi-dirac"):
        f = 1.0 / (1.0 + np.exp(np.clip((e - mu) / kt, -500.0, 500.0)))
        partial = int(np.count_nonzero((f > 1e-3) & (f < 1.0 - 1e-3)))
        occ = f > 0.5
    else:
        import jax.numpy as jnp

        from jax_siesta.scf.occupations import occupation, occupation_kind

        kind, order = occupation_kind(occupation_function, mp_order)
        f = np.asarray(occupation(jnp.asarray((e - mu) / kt), kind, order))
        partial = int(np.count_nonzero(np.minimum(np.abs(f), np.abs(1.0 - f)) > 1e-3))
        occ = e < mu

    def kp(ik: int) -> tuple[float, float, float]:
        return (float(k[ik, 0]), float(k[ik, 1]), float(k[ik, 2]))

    homo = lumo = None
    homo_k = lumo_k = direct_k = None
    if np.any(occ):
        idx = np.unravel_index(np.argmax(np.where(occ, e, -np.inf)), e.shape)
        homo, homo_k = float(e[idx]), kp(int(idx[1]))
    if np.any(~occ):
        idx = np.unravel_index(np.argmin(np.where(~occ, e, np.inf)), e.shape)
        lumo, lumo_k = float(e[idx]), kp(int(idx[1]))
    gap = direct = None
    if homo is not None and lumo is not None and partial == 0:
        gap = lumo - homo
        per_k_homo = np.where(occ, e, -np.inf).max(axis=(0, 2))
        per_k_lumo = np.where(~occ, e, np.inf).min(axis=(0, 2))
        diff = per_k_lumo - per_k_homo
        ik = int(np.argmin(diff))
        if np.isfinite(diff[ik]):
            direct, direct_k = float(diff[ik]), kp(ik)
    return FrontierLevels(
        homo_ev=homo, lumo_ev=lumo, gap_ev=gap, direct_gap_ev=direct, homo_k=homo_k, lumo_k=lumo_k,
        direct_k=direct_k, metallic=partial > 0, n_partial=partial, n_kpoints=int(k.shape[0]),
    )


__all__ = [
    "DensityOfStates",
    "FrontierLevels",
    "ProjectedDensityOfStates",
    "bloch_overlap",
    "density_of_states",
    "frontier_levels",
    "gaussian",
    "mulliken_state_weights",
]
