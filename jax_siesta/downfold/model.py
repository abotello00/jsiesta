r"""The down-folded lattice model as one object, its driver and its files.

Theory:
    The model of a set of localised orbitals :math:`w_{i\mathbf{R}}` is

    .. math::

        H = \sum_{ij\mathbf{R}\sigma} t_{ij}(\mathbf{R})\, c^\dagger_{i\mathbf{0}\sigma} c_{j\mathbf{R}\sigma} + \frac{1}{2} \sum_{ijkl\,\sigma\sigma'} U_{ijkl}\, c^\dagger_{i\sigma} c^\dagger_{j\sigma'} c_{l\sigma'} c_{k\sigma}, \qquad U_{ijkl} = (ik|U|jl),

    with the hopping integrals :math:`t_{ij}(\mathbf{R}) = \langle w_{i\mathbf{0}}|H_{KS}|w_{j\mathbf{R}}\rangle` and the
    integrals :math:`(ij|U|kl)(\mathbf{R})` of ``jax_siesta.downfold.interaction`` (charge-density order). The
    operator order of the second term is the one of the interaction Hamiltonians of TRIQS
    (``triqs.operators.util``), for which the four-index array is the transposition :math:`U_{ijkl} = (ik|jl)` of
    the stored one. Its two-index reductions are :math:`U^{\sigma\bar\sigma}_{ij} = U_{ijij} = (ii|jj)` and
    :math:`U^{\sigma\sigma}_{ij} = U_{ijij} - U_{ijji} = (ii|jj) - (ij|ji)`.

    The Kohn-Sham hopping integrals contain the mean field of the electrons of the model. What a model solver
    needs to remove it is the occupation matrix :math:`n_{ij} = \langle w_i|\hat\rho|w_j\rangle` (both spins) and the
    interaction; the Hartree and exchange potentials of the model in the cell are

    .. math::

        v^H_{ij} = \sum_{kl} (ij|U|lk)\, n_{kl}, \qquad v^x_{ij} = -\frac{1}{2} \sum_{kl} (ik|U|lj)\, n_{kl} .

Algorithm:
    ``downfold_model`` chains the building blocks: states on the k-mesh, target space (separated bands, or a
    disentangled subspace), pair densities, constrained screening on the wavevectors not related by symmetry,
    and the bare and screened integrals. ``DownfoldedModel`` holds the result in Hartree and Bohr and writes it
    in eV and Angstrom: the hopping integrals in the ``_hr.dat`` format of Wannier90 and everything in one HDF5
    file.

Invariants:
    The bands of the model at the points of the k-mesh are the target bands (separated bands) or lie inside the
    outer bands (entangled bands).

SIESTA Mapping:
    None in SIESTA.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from jax_siesta.downfold.entangled import Disentanglement
from jax_siesta.downfold.interaction import (
    coulomb_integrals,
    kanamori_parameters,
    map_screening_matrix,
    pair_densities,
    reduce_wavevectors,
    screening_matrix,
)
from jax_siesta.downfold.planewaves import PlaneWaveMatrices
from jax_siesta.downfold.polarisation import StaticResponse
from jax_siesta.downfold.target import (
    TargetSpace,
    bands_in_window,
    orbital_index,
    project_target_space,
    wigner_seitz_vectors,
)

__all__ = ["DownfoldedModel", "downfold_model", "read_downfolded_model", "read_hr"]

_L_NAMES = "spdfg"
_M_NAMES = {
    (0, 0): "s",
    (1, -1): "py",
    (1, 0): "pz",
    (1, 1): "px",
    (2, -2): "dxy",
    (2, -1): "dyz",
    (2, 0): "dz2",
    (2, 1): "dxz",
    (2, 2): "dx2-y2",
}


@dataclass(frozen=True)
class DownfoldedModel:
    r"""Hopping integrals and interaction of a down-folded lattice model.

    Theory:
        See the module docstring. Energies are in Hartree and lengths in Bohr, as everywhere below the
        application layer; the files are written in eV and Angstrom.

    Algorithm:
        Built by ``downfold_model`` (or ``Results.downfold``); a frozen container with derived quantities as
        methods.

    Parameters:
        label: Name of the system; prefix of the files.
        cell: Lattice vectors as columns, Bohr.
        orbital_labels: One name per localised orbital.
        centres: Centres of the orbitals ``(n_w, 3)``, Bohr.
        spreads: Quadratic spreads ``(n_w,)``, Bohr^2 (``nan`` when they were not computed).
        hopping_vectors: Integer lattice vectors of the hopping integrals ``(n_r, 3)`` (Wigner-Seitz set).
        hopping_degeneracy: Degeneracies of these vectors ``(n_r,)``.
        hopping: ``t(R)`` of shape ``(n_r, n_w, n_w)``, Hartree, not divided by the degeneracy.
        occupations: Occupation matrix ``(n_w, n_w)``, both spins.
        fermi_level_ha: Fermi level of the Kohn-Sham calculation, Hartree.
        interaction_vectors: Integer lattice vectors of the interaction ``(n_R, 3)``; the first is zero.
        screened: Integrals ``(ij|U|kl)(R)`` of the model, ``(n_R, n_w, n_w, n_w, n_w)``, Hartree (empty when the
            interaction was not computed).
        bare: The same for the bare Coulomb interaction.
        info: Settings and diagnostics of the run (k-mesh, cut-offs, bands, method, smallest singular value,
            head of the inverse dielectric matrix).
        frequency_ha: Imaginary frequency of the screening, Hartree.
        interaction_orbitals: Positions in ``orbital_labels`` of the orbitals that carry the interaction, in the
            order of the indices of the integrals (empty when all orbitals do).

    Invariants:
        ``hopping`` of ``-R`` is the Hermitian conjugate of that of ``R``; ``occupations`` is Hermitian.

    SIESTA Mapping:
        None.
    """

    label: str
    cell: np.ndarray
    orbital_labels: tuple[str, ...]
    centres: np.ndarray
    spreads: np.ndarray
    hopping_vectors: np.ndarray
    hopping_degeneracy: np.ndarray
    hopping: np.ndarray
    occupations: np.ndarray
    fermi_level_ha: float
    interaction_vectors: np.ndarray
    screened: np.ndarray
    bare: np.ndarray
    info: dict[str, Any]
    frequency_ha: float = 0.0
    interaction_orbitals: tuple[int, ...] = ()

    @property
    def n_orbitals(self) -> int:
        """Number of localised orbitals per cell."""
        return int(self.hopping.shape[1])

    @property
    def has_interaction(self) -> bool:
        """Whether the interaction integrals were computed."""
        return self.screened.size > 0

    def hamiltonian(self, kpoints_frac: Any) -> np.ndarray:
        r"""One-body Hamiltonian of the model at arbitrary k-points.

        Theory:
            :math:`H(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}}\, t(\mathbf{R}) / d(\mathbf{R})`.

        Algorithm:
            Fourier sum over the stored lattice vectors.

        Parameters:
            kpoints_frac: Fractional k-points ``(n, 3)``.

        Returns:
            Matrices ``(n, n_w, n_w)`` in Hartree.

        Invariants:
            Hermitian up to the truncation of the lattice sum.

        SIESTA Mapping:
            None.
        """
        k = np.atleast_2d(np.asarray(kpoints_frac, dtype=np.float64))
        phase = np.exp(2j * np.pi * (k @ self.hopping_vectors.T)) / self.hopping_degeneracy[None, :]
        return np.einsum("kr,rij->kij", phase, self.hopping)

    def bands(self, kpoints_frac: Any) -> np.ndarray:
        r"""Bands of the model at arbitrary k-points.

        Theory:
            Eigenvalues of ``hamiltonian``; exact at the points of the k-mesh of the down-folding and an
            interpolation between them.

        Algorithm:
            One Hermitian diagonalisation per k-point.

        Parameters:
            kpoints_frac: Fractional k-points ``(n, 3)``.

        Returns:
            Eigenvalues ``(n, n_w)`` in Hartree, ascending.

        Invariants:
            At the k-points of the mesh the eigenvalues are those of the target space.

        SIESTA Mapping:
            None.
        """
        h = self.hamiltonian(kpoints_frac)
        return np.linalg.eigvalsh(0.5 * (h + np.swapaxes(h.conj(), 1, 2)))

    def _integrals(self, screened: bool) -> np.ndarray:
        if not self.has_interaction:
            raise ValueError("the interaction of this model was not computed")
        return self.screened if screened else self.bare

    def kanamori(self, screened: bool = True) -> tuple[float, float, float]:
        r"""Orbital averages ``U``, ``U'`` and ``J`` of the interaction in the cell.

        Theory:
            :math:`U = \overline{(ii|ii)}`, :math:`U' = \overline{(ii|jj)}` and :math:`J = \overline{(ij|ji)}`
            over the orbitals of the model (``kanamori_parameters``).

        Algorithm:
            Averages of the integrals of the zero lattice vector.

        Parameters:
            screened: The interaction of the model (default) or the bare one.

        Returns:
            ``(U, U', J)`` in Hartree.

        Invariants:
            Meaningful as parameters only when the orbitals are equivalent.

        SIESTA Mapping:
            None.
        """
        return kanamori_parameters(self._integrals(screened)[0])

    def triqs_u_matrix(self, screened: bool = True) -> np.ndarray:
        r"""Four-index interaction of the cell in the index order of the TRIQS interaction Hamiltonians.

        Theory:
            :math:`U_{ijkl} = (ik|U|jl)` for :math:`\frac{1}{2}\sum U_{ijkl}\, c^\dagger_{i\sigma} c^\dagger_{j\sigma'}
            c_{l\sigma'} c_{k\sigma}`, the convention of ``triqs.operators.util.h_int_slater``.

        Algorithm:
            A transposition of the stored integrals of the zero lattice vector.

        Parameters:
            screened: The interaction of the model (default) or the bare one.

        Returns:
            Array ``(n_w, n_w, n_w, n_w)`` in Hartree.

        Invariants:
            ``U[i, j, i, j]`` is the direct and ``U[i, j, j, i]`` the exchange integral.

        SIESTA Mapping:
            None.
        """
        return np.transpose(self._integrals(screened)[0], (0, 2, 1, 3))

    def density_density(self, screened: bool = True) -> tuple[np.ndarray, np.ndarray]:
        r"""Two-index interaction matrices for equal and for opposite spins.

        Theory:
            :math:`U^{\sigma\sigma}_{ij} = (ii|jj) - (ij|ji)` and :math:`U^{\sigma\bar\sigma}_{ij} = (ii|jj)`, the
            matrices ``U`` and ``Uprime`` of ``triqs.operators.util.U_matrix.reduce_4index_to_2index``.

        Algorithm:
            Contractions of the integrals of the zero lattice vector.

        Parameters:
            screened: The interaction of the model (default) or the bare one.

        Returns:
            ``(equal_spin, opposite_spin)``, each ``(n_w, n_w)`` and real, in Hartree.

        Invariants:
            The diagonal of the equal-spin matrix is zero.

        SIESTA Mapping:
            None.
        """
        u = self._integrals(screened)[0]
        direct = np.einsum("iijj->ij", u).real
        exchange = np.einsum("ijji->ij", u).real
        return direct - exchange, direct

    def mean_field(self, screened: bool = True) -> tuple[np.ndarray, np.ndarray]:
        r"""Hartree and exchange potential of the model electrons in the cell.

        Theory:
            :math:`v^H_{ij} = \sum_{kl} (ij|U|lk)\, n_{kl}` and :math:`v^x_{ij} = -\frac{1}{2}\sum_{kl} (ik|U|lj)\,
            n_{kl}` with the occupation matrix of both spins. They are the mean field of the model interaction
            that the Kohn-Sham hopping integrals contain in another form; subtracting them is one of the
            possible double-counting corrections, and the choice is left to the model solver.

        Algorithm:
            Contractions with the integrals of the zero lattice vector and the occupations of the orbitals that
            carry the interaction; the interaction between cells and with the other orbitals of the model is not
            included.

        Parameters:
            screened: The interaction of the model (default) or the bare one.

        Returns:
            ``(hartree, exchange)``, each ``(n_w, n_w)`` in Hartree.

        Invariants:
            Both are Hermitian for the bare interaction, and for the screened one up to the error of the
            screening matrices. For one orbital with occupation ``n`` they are ``U n`` and ``-U n / 2``.

        SIESTA Mapping:
            None.
        """
        u = self._integrals(screened)[0]
        n = self.occupations
        if self.interaction_orbitals:
            n = n[np.ix_(self.interaction_orbitals, self.interaction_orbitals)]
        return np.einsum("ijlk,kl->ij", u, n), -0.5 * np.einsum("iklj,kl->ij", u, n)

    def summary_lines(self) -> list[str]:
        """Text summary in eV and Angstrom (one string per line), as printed by the ``jsiesta`` command.

        Theory:
            The numbers a user checks first: band range, on-site energies, occupations, spreads, the largest
            hopping integrals and the on-site interaction.

        Algorithm:
            Formatting of the stored arrays.

        Returns:
            Lines without newline characters.

        Invariants:
            Energies of the one-body part are relative to the Fermi level.

        SIESTA Mapping:
            None.
        """
        ev, ang = HARTREE_TO_EV, BOHR_TO_ANGSTROM
        home = int(np.flatnonzero(np.all(self.hopping_vectors == 0, axis=1))[0])
        onsite = (self.hopping[home].diagonal().real - self.fermi_level_ha) * ev
        occupation = self.occupations.diagonal().real
        lines = [
            f"downfold: {self.n_orbitals} orbitals, k-mesh {tuple(self.info.get('k_divisions', ()))}, "
            f"bands {self.info.get('bands_text', '')}",
            f"downfold: smallest singular value of the projection {self.info.get('min_singular_value', float('nan')):.3f}",
            "downfold:  orbital            E - E_F (eV)  occupation  spread (Ang^2)  centre (Ang)",
        ]
        for j, name in enumerate(self.orbital_labels):
            c = self.centres[j] * ang
            lines.append(
                f"downfold: {j + 1:3d} {name:<14s} {onsite[j]:12.4f} {occupation[j]:11.4f} {self.spreads[j] * ang * ang:15.4f}"
                f"  {c[0]:8.4f} {c[1]:8.4f} {c[2]:8.4f}"
            )
        hop = np.abs(self.hopping).copy()
        hop[home][np.diag_indices(self.n_orbitals)] = 0.0
        r_max, i_max, j_max = np.unravel_index(int(np.argmax(hop)), hop.shape)
        lines.append(
            f"downfold: largest hopping integral {self.hopping[r_max, i_max, j_max].real * ev:.4f} eV between orbitals "
            f"{i_max + 1} and {j_max + 1} at R = {tuple(int(x) for x in self.hopping_vectors[r_max])}"
        )
        if self.has_interaction:
            head = self.info.get("inverse_dielectric_head")
            if head is not None:
                lines.append(f"downfold: head of the constrained inverse dielectric matrix at q -> 0: {head:.4f}")
            if self.frequency_ha > 0.0:
                lines.append(f"downfold: screening at the imaginary frequency {self.frequency_ha * ev:.4f} eV")
            for name, flag in (("bare", False), ("screened", True)):
                u, u_inter, j_hund = (x * ev for x in self.kanamori(flag))
                lines.append(f"downfold: {name:<8s} U = {u:8.4f}  U' = {u_inter:8.4f}  J = {j_hund:8.4f} eV (orbital averages)")
            for ir in range(1, len(self.interaction_vectors)):
                v = np.einsum("iijj->ij", self.screened[ir]).real.mean() * ev
                lines.append(
                    f"downfold: screened V{tuple(int(x) for x in self.interaction_vectors[ir])} = {v:8.4f} eV (orbital average)"
                )
        return lines

    def write_hr(self, path: str | Path) -> None:
        r"""Write the hopping integrals in the ``_hr.dat`` format of Wannier90.

        Theory:
            The file lists :math:`H_{nm}(\mathbf{R}) = \langle w_{n\mathbf{0}}|H|w_{m\mathbf{R}}\rangle` in eV for the
            lattice vectors of the Wigner-Seitz set with their degeneracies; a reader sums
            :math:`e^{i\mathbf{k}\cdot\mathbf{R}} H(\mathbf{R}) / d(\mathbf{R})`.

        Algorithm:
            Header line, number of orbitals, number of lattice vectors, the degeneracies fifteen per line, then
            one line ``R1 R2 R3 n m Re Im`` per element with ``n`` running fastest (orbital numbers from one).
            The energies are absolute (the Fermi level is in the header line), with ten decimals.

        Parameters:
            path: File to write (by convention ``<label>_hr.dat``).

        Invariants:
            ``read_hr`` returns the stored arrays.

        SIESTA Mapping:
            None. ``seedname_hr.dat`` of Wannier90 (``write_hr = true``).
        """
        n_w = self.n_orbitals
        t = self.hopping * HARTREE_TO_EV
        lines = [
            f" written by jsiesta (down-folding); Fermi level {self.fermi_level_ha * HARTREE_TO_EV:.8f} eV",
            f"{n_w:12d}",
            f"{len(self.hopping_vectors):12d}",
        ]
        deg = [f"{int(d):5d}" for d in self.hopping_degeneracy]
        lines += ["".join(deg[i : i + 15]) for i in range(0, len(deg), 15)]
        for ir, r in enumerate(self.hopping_vectors):
            for m in range(n_w):
                for n in range(n_w):
                    z = t[ir, n, m]
                    lines.append(f"{int(r[0]):5d}{int(r[1]):5d}{int(r[2]):5d}{n + 1:5d}{m + 1:5d}{z.real:18.10f}{z.imag:18.10f}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_hdf5(self, path: str | Path) -> None:
        r"""Write the whole model to one HDF5 file, in eV and Angstrom.

        Theory:
            The file is meant for a model solver (TRIQS): the one-body part, the occupations, the integrals in
            charge-density order for all stored lattice vectors, and the arrays of the cell in the conventions
            of the TRIQS interaction Hamiltonians.

        Algorithm:
            Plain datasets written with ``h5py``. Complex arrays are stored in the layout of the TRIQS archive,
            as real arrays with a last axis of length two (real and imaginary part) and the string attribute
            ``__complex__``; the orbital names as fixed-length byte strings. TRIQS 3.3 reads neither the native
            complex type nor the variable-length strings of ``h5py``. Layout (``n_w`` orbitals).

            - attributes ``format``, ``version``, ``energy_unit``, ``length_unit``, ``label``
            - ``cell`` (lattice vectors as rows), ``fermi_level``
            - ``orbitals/labels``, ``centres``, ``spreads``, ``occupations``
            - ``hopping/vectors``, ``degeneracy``, ``t`` (as in ``_hr.dat``, not divided by the degeneracy)
            - ``interaction/vectors``, ``screened`` and ``bare`` with index order ``[R, i, j, k, l]`` for
              ``(ij|U|kl)(R)``, ``frequency``, ``orbitals`` (from zero, the orbitals the indices refer to)
            - ``interaction/triqs/U``, ``U_bare`` (four-index arrays of the cell, operator order
              ``c+_i c+_j c_l c_k``), ``U_equal_spin``, ``U_opposite_spin`` and the bare ones
            - ``mean_field/hartree``, ``exchange``
            - ``parameters`` (attributes with the settings of the run)

        Parameters:
            path: File to write (by convention ``<label>.downfold.h5``).

        Invariants:
            ``read_downfolded_model`` returns a model equal to this one to rounding.

        SIESTA Mapping:
            None.
        """
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("writing the HDF5 file of the down-folded model needs the h5py package") from exc
        ev, ang = HARTREE_TO_EV, BOHR_TO_ANGSTROM
        with h5py.File(path, "w") as f:
            f.attrs["format"] = "jsiesta-downfold"
            f.attrs["version"] = 1
            f.attrs["energy_unit"] = "eV"
            f.attrs["length_unit"] = "Ang"
            f.attrs["label"] = self.label
            f["cell"] = self.cell.T * ang
            f["fermi_level"] = self.fermi_level_ha * ev
            g = f.create_group("orbitals")
            g["labels"] = np.array([name.encode() for name in self.orbital_labels])
            g["centres"] = self.centres * ang
            g["spreads"] = self.spreads * ang * ang
            _put_complex(g, "occupations", self.occupations)
            g = f.create_group("hopping")
            g["vectors"] = self.hopping_vectors
            g["degeneracy"] = self.hopping_degeneracy
            _put_complex(g, "t", self.hopping * ev)
            if self.has_interaction:
                g = f.create_group("interaction")
                g["vectors"] = self.interaction_vectors
                _put_complex(g, "screened", self.screened * ev)
                _put_complex(g, "bare", self.bare * ev)
                g["frequency"] = self.frequency_ha * ev
                g["orbitals"] = np.array(self.interaction_orbitals or range(self.n_orbitals), dtype=np.int64)
                tg = g.create_group("triqs")
                for suffix, flag in (("", True), ("_bare", False)):
                    _put_complex(tg, "U" + suffix, self.triqs_u_matrix(flag) * ev)
                    equal, opposite = self.density_density(flag)
                    tg["U_equal_spin" + suffix] = equal * ev
                    tg["U_opposite_spin" + suffix] = opposite * ev
                g = f.create_group("mean_field")
                hartree, exchange = self.mean_field()
                _put_complex(g, "hartree", hartree * ev)
                _put_complex(g, "exchange", exchange * ev)
            g = f.create_group("parameters")
            for key, value in self.info.items():
                if value is not None:
                    g.attrs[key] = value


def _put_complex(group: Any, name: str, values: Any) -> None:
    """Store a complex array as TRIQS does: real, with a last axis of length two and the attribute ``__complex__``."""
    z = np.asarray(values, dtype=np.complex128)
    dataset = group.create_dataset(name, data=np.stack([z.real, z.imag], axis=-1))
    dataset.attrs["__complex__"] = "1"


def _get_complex(dataset: Any) -> np.ndarray:
    """Inverse of ``_put_complex``; a dataset without the attribute is returned as stored."""
    values = dataset[...]
    if "__complex__" in dataset.attrs:
        return np.asarray(values[..., 0] + 1j * values[..., 1])
    return np.asarray(values)


def read_hr(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Read a ``_hr.dat`` file of Wannier90.

    Theory:
        See ``DownfoldedModel.write_hr``.

    Algorithm:
        The two orbital columns of every line place the element, so the order of the lines does not matter.

    Parameters:
        path: File to read.

    Returns:
        ``(vectors, degeneracy, t)``: integer lattice vectors ``(n_r, 3)``, their degeneracies, and
        ``t[R, n, m]`` of shape ``(n_r, n_w, n_w)`` in the unit of the file (eV), not divided by the degeneracy.

    Invariants:
        Raises ``ValueError`` when the number of lines does not match the header.

    SIESTA Mapping:
        None.
    """
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    n_w, n_r = int(rows[1]), int(rows[2])
    n_deg = -(-n_r // 15)
    degeneracy = np.array(" ".join(rows[3 : 3 + n_deg]).split(), dtype=np.int64)
    data = np.array([row.split() for row in rows[3 + n_deg :] if row.strip()], dtype=np.float64)
    if len(degeneracy) != n_r or data.shape != (n_r * n_w * n_w, 7):
        raise ValueError(f"{path}: the content does not match the header ({n_w} orbitals, {n_r} lattice vectors)")
    blocks = data.reshape(n_r, n_w * n_w, 7)
    vectors = blocks[:, 0, :3].astype(np.int64)
    t = np.zeros((n_r, n_w, n_w), dtype=np.complex128)
    for ir in range(n_r):
        t[ir, blocks[ir, :, 3].astype(int) - 1, blocks[ir, :, 4].astype(int) - 1] = blocks[ir, :, 5] + 1j * blocks[ir, :, 6]
    return vectors, degeneracy, t


def read_downfolded_model(path: str | Path) -> DownfoldedModel:
    """Read the HDF5 file written by ``DownfoldedModel.write_hdf5``.

    Theory:
        The file holds the model in eV and Angstrom; the object holds it in Hartree and Bohr.

    Algorithm:
        ``h5py`` and the inverse unit conversions.

    Parameters:
        path: File to read.

    Returns:
        The model.

    Invariants:
        Raises ``ValueError`` for a file of another format.

    SIESTA Mapping:
        None.
    """
    import h5py

    ev, ang = HARTREE_TO_EV, BOHR_TO_ANGSTROM
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != "jsiesta-downfold":
            raise ValueError(f"{path} is not a file of a down-folded model")
        n_w = int(f["hopping/t"].shape[1])
        empty = np.zeros((0, n_w, n_w, n_w, n_w), dtype=np.complex128)
        has = "interaction" in f
        subset = tuple(int(j) for j in f["interaction/orbitals"][...]) if has else ()
        info = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in f["parameters"].attrs.items()}
        return DownfoldedModel(
            label=str(f.attrs["label"]),
            cell=f["cell"][...].T / ang,
            orbital_labels=tuple(x.decode() if isinstance(x, bytes) else str(x) for x in f["orbitals/labels"][...]),
            centres=f["orbitals/centres"][...] / ang,
            spreads=f["orbitals/spreads"][...] / (ang * ang),
            hopping_vectors=f["hopping/vectors"][...],
            hopping_degeneracy=f["hopping/degeneracy"][...],
            hopping=_get_complex(f["hopping/t"]) / ev,
            occupations=_get_complex(f["orbitals/occupations"]),
            fermi_level_ha=float(f["fermi_level"][()]) / ev,
            interaction_vectors=f["interaction/vectors"][...] if has else np.zeros((0, 3), dtype=np.int64),
            screened=_get_complex(f["interaction/screened"]) / ev if has else empty,
            bare=_get_complex(f["interaction/bare"]) / ev if has else empty,
            frequency_ha=float(f["interaction/frequency"][()]) / ev if has else 0.0,
            interaction_orbitals=() if subset == tuple(range(n_w)) else subset,
            info=info,
        )


def _trial_orbitals(basis: Any, orbitals: Sequence[Any]) -> tuple[list[Any], tuple[str, ...]]:
    """Trial orbitals and their names from basis indices, ``(atom, l, m[, zeta])`` tuples or linear combinations."""
    trial: list[Any] = []
    labels: list[str] = []
    for number, item in enumerate(orbitals):
        if isinstance(item, int | np.integer):
            index = int(item)
        elif len(item) in (3, 4) and all(isinstance(x, int | np.integer) for x in item):
            index = orbital_index(basis, *(int(x) for x in item))
        else:
            trial.append(item)
            labels.append(f"orbital{number + 1}")
            continue
        trial.append(index)
        ell, m = int(basis.orb_l[index]), int(basis.orb_m[index])
        name = _M_NAMES.get((ell, m), f"{_L_NAMES[ell] if ell < len(_L_NAMES) else 'l' + str(ell)}(m={m})")
        labels.append(f"atom{int(basis.orb_atom[index]) + 1}_{name}")
    return trial, tuple(labels)


def downfold_model(  # noqa: PLR0912, PLR0913, PLR0915
    results: Any,
    orbitals: Sequence[Any],
    bands: Sequence[int] | None = None,
    window_ev: tuple[float, float] | None = None,
    outer_bands: Sequence[int] | None = None,
    frozen_window_ev: tuple[float, float] | None = None,
    method: str = "disentanglement",
    correlated: Sequence[int] | None = None,
    screening_states: Sequence[int] | None = None,
    min_projection: float = 0.0,
    k_divisions: tuple[int, int, int] | None = None,
    cutoff_ha: float = 5.0,
    density_cutoff_ha: float | None = None,
    interaction_vectors: Any | None = None,
    interaction_range_bohr: float = 0.0,
    truncation: int | None = None,
    frequency_ha: float = 0.0,
    closure: bool = True,
    interaction: bool = True,
    spreads: bool = True,
    log: Callable[[str], None] | None = None,
) -> DownfoldedModel:
    r"""Down-fold a converged calculation to a lattice model of localised orbitals.

    Theory:
        Constrained random phase approximation: the interaction of the model is the Coulomb interaction
        screened by all transitions except those inside the target space. Separated bands (``bands`` or
        ``window_ev``) are rotated to the gauge of the projected trial orbitals. Entangled bands
        (``outer_bands``) give a subspace by projection, with the bands of ``frozen_window_ev`` kept exactly;
        the constrained polarisation is then defined by the disentanglement method or by the weighted method.

    Algorithm:
        1. States on the Gamma-centred mesh ``k_divisions`` (``StaticResponse``).
        2. Target space (``project_target_space`` or ``Disentanglement``), hopping integrals on the
           Wigner-Seitz vectors, occupations, centres and spreads.
        3. Pair densities of the (correlated) orbitals up to ``density_cutoff_ha``.
        4. Constrained screening for the wavevectors not related by the space group or time reversal, up to
           ``cutoff_ha``, mapped to the others.
        5. Bare and screened integrals for the requested lattice vectors.

    Parameters:
        results: ``Results`` of a converged calculation without spin polarisation.
        orbitals: Trial orbitals, one per orbital of the model. Each is the index of a basis orbital, a tuple
            ``(atom, l, m)`` or ``(atom, l, m, zeta)`` (atoms from zero, ``m`` as in ``orbital_index``), or a
            linear combination as accepted by ``project_target_space``.
        bands: Indices (from zero) of separated target bands.
        window_ev: Energy window relative to the Fermi level that contains the separated target bands.
        outer_bands: Indices of the bands from which an entangled target space is built.
        frozen_window_ev: Energy window relative to the Fermi level whose bands the model reproduces exactly.
        method: ``"disentanglement"`` or ``"weighted"``; only used with ``outer_bands``.
        correlated: Orbitals of the model (positions in ``orbitals``) whose interaction is computed; default
            all. The hopping integrals are always those of the whole model.
        screening_states: Disentanglement method only; positions among the model states, in ascending order of
            energy, whose mutual transitions are left out of the screening (default all model states).
        min_projection: Outer bands with a smaller summed squared projection on the trial orbitals are left
            out (selection by symmetry, for example the ``pz`` bands of a layer).
        k_divisions: Divisions of the k-mesh, which is also the mesh of wavevectors (default: the k-grid of
            the calculation).
        cutoff_ha: Kinetic-energy cut-off of the plane waves of the dielectric matrix, Hartree.
        density_cutoff_ha: Cut-off of the plane waves of the pair densities (default six times ``cutoff_ha``).
        interaction_vectors: Integer lattice vectors of the interaction besides the zero vector.
        interaction_range_bohr: Adds the lattice vectors of the Wigner-Seitz set up to this length.
        truncation: Index of the lattice vector normal to a layer, for the truncated Coulomb interaction.
        frequency_ha: Imaginary frequency of the screening, Hartree.
        closure: Closure term for the transitions the basis cannot represent.
        interaction: ``False`` stops after the one-body part.
        spreads: Compute centres and spreads on the mesh (otherwise the centres are those of the trial orbitals).
        log: Called with one progress line per step.

    Returns:
        ``DownfoldedModel``.

    Invariants:
        Raises ``ValueError`` unless exactly one of ``bands``, ``window_ev`` and ``outer_bands`` is given, and
        ``NotImplementedError`` for a spin-polarised or spinor calculation.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.symmetry.spacegroup import extract_space_group

    say = log if log is not None else (lambda line: None)
    if results.config.nspin != 1:
        raise NotImplementedError(
            "the driver handles calculations without spin polarisation; for nspin 2 use the building blocks "
            "(one StaticResponse per spin channel)"
        )
    if sum(x is not None for x in (bands, window_ev, outer_bands)) != 1:
        raise ValueError("give exactly one of bands, window_ev and outer_bands")
    if method not in ("disentanglement", "weighted"):
        raise ValueError(f"unknown method {method!r}: disentanglement or weighted")
    structure, basis, pattern = results.structure, results.basis, results.pattern
    divisions = tuple(int(n) for n in (results.k_grid if k_divisions is None else k_divisions))
    if len(divisions) != 3:
        raise ValueError("k_divisions needs three numbers")
    overlap = np.asarray(results.overlap)
    h = np.asarray(results.scf_state.h_sparse)[0]
    fermi = float(results.scf_state.fermi_level_ha)
    temperature = float(results.config.electronic_temp_ha)
    trial, labels = _trial_orbitals(basis, orbitals)
    pw = PlaneWaveMatrices(structure, basis, pattern, results.mesh_shape)

    def response_with(transform: Any = None) -> StaticResponse:
        return StaticResponse(
            structure, pw, pattern, h, overlap, divisions, fermi, temperature_ha=temperature, state_transform=transform  # type: ignore[arg-type]
        )

    plain = response_with()
    say(f"downfold: states on the {divisions[0]} x {divisions[1]} x {divisions[2]} mesh")
    exclude: dict[str, Any]
    response = plain
    if outer_bands is None:
        if bands is None:
            assert window_ev is not None
            bands = bands_in_window(
                plain.energies, fermi + window_ev[0] / HARTREE_TO_EV, fermi + window_ev[1] / HARTREE_TO_EV
            )
        chosen = tuple(int(b) for b in bands)
        if len(chosen) != len(trial):
            raise ValueError(f"{len(chosen)} target bands need as many trial orbitals, not {len(trial)}")
        target = project_target_space(structure, basis, pw, overlap, divisions, plain.energies, plain.coefficients, chosen, trial)  # type: ignore[arg-type]
        exclude = {"exclude_bands": chosen}
        bands_text = f"{chosen[0] + 1} to {chosen[-1] + 1} (separated)"
        if correlated is not None or screening_states is not None:
            raise ValueError("correlated and screening_states need a target space built from outer_bands")
    else:
        frozen = (
            None
            if frozen_window_ev is None
            else (fermi + frozen_window_ev[0] / HARTREE_TO_EV, fermi + frozen_window_ev[1] / HARTREE_TO_EV)
        )
        outer = tuple(int(b) for b in outer_bands)
        dis = Disentanglement(
            structure, basis, pw, overlap, outer, trial, frozen_window=frozen, correlated=correlated,
            min_projection=min_projection,
        )
        target = dis.target_space(divisions, plain.energies, plain.coefficients)  # type: ignore[arg-type]
        if method == "disentanglement":
            if interaction:
                response = response_with(dis.states)
            states = dis.model_bands if screening_states is None else tuple(dis.model_bands[int(i)] for i in screening_states)
            exclude = {"exclude_bands": states}
        else:
            if screening_states is not None:
                raise ValueError("screening_states belongs to the disentanglement method")
            exclude = {"exclude_probability": dis.probabilities}
        bands_text = f"{outer[0] + 1} to {outer[-1] + 1} (outer bands, {method} method)"

    r_hop, degeneracy, hopping = target.hopping()
    occupations = target.occupations(plain.occupations)
    centres = np.asarray(target.centres_guess, dtype=np.float64)
    spread_values = np.full(target.n_orbitals, np.nan)
    if spreads:
        centres, spread_values, _ = target.centres_and_spreads(pw)
    say(f"downfold: target space of {target.n_orbitals} orbitals, smallest singular value {target.singular_values.min():.3f}")

    info: dict[str, Any] = {
        "k_divisions": list(divisions),
        "bands_text": bands_text,
        "min_singular_value": float(target.singular_values.min()),
        "cutoff_ha": float(cutoff_ha),
        "closure": bool(closure),
        "truncation": truncation,
        "method": method if outer_bands is not None else "separated",
    }
    n_w = target.n_orbitals
    r_list: np.ndarray = np.zeros((0, 3), dtype=np.int64)
    screened = bare = np.zeros((0, n_w, n_w, n_w, n_w), dtype=np.complex128)
    if interaction:
        part: TargetSpace = target
        if correlated is not None:
            keep = [int(j) for j in correlated]
            part = target.select(keep)
            info["correlated"] = keep
        density_cutoff = 6.0 * cutoff_ha if density_cutoff_ha is None else float(density_cutoff_ha)
        info["density_cutoff_ha"] = density_cutoff
        vectors: list[tuple[int, ...]] = [(0, 0, 0)]
        if interaction_vectors is not None:
            vectors += [tuple(int(x) for x in v) for v in np.atleast_2d(np.asarray(interaction_vectors, dtype=np.int64))]
        if interaction_range_bohr > 0.0:
            candidates, _ = wigner_seitz_vectors(structure.cell, divisions)  # type: ignore[arg-type]
            length = np.linalg.norm(candidates @ np.asarray(structure.cell, dtype=np.float64).T, axis=1)
            order = np.argsort(length, kind="stable")
            vectors += [tuple(int(x) for x in candidates[i]) for i in order if length[i] <= interaction_range_bohr]
        r_list = np.array(list(dict.fromkeys(vectors)), dtype=np.int64)

        densities = pair_densities(part, pw, density_cutoff)
        group = extract_space_group(structure, results.config)
        q_int, source, operation, reverse = reduce_wavevectors(divisions, group.rotations_frac)  # type: ignore[arg-type]
        irreducible = np.unique(source)
        say(f"downfold: screening at {len(irreducible)} of {len(q_int)} wavevectors (space group {group.spacegroup_number})")
        known = {}
        for count, i in enumerate(irreducible):
            known[int(i)] = screening_matrix(
                response, q_int[i], cutoff_ha, closure=closure, truncation=truncation, frequency_ha=frequency_ha, **exclude
            )
            say(f"downfold: wavevector {count + 1} of {len(irreducible)}, {len(known[int(i)].g_int)} plane waves")
        screening = [
            map_screening_matrix(
                known[int(source[j])], q_int[j], divisions, structure.cell, cutoff_ha,  # type: ignore[arg-type]
                group.rotations_frac[operation[j]], group.translations_frac[operation[j]], bool(reverse[j]),
            )
            for j in range(len(q_int))
        ]
        bare = coulomb_integrals(densities, r_list, truncation=truncation)
        screened = coulomb_integrals(densities, r_list, screening, truncation=truncation)
        info["inverse_dielectric_head"] = float(1.0 + known[0].matrix[0, 0].real)

    return DownfoldedModel(
        label=str(results.label),
        cell=np.asarray(structure.cell, dtype=np.float64),
        orbital_labels=labels,
        centres=np.asarray(centres, dtype=np.float64),
        spreads=np.asarray(spread_values, dtype=np.float64),
        hopping_vectors=np.asarray(r_hop, dtype=np.int64),
        hopping_degeneracy=np.asarray(degeneracy, dtype=np.int64),
        hopping=np.asarray(hopping),
        occupations=np.asarray(occupations),
        fermi_level_ha=fermi,
        interaction_vectors=r_list,
        screened=np.asarray(screened),
        bare=np.asarray(bare),
        frequency_ha=float(frequency_ha),
        interaction_orbitals=tuple(info.get("correlated", ())),
        info=info,
    )
