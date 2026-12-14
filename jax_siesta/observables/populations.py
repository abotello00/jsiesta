r"""Mulliken and Hirshfeld populations: charges and spin moments per orbital, shell and atom.

Theory:
    Mulliken analysis splits the electron count :math:`N = \mathrm{Tr}[D S]` over the basis orbitals,

    .. math::
        q_\mu = \sum_{\nu,\mathbf{T}} \mathrm{Re}\,\big[D_{\mu\nu}(\mathbf{T})\, S_{\nu\mu}(-\mathbf{T})\big],

    the sum running over the sparse pattern with its supercell images, so that :math:`\sum_\mu q_\mu = N`. The
    population of an atom is the sum over its orbitals and its net charge is :math:`Z^{\mathrm{val}}_I - Q_I`.
    The spin moments use the same weights on the spin channels:
    :math:`m_z = D^{\uparrow\uparrow} - D^{\downarrow\downarrow}`, :math:`m_x = 2\,\mathrm{Re}\,D^{\uparrow\downarrow}`,
    :math:`m_y = -2\,\mathrm{Im}\,D^{\uparrow\downarrow}` (Bohr magnetons). Overlap (bond) populations
    :math:`n_{IJ}(\mathbf{T}) = \sum_{\mu\in I,\nu\in J} [D_{\mu\nu}(\mathbf{T}) S_{\mu\nu}(\mathbf{T}) + (\mu\leftrightarrow\nu)]`
    attribute the off-diagonal part to pairs of atoms; on-site net populations plus bond populations add up to
    :math:`N`. Hirshfeld analysis instead divides the density on the mesh with the weights
    :math:`w_I(\mathbf{r}) = \rho^0_I(\mathbf{r}) / \sum_J \rho^0_J(\mathbf{r})` of the free-atom densities.

Algorithm:
    Edge sums with ``numpy.bincount`` (each edge is attributed to its source orbital, as in the spin moments of
    ``StaticObservableEvaluator``). Hirshfeld: the free-atom density of each atom on the mesh from the existing
    neutral-atom kernel (``neutral_atom_grid_differentiable`` called with that atom alone), one atom at a time.

Invariants:
    - Mulliken populations sum to ``Tr[D S]`` (the electron count to SCF precision); the spin populations sum
      to the atomic spin moments of ``Observables.atomic_spin_moments``, which use the same weights.
    - Net on-site populations plus overlap populations equal ``Tr[D S]``.
    - Hirshfeld populations sum to the integral of the density on the mesh (the weights are a partition of
      unity wherever the free-atom densities do not vanish).

SIESTA Mapping:
    ``mulliken.F`` (``WriteMullikenPop`` / ``Charge.Mulliken.Format`` 1 and 2) and ``hirsh.F``
    (``WriteHirshfeldPop`` / ``Charge.Hirshfeld``). SIESTA's Hirshfeld free-atom densities are built from the
    basis orbitals with their free-atom occupations; jsiesta's are those of the neutral-atom potential.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from jax_siesta.core.types import BasisData, SparsePattern, Structure

_L_LETTER = "spdfghi"


def _spin_edge_terms(dm: Any, overlap: Any, nspin: int) -> tuple[np.ndarray, np.ndarray]:
    """``(charge, moment)`` weights of every edge: ``Re(D) S`` summed over spin, and the ``(n_edges, 3)`` moment."""
    d = np.asarray(dm)
    s = np.asarray(overlap, dtype=np.float64).reshape(-1)
    d_re = np.real(d).astype(np.float64)
    moment = np.zeros((s.shape[0], 3), dtype=np.float64)
    if nspin == 1:
        charge = d_re[0] * s
    elif nspin == 2:
        charge = (d_re[0] + d_re[1]) * s
        moment[:, 2] = (d_re[0] - d_re[1]) * s
    elif nspin in (4, 8):
        charge = (d_re[0] + d_re[1]) * s
        moment[:, 0] = 2.0 * d_re[2] * s
        moment[:, 1] = -2.0 * d_re[3] * s
        moment[:, 2] = (d_re[0] - d_re[1]) * s
    else:
        raise ValueError(f"nspin must be 1, 2, 4 or 8, not {nspin}.")
    return charge, moment


@dataclass(frozen=True)
class MullikenPopulations:
    """Mulliken populations per orbital, shell and atom, with the spin moments.

    Theory:
        See the module description: :math:`q_\\mu = \\sum_\\nu \\mathrm{Re}[D_{\\mu\\nu} S_{\\nu\\mu}]` over the pattern
        with its supercell images; the net charge of an atom is its valence charge minus its population.

    Algorithm:
        Filled by ``mulliken_populations``; plain NumPy arrays, the shell and atom sums are properties.

    Invariants:
        - Populations in electrons, charges in units of ``e`` (positive when the atom lost electrons), moments
          in Bohr magnetons. ``orbital_moments`` is zero for ``nspin`` 1 and has only a z component for ``nspin`` 2.
        - ``atom_populations.sum() == orbital_populations.sum() == n_electrons``.
        - Orbital labels: ``orbital_atom`` counts atoms from zero, ``orbital_zeta`` from one (SIESTA's ``z``),
          ``orbital_m`` runs over ``-l..l`` as in the basis.

    SIESTA Mapping:
        The ``mulliken: Atomic and Orbital Populations`` section of a SIESTA output.
    """

    nspin: int
    orbital_populations: np.ndarray
    orbital_moments: np.ndarray
    orbital_atom: tuple[int, ...]
    orbital_shell: tuple[int, ...]
    orbital_n: tuple[int, ...]
    orbital_l: tuple[int, ...]
    orbital_m: tuple[int, ...]
    orbital_zeta: tuple[int, ...]
    atom_species: tuple[str, ...]
    valence_charges: np.ndarray

    @property
    def n_electrons(self) -> float:
        """Total Mulliken population ``Tr[D S]`` (electrons)."""
        return float(self.orbital_populations.sum())

    @property
    def atom_populations(self) -> np.ndarray:
        """Population of each atom ``(n_atoms,)`` in electrons."""
        return np.bincount(np.asarray(self.orbital_atom), weights=self.orbital_populations, minlength=len(self.atom_species))

    @property
    def atom_charges(self) -> np.ndarray:
        """Net charge of each atom (valence charge minus population), in units of e."""
        return self.valence_charges - self.atom_populations

    @property
    def atom_moments(self) -> np.ndarray:
        """Mulliken spin moment of each atom ``(n_atoms, 3)`` in Bohr magnetons."""
        n_at = len(self.atom_species)
        idx = np.asarray(self.orbital_atom)
        return np.stack([np.bincount(idx, weights=self.orbital_moments[:, c], minlength=n_at) for c in range(3)], axis=1)

    @property
    def orbital_spin_populations(self) -> np.ndarray:
        """``(n_orb, 2)`` up and down populations ``(q + m_z)/2, (q - m_z)/2`` (meaningful for ``nspin`` 2)."""
        q, mz = self.orbital_populations, self.orbital_moments[:, 2]
        return np.stack([0.5 * (q + mz), 0.5 * (q - mz)], axis=1)

    def orbital_names(self) -> list[str]:
        """Short name of every orbital, e.g. ``2p(m=-1) z1``.

        Theory:
            The radial shell is given by ``n``, ``l`` and the zeta index, the angular part by ``m``.

        Algorithm:
            String formatting of the orbital labels.

        Returns:
            One string per orbital.

        Invariants:
            Same order as the basis.

        SIESTA Mapping:
            The orbital labels of the Mulliken table of SIESTA (``symfio``).
        """
        return [
            f"{n}{_L_LETTER[lq]}(m={m}) z{z}"
            for n, lq, m, z in zip(self.orbital_n, self.orbital_l, self.orbital_m, self.orbital_zeta, strict=True)
        ]

    def shells(self) -> list[dict[str, Any]]:
        """Populations summed over ``m`` for every radial shell ``(atom, n, l, zeta)``.

        Theory:
            A shell population is the sum of the populations of its ``2l + 1`` orbitals; it is rotationally
            invariant, unlike the populations of the individual ``m`` components.

        Algorithm:
            Groups the orbitals by atom and shell index, in basis order.

        Returns:
            List of ``{"atom", "species", "n", "l", "zeta", "population", "moment"}`` (atom from zero, moment a
            three-vector in Bohr magnetons).

        Invariants:
            The populations of the shells of an atom sum to its population.

        SIESTA Mapping:
            The per-shell lines of SIESTA's Mulliken output for ``Charge.Mulliken.Format`` 1.
        """
        out: list[dict[str, Any]] = []
        index: dict[tuple[int, int], int] = {}
        for i, (ia, sh) in enumerate(zip(self.orbital_atom, self.orbital_shell, strict=True)):
            key = (ia, sh)
            if key not in index:
                index[key] = len(out)
                out.append({
                    "atom": ia, "species": self.atom_species[ia], "n": self.orbital_n[i], "l": self.orbital_l[i],
                    "zeta": self.orbital_zeta[i], "population": 0.0, "moment": np.zeros(3),
                })
            rec = out[index[key]]
            rec["population"] += float(self.orbital_populations[i])
            rec["moment"] = rec["moment"] + self.orbital_moments[i]
        return out

    def to_dict(self, orbitals: bool = True) -> dict[str, Any]:
        """Populations as plain Python types (for JSON).

        Theory:
            Machine-readable form of the analysis.

        Algorithm:
            Lists of the per-atom arrays, and of the per-orbital arrays when ``orbitals``.

        Parameters:
            orbitals: Include the per-orbital populations and labels.

        Returns:
            ``{"units", "atom_species", "atom_populations", "atom_charges", "atom_moments", "n_electrons"}`` plus,
            with ``orbitals``, ``"orbitals"`` (one record per orbital) and ``"shells"``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None (SIESTA writes the table to its standard output).
        """
        out: dict[str, Any] = {
            "units": {"population": "electrons", "charge": "e", "moment": "Bohr magneton"},
            "n_electrons": self.n_electrons,
            "atom_species": list(self.atom_species),
            "atom_populations": self.atom_populations.tolist(),
            "atom_charges": self.atom_charges.tolist(),
            "atom_moments": self.atom_moments.tolist(),
        }
        if orbitals:
            out["orbitals"] = [
                {"atom": int(a), "n": int(n), "l": int(lq), "m": int(m), "zeta": int(z), "population": float(q),
                 "moment": [float(x) for x in mom]}
                for a, n, lq, m, z, q, mom in zip(
                    self.orbital_atom, self.orbital_n, self.orbital_l, self.orbital_m, self.orbital_zeta,
                    self.orbital_populations, self.orbital_moments, strict=True,
                )
            ]
            out["shells"] = [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rec.items()} for rec in self.shells()
            ]
        return out


def orbital_labels(basis: BasisData) -> dict[str, tuple[int, ...]]:
    """Quantum numbers of every basis orbital: atom, shell, ``n``, ``l``, ``m`` and zeta index.

    Theory:
        A numerical atomic orbital is a radial function (``n``, ``l``, zeta) times a real spherical harmonic
        (``m``), centred on an atom.

    Algorithm:
        Reads ``BasisData.orb_*`` and the shell tables (``pao_n``, ``pao_zeta``) of each species.

    Parameters:
        basis: Basis of the structure.

    Returns:
        ``{"atom", "shell", "n", "l", "m", "zeta"}``, tuples of length ``n_orb``.

    Invariants:
        ``zeta`` counts from one; ``m`` runs over ``-l..l``.

    SIESTA Mapping:
        ``cnfigfio``, ``lofio``, ``mofio``, ``zetafio`` of ``atmfuncs``.
    """
    sp = basis.species
    shell = tuple(int(x) for x in basis.orb_shell)
    spec = tuple(int(x) for x in basis.orb_species)
    return {
        "atom": tuple(int(x) for x in basis.orb_atom),
        "shell": shell,
        "n": tuple(int(sp[s].pao_n[sh]) for s, sh in zip(spec, shell, strict=True)),
        "l": tuple(int(x) for x in basis.orb_l),
        "m": tuple(int(x) for x in basis.orb_m),
        "zeta": tuple(int(sp[s].pao_zeta[sh]) for s, sh in zip(spec, shell, strict=True)),
    }


def mulliken_populations(
    dm: Any, overlap: Any, pattern: SparsePattern, basis: BasisData, structure: Structure, nspin: int
) -> MullikenPopulations:
    r"""Mulliken populations and spin moments of a density matrix.

    Theory:
        :math:`q_\mu = \sum_{e:\,\mathrm{src}(e)=\mu} \mathrm{Re}\,D_e S_e` over the edges of the pattern (supercell
        images included); with the real symmetric overlap this is :math:`(D S)_{\mu\mu}` summed over the images.
        Spin channels as in the module description.

    Algorithm:
        ``numpy.bincount`` of the edge weights over the source orbitals.

    Parameters:
        dm: Density matrix ``(n_spin_mat, n_edges)`` (e.g. ``SCFState.dm_out``); complex for ``nspin`` 4 and 8.
        overlap: Overlap ``(n_edges,)`` on the same pattern.
        pattern: ``SparsePattern``.
        basis: ``BasisData`` of the structure.
        structure: ``Structure`` (species labels and valence charges per atom).
        nspin: Spin mode 1, 2, 4 or 8.

    Returns:
        ``MullikenPopulations``.

    Invariants:
        The orbital populations sum to ``Tr[D S]``; the atomic moments equal ``Observables.atomic_spin_moments``
        (same formula).

    SIESTA Mapping:
        ``mulliken.F``, option 1 (atomic and orbital populations).
    """
    charge, moment = _spin_edge_terms(dm, overlap, nspin)
    src = np.asarray(pattern.src_orb, dtype=np.int64)
    n_orb = int(basis.n_orb)
    q = np.bincount(src, weights=charge, minlength=n_orb)
    m = np.stack([np.bincount(src, weights=moment[:, c], minlength=n_orb) for c in range(3)], axis=1)
    labels = orbital_labels(basis)
    species = tuple(structure.species_labels[i] for i in structure.species_indices)
    valence = np.array([float(basis.species[i].valence_charge) for i in structure.species_indices], dtype=np.float64)
    return MullikenPopulations(
        nspin=int(nspin), orbital_populations=q, orbital_moments=m, orbital_atom=labels["atom"],
        orbital_shell=labels["shell"], orbital_n=labels["n"], orbital_l=labels["l"], orbital_m=labels["m"],
        orbital_zeta=labels["zeta"], atom_species=species, valence_charges=valence,
    )


def overlap_populations(
    dm: Any, overlap: Any, pattern: SparsePattern, basis: BasisData, structure: Structure, nspin: int
) -> list[dict[str, Any]]:
    r"""Mulliken overlap (bond) populations between pairs of atoms, and the net on-site populations.

    Theory:
        :math:`n_{IJ}(\mathbf{T}) = \sum_{\mu\in I,\,\nu\in J} D_{\mu\nu}(\mathbf{T}) S_{\mu\nu}(\mathbf{T})` summed over
        both orientations of the pair, so that a bond is counted once; the entry ``I = J``, ``T = 0`` is the net
        population of the atom. Positive values indicate bonding, negative antibonding overlap.

    Algorithm:
        Groups the charge weights of the edges by ``(atom of src, atom of dst, lattice shift)`` and merges each
        pair with its transpose.

    Parameters:
        dm: Density matrix ``(n_spin_mat, n_edges)``.
        overlap: Overlap ``(n_edges,)``.
        pattern: ``SparsePattern``.
        basis: ``BasisData``.
        structure: ``Structure`` (for the distances).
        nspin: Spin mode.

    Returns:
        List of ``{"atom_i", "atom_j", "shift", "distance_bohr", "population"}`` (atoms from zero; ``shift`` the
        lattice vector of ``j`` in units of the cell vectors), sorted by distance; on-site entries have
        ``atom_i == atom_j`` and ``shift == (0, 0, 0)``.

    Invariants:
        The populations of all entries add up to ``Tr[D S]``.

    SIESTA Mapping:
        ``mulliken.F`` option 2 (atomic overlap populations); SIESTA prints a matrix over the atoms of the
        supercell, jsiesta one entry per pair and lattice vector.
    """
    charge, _ = _spin_edge_terms(dm, overlap, nspin)
    oa = np.asarray(basis.orb_atom, dtype=np.int64)
    src = np.asarray(pattern.src_orb, dtype=np.int64)
    dst = np.asarray(pattern.dst_unit_orb, dtype=np.int64)
    shifts = np.asarray(pattern.cell_shifts, dtype=np.int64)[np.asarray(pattern.edge_cell_idx, dtype=np.int64)]
    acc: dict[tuple[int, int, int, int, int], float] = {}
    for ia, ja, t, w in zip(oa[src], oa[dst], shifts, charge, strict=True):
        key = (int(ia), int(ja), int(t[0]), int(t[1]), int(t[2]))
        rev = (int(ja), int(ia), -int(t[0]), -int(t[1]), -int(t[2]))
        k = min(key, rev)
        acc[k] = acc.get(k, 0.0) + float(w)
    cell = np.asarray(structure.cell, dtype=np.float64)
    pos = np.asarray(structure.positions, dtype=np.float64)
    out = []
    for (ia, ja, t0, t1, t2), value in acc.items():
        d = float(np.linalg.norm(pos[ja] + cell @ np.array([t0, t1, t2], dtype=np.float64) - pos[ia]))
        out.append({"atom_i": ia, "atom_j": ja, "shift": (t0, t1, t2), "distance_bohr": d, "population": value})
    out.sort(key=lambda r: (r["distance_bohr"], r["atom_i"], r["atom_j"], r["shift"]))
    return out


@dataclass(frozen=True)
class HirshfeldPopulations:
    """Hirshfeld populations, charges and spin moments of the atoms.

    Theory:
        :math:`Q_I = \\int \\rho(\\mathbf{r})\\, w_I(\\mathbf{r})\\, dV` with
        :math:`w_I = \\rho^0_I / \\sum_J \\rho^0_J` (free-atom valence densities); charge
        :math:`Z^{\\mathrm{val}}_I - Q_I`; moments with the magnetisation density in place of :math:`\\rho`.

    Algorithm:
        Filled by ``hirshfeld_populations``.

    Invariants:
        ``atom_populations.sum()`` equals the integral of the density on the mesh (not exactly the electron
        count: the mesh integral differs from it by the discretisation error).

    SIESTA Mapping:
        ``hirsh.F`` (``WriteHirshfeldPop``).
    """

    atom_species: tuple[str, ...]
    atom_populations: np.ndarray
    atom_moments: np.ndarray
    valence_charges: np.ndarray
    density_integral: float

    @property
    def atom_charges(self) -> np.ndarray:
        """Net Hirshfeld charge of each atom in units of e."""
        return self.valence_charges - self.atom_populations

    def to_dict(self) -> dict[str, Any]:
        """Hirshfeld populations as plain Python types (for JSON).

        Theory:
            Machine-readable form of the analysis.

        Algorithm:
            Lists of the arrays.

        Returns:
            ``{"units", "atom_species", "atom_populations", "atom_charges", "atom_moments", "density_integral"}``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        return {
            "units": {"population": "electrons", "charge": "e", "moment": "Bohr magneton"},
            "atom_species": list(self.atom_species),
            "atom_populations": self.atom_populations.tolist(),
            "atom_charges": self.atom_charges.tolist(),
            "atom_moments": self.atom_moments.tolist(),
            "density_integral": self.density_integral,
        }


def free_atom_densities(structure: Structure, basis: BasisData, mesh_shape: tuple[int, int, int]) -> Any:
    """Free-atom valence density of each atom on the mesh, one atom at a time (a generator of arrays).

    Theory:
        The neutral-atom density :math:`\\rho^{\\mathrm{NA}} = \\sum_I \\rho^0_I` of the code is a superposition of
        spherical free-atom valence densities (``SpeciesData.rho_na``, the valence density of the pseudopotential
        file normalised to the valence charge); each term is a free-atom density.

    Algorithm:
        The compiled neutral-atom kernel (``neutral_atom_grid_differentiable``) called with a single atom; no new
        compiled code. Each call costs one pass over the mesh points within the atom's range.

    Parameters:
        structure: Geometry.
        basis: Basis of the structure (species tables).
        mesh_shape: Real-space mesh.

    Returns:
        Generator of ``(atom index, density (N1, N2, N3) in e/Bohr^3)``.

    Invariants:
        The densities summed over the atoms equal the neutral-atom density of the run on the same mesh.

    SIESTA Mapping:
        ``rhoatm`` contributions of ``dhscf`` (SIESTA builds them from the basis orbitals instead).
    """
    from jax_siesta.grid.mesh import _pack_na_buffers, neutral_atom_grid_differentiable

    na_packed = _pack_na_buffers(structure, basis)
    mesh = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
    species = np.asarray(structure.species_indices, dtype=np.int32)
    for ia in range(structure.n_atoms):
        single = dict(na_packed)
        single["atom_species"] = jnp.asarray(species[ia : ia + 1], dtype=jnp.int32)
        rho_i, _, _ = neutral_atom_grid_differentiable(structure.positions[ia : ia + 1], structure.cell, single, mesh)
        yield ia, np.asarray(rho_i, dtype=np.float64)


def hirshfeld_populations(
    structure: Structure,
    basis: BasisData,
    rho_total: Any,
    magnetization: Any | None = None,
    rho_atoms: Any | None = None,
) -> HirshfeldPopulations:
    r"""Hirshfeld populations of a density on the mesh.

    Theory:
        :math:`Q_I = \int \rho\, \rho^0_I / \rho^{\mathrm{NA}}\, dV`, :math:`\rho^{\mathrm{NA}} = \sum_J \rho^0_J`;
        points where :math:`\rho^{\mathrm{NA}} < 10^{-12}` e/Bohr^3 get no weight. Moments with the magnetisation
        density in place of :math:`\rho`.

    Algorithm:
        ``free_atom_densities`` one atom at a time (only one per-atom array is held), mesh sums times the volume
        element.

    Parameters:
        structure: Geometry.
        basis: Basis.
        rho_total: Valence density on the mesh ``(N1, N2, N3)`` (e/Bohr^3).
        magnetization: Optional magnetisation density ``(3, N1, N2, N3)`` (Bohr magnetons per Bohr^3).
        rho_atoms: Optional sum of the free-atom densities ``(N1, N2, N3)``; computed when omitted.

    Returns:
        ``HirshfeldPopulations``.

    Invariants:
        The populations sum to the mesh integral of the density where the free-atom densities do not vanish.

    SIESTA Mapping:
        ``hirsh.F``.
    """
    dens = np.asarray(rho_total, dtype=np.float64)
    mesh = (int(dens.shape[0]), int(dens.shape[1]), int(dens.shape[2]))
    mag = np.zeros((3, *mesh)) if magnetization is None else np.asarray(magnetization, dtype=np.float64)
    dvol = float(structure.volume) / float(np.prod(mesh))
    if rho_atoms is None:
        rho_atoms = np.zeros(mesh)
        for _, r_i in free_atom_densities(structure, basis, mesh):
            rho_atoms = rho_atoms + r_i
    total0 = np.asarray(rho_atoms, dtype=np.float64)
    inv = np.where(total0 > 1e-12, 1.0 / np.maximum(total0, 1e-12), 0.0)
    pops = np.zeros(structure.n_atoms)
    moms = np.zeros((structure.n_atoms, 3))
    for ia, r_i in free_atom_densities(structure, basis, mesh):
        w = r_i * inv
        pops[ia] = dvol * float(np.sum(dens * w))
        moms[ia] = dvol * np.einsum("cxyz,xyz->c", mag, w)
    valence = np.array([float(basis.species[i].valence_charge) for i in structure.species_indices])
    return HirshfeldPopulations(
        atom_species=tuple(structure.species_labels[i] for i in structure.species_indices), atom_populations=pops,
        atom_moments=moms, valence_charges=valence, density_integral=dvol * float(np.sum(dens * (total0 > 1e-12))),
    )


__all__ = [
    "HirshfeldPopulations",
    "MullikenPopulations",
    "free_atom_densities",
    "hirshfeld_populations",
    "mulliken_populations",
    "orbital_labels",
    "overlap_populations",
]
