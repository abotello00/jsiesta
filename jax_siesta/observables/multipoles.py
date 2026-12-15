r"""Electric dipole moment of a converged state, for the lattice directions that have vacuum.

Theory:
    The dipole of electrons and ions is :math:`\mathbf p = \sum_I Z_I \mathbf R_I - \int \mathbf r\,\rho\,dV`
    (atomic units, :math:`e = 1`, electrons counted positive in :math:`\rho`). With the neutral-atom split
    :math:`\rho = \rho^{\mathrm{NA}} + \delta\rho`, every atom contributes a neutral, spherical charge
    :math:`Z_I\delta(\mathbf r - \mathbf R_I) - \rho^0_I` of finite range, whose dipole is zero; what is left is

    .. math::
        \mathbf p = -\int (\mathbf r - \mathbf r_0)\,\delta\rho\,dV - q\,\mathbf r_0 \;\to\;
        p_i = -\,dV \sum_m z_{i,m}\,\delta\rho_m + z_{i,0}\,dV\sum_m \delta\rho_m,

    computed on the mesh, where :math:`z_{i,m} = h_i(u_{i,m} - \tfrac12)` is the height of mesh point :math:`m`
    along the unit normal :math:`\hat{\mathbf n}_i = \mathbf b_i/|\mathbf b_i|` of the lattice planes, measured in
    the cell cut at the vacuum plane of direction :math:`i` (``jax_siesta.grid.electrostatics.vacuum_cut``), and
    :math:`z_{i,0}` the mean height of the atoms (SIESTA's origin; it matters for a charged system only, for which
    the dipole depends on the origin). The mesh integral of the free-atom densities carries a small egg-box
    dipole of its own; the dipole computed here is the one of the mesh charge :math:`\delta\rho`, which is the one
    that produces the field of the periodic images and the one the slab dipole correction removes.

    A component is defined only along a direction with vacuum: in a solid the dipole of the cell depends on where
    the cell is cut (the modern theory of polarisation makes it a multivalued Berry phase), so it is reported as
    undefined. :math:`p_i = \mathbf p\cdot\hat{\mathbf n}_i`; when the three directions have vacuum the Cartesian
    vector follows from the three projections. Positive :math:`p_i`: positive charge displaced along
    :math:`+\hat{\mathbf n}_i`.

Algorithm:
    One density evaluation from the density matrix (``rhoofd``) and one neutral-atom evaluation, plane sums
    along each vacuum direction. Cost of the order of one SCF iteration's grid work.

Invariants:
    - Independent of a rigid translation of the system across the cell boundary (the cut moves with it), to the
      egg-box variation of the mesh.
    - ``normal_e_bohr[i]`` is NaN where ``vacuum.has_vacuum[i]`` is false; ``vector_e_bohr`` has NaN components
      where it is not determined.

SIESTA Mapping:
    ``dipole_charge`` in ``dipole.F90`` (called from ``dhscf.F`` for every shape but bulk; SIESTA prints
    "Electric dipole (a.u.)" and "(Debye)" in ``siesta_analysis.F90``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_siesta.core.types import BOHR_TO_ANGSTROM, BasisData, SparsePattern, Structure
from jax_siesta.grid.electrostatics import (
    E_BOHR_TO_DEBYE,
    VacuumAnalysis,
    analyse_vacuum,
    planar_average,
    plane_spacing,
)


@dataclass(frozen=True)
class DipoleMoment:
    """Dipole moment of a cell along its vacuum directions.

    Theory:
        See the module description.

    Algorithm:
        Built by ``dipole_moment``.

    Invariants:
        - ``normal_e_bohr[i]`` is :math:`\\mathbf p\\cdot\\mathbf b_i/|\\mathbf b_i|` (e Bohr) or NaN without vacuum
          along ``a_i``.
        - ``vector_e_bohr`` is the Cartesian vector: complete when the three directions have vacuum; otherwise
          the components along Cartesian axes that are lattice-plane normals of vacuum directions, NaN elsewhere.
        - ``density_at_cut[i]`` is the planar average of the converged density at the cut (e/Bohr^3).

    SIESTA Mapping:
        SIESTA's ``dipol`` (e Bohr; printed in Debye).
    """

    normal_e_bohr: tuple[float, float, float]
    vector_e_bohr: tuple[float, float, float]
    vacuum: VacuumAnalysis
    density_at_cut: tuple[float, float, float]
    origin_heights_bohr: tuple[float, float, float]
    charge_e: float

    @property
    def defined(self) -> bool:
        """Whether at least one component is defined (vacuum along at least one lattice vector)."""
        return bool(np.any(np.isfinite(self.vector_e_bohr)) or np.any(np.isfinite(self.normal_e_bohr)))

    @property
    def vector_e_ang(self) -> np.ndarray:
        """Cartesian dipole in e Angstrom (NaN where undefined)."""
        return np.asarray(self.vector_e_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM

    @property
    def vector_debye(self) -> np.ndarray:
        """Cartesian dipole in Debye (NaN where undefined)."""
        return np.asarray(self.vector_e_bohr, dtype=np.float64) * E_BOHR_TO_DEBYE

    def to_dict(self) -> dict[str, Any]:
        """Plain values for ``<label>.json`` (``None`` for undefined components).

        Theory:
            See the class.

        Algorithm:
            Units e Angstrom and Debye; NaN becomes ``None``.

        Returns:
            Dictionary of JSON values.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """

        def clean(x: Any) -> list[float | None]:
            return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, dtype=np.float64)]

        return {
            "vector_e_ang": clean(self.vector_e_ang),
            "vector_debye": clean(self.vector_debye),
            "normal_e_ang": clean(np.asarray(self.normal_e_bohr) * BOHR_TO_ANGSTROM),
            "normal_debye": clean(np.asarray(self.normal_e_bohr) * E_BOHR_TO_DEBYE),
            "vacuum": self.vacuum.to_dict(),
            "density_at_cut": list(self.density_at_cut),
            "charge_e": self.charge_e,
        }


@partial(jax.jit, static_argnames=("mesh_shape", "nspin"))
def _delta_rho(
    dm_real: jax.Array, positions: jax.Array, cell: jax.Array, packed: Any, na_packed: Any, *,
    mesh_shape: tuple[int, int, int], nspin: int,
) -> tuple[jax.Array, jax.Array]:
    """``(rho_total, rho_total - rho_NA)`` on the mesh."""
    from jax_siesta.grid.mesh import neutral_atom_grid_differentiable, rhoofd_differentiable

    rho = rhoofd_differentiable(dm_real, positions, cell, packed, mesh_shape, nspin)
    rho_tot = rho[0] if nspin == 1 else rho[0] + rho[1]
    rho_na, _, _ = neutral_atom_grid_differentiable(positions, cell, na_packed, mesh_shape)
    return rho_tot, rho_tot - rho_na


def dipole_from_grid(
    delta_rho: Any, cell: Any, positions: Any, vacuum: VacuumAnalysis, rho: Any | None = None,
) -> DipoleMoment:
    """Dipole of a mesh charge :math:`\\delta\\rho` along the vacuum directions of ``vacuum``.

    Theory:
        See the module description.

    Algorithm:
        Plane sums of ``delta_rho`` against the heights :math:`h_i(u - 1/2)` of the cut cell; the origin is the
        mean height of the atoms in the cut cell.

    Parameters:
        delta_rho: :math:`\\rho - \\rho^{\\mathrm{NA}}` ``(N1, N2, N3)`` (e/Bohr^3).
        cell: Lattice vectors as columns (Bohr).
        positions: Atomic positions (Bohr), ``(n_atoms, 3)``.
        vacuum: Vacuum directions and cuts (``analyse_vacuum``).
        rho: Converged density for ``density_at_cut`` (optional).

    Returns:
        ``DipoleMoment``.

    Invariants:
        Components without vacuum are NaN.

    SIESTA Mapping:
        ``dipole_charge``.
    """
    dr = np.asarray(delta_rho, dtype=np.float64)
    a = np.asarray(cell, dtype=np.float64)
    vol = float(abs(np.linalg.det(a)))
    dvol = vol / float(dr.size)
    frac_atoms = np.asarray(positions, dtype=np.float64) @ np.linalg.inv(a).T
    charge = -dvol * float(dr.sum())  # q of the cell (ions minus electrons)
    normal = [np.nan, np.nan, np.nan]
    origins = [np.nan, np.nan, np.nan]
    at_cut = [np.nan, np.nan, np.nan]
    for ax in range(3):
        if rho is not None:
            prof = planar_average(rho, ax)
            k = int(round(vacuum.cuts[ax] * prof.shape[0] - 0.5)) % prof.shape[0]
            at_cut[ax] = float(0.5 * (prof[k] + prof[(k + 1) % prof.shape[0]]))
        if not vacuum.has_vacuum[ax]:
            continue
        n = dr.shape[ax]
        h = plane_spacing(a, ax)
        z = h * (np.mod(np.arange(n) / n - vacuum.cuts[ax], 1.0) - 0.5)
        plane = planar_average(dr, ax) * (dr.size / n)  # plane sums
        z0 = float(np.mean(h * (np.mod(frac_atoms[:, ax] - vacuum.cuts[ax], 1.0) - 0.5)))
        normal[ax] = -dvol * float(np.sum(z * plane)) - charge * z0
        origins[ax] = z0
    n_hat = np.linalg.inv(a)
    n_hat = n_hat / np.linalg.norm(n_hat, axis=1, keepdims=True)  # rows: unit normals b_i / |b_i|
    vec = np.full(3, np.nan)
    if all(vacuum.has_vacuum):
        vec = np.linalg.solve(n_hat, np.asarray(normal))
    else:
        for ax in vacuum.axes:
            alpha = int(np.argmax(np.abs(n_hat[ax])))
            if abs(abs(n_hat[ax, alpha]) - 1.0) < 1e-10:
                vec[alpha] = float(np.sign(n_hat[ax, alpha])) * normal[ax]
    return DipoleMoment(
        normal_e_bohr=tuple(float(x) for x in normal),  # type: ignore[arg-type]
        vector_e_bohr=tuple(float(x) for x in vec),  # type: ignore[arg-type]
        vacuum=vacuum,
        density_at_cut=tuple(at_cut),  # type: ignore[arg-type]
        origin_heights_bohr=tuple(origins),  # type: ignore[arg-type]
        charge_e=charge,
    )


def dipole_moment(
    structure: Structure, basis: BasisData, pattern: SparsePattern, dm: Any, mesh_shape: tuple[int, int, int],
    nspin: int, vacuum: VacuumAnalysis | None = None,
) -> DipoleMoment:
    """Dipole moment of the state of a density matrix along the vacuum directions of its cell.

    Theory:
        See the module description.

    Algorithm:
        ``rhoofd`` and the neutral-atom density on the mesh of the run; the vacuum directions and cuts from the
        free-atom density (``analyse_vacuum``) unless given; ``dipole_from_grid``. A direction counts as vacuum
        only if both the free-atom density and the converged density at the cut are below the threshold.

    Parameters:
        structure: Geometry.
        basis: Its basis.
        pattern: Sparse pattern of ``dm``.
        dm: Density matrix ``(n_spin_mat, n_edges)`` (real part used).
        mesh_shape: Mesh of the run.
        nspin: Spin mode.
        vacuum: Precomputed ``VacuumAnalysis`` (e.g. ``ElectrostaticSetup.vacuum``).

    Returns:
        ``DipoleMoment``.

    Invariants:
        No component in a bulk direction.

    SIESTA Mapping:
        ``dipole_charge``.
    """
    from jax_siesta.grid.mesh import _pack_basis_grid_buffers, _pack_na_buffers

    mesh = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
    d = jnp.asarray(dm)
    d_real = jnp.real(d) if jnp.iscomplexobj(d) else d
    rho, dr = _delta_rho(
        d_real, structure.positions, structure.cell, _pack_basis_grid_buffers(basis, pattern),
        _pack_na_buffers(structure, basis), mesh_shape=mesh, nspin=nspin,
    )
    rho_np = np.asarray(rho, dtype=np.float64)
    if vacuum is None:
        vacuum = analyse_vacuum(rho_np - np.asarray(dr, dtype=np.float64), structure.pbc)
    out = dipole_from_grid(dr, structure.cell, structure.positions, vacuum, rho=rho_np)
    # A direction whose cut plane carries converged density (electrons spilling into the "vacuum") is not one.
    spill = tuple(
        bool(vacuum.has_vacuum[i] and not vacuum.declared[i] and out.density_at_cut[i] > vacuum.threshold)
        for i in range(3)
    )
    if any(spill):
        vac2 = VacuumAnalysis(
            has_vacuum=tuple(vacuum.has_vacuum[i] and not spill[i] for i in range(3)),  # type: ignore[arg-type]
            cuts=vacuum.cuts, density_at_cut=vacuum.density_at_cut, declared=vacuum.declared,
            threshold=vacuum.threshold,
        )
        out = dipole_from_grid(dr, structure.cell, structure.positions, vac2, rho=rho_np)
    return out


__all__ = ["DipoleMoment", "dipole_from_grid", "dipole_moment"]
