r"""Volumetric data of a converged state: densities and potentials on the real-space mesh.

Theory:
    The valence density is :math:`\rho(\mathbf{r}) = \sum_{\mu\nu\mathbf{T}} D_{\mu\nu}(\mathbf{T})\phi_\mu(\mathbf{r})
    \phi_\nu(\mathbf{r} - \mathbf{T})` on the mesh points :math:`\mathbf{r}_p = A\,(i_1/N_1, i_2/N_2, i_3/N_3)`.
    The code splits the electrostatics with the neutral-atom density
    :math:`\rho^{\mathrm{NA}} = \sum_I \rho^0_I` (superposition of free-atom valence densities): the neutral-atom
    potential :math:`V_{\mathrm{NA}} = \sum_I [V^{\mathrm{loc}}_I + V_H[\rho^0_I]]` is short ranged, and the
    Hartree potential :math:`V_H[\delta\rho]` of :math:`\delta\rho = \rho - \rho^{\mathrm{NA}}` is solved on the mesh
    with the :math:`\mathbf{G} = 0` component removed. Their sum
    :math:`V_{\mathrm{es}} = V_{\mathrm{NA}} + V_H[\delta\rho] = \sum_I V^{\mathrm{loc}}_I + V_H[\rho]` is the total
    electrostatic potential of electrons and ions (local pseudopotential part), which SIESTA writes to
    ``<SystemLabel>.VH``; adding :math:`V_{\mathrm{xc}}` gives the total local potential of ``<SystemLabel>.VT``.

Algorithm:
    One ``rhoofd`` call from the final density matrix, one neutral-atom call (``rho_NA``, ``V_NA``, core
    density), one FFT Poisson solve (``GridOps.hartree_potential``) and, for the total potential, one
    exchange-correlation evaluation (``LibxcFFIEvaluator``); nothing is recomputed self-consistently and only
    the requested functions are evaluated.

Invariants:
    - :math:`\int\rho\,dV = N` to the accuracy of the mesh; :math:`\int\delta\rho\,dV \approx 0`.
    - :math:`G^2\,\hat V_H(\mathbf{G}) = 4\pi\,\widehat{\delta\rho}(\mathbf{G})` for :math:`\mathbf{G}\ne 0` and
      :math:`\hat V_H(0) = 0` (mean of :math:`V_H` zero).
    - Densities in e/Bohr^3, potentials in Hartree; the arrays are not symmetrised (with ``use_symmetry`` the SCF
      density was, so they differ from it by the mesh aliasing of the group only).

SIESTA Mapping:
    ``SaveRho`` (``.RHO``), ``SaveDeltaRho`` (``.DRHO``), ``SaveElectrostaticPotential`` (``.VH``),
    ``SaveNeutralAtomPotential`` (``.VNA``), ``SaveTotalPotential`` (``.VT``) of ``dhscf.F``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_siesta.core.types import BasisData, SparsePattern, Structure

#: Names accepted by ``grid_functions`` and ``Results.grid_function``, with their meaning.
GRID_FUNCTIONS: dict[str, str] = {
    "rho": "valence electron density",
    "rho_atoms": "superposition of the free-atom valence densities (neutral-atom density)",
    "delta_rho": "density minus the neutral-atom density, rho - rho_atoms",
    "v_hartree": "Hartree potential of delta_rho (mean zero; with the slab dipole correction or a field, plus its saw-tooth)",
    "v_na": "neutral-atom potential (local pseudopotential plus Hartree potential of the free-atom densities)",
    "v_electrostatic": "total electrostatic potential v_na + v_hartree (SIESTA's .VH)",
    "v_total": "total local potential v_electrostatic + v_xc (SIESTA's .VT)",
}
_UNITS = {"rho": "e/Bohr^3", "rho_atoms": "e/Bohr^3", "delta_rho": "e/Bohr^3"}


@dataclass(frozen=True)
class GridFunction:
    """A density or potential on the real-space mesh, with the cell and atoms needed to write it.

    Theory:
        Values at the mesh points :math:`\\mathbf{r}_{i_1 i_2 i_3} = \\sum_\\alpha (i_\\alpha/N_\\alpha)\\,\\mathbf{a}_\\alpha`
        (origin at the cell origin), one array per component.

    Algorithm:
        Filled by ``grid_functions``; writers in ``jax_siesta.io.cube``.

    Invariants:
        - ``values`` has shape ``(n_components, N1, N2, N3)``, ``values[c, i1, i2, i3]`` at the point above.
        - ``cell_rows_bohr`` has the lattice vectors as rows (Bohr); positions in Bohr.
        - Components: ``("total",)`` for ``nspin`` 1, ``("up", "down")`` for densities and potentials of
          ``nspin`` 2, ``("total", "mx", "my", "mz")`` for the density of ``nspin`` 4 and 8 (magnetisation in
          Bohr magnetons per Bohr^3) and ``("scalar", "bx", "by", "bz")`` for the total potential of ``nspin`` 4
          and 8 (the potential acting on spinors is ``scalar + b . sigma``). Spin-independent functions have one
          component ``"total"``.

    SIESTA Mapping:
        The contents of SIESTA's ``.RHO`` / ``.DRHO`` / ``.VH`` / ``.VNA`` / ``.VT`` files (written here in cube or
        XSF format, not SIESTA's binary layout).
    """

    name: str
    values: np.ndarray
    components: tuple[str, ...]
    units: str
    cell_rows_bohr: np.ndarray
    atomic_numbers: tuple[int, ...]
    positions_bohr: np.ndarray
    valence_charges: tuple[float, ...]
    description: str = ""

    @property
    def mesh_shape(self) -> tuple[int, int, int]:
        """Mesh ``(N1, N2, N3)``."""
        n1, n2, n3 = self.values.shape[1:]
        return int(n1), int(n2), int(n3)

    @property
    def voxel_volume_bohr3(self) -> float:
        """Volume per mesh point (Bohr^3)."""
        return float(abs(np.linalg.det(self.cell_rows_bohr))) / float(np.prod(self.mesh_shape))

    def component(self, name: str) -> np.ndarray:
        """Array ``(N1, N2, N3)`` of one component, by name.

        Theory:
            See the class description for the component names.

        Algorithm:
            Index lookup.

        Parameters:
            name: Component name.

        Returns:
            The array (a view).

        Invariants:
            Raises ``KeyError`` listing the components for an unknown name.

        SIESTA Mapping:
            One spin component of a SIESTA grid file.
        """
        if name not in self.components:
            raise KeyError(f"{self.name}: no component {name!r}; components are {self.components}.")
        return self.values[self.components.index(name)]

    def integral(self) -> np.ndarray:
        """Integral over the cell of each component, ``dV * sum`` (electrons for densities).

        Theory:
            The mesh quadrature of the code: every point carries the volume ``Omega / (N1 N2 N3)``.

        Algorithm:
            Sum over the mesh times the voxel volume.

        Returns:
            Array ``(n_components,)``.

        Invariants:
            For ``rho`` the total equals the electron count to mesh accuracy.

        SIESTA Mapping:
            The ``Total charge`` check of ``dhscf``.
        """
        return self.values.reshape(self.values.shape[0], -1).sum(axis=1) * self.voxel_volume_bohr3

    def write_cube(self, path: str | Path, components: tuple[str, ...] | None = None) -> list[Path]:
        """Write Gaussian cube file(s): one file per component.

        Theory:
            The cube format stores one scalar field per file in atomic units (Bohr, and here e/Bohr^3 or Hartree).

        Algorithm:
            ``jax_siesta.io.cube.write_cube``. A single-component function goes to ``path``; with several
            components the component name is inserted before the extension (``si.RHO.up.cube``).

        Parameters:
            path: File name (``.cube`` added when it has no suffix).
            components: Components to write (default all).

        Returns:
            Paths written.

        Invariants:
            Voxel vectors ``a_i / N_i`` for any (non-orthogonal) cell; data loop ``i1`` outermost, ``i3`` innermost.

        SIESTA Mapping:
            What ``grid2cube`` / ``g2c_ng`` produce from SIESTA's binary grid files.
        """
        from jax_siesta.io.cube import write_cube

        return self._write(path, components, ".cube", write_cube)

    def write_xsf(self, path: str | Path, components: tuple[str, ...] | None = None) -> list[Path]:
        """Write XCrySDen XSF file(s) (Angstrom; the values in the units of ``units``), one per component.

        Theory:
            XSF stores a periodic grid as a "general grid" that repeats the first point at the end of each axis.

        Algorithm:
            ``jax_siesta.io.cube.write_xsf``; file naming as ``write_cube``.

        Parameters:
            path: File name (``.xsf`` added when it has no suffix).
            components: Components to write (default all).

        Returns:
            Paths written.

        Invariants:
            ``(N1 + 1) (N2 + 1) (N3 + 1)`` values, first index fastest.

        SIESTA Mapping:
            What ``rho2xsf`` produces from SIESTA's grid files.
        """
        from jax_siesta.io.cube import write_xsf

        return self._write(path, components, ".xsf", write_xsf)

    def _write(self, path: str | Path, components: tuple[str, ...] | None, ext: str, writer: Any) -> list[Path]:
        """Shared file naming of ``write_cube`` and ``write_xsf``."""
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(ext)
        names = self.components if components is None else components
        out = []
        for name in names:
            target = path if len(self.components) == 1 else path.with_name(f"{path.stem}.{name}{path.suffix}")
            writer(
                target, self.component(name), self.cell_rows_bohr, self.atomic_numbers, self.positions_bohr,
                comment=f"jsiesta {self.name} ({name}) [{self.units}]: {self.description}",
                nuclear_charges=self.valence_charges,
            )
            out.append(target)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Metadata and integrals as plain Python types (the arrays are not included).

        Theory:
            A summary for a JSON record.

        Algorithm:
            Field values and ``integral``.

        Returns:
            ``{"name", "components", "units", "mesh", "integral"}``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        return {
            "name": self.name, "components": list(self.components), "units": self.units,
            "mesh": list(self.mesh_shape), "integral": self.integral().tolist(),
        }


def _density_components(rho: np.ndarray, nspin: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Code layout of ``rhoofd`` to the user components of ``GridFunction``."""
    if nspin == 1:
        return rho[:1], ("total",)
    if nspin == 2:
        return rho[:2], ("up", "down")
    total, mz = rho[0] + rho[1], rho[0] - rho[1]
    return np.stack([total, 2.0 * rho[2], -2.0 * rho[3], mz]), ("total", "mx", "my", "mz")


def grid_functions(
    names: tuple[str, ...] | list[str],
    structure: Structure,
    basis: BasisData,
    pattern: SparsePattern,
    dm: Any,
    mesh_shape: tuple[int, int, int],
    nspin: int,
    xc_functional: str = "LDA",
    dispersion: str = "none",
    electrostatics: Any = None,
) -> dict[str, GridFunction]:
    r"""Densities and potentials of a density matrix on the mesh.

    Theory:
        See the module description and ``GRID_FUNCTIONS`` for the definitions. ``v_total`` contains the
        semilocal exchange-correlation potential (with the core density of non-linear core corrections) and the
        rVV10 potential when that dispersion is on; the exact-exchange part of a hybrid and the kinetic-energy
        potential of a meta-GGA are operators, not local potentials, and are not included. With the slab dipole
        correction or an external field (``electrostatics``) ``v_hartree`` and the potentials built from it contain
        the saw-tooth potential of the correction (as SIESTA's ``.VH``): flat in the vacuum on both sides of the slab,
        with the step at the cut plane.

    Algorithm:
        ``rhoofd_differentiable`` (unless only atomic functions are asked for), ``neutral_atom_grid_differentiable``,
        ``GridOps.hartree_potential`` of ``rho - rho_atoms``, and ``LibxcFFIEvaluator.evaluate`` (or
        ``evaluate_mgga`` with the kinetic-energy density) for ``v_total``.

    Parameters:
        names: Requested functions (keys of ``GRID_FUNCTIONS``).
        structure: Geometry.
        basis: Basis of the structure.
        pattern: Sparse pattern of ``dm``.
        dm: Density matrix ``(n_spin_mat, n_edges)`` (the real part is used, as in the SCF).
        mesh_shape: Real-space mesh of the run.
        nspin: Spin mode.
        xc_functional: Functional of the run (only for ``v_total``).
        dispersion: Dispersion of the run (``"RVV10"`` adds its potential to ``v_total``).
        electrostatics: ``ElectrostaticSetup`` of the run (``jax_siesta.grid.electrostatics``), or ``None``.

    Returns:
        ``{name: GridFunction}`` for the requested names.

    Invariants:
        Raises ``ValueError`` for an unknown name. Densities in e/Bohr^3, potentials in Hartree.

    SIESTA Mapping:
        The grid outputs of ``dhscf.F``.
    """
    from jax_siesta.grid.mesh import (
        GridOps,
        _pack_basis_grid_buffers,
        _pack_na_buffers,
        neutral_atom_grid_differentiable,
        rhoofd_differentiable,
        tau_core_grid_differentiable,
        tauofd_differentiable,
    )

    unknown = [n for n in names if n not in GRID_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown grid function(s) {unknown}; available: {', '.join(GRID_FUNCTIONS)}.")
    mesh = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
    cell = structure.cell
    pos = structure.positions
    d = jnp.asarray(dm)
    d_real = jnp.real(d) if jnp.iscomplexobj(d) else d
    need_rho = any(n != "rho_atoms" and n != "v_na" for n in names)
    rho = rhoofd_differentiable(d_real, pos, cell, _pack_basis_grid_buffers(basis, pattern), mesh, nspin) if need_rho else None
    na_packed = _pack_na_buffers(structure, basis)
    rho_na, v_na, rho_core = neutral_atom_grid_differentiable(pos, cell, na_packed, mesh)
    rho_tot = None if rho is None else (rho[0] if nspin == 1 else rho[0] + rho[1])
    v_h = None
    if any(n in names for n in ("v_hartree", "v_electrostatic", "v_total")):
        assert rho_tot is not None
        v_h, _, _ = GridOps().hartree_potential(rho_tot - rho_na, cell)
        slab_axis, slab_params = electrostatics.slab_args() if electrostatics is not None else (None, None)
        if slab_axis is not None:
            assert slab_params is not None
            from jax_siesta.grid.electrostatics import slab_dipole_terms

            v_h = v_h + slab_dipole_terms(rho_tot - rho_na, cell, slab_axis, slab_params)[1]

    cell_rows = np.asarray(cell, dtype=np.float64).T
    atomic_numbers = tuple(int(z) for z in structure.atomic_numbers)
    positions = np.asarray(pos, dtype=np.float64)
    valence = tuple(float(basis.species[i].valence_charge) for i in structure.species_indices)

    def make(name: str, values: Any, comps: tuple[str, ...]) -> GridFunction:
        return GridFunction(
            name=name, values=np.asarray(values, dtype=np.float64), components=comps,
            units=_UNITS.get(name, "Ha"), cell_rows_bohr=cell_rows, atomic_numbers=atomic_numbers,
            positions_bohr=positions, valence_charges=valence, description=GRID_FUNCTIONS[name],
        )

    out: dict[str, GridFunction] = {}
    for name in names:
        if name == "rho":
            vals, comps = _density_components(np.asarray(rho), nspin)
            out[name] = make(name, vals, comps)
        elif name == "rho_atoms":
            out[name] = make(name, np.asarray(rho_na)[None], ("total",))
        elif name == "delta_rho":
            out[name] = make(name, np.asarray(rho_tot - rho_na)[None], ("total",))  # type: ignore[operator,unused-ignore]
        elif name == "v_hartree":
            out[name] = make(name, np.asarray(v_h)[None], ("total",))
        elif name == "v_na":
            out[name] = make(name, np.asarray(v_na)[None], ("total",))
        elif name == "v_electrostatic":
            out[name] = make(name, np.asarray(v_na + v_h)[None], ("total",))  # type: ignore[operator,unused-ignore]
        elif name == "v_total":
            assert rho is not None and v_h is not None
            from jax_siesta.xc.functional import LibxcFFIEvaluator

            xc_eval = LibxcFFIEvaluator(xc_functional)
            if xc_eval.is_mgga:
                tau = tauofd_differentiable(d_real, pos, cell, _pack_basis_grid_buffers(basis, pattern), mesh, nspin)
                tau_core = tau_core_grid_differentiable(pos, cell, na_packed, mesh)
                _, v_raw, _, _ = xc_eval.evaluate_mgga(
                    rho, tau, cell, nspin, rho_core, tau_core_grid=tau_core, compute_stress=False
                )
            else:
                _, v_raw, _ = xc_eval.evaluate(rho, cell, nspin, rho_core, compute_stress=False)
            v_xc = jnp.asarray(v_raw).reshape(-1, *mesh)
            if dispersion.upper() == "RVV10":
                from jax_siesta.xc.dispersion import RVV10Dispersion

                dvol = jnp.abs(jnp.linalg.det(cell)) / float(np.prod(mesh))
                g = jax.grad(lambda r: RVV10Dispersion().energy_from_density(r + rho_core, cell))(rho_tot)
                v_xc = v_xc.at[:2].add((g / dvol)[None]) if nspin != 1 else v_xc + (g / dvol)[None]
            v_es = v_na + v_h
            if nspin == 1:
                out[name] = make(name, (v_es + v_xc[0])[None], ("total",))
            elif nspin == 2:
                out[name] = make(name, jnp.stack([v_es + v_xc[0], v_es + v_xc[1]]), ("up", "down"))
            else:
                # The evaluator returns dE/drho_k of the components [uu, dd, Re ud, Im ud], the last two already
                # halved; with n = uu + dd and m = (2 Re ud, -2 Im ud, uu - dd) that is dE/dn = (v0 + v1) / 2,
                # dE/dm = (v2, -v3, (v0 - v1) / 2).
                scalar = v_es + 0.5 * (v_xc[0] + v_xc[1])
                spinor = jnp.stack([scalar, v_xc[2], -v_xc[3], 0.5 * (v_xc[0] - v_xc[1])])
                out[name] = make(name, spinor, ("scalar", "bx", "by", "bz"))
    return out


__all__ = ["GRID_FUNCTIONS", "GridFunction", "grid_functions"]
