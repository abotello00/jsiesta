r"""Electrostatics of cells with vacuum: vacuum planes, slab dipole correction, external field, Madelung energy.

Theory:
    The Hartree potential of :math:`\delta\rho = \rho - \rho^{\mathrm{NA}}` is solved on the periodic mesh with the
    :math:`\mathbf G = 0` term dropped (``GridOps.hartree_potential``). Two consequences matter for systems with
    vacuum:

    * **Dipole of a slab.** With vacuum along the lattice vector :math:`\mathbf a_i`, the periodic solution of a
      polar slab contains a spurious uniform field :math:`E = 4\pi p/\Omega` (the potential must be periodic, so
      the step :math:`4\pi p/A` of the dipole layer is undone by a ramp over the cell). Here :math:`p` is the
      dipole of the cell along the unit normal :math:`\hat{\mathbf n} = \mathbf b_i/|\mathbf b_i|`,
      :math:`A = |\mathbf a_j \times \mathbf a_k|` the area of the slab and :math:`\Omega` the volume. The
      correction (Neugebauer and Scheffler 1992, Bengtsson 1999; SIESTA's ``Slab.DipoleCorrection``) adds the
      energy and the electron potential energy

      .. math::
          E_{\mathrm{dip}} = \frac{2\pi}{\Omega} p^2, \qquad
          V_{\mathrm{dip}}(\mathbf r) = \frac{\delta E_{\mathrm{dip}}}{\delta\rho(\mathbf r)}
              = -\frac{4\pi p}{\Omega}\, z(\mathbf r),

      with :math:`p = -\int z\,\delta\rho\,dV` and :math:`z = h\,(u - \tfrac12)` the height above the mid-plane of
      the cell cut at the vacuum plane :math:`u = 0` (:math:`u` the fractional coordinate along
      :math:`\mathbf a_i` measured from the cut, :math:`h = \Omega/A` the spacing of the lattice planes).
      :math:`V_{\mathrm{dip}}` is the functional derivative of :math:`E_{\mathrm{dip}}` including the dependence
      of :math:`p` on the density, so the energy functional stays variational and the forces and stress follow
      from the same energy. With the neutral-atom split every neutral atom is a neutral, spherical charge
      (ion plus free-atom valence density) of finite range, which has no dipole as long as it does not cross the
      cut: the dipole of electrons and ions together is the dipole of :math:`\delta\rho` alone, and no ionic
      term is left. Atomic units (Hartree, :math:`e = 1`); :math:`p > 0` when the positive charge lies on the
      :math:`+\hat{\mathbf n}` side.
    * **External field** :math:`\mathcal E` along :math:`\hat{\mathbf n}` (SIESTA's ``ExternalElectricField``):
      the electron potential energy :math:`+\mathcal E z` and the energy :math:`-\mathcal E p` (field acting on
      electrons and ions; a positive :math:`\mathcal E` pushes positive charge along :math:`+\hat{\mathbf n}`).
    * **Net charge** :math:`q`: dropping :math:`\mathbf G = 0` is the energy in a uniform compensating
      background :math:`-q/\Omega`. For an isolated molecule or ion the leading finite-size error is the
      Madelung energy of a point charge in that background, :math:`E_{\mathrm{per}} - E_{\mathrm{iso}} \approx
      q^2 E_M(\mathbf A)` with :math:`E_M < 0` the Ewald energy per cell of a lattice of unit charges in a
      neutralising background (:math:`E_M = -\alpha/(2L)` for cubic lattices, Makov and Payne 1995). The
      correction :math:`-q^2 E_M` is added to the total energy of an isolated system only.

Algorithm:
    Planar averages of the free-atom density along each lattice vector locate the vacuum plane (the middle of
    the widest run of planes where the average is smallest) and decide whether a direction has vacuum
    (``VACUUM_DENSITY_MAX``). The cut is a fixed property of the geometry (it is not differentiated). The slab
    terms are a differentiable JAX function of :math:`\delta\rho` on the mesh and of the cell
    (``slab_dipole_terms``), called inside the grid energy of the SCF and of the force code, so the potential,
    the forces and the stress are derivatives of one function. The Madelung energy is an Ewald sum.

Invariants:
    - ``slab_dipole_terms`` returns a potential with zero mean, a jump only at the cut, and
      ``V = dE/d(rho)/dV`` to rounding.
    - ``ewald_madelung_energy`` gives :math:`-\alpha/(2L)` with :math:`\alpha` = 2.837297 (SC), 3.639233 (BCC),
      4.584862 (FCC) for :math:`L` the edge of the conventional cube, independent of the splitting parameter.
    - Nothing here runs for a neutral calculation without correction or field: those keep the code path (and the
      results) of the periodic calculation bit for bit.

SIESTA Mapping:
    ``dipole.F90`` (``dipole_charge``; SIESTA's origin is the mean atomic position and its cut opposite it),
    ``m_efield.F90`` (``add_potential_from_field``: the saw-tooth with its jump in the vacuum), the dipole block
    of ``dhscf.F`` (``DUext = -1/2 E_dip p - E_user p``), ``madelung.f`` / ``typecell.f`` (SC, BCC and FCC cells
    only; here any cell by Ewald summation) and ``shaper.f`` (system shape from orbital overlaps).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erfc

from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV, BasisData, SCFConfig, Structure

#: A lattice direction has vacuum when the planar average of the free-atom valence density at the chosen cut is at
#: most this value (e/Bohr^3). The free-atom density vanishes beyond the orbital radii, so it is exactly zero in a
#: vacuum wider than twice the largest radius; 1e-6 e/Bohr^3 at the cut moves a dipole by about Omega * 1e-6 * 1 Bohr
#: (0.003 e Bohr for a 3000 Bohr^3 cell).
VACUUM_DENSITY_MAX: float = 1.0e-6
#: 1 V/Ang in Hartree / (Bohr e).
V_PER_ANG_TO_HA_PER_BOHR: float = BOHR_TO_ANGSTROM / HARTREE_TO_EV
#: 1 e Bohr in Debye.
E_BOHR_TO_DEBYE: float = 2.541746473
#: Madelung constants of cubic lattices in units of q^2 / (2 L), L the edge of the conventional cube (Hartree,
#: point charges in a neutralising background); SIESTA's ``madelung.f`` uses twice these values in Rydberg.
MADELUNG_CUBIC: dict[str, float] = {"sc": 2.837297, "bcc": 3.639233, "fcc": 4.584862}


# ---------------------------------------------------------------------------------------------------------------
# vacuum planes
# ---------------------------------------------------------------------------------------------------------------


def planar_average(field_grid: Any, axis: int) -> np.ndarray:
    """Average of a mesh function over the lattice planes normal to ``b_axis`` (one value per mesh plane).

    Theory:
        Points with the same fractional coordinate along ``a_axis`` lie on one lattice plane (spanned by the
        other two lattice vectors); every mesh point carries the same volume, so the plain mean over a plane is
        the planar average.

    Algorithm:
        ``numpy.mean`` over the two other mesh axes.

    Parameters:
        field_grid: Array ``(N1, N2, N3)``.
        axis: Lattice direction 0, 1 or 2.

    Returns:
        Array ``(N_axis,)``.

    Invariants:
        The mean of the result equals the mean of the field.

    SIESTA Mapping:
        The plane averages of ``dipole_potential`` in ``dipole.F90`` (SIESTA's ``macroave`` utility).
    """
    arr = np.asarray(field_grid, dtype=np.float64)
    others = tuple(a for a in range(3) if a != axis)
    return arr.mean(axis=others)


def vacuum_cut(profile: Any) -> tuple[float, float]:
    """Position of the cut plane in the vacuum of a planar-average profile, and the profile there.

    Theory:
        The branch cut of a dipole integral over a periodic cell must lie where there is no charge. The cut is
        placed between two mesh planes, in the middle of the widest run of planes whose average is within
        ``1e-12`` (relative to the largest value) of the smallest one: a vacuum wider than the range of the
        densities has many exactly empty planes, and the middle of them is the plane farthest from both sides.

    Algorithm:
        Circular runs of near-minimal planes; for a run of one plane the cut goes to the side of the lower
        neighbour. The value at the cut is the mean of the two planes it separates.

    Parameters:
        profile: Planar averages ``(N,)`` (``planar_average``).

    Returns:
        ``(cut, value)``: the cut as a fraction of the lattice vector, ``(k + 1/2) / N`` with ``k`` the plane
        below it, and the profile at the cut.

    Invariants:
        The cut never falls on a mesh plane; a profile that is a function of the fractional coordinate only
        through a translation gives the translated cut (up to the tie rule on equal runs).

    SIESTA Mapping:
        Replaces the cut of ``dipole_charge`` (opposite the mean atomic position) and of
        ``add_potential_from_field`` (opposite the middle of the atomic extent).
    """
    prof = np.asarray(profile, dtype=np.float64)
    n = int(prof.shape[0])
    if n < 2:
        return 0.5, float(prof[0])
    lo = float(prof.min())
    tol = lo + 1e-12 * max(float(np.abs(prof).max()), 1e-300)
    low = prof <= tol
    if bool(np.all(low)):
        return 0.5 / n, float(0.5 * (prof[0] + prof[1 % n]))
    start = int(np.argmin(low))  # a plane that is not low: runs are scanned circularly from there
    best_len, best_start = 0, 0
    run_len, run_start = 0, 0
    for step in range(1, n + 1):
        i = (start + step) % n
        if low[i]:
            if run_len == 0:
                run_start = i
            run_len += 1
            if run_len > best_len:
                best_len, best_start = run_len, run_start
        else:
            run_len = 0
    if best_len == 1:
        k = best_start
        below = k if prof[(k + 1) % n] <= prof[(k - 1) % n] else (k - 1) % n
    else:
        below = (best_start + (best_len - 1) // 2) % n
    value = 0.5 * (prof[below] + prof[(below + 1) % n])
    return (below + 0.5) / n, float(value)


@dataclass(frozen=True)
class VacuumAnalysis:
    """Which lattice directions have vacuum, and where the cut of each one lies.

    Theory:
        A direction :math:`\\mathbf a_i` has vacuum when a lattice plane normal to :math:`\\mathbf b_i` carries
        (almost) no density: there the cell can be cut, and the dipole along :math:`\\hat{\\mathbf b}_i` is defined.
        A direction declared non-periodic (``Structure.pbc``) is a vacuum direction by declaration.

    Algorithm:
        Built by ``analyse_vacuum`` from the free-atom density on the mesh.

    Invariants:
        - ``cuts[i]`` is a fraction ``(k + 1/2) / N_i``; ``density_at_cut[i]`` the planar average there (e/Bohr^3).
        - ``has_vacuum[i]`` is ``declared[i] or density_at_cut[i] <= threshold``.

    SIESTA Mapping:
        The role of ``shaper`` (atom / molecule / chain / slab / bulk), from the density instead of orbital
        overlaps.
    """

    has_vacuum: tuple[bool, bool, bool]
    cuts: tuple[float, float, float]
    density_at_cut: tuple[float, float, float]
    declared: tuple[bool, bool, bool] = (False, False, False)
    threshold: float = VACUUM_DENSITY_MAX

    @property
    def axes(self) -> tuple[int, ...]:
        """Lattice directions with vacuum."""
        return tuple(i for i in range(3) if self.has_vacuum[i])

    @property
    def shape(self) -> str:
        """``"bulk"``, ``"slab"``, ``"wire"`` or ``"molecule"`` (vacuum along 0, 1, 2 or 3 lattice vectors)."""
        return ("bulk", "slab", "wire", "molecule")[len(self.axes)]

    def to_dict(self) -> dict[str, Any]:
        """Plain values for a JSON record.

        Theory:
            See the class.

        Algorithm:
            Field values.

        Returns:
            ``{"shape", "vacuum_axes", "cuts", "density_at_cut", "declared"}``.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        return {
            "shape": self.shape, "vacuum_axes": list(self.axes), "cuts": list(self.cuts),
            "density_at_cut": list(self.density_at_cut), "declared": list(self.declared),
        }


def analyse_vacuum(
    density_grid: Any, pbc: tuple[bool, bool, bool] = (True, True, True), threshold: float = VACUUM_DENSITY_MAX
) -> VacuumAnalysis:
    """Vacuum directions and cut planes from a density on the mesh.

    Theory:
        See ``VacuumAnalysis`` and ``vacuum_cut``.

    Algorithm:
        ``planar_average`` and ``vacuum_cut`` along each lattice vector.

    Parameters:
        density_grid: Density ``(N1, N2, N3)`` (e/Bohr^3), normally the free-atom density (a property of the
            geometry, so the cut does not change during the SCF).
        pbc: Periodicity flags; a ``False`` direction is a vacuum direction whatever the density.
        threshold: ``VACUUM_DENSITY_MAX`` by default.

    Returns:
        ``VacuumAnalysis``.

    Invariants:
        Deterministic in its arguments.

    SIESTA Mapping:
        ``shaper`` (see ``VacuumAnalysis``).
    """
    cuts, values = [], []
    for ax in range(3):
        c, v = vacuum_cut(planar_average(density_grid, ax))
        cuts.append(c)
        values.append(v)
    declared = tuple(not bool(p) for p in pbc)
    has = tuple(bool(declared[i] or values[i] <= threshold) for i in range(3))
    return VacuumAnalysis(
        has_vacuum=has, cuts=tuple(cuts), density_at_cut=tuple(values), declared=declared,  # type: ignore[arg-type]
        threshold=float(threshold),
    )


def plane_spacing(cell: Any, axis: int) -> float:
    """Distance between the lattice planes normal to ``b_axis``, :math:`h = \\Omega / |\\mathbf a_j \\times \\mathbf a_k|`.

    Theory:
        For any cell, :math:`\\mathbf r\\cdot\\hat{\\mathbf b}_i = h_i f_i` + const with :math:`f_i` the fractional
        coordinate: the height along the normal is the fractional coordinate times the plane spacing.

    Algorithm:
        Determinant over the norm of the cross product of the two other lattice vectors.

    Parameters:
        cell: Lattice vectors as columns (Bohr).
        axis: Lattice direction.

    Returns:
        :math:`h` in Bohr.

    Invariants:
        Equals :math:`|\\mathbf a_i|` when :math:`\\mathbf a_i` is orthogonal to the other two.

    SIESTA Mapping:
        ``dplane`` of ``dipole_potential`` / ``add_potential_from_field``.
    """
    a = np.asarray(cell, dtype=np.float64)
    j, k = (axis + 1) % 3, (axis + 2) % 3
    return float(abs(np.linalg.det(a)) / np.linalg.norm(np.cross(a[:, j], a[:, k])))


# ---------------------------------------------------------------------------------------------------------------
# slab dipole correction and external field (differentiable)
# ---------------------------------------------------------------------------------------------------------------


def _heights(cell: jax.Array, axis: int, n: int, cut: jax.Array) -> jax.Array:
    """Height ``h (u - 1/2)`` (Bohr) of the mesh planes above the mid-plane of the cell cut at ``cut``."""
    a = cell
    j, k = (axis + 1) % 3, (axis + 2) % 3
    area = jnp.linalg.norm(jnp.cross(a[:, j], a[:, k]))
    h = jnp.abs(jnp.linalg.det(a)) / area
    frac = jnp.arange(n, dtype=jnp.float64) / float(n)
    u = jnp.mod(frac - jax.lax.stop_gradient(cut), 1.0)
    return h * (u - 0.5)


def slab_dipole_terms(
    delta_rho: jax.Array, cell: jax.Array, axis: int, params: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Energy, electron potential energy on the mesh and dipole of the slab dipole correction and field.

    Theory:
        With :math:`z_m = h (u_m - 1/2)` the height of mesh plane :math:`m` above the mid-plane of the cell cut
        in the vacuum, :math:`p = -dV \sum_m z_m \sum_{\text{plane } m}\delta\rho` (e Bohr, along
        :math:`\hat{\mathbf n} = \hat{\mathbf b}_{\text{axis}}`),

        .. math::
            E = c\,\frac{2\pi}{\Omega} p^2 - \mathcal E p, \qquad
            V(z) = \frac{1}{dV}\frac{\partial E}{\partial \delta\rho_m} = \Big(\mathcal E - c\,\frac{4\pi p}{\Omega}\Big) z,

        with :math:`c` 1 for the dipole correction (0 without) and :math:`\mathcal E` the external field along
        :math:`\hat{\mathbf n}` (Hartree / (Bohr e)). See the module description for the signs.

    Algorithm:
        Plane sums of :math:`\delta\rho` along ``axis``, one dot product, a broadcast of the saw-tooth.
        Differentiable in ``delta_rho`` and ``cell``; the cut (``params[0]``) is held fixed.

    Parameters:
        delta_rho: :math:`\rho - \rho^{\mathrm{NA}}` on the mesh ``(N1, N2, N3)`` (electrons per Bohr^3).
        cell: Lattice vectors as columns (Bohr).
        axis: Lattice direction normal to the slab (static).
        params: ``[cut, c, field]``: the cut fraction, 1.0 or 0.0 for the dipole correction, the field in
            Hartree / (Bohr e).

    Returns:
        ``(energy, potential, dipole)``: Hartree, Hartree on the mesh ``(N1, N2, N3)``, e Bohr.

    Invariants:
        - The potential has zero mean and is the derivative of the energy per unit volume.
        - The potential is linear in the height with its only jump at the cut.

    SIESTA Mapping:
        ``dipole_charge``, ``get_field_from_dipole`` (``E = -8 pi p / Omega`` in Rydberg), ``add_potential_from_field``
        and ``DUext`` in ``dhscf.F``.
    """
    shape = delta_rho.shape
    n = int(shape[axis])
    vol = jnp.abs(jnp.linalg.det(cell))
    dvol = vol / float(shape[0] * shape[1] * shape[2])
    z = _heights(cell, axis, n, params[0])
    others = tuple(a for a in range(3) if a != axis)
    plane = jnp.sum(delta_rho, axis=others)
    p = -dvol * jnp.sum(z * plane)
    c, e_field = params[1], params[2]
    energy = c * (2.0 * jnp.pi / vol) * p * p - e_field * p
    slope = e_field - c * (4.0 * jnp.pi / vol) * p
    bshape = [1, 1, 1]
    bshape[axis] = n
    potential = jnp.broadcast_to((slope * z).reshape(bshape), shape)
    return energy, potential, p


# ---------------------------------------------------------------------------------------------------------------
# Madelung energy of a point charge in a neutralising background
# ---------------------------------------------------------------------------------------------------------------


def ewald_madelung_energy(cell: Any, tol: float = 1e-15) -> float:
    r"""Ewald energy per cell of a lattice of unit point charges in a uniform neutralising background (Hartree).

    Theory:
        .. math::
            E_M = \tfrac12\sum_{\mathbf T\ne 0}\frac{\mathrm{erfc}(\eta T)}{T}
                + \frac{2\pi}{\Omega}\sum_{\mathbf G\ne 0}\frac{e^{-G^2/4\eta^2}}{G^2}
                - \frac{\eta}{\sqrt\pi} - \frac{\pi}{2\eta^2\Omega},

        independent of :math:`\eta`; the self energy of the point charge is excluded. This is the energy the
        periodic Poisson solver without its :math:`\mathbf G = 0` term assigns to a point charge, relative to
        the isolated charge; :math:`E_M = -\alpha/(2L)` for the cubic lattices (``MADELUNG_CUBIC``).

    Algorithm:
        :math:`\eta = \sqrt\pi / \Omega^{1/3}`; lattice and reciprocal vectors within the radii where the terms
        fall below ``tol`` (:math:`\eta R = \sqrt{-\ln tol}`, :math:`G = 2\eta\sqrt{-\ln tol}`).

    Parameters:
        cell: Lattice vectors as columns (Bohr).
        tol: Relative size of the neglected terms.

    Returns:
        :math:`E_M` in Hartree (negative).

    Invariants:
        Matches the cubic constants to 1e-6 relative; the same for any :math:`\eta` to about ``tol``.

    SIESTA Mapping:
        ``madelung.f`` (tabulated constants for SC, BCC and FCC cells only).
    """
    a = np.asarray(cell, dtype=np.float64)
    vol = float(abs(np.linalg.det(a)))
    eta = math.sqrt(math.pi) / vol ** (1.0 / 3.0)
    x = math.sqrt(-math.log(tol))
    r_cut, g_cut = x / eta, 2.0 * eta * x
    b = 2.0 * math.pi * np.linalg.inv(a).T
    n_r = [int(math.ceil(r_cut * np.linalg.norm(b[:, i]) / (2.0 * math.pi))) + 1 for i in range(3)]
    n_g = [int(math.ceil(g_cut * np.linalg.norm(a[:, i]) / (2.0 * math.pi))) + 1 for i in range(3)]

    def _grid(nn: list[int], basis: np.ndarray) -> np.ndarray:
        idx = np.array(list(itertools.product(*(range(-k, k + 1) for k in nn))), dtype=np.float64)
        idx = idx[np.any(idx != 0, axis=1)]
        return idx @ basis.T

    t = np.linalg.norm(_grid(n_r, a), axis=1)
    t = t[t <= r_cut]
    g2 = np.sum(_grid(n_g, b) ** 2, axis=1)
    g2 = g2[g2 <= g_cut * g_cut]
    e_real = 0.5 * float(np.sum(erfc(eta * t) / t))
    e_recip = (2.0 * math.pi / vol) * float(np.sum(np.exp(-g2 / (4.0 * eta * eta)) / g2))
    return e_real + e_recip - eta / math.sqrt(math.pi) - math.pi / (2.0 * eta * eta * vol)


def cubic_cell_type(cell: Any, tol: float = 1e-4) -> tuple[str, float] | None:
    """SIESTA's ``typecell``: ``("sc" | "bcc" | "fcc", L)`` with ``L`` the conventional cube edge, or ``None``.

    Theory:
        Three vectors of equal length at 90 degrees (SC), 60 degrees (FCC primitive) or arccos(-1/3) (BCC
        primitive).

    Algorithm:
        Lengths and angles with SIESTA's tolerance of 1e-4 (Bohr and degrees).

    Parameters:
        cell: Lattice vectors as columns (Bohr).
        tol: Tolerance.

    Returns:
        Type and edge (Bohr), or ``None`` for any other cell.

    Invariants:
        ``L = |a|`` (SC), ``sqrt(2) |a|`` (FCC), ``2 |a| / sqrt(3)`` (BCC).

    SIESTA Mapping:
        ``typecell.f``.
    """
    a = np.asarray(cell, dtype=np.float64)
    lengths = np.linalg.norm(a, axis=0)
    if abs(lengths[0] - lengths[1]) > tol or abs(lengths[0] - lengths[2]) > tol:
        return None

    def angle(i: int, j: int) -> float:
        return math.degrees(math.acos(float(a[:, i] @ a[:, j]) / float(lengths[i] * lengths[j])))

    angles = (angle(0, 1), angle(0, 2), angle(1, 2))
    if all(abs(x - 90.0) < tol for x in angles):
        return "sc", float(lengths[0])
    if all(abs(x - 60.0) < tol for x in angles):
        return "fcc", math.sqrt(2.0) * float(lengths[0])
    if all(abs(x - math.degrees(math.acos(-1.0 / 3.0))) < tol for x in angles):
        return "bcc", 2.0 / math.sqrt(3.0) * float(lengths[0])
    return None


# ---------------------------------------------------------------------------------------------------------------
# open boundaries: what pbc=False requires
# ---------------------------------------------------------------------------------------------------------------


def _species_ranges(basis: BasisData) -> np.ndarray:
    """Largest range (Bohr) of anything a species puts on the mesh or in a matrix element: orbitals, KB, V_NA."""
    out = []
    for sp in basis.species:
        r = [float(sp.rcut_na)]
        r += [float(x) for x in sp.pao_rcut]
        r += [float(x) for x in sp.kb_rcut]
        out.append(max(r))
    return np.asarray(out, dtype=np.float64)


def image_overlaps(structure: Structure, basis: BasisData, axes: tuple[int, ...]) -> list[dict[str, Any]]:
    """Pairs of atoms whose ranges overlap across the boundaries normal to ``axes`` (periodic images included).

    Theory:
        Two atoms interact (overlap, kinetic, Kleinman-Bylander, neutral-atom pair and mesh terms) when their
        distance is below the sum of their ranges :math:`r_I + r_J`, with :math:`r` the largest of the orbital,
        projector and neutral-atom radii of the species. Across a vacuum direction, an overlap means that the
        periodic images of the system interact, so the cell does not describe an isolated system.

    Algorithm:
        All atom pairs and lattice translations :math:`\\mathbf T` with a non-zero component along one of
        ``axes`` (the others in the range the radii need), distances against :math:`r_I + r_J`.

    Parameters:
        structure: Geometry.
        basis: Basis of the structure.
        axes: Lattice directions to check.

    Returns:
        One record per overlapping pair and translation, closest first: ``atom_i``, ``atom_j`` (from zero),
        ``shift`` (lattice translation), ``axis``, ``distance_bohr``, ``range_bohr``.

    Invariants:
        Empty when ``axes`` is empty.

    SIESTA Mapping:
        The neighbour test of ``shaper`` (``rij < rci + rcj``), restricted to translations across the given
        boundaries.
    """
    if not axes:
        return []
    cell = np.asarray(structure.cell, dtype=np.float64)
    pos = np.asarray(structure.positions, dtype=np.float64)
    rng = _species_ranges(basis)[np.asarray(structure.species_indices, dtype=np.int64)]
    r_max = 2.0 * float(rng.max())
    b = np.linalg.inv(cell)  # rows b_i / 2 pi
    n = [int(math.ceil(r_max * np.linalg.norm(b[i]))) + 1 for i in range(3)]
    shifts = np.array(list(itertools.product(*(range(-k, k + 1) for k in n))), dtype=np.int64)
    shifts = shifts[np.any(shifts[:, list(axes)] != 0, axis=1)]
    out: list[dict[str, Any]] = []
    for t in shifts:
        d = pos[None, :, :] + (cell @ t)[None, None, :] - pos[:, None, :]
        dist = np.linalg.norm(d, axis=-1)
        lim = rng[:, None] + rng[None, :]
        ii, jj = np.nonzero(dist < lim)
        for i, j in zip(ii.tolist(), jj.tolist(), strict=True):
            out.append({
                "atom_i": i, "atom_j": j, "shift": t.tolist(),
                "axis": next(ax for ax in axes if t[ax] != 0), "distance_bohr": float(dist[i, j]),
                "range_bohr": float(lim[i, j]),
            })
    out.sort(key=lambda rec: rec["distance_bohr"] - rec["range_bohr"])
    return out


def check_open_boundaries(structure: Structure, basis: BasisData) -> None:
    """``ValueError`` when something reaches across a direction declared non-periodic (``Structure.pbc``).

    Theory:
        ``pbc=False`` along a lattice vector means: this direction is vacuum. The sparse pattern, the
        Kleinman-Bylander and neutral-atom pair terms and DFT-D3 then omit the images along it, while the mesh
        and the Poisson solver stay periodic. The two treatments agree only when no orbital, projector or
        neutral-atom potential reaches across that boundary; otherwise the result would mix an open and a
        periodic system. A molecule that straddles the cell boundary (its atoms bonded across it) fails too:
        shift it into the cell.

    Algorithm:
        ``image_overlaps`` along the non-periodic directions.

    Parameters:
        structure: Geometry.
        basis: Its basis.

    Returns:
        ``None``.

    Invariants:
        Does nothing for a fully periodic structure.

    SIESTA Mapping:
        None; SIESTA has no open boundaries (it finds the shape with ``shaper`` and stays periodic).
    """
    axes = tuple(i for i in range(3) if not structure.pbc[i])
    hits = image_overlaps(structure, basis, axes)
    if not hits:
        return
    h = hits[0]
    names = "abc"
    raise ValueError(
        f"Structure.pbc is False along a{h['axis'] + 1} ({names[h['axis']]}), but atom {h['atom_i'] + 1} and the "
        f"image of atom {h['atom_j'] + 1} shifted by {h['shift']} are {h['distance_bohr'] * BOHR_TO_ANGSTROM:.3f} "
        f"Ang apart, less than the sum of their ranges ({h['range_bohr'] * BOHR_TO_ANGSTROM:.3f} Ang: orbitals, "
        f"projectors or neutral-atom potentials overlap across the vacuum; {len(hits)} such pairs). A non-periodic "
        "direction must be vacuum: enlarge the vacuum, move the atoms so that the system does not straddle the "
        "cell boundary, or declare the direction periodic (pbc=True) to compute the periodic system."
    )


# ---------------------------------------------------------------------------------------------------------------
# set-up of a run
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ElectrostaticSetup:
    """What a run does about vacuum, dipoles and net charge, fixed per geometry before the SCF.

    Theory:
        See the module description: the slab correction and the field act through ``slab_dipole_terms`` with a
        cut fixed for the geometry; the Madelung energy is a constant added to the total energy of an isolated
        charged system.

    Algorithm:
        Built by ``electrostatic_setup``; ``slab_args`` gives the static axis and the traced parameters of the
        compiled grid functions.

    Invariants:
        - ``slab_axis`` is ``None`` unless the dipole correction or a field is on; then ``slab_params`` is
          ``(cut, 1.0 or 0.0, field in Ha/(Bohr e))``.
        - ``madelung_ha`` is the correction :math:`-q^2 E_M` (positive), applied only when ``apply_madelung``.
        - ``messages`` are for the user (warnings); ``notes`` describe the treatment (report and json).

    SIESTA Mapping:
        ``SLABDIPOLECORR``, ``user_specified_field`` and ``Emad`` of SIESTA.
    """

    vacuum: VacuumAnalysis
    slab_axis: int | None = None
    slab_params: tuple[float, float, float] = (0.0, 0.0, 0.0)
    net_charge: float = 0.0
    madelung_ha: float = 0.0
    apply_madelung: bool = False
    madelung_method: str = ""
    messages: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def slab_args(self) -> tuple[int | None, jax.Array | None]:
        """``(axis, params)`` for the compiled grid functions (``(None, None)`` when no slab term is on).

        Theory:
            The axis selects the compiled variant (static); the cut and field are traced, so another geometry
            with the same shapes reuses the compilation.

        Algorithm:
            Packs ``slab_params`` into a float64 array.

        Returns:
            ``(slab_axis, jnp.array(slab_params))`` or ``(None, None)``.

        Invariants:
            ``(None, None)`` leaves the compiled grid functions as they are without the correction.

        SIESTA Mapping:
            None.
        """
        if self.slab_axis is None:
            return None, None
        return self.slab_axis, jnp.asarray(self.slab_params, dtype=jnp.float64)

    def to_dict(self) -> dict[str, Any]:
        """Plain values for ``<label>.json``.

        Theory:
            The electrostatic treatment of the run, for the record.

        Algorithm:
            Field values, the field in V/Ang and the Madelung correction in eV.

        Returns:
            Dictionary of JSON values.

        Invariants:
            Only JSON types.

        SIESTA Mapping:
            None.
        """
        cut, corr, e_field = self.slab_params
        return {
            "vacuum": self.vacuum.to_dict(),
            "slab_axis": self.slab_axis,
            "slab_dipole_correction": bool(self.slab_axis is not None and corr != 0.0),
            "slab_cut": cut if self.slab_axis is not None else None,
            "external_field_v_ang": e_field / V_PER_ANG_TO_HA_PER_BOHR if self.slab_axis is not None else 0.0,
            "net_charge": self.net_charge,
            "madelung_correction_ev": self.madelung_ha * HARTREE_TO_EV,
            "madelung_applied": self.apply_madelung,
            "madelung_method": self.madelung_method,
            "notes": list(self.notes),
        }


def _free_atom_density(structure: Structure, basis: BasisData, mesh_shape: tuple[int, int, int]) -> np.ndarray:
    """Superposition of the free-atom valence densities on the mesh (one neutral-atom kernel call)."""
    from jax_siesta.grid.mesh import _pack_na_buffers, neutral_atom_grid_differentiable

    rho_na, _, _ = neutral_atom_grid_differentiable(
        structure.positions, structure.cell, _pack_na_buffers(structure, basis),
        (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2])),
    )
    return np.asarray(rho_na, dtype=np.float64)


def needs_electrostatic_setup(config: SCFConfig) -> bool:
    """Whether a run needs ``electrostatic_setup`` (a net charge, the slab dipole correction or a field).

    Theory:
        A neutral calculation without correction or field is the periodic one; its code path is not touched.

    Algorithm:
        Reads three fields of the configuration.

    Parameters:
        config: Settings of the run.

    Returns:
        ``True`` when something electrostatic beyond the periodic solution is requested.

    Invariants:
        ``False`` for the default ``SCFConfig``.

    SIESTA Mapping:
        ``charnet /= 0``, ``SLABDIPOLECORR``, ``acting_efield``.
    """
    return bool(config.net_charge != 0.0 or config.slab_dipole_correction or _field_vector(config) is not None)


def _field_vector(config: SCFConfig) -> np.ndarray | None:
    """External field of the configuration as a Cartesian vector (V/Ang), or ``None`` when absent or zero."""
    f = config.external_field_v_ang
    if f is None:
        return None
    vec = np.asarray(f, dtype=np.float64).reshape(3)
    return None if not np.any(vec) else vec


def electrostatic_setup(
    structure: Structure, basis: BasisData, mesh_shape: tuple[int, int, int], config: SCFConfig,
    vacuum: VacuumAnalysis | None = None,
) -> ElectrostaticSetup:
    """Decide the electrostatic treatment of a run: vacuum, cut, slab correction, field, Madelung energy.

    Theory:
        - **Slab correction** (``config.slab_dipole_correction``) and **field** (``config.external_field_v_ang``)
          need exactly one lattice direction with vacuum, normal to the other two lattice vectors, and a
          neutral cell; the field must point along the normal of the slab.
        - **Net charge.** The dropped :math:`\\mathbf G = 0` term is a uniform compensating background. With
          vacuum along all three directions (or ``pbc`` all false) the system is isolated and the Madelung
          correction :math:`-q^2 E_M` is applied to the total energy; otherwise nothing is applied (for a charged
          defect in a solid the correction needs the dielectric constant; a charged slab needs a correction this
          code does not make) and a warning says so.

    Algorithm:
        ``analyse_vacuum`` of the free-atom density (unless ``vacuum`` is given), checks, then the parameters.

    Parameters:
        structure: Geometry.
        basis: Its basis.
        mesh_shape: Mesh of the run.
        config: Settings.
        vacuum: Precomputed analysis (to avoid a second neutral-atom evaluation).

    Returns:
        ``ElectrostaticSetup``.

    Invariants:
        Raises ``ValueError`` for a slab correction or a field that cannot be honoured: no slab, more than one
        vacuum direction, a stacking vector that is not normal to the slab, a field with components in the
        plane of the slab, or a net charge with the slab correction.

    SIESTA Mapping:
        ``init_dipole_correction`` (``Slab.DipoleCorrection`` needs ``shape == slab``; SIESTA switches it off
        silently otherwise), ``initialize_efield`` / ``orthogonalize_efield`` (SIESTA drops the in-plane part of a
        field with a warning) and ``madelung`` (SC, BCC, FCC only; here any cell).
    """
    vac = vacuum if vacuum is not None else analyse_vacuum(
        _free_atom_density(structure, basis, mesh_shape), structure.pbc
    )
    cell = np.asarray(structure.cell, dtype=np.float64)
    q = float(config.net_charge)
    messages: list[str] = []
    notes: list[str] = []
    e_vec = _field_vector(config)
    slab_axis: int | None = None
    params = (0.0, 0.0, 0.0)
    names = ("a1", "a2", "a3")
    if config.slab_dipole_correction or e_vec is not None:
        what = "the slab dipole correction" if config.slab_dipole_correction else "an external electric field"
        if len(vac.axes) != 1:
            raise ValueError(
                f"{what} needs a slab: vacuum along exactly one lattice vector; this cell has vacuum along "
                f"{[names[i] for i in vac.axes] or 'none'} (planar average of the free-atom density at the best cut: "
                + ", ".join(f"{names[i]} {vac.density_at_cut[i]:.1e}" for i in range(3))
                + f" e/Bohr^3, vacuum when <= {vac.threshold:.0e}). SIESTA, too, applies it to slabs only."
            )
        ax = vac.axes[0]
        others = [i for i in range(3) if i != ax]
        a_n = cell[:, ax] / np.linalg.norm(cell[:, ax])
        for o in others:
            cos = abs(float(a_n @ cell[:, o])) / float(np.linalg.norm(cell[:, o]))
            if cos > 1e-6:
                raise ValueError(
                    f"{what}: the lattice vector {names[ax]} across the vacuum must be orthogonal to the two in the "
                    f"plane of the slab; it makes cos = {cos:.2e} with {names[o]}. Build the cell with the stacking "
                    "vector along the normal of the slab."
                )
        if q != 0.0:
            raise ValueError(
                f"{what} with a net charge ({q:g} e) is not implemented: the dipole of a charged slab depends on the "
                "origin, and the compensating background is not corrected. Use a neutral slab."
            )
        n_hat = np.linalg.inv(cell)[ax] / np.linalg.norm(np.linalg.inv(cell)[ax])  # b_ax / |b_ax|
        e_n = 0.0
        if e_vec is not None:
            if config.use_symmetry:
                raise ValueError(
                    "an external electric field with use_symmetry=True is not implemented: the field lowers the "
                    "symmetry of the structure. Run without symmetry."
                )
            e_par = e_vec - float(e_vec @ n_hat) * n_hat
            if np.linalg.norm(e_par) > 1e-9 * max(1.0, float(np.linalg.norm(e_vec))):
                raise ValueError(
                    f"external electric field {e_vec.tolist()} V/Ang has a component {e_par.tolist()} in the plane of "
                    f"the slab; only a field along the normal of the slab ({n_hat.round(6).tolist()}, across the "
                    "vacuum) is implemented. SIESTA drops the in-plane part with a warning; give the normal component."
                )
            e_n = float(e_vec @ n_hat) * V_PER_ANG_TO_HA_PER_BOHR
        params = (float(vac.cuts[ax]), 1.0 if config.slab_dipole_correction else 0.0, e_n)
        slab_axis = ax
        if vac.density_at_cut[ax] > vac.threshold:
            messages.append(
                f"the vacuum plane along {names[ax]} (declared by pbc) carries a free-atom density of "
                f"{vac.density_at_cut[ax]:.1e} e/Bohr^3: the cut of the dipole correction is not in empty space."
            )
        notes.append(
            f"slab normal along {names[ax]}, cut in the vacuum at {params[0]:.4f} of {names[ax]}"
            + ("; dipole correction on" if params[1] else "")
            + (f"; external field {e_n / V_PER_ANG_TO_HA_PER_BOHR:+.6g} V/Ang along the normal" if e_vec is not None else "")
        )
    madelung = 0.0
    apply = False
    method = ""
    if q != 0.0:
        notes.append(
            f"net charge {q:+g} e: the G = 0 term of the Hartree potential is dropped, i.e. the cell carries a "
            f"uniform compensating background of {-q:+g} e"
        )
        e_m = ewald_madelung_energy(cell)
        madelung = -q * q * e_m
        cubic = cubic_cell_type(cell)
        method = (
            f"Ewald sum (cell {cubic[0].upper()}, alpha = {-2.0 * cubic[1] * e_m:.6f} in q^2/(2L), L = "
            f"{cubic[1] * BOHR_TO_ANGSTROM:.4f} Ang)" if cubic else "Ewald sum (general cell)"
        )
        if vac.shape == "molecule":
            apply = True
            notes.append(
                f"isolated system (vacuum along a1, a2, a3): Madelung correction -q^2 E_M = {madelung * HARTREE_TO_EV:+.6f} "
                f"eV added to the total energy ({method}; leading order of Makov-Payne, quadrupole term not "
                "included; eigenvalues are not shifted)"
            )
        else:
            messages.append(
                f"net charge {q:+g} e in a cell that is not an isolated system ({vac.shape}): no finite-size "
                "correction is applied. For a charged defect in a solid the correction depends on the dielectric "
                f"constant; for a charged slab or wire it is not implemented. (The Madelung energy of a point charge "
                f"in this cell would be {madelung * HARTREE_TO_EV:+.4f} eV.)"
            )
    if vac.shape == "molecule" or any(vac.declared):
        axes = vac.axes
        hits = image_overlaps(structure, basis, axes)
        if hits and not any(vac.declared[h["axis"]] for h in hits):
            h = hits[0]
            messages.append(
                f"the cell has vacuum along {[names[i] for i in axes]}, but atom {h['atom_i'] + 1} and the image of "
                f"atom {h['atom_j'] + 1} shifted by {h['shift']} are {h['distance_bohr'] * BOHR_TO_ANGSTROM:.3f} Ang "
                f"apart, within the sum of their ranges ({h['range_bohr'] * BOHR_TO_ANGSTROM:.3f} Ang): the periodic "
                "images interact through their orbitals; enlarge the vacuum for an isolated system."
            )
    return ElectrostaticSetup(
        vacuum=vac, slab_axis=slab_axis, slab_params=params, net_charge=q, madelung_ha=madelung,
        apply_madelung=apply, madelung_method=method, messages=tuple(messages), notes=tuple(notes),
    )


__all__ = [
    "E_BOHR_TO_DEBYE",
    "MADELUNG_CUBIC",
    "VACUUM_DENSITY_MAX",
    "V_PER_ANG_TO_HA_PER_BOHR",
    "ElectrostaticSetup",
    "VacuumAnalysis",
    "analyse_vacuum",
    "check_open_boundaries",
    "cubic_cell_type",
    "electrostatic_setup",
    "ewald_madelung_energy",
    "image_overlaps",
    "needs_electrostatic_setup",
    "planar_average",
    "plane_spacing",
    "slab_dipole_terms",
    "vacuum_cut",
]
