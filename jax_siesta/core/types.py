"""Immutable JAX PyTree data structures for static KS-DFT state.

Theory:
    Represents the complete state of a static SIESTA Kohn-Sham calculation in
    explicit atomic units (lengths in Bohr :math:`a_0`, energies in Hartree
    :math:`E_h`, electron charge :math:`|e|=1`). Lattice vectors are stored as
    column vectors in a :math:`3 \\times 3` matrix :math:`\\mathbf{A} = [\\mathbf{a}_1, \\mathbf{a}_2, \\mathbf{a}_3]`
    so Cartesian positions satisfy :math:`\\mathbf{r} = \\mathbf{A} \\mathbf{f}` and
    reciprocal lattice vectors satisfy :math:`\\mathbf{A}^T \\mathbf{B} = 2\\pi \\mathbf{I}`.

Algorithm:
    Each container is an immutable ``@dataclass(frozen=True)`` registered with
    ``jax.tree_util.register_pytree_node_class``. Array-valued quantities are
    returned as PyTree children so ``jax.jit``, ``jax.vmap``, and ``jax.grad``
    can trace them directly, while metadata, shapes, and discrete topology
    remain static auxiliary data.

Invariants:
    - ``cell`` has positive or non-zero determinant (Bohr^3).
    - ``nspin`` is restricted to SIESTA's four spin modes: ``1`` (unpolarized),
      ``2`` (collinear polarized), ``4`` (non-collinear real density / 2-spinor),
      or ``8`` (full spin-orbit coupling complex 2-spinor).
    - Every ``Observables`` instance explicitly records both ``last_scf_free_e``
      and ``final_post_scf_free_e`` with ``dm_out_recomputed`` provenance.

SIESTA Mapping:
    Replaces module-level globals in ``atomlist.F``, ``sparse_matrices.F``,
    ``m_spin.F90``, ``m_energies.F90``, and ``siesta_options.F90``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

BOHR_TO_ANGSTROM: float = 0.529177210903
ANGSTROM_TO_BOHR: float = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV: float = 27.211386245988
EV_TO_HARTREE: float = 1.0 / HARTREE_TO_EV
HARTREE_TO_RY: float = 2.0
RY_TO_HARTREE: float = 0.5
KB_HARTREE_PER_KELVIN: float = 3.1668115634556e-6
#: Accepted spellings (lower case) of the occupation functions and their canonical names (``fd``, ``gaussian``,
#: ``mp``, ``cold``); see ``jax_siesta.scf.occupations``.
OCCUPATION_ALIASES: dict[str, str] = {
    "fd": "fd", "fermi-dirac": "fd", "fermi_dirac": "fd", "fermidirac": "fd",
    "gaussian": "gaussian", "gauss": "gaussian",
    "mp": "mp", "methfessel-paxton": "mp", "methfessel_paxton": "mp", "methfesselpaxton": "mp",
    "cold": "cold", "mv": "cold", "marzari-vanderbilt": "cold", "marzari_vanderbilt": "cold",
}
#: Largest Methfessel-Paxton order accepted.
MAX_MP_ORDER: int = 10


def _register_dataclass_pytree(cls: type[Any]) -> type[Any]:
    """Register a frozen dataclass as a JAX PyTree with explicit child/aux split."""

    def tree_flatten(self: Any) -> tuple[list[Any], tuple[tuple[str, ...], dict[str, Any]]]:
        child_names = getattr(self, "_pytree_children", ())
        children = [getattr(self, name) for name in child_names]
        aux = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name not in child_names
        }
        return children, (child_names, aux)

    @classmethod  # type: ignore[misc]
    def tree_unflatten(
        klass: type[Any],
        aux_data: tuple[tuple[str, ...], dict[str, Any]],
        children: list[Any],
    ) -> Any:
        child_names, aux = aux_data
        kwargs = dict(aux)
        for name, val in zip(child_names, children, strict=True):
            kwargs[name] = val
        return klass(**kwargs)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = tree_unflatten
    return jax.tree_util.register_pytree_node_class(cls)


@_register_dataclass_pytree
@dataclass(frozen=True)
class Structure:
    r"""Periodic crystal or molecular atomic geometry in atomic units.

    Theory:
        Encodes lattice vectors :math:`\mathbf{A} \in \mathbb{R}^{3\times 3}` (Bohr,
        columns are :math:`\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3`), Cartesian coordinates
        :math:`\mathbf{R} \in \mathbb{R}^{N_{\text{at}}\times 3}` (Bohr), species indices,
        and initial atomic magnetic moments :math:`\mathbf{m}_I \in \mathbb{R}^3`.

    Algorithm:
        Immutable JAX PyTree holding ``cell``, ``positions``, and ``initial_moments``
        as differentiable array children so geometric/strain derivatives flow cleanly.

    Invariants:
        - ``cell`` shape is ``(3, 3)``; volume ``abs(det(cell)) > 0``.
        - ``positions`` shape is ``(n_atoms, 3)``.
        - ``species_indices`` tuple length equals ``n_atoms``.
        - ``pbc[i] == False`` declares the lattice direction ``a_i`` a vacuum direction: the sparse pattern, the
          Kleinman-Bylander and neutral-atom pair terms and DFT-D3 omit the images along it. The mesh and the
          Poisson solver stay periodic, so the two treatments agree only if nothing reaches across that boundary;
          ``run_scf`` raises otherwise (``jax_siesta.grid.electrostatics.check_open_boundaries``). A declared vacuum
          direction is also a vacuum direction for the dipole and the charged-cell analysis.

    SIESTA Mapping:
        Replaces ``ucell``, ``xa``, ``isa``, ``iza``, and ``na_u`` in ``siesta_geom.F90``.
    """

    cell: jax.Array
    positions: jax.Array
    species_indices: tuple[int, ...]
    atomic_numbers: tuple[int, ...]
    species_labels: tuple[str, ...]
    initial_moments: jax.Array
    pbc: tuple[bool, bool, bool] = (True, True, True)

    _pytree_children = ("cell", "positions", "initial_moments")

    @property
    def n_atoms(self) -> int:
        """Number of unit-cell atoms."""
        return len(self.species_indices)

    @property
    def volume(self) -> jax.Array:
        """Unit cell volume :math:`\\Omega = |\\det(\\mathbf{A})|` in :math:`a_0^3`."""
        return jnp.abs(jnp.linalg.det(self.cell))

    @property
    def reciprocal_cell(self) -> jax.Array:
        """Reciprocal lattice column matrix :math:`\\mathbf{B} = 2\\pi (\\mathbf{A}^{-1})^T`."""
        return 2.0 * jnp.pi * jnp.linalg.inv(self.cell).T


@_register_dataclass_pytree
@dataclass(frozen=True)
class SpeciesData:
    r"""PSML pseudopotential and confined NAO radial basis tables for one species.

    Theory:
        Stores norm-conserving PSML semilocal potentials, separable Kleinman-Bylander
        (KB) projectors :math:`|\chi_{lm}^j\rangle` with energies :math:`E^{\text{KB}}_{lj}`,
        neutral-atom screening potential :math:`V^{\text{NA}}(r)` and density
        :math:`\rho^{\text{NA}}(r)`, pseudo-core density :math:`\rho^{\text{core}}(r)` for
        non-linear core corrections (NLCC), and confined numerical atomic orbitals
        :math:`\phi_{nl\zeta}(r) = R_{nl\zeta}(r) Y_{lm}(\hat{\mathbf{r}})`.

    Algorithm:
        Radial functions are stored on uniform or logarithmic grids with precomputed
        natural cubic spline coefficients for :math:`O(1)` evaluation in C++/JAX.
        Sequential ``pao_iz`` keys distinguish semicore and valence shells with
        identical ``(l, m)`` quantum numbers.

    Invariants:
        - Every radial orbital vanishes smoothly at its cutoff radius :math:`r_c`.
        - KB energies satisfy finite real bounds; ``len(kb_l) == len(kb_energies)``.
        - ``pao_iz`` is strictly unique per ``(l, m)`` shell on a species.

    SIESTA Mapping:
        Replaces ``species_info`` in ``atm_types.F`` and ``atmfuncs.F`` (PSML-only;
        legacy ``.psf`` is excluded by design).
    """

    symbol: str
    atomic_number: int
    valence_charge: float
    mass_amu: float
    r_grid: jax.Array
    v_local: jax.Array
    v_na: jax.Array
    rho_na: jax.Array
    rho_core: jax.Array
    pao_r: jax.Array
    pao_values: jax.Array
    pao_l: tuple[int, ...]
    pao_n: tuple[int, ...]
    pao_zeta: tuple[int, ...]
    pao_iz: tuple[int, ...]
    pao_rcut: tuple[float, ...]
    kb_r: jax.Array
    kb_projectors: jax.Array
    kb_l: tuple[int, ...]
    kb_j2: tuple[int, ...]
    kb_energies: jax.Array
    kb_rcut: tuple[float, ...]
    has_nlcc: bool = False
    has_spin_orbit: bool = False
    rcut_na: float = 0.0
    psml_sha256: str = ""
    tau_core: jax.Array | None = None
    has_tau_core: bool = False

    _pytree_children = (
        "r_grid",
        "v_local",
        "v_na",
        "rho_na",
        "rho_core",
        "pao_r",
        "pao_values",
        "kb_r",
        "kb_projectors",
        "kb_energies",
        "tau_core",
    )


@_register_dataclass_pytree
@dataclass(frozen=True)
class BasisData:
    """Unit-cell and supercell orbital index maps across all atoms.

    Theory:
        Maps every unit-cell atomic orbital :math:`\\mu \\in [0, N_{\\text{orb}})` to its
        owning atom :math:`I`, species :math:`s`, angular momentum :math:`(l, m)`,
        sequential radial shell index :math:`i_z`, and cutoff radius :math:`r_c(\\mu)`.

    Algorithm:
        Precomputed flat integer/float arrays enable vectorized sparse assembly and
        O(1) orbital-to-atom lookup inside C++ FFI kernels and symmetry projectors.

    Invariants:
        - ``n_orb == len(orb_atom) == len(orb_l) == len(orb_m) == len(orb_iz)``.
        - ``total_valence_electrons >= 0``.

    SIESTA Mapping:
        Replaces ``iphorb``, ``iaorb``, ``lasto``, ``no_u``, and ``no_s`` in ``atomlist.F``.
    """

    species: tuple[SpeciesData, ...]
    n_orb: int
    n_kb: int
    total_valence_electrons: float
    orb_atom: tuple[int, ...]
    orb_species: tuple[int, ...]
    orb_shell: tuple[int, ...]
    orb_l: tuple[int, ...]
    orb_m: tuple[int, ...]
    orb_iz: tuple[int, ...]
    orb_rcut: jax.Array
    atom_orb_offsets: tuple[int, ...]
    kb_atom: tuple[int, ...]
    kb_species: tuple[int, ...]
    kb_l: tuple[int, ...]
    kb_m: tuple[int, ...]
    kb_j2: tuple[int, ...]
    kb_energies: jax.Array
    kb_rcut: jax.Array

    _pytree_children = ("species", "orb_rcut", "kb_energies", "kb_rcut")


@_register_dataclass_pytree
@dataclass(frozen=True)
class SparsePattern:
    r"""Symmetry-closed static CSR/COO orbital-pair sparsity pattern.

    Theory:
        Stores all interacting unit-cell-to-supercell orbital pairs
        :math:`(\mu, \nu, \mathbf{R}_\nu)` whose center-to-center distance satisfies
        :math:`|\mathbf{R}_{I(\nu)} + \mathbf{T}_\nu - \mathbf{R}_{I(\mu)}| \le r_c(\mu) + r_c(\nu)`
        (or share a KB projector overlap). In symmetry-enabled runs, the edge set
        is closed under every space/magnetic group operation :math:`g \in G`.

    Algorithm:
        Stored in CSR (``row_ptr``, ``dst_unit_orb``, ``edge_cell_idx``, ``cell_shifts``)
        and edge-list COO (``src_orb``, ``dst_unit_orb``, ``edge_vectors``) form so
        Bloch summation :math:`M_{\mu\nu}(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}} M_{\mu,\nu\mathbf{R}}`
        and symmetry ``segment_sum`` execute on GPU without dynamic allocation.

    Invariants:
        - ``n_edges == len(src_orb) == len(dst_unit_orb) == len(edge_cell_idx)``.
        - When ``symmetry_closed=True``, every edge's image under :math:`g \in G`
          exists in the edge table.

    SIESTA Mapping:
        Replaces ``numh``, ``listhptr``, ``listh``, ``xijo``, and ``indxuo`` in
        ``sparse_matrices.F`` and ``listsc``.
    """

    n_orb: int
    n_super_cells: int
    nsc: tuple[int, int, int]
    cell_shifts: jax.Array
    src_orb: jax.Array
    dst_unit_orb: jax.Array
    edge_cell_idx: jax.Array
    edge_vectors: jax.Array
    row_ptr: jax.Array
    transpose_edge_idx: jax.Array
    symmetry_closed: bool = False

    _pytree_children = (
        "cell_shifts",
        "src_orb",
        "dst_unit_orb",
        "edge_cell_idx",
        "edge_vectors",
        "row_ptr",
        "transpose_edge_idx",
    )

    @property
    def n_edges(self) -> int:
        """Total number of directed orbital-pair edges."""
        return int(self.src_orb.shape[0])


@_register_dataclass_pytree
@dataclass(frozen=True)
class KPointMesh:
    """Brillouin-zone sampling mesh (full BZ or irreducible BZ via spglib).

    Theory:
        Represents wavevectors :math:`\\mathbf{k}_q` in fractional reciprocal coordinates
        and normalized weights :math:`w_q` satisfying :math:`\\sum_q w_q = 1`.

    Algorithm:
        Produced either as a uniform Monkhorst-Pack grid or reduced to the
        irreducible Brillouin zone (IBZ) using ``spglib.get_stabilized_reciprocal_mesh``
        with proper ``is_time_reversal`` handling for magnetic/SOC sectors.

    Invariants:
        - ``kpoints_frac`` has shape ``(n_k, 3)``.
        - ``weights`` has shape ``(n_k,)``, all strictly positive, summing to ``1.0``.

    SIESTA Mapping:
        Replaces ``kpoint_scf_m`` / ``Src/kpoint_scf.F90``.
    """

    kpoints_frac: jax.Array
    weights: jax.Array
    grid_shape: tuple[int, int, int]
    shifts: tuple[float, float, float] = (0.0, 0.0, 0.0)
    is_ibz: bool = False
    used_time_reversal: bool = True

    _pytree_children = ("kpoints_frac", "weights")

    @property
    def n_k(self) -> int:
        """Number of k-points in the mesh."""
        return int(self.kpoints_frac.shape[0])


@_register_dataclass_pytree
@dataclass(frozen=True)
class TwoCenterMatrices:
    """Precomputed static sparse two-center integrals and geometric derivatives.

    Theory:
        Holds the overlap :math:`S_{\\mu\\nu}`, kinetic :math:`T_{\\mu\\nu}`,
        neutral-atom screening :math:`V^{\\text{NA}}_{\\mu\\nu}`, and Kleinman-Bylander
        nonlocal :math:`V^{\\text{KB}}_{\\mu\\nu}` (including scalar and spin-orbit
        channels for ``nspin=8``) matrices on the ``SparsePattern``, together with
        their exact derivatives wrt pair displacement :math:`\\mathbf{R}_{\\mu\\nu}`
        for Pulay and Hellmann-Feynman forces/stresses.

    Algorithm:
        Evaluated once per geometry via C++ Fourier-Bessel ``matel`` kernels
        (and on orbit representatives only when symmetry is active).

    Invariants:
        - All sparse edge arrays have leading dimension ``n_edges``.
        - :math:`H_0 = T + V^{\\text{NA}} + V^{\\text{KB}}` is Hermitian across supercell pairs.

    SIESTA Mapping:
        Replaces ``S``, ``H0`` (``T + Vna + Vkb``) from ``overlap``, ``kinefsm``,
        ``naefs``, and ``nlefsm``.
    """

    overlap: jax.Array
    kinetic: jax.Array
    v_na: jax.Array
    v_kb: jax.Array
    v_kb_so: jax.Array | None
    d_overlap_dr: jax.Array
    d_kinetic_dr: jax.Array
    d_v_na_dr: jax.Array
    d_v_kb_dr: jax.Array
    e_na_pair: jax.Array
    f_na_atoms: jax.Array
    stress_na: jax.Array
    kb_link_p: jax.Array | None = None
    kb_link_dp: jax.Array | None = None
    kb_link_orb: tuple[int, ...] = ()
    kb_link_kb: tuple[int, ...] = ()
    kb_link_cell_shift: jax.Array | None = None

    _pytree_children = (
        "overlap",
        "kinetic",
        "v_na",
        "v_kb",
        "v_kb_so",
        "d_overlap_dr",
        "d_kinetic_dr",
        "d_v_na_dr",
        "d_v_kb_dr",
        "e_na_pair",
        "f_na_atoms",
        "stress_na",
        "kb_link_p",
        "kb_link_dp",
        "kb_link_cell_shift",
    )


@dataclass(frozen=True)
class SCFConfig:
    """Immutable configuration controlling SCF mixing, smearing, XC, and symmetry.

    Theory:
        Collects physical parameters (``nspin``, electronic temperature :math:`T_e`
        in Hartree, XC functional IDs, dispersion model, mesh cutoff) and
        ``scf_params`` conditioning/adaptive controller hyperparameters.

    Algorithm:
        Static Python dataclass (no array leaves) passed as compile-time/runtime
        configuration to the SCF driver and adaptive trust-region controller.

    Invariants:
        - ``nspin in (1, 2, 4, 8)``.
        - ``electronic_temp_ha >= 0.0``.
        - ``mix_target in ("Hamiltonian", "DM")``.
        - ``mesh_criterion in ("jsiesta", "siesta")``; ``mesh_subdivisions >= 1`` (SIESTA ``MeshSubDivisions``).
        - ``hfx_n_gauss`` (Gaussians per orbital shell) and ``hfx_screen_tol`` (screening of the four-centre
          integrals, Hartree) are used only when ``xc_functional`` is a hybrid. ``hfx_pattern_scale >= 1`` extends
          the sparse pattern to orbital pairs within that multiple of the sum of their radii. ``hfx_method`` is
          ``"four_centre"`` (default) or ``"local_ri"`` (``jax_siesta.hfx.local_ri``, energies and eigenvalues only);
          ``hfx_ri_threshold`` and ``hfx_ri_extra_threshold`` set its auxiliary basis.
        - ``net_charge`` is the charge of the cell in units of ``e`` (positive: electrons removed); the periodic
          Hartree term then implies a uniform compensating background (``jax_siesta.grid.electrostatics``).
        - ``slab_dipole_correction`` (SIESTA ``Slab.DipoleCorrection``) and ``external_field_v_ang`` (Cartesian,
          V/Ang, SIESTA ``ExternalElectricField``; ``None`` or an all-zero vector means no field) act only on a slab:
          vacuum along exactly one lattice vector, which must be normal to the other two, and a field along that
          normal. Both default to off; then the electrostatics is the periodic one.
        - ``occupation_function`` is stored in canonical form (``"fd"``, ``"gaussian"``, ``"mp"``, ``"cold"``; any
          spelling of ``OCCUPATION_ALIASES`` is accepted); ``mp_order`` in ``0..MAX_MP_ORDER`` is used by ``"mp"``
          only (order 0 is Gaussian smearing). The smearing width of every function is ``electronic_temp_ha``
          (:math:`\\sigma = k_B T`, as in SIESTA).
        - ``fixed_spin_moment`` (:math:`N_\\uparrow - N_\\downarrow` in Bohr magnetons, SIESTA's ``Spin.Total`` with
          ``Spin.Fix``) is ``None`` (no constraint) or a number; a number needs ``nspin == 2``.
        - ``mixer_variant in ("tikhonov", "pulay", "broyden", "adiis")``; ``"adiis"`` requires
          ``mix_target == "Hamiltonian"``. (Until D-022 ``"adiis"``/``"broyden"`` were Pulay with a different diagonal
          shift and raised ``NotImplementedError``.)
        - ``kerker_q0sq_ry`` (:math:`q_0^2` in Bohr\\ :sup:`-2`, i.e. Ry; ``JSiesta.Mix.Kerker.q0sq``) switches on the
          Kerker preconditioner of ``jax_siesta.scf.preconditioner`` when positive: the mesh potential is mixed and
          the charge part of the residual step is multiplied by :math:`(q^2 + p_{\\min} q_0^2)/(q^2 + q_0^2)` with
          :math:`p_{\\min}` = ``kerker_floor`` in ``[0, 1)``. It needs ``mix_target == "Hamiltonian"``, a mixer other
          than ``"adiis"`` and ``nspin`` 1 or 2 (and, checked by ``run_scf``, an LDA or GGA functional without exact
          exchange). The default 0 is the unpreconditioned mixing, bit for bit.
        - ``grid_cell_sampling`` (SIESTA ``%block Grid.CellSampling``) lists rigid displacements of the atoms in
          units of the mesh cell vectors, the origin excluded (it is always part of the average); the mesh terms of
          the energy, forces and stress are averaged over the origin and these points at the final density matrix
          (``jax_siesta.grid.mesh.grid_cell_displacements``). With ``grid_cell_sampling_scf`` (default) the
          Hamiltonian of every SCF iteration is that average too, so the forces and stress remain derivatives of the
          reported energy; with ``False`` (SIESTA's way, ``JSiesta.Grid.CellSampling.SCF F``) they are averages at a
          density matrix that is self-consistent for the undisplaced mesh only, and not derivatives of the reported
          energy. The empty default of ``grid_cell_sampling`` is no sampling, bit for bit. Refused with ``use_symmetry``,
          ``nspin`` 4 and 8, the slab dipole correction or a field, rVV10, and (in the SCF) the Kerker
          preconditioner; ``run_scf`` also refuses hybrid and meta-GGA functionals.
        - ``eigensolver`` selects the solve of the SCF (``jax_siesta.scf.subset_solver``): ``"full"`` computes every
          state with the compiled ``jnp.linalg.eigh`` (any device), ``"partial"`` the lowest ``eigenstates`` states per
          k-point and spin channel with a LAPACK subset driver on the host CPU, raised automatically when a state left
          out could hold charge; ``"auto"`` (default) is ``"partial"`` on a CPU from ``PARTIAL_AUTO_MIN_BASIS`` basis
          functions on (or when ``eigenstates`` is given) and ``"full"`` otherwise. ``eigenstates`` follows SIESTA's
          ``NumberOfEigenStates`` (a positive count, or minus the number of states above the occupied ones; ``None``:
          occupied plus a quarter, at least 16) and is refused with ``"full"``. Consumers of the spectrum (bands,
          DOS, PDOS, ``.EIG``) diagonalise the converged Hamiltonian themselves and always get every state.
        - The field defaults (``mesh_cutoff_ry`` 150 Ry, ``xc_functional`` PBE) are low-level defaults of the
          developer API and its tests. They are not the user-facing defaults. ``Calculation.from_fdf`` and
          ``Calculation.from_structure`` take theirs from ``jax_siesta.app.defaults.USER_DEFAULTS`` (300 Ry, LDA,
          as in SIESTA). Keep these field defaults unchanged; many tests rely on them.

    SIESTA Mapping:
        Consolidates ``siesta_options``, ``m_mixing_scf``, and ``scf_adaptive.lua``.
    """

    nspin: int = 1
    max_scf_iterations: int = 100
    d_tol: float = 1e-5
    h_tol_ha: float = 1e-5
    e_tol_ha: float = 1e-6
    electronic_temp_ha: float = 300.0 * KB_HARTREE_PER_KELVIN
    occupation_function: str = "fd"
    mp_order: int = 1
    fixed_spin_moment: float | None = None
    mesh_cutoff_ry: float = 150.0
    mesh_criterion: str = "siesta"
    mesh_subdivisions: int = 2
    xc_functional: str = "PBE"
    dispersion: str = "none"
    mix_target: str = "Hamiltonian"
    mixer_variant: str = "tikhonov"
    mix_spin: str = "decoupled"
    mix_weight: float | None = None
    mix_history: int | None = None
    tikhonov_reg: float | None = None
    svd_tol: float = 1e-12
    enable_adaptive_controller: bool = True
    enable_smearing_annealing: bool = False
    use_symmetry: bool = False
    symmetrize_grid: bool = True
    symprec: float = 1e-5
    mag_symprec: float = 1e-3
    net_charge: float = 0.0
    hfx_n_gauss: int = 5
    hfx_screen_tol: float = 1e-7
    hfx_pattern_scale: float = 1.0
    hfx_method: str = "four_centre"
    hfx_ri_threshold: float = 1e-4
    hfx_ri_extra_threshold: float = 1e-2
    slab_dipole_correction: bool = False
    external_field_v_ang: tuple[float, float, float] | None = None
    kerker_q0sq_ry: float = 0.0
    kerker_floor: float = 0.0
    grid_cell_sampling: tuple[tuple[float, float, float], ...] = ()
    grid_cell_sampling_scf: bool = True
    eigensolver: str = "auto"
    eigenstates: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._check_grid_cell_sampling()
        self._check_eigensolver()
        for name in ("kerker_q0sq_ry", "kerker_floor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(float(value)):
                raise ValueError(f"{name}={value!r} must be a finite number.")
            object.__setattr__(self, name, float(value))
        if self.kerker_q0sq_ry < 0.0:
            raise ValueError(f"kerker_q0sq_ry={self.kerker_q0sq_ry!r} must be >= 0 (0 switches the preconditioner off).")
        if not 0.0 <= self.kerker_floor < 1.0:
            raise ValueError(f"kerker_floor={self.kerker_floor!r} must be in [0, 1).")
        if self.kerker_q0sq_ry > 0.0:
            if self.mix_target != "Hamiltonian":
                raise ValueError(
                    "The Kerker preconditioner (kerker_q0sq_ry > 0) acts on the mesh potential of Hamiltonian mixing; "
                    f"mix_target={self.mix_target!r} is not supported with it."
                )
            if self.mixer_variant == "adiis":
                raise ValueError("The Kerker preconditioner (kerker_q0sq_ry > 0) is not available with mixer_variant='adiis'.")
            if self.nspin not in (1, 2):
                raise ValueError(
                    f"The Kerker preconditioner (kerker_q0sq_ry > 0) is implemented for nspin 1 and 2, not nspin={self.nspin}."
                )
        if not isinstance(self.slab_dipole_correction, (bool, np.bool_)):
            raise ValueError(f"slab_dipole_correction={self.slab_dipole_correction!r} must be True or False.")
        object.__setattr__(self, "slab_dipole_correction", bool(self.slab_dipole_correction))
        if self.external_field_v_ang is not None:
            vec = tuple(float(x) for x in np.asarray(self.external_field_v_ang, dtype=np.float64).reshape(-1))
            if len(vec) != 3 or not all(np.isfinite(vec)):
                raise ValueError(
                    f"external_field_v_ang={self.external_field_v_ang!r} must be three finite numbers (V/Ang, Cartesian)."
                )
            object.__setattr__(self, "external_field_v_ang", vec if any(vec) else None)
        if self.nspin not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported nspin={self.nspin}; expected one of (1, 2, 4, 8).")
        if self.mesh_criterion not in ("jsiesta", "siesta"):
            raise ValueError(f"Unsupported mesh_criterion={self.mesh_criterion!r}; expected 'jsiesta' or 'siesta'.")
        if self.mesh_subdivisions < 1:
            raise ValueError("mesh_subdivisions must be >= 1.")
        if self.mix_target not in ("Hamiltonian", "DM"):
            raise ValueError(f"Unsupported mix_target={self.mix_target!r}.")
        if self.mixer_variant not in ("tikhonov", "pulay", "broyden", "adiis"):
            raise ValueError(f"Unsupported mixer_variant={self.mixer_variant!r}.")
        if self.mixer_variant == "adiis" and self.mix_target != "Hamiltonian":
            raise ValueError("mixer_variant='adiis' needs mix_target='Hamiltonian' (it uses H[D_out] and E[D_out]).")
        if self.mix_spin not in ("coupled", "decoupled"):
            raise ValueError(f"Unsupported mix_spin={self.mix_spin!r}.")
        key = str(self.occupation_function).strip().lower()
        if key not in OCCUPATION_ALIASES:
            raise ValueError(
                f"Unsupported occupation_function={self.occupation_function!r}; expected 'fd' (Fermi-Dirac), 'mp' "
                "(Methfessel-Paxton, order mp_order), 'cold' (Marzari-Vanderbilt) or 'gaussian'."
            )
        object.__setattr__(self, "occupation_function", OCCUPATION_ALIASES[key])
        if isinstance(self.mp_order, bool) or int(self.mp_order) != self.mp_order or not 0 <= int(self.mp_order) <= MAX_MP_ORDER:
            raise ValueError(f"mp_order={self.mp_order!r} must be an integer in 0..{MAX_MP_ORDER} (0 is Gaussian smearing).")
        object.__setattr__(self, "mp_order", int(self.mp_order))
        if self.fixed_spin_moment is not None:
            if self.nspin != 2:
                raise ValueError(
                    f"fixed_spin_moment={self.fixed_spin_moment!r} needs a collinear spin-polarised run (nspin=2); "
                    f"this one has nspin={self.nspin}. SIESTA likewise fixes the spin only for collinear spin."
                )
            object.__setattr__(self, "fixed_spin_moment", float(self.fixed_spin_moment))

    def _check_eigensolver(self) -> None:
        """Normalise ``eigensolver`` and ``eigenstates`` and refuse values that cannot be honoured."""
        solver = str(self.eigensolver).strip().lower()
        if solver not in ("auto", "full", "partial"):
            raise ValueError(
                f"eigensolver={self.eigensolver!r}; expected 'auto', 'full' (every state) or 'partial' (the lowest "
                "eigenstates states, LAPACK subset solver on the CPU)."
            )
        object.__setattr__(self, "eigensolver", solver)
        if self.eigenstates is not None:
            if isinstance(self.eigenstates, bool) or int(self.eigenstates) != self.eigenstates:
                raise ValueError(f"eigenstates={self.eigenstates!r} must be an integer or None.")
            object.__setattr__(self, "eigenstates", int(self.eigenstates))
            if solver == "full":
                raise ValueError(
                    "eigenstates (NumberOfEigenStates) is used by the partial eigensolver only; eigensolver='full' "
                    "computes every state. Use eigensolver='partial' or 'auto', or leave eigenstates unset."
                )

    def _check_grid_cell_sampling(self) -> None:
        """Normalise ``grid_cell_sampling`` to float triples and refuse the combinations it does not support."""
        try:
            pts = tuple(
                tuple(float(x) for x in np.asarray(p, dtype=np.float64).reshape(-1)) for p in self.grid_cell_sampling
            )
        except (TypeError, ValueError):
            raise ValueError(
                f"grid_cell_sampling={self.grid_cell_sampling!r} must be a sequence of (f1, f2, f3) fractions of the "
                "mesh cell vectors."
            ) from None
        if any(len(p) != 3 or not all(np.isfinite(p)) for p in pts):
            raise ValueError(
                f"grid_cell_sampling={self.grid_cell_sampling!r} must be a sequence of three finite numbers per point "
                "(fractions of the mesh cell vectors)."
            )
        object.__setattr__(self, "grid_cell_sampling", pts)
        if not isinstance(self.grid_cell_sampling_scf, (bool, np.bool_)):
            raise ValueError(f"grid_cell_sampling_scf={self.grid_cell_sampling_scf!r} must be True or False.")
        object.__setattr__(self, "grid_cell_sampling_scf", bool(self.grid_cell_sampling_scf))
        if not pts:
            return
        what = "Grid-cell sampling (grid_cell_sampling, %block Grid.CellSampling)"
        if self.use_symmetry:
            raise ValueError(
                f"{what} cannot be combined with use_symmetry: a displaced mesh is not mapped onto itself by the "
                "operations with fractional translations, so the symmetrised mesh quantities would be wrong. Switch "
                "the symmetry off (JSiesta.UseSymmetry F)."
            )
        if self.nspin not in (1, 2):
            raise ValueError(f"{what} is implemented and tested for nspin 1 and 2, not nspin={self.nspin}.")
        if self.slab_dipole_correction or self.external_field_v_ang is not None:
            raise ValueError(
                f"{what} is not available with the slab dipole correction or an external field (not tested)."
            )
        if str(self.dispersion).upper() == "RVV10":
            raise ValueError(f"{what} is not available with the rVV10 dispersion (not tested).")
        if self.grid_cell_sampling_scf and float(self.kerker_q0sq_ry) > 0.0:
            raise ValueError(
                f"{what} inside the SCF (grid_cell_sampling_scf) cannot be combined with the Kerker preconditioner: "
                "it mixes one mesh potential, and the sampled Hamiltonian is an average over displaced meshes."
            )


@_register_dataclass_pytree
@dataclass(frozen=True)
class SCFState:
    """Complete mutable-free state snapshot of one SCF iteration.

    Theory:
        Tracks sparse Hamiltonian :math:`H`, density matrix :math:`D`, energy-density
        matrix :math:`E`, Fermi level :math:`\\mu_F`, adaptive trust-region state
        (:math:`w_{\\text{cur}}`, ``streak_bad``, active :math:`T_e`), and Krylov history.

    Algorithm:
        Passed functionally from step ``iscf`` to ``iscf + 1`` inside ``jax.lax``
        or the adaptive SCF driver, enabling exact checkpointing and zero hidden state.

    Invariants:
        - ``dm`` and ``edm`` have shape ``(n_spin_mat, n_edges)`` (real or complex).
        - ``history_x`` and ``history_f`` share identical leading history capacity.
        - ``harris_energy_ha`` is the Harris-Foulkes free energy of the last iteration (``None`` before the first);
          ``harris_provenance`` is ``"exact_dm_mixing"`` (``H_in = H[D_in]``) or ``"siesta_h_mixing"``
          (``D_in`` = previous ``D_out``, as SIESTA does when mixing the Hamiltonian; not variational).
        - ``history_d`` (output density matrices) and ``history_e`` (their energies) exist only for the ADIIS mixer
          and share that capacity; they are ``None`` otherwise.
        - ``fermi_levels_spin_ha`` is ``(mu_up, mu_down)`` (Hartree) of a run at a fixed spin moment and ``None``
          otherwise; ``fermi_level_ha`` is then their mean. ``entropy_ha`` is :math:`-\\sigma S` with the generalised
          entropy of the occupation function.
        - ``eigensolver_summary`` is the line of ``jax_siesta.scf.subset_solver.EigensolverChoice.summary`` for the
          solver of the run, with the final number of states and any raise of it (set by ``run_scf``).

    SIESTA Mapping:
        Replaces ``Dscf``, ``Escf``, ``H``, ``Efermi`` (``Efs`` with ``Spin.Fix``), and ``m_mixing`` internal
        buffers.
    """

    iteration: int
    h_sparse: jax.Array
    dm_in: jax.Array
    dm_out: jax.Array
    edm_out: jax.Array
    fermi_level_ha: jax.Array
    entropy_ha: jax.Array
    last_scf_free_e_ha: jax.Array
    w_cur: jax.Array
    w_base: jax.Array
    active_temp_ha: jax.Array
    streak_bad: int
    prev_d_max: jax.Array
    prev_h_max: jax.Array
    history_x: jax.Array
    history_f: jax.Array
    history_count: int
    converged: bool = False
    outcome: str = "running"
    history_d: jax.Array | None = None
    history_e: jax.Array | None = None
    harris_energy_ha: jax.Array | None = None
    harris_provenance: str = "not_computed"
    fermi_levels_spin_ha: jax.Array | None = None
    eigensolver_summary: str = ""

    _pytree_children = (
        "h_sparse",
        "dm_in",
        "dm_out",
        "edm_out",
        "fermi_level_ha",
        "entropy_ha",
        "last_scf_free_e_ha",
        "w_cur",
        "w_base",
        "active_temp_ha",
        "prev_d_max",
        "prev_h_max",
        "history_x",
        "history_f",
        "history_d",
        "history_e",
        "harris_energy_ha",
        "fermi_levels_spin_ha",
    )


@_register_dataclass_pytree
@dataclass(frozen=True)
class Observables:
    """Provenanced static DFT observables satisfying the ``DM_out`` energy contract.

    Theory:
        Separates the in-flight SCF loop energy (``last_scf_free_e_ha``) from the
        mandatory fresh non-mixed post-SCF evaluation on ``DM_out``
        (``final_post_scf_free_e_ha``), alongside decomposed Kohn-Sham terms,
        Harris functional energy (of the last SCF iteration, with ``harris_provenance``), fixed-(D,E) variational atomic forces, stress
        tensor, and magnetic moments.

    Algorithm:
        Can be serialized directly to ``validation.py`` schema-v1 ``observables.json``
        in explicit Hartree / eV / Bohr units with no silent fallback between
        ``last_scf_free_e`` and ``final_post_scf_free_e``.

    Invariants:
        - ``dm_out_recomputed`` must be ``True`` for any accepted ``converged`` result.
        - ``outcome`` belongs to the five-state taxonomy:
          ``converged``, ``iteration_cap_exhausted``, ``numerical_breakdown``,
          ``invalid_input``, ``normal_state_collapse``.
        - ``e_exact_exchange_ha`` is the exact-exchange energy of a hybrid functional (zero otherwise); it is part
          of ``total_energy_ha`` and not of ``e_xc_ha``, which holds the semilocal remainder.
        - ``forces_available`` is false when forces and stress were not computed
          (``compute_forces_stress=False``); the arrays are then zero.
        - ``total_energy_ha`` is :math:`E` (no entropy term), ``final_post_scf_free_e_ha`` is
          :math:`F = E - \\sigma S` (the energy the forces and stress derive from) and ``energy_extrapolated_ha`` is
          the estimate of :math:`E` at zero smearing width (``jax_siesta.scf.occupations.extrapolation_weights``;
          ``None`` for observables built by hand).
        - ``fermi_levels_spin_ha`` is ``(mu_up, mu_down)`` for a fixed spin moment, else ``None``.
        - ``e_dipole_ha`` is the energy of the slab dipole correction and of an external field
          (``jax_siesta.grid.electrostatics.slab_dipole_terms``); it is part of ``total_energy_ha`` and of the
          energy the forces and stress derive from, and not of ``e_hartree_ha``. ``slab_dipole_e_bohr`` is the dipole
          of the cell along the slab normal that it was computed from (``None`` without correction or field).
        - ``e_madelung_ha`` is the Madelung correction :math:`-q^2 E_M` of a charged isolated system. It is added
          to ``total_energy_ha``, ``final_post_scf_free_e_ha``, ``harris_energy_ha`` and
          ``energy_extrapolated_ha`` only when ``madelung_applied``; it depends on the cell only, so it has no force,
          and its strain derivative is not in the stress.
        - With grid-cell sampling (``SCFConfig.grid_cell_sampling``) ``grid_cell_samples`` is the number of mesh
          positions averaged (the origin included) and ``grid_cell_sampling_mode`` is ``"scf"`` (the SCF used the
          averaged Hamiltonian: forces and stress are derivatives of the averaged energy) or ``"post_scf"``
          (SIESTA's way: energy, forces and stress are averages at the density matrix of the undisplaced mesh, and
          the forces are not derivatives of the reported energy); ``"off"`` without sampling.
          ``grid_cell_force_spread_ha_per_bohr`` is the largest deviation of a sampled mesh force component from
          the average (SIESTA prints it as "Max (sampled force - avg. force)"); ``None`` without sampling.

    SIESTA Mapping:
        Consolidates ``m_energies``, ``post_scf_work``, ``compute_energies``,
        ``fa``, and ``stress`` from SIESTA and ``scf_params/ENERGY_CONTRACT.md``.
    """

    outcome: str
    converged: bool
    n_iterations: int
    dm_out_recomputed: bool
    last_scf_free_e_ha: jax.Array
    last_scf_cycle: int
    final_post_scf_free_e_ha: jax.Array
    total_energy_ha: jax.Array
    harris_energy_ha: jax.Array
    e_kinetic_ha: jax.Array
    e_na_ha: jax.Array
    e_kb_ha: jax.Array
    e_hartree_ha: jax.Array
    e_xc_ha: jax.Array
    e_disp_ha: jax.Array
    e_entropy_ha: jax.Array
    fermi_level_ha: jax.Array
    forces_ha_per_bohr: jax.Array
    stress_ha_per_bohr3: jax.Array
    total_spin_moment: jax.Array
    atomic_spin_moments: jax.Array
    charge_residual: jax.Array
    d_max: jax.Array
    h_max_ha: jax.Array
    active_symmetry_ops: int = 1
    magnetic_subgroup: str = "P1"
    xc_backend: str = "builtin_cpp"
    harris_provenance: str = "not_computed"
    e_exact_exchange_ha: float = 0.0
    forces_available: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    energy_extrapolated_ha: jax.Array | None = None
    fermi_levels_spin_ha: jax.Array | None = None
    e_dipole_ha: float = 0.0
    slab_dipole_e_bohr: float | None = None
    e_madelung_ha: float = 0.0
    madelung_applied: bool = False
    grid_cell_samples: int = 1
    grid_cell_sampling_mode: str = "off"
    grid_cell_force_spread_ha_per_bohr: float | None = None

    _pytree_children = (
        "last_scf_free_e_ha",
        "final_post_scf_free_e_ha",
        "total_energy_ha",
        "harris_energy_ha",
        "e_kinetic_ha",
        "e_na_ha",
        "e_kb_ha",
        "e_hartree_ha",
        "e_xc_ha",
        "e_disp_ha",
        "e_entropy_ha",
        "fermi_level_ha",
        "forces_ha_per_bohr",
        "stress_ha_per_bohr3",
        "total_spin_moment",
        "atomic_spin_moments",
        "charge_residual",
        "d_max",
        "h_max_ha",
        "energy_extrapolated_ha",
        "fermi_levels_spin_ha",
    )
