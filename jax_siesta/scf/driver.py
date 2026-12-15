r"""Static KS-DFT SCF loop driver with ``scf_params`` adaptive control and symmetry hooks.

Theory:
    Executes the self-consistent Kohn-Sham fixed-point loop on a uniform 3D
    real-space mesh and sparse NAO basis:

    1. Assemble :math:`H(\mathbf{R}) = H_0 + H_{\text{grid}}[D_{\text{in}}]`
    2. Solve :math:`H(\mathbf{k})C = S(\mathbf{k})C\varepsilon` across k-points
    3. Build the output density matrix :math:`D_{\text{out}}` (the energy-density matrix :math:`E_{\text{out}}`
       only once, from the states of the last iteration: nothing inside the loop uses it)
    4. Optional native symmetry projection :math:`D_{\text{out}} \leftarrow \mathcal{P}_{\text{sym}}(D_{\text{out}})`
    5. Evaluate residuals, adaptive trust-region / smearing controller, and mix
    6. Scatter :math:`\rho(\mathbf{r}) = \text{rhoofd}(D)` and optional grid symmetrization
    7. Solve Poisson (:math:`V_H`) + XC (:math:`V_{\text{xc}}`) + rVV10 + :math:`V^{\text{NA}}` and gather :math:`H_{\text{grid}}`

Algorithm:
    Purely functional state loop over ``SCFState`` with zero global state. Supports
    both Hamiltonian mixing (default) and density-matrix mixing, plus optional
    ``SymmetryProjector`` hooks for Phase 2.

Invariants:
    - Records ``last_scf_free_e_ha`` separately from the mandatory post-SCF ``DM_out`` pass.
    - Guarantees exact user target ``electronic_temp_ha`` upon convergence.

SIESTA Mapping:
    Replaces ``siesta_forces.F``, ``scfconvergence_test.F``, and ``m_compute_dm.F90``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_siesta.core.protocols import ExactExchange, SymmetryProjector, bind_symmetry, symmetry_jit_arrays
from jax_siesta.core.types import (
    BasisData,
    KPointMesh,
    SCFConfig,
    SCFState,
    SparsePattern,
    Structure,
    TwoCenterMatrices,
)
from jax_siesta.grid.electrostatics import (
    ElectrostaticSetup,
    check_open_boundaries,
    electrostatic_setup,
    slab_dipole_terms,
)
from jax_siesta.grid.mesh import (
    GridOps,
    _pack_basis_grid_buffers,
    _pack_na_buffers,
    check_grid_cell_sampling,
    choose_mesh_dimensions,
    grid_cell_displacements,
    neutral_atom_grid_differentiable,
    rhoofd_differentiable,
    tau_core_grid_differentiable,
    tauofd_differentiable,
    vmat_differentiable,
    vmat_tau_differentiable,
)
from jax_siesta.io.siesta_files import normalize_dm
from jax_siesta.scf.controller import update_adaptive_state
from jax_siesta.scf.descriptors import recommend_scf_defaults
from jax_siesta.scf.eigensolver import (
    DROPPED_OCCUPATION_TOL,
    AssemblyPlan,
    CellPlan,
    GeneralizedEigenSolver,
    KSStates,
    OverlapConditioning,
    _chunk_count,
    _chunked,
    bloch_assembly_plan,
    choose_k_batch_size,
    conditioning_from_eigenvalues,
    default_n_keep,
)
from jax_siesta.scf.mixer import TikhonovPulayMixer
from jax_siesta.scf.occupations import COUNT_TOLERANCE_RELATIVE, occupation_kind, occupation_label, signed_occupations
from jax_siesta.scf.preconditioner import KERKER_MIX_WEIGHT, kerker_filter
from jax_siesta.scf.subset_solver import (
    choose_eigensolver,
    grown_states,
    host_eigen_states,
    host_overlap_factors,
    occupation_tail_x,
    states_cover_occupations,
)
from jax_siesta.xc.dispersion import RVV10Dispersion
from jax_siesta.xc.functional import LibxcFFIEvaluator, exact_exchange_spec


def build_monkhorst_pack_mesh(
    grid_shape: tuple[int, int, int],
    shifts: tuple[float, float, float] = (0.0, 0.0, 0.0),
    time_reversal: bool = False,
) -> KPointMesh:
    r"""Construct a uniform Monkhorst-Pack Brillouin-zone mesh, optionally with time-reversal pairs folded.

    Theory:
        Generates fractional wavevectors :math:`k_\alpha = (i_\alpha + s_\alpha)/N_\alpha`
        folded into :math:`(-1/2, 1/2]` with uniform weights :math:`w_q = 1 / (N_1 N_2 N_3)`.
        Without spin-orbit coupling or non-collinear spin (``nspin`` 1 and 2) the sparse Hamiltonian is real, so
        :math:`H(-\mathbf{k}) = H(\mathbf{k})^*`: the eigenvalues at :math:`\pm\mathbf{k}` coincide and the
        eigenvectors are complex conjugate, so both contribute the same
        :math:`\mathrm{Re}\, e^{-2\pi i\mathbf{k}\cdot\mathbf{T}} D_{\mathbf{k}}` to the real-space density
        and energy-density matrices. One point of each pair with twice the weight gives the same results.
        For ``nspin`` 4 and 8 time reversal also flips the spin and the pairs are not equivalent.

    Algorithm:
        Cartesian product of 1D uniform fractional grids. With ``time_reversal``, the partner of grid point
        :math:`i` is :math:`j \equiv -i - 2s \pmod N` per axis; it is on the grid only when every
        :math:`2 s_\alpha` is an integer (unshifted or half-shifted grids), otherwise nothing is folded. Of each
        pair the point with the lower index is kept with weight :math:`2/N_k`; a point that is its own partner
        (every :math:`2k_\alpha` integer) keeps :math:`1/N_k`. The order of the kept points is that of the full
        mesh.

    Parameters:
        grid_shape: Tuple ``(nk1, nk2, nk3)`` of positive integers.
        shifts: Fractional grid offsets in ``[0, 1)``, in units of the grid spacing.
        time_reversal: Fold :math:`\mathbf{k}` and :math:`-\mathbf{k}`. Valid only for SCF runs with ``nspin``
            1 or 2 that need nothing but k-point sums (density, energies, forces, stress). Consumers that need
            the states on the full mesh (down-folding, band output per k-point) must use the default ``False``.

    Returns:
        ``KPointMesh`` with ``is_ibz=False``; ``used_time_reversal`` says whether pairs were folded.

    Invariants:
        - ``sum(weights) == 1.0``.
        - With ``time_reversal``, k-point sums of real-space quantities (``nspin`` 1, 2) equal those of the full
          mesh up to rounding (about 1e-13 relative, measured on Si).

    SIESTA Mapping:
        Replaces the Monkhorst-Pack setup in ``kpoint_grid.F90``, which by default also reduces the grid by
        time reversal when spin-orbit coupling is off.
    """
    axes = []
    for n, sh in zip(grid_shape, shifts, strict=True):
        pts = (np.arange(n, dtype=np.float64) + sh) / float(n)
        pts = pts - np.round(pts)
        axes.append(pts)
    g0, g1, g2 = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    kpts = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=-1)
    n_k = kpts.shape[0]
    weights = np.full((n_k,), 1.0 / float(n_k), dtype=np.float64)
    folded = False
    if time_reversal and all(abs(2.0 * float(s) - round(2.0 * float(s))) < 1e-9 for s in shifts):
        dims = [int(n) for n in grid_shape]
        idx = np.indices(dims).reshape(3, -1)  # grid indices in the order of kpts (C order, "ij" meshgrid)
        partner = [(-idx[a] - int(round(2.0 * float(shifts[a])))) % dims[a] for a in range(3)]
        p_flat = np.ravel_multi_index(tuple(partner), tuple(dims))
        own = np.arange(n_k)
        keep = p_flat >= own
        weights = np.where(p_flat == own, 1.0, 2.0)[keep] / float(n_k)
        kpts = kpts[keep]
        folded = bool(np.any(~keep))
    return KPointMesh(
        kpoints_frac=jnp.asarray(kpts, dtype=jnp.float64),
        weights=jnp.asarray(weights, dtype=jnp.float64),
        grid_shape=grid_shape,
        shifts=shifts,
        is_ibz=False,
        used_time_reversal=folded,
    )


def _trace_dm_h(dm: jax.Array, h: jax.Array, nspin: int) -> jax.Array:
    """Spin-resolved ``Re Tr[D^dagger H]`` over the sparse edges (off-diagonal spin blocks count twice)."""
    if nspin in (4, 8):
        return jnp.sum(
            jnp.real(dm[0]) * jnp.real(h[0])
            + jnp.real(dm[1]) * jnp.real(h[1])
            + jnp.imag(dm[0]) * jnp.imag(h[0])
            + jnp.imag(dm[1]) * jnp.imag(h[1])
            + 2.0 * (jnp.real(dm[2]) * jnp.real(h[2]) + jnp.real(dm[3]) * jnp.real(h[3]))
        )
    if nspin == 2:
        return jnp.sum(jnp.real(dm) * jnp.real(h))
    return jnp.sum(jnp.real(dm[0]) * jnp.real(h[0]))


#: After the SCF a warning is given when the electron count of the density matrix, Tr[D S], differs from the target
#: by more than this fraction of it. The Fermi-level bisection fixes the count to about 1e-12 N and the symmetry
#: projection preserves it, so a larger difference is structural (for example a correction matrix that adds charge).
CHARGE_RESIDUAL_WARN_RELATIVE = 1.0e-6
#: A difference above this many electrons raises: the density matrix, and with it the energy, forces and stress, is
#: wrong (a charged cell by 1e-3 electrons moves the Hartree energy of a small cell by meV).
CHARGE_RESIDUAL_ERROR_ELECTRONS = 1.0e-3


def electron_count_residual(dm: jax.Array, overlap: jax.Array, n_electrons: float, nspin: int) -> float:
    r"""Electron count of a sparse density matrix minus the target, :math:`\mathrm{Tr}[D S] - N`.

    Theory:
        :math:`\mathrm{Tr}[D S] = \sum_{\mu\nu\mathbf{T}} D_{\mu\nu}(\mathbf{T}) S_{\mu\nu}(\mathbf{T})` is the
        number of electrons the density matrix holds (Mulliken total), exact for any basis; unlike the integral
        of the density on the mesh it has no discretisation error.

    Algorithm:
        Sum over the edges of ``D * S`` for the charge channels (``uu + dd``, real parts for ``nspin`` 4 and 8).

    Parameters:
        dm: Density matrix ``(n_spin_mat, n_edges)`` (e.g. ``SCFState.dm_out``).
        overlap: Overlap ``(n_edges,)`` on the same pattern.
        n_electrons: Target electron count.
        nspin: Spin mode ``1, 2, 4, 8``.

    Returns:
        :math:`\mathrm{Tr}[D S] - N` in electrons.

    Invariants:
        Zero to about 1e-12 N for the output of ``GeneralizedEigenSolver.solve``.

    SIESTA Mapping:
        The ``Qtot`` of SIESTA's Mulliken analysis minus the number of valence electrons.
    """
    d = jnp.real(dm[0]) if nspin == 1 else jnp.real(dm[0]) + jnp.real(dm[1])
    return float(jnp.sum(d * jnp.real(overlap))) - float(n_electrons)


def _check_electron_count(dm: jax.Array, overlap: jax.Array, n_electrons: float, nspin: int) -> float:
    """``electron_count_residual``, with a warning above ``CHARGE_RESIDUAL_WARN_RELATIVE * N`` and an error above
    ``CHARGE_RESIDUAL_ERROR_ELECTRONS``."""
    res = electron_count_residual(dm, overlap, n_electrons, nspin)
    if abs(res) > CHARGE_RESIDUAL_ERROR_ELECTRONS:
        raise RuntimeError(
            f"The density matrix holds Tr[D S] = {n_electrons + res:.8f} electrons instead of {n_electrons:.8f} "
            f"(difference {res:+.3e}): the electron count is wrong, and so are the energy, forces and stress."
        )
    if abs(res) > CHARGE_RESIDUAL_WARN_RELATIVE * abs(n_electrons):
        warnings.warn(
            f"Tr[D S] - N = {res:+.3e} electrons after the SCF (more than {CHARGE_RESIDUAL_WARN_RELATIVE:g} N).",
            RuntimeWarning,
            stacklevel=3,
        )
    return res


def _check_occupation_count(states: KSStates | None, n_electrons: float, occupation: tuple[str, int]) -> None:
    """Warn when the Fermi-level search did not meet the electron count to ``COUNT_TOLERANCE_RELATIVE * N``."""
    if states is None or states.count_error is None:
        return
    err = float(states.count_error)
    if not abs(err) <= COUNT_TOLERANCE_RELATIVE * max(abs(n_electrons), 1.0):
        warnings.warn(
            f"The Fermi level found for {occupation_label(*occupation)} occupations gives an electron count off by "
            f"{err:+.3e} (more than {COUNT_TOLERANCE_RELATIVE:g} N). The occupations do not sum to the electron "
            "count; check the smearing width and the spectrum.",
            RuntimeWarning,
            stacklevel=3,
        )


def _check_spin_moment(dm: jax.Array, overlap: jax.Array, spin_moment: float | None, corrected: bool) -> None:
    """Warn when the moment of the density matrix, Tr[(D_up - D_down) S], differs from a fixed moment by > 1e-6."""
    if spin_moment is None or corrected:
        return
    moment = float(jnp.sum((jnp.real(dm[0]) - jnp.real(dm[1])) * jnp.real(overlap)))
    if abs(moment - spin_moment) > 1e-6:
        warnings.warn(
            f"Fixed spin moment {spin_moment:g} Bohr magnetons, but the density matrix has Tr[(D_up - D_down) S] = "
            f"{moment:.8f}.",
            RuntimeWarning,
            stacklevel=3,
        )


def _check_fixed_spin_moment(
    spin_moment: float, n_electrons: float, n_orb: int, nspin: int, sym_proj: SymmetryProjector | None
) -> None:
    """``ValueError`` for a fixed spin moment that cannot be honoured (spin mode, electron count, spin-flip symmetry)."""
    if nspin != 2:
        raise ValueError(f"A fixed spin moment needs nspin = 2 (collinear spin); this run has nspin = {nspin}.")
    n_up, n_dn = 0.5 * (n_electrons + spin_moment), 0.5 * (n_electrons - spin_moment)
    slack = 1e-9 * max(n_electrons, 1.0)
    if min(n_up, n_dn) < -slack or max(n_up, n_dn) > n_orb + slack:
        raise ValueError(
            f"Fixed spin moment {spin_moment:g} with {n_electrons:g} electrons gives {n_up:g} up and {n_dn:g} down "
            f"electrons; each channel must hold between 0 and {n_orb} (the number of orbitals)."
        )
    time_rev = getattr(getattr(sym_proj, "sg", None), "time_reversals", None)
    if spin_moment != 0.0 and time_rev is not None and bool(np.any(np.asarray(time_rev))):
        raise ValueError(
            "The magnetic group of the starting moments has operations combined with time reversal (they exchange "
            "the up and down channels and make the total moment zero), which contradicts a fixed spin moment of "
            f"{spin_moment:g}. Give starting moments of one sign (ferromagnetic), or run without symmetry."
        )


def _pack_spinor6(m: jax.Array) -> jax.Array:
    """Real channels ``[Re uu, Re dd, Re ud, Im ud, Im uu, Im dd]`` of a spinor matrix ``(4, n_edges)``."""
    return jnp.stack(
        [jnp.real(m[0]), jnp.real(m[1]), jnp.real(m[2]), jnp.real(m[3]), jnp.imag(m[0]), jnp.imag(m[1])], axis=0
    )


def _unpack_spinor6(x: jax.Array) -> jax.Array:
    """Inverse of ``_pack_spinor6``: complex ``(4, n_edges)`` with real off-diagonal channels."""
    return jnp.stack(
        [x[0] + 1j * x[4], x[1] + 1j * x[5], x[2].astype(jnp.complex128), x[3].astype(jnp.complex128)], axis=0
    )


def build_h0_sparse(two_center: TwoCenterMatrices, nspin: int) -> jax.Array:
    r"""Assemble the geometry-dependent core Hamiltonian :math:`H_0 = T + V^{\text{KB}}`.

    Theory:
        Combines kinetic energy :math:`T_{\mu\nu}` and Kleinman-Bylander nonlocal
        projectors :math:`V^{\text{KB}}_{\mu\nu}` across the spin channels
        (including :math:`V^{\text{KB}}_{\text{SO}}` for ``nspin=8``).

    Algorithm:
        Broadcasts scalar ``T + V_kb`` to diagonal spin channels ``(uu, dd)`` and
        adds complex spin-orbit couplings when ``nspin == 8``.

    Parameters:
        two_center: ``TwoCenterMatrices`` PyTree.
        nspin: Spin mode ``1, 2, 4, 8``.

    Returns:
        Sparse array of shape ``(n_spin_mat, n_edges)`` (float64 for ``nspin<=4``,
        float64 real/imag components packed into 4 channels for ``nspin=8`` when
        ``v_kb_so`` real/imag are used — wait: ``(4, n_edges)`` complex128 if SOC
        imaginary diagonal exists).

    Invariants:
        Preserves Hermiticity across ``transpose_edge_idx``.

    SIESTA Mapping:
        Replaces ``H0`` construction in ``setup_H0.F``.
    """
    h0_scalar = two_center.kinetic + two_center.v_kb
    if nspin == 1:
        return h0_scalar[None, :]
    if nspin == 2:
        return jnp.stack([h0_scalar, h0_scalar], axis=0)
    if nspin == 4 or two_center.v_kb_so is None:
        zeros = jnp.zeros_like(h0_scalar)
        return jnp.stack([h0_scalar, h0_scalar, zeros, zeros], axis=0)

    # nspin == 8: v_kb_so has shape (4, n_edges) complex128 [uu, dd, ud, du]
    # Pack as complex128 (4, n_edges) [H_uu, H_dd, Re(H_ud), Im(H_ud)] where H_uu, H_dd can be complex
    t_c = two_center.kinetic.astype(jnp.complex128)
    vso = two_center.v_kb_so
    return jnp.stack([t_c + vso[0], t_c + vso[1], jnp.real(vso[2]).astype(jnp.complex128), jnp.imag(vso[2]).astype(jnp.complex128)], axis=0)


def _as_restart_matrix(matrix: jax.Array, pattern: SparsePattern, nspin: int, kind: str) -> jax.Array:
    """Check the shape of a warm-start matrix and give it the dtype the SCF loop uses for this spin mode."""
    n_ch = 1 if nspin == 1 else (2 if nspin == 2 else 4)
    arr = jnp.asarray(matrix)
    if arr.shape != (n_ch, pattern.n_edges):
        raise ValueError(
            f"Warm-start {kind} has shape {arr.shape}; nspin={nspin} on this pattern needs {(n_ch, pattern.n_edges)}."
        )
    want_complex = nspin == 8 or (nspin == 4 and kind == "dm")
    if want_complex:
        return arr.astype(jnp.complex128)
    return jnp.real(arr).astype(jnp.float64)


@partial(jax.jit, static_argnames=("mesh_shape", "nspin", "seed_functional", "with_tau_core", "n_edges", "sym"))
def _seed_grids_and_hamiltonian(
    positions: jax.Array,
    cell: jax.Array,
    packed_basis: dict[str, jax.Array],
    na_packed: dict[str, jax.Array],
    h0: jax.Array,
    *,
    mesh_shape: tuple[int, int, int],
    nspin: int,
    seed_functional: str,
    with_tau_core: bool,
    n_edges: int,
    sym: _StaticSymmetry | None,
    sym_arrays: Any = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Neutral-atom grids, core densities and the seed Hamiltonian ``H0 + V[rho_NA]``, in one compiled call.

    Returns ``(h_seed, rho_na, v_na, rho_core, tau_core)``; ``tau_core`` is ``None`` unless ``with_tau_core``.
    """
    sym_proj = bind_symmetry(sym.obj if sym is not None else None, sym_arrays, nspin)
    rho_na, v_na, rho_core = neutral_atom_grid_differentiable(positions, cell, na_packed, mesh_shape)
    tau_core = tau_core_grid_differentiable(positions, cell, na_packed, mesh_shape) if with_tau_core else None
    if sym_proj is not None:
        rho_na = sym_proj.symmetrize_grid(rho_na[None, ...])[0]
        v_na = sym_proj.symmetrize_grid(v_na[None, ...])[0]
        rho_core = sym_proj.symmetrize_grid(rho_core[None, ...])[0]
        if tau_core is not None:
            tau_core = sym_proj.symmetrize_grid(tau_core[None, ...])[0]

    # Seed neutral-atom density for initial V_xc[rho_NA] + V_NA
    if nspin == 1:
        rho_seed = rho_na[None, ...]
    elif nspin == 2:
        rho_seed = jnp.stack([0.5 * rho_na, 0.5 * rho_na], axis=0)
    else:
        rho_seed = jnp.stack([0.5 * rho_na, 0.5 * rho_na, jnp.zeros_like(rho_na), jnp.zeros_like(rho_na)], axis=0)
    _, v_xc_0, _ = LibxcFFIEvaluator(seed_functional).evaluate(rho_seed, cell, nspin, rho_core, compute_stress=False)
    v_eff_0 = v_xc_0.at[0].add(v_na)
    if nspin >= 2:
        v_eff_0 = v_eff_0.at[1].add(v_na)
    h_seed = vmat_differentiable(v_eff_0, positions, cell, packed_basis, n_edges, nspin)
    return h0 + h_seed, rho_na, v_na, rho_core, tau_core


def _zeeman_seed(
    structure: Structure, basis: BasisData, pattern: SparsePattern, overlap: jax.Array, nspin: int
) -> np.ndarray | None:
    """On-site spin splitting ``-b m_I S_mumu`` (rows z, x, y) that seeds a magnetic SCF, or ``None`` without moments."""
    moments = np.asarray(structure.initial_moments, dtype=np.float64)
    if nspin < 2 or np.max(np.abs(moments)) <= 1e-8:
        return None
    orb_atom = np.asarray(basis.orb_atom, dtype=np.int32)
    src = np.asarray(pattern.src_orb)
    dst = np.asarray(pattern.dst_unit_orb)
    sh = np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)]
    is_diag0 = (src == dst) & np.all(sh == 0, axis=1)
    s_vals = np.asarray(overlap)
    b_scale = 0.04  # Ha/mu_B initial Zeeman seed
    out = np.zeros((3, pattern.n_edges), dtype=np.float64)
    diag_edges = np.where(is_diag0)[0]
    m_e = moments[orb_atom[src[diag_edges]]]  # (n_diag, 3): (mx, my, mz) of each diagonal edge's atom
    out[0, diag_edges] = -b_scale * m_e[:, 2] * s_vals[diag_edges]
    out[1, diag_edges] = -b_scale * m_e[:, 0] * s_vals[diag_edges]
    out[2, diag_edges] = -b_scale * m_e[:, 1] * s_vals[diag_edges]
    return out


#: Longest lattice vector (Bohr) above which a run that hits the iteration cap gets the Kerker recipe as a hint.
SLOSHING_HINT_LENGTH_BOHR = 30.0


def _sloshing_hint(config: SCFConfig, longest_bohr: float, kerker_on: bool) -> str | None:
    """Advice for an SCF that did not converge in a long cell without the Kerker preconditioner, or ``None``."""
    if kerker_on or config.mix_target != "Hamiltonian" or config.nspin not in (1, 2):
        return None
    if longest_bohr < SLOSHING_HINT_LENGTH_BOHR:
        return None
    return (
        f"The SCF did not converge in {config.max_scf_iterations} iterations in a cell {longest_bohr * 0.529177:.1f} "
        "Ang long. For a metal or a slab, long-wavelength charge sloshing is a common cause: try the Kerker "
        "preconditioner (JSiesta.Mix.Kerker.q0sq 0.3 Ry; Python kerker_q0sq_ry=0.3), then SCF.Mixer.Method broyden "
        "or a larger SCF.Mixer.History "
        "(see 'The SCF does not converge' in the troubleshooting guide)."
    )


def _bands_to_keep(band_max_occ: jax.Array, n_keep: int) -> int:
    """``n_keep``, or all bands when a band left out has ``|f|`` above ``DROPPED_OCCUPATION_TOL`` somewhere.

    ``band_max_occ`` holds the largest ``|f|`` of each band, so negative (Methfessel-Paxton) occupations count.
    """
    occ = np.asarray(band_max_occ)
    if n_keep < occ.shape[0] and float(np.max(occ[n_keep:])) > DROPPED_OCCUPATION_TOL:
        return int(occ.shape[0])
    return int(n_keep)


class _StaticSymmetry:
    """Static ``jit`` argument for the symmetry engine: equal for engines that compile to the same program.

    A projector with ``compile_key`` (``NativeSymmetryEngine``) compares by that key, so a new geometry with the same
    group order and shapes reuses the compiled functions (its arrays travel in ``sym_arrays``); any other projector
    compares by identity. The compiled function reads only the key's scalars from ``obj``, which may be the engine of
    the first geometry that compiled it.
    """

    __slots__ = ("key", "obj")

    def __init__(self, obj: Any) -> None:
        self.obj = obj
        key_fn = getattr(obj, "compile_key", None)
        self.key: tuple[object, ...] = ("key", key_fn()) if callable(key_fn) else ("id", id(obj))

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StaticSymmetry) and other.key == self.key


# The SCF's compiled functions live at module level and take everything that depends on the geometry as arguments,
# so a new geometry with the same array shapes reuses the compiled code (and the persistent compilation cache can hit).
# Only shapes, spin mode, functional, dispersion choice and the symmetry engine's compile key are static; the engine's
# arrays are passed as the argument ``sym_arrays`` so that they are neither baked into every compiled function nor
# tied to one geometry (D-082 measured six recompilations per geometry while the engine was static by identity).


@partial(jax.jit, static_argnames=("nspin", "real_k", "k_batch"))
def _overlap_transform_compiled(
    s_sparse: jax.Array,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    plan: AssemblyPlan | CellPlan | None,
    nspin: int,
    real_k: bool,
    k_batch: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return GeneralizedEigenSolver().overlap_transform_and_conditioning(
        s_sparse, pattern, kmesh, nspin, k_batch_size=k_batch, assembly_plan=plan, real_k=real_k
    )


def _overlap_transform_and_conditioning(
    s_sparse: jax.Array,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    plan: AssemblyPlan | CellPlan | None,
    nspin: int,
    real_k: bool,
    k_batch: int | None = None,
) -> tuple[jax.Array, OverlapConditioning]:
    """Orthogonalising transform of the run and the conditioning of S(k); warns once when S is near-singular."""
    x, min_s, max_s, n_drop = _overlap_transform_compiled(
        s_sparse, pattern, kmesh, plan, nspin=nspin, real_k=real_k, k_batch=k_batch
    )
    cond = conditioning_from_eigenvalues(min_s, max_s, n_drop, kmesh.kpoints_frac, spinor=nspin in (4, 8))
    message = cond.warning()
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return x, cond


@partial(jax.jit, static_argnames=("nspin", "real_k", "k_batch", "occupation"))
def _states_compiled(
    h_mat: jax.Array,
    temp_val: jax.Array,
    s_transform: jax.Array,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    plan: AssemblyPlan | CellPlan | None,
    n_electrons: jax.Array,
    nspin: int,
    real_k: bool,
    k_batch: int,
    occupation: tuple[str, int] = ("fd", 0),
    spin_moment: jax.Array | None = None,
) -> KSStates:
    """First pass of the solve (eigenstates, Fermi level(s), band energy, entropy); see ``eigen_states``.

    ``occupation`` is static (``(kind, order)``); ``spin_moment`` is traced, so every fixed moment reuses one
    compilation (``None``: no constraint).
    """
    return GeneralizedEigenSolver().eigen_states(
        h_mat, None, pattern, kmesh, n_electrons, temp_val, nspin,
        k_batch_size=k_batch, s_transform=s_transform, assembly_plan=plan, real_k=real_k, occupation=occupation,
        spin_moment=spin_moment,
    )  # fmt: skip


@partial(jax.jit, static_argnames=("nspin", "real_k", "n_keep", "with_edm", "signed"))
def _density_from_states_compiled(
    states: KSStates,
    pattern: SparsePattern,
    kmesh: KPointMesh,
    plan: AssemblyPlan | CellPlan | None,
    nspin: int,
    real_k: bool,
    n_keep: int | None,
    with_edm: bool,
    signed: bool = False,
) -> jax.Array:
    """Second pass of the solve from the first ``n_keep`` bands of ``states``: D, or E with ``with_edm``.

    ``signed`` selects the weighted product for occupations that can be negative (Methfessel-Paxton, order >= 1).
    """
    dm, edm = GeneralizedEigenSolver().density_from_states(
        states, pattern, kmesh, nspin, n_keep=n_keep, with_edm=with_edm, real_k=real_k, with_dm=not with_edm,
        assembly_plan=plan, signed=signed,
    )  # fmt: skip
    out = edm if with_edm else dm
    assert out is not None
    return out


@partial(
    jax.jit,
    static_argnames=("mesh_shape", "nspin", "xc_functional", "use_rvv10", "n_edges", "sym", "slab_axis", "with_potential"),
)
def _grid_hamiltonian_and_energies(
    dm_mat: jax.Array,
    positions: jax.Array,
    cell: jax.Array,
    packed_basis: dict[str, jax.Array],
    rho_na: jax.Array,
    v_na: jax.Array,
    rho_core: jax.Array,
    tau_core: jax.Array | None,
    dvol: jax.Array,
    *,
    mesh_shape: tuple[int, int, int],
    nspin: int,
    xc_functional: str,
    use_rvv10: bool,
    n_edges: int,
    sym: _StaticSymmetry | None,
    sym_arrays: Any = None,
    slab_axis: int | None = None,
    slab_params: jax.Array | None = None,
    with_potential: bool = False,
) -> tuple[jax.Array, ...]:
    """Grid Hamiltonian and grid energies of a density matrix: ``(h_grid, e_h, e_xc, e_disp, e_v_na, Tr[rho V_eff])``.

    With ``slab_axis`` (the slab dipole correction or an external field, ``ElectrostaticSetup.slab_args``) the
    saw-tooth potential joins the Hartree potential and its energy joins ``e_h``; without it nothing is added.
    With ``with_potential`` a seventh entry is the (symmetrised) effective potential ``V_eff`` on the mesh, flattened
    to ``(n_spin_channels, n1 * n2 * n3)``, whose matrix elements are ``h_grid`` (Kerker-preconditioned mixing);
    without it the compiled function is the one of the default mixing.
    """
    grid_ops = GridOps()
    xc_eval = LibxcFFIEvaluator(xc_functional)
    rvv10 = RVV10Dispersion() if use_rvv10 else None
    sym_proj = bind_symmetry(sym.obj if sym is not None else None, sym_arrays, nspin)
    dm_real = jnp.real(dm_mat) if jnp.iscomplexobj(dm_mat) else dm_mat
    rho = rhoofd_differentiable(dm_real, positions, cell, packed_basis, mesh_shape, nspin)
    if sym_proj is not None:
        rho = sym_proj.symmetrize_grid(rho)
    rho_tot = rho[0] if nspin == 1 else (rho[0] + rho[1])
    delta_rho = rho_tot - rho_na
    v_h, e_h, _ = grid_ops.hartree_potential(delta_rho, cell)
    if slab_axis is not None:
        assert slab_params is not None
        e_dip, v_dip, _ = slab_dipole_terms(delta_rho, cell, slab_axis, slab_params)
        v_h = v_h + v_dip
        e_h = e_h + e_dip
    h_tau = None
    if xc_eval.is_mgga:
        tau = tauofd_differentiable(dm_real, positions, cell, packed_basis, mesh_shape, nspin)
        if sym_proj is not None:
            tau = sym_proj.symmetrize_grid(tau)
        e_xc, v_xc, v_tau, _ = xc_eval.evaluate_mgga(
            rho, tau, cell, nspin, rho_core, tau_core_grid=tau_core, compute_stress=False
        )
        if sym_proj is not None:
            v_tau = sym_proj.symmetrize_grid(v_tau)
        h_tau = vmat_tau_differentiable(v_tau, positions, cell, packed_basis, n_edges, nspin)
    else:
        e_xc, v_xc, _ = xc_eval.evaluate(rho, cell, nspin, rho_core, compute_stress=False)
    v_eff = v_xc.at[0].add(v_na + v_h)
    if nspin >= 2:
        v_eff = v_eff.at[1].add(v_na + v_h)
    e_disp = jnp.array(0.0, dtype=jnp.float64)
    if rvv10 is not None:
        e_disp, v_rvv, _ = rvv10.potential_and_energy(rho_tot + rho_core, cell, compute_stress=False)
        v_eff = v_eff.at[0].add(v_rvv)
        if nspin >= 2:
            v_eff = v_eff.at[1].add(v_rvv)
    if sym_proj is not None:
        v_eff = sym_proj.symmetrize_grid(v_eff)
    h_grid = vmat_differentiable(v_eff, positions, cell, packed_basis, n_edges, nspin)
    if h_tau is not None:
        h_grid = h_grid + h_tau
    if sym_proj is not None:
        h_grid = sym_proj.project_matrix(h_grid, nspin)
    # Atomic part sum_IJ int V_NA,I n_J is exact in TwoCenterMatrices.e_na_pair (D-017).
    e_v_na = dvol * jnp.sum((rho_tot - rho_na) * v_na)
    e_v_eff_rho = dvol * (
        jnp.sum(rho[0] * v_eff[0])
        if nspin == 1
        else (
            jnp.sum(rho[0] * v_eff[0] + rho[1] * v_eff[1])
            + (2.0 * jnp.sum(rho[2:4] * v_eff[2:4]) if nspin in (4, 8) else 0.0)
        )
    )
    if with_potential:
        return h_grid, e_h, e_xc, e_disp, e_v_na, e_v_eff_rho, v_eff.reshape((v_eff.shape[0], -1))
    return h_grid, e_h, e_xc, e_disp, e_v_na, e_v_eff_rho


@partial(jax.jit, static_argnames=("mesh_shape", "nspin", "n_edges", "sym"))
def _hamiltonian_from_potential(
    v_flat: jax.Array,
    h0: jax.Array,
    positions: jax.Array,
    cell: jax.Array,
    packed_basis: dict[str, jax.Array],
    *,
    mesh_shape: tuple[int, int, int],
    nspin: int,
    n_edges: int,
    sym: _StaticSymmetry | None,
    sym_arrays: Any = None,
) -> jax.Array:
    """Input Hamiltonian ``H0 + V_mat[v]`` (symmetry-projected) of a mixed mesh potential ``v`` (Kerker mixing)."""
    v = v_flat.reshape((v_flat.shape[0], *mesh_shape))
    h = h0 + vmat_differentiable(v, positions, cell, packed_basis, n_edges, nspin).astype(h0.dtype)
    if sym is not None:
        h = bind_symmetry(sym.obj, sym_arrays, nspin).project_matrix(h, nspin)
    return h


@partial(jax.jit, static_argnames=("mesh_shape",))
def _kerker_filter_compiled(
    cell: jax.Array, q0sq: jax.Array, floor: jax.Array, *, mesh_shape: tuple[int, int, int]
) -> jax.Array:
    """``kerker_filter`` compiled once per mesh shape (the cell and the parameters are arguments)."""
    return kerker_filter(cell, mesh_shape, q0sq, floor)


@partial(jax.jit, static_argnames=("nspin", "sym"))
def _iteration_update(
    h0: jax.Array,
    h_cur: jax.Array,
    h_grid_out: jax.Array,
    dm_out: jax.Array,
    dm_in: jax.Array,
    e_band: jax.Array,
    entropy: jax.Array,
    e_v_na: jax.Array,
    e_h: jax.Array,
    e_xc: jax.Array,
    e_disp: jax.Array,
    e_grid_in: jax.Array,
    e_na_pair: jax.Array,
    *,
    nspin: int,
    sym: _StaticSymmetry | None,
    sym_arrays: Any = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Bookkeeping of one SCF iteration: ``(h_out, free_e_scf, harris_e, d_max, h_max)``.

    ``free_e_scf`` is the in-flight KS free energy ``E_band - Tr[D_out H_grid,in] + E_grid[D_out] + E_NA,pair - TS``;
    ``harris_e`` the Harris-Foulkes free energy ``E_band[H_in] - Tr[D_in H_grid,in] + E_grid[D_in] + E_NA,pair - TS``
    (SIESTA ``compute_energies``; exact when ``H_in = H[D_in]``, i.e. DM mixing, D-023).
    """
    h_out = h0 + h_grid_out.astype(h0.dtype)
    if sym is not None:
        h_out = bind_symmetry(sym.obj if sym is not None else None, sym_arrays, nspin).project_matrix(h_out, nspin)
    h_grid_in = h_cur - h0
    tr_in = _trace_dm_h(dm_out, h_grid_in, nspin)
    free_e_scf = e_band - tr_in + e_v_na + e_h + e_xc + e_disp + e_na_pair + entropy
    harris_e = e_band - _trace_dm_h(dm_in, h_grid_in, nspin) + e_grid_in + e_na_pair + entropy
    d_max = jnp.max(jnp.abs(dm_out - dm_in))
    h_max = jnp.max(jnp.abs(h_out - h_cur))
    return h_out, free_e_scf, harris_e, d_max, h_max


def run_scf(
    structure: Structure,
    basis: BasisData,
    pattern: SparsePattern,
    two_center: TwoCenterMatrices,
    kmesh: KPointMesh,
    config: SCFConfig,
    mesh_shape: tuple[int, int, int] | None = None,
    sym_proj: SymmetryProjector | None = None,
    initial_dm: jax.Array | None = None,
    initial_h: jax.Array | None = None,
    callback: Callable[[dict[str, float]], None] | None = None,
    exact_exchange: ExactExchange | None = None,
    dm_correction: jax.Array | None = None,
    electrostatics: ElectrostaticSetup | None = None,
) -> tuple[SCFState, tuple[int, int, int]]:
    r"""Execute the adaptive static SCF cycle until convergence or iteration cap.

    Theory:
        Solves the self-consistent Kohn-Sham fixed-point equations using
        physics-informed ``scf_params`` conditioning defaults, Tikhonov-Pulay / Pulay
        mixing with decoupled charge/spin preconditioning, native adaptive trust-region
        backoff, and optional symmetry projection on ``D``, ``E``, and :math:`\rho(\mathbf{r})`.

    Algorithm:
        Initializes ``SCFState`` from a neutral-atom + Zeeman seed, iterates
        ``solve -> symmetrize -> grid_potential -> residual -> controller -> mix``,
        and returns the final ``SCFState`` holding unmixed ``dm_out`` and ``edm_out``.

        A mesh with time-reversal pairs folded (``build_monkhorst_pack_mesh(..., time_reversal=True)``) is
        refused for ``nspin`` 4 and 8.

        Occupations follow ``config.occupation_function`` / ``config.mp_order`` (``jax_siesta.scf.occupations``)
        with width ``electronic_temp_ha``; every energy of the loop (in-flight Kohn-Sham, Harris) carries the
        generalised entropy term of that function. With ``config.fixed_spin_moment`` (``nspin`` 2) each channel
        has its own Fermi level (``SCFState.fermi_levels_spin_ha``; ``fermi_level_ha`` is their mean); the
        constraint is checked against the electron count and the orbitals, and refused when the symmetry engine
        has operations with time reversal (they would symmetrise the moment to zero). After the SCF the count of the
        occupations (``KSStates.count_error``) and the moment of the density matrix are checked (warnings).

        The solve has two compiled passes (``GeneralizedEigenSolver.eigen_states`` and ``density_from_states``)
        over chunks of k-points (``choose_k_batch_size``, ``JSIESTA_K_BATCH``). The density matrix uses the lowest
        ``default_n_keep`` bands and falls back to all bands, for the rest of the run, as soon as the first band
        left out has an occupation above ``DROPPED_OCCUPATION_TOL`` at some k-point. The energy-density matrix is
        only consumed after the SCF (forces, stress, restart files), so it is built once, from the states of the
        last iteration (and symmetry-projected), at every exit of the loop.

        Eigensolver. ``choose_eigensolver`` (``config.eigensolver``, ``config.eigenstates``) selects the full
        compiled solve or the partial one of ``jax_siesta.scf.subset_solver``: the overlap factors are built once on
        the host, and each iteration solves for the lowest ``n`` states per k-point and channel with a LAPACK subset
        driver, then occupies them in a compiled step. When the highest computed state could still hold charge
        (``states_cover_occupations``) the count grows (``grown_states``) and the solve is repeated in the same
        iteration; the larger count is kept for the rest of the run and recorded in
        ``SCFState.eigensolver_summary``. The mixer step donates its history buffers (``mixer.step(...,
        donate=True)``), which halves its peak memory.

        Grid-cell sampling. With ``config.grid_cell_sampling`` and ``config.grid_cell_sampling_scf`` the mesh part
        of the Hamiltonian and of the energies of every iteration (density, Hartree, exchange-correlation,
        neutral-atom potential, ``vmat``) is the average over the atoms displaced rigidly by the sampled fractions of
        a mesh cell (``jax_siesta.grid.mesh.grid_cell_displacements``); the two-centre terms do not change under a
        rigid displacement. The SCF then minimises the averaged energy, of which the forces and stress of
        ``StaticObservableEvaluator`` are derivatives. Each displacement costs one more evaluation of the mesh
        terms per iteration and keeps its own neutral-atom grids; the compiled function takes the positions as an
        argument, so it is compiled once. Without ``grid_cell_sampling_scf`` the SCF is the usual one and only
        ``StaticObservableEvaluator`` averages (SIESTA's ``grdsam``). Hybrid and meta-GGA functionals are refused
        (``check_grid_cell_sampling``), and so are the combinations ``SCFConfig`` refuses.

        Warm start. ``initial_dm`` (e.g. from ``jax_siesta.io.read_dm``) replaces the cold-start density matrix;
        it is rescaled to the electron count and symmetry-projected, and the first Hamiltonian is ``H[D]`` as in
        a SIESTA restart. ``initial_h`` (e.g. from ``jax_siesta.io.read_nc_restart``) is used as the first input
        Hamiltonian when ``mix_target == "Hamiltonian"``; without ``initial_dm`` the starting density matrix is
        the one it produces (one extra diagonalisation). Under density-matrix mixing the first Hamiltonian is
        always ``H[D_in]``, so ``initial_h`` only serves to build ``D_in`` when no ``initial_dm`` is given.

    Parameters:
        structure: ``Structure`` PyTree.
        basis: ``BasisData`` PyTree.
        pattern: Static ``SparsePattern`` PyTree.
        two_center: Precomputed ``TwoCenterMatrices``.
        kmesh: ``KPointMesh`` PyTree.
        config: ``SCFConfig`` hyperparameters.
        mesh_shape: Optional explicit 3D mesh shape (defaults to ``choose_mesh_dimensions``).
        sym_proj: Optional ``SymmetryProjector`` (used in Phase 2).
        initial_dm: Optional warm-start density matrix ``(n_spin_mat, n_edges)`` on ``pattern``.
        initial_h: Optional warm-start Hamiltonian ``(n_spin_mat, n_edges)`` in Hartree on ``pattern``.
        callback: Optional function called once per iteration with a dictionary of floats: ``iteration``
            (from 1), ``free_energy_ha``, ``harris_energy_ha``, ``fermi_level_ha``, ``d_max``, ``h_max_ha`` and
            ``energy_change_ha``. It is for progress reports and convergence histories; it cannot change the run.
        exact_exchange: Optional exact-exchange stage for a hybrid functional, built for this geometry and
            pattern. When it is omitted and ``config.xc_functional`` is a hybrid, one is built here
            (``jax_siesta.hfx.build_exact_exchange``). Its matrix is added to the density-dependent Hamiltonian
            and its energy to the exchange-correlation energy of every iteration.
        dm_correction: Optional fixed matrix ``(n_spin_mat, n_edges)`` added to the density matrix of the
            Kohn-Sham states in every iteration, for example the change of the occupations of a correlated
            subspace given by a many-body solver (``jax_siesta.downfold.density_matrix_correction``). The cycle
            then converges the Kohn-Sham potential of the corrected density. The energy-weighted density matrix
            is not corrected, so forces and stress of such a run are not derivatives of its energy.
        electrostatics: Optional ``jax_siesta.grid.electrostatics.ElectrostaticSetup`` of this geometry and mesh
            (slab dipole correction, external field). Built here when ``config.slab_dipole_correction`` or
            ``config.external_field_v_ang`` asks for it and it is not given; pass the same one to
            ``StaticObservableEvaluator.evaluate`` so that both use the same cut plane.

    Returns:
        Tuple ``(final_scf_state, mesh_shape)``.

    Invariants:
        - Never returns ``converged=True`` with ``active_temp_ha != config.electronic_temp_ha``.
        - Enforces iteration >= 2 before convergence.
        - Raises ``ValueError`` when ``structure.pbc`` declares a direction non-periodic and orbitals, projectors
          or neutral-atom potentials reach across it (``check_open_boundaries``).
        - Without the slab correction and field the compiled grid function is the periodic one, unchanged.

    SIESTA Mapping:
        Replaces the main SCF loop in ``siesta_forces.F``.
    """
    n_electrons = basis.total_valence_electrons - config.net_charge
    if n_electrons <= 0.0 or structure.n_atoms == 0:
        raise ValueError("Invalid electron count or empty structure.")
    occupation = occupation_kind(config.occupation_function, config.mp_order)
    signed = signed_occupations(*occupation)
    spin_moment = config.fixed_spin_moment
    if spin_moment is not None:
        _check_fixed_spin_moment(spin_moment, n_electrons, basis.n_orb, config.nspin, sym_proj)
    if config.nspin in (4, 8) and not kmesh.is_ibz and kmesh.used_time_reversal and kmesh.n_k < int(
        np.prod(kmesh.grid_shape)
    ):
        raise ValueError(
            "This k-mesh has k / -k pairs folded (build_monkhorst_pack_mesh(..., time_reversal=True)); that is only "
            f"valid for nspin 1 and 2: with nspin={config.nspin} time reversal also flips the spin. Use the full mesh."
        )
    if config.grid_cell_sampling:
        check_grid_cell_sampling(config.xc_functional, exact_exchange is not None)
    if exact_exchange is None and exact_exchange_spec(config.xc_functional).is_hybrid:
        from jax_siesta.hfx import build_exact_exchange

        exact_exchange = build_exact_exchange(structure, basis, pattern, config, k_grid=kmesh.grid_shape)

    if mesh_shape is None:
        mesh_shape = choose_mesh_dimensions(
            structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion, mesh_subdivisions=config.mesh_subdivisions
        )
    if not all(structure.pbc):
        check_open_boundaries(structure, basis)
    if electrostatics is None and (config.slab_dipole_correction or config.external_field_v_ang is not None):
        mesh3 = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
        electrostatics = electrostatic_setup(structure, basis, mesh3, config)
    slab_axis, slab_params = electrostatics.slab_args() if electrostatics is not None else (None, None)

    rec = recommend_scf_defaults(structure, basis, config)
    # The recommended Tikhonov lambda was computed but never reached the mixer (review M2).
    mix_config = replace(config, tikhonov_reg=rec.tikhonov_reg)
    xc_eval = LibxcFFIEvaluator(config.xc_functional)
    rvv10 = RVV10Dispersion() if config.dispersion.upper() == "RVV10" else None
    mixer = TikhonovPulayMixer()
    kerker_on = config.kerker_q0sq_ry > 0.0
    if kerker_on and (exact_exchange is not None or xc_eval.is_mgga):
        raise ValueError(
            "The Kerker preconditioner (kerker_q0sq_ry > 0) mixes the mesh potential, which is all of the "
            "density-dependent Hamiltonian only for LDA and GGA functionals without exact exchange; it is not available "
            f"with {config.xc_functional!r}."
        )

    # S is fixed during the SCF, so its orthogonalising transform is computed once and passed to every solve. The
    # assembly tables and the real-arithmetic flag come from the concrete pattern, once (see bloch_assembly_plan).
    assembly_plan, real_k = bloch_assembly_plan(pattern, kmesh, config.nspin)
    n_electrons_arr = jnp.asarray(n_electrons, dtype=jnp.float64)
    # The k-points are solved in chunks whose size follows from the shapes and a memory budget (static, so one
    # compilation serves every geometry with the same shapes); see choose_k_batch_size and JSIESTA_K_BATCH.
    n_basis = pattern.n_orb * (2 if config.nspin in (4, 8) else 1)
    k_batch = choose_k_batch_size(kmesh.n_k, pattern.n_edges, n_basis, 2 if config.nspin == 2 else 1)
    # Full spectrum (compiled eigh, any device) or the lowest states only (LAPACK subset driver on the host CPU),
    # see jax_siesta.scf.subset_solver and SCFConfig.eigensolver / eigenstates.
    solver = choose_eigensolver(config.eigensolver, config.eigenstates, n_electrons, config.nspin, n_basis)
    host_factors = None
    s_transform: jax.Array | None = None
    if solver.partial:
        # Cholesky factors of S(k) on the host (canonical transforms where S is near-singular), with the same
        # conditioning record and warning as the compiled transform.
        host_factors = host_overlap_factors(two_center.overlap, pattern, kmesh, config.nspin, assembly_plan, real_k,
                                            k_batch)  # fmt: skip
        cond = conditioning_from_eigenvalues(host_factors.min_s, host_factors.max_s, host_factors.n_drop,
                                             kmesh.kpoints_frac, spinor=config.nspin in (4, 8))  # fmt: skip
        if cond.warning() is not None:
            warnings.warn(str(cond.warning()), RuntimeWarning, stacklevel=2)
    else:
        # Directions of a (near-)singular S are discarded there, with a warning (see OverlapConditioning).
        s_transform, _ = _overlap_transform_and_conditioning(
            two_center.overlap, pattern, kmesh, assembly_plan, config.nspin, real_k, k_batch=k_batch
        )
    # D is built from the lowest n_keep bands (occupied + margin); when the first band left out is occupied above
    # DROPPED_OCCUPATION_TOL at some k-point (high temperature, many states near the Fermi level) all bands are
    # used from then on.
    band_limit = [default_n_keep(n_electrons, config.nspin, n_basis)]
    # Partial solver: states per k-point and channel, raised (never lowered) when the guard finds that a state left
    # out could hold charge; each raise is recorded for the output.
    n_states = [solver.n_states]
    raises: list[str] = []
    k_weights_chunked = _chunked(kmesh.weights, _chunk_count(kmesh.n_k, k_batch)[0], zero_pad=True)
    scf_iteration = [0]

    spin_moment_arr = None if spin_moment is None else jnp.asarray(spin_moment, dtype=jnp.float64)

    def states_partial(h_mat: jax.Array, temp_val: float) -> KSStates:
        assert host_factors is not None
        while True:
            st = host_eigen_states(h_mat, host_factors, pattern, kmesh, n_electrons_arr, temp_val, config.nspin,
                                   assembly_plan, k_batch, n_states[0], occupation, spin_moment_arr,
                                   lapack_driver=solver.lapack_driver)  # fmt: skip
            if n_states[0] >= n_basis:
                return st
            ok, x_min = states_cover_occupations(st, temp_val, occupation, k_weights_chunked)
            if ok:
                return st
            new = grown_states(n_states[0], n_basis)
            where = f"iteration {scf_iteration[0]}" if scf_iteration[0] > 0 else "the first solve"
            raises.append(
                f"raised from {n_states[0]} to {new} states in {where} (the highest computed "
                f"state was {x_min:.1f} smearing widths above the Fermi level, {occupation_tail_x(*occupation):.1f} "
                "needed)"
            )
            n_states[0] = new

    def states_jit(h_mat: jax.Array, temp_val: float, s_x: jax.Array | None) -> KSStates:
        if solver.partial:
            return states_partial(h_mat, temp_val)
        assert s_x is not None
        return _states_compiled(
            h_mat,
            jnp.asarray(temp_val, dtype=jnp.float64),
            s_x,
            pattern,
            kmesh,
            assembly_plan,
            n_electrons_arr,
            nspin=config.nspin,
            real_k=real_k,
            k_batch=k_batch,
            occupation=occupation,
            spin_moment=spin_moment_arr,
        )

    def density_jit(states: KSStates, with_edm: bool) -> jax.Array:
        band_limit[0] = _bands_to_keep(states.band_max_occ, band_limit[0])
        n_keep = band_limit[0] if band_limit[0] < int(states.evals.shape[-1]) else None
        return _density_from_states_compiled(
            states, pattern, kmesh, assembly_plan,
            nspin=config.nspin, real_k=real_k, n_keep=n_keep, with_edm=with_edm, signed=signed,
        )  # fmt: skip

    def solve_dm(h_mat: jax.Array, temp_val: float) -> jax.Array:
        return density_jit(states_jit(h_mat, temp_val, s_transform), False)

    def final_edm(states: KSStates | None, like: jax.Array) -> jax.Array:
        # E is only consumed after the SCF (forces, stress, restart files): built once, from the last states.
        if states is None:
            return jnp.zeros_like(like)
        edm = density_jit(states, True)
        return sym_proj.project_matrix(edm, config.nspin) if sym_proj is not None else edm

    def solver_summary() -> str:
        text = solver.summary(n_states[0])
        return text + ("; " + "; ".join(raises) if raises else "")

    h0 = build_h0_sparse(two_center, config.nspin)
    if exact_exchange is not None and config.nspin in (4, 8):
        # The exchange matrix of the diagonal spin blocks is complex, so the Hamiltonian is too.
        h0 = h0.astype(jnp.complex128)
    n_spin_mat = h0.shape[0]
    n_edges = pattern.n_edges
    packed_basis = _pack_basis_grid_buffers(basis, pattern)
    sym_static = _StaticSymmetry(sym_proj) if sym_proj is not None else None
    sym_arrays = symmetry_jit_arrays(sym_proj, config.nspin)

    # Neutral-atom grids and the cold-start seed H0 + V_xc[rho_NA] + V_NA (the grids are needed by warm starts too).
    na_packed = _pack_na_buffers(structure, basis)

    def _seed(positions: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
        return _seed_grids_and_hamiltonian(  # type: ignore[no-any-return]
            positions,
            structure.cell,
            packed_basis,
            na_packed,
            h0,
            mesh_shape=tuple(int(x) for x in mesh_shape),
            nspin=config.nspin,
            seed_functional="PBE" if xc_eval.is_mgga else config.xc_functional,
            with_tau_core=xc_eval.is_mgga,
            n_edges=n_edges,
            sym=sym_static,
            sym_arrays=sym_arrays,
        )

    h_init, rho_na, v_na, rho_core, tau_core = _seed(structure.positions)
    # Grid-cell sampling inside the SCF (config.grid_cell_sampling_scf): the mesh part of every Hamiltonian and of every
    # energy is the average over the atoms displaced rigidly by the sampled fractions of a mesh cell. Each displacement
    # keeps its own neutral-atom grids; the compiled grid function takes the positions as an argument, so the
    # displacements reuse one compilation. Without sampling the list stays empty and nothing below changes.
    sampled_grids: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]] = []
    if config.grid_cell_sampling and config.grid_cell_sampling_scf:
        shifts = grid_cell_displacements(structure.cell, tuple(int(x) for x in mesh_shape), config.grid_cell_sampling)  # type: ignore[arg-type]
        sampled_grids.append((structure.positions, rho_na, v_na, rho_core, tau_core))
        h_sum = h_init
        for shift in shifts[1:]:
            pos_s = structure.positions + jnp.asarray(shift)
            h_s, rna_s, vna_s, rc_s, tc_s = _seed(pos_s)
            h_sum = h_sum + h_s
            sampled_grids.append((pos_s, rna_s, vna_s, rc_s, tc_s))
        h_init = h_sum / float(len(sampled_grids))
    if initial_h is not None:
        initial_h = _as_restart_matrix(initial_h, pattern, config.nspin, "h")
        if sym_proj is not None:
            initial_h = sym_proj.project_matrix(initial_h, config.nspin)
    if initial_dm is not None:
        # Warm start from a stored density matrix, rescaled to the electron count.
        dm_init = normalize_dm(
            _as_restart_matrix(initial_dm, pattern, config.nspin, "dm"), two_center.overlap, n_electrons, config.nspin
        )
    elif initial_h is not None:
        # Warm start from a stored Hamiltonian alone: the starting density matrix is the one it produces.
        dm_init = solve_dm(initial_h.astype(h0.dtype), config.electronic_temp_ha)
    else:
        # Cold start: diagonalise the seed (+ an on-site Zeeman term for magnetic runs).
        zeeman = _zeeman_seed(structure, basis, pattern, two_center.overlap, config.nspin)
        if zeeman is not None:
            h_init = h_init.at[0].add(jnp.asarray(zeeman[0]))
            h_init = h_init.at[1].add(jnp.asarray(-zeeman[0]))
            if config.nspin in (4, 8):
                h_init = h_init.at[2].add(jnp.asarray(zeeman[1]))
                h_init = h_init.at[3].add(jnp.asarray(-zeeman[2]))
        dm_init = solve_dm(h_init, config.electronic_temp_ha)
    if sym_proj is not None:
        dm_init = sym_proj.project_matrix(dm_init, config.nspin)

    n1, n2, n3 = mesh_shape
    dvol = float(structure.volume) / float(n1 * n2 * n3)
    positions_static = structure.positions
    cell_static = structure.cell

    dvol_arr = jnp.asarray(dvol, dtype=jnp.float64)
    # Slab dipole correction / external field: only passed when on, so the periodic run compiles as before.
    slab_kwargs: dict[str, Any] = {} if slab_axis is None else {"slab_axis": slab_axis, "slab_params": slab_params}

    # Kerker-preconditioned mixing (config.kerker_q0sq_ry > 0) mixes the effective mesh potential: the grid pass then
    # also returns V_eff, kept here; without it the grid function is compiled exactly as for the default mixing.
    mesh3 = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
    last_potential: list[jax.Array | None] = [None]
    kerker_kwargs: dict[str, Any] = {"with_potential": True} if kerker_on else {}

    def _eval_h_grid_and_energy(dm_mat: jax.Array):  # type: ignore[no-untyped-def]
        h_g, e_h_g, e_xc_g, e_disp_g, e_v_na_g, e_veff_g = _eval_grid_only(dm_mat)
        if exact_exchange is not None:
            # Exact exchange of a hybrid: a host kernel outside the compiled step. Its matrix joins the
            # density-dependent part of H and its energy the exchange-correlation energy, so that the Kohn-Sham and
            # Harris bookkeeping of _iteration_update holds unchanged (dE_x/dP = H_x, E_x = Tr[P H_x]/2).
            # For nspin 4 and 8 the exchange matrix of the diagonal spin blocks is complex (K of Im D_uu, Im D_dd).
            h_x_np, e_x = exact_exchange.matrix_and_energy(np.asarray(dm_mat), config.nspin)
            h_x = jnp.asarray(h_x_np)
            if sym_proj is not None:
                h_x = sym_proj.project_matrix(h_x, config.nspin)
            h_g = h_g + h_x
            e_xc_g = e_xc_g + e_x
        return h_g, e_h_g, e_xc_g, e_disp_g, e_v_na_g, e_veff_g

    def _eval_grid_only(dm_mat: jax.Array):  # type: ignore[no-untyped-def]
        if sampled_grids:
            # Grid-cell sampling: average of h_grid and of the grid energies over the displaced atoms (no Kerker,
            # no slab terms: SCFConfig refuses both with the sampling).
            acc: tuple[jax.Array, ...] | None = None
            for pos_s, rna_s, vna_s, rc_s, tc_s in sampled_grids:
                out_s = _grid_hamiltonian_and_energies(
                    dm_mat, pos_s, cell_static, packed_basis, rna_s, vna_s, rc_s, tc_s, dvol_arr,
                    mesh_shape=tuple(int(x) for x in mesh_shape), nspin=config.nspin,
                    xc_functional=config.xc_functional, use_rvv10=rvv10 is not None, n_edges=n_edges,
                    sym=sym_static, sym_arrays=sym_arrays,
                )  # fmt: skip
                acc = out_s if acc is None else tuple(a + b for a, b in zip(acc, out_s, strict=True))
            assert acc is not None
            inv_n = 1.0 / float(len(sampled_grids))
            return tuple(a * inv_n for a in acc)
        out = _grid_hamiltonian_and_energies(
            dm_mat,
            positions_static,
            cell_static,
            packed_basis,
            rho_na,
            v_na,
            rho_core,
            tau_core,
            dvol_arr,
            mesh_shape=tuple(int(x) for x in mesh_shape),
            nspin=config.nspin,
            xc_functional=config.xc_functional,
            use_rvv10=rvv10 is not None,
            n_edges=n_edges,
            sym=sym_static,
            sym_arrays=sym_arrays,
            **slab_kwargs,
            **kerker_kwargs,
        )
        if kerker_on:
            last_potential[0] = out[6]
            return out[:6]
        return out

    h_grid_0, e_h_0, e_xc_0, e_disp_0, e_v_na_0, _ = _eval_h_grid_and_energy(dm_init)
    # Kerker mixing: the first input potential is that of D_in (with initial_h it differs from H_in for the first step).
    v_in = last_potential[0]
    kerker_filt = (
        _kerker_filter_compiled(
            structure.cell,
            jnp.asarray(config.kerker_q0sq_ry, dtype=jnp.float64),
            jnp.asarray(config.kerker_floor, dtype=jnp.float64),
            mesh_shape=mesh3,
        )
        if kerker_on
        else None
    )
    # Grid energy terms at the density D_in that built H_in: they enter the Harris-Foulkes energy (D-023).
    e_grid_in = e_h_0 + e_xc_0 + e_disp_0 + e_v_na_0
    harris_provenance = "exact_dm_mixing" if config.mix_target == "DM" else "siesta_h_mixing"
    h_in = h0 + h_grid_0.astype(h0.dtype)
    if sym_proj is not None:
        h_in = sym_proj.project_matrix(h_in, config.nspin)
    if initial_h is not None and config.mix_target == "Hamiltonian":
        # Warm start from a stored Hamiltonian: it is the first H_in (D_in stays the density paired with it).
        h_in = initial_h.astype(h0.dtype)

    # Note for nspin=8, mixer works on real float64 channels while preserving imag(H_uu, H_dd) from H0_SO.
    # With exact exchange Im(H_uu, H_dd) depends on the density matrix and is mixed as two more real channels.
    mix_h_imag = exact_exchange is not None and config.nspin in (4, 8)
    h_so_imag = jnp.imag(h0[:2]) if (jnp.iscomplexobj(h0) and not mix_h_imag) else None

    n_mix_ch = 6 if (config.nspin in (4, 8) and (config.mix_target == "DM" or mix_h_imag)) else n_spin_mat
    n_mix_len = mesh3[0] * mesh3[1] * mesh3[2] if kerker_on else n_edges
    # The automatic weight damps every wavelength for the longest one; behind the Kerker filter that damping is done
    # by the filter, and a weight given by the user is kept as it is.
    w_base = KERKER_MIX_WEIGHT if (kerker_on and config.mix_weight is None) else rec.w_base
    state = SCFState(
        iteration=0,
        h_sparse=h_in,
        dm_in=dm_init,
        dm_out=dm_init,
        edm_out=jnp.zeros_like(dm_init),
        fermi_level_ha=jnp.array(0.0, dtype=jnp.float64),
        entropy_ha=jnp.array(0.0, dtype=jnp.float64),
        last_scf_free_e_ha=jnp.array(0.0, dtype=jnp.float64),
        w_cur=jnp.asarray(w_base, dtype=jnp.float64),
        w_base=jnp.asarray(w_base, dtype=jnp.float64),
        active_temp_ha=jnp.asarray(config.electronic_temp_ha, dtype=jnp.float64),
        streak_bad=0,
        prev_d_max=jnp.array(1.0, dtype=jnp.float64),
        prev_h_max=jnp.array(1.0, dtype=jnp.float64),
        history_x=jnp.zeros((rec.n_hist, n_mix_ch, n_mix_len), dtype=jnp.float64),
        history_f=jnp.zeros((rec.n_hist, n_mix_ch, n_mix_len), dtype=jnp.float64),
        history_count=0,
        converged=False,
        outcome="running",
        history_d=jnp.zeros((rec.n_hist, n_mix_ch, n_edges), dtype=jnp.float64) if config.mixer_variant == "adiis" else None,
        history_e=jnp.zeros((rec.n_hist,), dtype=jnp.float64) if config.mixer_variant == "adiis" else None,
    )

    prev_free_e = 0.0
    dm_in = dm_init
    h_cur = h_in
    # electrons the output density matrix must hold (a correction matrix may carry charge of its own)
    n_target_dm = n_electrons + (
        electron_count_residual(dm_correction, two_center.overlap, 0.0, config.nspin) if dm_correction is not None else 0.0
    )

    states: KSStates | None = None
    for _ in range(config.max_scf_iterations):
        scf_iteration[0] += 1
        temp_cur = float(state.active_temp_ha)
        states = None  # release the previous iteration's eigenvectors before the next solve
        states = states_jit(h_cur, temp_cur, s_transform)
        dm_out = density_jit(states, False)
        mu_f, e_band, entropy = states.fermi_ha, states.e_band_ha, states.entropy_ha
        if sym_proj is not None:
            dm_out = sym_proj.project_matrix(dm_out, config.nspin)
        if dm_correction is not None:
            # Occupation change of a correlated subspace: it joins the output density, and its one-body energy
            # Tr[dD H_in] joins the band energy so that the in-flight energies keep their meaning.
            dm_out = dm_out + dm_correction.astype(dm_out.dtype)
            e_band = e_band + _trace_dm_h(dm_correction.astype(dm_out.dtype), h_cur, config.nspin)

        h_grid_out, e_h, e_xc, e_disp, e_v_na, e_v_eff_rho = _eval_h_grid_and_energy(dm_out)
        # In-flight KS and Harris-Foulkes free energies. Under Hamiltonian mixing D_in is the previous D_out and H_in
        # the mixed H, as in SIESTA; that Harris value is not variational (harris_provenance records which one it is).
        h_out, free_e_scf, harris_e, d_max_arr, h_max_arr = _iteration_update(
            h0,
            h_cur,
            h_grid_out,
            dm_out,
            dm_in,
            e_band,
            entropy,
            e_v_na,
            e_h,
            e_xc,
            e_disp,
            e_grid_in,
            two_center.e_na_pair,
            nspin=config.nspin,
            sym=sym_static,
            sym_arrays=sym_arrays,
        )
        d_max = float(d_max_arr)
        h_max = float(h_max_arr)
        e_diff = abs(float(free_e_scf) - prev_free_e) if state.iteration > 0 else 1.0
        prev_free_e = float(free_e_scf)

        state, converged, outcome = update_adaptive_state(state, config, d_max, h_max, e_diff)
        state = replace(
            state,
            h_sparse=h_cur,
            dm_in=dm_in,
            dm_out=dm_out,
            fermi_level_ha=mu_f,
            entropy_ha=entropy,
            last_scf_free_e_ha=free_e_scf,
            harris_energy_ha=harris_e,
            harris_provenance=harris_provenance,
            fermi_levels_spin_ha=states.fermi_spin_ha if spin_moment is not None else None,
        )
        if callback is not None:
            callback(
                {
                    "iteration": float(state.iteration),
                    "free_energy_ha": float(free_e_scf),
                    "harris_energy_ha": float(harris_e),
                    "fermi_level_ha": float(mu_f),
                    "d_max": d_max,
                    "h_max_ha": h_max,
                    "energy_change_ha": e_diff,
                }
            )
        if outcome == "numerical_breakdown":
            final = replace(state, edm_out=final_edm(states, state.dm_out), eigensolver_summary=solver_summary())
            return final, mesh_shape
        if converged:
            _check_electron_count(state.dm_out, two_center.overlap, n_target_dm, config.nspin)
            _check_occupation_count(states, n_electrons, occupation)
            _check_spin_moment(state.dm_out, two_center.overlap, spin_moment, dm_correction is not None)
            final = replace(state, edm_out=final_edm(states, state.dm_out), eigensolver_summary=solver_summary())
            return final, mesh_shape

        if config.mix_target == "Hamiltonian" and mix_h_imag:
            adiis_aux = (_pack_spinor6(dm_out), free_e_scf) if config.mixer_variant == "adiis" else None
            x_next6, state = mixer.step(_pack_spinor6(h_cur), _pack_spinor6(h_out), state, mix_config, aux=adiis_aux, donate=True)
            h_next = _unpack_spinor6(x_next6)
            if sym_proj is not None:
                h_next = sym_proj.project_matrix(h_next, config.nspin)
            h_cur = h_next
            dm_in = dm_out
            e_grid_in = e_h + e_xc + e_disp + e_v_na
        elif config.mix_target == "Hamiltonian" and kerker_on:
            # Kerker-preconditioned mixing of the mesh potential; H_in = H0 + V_mat[v_next] (jax_siesta.scf.preconditioner).
            v_out = last_potential[0]
            assert v_in is not None and v_out is not None and kerker_filt is not None
            v_next, state = mixer.step(v_in, v_out, state, mix_config, kerker=(kerker_filt, mesh3), donate=True)
            h_cur = _hamiltonian_from_potential(
                v_next, h0, positions_static, cell_static, packed_basis,
                mesh_shape=mesh3, nspin=config.nspin, n_edges=n_edges, sym=sym_static, sym_arrays=sym_arrays,
            )  # fmt: skip
            v_in = v_next
            dm_in = dm_out
            e_grid_in = e_h + e_xc + e_disp + e_v_na
        elif config.mix_target == "Hamiltonian":
            x_in_real = jnp.real(h_cur)
            x_out_real = jnp.real(h_out)
            adiis_aux = (jnp.real(dm_out), free_e_scf) if config.mixer_variant == "adiis" else None
            x_next_real, state = mixer.step(x_in_real, x_out_real, state, mix_config, aux=adiis_aux, donate=True)
            if h_so_imag is not None:
                h_next = x_next_real.astype(jnp.complex128)
                h_next = h_next.at[:2].add(1j * h_so_imag)
            else:
                h_next = x_next_real
            if sym_proj is not None:
                h_next = sym_proj.project_matrix(h_next, config.nspin)
            h_cur = h_next
            dm_in = dm_out
            e_grid_in = e_h + e_xc + e_disp + e_v_na
        else:
            if config.nspin in (4, 8):
                # Pack [Re(uu), Re(dd), Re(ud), Im(ud), Im(uu), Im(dd)] so complex DM is mixed consistently
                x_next6, state = mixer.step(_pack_spinor6(dm_in), _pack_spinor6(dm_out), state, mix_config, donate=True)
                x_next_dm = _unpack_spinor6(x_next6)
            else:
                x_next_dm, state = mixer.step(jnp.real(dm_in), jnp.real(dm_out), state, mix_config, donate=True)
            if sym_proj is not None:
                x_next_dm = sym_proj.project_matrix(x_next_dm, config.nspin)
            dm_in = x_next_dm.astype(dm_out.dtype)
            h_grid_next, e_h_n, e_xc_n, e_disp_n, e_v_na_n, _ = _eval_h_grid_and_energy(dm_in)
            e_grid_in = e_h_n + e_xc_n + e_disp_n + e_v_na_n
            h_cur = h0 + h_grid_next.astype(h0.dtype)
            if sym_proj is not None:
                h_cur = sym_proj.project_matrix(h_cur, config.nspin)

    _check_electron_count(state.dm_out, two_center.overlap, n_target_dm, config.nspin)
    _check_occupation_count(states, n_electrons, occupation)
    _check_spin_moment(state.dm_out, two_center.overlap, spin_moment, dm_correction is not None)
    hint = _sloshing_hint(config, rec.descriptors.l_eff_bohr if rec.descriptors is not None else 0.0, kerker_on)
    if hint is not None:
        warnings.warn(hint, RuntimeWarning, stacklevel=2)
    edm_final = final_edm(states, state.dm_out)
    return replace(state, edm_out=edm_final, converged=False, outcome="iteration_cap_exhausted",
                   eigensolver_summary=solver_summary()), mesh_shape  # fmt: skip
