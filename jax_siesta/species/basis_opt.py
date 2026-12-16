r"""Basis Enthalpy (Junquera et al.) optimization with bijective constraints.

Theory:
    Finds optimal Numerical Atomic Orbital (NAO) basis parameters by minimizing the
    SIESTA **Basis Enthalpy** functional (Junquera et al., *Phys. Rev. B* **64**, 235111,
    2001):

    .. math::
        H_{\text{basis}}(\mathbf{p}) = E_{\text{KS}}(\mathbf{p})
        + P_{\text{basis}} \sum_{I=1}^{N_{\text{atoms}}}
          \sum_{(n,l,\zeta)\in I} \frac{4\pi}{3} r_c(I,n,l,\zeta)^3,

    over the explicit per-shell parameter set requested for transferable NAO optimization:

    - Explicit outer & inner cutoff radii :math:`r_c^{(z)}` per :math:`\zeta` per shell
      (using direct parabolic splitting rather than implicit ``split_norm`` algorithms)
    - Soft confinement potential depth :math:`V_0` per shell (Hartree)
    - Soft confinement inner radius :math:`r_i` per shell (Bohr)
    - Net atomic ionic charge :math:`q` per species (:math:`\Delta Q` adjusting atomic
      reference occupations during orbital generation)

Algorithm:
    Uses the unconstrained-to-bounded arccos bijection with dynamic ``depends_on`` upper
    bounds and bottom-up cascading lower bounds (ported from ``SiestaOpt``) so every
    optimizer vector decodes to a physically valid, strictly ordered set of radii
    (:math:`r_c^{(1)} > r_c^{(2)} > \dots > r_i \ge 0`). Each objective evaluation
    generates radial PAOs directly in memory via :func:`generate_species_from_psml`,
    executes ``run_scf`` + post-SCF ``DM_out`` evaluation inside ``jax_siesta``, and
    supports ``"nm"``, ``"powell"``, ``"de"``, and two-stage ``"de+nm"`` solvers.

Invariants:
    - Orbital shell volume :math:`V_{\text{basis}}` counts each :math:`(n, l, \zeta)` radial
      shell once per atom (not multiplied by :math:`2l+1`), matching ``basis_enthalpy.f90``.
    - Every decoded parameter point satisfies all ordering and bound invariants by construction
      (zero invalid basis sets).
    - Float64 ``np.clip(|cos(u)|, 0, 1)`` prevents cosine rounding overshoot at multiples of :math:`\pi`.

SIESTA Mapping:
    Combines SIESTA's ``Src/basis_enthalpy.f90`` enthalpy objective and ``SiestaOpt`` /
    ``simplex-0.9.6`` bijective parameter space inside pure JAX-SIESTA.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize

from jax_siesta.core.types import BasisData, HARTREE_TO_EV, SCFConfig, Structure
from jax_siesta.grid.mesh import choose_mesh_dimensions
from jax_siesta.integrals.two_center import TwoCenterEvaluator
from jax_siesta.observables.forces import StaticObservableEvaluator
from jax_siesta.scf.driver import build_monkhorst_pack_mesh, run_scf
from jax_siesta.species.basis_grad import (
    AtomReference,
    ContinuousShell,
    atom_reference,
    basis_enthalpy_and_gradient,
    continuous_species,
)
from jax_siesta.species.pao_generator import (
    ShellBasisSpec,
    SpeciesBasisSpec,
    _parse_psml_for_atom,
    generate_species_from_psml,
)
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.symmetry.engine import NativeSymmetrySetupCache

# 1 GPa in eV / Bohr^3, from SIESTA's own units (Src/libunits/units_codata2018.f90, internal energy unit Ry):
# GPa = 6.79786184348648780e-5 Ry/Bohr^3 and eV = 7.34986443513115789e-2 Ry. Until 2026-11-22 this constant held the Ry
# value (6.798e-5) as if it were eV, so p V was 13.6x too small (D-040).
EV_PER_BOHR3_PER_GPA: float = 6.79786184348648780e-5 / 7.34986443513115789e-2
_L_NAMES = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}


def basis_volume_bohr3(structure: Structure, basis: BasisData) -> float:
    r"""Compute total orbital sphere volume :math:`V_{\text{basis}}` in :math:`\text{Bohr}^3`.

    Theory:
        Evaluates :math:`\sum_{I=1}^{N_{\text{atoms}}} \sum_{s \in \text{shells}(I)} \frac{4\pi}{3} r_c(I, s)^3`.

    Algorithm:
        Iterates unit-cell atoms, looks up each atom's species ``pao_rcut`` shell radii,
        and sums their spherical volumes.

    Parameters:
        structure: Atomic ``Structure``.
        basis: Constructed ``BasisData`` holding ``species[sp].pao_rcut``.

    Returns:
        Total orbital shell volume in :math:`\text{Bohr}^3`.

    Invariants:
        Counts each radial ``(n, l, zeta)`` shell once per atom regardless of :math:`2l+1`.

    SIESTA Mapping:
        Matches ``orb_volumes`` in SIESTA ``Src/basis_enthalpy.f90``.
    """
    vol = 0.0
    for sp_idx in structure.species_indices:
        sp = basis.species[sp_idx]
        for rc in sp.pao_rcut:
            vol += (4.0 / 3.0) * math.pi * (float(rc) ** 3)
    return float(vol)


def basis_enthalpy_ev(
    free_energy_ha: float,
    structure: Structure,
    basis: BasisData,
    pressure_gpa: float = 0.2,
) -> float:
    r"""Evaluate SIESTA Basis Enthalpy :math:`H_{\text{basis}} = E + P V_{\text{basis}}` in eV.

    Theory:
        Adds the geometric confinement penalty :math:`P_{\text{basis}} V_{\text{basis}}`
        to the post-SCF Kohn-Sham free energy :math:`E_{\text{free}}`.

    Algorithm:
        Converts ``free_energy_ha`` to eV and adds ``pressure_gpa * EV_PER_BOHR3_PER_GPA * V``.

    Parameters:
        free_energy_ha: Electronic free energy in Hartree.
        structure: Atomic ``Structure``.
        basis: Basis PyTree.
        pressure_gpa: Confining basis pressure in GPa (default ``0.2 GPa``).

    Returns:
        Basis enthalpy in eV.

    Invariants:
        Monotonically increases with cutoff radii for ``pressure_gpa > 0``.

    SIESTA Mapping:
        Matches ``write_basis_enthalpy`` in SIESTA ``Src/basis_enthalpy.f90``.
    """
    e_ev = float(free_energy_ha) * HARTREE_TO_EV
    vol = basis_volume_bohr3(structure, basis)
    return float(e_ev + float(pressure_gpa) * EV_PER_BOHR3_PER_GPA * vol)


def to_optimizer_u(x: float, lo: float, hi: float) -> float:
    """Map bounded physical value ``x in [lo, hi]`` into unconstrained space via ``arccos``.

    Theory:
        Inverts :math:`x = x_{\\text{lo}} + (x_{\\text{hi}} - x_{\\text{lo}})|\\cos u|`
        so initial physical guesses map smoothly onto unconstrained real vectors.

    Algorithm:
        Clips normalized fraction to ``[0, 1]`` and evaluates ``arccos(frac)``.

    Parameters:
        x: Physical parameter value.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Unconstrained real coordinate ``u in [0, pi/2]``.

    Invariants:
        Raises ``ValueError`` if ``hi < lo - 1e-10``.

    SIESTA Mapping:
        Ports ``map_siesta_2_amoeba`` from ``simplex-0.9.6/Src/mapping.f`` and ``SiestaOpt``.
    """
    if hi < lo - 1e-10:
        raise ValueError(f"Infeasible parameter interval [{lo}, {hi}]")
    hi = max(hi, lo)
    if np.isclose(hi, lo):
        return 0.0
    frac = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return float(np.arccos(frac))


def to_physical_x(u: float, lo: float, hi: float) -> float:
    """Map unconstrained scalar ``u`` back into physical interval ``[lo, hi]``.

    Theory:
        Evaluates the periodic smooth surjection :math:`x = x_{\\text{lo}} + (x_{\\text{hi}}-x_{\\text{lo}})|\\cos u|`.

    Algorithm:
        Clips ``abs(cos(u))`` to ``[0, 1]`` in float64 to prevent rounding overshoot beyond bounds.

    Parameters:
        u: Unconstrained coordinate.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Physical parameter strictly inside ``[lo, hi]``.

    Invariants:
        ``lo <= to_physical_x(u, lo, hi) <= hi`` for all finite ``u``.

    SIESTA Mapping:
        Ports ``map_amoeba_2_siesta`` with float64 safety clip from ``SiestaOpt``.
    """
    if hi < lo - 1e-10:
        raise ValueError(f"Infeasible parameter interval [{lo}, {hi}]")
    hi = max(hi, lo)
    factor = float(np.clip(abs(math.cos(float(u))), 0.0, 1.0))
    return float(lo + (hi - lo) * factor)


@dataclass(frozen=True)
class BasisParamSpec:
    """Specification of a single bounded optimization coordinate in a basis parameter vector.

    Theory:
        Represents one physical basis parameter (:math:`r_c`, :math:`V_0`, :math:`r_i`, or :math:`q`)
        whose upper bound is either static or dynamically dependent on an outer radius.

    Algorithm:
        Ordered so any spec with ``depends_on`` appears strictly after its parent key in
        :class:`MappedBasisSpace`.

    Invariants:
        - Either ``hi`` is a float or ``depends_on`` names an earlier parameter.

    SIESTA Mapping:
        Matches ``ParamSpec`` in ``SiestaOpt/src/siesta_opt/mapped_params.py``.
    """

    name: str
    lo: float
    hi: float | None
    initial: float
    depends_on: str | None = None
    gap: float = 0.0


def _static_upper_bound(spec: BasisParamSpec) -> float:
    """Return the fixed upper bound of an independent parameter.

    Parameters:
        spec: Parameter specification without ``depends_on``.

    Returns:
        ``spec.hi`` as a float.

    Raises:
        ValueError: If an independent parameter has no upper bound.

    Invariants:
        Only parameters with ``depends_on`` may leave ``hi`` unset; their bound is derived from the
        parent value minus ``gap``.
    """
    if spec.hi is None:
        raise ValueError(f"Parameter {spec.name!r} has no 'depends_on' and therefore needs an explicit 'hi'.")
    return float(spec.hi)


@dataclass(frozen=True)
class ShellOptConfig:
    """User configuration for one shell's basis optimization parameters.

    Theory:
        Defines orbital quantum numbers ``(n, l)``, explicit zeta count ``n_zeta``,
        initial outer radius guess ``rc_guess`` (or explicit ``rc_initials``), and initial
        soft-confinement values ``(v0_ha, ri_bohr)``.

    Algorithm:
        Consumed by :meth:`MappedBasisSpace.from_species_configs` to generate cascading
        ``rc_z1 > rc_z2 > ... > ri`` bounds.

    Invariants:
        - ``n_zeta >= 1``.
        - ``is_polarization=True`` sets ``polarization_mode`` (``"perturbative"`` or ``"eigenstate"``).
        - A perturbative polarisation shell has no parameters: it takes the cut-off of the parent's first zeta and
          the parent's soft and charge confinement (SIESTA convention); ``rc_guess``, ``v0_initial_ha``,
          ``ri_initial_bohr`` and the ``q_*`` fields are ignored for it.
        - The charge confinement ``(q_charge, q_yukawa, q_width)`` (``Q`` of ``PAO.Basis``; charge in e, screening
          in 1/Bohr, width in Bohr) is fixed: it is not an optimisation parameter (D-092).

    SIESTA Mapping:
        Generalizes shell entries in ``PAO.Basis`` for automated basis optimization.
    """

    n: int
    l: int  # noqa: E741
    n_zeta: int = 2
    rc_guess: float = 6.0
    rc_initials: tuple[float, ...] | None = None
    v0_initial_ha: float = 20.0
    ri_initial_bohr: float = 3.0
    is_polarization: bool = False
    polarization_mode: Literal["perturbative", "eigenstate"] = "eigenstate"
    parent_l: int | None = None
    optimize_soft_confinement: bool = True
    q_charge: float = 0.0
    q_yukawa: float = 0.0
    q_width: float = 0.01


class MappedBasisSpace:
    r"""Bijective parameter mapping over explicit per-zeta ``rc``, ``V0``, ``ri``, and ``q``.

    Theory:
        Maps unconstrained real vectors :math:`\mathbf{u} \in \mathbb{R}^d` bijectively onto
        valid species basis parameters guaranteeing strict ordering:

        .. math::
            r_c^{(1)} > r_c^{(2)} + \Delta r_c, \quad \dots, \quad r_c^{(N_\zeta)} > r_i + \Delta r_i.

    Algorithm:
        Constructs bottom-up cascading lower bounds ``chain_lo`` per shell so multi-zeta
        intervals are never degenerate, decodes active coordinates sequentially, and converts
        results directly into :class:`SpeciesBasisSpec` objects.

    Invariants:
        - Every decoded parameter set is feasible by construction (0% invalid rate).
        - Frozen parameters are excluded from unconstrained vector dimension ``ndim``.

    SIESTA Mapping:
        Ports ``MappedParameterSpace`` from ``SiestaOpt/mapped_params.py`` tailored to
        in-memory ``jsiesta`` ``SpeciesBasisSpec`` objects.
    """

    def __init__(
        self,
        specs: list[BasisParamSpec],
        species_shells: dict[str, tuple[ShellOptConfig, ...]],
        xc: str = "PBE",
        frozen: dict[str, float] | None = None,
        log_grid_step: float = 0.001,
    ) -> None:
        self.specs = list(specs)
        self.species_shells = species_shells
        self.xc = xc
        self.log_grid_step = float(log_grid_step)
        self._intrinsic_frozen: dict[str, float] = {
            sp.name: float(sp.lo) for sp in self.specs if sp.hi is not None and np.isclose(sp.hi, sp.lo)
        }
        self._frozen: dict[str, float] = dict(self._intrinsic_frozen)
        if frozen:
            self._frozen.update({k: float(v) for k, v in frozen.items()})
        self._active_specs = [sp for sp in self.specs if sp.name not in self._frozen]

    @property
    def ndim(self) -> int:
        """Number of active unconstrained optimization dimensions."""
        return len(self._active_specs)

    @property
    def active_names(self) -> list[str]:
        """Ordered list of active parameter names."""
        return [sp.name for sp in self._active_specs]

    @classmethod
    def from_species_configs(
        cls,
        species_shells: dict[str, tuple[ShellOptConfig, ...]],
        *,
        xc: str = "PBE",
        optimize_rc: bool = True,
        optimize_v0: bool = True,
        optimize_ri: bool = True,
        optimize_q: bool = True,
        rc_lo_mult: float = 0.6,
        rc_hi_mult: float = 1.6,
        rc_abs_max: float = 9.5,
        rc_gap: float = 0.35,
        ri_lo: float = 0.5,
        ri_gap: float = 0.3,
        rc_inner_lo: float = 1.5,
        v0_bounds_ha: tuple[float, float] = (0.5, 60.0),
        q_bounds: tuple[float, float] = (-0.75, 1.5),
        q_initial: dict[str, float] | None = None,
    ) -> MappedBasisSpace:
        """Build a bijective parameter space for one or more species automatically.

        Theory:
            Precomputes bottom-up feasible lower bounds so multi-:math:`\\zeta` radii and
            soft-confinement inner radii always form non-empty valid intervals.

        Algorithm:
            Adds species net charge ``{sp}_q`` followed by each shell's ``rc_z1``, ``v0_ha``,
            ``rc_z2..rc_zN``, and ``ri`` in topological dependency order, freezing any groups
            disabled by flags.

        Parameters:
            species_shells: Mapping ``symbol -> tuple[ShellOptConfig, ...]``.
            xc: XC functional identifier used when generating PAOs.
            optimize_rc: Whether cutoff radii ``rc_z*`` are active.
            optimize_v0: Whether soft confinement depth ``v0_ha`` is active.
            optimize_ri: Whether soft confinement inner radius ``ri`` is active.
            optimize_q: Whether species ionic charge ``q`` is active.
            rc_lo_mult: Lower-bound multiplier on initial ``rc_guess`` for ``rc_z1``.
            rc_hi_mult: Upper-bound multiplier on initial ``rc_guess`` for ``rc_z1``.
            rc_abs_max: Global maximum orbital cutoff radius (Bohr).
            rc_gap: Minimum separation ``rc_z{k} - rc_z{k+1}`` (Bohr).
            ri_lo: Minimum soft confinement inner radius ``ri`` (Bohr).
            ri_gap: Minimum gap ``rc_innermost - ri`` (Bohr).
            rc_inner_lo: Absolute minimum cutoff for innermost zeta (Bohr).
            v0_bounds_ha: ``(lo, hi)`` bounds on soft confinement potential ``V0`` (Ha).
            q_bounds: ``(lo, hi)`` bounds on ionic net charge ``q``.
            q_initial: Optional initial ionic charge map per species.

        Returns:
            Configured :class:`MappedBasisSpace`.

        Invariants:
            Always yields non-degenerate intervals whenever ``rc_abs_max`` fits all gaps.

        SIESTA Mapping:
            Ports ``MappedParameterSpace.from_shell_structure`` from ``SiestaOpt``.
        """
        specs: list[BasisParamSpec] = []
        frozen: dict[str, float] = {}
        q_init_map = q_initial or {}

        for sp_lbl in sorted(species_shells.keys()):
            q_val = float(q_init_map.get(sp_lbl, 0.0))
            q_name = f"{sp_lbl}_q"
            specs.append(
                BasisParamSpec(
                    name=q_name,
                    lo=float(q_bounds[0]),
                    hi=float(q_bounds[1]),
                    initial=float(np.clip(q_val, q_bounds[0], q_bounds[1])),
                )
            )
            if not optimize_q:
                frozen[q_name] = float(np.clip(q_val, q_bounds[0], q_bounds[1]))

            for sh in species_shells[sp_lbl]:
                if sh.is_polarization and sh.polarization_mode == "perturbative":
                    # SIESTA convention: cut-off and confinement are the parent shell's, so no parameters of its own
                    continue
                ll = _L_NAMES.get(sh.l, str(sh.l))
                prefix = f"{sp_lbl}_{sh.n}{ll}"
                use_sc = sh.optimize_soft_confinement

                rc_inner_lo_eff = max(rc_inner_lo, ri_lo + ri_gap + 0.1) if use_sc else rc_inner_lo
                chain_lo: list[float] = [0.0] * (sh.n_zeta + 1)
                chain_lo[sh.n_zeta] = rc_inner_lo_eff
                for z in range(sh.n_zeta - 1, 1, -1):
                    chain_lo[z] = chain_lo[z + 1] + rc_gap
                min_rc1 = (chain_lo[2] + rc_gap + 0.05) if sh.n_zeta >= 2 else (rc_inner_lo_eff + 0.05)

                rc1_guess = sh.rc_initials[0] if (sh.rc_initials and len(sh.rc_initials) > 0) else sh.rc_guess
                rc1_lo = max(min_rc1, rc_lo_mult * rc1_guess)
                rc1_hi = min(rc_abs_max, max(rc_hi_mult * rc1_guess, rc1_lo + 0.5))
                if rc1_hi < rc1_lo:
                    raise ValueError(f"{prefix}: infeasible rc_z1 bounds [{rc1_lo}, {rc1_hi}]")
                rc1_init = float(np.clip(rc1_guess, rc1_lo, rc1_hi))
                rc1_name = f"{prefix}_rc_z1"
                specs.append(BasisParamSpec(name=rc1_name, lo=rc1_lo, hi=rc1_hi, initial=rc1_init))
                if not optimize_rc:
                    frozen[rc1_name] = rc1_init

                v0_name = f"{prefix}_v0_ha"
                if use_sc:
                    v0_init = float(np.clip(sh.v0_initial_ha, v0_bounds_ha[0], v0_bounds_ha[1]))
                    specs.append(
                        BasisParamSpec(
                            name=v0_name,
                            lo=float(v0_bounds_ha[0]),
                            hi=float(v0_bounds_ha[1]),
                            initial=v0_init,
                        )
                    )
                    if not optimize_v0:
                        frozen[v0_name] = v0_init

                prev_name = rc1_name
                prev_init = rc1_init
                for z in range(2, sh.n_zeta + 1):
                    z_name = f"{prefix}_rc_z{z}"
                    lo_z = chain_lo[z]
                    raw_z = (
                        sh.rc_initials[z - 1]
                        if (sh.rc_initials and len(sh.rc_initials) >= z)
                        else 0.75 * prev_init
                    )
                    z_init = float(min(max(lo_z, raw_z), prev_init - rc_gap))
                    specs.append(
                        BasisParamSpec(
                            name=z_name,
                            lo=lo_z,
                            hi=None,
                            initial=z_init,
                            depends_on=prev_name,
                            gap=rc_gap,
                        )
                    )
                    if not optimize_rc:
                        frozen[z_name] = z_init
                    prev_name = z_name
                    prev_init = z_init

                if use_sc:
                    ri_name = f"{prefix}_ri"
                    ri_init = float(min(max(ri_lo, sh.ri_initial_bohr), prev_init - ri_gap))
                    specs.append(
                        BasisParamSpec(
                            name=ri_name,
                            lo=ri_lo,
                            hi=None,
                            initial=ri_init,
                            depends_on=prev_name,
                            gap=ri_gap,
                        )
                    )
                    if not optimize_ri:
                        frozen[ri_name] = ri_init

        return cls(specs=specs, species_shells=species_shells, xc=xc, frozen=frozen)

    def initial_u(self) -> np.ndarray:
        """Encode initial physical parameter guesses into unconstrained vector ``u0``.

        Theory:
            Applies the inverse arccos mapping to all active initial parameter values.

        Algorithm:
            Builds ``{name: spec.initial}`` and delegates to :meth:`encode`.

        Returns:
            Initial unconstrained vector ``u0`` of length ``ndim``.

        Invariants:
            ``decode(initial_u())`` reproduces active initial values to machine precision.

        SIESTA Mapping:
            Initializes unconstrained optimizer vectors from baseline guesses.
        """
        return self.encode({sp.name: sp.initial for sp in self.specs})

    def encode(self, params: dict[str, float]) -> np.ndarray:
        """Encode a physical parameter dictionary into active unconstrained coordinates ``u``.

        Theory:
            Inverts the arccos surjection sequentially following topological dependency order
            so dynamic upper bounds resolve consistently.

        Algorithm:
            Clips each parameter into ``[lo, resolved_hi]`` and applies ``to_optimizer_u``.

        Parameters:
            params: Physical parameter mapping containing all active species/shell keys.

        Returns:
            Unconstrained parameter vector ``u`` of shape ``(ndim,)``.

        Invariants:
            Frozen parameters are omitted from the returned vector ``u``.

        SIESTA Mapping:
            Ports ``MappedParameterSpace.encode`` from ``SiestaOpt``.
        """
        resolved: dict[str, float] = {}
        u_vals: list[float] = []
        for sp in self.specs:
            hi = (resolved[sp.depends_on] - sp.gap) if sp.depends_on is not None else _static_upper_bound(sp)
            val = float(self._frozen.get(sp.name, params[sp.name]))
            val = float(np.clip(val, sp.lo, max(hi, sp.lo)))
            resolved[sp.name] = val
            if sp.name not in self._frozen:
                u_vals.append(to_optimizer_u(val, sp.lo, hi))
        return np.asarray(u_vals, dtype=np.float64)

    def decode(self, u: np.ndarray) -> dict[str, float]:
        """Decode unconstrained vector ``u`` into a physically valid parameter dictionary.

        Theory:
            Evaluates dynamic cascading intervals sequentially via ``to_physical_x``.

        Algorithm:
            Resolves outer cutoffs first so inner cutoffs and ``ri`` receive valid
            dynamic upper bounds ``resolved[depends_on] - gap``.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            Full physical parameter dictionary including frozen parameters.

        Invariants:
            Every returned parameter satisfies strict ordering and bound constraints.

        SIESTA Mapping:
            Ports ``MappedParameterSpace.decode`` from ``SiestaOpt``.
        """
        resolved: dict[str, float] = {}
        u_idx = 0
        for sp in self.specs:
            hi = (resolved[sp.depends_on] - sp.gap) if sp.depends_on is not None else _static_upper_bound(sp)
            if sp.name in self._frozen:
                val = float(np.clip(self._frozen[sp.name], sp.lo, max(hi, sp.lo)))
            else:
                val = to_physical_x(float(u[u_idx]), sp.lo, hi)
                u_idx += 1
            resolved[sp.name] = val
        return resolved

    def encode_smooth(self, params: dict[str, float]) -> np.ndarray:
        r"""Encode physical parameters for the differentiable mapping of :meth:`decode_smooth`.

        Theory:
            Inverts :math:`x = x_{\text{lo}} + (x_{\text{hi}} - x_{\text{lo}}) \sin^2 u`.

        Algorithm:
            As :meth:`encode`, with the fraction of the interval kept within ``[1e-3, 1 - 1e-3]``, because
            the derivative of the mapping vanishes at the bounds and a start exactly on a bound could not move.

        Parameters:
            params: Physical parameter mapping containing all active keys.

        Returns:
            Unconstrained vector ``u`` of shape ``(ndim,)``.

        Invariants:
            ``decode_smooth(encode_smooth(p))[0]`` reproduces ``p`` away from the bounds.

        SIESTA Mapping:
            No counterpart; the gradient-based route needs a mapping without the kink of ``|cos u|``.
        """
        resolved: dict[str, float] = {}
        u_vals: list[float] = []
        for sp in self.specs:
            hi = (resolved[sp.depends_on] - sp.gap) if sp.depends_on is not None else _static_upper_bound(sp)
            hi = max(hi, sp.lo)
            val = float(np.clip(float(self._frozen.get(sp.name, params[sp.name])), sp.lo, hi))
            if sp.name not in self._frozen:
                frac = float(np.clip((val - sp.lo) / (hi - sp.lo), 1e-3, 1.0 - 1e-3)) if hi > sp.lo else 0.5
                val = sp.lo + (hi - sp.lo) * frac
                u_vals.append(float(np.arcsin(np.sqrt(frac))))
            resolved[sp.name] = val
        return np.asarray(u_vals, dtype=np.float64)

    def decode_smooth(self, u: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        r"""Decode ``u`` with a smooth mapping and return the parameters and their derivatives in ``u``.

        Theory:
            :math:`x = x_{\text{lo}} + (x_{\text{hi}} - x_{\text{lo}}) \sin^2 u` is smooth in :math:`u`
            and stationary at both bounds, so a minimum on a bound is a stationary point of the mapped
            function. A dynamic upper bound :math:`x_{\text{hi}} = x_{\text{parent}} - \text{gap}` adds
            :math:`\sin^2 u \, \partial x_{\text{parent}}/\partial \mathbf u` to the derivative.

        Algorithm:
            One pass over the parameters in dependency order, accumulating the Jacobian rows.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            ``(params, jacobian)`` with ``jacobian[name]`` of shape ``(ndim,)``; zero rows for frozen parameters.

        Invariants:
            Every parameter satisfies its bounds and the ordering of the radii.

        SIESTA Mapping:
            No counterpart.
        """
        resolved: dict[str, float] = {}
        jac: dict[str, np.ndarray] = {}
        u_idx = 0
        for sp in self.specs:
            row: np.ndarray = np.zeros(self.ndim, dtype=np.float64)
            if sp.depends_on is not None:
                hi, d_hi = resolved[sp.depends_on] - sp.gap, jac[sp.depends_on]
            else:
                hi, d_hi = _static_upper_bound(sp), row
            if hi <= sp.lo:
                hi, d_hi = sp.lo, np.zeros(self.ndim, dtype=np.float64)
            if sp.name in self._frozen:
                val = float(np.clip(self._frozen[sp.name], sp.lo, hi))
            else:
                s2 = math.sin(float(u[u_idx])) ** 2
                val = sp.lo + (hi - sp.lo) * s2
                row = s2 * d_hi
                row[u_idx] += (hi - sp.lo) * math.sin(2.0 * float(u[u_idx]))
                u_idx += 1
            resolved[sp.name] = val
            jac[sp.name] = row
        return resolved, jac

    def decode_to_species_specs(self, u: np.ndarray) -> tuple[dict[str, float], dict[str, SpeciesBasisSpec]]:
        """Decode ``u`` into ``(params_dict, {symbol: SpeciesBasisSpec})`` for PAO generation.

        Theory:
            Translates flat mapped ``(rc_z*, v0_ha, ri, q)`` parameters into structured
            :class:`ShellBasisSpec` and :class:`SpeciesBasisSpec` objects.

        Algorithm:
            Calls :meth:`decode` and groups shell radii ``rc_z1..rc_zN``, confinement
            parameters ``(v0_ha, ri)``, and species charge ``q`` per species.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            Tuple ``(params_dict, species_specs_dict)``.

        Invariants:
            All ``rc_list`` sequences are strictly decreasing and larger than ``ri_bohr``.

        SIESTA Mapping:
            Replaces ``generate_pao_basis_block`` for direct in-memory PAO construction.
        """
        params = self.decode(u)
        return params, self.species_specs_from_params(params)

    def species_specs_from_params(self, params: dict[str, float]) -> dict[str, SpeciesBasisSpec]:
        """Structured :class:`SpeciesBasisSpec` per species for a full parameter dictionary.

        Theory:
            The same grouping as :meth:`decode_to_species_specs`, for parameters decoded by either mapping.

        Algorithm:
            Groups the radii, the confinement parameters and the charge of each species.

        Parameters:
            params: Full physical parameter dictionary.

        Returns:
            Mapping from species label to :class:`SpeciesBasisSpec`.

        Invariants:
            All ``rc_list`` sequences are those of ``params``.

        SIESTA Mapping:
            The content of one ``%block PAO.Basis``.
        """
        out: dict[str, SpeciesBasisSpec] = {}
        for sp_lbl, sh_tuple in self.species_shells.items():
            shells_out: list[ShellBasisSpec] = []
            for sh in sh_tuple:
                if sh.is_polarization and sh.polarization_mode == "perturbative":
                    # takes the parent's first-zeta cut-off and confinement in the generator (SIESTA "P")
                    shells_out.append(
                        ShellBasisSpec(
                            n=sh.n,
                            l=sh.l,
                            n_zeta=sh.n_zeta,
                            is_polarization=True,
                            polarization_mode="perturbative",
                            parent_l=sh.parent_l,
                        )
                    )
                    continue
                ll = _L_NAMES.get(sh.l, str(sh.l))
                prefix = f"{sp_lbl}_{sh.n}{ll}"
                rcs = tuple(float(params[f"{prefix}_rc_z{z}"]) for z in range(1, sh.n_zeta + 1))
                v0 = float(params.get(f"{prefix}_v0_ha", 0.0))
                ri = float(params.get(f"{prefix}_ri", 0.0))
                shells_out.append(
                    ShellBasisSpec(
                        n=sh.n,
                        l=sh.l,
                        n_zeta=sh.n_zeta,
                        rc_list=rcs,
                        v0_ha=v0,
                        ri_bohr=ri,
                        is_polarization=sh.is_polarization,
                        polarization_mode=sh.polarization_mode,
                        parent_l=sh.parent_l,
                        q_charge=sh.q_charge,
                        q_yukawa=sh.q_yukawa,
                        q_width=sh.q_width,
                    )
                )
            out[sp_lbl] = SpeciesBasisSpec(
                symbol=sp_lbl,
                shells=tuple(shells_out),
                ionic_charge=float(params[f"{sp_lbl}_q"]),
                xc=self.xc,
                log_grid_step=self.log_grid_step,
            )
        return out


def _effective_rc_params(sp_lbl: str, diag: dict) -> dict[str, float]:
    """Map generator diagnostics to ``{"<sp>_<n><l>_rc_z<k>": rc_used}`` (radii after grid snapping)."""
    letters = "spdfg"
    out: dict[str, float] = {}
    for sh in diag.get("shells", []):
        name = f"{sp_lbl}_{sh['n']}{letters[int(sh['l'])]}_rc_z{sh['zeta']}"
        out[name] = float(sh["rc_bohr"])
    return out


@dataclass(frozen=True)
class BasisTrainingStructure:
    """One geometry target included in a Basis Enthalpy objective.

    Theory:
        Allows optimizing NAO bases simultaneously over one or multiple crystal/molecular
        environments (e.g., compressed + equilibrium + strained lattices) weighted by ``weight``.

    Algorithm:
        Bundles a ``Structure``, k-grid, k-shifts, and relative weight.

    Invariants:
        - ``weight > 0``.

    SIESTA Mapping:
        Supports multi-geometry basis optimization generalizing single-structure simplex runs.
    """

    structure: Structure
    k_grid: tuple[int, int, int] = (2, 2, 2)
    k_shifts: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0


@dataclass
class BasisOptimizationResult:
    """Result container from :func:`optimize_basis_enthalpy`.

    Theory:
        Summarizes optimal unconstrained coordinates, decoded physical parameters, generated
        :class:`SpeciesBasisSpec` / ``SpeciesData`` / ``BasisData``, final Basis Enthalpy,
        electronic free energy, orbital volume, and full evaluation trace.

    Algorithm:
        Returned by :func:`optimize_basis_enthalpy` with reproducible PAO metadata.

    Invariants:
        - ``best_enthalpy_ev`` equals ``best_energy_ev + pressure_gpa * EV_PER_BOHR3_PER_GPA * best_volume_bohr3`` (for unit-weight single structure).

    SIESTA Mapping:
        Python equivalent of ``OptimizationResult`` in ``SiestaOpt`` plus live PyTrees.
    """

    best_u: np.ndarray
    best_params: dict[str, float]
    #: Parameters as actually used by the PAO generator (cut-off radii snapped to its radial grid). The
    #: requested ``best_params`` can differ by up to one grid step (review H4).
    best_effective_params: dict[str, float]
    best_species_specs: dict[str, SpeciesBasisSpec]
    best_species_data: dict[str, Any]
    best_basis: BasisData
    best_enthalpy_ev: float
    best_energy_ev: float
    best_volume_bohr3: float
    pressure_gpa: float
    n_evaluations: int
    history: list[dict[str, Any]] = field(default_factory=list)
    success: bool = True
    message: str = "ok"


class BasisEnthalpyObjective:
    r"""Callable Basis Enthalpy evaluator over explicit ``(rc, V0, ri, q)`` basis vectors.

    Theory:
        Maps candidate unconstrained vector :math:`\mathbf{u}` -> radial PAO generation
        -> static ``jax_siesta`` SCF -> weighted sum of :math:`H_{\text{basis}}(\mathbf{p})`.

    Algorithm:
        Pre-parses geometry/PSML metadata once, evaluates each candidate strictly in memory
        (zero external subprocesses or temporary `.ion` files), tracks the best evaluation,
        and records convergence history. With symmetry, the set-up of each target is kept in a
        :class:`~jax_siesta.symmetry.engine.NativeSymmetrySetupCache` and reused while the orbital
        layout and the neighbour set do not change.

    Invariants:
        - Strictly valid orbital parameters on every evaluation via :class:`MappedBasisSpace`.

    SIESTA Mapping:
        In-memory differentiable-DFT replacement for ``SiestaOpt/objective.py``.
    """

    def __init__(
        self,
        space: MappedBasisSpace,
        psml_paths: dict[str, str | Path],
        targets: list[BasisTrainingStructure],
        scf_config: SCFConfig,
        pressure_gpa: float = 0.2,
    ) -> None:
        self.space = space
        self.psml_paths = {k: str(v) for k, v in psml_paths.items()}
        self.targets = list(targets)
        self.scf_config = scf_config
        self.pressure_gpa = float(pressure_gpa)
        self._loader = PSMLBasisLoader()
        self._tc_eval = TwoCenterEvaluator()
        self._obs_eval = StaticObservableEvaluator()

        self.n_evaluations: int = 0
        self.best_enthalpy_ev: float = float("inf")
        self.best_energy_ev: float = float("inf")
        self.best_volume_bohr3: float = 0.0
        self.best_u: np.ndarray | None = None
        self.best_params: dict[str, float] | None = None
        self.best_effective_params: dict[str, float] | None = None
        self.best_specs: dict[str, SpeciesBasisSpec] | None = None
        self.history: list[dict[str, Any]] = []
        # symmetry set-up per target, reused while the orbital layout and the neighbour set do not change
        self._sym_caches: dict[int, NativeSymmetrySetupCache] = {}

    def _symmetry_cache(self, i_tgt: int) -> NativeSymmetrySetupCache:
        """The symmetry set-up cache of target ``i_tgt`` (created on first use)."""
        cache = self._sym_caches.get(i_tgt)
        if cache is None:
            tgt = self.targets[i_tgt]
            cache = NativeSymmetrySetupCache(
                tgt.structure, tgt.k_grid, self.scf_config, k_shifts=tgt.k_shifts
            )
            self._sym_caches[i_tgt] = cache
        return cache

    def evaluate_details(
        self, u: np.ndarray
    ) -> tuple[float, float, float, dict[str, float], dict[str, SpeciesBasisSpec]]:
        """Evaluate ``(enthalpy_ev, energy_ev, volume_bohr3, params, species_specs)`` at ``u``.

        Theory:
            Solves static Kohn-Sham DFT for each training geometry using PAOs generated
            in memory from ``decode_to_species_specs(u)`` and returns the pressure-weighted
            Basis Enthalpy average.

        Algorithm:
            Decodes ``u``, builds ``SpeciesData`` per species, constructs ``BasisData``
            and symmetry/neighbor patterns per target, runs ``run_scf`` and post-SCF
            energy evaluation, and updates best-so-far history records.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            Tuple ``(enthalpy_ev, energy_ev, volume_bohr3, params, species_specs)``.

        Invariants:
            Updates ``n_evaluations`` and ``history`` monotonically on every evaluation.

        SIESTA Mapping:
            Executes in-memory SCF + ``basis_enthalpy`` evaluation replacing subprocess runs.
        """
        params, sp_specs = self.space.decode_to_species_specs(u)
        species_map = {}
        effective = dict(params)
        for sp_lbl, sp_spec in sp_specs.items():
            sp_data, diag = generate_species_from_psml(
                self.psml_paths[sp_lbl], basis_spec=sp_spec, xc=self.scf_config.xc_functional,
                spin_orbit=(self.scf_config.nspin == 8),
            )
            species_map[sp_lbl] = sp_data
            effective.update(_effective_rc_params(sp_lbl, diag))

        w_sum = 0.0
        h_acc = 0.0
        e_acc = 0.0
        v_acc = 0.0
        for i_tgt, tgt in enumerate(self.targets):
            basis = self._loader.build_basis(
                tgt.structure,
                species_map,
                include_soc_projectors=(self.scf_config.nspin == 8),
            )
            if self.scf_config.use_symmetry:
                sym_proj, pat, kmesh, mesh_shape = self._symmetry_cache(i_tgt).build(basis)
                # the threaded full evaluation on the symmetry-closed pattern is faster than the irreducible-orbit path
                # (Python orbit bookkeeping) and equal to it to rounding (1e-14)
                tc = self._tc_eval.evaluate(tgt.structure, basis, pat, self.scf_config)
            else:
                sym_proj = None
                pat = build_sparse_pattern(tgt.structure, basis)
                kmesh = build_monkhorst_pack_mesh(tgt.k_grid, tgt.k_shifts)
                mesh_shape = choose_mesh_dimensions(
                    tgt.structure.cell,
                    self.scf_config.mesh_cutoff_ry,
                    criterion=self.scf_config.mesh_criterion,
                    mesh_subdivisions=self.scf_config.mesh_subdivisions,
                )
                tc = self._tc_eval.evaluate(tgt.structure, basis, pat, self.scf_config)

            st, mesh_shape = run_scf(
                tgt.structure,
                basis,
                pat,
                tc,
                kmesh,
                self.scf_config,
                mesh_shape=mesh_shape,
                sym_proj=sym_proj,
            )
            obs = self._obs_eval.evaluate(
                tgt.structure,
                basis,
                pat,
                tc,
                kmesh,
                st,
                self.scf_config,
                mesh_shape=mesh_shape,
                sym_proj=sym_proj,
                compute_forces_stress=False,
            )
            e_ha = float(obs.final_post_scf_free_e_ha)
            e_ev = e_ha * HARTREE_TO_EV
            vol = basis_volume_bohr3(tgt.structure, basis)
            h_ev = e_ev + self.pressure_gpa * EV_PER_BOHR3_PER_GPA * vol
            w = float(tgt.weight)
            w_sum += w
            h_acc += w * h_ev
            e_acc += w * e_ev
            v_acc += w * vol

        h_avg = h_acc / w_sum
        e_avg = e_acc / w_sum
        v_avg = v_acc / w_sum
        self.n_evaluations += 1
        self.history.append(
            {
                "eval": self.n_evaluations,
                "enthalpy_ev": h_avg,
                "energy_ev": e_avg,
                "volume_bohr3": v_avg,
                "params": dict(params),
                "effective_params": effective,
            }
        )
        if h_avg < self.best_enthalpy_ev:
            self.best_enthalpy_ev = h_avg
            self.best_energy_ev = e_avg
            self.best_volume_bohr3 = v_avg
            self.best_u = np.array(u, dtype=np.float64, copy=True)
            self.best_params = dict(params)
            self.best_effective_params = effective
            self.best_specs = sp_specs
        return h_avg, e_avg, v_avg, params, sp_specs

    def __call__(self, u: np.ndarray) -> float:
        """Return scalar Basis Enthalpy in eV for optimizer vector ``u``."""
        try:
            h_ev, _, _, _, _ = self.evaluate_details(np.asarray(u, dtype=np.float64))
            return float(h_ev) if np.isfinite(h_ev) else 1e10
        except RuntimeError:
            return 1e10

    def initial_u(self) -> np.ndarray:
        """Starting vector of the optimisation.

        Theory:
            The initial values of the parameter space in the unconstrained coordinates of ``MappedBasisSpace.decode``.

        Algorithm:
            Delegates to ``MappedBasisSpace.initial_u``.

        Returns:
            Vector of shape ``(ndim,)``.

        Invariants:
            Decoding the result gives the initial values of the active parameters.

        SIESTA Mapping:
            No counterpart.
        """
        return self.space.initial_u()

    def basis_at(self, u: np.ndarray) -> tuple[dict[str, float], dict[str, SpeciesBasisSpec], dict[str, Any]]:
        """Basis described by the unconstrained vector ``u``.

        Theory:
            The same decoding and orbital generation as an evaluation of the objective, without the SCF.

        Algorithm:
            Decodes ``u`` with ``MappedBasisSpace.decode_to_species_specs`` and generates each species with
            ``generate_species_from_psml``.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            ``(params, specs, species)``, the parameter values by name, the ``SpeciesBasisSpec`` and the
            ``SpeciesData`` of every species label.

        Invariants:
            Does not change the counters or the history of the objective.

        SIESTA Mapping:
            ``specs`` is the content of a ``PAO.Basis`` block.
        """
        params, specs = self.space.decode_to_species_specs(u)
        species = {
            sym: generate_species_from_psml(
                self.psml_paths[sym], basis_spec=sp_spec, xc=self.scf_config.xc_functional,
                spin_orbit=(self.scf_config.nspin == 8),
            )[0]
            for sym, sp_spec in specs.items()
        }
        return params, specs, species


class BasisEnthalpyGradientObjective:
    r"""Basis enthalpy with its analytic gradient over the parameters of a :class:`MappedBasisSpace`.

    Theory:
        The weighted mean over the training structures of
        :math:`H_{\text{basis}} = E_{\text{KS}} + P V_{\text{basis}}` and its gradient from
        :func:`~jax_siesta.species.basis_grad.basis_enthalpy_and_gradient` (tangent orbitals at fixed
        density matrix), carried to the unconstrained coordinates by the Jacobian of
        :meth:`MappedBasisSpace.decode_smooth`.

    Algorithm:
        The orbitals come from the continuous generator
        (:func:`~jax_siesta.species.basis_grad.continuous_species`), not from
        ``generate_species_from_psml``, so that the enthalpy is a smooth function of the radii. The free
        atom of each species is solved once. Every evaluation is recorded as in
        :class:`BasisEnthalpyObjective`.

    Invariants:
        - The species charge is frozen and every shell has soft confinement (D-074).
        - A polarisation shell is perturbative with one zeta and belongs to the shell of angular momentum
          ``parent_l``.
        - ``nspin = 1`` without symmetry (the limits of the gradient).

    SIESTA Mapping:
        ``basis_enthalpy.f90`` for the value; SIESTA has no gradient in the basis parameters.
    """

    def __init__(
        self,
        space: MappedBasisSpace,
        psml_paths: dict[str, str | Path],
        targets: list[BasisTrainingStructure],
        scf_config: SCFConfig,
        pressure_gpa: float = 0.2,
    ) -> None:
        self.space = space
        self.psml_paths = {k: str(v) for k, v in psml_paths.items()}
        self.targets = list(targets)
        self.scf_config = scf_config
        self.pressure_gpa = float(pressure_gpa)
        self._loader = PSMLBasisLoader()
        rc_hi = [_static_upper_bound(sp) for sp in space.specs if sp.name.endswith("_rc_z1")]
        table_radius = max([8.0] + [hi + 0.05 for hi in rc_hi])
        self.atoms: dict[str, AtomReference] = {}
        self._names: dict[str, list[str]] = {}
        for lbl, shells in space.species_shells.items():
            q_name = f"{lbl}_q"
            if q_name not in space._frozen:
                raise ValueError(
                    f"{lbl}: the gradient does not cover the species charge; build the space with optimize_q=False."
                )
            valence = [sh for sh in shells if not sh.is_polarization]
            cont: list[ContinuousShell] = []
            for sh in valence:
                if not sh.optimize_soft_confinement:
                    raise ValueError(f"{lbl} {sh.n}{_L_NAMES[sh.l]}: soft confinement is required (D-074).")
                cont.append(ContinuousShell(sh.n, sh.l, sh.n_zeta, 0, sh.q_charge, sh.q_yukawa, sh.q_width))
            for sh in shells:
                if not sh.is_polarization:
                    continue
                par_l = sh.parent_l if sh.parent_l is not None else sh.l - 1
                parents = [i for i, v in enumerate(valence) if v.l == par_l]
                if sh.polarization_mode != "perturbative" or sh.n_zeta != 1 or not parents:
                    raise NotImplementedError(
                        f"{lbl}: a polarisation shell must be perturbative, single zeta, with a valence parent."
                    )
                i_par = parents[-1]
                cont[i_par] = dataclasses.replace(cont[i_par], n_polarization=1)
            self.atoms[lbl] = atom_reference(
                self.psml_paths[lbl], tuple(cont), xc=space.xc, ionic_charge=float(space._frozen[q_name]), symbol=lbl,
                table_radius=table_radius,
            )  # fmt: skip
            self._names[lbl] = [
                f"{lbl}_{n}_ha" if n.endswith("_v0") else f"{lbl}_{n}" for n in self.atoms[lbl].param_names
            ]

        self.n_evaluations: int = 0
        self.n_gradients: int = 0
        self.best_enthalpy_ev: float = float("inf")
        self.best_energy_ev: float = float("inf")
        self.best_volume_bohr3: float = 0.0
        self.best_u: np.ndarray | None = None
        self.best_params: dict[str, float] | None = None
        self.best_effective_params: dict[str, float] | None = None
        self.best_specs: dict[str, SpeciesBasisSpec] | None = None
        self.history: list[dict[str, Any]] = []

    def initial_u(self) -> np.ndarray:
        """Starting vector of the optimisation.

        Theory:
            The initial values of the parameter space in the coordinates of the smooth mapping
            (``MappedBasisSpace.encode_smooth``), which differ from those of ``MappedBasisSpace.initial_u``.

        Algorithm:
            Encodes the initial value of every parameter of the space.

        Returns:
            Vector of shape ``(ndim,)``.

        Invariants:
            ``decode_smooth`` of the result gives the initial values of the active parameters.

        SIESTA Mapping:
            No counterpart.
        """
        return self.space.encode_smooth({sp.name: sp.initial for sp in self.space.specs})

    def _specs(self, params: dict[str, float]) -> dict[str, SpeciesBasisSpec]:
        """Species specifications at ``params`` on the radial grid of the atom references.

        The atom references are built on the default radial grid (SIESTA's, D-080); the specifications carry the
        same grid, so that a normal calculation with them gives the optimised energy.
        """
        step = float(SpeciesBasisSpec.__dataclass_fields__["log_grid_step"].default)  # type: ignore[arg-type]
        specs = self.space.species_specs_from_params(params)
        return {lbl: dataclasses.replace(spec, log_grid_step=step) for lbl, spec in specs.items()}

    def _thetas(self, params: dict[str, float]) -> dict[str, np.ndarray]:
        """Parameter vector of each species in the order of the continuous generator."""
        return {
            lbl: np.array([params[n] for n in names], dtype=np.float64) for lbl, names in self._names.items()
        }

    def basis_at(self, u: np.ndarray) -> tuple[dict[str, float], dict[str, SpeciesBasisSpec], dict[str, Any]]:
        """Basis described by the unconstrained vector ``u``.

        Theory:
            The orbitals are those of the continuous generator, which are the ones the enthalpy and its gradient
            were computed with. ``generate_species_from_psml`` applied to the specifications moves every radius
            to a point of its radial grid and gives slightly different orbitals (D-077).

        Algorithm:
            Decodes ``u`` with ``MappedBasisSpace.decode_smooth`` and calls ``continuous_species`` for every
            species. The specifications carry the ``log_grid_step`` of the atom references.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.

        Returns:
            ``(params, specs, species)``, the parameter values by name, the ``SpeciesBasisSpec`` and the
            ``SpeciesData`` of every species label.

        Invariants:
            Does not change the counters or the history of the objective.

        SIESTA Mapping:
            ``specs`` is the content of a ``PAO.Basis`` block.
        """
        params, _ = self.space.decode_smooth(np.asarray(u, dtype=np.float64))
        thetas = self._thetas(params)
        species = {lbl: continuous_species(self.atoms[lbl], thetas[lbl])[0] for lbl in self.atoms}
        return params, self._specs(params), species

    def value_and_gradient(self, u: np.ndarray, compute_gradient: bool = True) -> tuple[float, np.ndarray]:
        r"""Basis enthalpy (eV) and its gradient in the unconstrained coordinates ``u``.

        Theory:
            :math:`\partial H/\partial u_j = \sum_k (\partial H/\partial p_k)(\partial p_k/\partial u_j)`
            with the weighted mean over the training structures.

        Algorithm:
            Decodes ``u`` with the smooth mapping, evaluates every structure with
            ``basis_enthalpy_and_gradient`` and contracts with the Jacobian of the mapping. An SCF
            that fails gives the value ``1e10`` and a zero gradient, which makes a line search step back.

        Parameters:
            u: Unconstrained coordinate vector of shape ``(ndim,)``.
            compute_gradient: When ``False`` only the value is computed (the gradient is returned as zeros).

        Returns:
            ``(enthalpy_ev, gradient)`` with ``gradient`` of shape ``(ndim,)``.

        Invariants:
            Updates ``n_evaluations``, ``history`` and the best point on every call.

        SIESTA Mapping:
            No counterpart.
        """
        u = np.asarray(u, dtype=np.float64)
        params, jac = self.space.decode_smooth(u)
        thetas = self._thetas(params)
        w_sum = h_acc = e_acc = v_acc = 0.0
        g_acc = np.zeros(self.space.ndim, dtype=np.float64)
        try:
            for tgt in self.targets:
                kmesh = build_monkhorst_pack_mesh(tgt.k_grid, tgt.k_shifts)
                h_ev, grad, det = basis_enthalpy_and_gradient(
                    tgt.structure, self.atoms, thetas, kmesh, self.scf_config, pressure_gpa=self.pressure_gpa,
                    compute_gradient=compute_gradient,
                )  # fmt: skip
                if not bool(det["scf_state"].converged):
                    raise RuntimeError("SCF not converged")
                w = float(tgt.weight)
                w_sum += w
                h_acc += w * h_ev
                e_acc += w * det["energy_ev"]
                v_acc += w * det["volume_bohr3"]
                for lbl, g_lbl in grad.items():
                    for name, g_k in zip(self._names[lbl], g_lbl, strict=True):
                        g_acc += w * float(g_k) * jac[name]
        except RuntimeError:
            self.n_evaluations += 1
            return 1e10, np.zeros(self.space.ndim, dtype=np.float64)
        h_avg, e_avg, v_avg = h_acc / w_sum, e_acc / w_sum, v_acc / w_sum
        self.n_evaluations += 1
        self.n_gradients += int(compute_gradient)
        self.history.append(
            {
                "eval": self.n_evaluations, "enthalpy_ev": h_avg, "energy_ev": e_avg, "volume_bohr3": v_avg,
                "params": dict(params), "effective_params": dict(params),
            }
        )  # fmt: skip
        if h_avg < self.best_enthalpy_ev:
            self.best_enthalpy_ev, self.best_energy_ev, self.best_volume_bohr3 = h_avg, e_avg, v_avg
            self.best_u = np.array(u, copy=True)
            self.best_params = dict(params)
            self.best_effective_params = dict(params)
            self.best_specs = self._specs(params)
        return h_avg, g_acc / w_sum

    def __call__(self, u: np.ndarray) -> float:
        """Basis enthalpy in eV at ``u``, without the gradient."""
        return self.value_and_gradient(u, compute_gradient=False)[0]


def default_opt_space_from_psml(
    psml_paths: dict[str, str | Path],
    basis_size: Literal["SZ", "DZ", "DZP"] = "DZP",
    xc: str = "PBE",
    *,
    optimize_rc: bool = True,
    optimize_v0: bool = True,
    optimize_ri: bool = True,
    optimize_q: bool = True,
) -> MappedBasisSpace:
    """Create a ready-to-optimize :class:`MappedBasisSpace` seeded from PSML defaults.

    Theory:
        Generates initial ``SZ``/``DZ``/``DZP`` shell cutoffs in memory from each ``.psml``
        file and constructs explicit ``(rc_z*, v0_ha, ri, q)`` parameter bounds around them.

    Algorithm:
        Calls :func:`generate_species_from_psml` for initial guesses and feeds them into
        :meth:`MappedBasisSpace.from_species_configs`.

    Parameters:
        psml_paths: Mapping ``symbol -> psml_path``.
        basis_size: Initial shell template (``"SZ"``, ``"DZ"``, ``"DZP"``).
        xc: XC functional identifier.
        optimize_rc: Enable ``rc`` optimization per zeta per shell.
        optimize_v0: Enable soft confinement potential ``V0`` optimization per shell.
        optimize_ri: Enable soft confinement inner radius ``ri`` optimization per shell.
        optimize_q: Enable species ionic charge ``q`` optimization.

    Returns:
        Configured :class:`MappedBasisSpace`.

    Invariants:
        Initial decoded specs cover every valence (and polarization for DZP) shell explicitly.

    SIESTA Mapping:
        Replaces ``dry_run.py`` in ``SiestaOpt`` without invoking SIESTA externally.
    """
    species_shells: dict[str, tuple[ShellOptConfig, ...]] = {}
    for sym, path in psml_paths.items():
        sp_init, diag = generate_species_from_psml(path, basis_spec=basis_size, xc=xc)
        _ = _parse_psml_for_atom(path)
        grouped: dict[tuple[int, int], list[float]] = {}
        pol_flags: dict[tuple[int, int], bool] = {}
        for sh in diag["shells"]:
            key = (int(sh["n"]), int(sh["l"]))
            grouped.setdefault(key, []).append(float(sh["rc_bohr"]))
            pol_flags[key] = bool(sh.get("polarization", False))
        # Also infer from sp_init if needed
        configs: list[ShellOptConfig] = []
        for (n_q, l_q), rcs in grouped.items():
            rcs_sorted = tuple(sorted(rcs, reverse=True))
            configs.append(
                ShellOptConfig(
                    n=n_q,
                    l=l_q,
                    n_zeta=len(rcs_sorted),
                    rc_guess=rcs_sorted[0],
                    rc_initials=rcs_sorted,
                    v0_initial_ha=15.0,
                    ri_initial_bohr=min(0.6 * rcs_sorted[-1], rcs_sorted[-1] - 0.5),
                    is_polarization=pol_flags[(n_q, l_q)],
                    polarization_mode="perturbative" if pol_flags[(n_q, l_q)] else "eigenstate",
                    parent_l=(l_q - 1) if pol_flags[(n_q, l_q)] else None,
                    optimize_soft_confinement=True,
                )
            )
        _ = sp_init
        species_shells[sym] = tuple(configs)

    return MappedBasisSpace.from_species_configs(
        species_shells,
        xc=xc,
        optimize_rc=optimize_rc,
        optimize_v0=optimize_v0,
        optimize_ri=optimize_ri,
        optimize_q=optimize_q,
    )


# bounds of the BOBYQA search in the unconstrained coordinates (several periods of both mappings), as in SiestaOpt
_BOBYQA_BOUND = 5.0 * math.pi


def optimize_basis_enthalpy(
    objective: BasisEnthalpyObjective | BasisEnthalpyGradientObjective,
    *,
    method: Literal["nm", "powell", "de", "de+nm", "lbfgs", "bobyqa"] = "nm",
    max_evaluations: int | None = 40,
    seed: int = 42,
    enthalpy_tol_ev: float | None = None,
    tol_iterations: int = 2,
    initial_u: np.ndarray | None = None,
    method_options: dict[str, Any] | None = None,
) -> BasisOptimizationResult:
    r"""Minimize Basis Enthalpy :math:`H_{\text{basis}}` over explicit ``(rc, V0, ri, q)``.

    Theory:
        Minimizes the scalar ``BasisEnthalpyObjective`` in the unconstrained arccos-mapped
        coordinate space using derivative-free local (Nelder-Mead, Powell) or global + local
        (``de``, ``de+nm``) optimization, or, with a :class:`BasisEnthalpyGradientObjective`, the
        quasi-Newton method L-BFGS with the analytic gradient (``lbfgs``). ``bobyqa`` is the
        derivative-free trust-region method of Powell, which interpolates the enthalpy with a quadratic
        model on ``2 ndim + 1`` points and shrinks the trust radius from ``rhobeg`` to ``rhoend``.

    Algorithm:
        Starts from ``objective.initial_u()``, enforces the ``max_evaluations`` budget,
        reconstructs the optimal ``SpeciesData`` and ``BasisData`` PyTrees, and returns
        :class:`BasisOptimizationResult`. With ``enthalpy_tol_ev`` the L-BFGS run stops after the first
        iteration at which the best enthalpy found is less than ``enthalpy_tol_ev`` below the best
        enthalpy ``tol_iterations`` iterations earlier. An iteration is one accepted line search, so
        trial steps that raise the enthalpy do not end the run. ``bobyqa`` calls ``pybobyqa.solve``
        (package Py-BOBYQA, imported on use) with the bounds :math:`\pm 5\pi` on every coordinate, as
        ``SiestaOpt`` does, and stops at the trust radius ``rhoend`` or at the budget. It takes either
        objective and uses the value only, so with a :class:`BasisEnthalpyGradientObjective` the enthalpy
        is that of the continuous orbital generator and no gradient is computed.

    Parameters:
        objective: Configured :class:`BasisEnthalpyObjective`.
        method: Optimization algorithm (``"nm"``, ``"powell"``, ``"de"``, ``"de+nm"``, ``"bobyqa"`` or
            ``"lbfgs"``; the last one needs a :class:`BasisEnthalpyGradientObjective`).
        max_evaluations: Maximum number of SCF evaluations, or ``None`` for no limit (``lbfgs`` together
            with ``enthalpy_tol_ev``, or ``bobyqa``, which then ends at ``rhoend``). L-BFGS completes the
            line search in progress. BOBYQA needs ``2 ndim + 1`` evaluations to build its first model.
        seed: Random seed for stochastic global search (``de`` / ``de+nm``).
        enthalpy_tol_ev: Convergence threshold on the decrease of the basis enthalpy in eV (per cell,
            weighted mean over the training structures), ``lbfgs`` only. ``None`` leaves the stopping
            to the budget and to the tolerances of the SciPy method.
        tol_iterations: Number of L-BFGS iterations over which the decrease is measured.
        initial_u: Starting vector in the coordinates of the objective (default ``objective.initial_u()``).
            Passing the ``best_u`` of an earlier result restarts the method there, for L-BFGS with an
            empty curvature memory; the history of the objective continues.
        method_options: Keyword arguments of ``pybobyqa.solve`` for ``bobyqa`` (for example ``rhobeg``,
            ``rhoend``, ``npt``), which replace the defaults ``rhoend = 1e-5`` and ``maxfun`` from
            ``max_evaluations``. Lengths are in the unconstrained coordinates. Not used by other methods.

    Returns:
        :class:`BasisOptimizationResult` containing best basis parameters and PyTrees.

    Invariants:
        - Returned ``best_enthalpy_ev`` is guaranteed less than or equal to initial guess.
        - Every tried basis is physically valid by bijection.

    SIESTA Mapping:
        Replaces ``SiestaOpt/optimizers.py`` driving ``jsiesta`` SCF directly in memory.
    """
    u0 = objective.initial_u() if initial_u is None else np.array(initial_u, dtype=np.float64)
    ndim = len(u0)
    algo = method.lower()
    if algo != "lbfgs" and enthalpy_tol_ev is not None:
        raise ValueError("enthalpy_tol_ev is available for method 'lbfgs' only.")
    if algo not in ("lbfgs", "bobyqa") and max_evaluations is None:
        raise ValueError("max_evaluations=None is available for the methods 'lbfgs' and 'bobyqa' only.")
    if algo == "lbfgs" and max_evaluations is None and enthalpy_tol_ev is None:
        raise ValueError("An unlimited budget needs a convergence threshold (enthalpy_tol_ev).")
    if method_options and algo != "bobyqa":
        raise ValueError("method_options is available for method 'bobyqa' only.")
    budget = 10**9 if max_evaluations is None else max(1, max_evaluations)
    message = "ok"

    if ndim == 0:
        objective(u0)
    elif algo == "lbfgs":
        if not isinstance(objective, BasisEnthalpyGradientObjective):
            raise ValueError("method 'lbfgs' needs a BasisEnthalpyGradientObjective.")
        best_after_iteration: list[float] = [float("inf")]
        converged = False

        def _stop_when_converged(_xk: np.ndarray) -> None:
            nonlocal converged
            best_after_iteration.append(float(objective.best_enthalpy_ev))
            if enthalpy_tol_ev is None or len(best_after_iteration) <= tol_iterations + 1:
                return
            if best_after_iteration[-1 - tol_iterations] - best_after_iteration[-1] < enthalpy_tol_ev:
                converged = True
                raise StopIteration

        minimize(
            objective.value_and_gradient,
            u0,
            jac=True,
            method="L-BFGS-B",
            callback=_stop_when_converged,
            options={"maxfun": budget, "maxiter": budget, "ftol": 1e-10, "gtol": 1e-6},
        )
        if enthalpy_tol_ev is not None:
            n_it = len(best_after_iteration) - 1
            message = (
                f"converged: decrease below {enthalpy_tol_ev:g} eV over {tol_iterations} iterations ({n_it} iterations)"
                if converged
                else f"not converged to {enthalpy_tol_ev:g} eV ({n_it} iterations)"
            )
    elif algo == "bobyqa":
        try:
            import pybobyqa
        except ImportError as exc:
            raise ImportError("method 'bobyqa' needs the package Py-BOBYQA (pip install Py-BOBYQA).") from exc
        options: dict[str, Any] = {"rhoend": 1e-5, "maxfun": budget, "do_logging": False}
        options.update(method_options or {})
        bound = np.full(ndim, _BOBYQA_BOUND)
        solution = pybobyqa.solve(lambda u: float(objective(u)), u0, bounds=(-bound, bound), **options)
        message = f"bobyqa: {solution.msg}"
    elif algo == "nm":
        minimize(
            objective,
            u0,
            method="Nelder-Mead",
            options={"maxfev": budget, "xatol": 1e-4, "fatol": 1e-5},
        )
    elif algo == "powell":
        minimize(
            objective,
            u0,
            method="Powell",
            options={"maxfev": budget, "xtol": 1e-4, "ftol": 1e-5},
        )
    elif algo in ("de", "de+nm"):
        de_budget = budget if algo == "de" else max(10, int(0.65 * budget))
        popsize = max(2, min(6, de_budget // max(1, 2 * ndim)))
        maxiter = max(1, de_budget // max(1, popsize * ndim))
        bounds = [(-math.pi, math.pi)] * ndim
        differential_evolution(
            objective,
            bounds=bounds,
            maxiter=maxiter,
            popsize=popsize,
            polish=False,
            seed=seed,
            x0=u0,
        )
        if algo == "de+nm":
            rem = max(5, budget - objective.n_evaluations)
            u_start = objective.best_u if objective.best_u is not None else u0
            minimize(
                objective,
                u_start,
                method="Nelder-Mead",
                options={"maxfev": rem, "xatol": 1e-4, "fatol": 1e-5},
            )
    else:
        raise ValueError(
            f"Unsupported optimizer method {method!r}; expected 'nm', 'powell', 'de', 'de+nm', 'bobyqa' or 'lbfgs'."
        )

    best_u = objective.best_u if objective.best_u is not None else u0
    best_params, best_specs, best_species = objective.basis_at(best_u)
    best_basis = objective._loader.build_basis(
        objective.targets[0].structure,
        best_species,
        include_soc_projectors=(objective.scf_config.nspin == 8),
    )
    return BasisOptimizationResult(
        best_u=best_u,
        best_params=best_params,
        best_effective_params=dict(objective.best_effective_params or best_params),
        best_species_specs=best_specs,
        best_species_data=best_species,
        best_basis=best_basis,
        best_enthalpy_ev=float(objective.best_enthalpy_ev),
        best_energy_ev=float(objective.best_energy_ev),
        best_volume_bohr3=float(objective.best_volume_bohr3),
        pressure_gpa=objective.pressure_gpa,
        n_evaluations=objective.n_evaluations,
        history=objective.history,
        success=np.isfinite(objective.best_enthalpy_ev),
        message=message if np.isfinite(objective.best_enthalpy_ev) else "failed",
    )


def format_pao_basis_block(species_specs: dict[str, SpeciesBasisSpec]) -> str:
    """Format optimized :class:`SpeciesBasisSpec` dictionaries as a SIESTA ``%block PAO.Basis``.

    Theory:
        Emits exact explicit per-zeta ``rc`` values, soft confinement ``E (2*V0_Ha) ri``, the charge
        confinement ``Q Z lambda delta`` of shells that have one,
        and net ionic charge ``q`` in standard SIESTA FDF units (Bohr, Rydberg, e). A perturbative
        polarisation shell is written as the ``P n_zeta`` flag of its parent shell, SIESTA's form for it
        (it takes the parent's first-zeta cut-off and confinement in both codes).

    Algorithm:
        Iterates species and shells, formatting FDF lines matching ``SiestaOpt/basis_block.py``.

    Parameters:
        species_specs: Mapping ``symbol -> SpeciesBasisSpec``.

    Returns:
        Formatted ``%block PAO.Basis ... %endblock PAO.Basis`` string.

    Invariants:
        Soft confinement depth is exported in Rydberg (``2 * v0_ha``) matching SIESTA FDF.

    SIESTA Mapping:
        Mirrors ``generate_pao_basis_block`` in ``SiestaOpt/src/siesta_opt/basis_block.py``.
    """
    lines = ["%block PAO.Basis"]
    for sym, sp in species_specs.items():
        # perturbative polarisation is the "P n_zeta" flag of its parent shell (SIESTA's only form for it)
        pol_of: dict[int, ShellBasisSpec] = {}
        for sh in sp.shells:
            if sh.is_polarization and sh.polarization_mode == "perturbative":
                par_l = sh.parent_l if sh.parent_l is not None else sh.l - 1
                pol_of[par_l] = sh
        main = [sh for sh in sp.shells if not (sh.is_polarization and sh.polarization_mode == "perturbative")]
        parent_ls = {sh.l for sh in main}
        missing = sorted(set(pol_of) - parent_ls)
        if missing:
            raise ValueError(
                f"{sym}: perturbative polarisation of l={missing} has no parent shell in the basis."
            )
        lines.append(f"  {sym}  {len(main)}  {round(sp.ionic_charge, 5) + 0.0:.5f}")
        for sh in main:
            rcs = sh.rc_list or (5.0,) * sh.n_zeta
            # an explicit shell is a confined eigenstate in SIESTA: its n is at least l + 1 (nodeless)
            n_out = max(sh.n, sh.l + 1) if sh.is_polarization else sh.n
            hdr = [f"n={n_out}", f"{sh.l}", f"{sh.n_zeta}"]
            if sh.l in pol_of and sh is max((m for m in main if m.l == sh.l), key=lambda m: m.n):
                hdr.append(f"P {pol_of[sh.l].n_zeta}")
            # always written: SIESTA 5 gives a shell without the E option a soft confinement of its own
            hdr.append(f"E {2.0 * sh.v0_ha:.3f} {sh.ri_bohr:.4f}")
            if sh.q_charge != 0.0:
                hdr.append(f"Q {sh.q_charge:.6g} {sh.q_yukawa:.6g} {sh.q_width:.6g}")
            lines.append("  " + "  ".join(hdr))
            lines.append("    " + " ".join(f"{r:.4f}" for r in rcs))
            lines.append("    " + " ".join("1.0000" for _ in rcs))
    lines.append("%endblock PAO.Basis")
    return "\n".join(lines)


__all__ = [
    "EV_PER_BOHR3_PER_GPA",
    "BasisEnthalpyObjective",
    "BasisOptimizationResult",
    "BasisParamSpec",
    "BasisTrainingStructure",
    "MappedBasisSpace",
    "ShellOptConfig",
    "basis_enthalpy_ev",
    "basis_volume_bohr3",
    "default_opt_space_from_psml",
    "format_pao_basis_block",
    "optimize_basis_enthalpy",
    "to_optimizer_u",
    "to_physical_x",
]
