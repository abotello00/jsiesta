r"""Analytic gradient of the basis enthalpy in the parameters of soft-confined numerical atomic orbitals.

Theory:
    The Kohn-Sham energy is stationary in the density matrix, so its derivative in a parameter :math:`p` of
    the basis needs no response of the density matrix (D-073). With the converged density matrix :math:`D` and
    energy-weighted density matrix :math:`E` held fixed,

    .. math::
        \frac{dE}{dp} = 2\sum_{\mu\nu} \Big( D_{\mu\nu}\, \langle \partial_p\phi_\mu | \hat H | \phi_\nu\rangle
        - E_{\mu\nu}\, \langle \partial_p\phi_\mu | \phi_\nu\rangle \Big)
        + \frac{\partial E}{\partial(\rho^{\text{NA}}, V^{\text{NA}})}\cdot
          \partial_p(\rho^{\text{NA}}, V^{\text{NA}}),

    where :math:`\partial_p\phi_\mu` is the tangent of the radial function at fixed :math:`r` and the last term
    is the dependence of the neutral-atom reference on the first-zeta orbitals. The basis enthalpy adds
    :math:`P\, dV_{\text{basis}}/dp`.

Algorithm:
    The radial functions are generated in JAX on a grid that scales with the cut-off radius, so they are smooth
    functions of the cut-off radii, of the soft-confinement depth and of its inner radius, and their tangents
    are a forward-mode Jacobian. Each tangent is added to the species as an extra radial function. The
    Hamiltonian and the overlap are built once in this extended basis with the existing two-centre and grid
    kernels, and their blocks between tangents and orbitals are contracted with :math:`D` and :math:`E`. The on-site
    kinetic elements are radial integrals up to the cut-off radius (``integrals/two_center.onsite_kinetic_radial``,
    D-088), which the evaluator takes for orbitals, zero at their radius. A tangent along a radius is not,
    :math:`\partial_{r_c} R(r_c^-) = -R'(r_c^-)`, so its on-site elements are taken again with that end open; the end
    term of the integral then supplies the derivative of the upper limit, :math:`\tfrac12 R'(r_c)^2 r_c^2` per
    orbital (Si 3s: 4.5e-5 Ha), which the elements of a tangent forced to zero at the radius get wrong by as much.

Invariants:
    - Every shell has soft confinement, :math:`V_0 > 0` (D-074).
    - The gradient is the derivative of the energy of the same generator, checked by finite differences.

SIESTA Mapping:
    No counterpart. SIESTA optimises basis sets with derivative-free methods (``Util/Optimizer``); the
    radial equation, the soft confinement and the split construction follow ``atom.F``.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from jax_siesta.core.types import HARTREE_TO_EV, KPointMesh, SCFConfig, SpeciesData, Structure
from jax_siesta.grid.mesh import (
    GridOps,
    _pack_basis_grid_buffers,
    _pack_na_buffers,
    choose_mesh_dimensions,
    neutral_atom_grid_differentiable,
    rhoofd_differentiable,
)
from jax_siesta.integrals.two_center import (
    TwoCenterEvaluator,
    _neutral_atom_pair_terms,
    neutral_atom_density_two_center,
    onsite_kinetic_radial,
)
from jax_siesta.observables.forces import StaticObservableEvaluator
from jax_siesta.scf.driver import _grid_hamiltonian_and_energies, build_h0_sparse, run_scf
from jax_siesta.species.pao_generator import (
    NA_TABLE_SPACING_BOHR,
    PAO_TABLE_SPACING_BOHR,
    ShellBasisSpec,
    SpeciesBasisSpec,
    _spline_on_support,
    _uniform_table_grid,
    charge_confinement_potential,
    generate_species_from_psml,
)
from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.xc.functional import LibxcFFIEvaluator, exact_exchange_spec

# 1 GPa in eV / Bohr^3 (same value as basis_opt.EV_PER_BOHR3_PER_GPA, D-040; repeated to avoid a circular import).
_EV_PER_BOHR3_PER_GPA: float = 6.79786184348648780e-5 / 7.34986443513115789e-2

# Scaled radial grid x_i = beta (exp(a i) - 1), i = 0..N, with x_N = 1; a shell uses r_i = r_c x_i. With N = 400 and
# beta = 2.5e-4 the first spacing at r_c = 5.5 Bohr is that of the generator's logarithmic grid (1.4e-3 Bohr, a = 0.021).
_NA_TAPER_BOHR = 0.2  # width of the taper that ends V_NA at the largest cut-off radius
_NA_SUBDIVISION = 4  # points of the Hartree quadrature per interval of the neutral-atom table (even)
_N_SCALED = 400
_BETA = 2.5e-4
_A_SCALED = float(np.log(1.0 + 1.0 / _BETA) / _N_SCALED)
_X_SCALED = _BETA * (np.exp(_A_SCALED * np.arange(_N_SCALED + 1, dtype=np.float64)) - 1.0)
_X_SCALED[-1] = 1.0


def _natural_spline_solver(n: int) -> np.ndarray:
    """Inverse of the tridiagonal system for the second derivatives of a natural cubic spline on ``n + 1`` unit-spaced points."""
    mat = 4.0 * np.eye(n - 1) + np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)
    return np.linalg.inv(mat)


_SPLINE_INV = _natural_spline_solver(_N_SCALED)

# Most recent results of continuous_species: an objective with several training structures asks for the same
# species once per structure.
_SPECIES_CACHE: dict[tuple[int, bytes, bool], tuple[Any, SpeciesData, dict[str, np.ndarray] | None]] = {}


@dataclass(frozen=True)
class ContinuousShell:
    r"""One valence shell of the continuous generator.

    Theory:
        A shell :math:`(n, l)` with ``n_zeta`` radial functions. Its parameters are the cut-off radii
        :math:`r_c^{(1)} > r_c^{(2)} > \dots` (Bohr), the soft-confinement depth :math:`V_0` (Hartree) and
        the inner radius :math:`r_i` (Bohr).

    Algorithm:
        The parameters of a species are one flat vector, shell after shell, each shell as
        ``(rc_1, ..., rc_nzeta, V0, ri)``. With ``n_polarization = 1`` the shell also carries a
        perturbative polarisation orbital of angular momentum :math:`l + 1`. It has no parameters of its
        own; it takes the first cut-off radius and the soft and charge confinement of the shell (D-050).
        The charge confinement ``(q_charge, q_yukawa, q_width)`` (``Q`` of ``PAO.Basis``, see
        ``pao_generator.charge_confinement_potential``) is a fixed constant of the shell, not a parameter.

    Invariants:
        - ``n_zeta >= 1``.
        - ``n_polarization`` is 0 or 1.
        - ``0 <= q_charge < 100``, ``q_yukawa >= 0``, ``q_width >= 0`` (checked by :func:`atom_reference`).

    SIESTA Mapping:
        One shell line of ``%block PAO.Basis`` with explicit radii and soft confinement, its ``Q`` option and its
        ``P`` flag.
    """

    n: int
    l: int  # noqa: E741
    n_zeta: int = 2
    n_polarization: int = 0
    q_charge: float = 0.0
    q_yukawa: float = 0.0
    q_width: float = 0.01


@dataclass(frozen=True)
class AtomReference:
    r"""What the continuous generator needs of one species, fixed during an optimisation.

    Theory:
        The orbitals are eigenstates of the screened pseudopotential of the free atom plus the confinement.
        The screened potential depends on the pseudopotential and on the ionic charge, not on the basis
        parameters.

    Algorithm:
        Built by :func:`atom_reference` from one run of ``generate_species_from_psml``. ``consts`` holds the
        cubic splines of the channel potentials and of the Kleinman-Bylander projectors on the logarithmic
        grid, ``static`` the hashable description of the shells, and ``template`` a ``SpeciesData`` whose
        pseudopotential tables are reused.

    Invariants:
        - ``len(param_names) == sum(shell.n_zeta + 2 for shell in shells)``.

    SIESTA Mapping:
        The free-atom part of ``atom.F`` (``Vscr`` and the pseudopotential channels).
    """

    symbol: str
    shells: tuple[ContinuousShell, ...]
    static: tuple[tuple[int, int, int, int, float, int, int, int], ...]  # (n, l, n_zeta, node, occupation, n_kb, n_pol, n_kb_pol)
    consts: dict[str, Any]
    template: SpeciesData
    log_r: np.ndarray
    v_loc: np.ndarray
    rho_core: np.ndarray
    z_val: float
    kb_rcut_max: float
    param_names: tuple[str, ...]
    table_radius: float = 8.0
    n_table: int = 1601


def atom_reference(
    psml_path: str | Path,
    shells: tuple[ContinuousShell, ...],
    xc: str = "PBE",
    ionic_charge: float = 0.0,
    symbol: str | None = None,
    table_radius: float = 8.0,
    n_table: int | None = None,
) -> AtomReference:
    r"""Free-atom potentials of a species as splines, for the continuous generator.

    Theory:
        Runs the self-consistent free atom once and keeps, for every shell, the channel potential
        :math:`V_l(r) + V_{\text{scr}}(r)` and the Kleinman-Bylander projectors of its angular momentum.

    Algorithm:
        Calls ``generate_species_from_psml`` with placeholder radii, reads its ``atom_tables`` and fits
        not-a-knot cubic splines on the logarithmic grid.

    Parameters:
        psml_path: PSML file of the species.
        shells: Valence shells of the basis.
        xc: Functional of the free atom.
        ionic_charge: Charge of the free atom (not differentiated).
        symbol: Species label; the element symbol of the file by default.
        table_radius: End of the orbital tables in Bohr, an upper bound of every cut-off radius. It is fixed so
            that the radii of the table points do not move with the parameters.
        n_table: Points of the orbital tables; by default the spacing is at most ``PAO_TABLE_SPACING_BOHR``, as in
            ``generate_species_from_psml`` (D-083; it was 481 points, 1/60 Bohr).

    Returns:
        The :class:`AtomReference` of the species.

    Invariants:
        - The result does not depend on the placeholder radii.

    SIESTA Mapping:
        The free-atom solution of ``atom.F`` before the orbitals are confined.
    """
    spec = SpeciesBasisSpec(
        symbol=symbol or "X",
        shells=tuple(
            ShellBasisSpec(
                n=s.n, l=s.l, n_zeta=s.n_zeta, rc_list=tuple(5.0 - 0.5 * z for z in range(s.n_zeta)), v0_ha=1.0,
                q_charge=s.q_charge, q_yukawa=s.q_yukawa, q_width=s.q_width,
            )  # fmt: skip
            for s in shells
        )
        + tuple(
            ShellBasisSpec(n=s.n, l=s.l + 1, n_zeta=1, is_polarization=True, polarization_mode="perturbative", parent_l=s.l)
            for s in shells
            if s.n_polarization
        ),
        ionic_charge=ionic_charge,
        xc=xc,
    )
    template, diag = generate_species_from_psml(psml_path, basis_spec=spec, xc=xc)
    if symbol is None:
        spec = dataclasses.replace(spec, symbol=template.symbol)
    tab = diag["atom_tables"]
    r = np.asarray(tab["r"], dtype=np.float64)
    occ_map = {(int(n), int(lq)): float(o) for n, lq, o in tab["shells_occ"]}
    static: list[tuple[int, int, int, int, float, int, int, int]] = []
    vp_coef: list[np.ndarray] = []
    kbp_coef: list[np.ndarray] = []
    kbp_e: list[np.ndarray] = []
    v_coef: list[np.ndarray] = []
    kb_coef: list[np.ndarray] = []
    kb_e: list[np.ndarray] = []
    q_par: list[np.ndarray] = []
    names: list[str] = []
    # Screening of the file's configuration minus that of the ion: zero for a neutral or positive ion; for an anion
    # SIESTA's ePAO, the energy of the perturbative polarisation orbital, is taken with the former (D-092)
    dv_ref = CubicSpline(r, np.asarray(tab["v_scr_ref"]) - np.asarray(tab["v_scr"])).c

    def _channel(l_q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spline of the channel potential and of its projectors, and the projector energies, for one l."""
        if l_q in tab["v_semilocal"]:
            v_chan, kbs = tab["v_semilocal"][l_q], []
        else:
            v_chan, kbs = tab["v_loc"], [(c, e) for c, e in tab["kb_by_l"].get(l_q, []) if e != 0.0]
        coef = np.stack([CubicSpline(r, c).c for c, _ in kbs], axis=0) if kbs else np.zeros((0, 4, r.size - 1))
        return CubicSpline(r, v_chan + tab["v_scr"]).c, coef, np.array([e for _, e in kbs], dtype=np.float64)

    for s in shells:
        if s.n_polarization not in (0, 1):
            raise NotImplementedError("One polarisation orbital per shell (n_polarization 0 or 1).")
        charge_confinement_potential(np.zeros(1), s.q_charge, s.q_yukawa, s.q_width)  # range checks
        node = max(s.n - tab["l_min_n"].get(s.l, s.n), 0)
        v_c, k_c, k_e = _channel(s.l)
        v_coef.append(v_c)
        kb_coef.append(k_c)
        kb_e.append(k_e)
        vp_c, kp_c, kp_e = _channel(s.l + 1) if s.n_polarization else (np.zeros((4, r.size - 1)), np.zeros((0, 4, r.size - 1)), np.zeros(0))
        vp_coef.append(vp_c)
        kbp_coef.append(kp_c)
        kbp_e.append(kp_e)
        static.append((s.n, s.l, s.n_zeta, node, occ_map.get((s.n, s.l), 0.0), len(k_e), s.n_polarization, len(kp_e)))
        q_par.append(np.array([s.q_charge, s.q_yukawa, s.q_width], dtype=np.float64))
        tag = f"{s.n}{'spdfg'[s.l]}"
        names += [f"{tag}_rc_z{z + 1}" for z in range(s.n_zeta)] + [f"{tag}_v0", f"{tag}_ri"]
    if not any(st[4] > 0.0 for st in static):
        raise ValueError("The neutral-atom density needs at least one occupied shell in the basis.")
    consts = {
        "rb": jnp.asarray(r),
        "v": tuple(jnp.asarray(c) for c in v_coef),
        "kb": tuple(jnp.asarray(c) for c in kb_coef),
        "ekb": tuple(jnp.asarray(e) for e in kb_e),
        "v_pol": tuple(jnp.asarray(c) for c in vp_coef),
        "kb_pol": tuple(jnp.asarray(c) for c in kbp_coef),
        "ekb_pol": tuple(jnp.asarray(e) for e in kbp_e),
        "q": tuple(jnp.asarray(q) for q in q_par),
        "dv_ref": jnp.asarray(dv_ref),
        "x": jnp.asarray(_X_SCALED),
        "spline_inv": jnp.asarray(_SPLINE_INV),
        "z_val": jnp.asarray(float(tab["z_val"])),
    }
    return AtomReference(
        symbol=symbol or template.symbol,
        shells=tuple(shells),
        static=tuple(static),
        consts=consts,
        template=template,
        log_r=r,
        v_loc=np.asarray(tab["v_loc"], dtype=np.float64),
        rho_core=np.asarray(tab["rho_core"], dtype=np.float64),
        z_val=float(tab["z_val"]),
        kb_rcut_max=float(max(template.kb_rcut, default=4.0)),
        param_names=tuple(names),
        table_radius=float(table_radius),
        n_table=int(n_table) if n_table is not None else _uniform_table_grid(table_radius, PAO_TABLE_SPACING_BOHR, 2).size,
    )


def _pp_eval(coef: jax.Array, breaks: jax.Array, x: jax.Array) -> jax.Array:
    """Value of a piecewise cubic (SciPy ``PPoly`` coefficients, highest power first) at ``x``."""
    i = jnp.clip(jnp.searchsorted(breaks, x, side="right") - 1, 0, breaks.shape[0] - 2)
    d = x - breaks[i]
    return ((coef[0, i] * d + coef[1, i]) * d + coef[2, i]) * d + coef[3, i]


def _spline_second(y: jax.Array, inv: jax.Array) -> jax.Array:
    """Second derivatives of the natural cubic spline through ``y`` on unit-spaced points."""
    rhs = 6.0 * (y[:-2] - 2.0 * y[1:-1] + y[2:])
    return jnp.concatenate([jnp.zeros(1), inv @ rhs, jnp.zeros(1)])


def _rad_eval(rad: jax.Array, sec: jax.Array, rc: jax.Array, r: jax.Array) -> jax.Array:
    """Radial function given on the scaled grid of ``rc``, at radii ``r`` (zero from ``rc`` on)."""
    inside = r < rc
    t = jnp.log(jnp.where(inside, r, 0.0) / (rc * _BETA) + 1.0) / _A_SCALED
    i = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, _N_SCALED - 1)
    u = t - i
    v = 1.0 - u
    val = v * rad[i] + u * rad[i + 1] + ((v**3 - v) * sec[i] + (u**3 - u) * sec[i + 1]) / 6.0
    return jnp.where(inside, val, 0.0)


def _radial_hamiltonian(
    rc: jax.Array, v0: jax.Array, ri: jax.Array, l_q: int, v_coef: jax.Array, kb_coef: jax.Array, ekb: jax.Array,
    n_kb: int, consts: dict[str, Any], q: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:  # fmt: skip
    """Radial Hamiltonian with soft and charge confinement on the scaled grid of ``rc`` (the finite-difference form of the NumPy generator).

    Returns the matrix, the radii, ``dr/di`` and the confining potential (soft plus charge, Hartree) on the radii.
    ``q`` is ``(Z, lambda, delta)`` of ``pao_generator.charge_confinement_potential``.
    """
    n = _N_SCALED
    x = consts["x"]
    r = rc * x
    w = rc * _A_SCALED * (x + _BETA)  # dr/di
    inner = (r > ri) & (r < rc)
    d_in = jnp.where(inner, r - ri, 1.0)
    d_out = jnp.where(inner, rc - r, 1.0)
    v_conf = jnp.where(inner, v0 / d_out * jnp.exp(-(rc - ri) / d_in), 0.0)
    # charge confinement; r[0] = 0 is not an active point, so delta = 0 needs no guard there
    v_conf = v_conf - 0.5 * q[0] * jnp.exp(-q[1] * r) / jnp.sqrt(jnp.maximum(r**2 + q[2] ** 2, 1e-30))
    v = _pp_eval(v_coef, consts["rb"], r) + v_conf
    inv_sqrt_w = 1.0 / jnp.sqrt(w)
    c = 1.0 / (2.0 * jnp.diff(r))
    r_act = r[1:n]
    diag = 0.5 * l_q * (l_q + 1) / r_act**2 + v[1:n] + (c[:-1] + c[1:]) * inv_sqrt_w[1:n] ** 2
    off = -c[1:-1] * inv_sqrt_w[1 : n - 1] * inv_sqrt_w[2:n]
    h = jnp.diag(diag) + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
    for j in range(n_kb):
        vec = r_act * _pp_eval(kb_coef[j], consts["rb"], r_act) * jnp.sqrt(w[1:n])
        h = h + ekb[j] * jnp.outer(vec, vec)
    return h, r, w, v_conf


def _first_zeta(
    rc: jax.Array, v0: jax.Array, ri: jax.Array, l_q: int, node: int, v_coef: jax.Array, kb_coef: jax.Array,
    ekb: jax.Array, n_kb: int, consts: dict[str, Any], q: jax.Array,
) -> tuple[jax.Array, jax.Array]:  # fmt: skip
    """Confined eigenstate of a shell on its scaled grid, and SIESTA's ``ePAO`` of it.

    ``ePAO`` (``SPLIT`` in atom.F), the energy at which the perturbative polarisation orbital is solved, is the
    eigenvalue without the expectation value of the confinement (soft and charge) and, for an anion, with the
    screening of the pseudopotential's own configuration (D-092).
    """
    n = _N_SCALED
    h, r, w, v_conf = _radial_hamiltonian(rc, v0, ri, l_q, v_coef, kb_coef, ekb, n_kb, consts, q)
    r_act = r[1:n]
    evals, evecs = jnp.linalg.eigh(h)
    u = evecs[:, node] / jnp.sqrt(w[1:n])
    u = u * jnp.sign(u[jnp.argmax(jnp.abs(u))])
    u = u / jnp.sqrt(jnp.sum(u**2 * w[1:n]))
    dv = v_conf[1:n] - _pp_eval(consts["dv_ref"], consts["rb"], r_act)
    e_pao = evals[node] - jnp.sum(u**2 * w[1:n] * dv)
    rad_act = u / r_act
    if l_q == 0:
        r1sq, r2sq = r[1] ** 2, r[2] ** 2
        rad0 = (r2sq * rad_act[0] - r1sq * rad_act[1]) / (r2sq - r1sq)
    else:
        rad0 = jnp.zeros(())
    return jnp.concatenate([rad0[None], rad_act, jnp.zeros(1)]), e_pao


def _polarization(
    rad_par: jax.Array, eps_par: jax.Array, rc: jax.Array, v0: jax.Array, ri: jax.Array, l_pol: int, v_coef: jax.Array,
    kb_coef: jax.Array, ekb: jax.Array, n_kb: int, consts: dict[str, Any], q: jax.Array,
) -> jax.Array:  # fmt: skip
    """Perturbative polarisation orbital of a shell on the shell's scaled grid.

    SIESTA's ``polarization`` (atom.F): the response of the parent orbital to a uniform field, solved at the parent's
    ``ePAO`` (see :func:`_first_zeta`) in the channel ``l + 1`` with the parent's cut-off radius, soft and charge
    confinement. The source is SIESTA's, ``-r u_parent / (dr/di)`` in the symmetric form used here (D-050).
    """
    n = _N_SCALED
    h, r, w, _ = _radial_hamiltonian(rc, v0, ri, l_pol, v_coef, kb_coef, ekb, n_kb, consts, q)
    r_act = r[1:n]
    rhs = -r_act * (r_act * rad_par[1:n]) / w[1:n]
    psi = jnp.linalg.solve(h - eps_par * jnp.eye(n - 1), rhs)
    rad_act = psi / (r_act * jnp.sqrt(w[1:n]))
    rad_act = rad_act * jnp.sign(rad_act[jnp.argmax(jnp.abs(rad_act))])
    rad_act = rad_act / jnp.sqrt(jnp.sum((rad_act * r_act) ** 2 * w[1:n]))
    return jnp.concatenate([jnp.zeros(1), rad_act, jnp.zeros(1)])


def _species_tables_impl(
    theta: jax.Array, consts: dict[str, Any], r_pao: jax.Array, r_unif: jax.Array, r_aux: jax.Array, v_loc_u: jax.Array,
    static: tuple[tuple[int, int, int, int, float, int, int, int], ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:  # fmt: skip
    """Orbital tables on ``r_pao`` and neutral-atom density and potential on ``r_unif`` for the parameters ``theta``.

    ``r_aux`` is ``r_unif`` with ``_NA_SUBDIVISION`` intervals per interval (for the Hartree potential).
    """
    x = consts["x"]
    rows = []
    pol_rows = []
    rho_atm = jnp.zeros_like(r_unif)
    rho_aux = jnp.zeros_like(r_aux)
    max_rc = jnp.zeros(())
    pos = 0
    for i_sh, (_, l_q, n_zeta, node, occ, n_kb, n_pol, n_kb_pol) in enumerate(static):
        rcs = theta[pos : pos + n_zeta]
        v0, ri = theta[pos + n_zeta], theta[pos + n_zeta + 1]
        pos += n_zeta + 2
        rc1 = rcs[0]
        max_rc = jnp.maximum(max_rc, rc1)
        q_sh = consts["q"][i_sh]
        rad, eps = _first_zeta(
            rc1, v0, ri, l_q, node, consts["v"][i_sh], consts["kb"][i_sh], consts["ekb"][i_sh], n_kb, consts, q_sh
        )
        sec = _spline_second(rad, consts["spline_inv"])
        if n_pol:
            rad_p = _polarization(
                rad, eps, rc1, v0, ri, l_q + 1, consts["v_pol"][i_sh], consts["kb_pol"][i_sh], consts["ekb_pol"][i_sh],
                n_kb_pol, consts, q_sh,
            )  # fmt: skip
            pol_rows.append(_rad_eval(rad_p, _spline_second(rad_p, consts["spline_inv"]), rc1, r_pao))

        def phi1(r: jax.Array, rad: jax.Array = rad, sec: jax.Array = sec, rc1: jax.Array = rc1) -> jax.Array:
            return _rad_eval(rad, sec, rc1, r)

        rows.append(phi1(r_pao))
        if occ > 0.0:
            rho_atm = rho_atm + (occ / (4.0 * jnp.pi)) * phi1(r_unif) ** 2
            rho_aux = rho_aux + (occ / (4.0 * jnp.pi)) * phi1(r_aux) ** 2
        for z in range(1, n_zeta):
            # split zeta: phi_1 minus the parabola r^l (c1 r^2 + c2) that matches its value and slope at rc_z (fit_parabola)
            rcz = rcs[z]
            f, df = jax.value_and_grad(lambda q: phi1(q[None])[0])(rcz)
            c1 = 0.5 * (df * rcz - l_q * f) / rcz ** (l_q + 2)
            c2 = f / rcz**l_q - c1 * rcz**2

            def phi_z(r: jax.Array, c1: jax.Array = c1, c2: jax.Array = c2, rcz: jax.Array = rcz, l_q: int = l_q) -> jax.Array:
                return jnp.where(r < rcz, phi1(r) - (c1 * r**2 + c2) * r**l_q, 0.0)

            rz = rcz * x
            wz = rcz * _A_SCALED * (x + _BETA)
            norm2 = jnp.sum((phi_z(rz[1:-1]) * rz[1:-1]) ** 2 * wz[1:-1])
            rows.append(phi_z(r_pao) / jnp.sqrt(norm2))
    # Neutral-atom density of the first-zeta orbitals with the occupations of the neutral atom, and its potential. The
    # trapezoid rule on the table itself carried an error of order h^2 in V_H (21 meV for H2O, D-083); it is evaluated
    # on four times finer points, with Richardson's extrapolation of the trapezoid rule at h and 2 h (order h^4), and
    # read at the table points.
    n_sub = (r_aux.shape[0] - 1) // (r_unif.shape[0] - 1)

    def _trapz(fv: jax.Array) -> jax.Array:
        return 0.5 * (fv[:-1] + fv[1:]) * jnp.diff(r_unif)

    def _cumulative(fv: jax.Array, x: jax.Array) -> jax.Array:
        return jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (fv[:-1] + fv[1:]) * jnp.diff(x))])

    def _richardson(fv: jax.Array) -> jax.Array:
        fine = _cumulative(fv, r_aux)[::2]
        return (4.0 * fine - _cumulative(fv[::2], r_aux[::2])) / 3.0

    q_unif = jnp.sum(_trapz(4.0 * jnp.pi * r_unif**2 * rho_atm))
    rho_na = rho_atm * (consts["z_val"] / q_unif)
    q_in = _richardson(4.0 * jnp.pi * r_aux**2 * rho_aux)
    rho_scale = consts["z_val"] / q_in[-1]
    q_in = q_in * rho_scale
    p_out = _richardson(4.0 * jnp.pi * r_aux * rho_aux) * rho_scale
    t_out = p_out[-1] - p_out
    r_half = r_aux[::2]
    vh_half = jnp.concatenate([t_out[:1], q_in[1:] / r_half[1:] + t_out[1:]])
    vh = vh_half[:: n_sub // 2]
    # V_NA ends at the largest cut-off radius. Beyond it V_H = Z / r exactly, and what is cut is the remainder
    # V_loc + Z / r. A cut at a table point makes the energy jump whenever the radius passes a point (1 meV for the
    # Si fixture, whose remainder is 1e-4 Ha there), so the cut is a taper of fixed width. It is the cubic step
    # 3 t^2 - 2 t^3, with zero slope at both ends, so that the derivative of the energy in the radius is continuous too.
    t_tap = jnp.clip((max_rc - r_unif) / _NA_TAPER_BOHR, 0.0, 1.0)
    v_na = (v_loc_u + vh) * (3.0 - 2.0 * t_tap) * t_tap**2
    # polarisation orbitals follow the valence shells, as in generate_species_from_psml
    return jnp.stack(rows + pol_rows, axis=0), rho_na, v_na


@partial(jax.jit, static_argnames=("static",))
def _species_tables(theta, consts, r_pao, r_unif, r_aux, v_loc_u, *, static):  # type: ignore[no-untyped-def]
    """Compiled :func:`_species_tables_impl`."""
    return _species_tables_impl(theta, consts, r_pao, r_unif, r_aux, v_loc_u, static)


@partial(jax.jit, static_argnames=("static",))
def _species_tables_jac(theta, consts, r_pao, r_unif, r_aux, v_loc_u, *, static):  # type: ignore[no-untyped-def]
    """Forward-mode Jacobian of the tables in ``theta`` at fixed radial grids (last axis is the parameter)."""
    return jax.jacfwd(lambda t: _species_tables_impl(t, consts, r_pao, r_unif, r_aux, v_loc_u, static))(theta)


def _radial_grids(atom: AtomReference, theta: np.ndarray) -> tuple[Any, ...]:
    """Cut-off radii and the uniform grids of the orbital and neutral-atom tables (as in ``generate_species_from_psml``)."""
    rcuts: list[float] = []
    pol_rcuts: list[float] = []
    pos = 0
    for s in atom.shells:
        rcs = [float(v) for v in theta[pos : pos + s.n_zeta]]
        v0, ri = float(theta[pos + s.n_zeta]), float(theta[pos + s.n_zeta + 1])
        pos += s.n_zeta + 2
        if v0 <= 0.0:
            raise ValueError(f"Shell {s.n}{'spdfg'[s.l]} of {atom.symbol}: soft confinement is required, V0 > 0 (D-074).")
        if any(b >= a for a, b in zip(rcs[:-1], rcs[1:], strict=True)) or not 0.0 <= ri < rcs[0]:
            raise ValueError(f"Shell {s.n}{'spdfg'[s.l]} of {atom.symbol}: need rc_1 > rc_2 > ... and 0 <= ri < rc_1.")
        rcuts += rcs
        pol_rcuts += [rcs[0]] * s.n_polarization
    max_rc = max(rcuts)
    rcuts += pol_rcuts
    if max_rc > atom.table_radius:
        raise ValueError(f"{atom.symbol}: cut-off radius {max_rc:.3f} Bohr exceeds the table radius {atom.table_radius} Bohr.")
    # the grids are independent of the parameters; spacings as in generate_species_from_psml (D-083)
    r_pao = np.linspace(0.0, atom.table_radius, atom.n_table)
    r_unif = _uniform_table_grid(max(max(atom.table_radius, atom.kb_rcut_max) + 0.5, 8.0), NA_TABLE_SPACING_BOHR, 401)
    r_aux = np.linspace(0.0, float(r_unif[-1]), _NA_SUBDIVISION * (r_unif.size - 1) + 1)
    r_log = atom.log_r
    v_loc_u = np.where(r_unif <= r_log[-1], _spline_on_support(r_log, atom.v_loc, r_unif), -atom.z_val / np.maximum(r_unif, 1e-12))
    rho_core_u = np.maximum(_spline_on_support(r_log, atom.rho_core, r_unif), 0.0)
    return rcuts, max_rc, r_pao, r_unif, r_aux, v_loc_u, rho_core_u


def continuous_species(
    atom: AtomReference, theta: np.ndarray, with_tangents: bool = False
) -> tuple[SpeciesData, dict[str, np.ndarray] | None]:
    r"""Species tables that are smooth functions of the basis parameters, and optionally their tangents.

    Theory:
        The first zeta of a shell is the eigenstate of the channel potential plus the soft confinement
        :math:`V_0\, e^{-(r_c - r_i)/(r - r_i)}/(r_c - r)` and the shell's fixed charge confinement, with a node at
        :math:`r_c`. A further zeta is
        the first one minus the parabola :math:`r^l (c_1 r^2 + c_2)` that matches it in value and slope at
        its own radius, normalised. A polarisation orbital is the response of the first zeta to a uniform
        field in the channel :math:`l + 1`, with the same radius and confinement, at SIESTA's ``ePAO`` (the
        eigenvalue without the confinement energy). The neutral-atom density
        is that of the first zetas with the occupations of the neutral atom.

    Algorithm:
        The radial equation is solved on the grid :math:`r_i = r_c x_i` with fixed :math:`x_i`, so nothing
        snaps to a grid point when :math:`r_c` changes. Potentials and orbitals are evaluated between grid
        points with cubic splines. The tangents are the forward-mode Jacobian of the tables at fixed radii.

    Parameters:
        atom: The :class:`AtomReference` of the species.
        theta: Parameters, shell after shell as ``(rc_1, ..., rc_nzeta, V0, ri)`` (Bohr, Hartree, Bohr).
            The radial functions are ordered as the valence shells, then the polarisation orbitals.
        with_tangents: Also return the derivatives of the tables.

    Returns:
        ``(species, tangents)``. ``tangents`` is ``None`` or a dictionary with ``pao`` of shape
        ``(n_radial, n_table, n_param)``, ``rho_na`` and ``v_na`` of shape ``(n_r, n_param)``.

    Invariants:
        - Orbitals are normalised and zero from their cut-off radius on.
        - The neutral-atom density integrates to the valence charge.

    SIESTA Mapping:
        Orbital generation of ``atom.F`` with explicit radii and soft confinement, without the grid snapping.
    """
    theta = np.asarray(theta, dtype=np.float64)
    key = (id(atom), theta.tobytes(), with_tangents)
    cached = _SPECIES_CACHE.get(key)
    if cached is not None and cached[0] is atom:
        return cached[1], cached[2]
    rcuts, max_rc, r_pao, r_unif, r_aux, v_loc_u, rho_core_u = _radial_grids(atom, theta)
    args = (jnp.asarray(theta), atom.consts, jnp.asarray(r_pao), jnp.asarray(r_unif), jnp.asarray(r_aux), jnp.asarray(v_loc_u))
    pao, rho_na, v_na = _species_tables(*args, static=atom.static)
    pol = [s for s in atom.shells if s.n_polarization]
    pao_l = tuple(s.l for s in atom.shells for _ in range(s.n_zeta)) + tuple(s.l + 1 for s in pol)
    iz_count: dict[int, int] = {}
    pao_iz = []
    for l_q in pao_l:
        pao_iz.append(iz_count.get(l_q, 0))
        iz_count[l_q] = pao_iz[-1] + 1
    species = dataclasses.replace(
        atom.template,
        symbol=atom.symbol,
        r_grid=jnp.asarray(r_unif),
        v_local=jnp.asarray(v_loc_u),
        v_na=v_na,
        rho_na=rho_na,
        rho_core=jnp.asarray(rho_core_u),
        pao_r=jnp.asarray(r_pao),
        pao_values=pao,
        pao_l=pao_l,
        pao_n=tuple(s.n for s in atom.shells for _ in range(s.n_zeta)) + tuple(s.n for s in pol),
        pao_zeta=tuple(z + 1 for s in atom.shells for z in range(s.n_zeta)) + (1,) * len(pol),
        pao_iz=tuple(pao_iz),
        pao_rcut=tuple(rcuts),
        rcut_na=float(max_rc),
        tau_core=jnp.zeros(r_unif.shape[0], dtype=jnp.float64),
    )
    tangents = None
    if with_tangents:
        d_pao, d_rho, d_v = _species_tables_jac(*args, static=atom.static)
        tangents = {"pao": np.asarray(d_pao), "rho_na": np.asarray(d_rho), "v_na": np.asarray(d_v)}
    if len(_SPECIES_CACHE) >= 16:
        _SPECIES_CACHE.pop(next(iter(_SPECIES_CACHE)))
    _SPECIES_CACHE[key] = (atom, species, tangents)
    return species, tangents


@partial(jax.jit, static_argnames=("mesh_shape",))
def _grid_reference(dm, positions, cell, packed, na_packed, *, mesh_shape):  # type: ignore[no-untyped-def]
    """Density difference ``rho - rho_NA``, its Hartree potential and ``V_NA`` on the mesh, at a fixed density matrix."""
    rho = rhoofd_differentiable(dm, positions, cell, packed, mesh_shape, 1)[0]
    rho_na, v_na, _ = neutral_atom_grid_differentiable(positions, cell, na_packed, mesh_shape)
    v_h, _, _ = GridOps().hartree_potential(rho - rho_na, cell)
    return rho - rho_na, v_h, v_na


@partial(jax.jit, static_argnames=("mesh_shape",))
def _na_tangent_grid_term(delta_rho, v_h, v_na, positions, cell, na_tangent, dvol, *, mesh_shape):  # type: ignore[no-untyped-def]
    """Derivative of ``E_H[rho - rho_NA] + int V_NA (rho - rho_NA)`` along a tangent of the neutral-atom tables."""
    d_rho_na, d_v_na, _ = neutral_atom_grid_differentiable(positions, cell, na_tangent, mesh_shape)
    return dvol * jnp.sum(-(v_h + v_na) * d_rho_na + delta_rho * d_v_na)


class _NeutralAtomDensityPairs:
    r"""Derivative of the exact atomic part :math:`\sum_{I \ne J} W_{IJ}(R_{IJ})` along tangents of the species tables.

    :math:`W_{ab}(R) = \frac{1}{2\pi^2}\int k^2 \hat V_a(k) \hat n_b(k) j_0(kR)\,dk` is bilinear in the neutral-atom
    potential of one species and the atomic density of the other, so its sum over pairs is
    :math:`\frac{1}{2\pi^2}\int k^2 \hat V_a \hat n_b S_{ab}\,dk` with :math:`S_{ab}(k) = \sum_{\text{pairs}} j_0(kR)`.
    The transforms use the quadratures of ``jsiesta_na_density_table`` (trapezoid rule on the radial grid and on 8001
    wavevectors up to 80 / Bohr); the pair sums are evaluated at the distances themselves, not through the spline of
    :math:`W` on 1201 points that the energy uses.
    """

    def __init__(self, structure: Structure, species: tuple[SpeciesData, ...]) -> None:
        self.k = np.linspace(0.0, 80.0, 8001)
        self.species = species
        cell = np.asarray(structure.cell, dtype=np.float64)
        pos = np.asarray(structure.positions, dtype=np.float64)
        sp_of_atom = np.asarray(structure.species_indices, dtype=np.int64)
        n_sp = len(species)
        rc_w = {(a, b): neutral_atom_density_two_center(species[a], species[b])[1] for a in range(n_sp) for b in range(n_sp)}
        inv_cell = np.linalg.inv(cell)
        half = [int(np.ceil(max(rc_w.values()) * np.linalg.norm(inv_cell[ax]))) + 1 if structure.pbc[ax] else 0 for ax in range(3)]
        shifts = np.array(
            [(s0, s1, s2) for s0 in range(-half[0], half[0] + 1) for s1 in range(-half[1], half[1] + 1) for s2 in range(-half[2], half[2] + 1)],
            dtype=np.float64,
        )  # fmt: skip
        t_vecs = shifts @ cell.T
        # distances of the pairs (atom I of species a carries V_NA, atom J of species b the density), as in the energy
        dists: dict[tuple[int, int], list[np.ndarray]] = {key: [] for key in rc_w}
        for ia in range(structure.n_atoms):
            d_all = np.linalg.norm((pos[:, None, :] + t_vecs[None, :, :]) - pos[ia][None, None, :], axis=2)
            for b in range(n_sp):
                a = int(sp_of_atom[ia])
                sel = (d_all > 1e-8) & (d_all < rc_w[(a, b)]) & (sp_of_atom == b)[:, None]
                dists[(a, b)].append(d_all[sel])
        self.structure_factor = {}
        for key, parts in dists.items():
            d = np.concatenate(parts) if parts else np.zeros(0)
            s_k = np.zeros_like(self.k)
            for chunk in np.array_split(d, max(1, d.size // 256)):
                s_k += np.sum(np.sinc(np.outer(self.k, chunk) / np.pi), axis=1)
            self.structure_factor[key] = s_k
        self._kernels: dict[bytes, np.ndarray] = {}
        self.v_hat = [self.transform(sp.r_grid, sp.v_na) for sp in species]
        self.n_hat = [self.transform(sp.r_grid, sp.rho_na) for sp in species]

    def transform(self, r: Any, f: Any) -> np.ndarray:
        """Radial Fourier transform ``4 pi int r^2 f(r) j0(k r) dr`` by the trapezoid rule on the grid ``r``."""
        r = np.asarray(r, dtype=np.float64)
        kern = self._kernels.get(r.tobytes())
        if kern is None:
            w = np.zeros_like(r)
            w[1:] += 0.5 * np.diff(r)
            w[:-1] += 0.5 * np.diff(r)
            kern = 4.0 * np.pi * np.sinc(np.outer(self.k, r) / np.pi) * (w * r**2)[None, :]
            self._kernels[r.tobytes()] = kern
        return kern @ np.asarray(f, dtype=np.float64)

    def derivative(self, i_sp: int, d_rho: np.ndarray, d_v: np.ndarray) -> float:
        """Derivative (Ha per unit of the parameter) along the tangent ``(d_rho, d_v)`` of the tables of species ``i_sp``."""
        r = self.species[i_sp].r_grid
        dv_hat, dn_hat = self.transform(r, d_v), self.transform(r, d_rho)
        total = np.zeros_like(self.k)
        for b in range(len(self.species)):
            total += dv_hat * self.n_hat[b] * self.structure_factor[(i_sp, b)]
            total += self.v_hat[b] * dn_hat * self.structure_factor[(b, i_sp)]
        return float(np.trapezoid(self.k**2 * total, self.k) / (2.0 * np.pi**2))


def _tangent_onsite_kinetic(tc_x: Any, basis_x: Any, pat_x: Any, n_radial: tuple[int, ...]) -> Any:
    """On-site kinetic elements between a tangent and an orbital with the tangent's open end (``vanishes=False``).

    The evaluator treats every radial function as an orbital, zero at its radius. A tangent along that radius is
    :math:`-R'(r_c)` there; :func:`onsite_kinetic_radial` with ``vanishes=False`` for it adds the end term that carries
    the derivative of the upper limit of the on-site integral. ``n_radial[s]`` is the number of orbitals (not tangents)
    of species ``s``; radial functions from that index on are tangents.
    """
    src, dst = np.asarray(pat_x.src_orb), np.asarray(pat_x.dst_unit_orb)
    vec = np.asarray(pat_x.edge_vectors, dtype=np.float64)
    o_sp, o_sh, o_l, o_m, o_atom = (np.asarray(getattr(basis_x, a)) for a in ("orb_species", "orb_shell", "orb_l", "orb_m", "orb_atom"))
    tan = o_sh >= np.asarray(n_radial)[o_sp]
    sel = np.nonzero(
        (np.einsum("ea,ea->e", vec, vec) == 0.0) & (o_atom[src] == o_atom[dst]) & (tan[src] ^ tan[dst])
        & (o_l[src] == o_l[dst]) & (o_m[src] == o_m[dst])
    )[0]  # fmt: skip
    if sel.size == 0:
        return tc_x
    kinetic = np.array(tc_x.kinetic, dtype=np.float64)
    values: dict[tuple[int, int, int], float | None] = {}
    for e in sel:
        i, j = int(src[e]), int(dst[e])
        key = (int(o_sp[i]), int(o_sh[i]), int(o_sh[j]))
        if key not in values:
            sp = basis_x.species[key[0]]
            vals = np.asarray(sp.pao_values, dtype=np.float64)
            values[key] = onsite_kinetic_radial(
                float(sp.pao_r[-1]), float(sp.pao_rcut[key[1]]), float(sp.pao_rcut[key[2]]), int(o_l[i]), vals[key[1]],
                vals[key[2]], vanishes_a=not bool(tan[i]), vanishes_b=not bool(tan[j]),
            )  # fmt: skip
        value = values[key]
        if value is not None:
            kinetic[e] = value
    return dataclasses.replace(tc_x, kinetic=jnp.asarray(kinetic))


def _edge_keys(src: np.ndarray, dst: np.ndarray, shifts: np.ndarray, n_orb: int) -> np.ndarray:
    """One integer per matrix element ``(src, dst, cell shift)``."""
    code = ((shifts[:, 0] + 512) * 1024 + (shifts[:, 1] + 512)) * 1024 + (shifts[:, 2] + 512)
    return (src.astype(np.int64) * n_orb + dst.astype(np.int64)) * (1024**3) + code.astype(np.int64)


def basis_enthalpy_and_gradient(
    structure: Structure,
    atoms: dict[str, AtomReference],
    thetas: dict[str, np.ndarray],
    kmesh: KPointMesh,
    config: SCFConfig,
    pressure_gpa: float = 0.0,
    mesh_shape: tuple[int, int, int] | None = None,
    compute_gradient: bool = True,
    timings_out: dict[str, float] | None = None,
) -> tuple[float, dict[str, np.ndarray], dict[str, Any]]:
    r"""Basis enthalpy of one structure and its analytic gradient in the basis parameters.

    Theory:
        :math:`H = E_{\text{KS}} + P V_{\text{basis}}`. The gradient of :math:`E_{\text{KS}}` is taken at
        the converged density matrix and energy-weighted density matrix (module docstring); the volume
        term is :math:`4\pi P r_c^2` per radial function and atom.

    Algorithm:
        1. Species from :func:`continuous_species`, SCF, post-SCF energy.
        2. Tangents of the radial functions; every non-zero tangent becomes an extra radial function
           of its species with the cut-off radius of its orbital.
        3. Overlap, kinetic and Kleinman-Bylander matrices and the grid Hamiltonian of the converged
           density in the extended basis (one build, no SCF); contraction of the tangent-orbital
           elements with the density matrices.
        4. Neutral-atom terms. The mesh part uses the neutral-atom kernel with the tangent tables
           (it is linear in them). Of the pair part, the atomic density in the neutral-atom potentials of
           the other atoms is bilinear in the tables and is summed in reciprocal space; the screened
           ion-ion energy and the one-centre constant, quadratic in the tables, are a central difference.

    Parameters:
        structure: The crystal.
        atoms: :class:`AtomReference` per species label.
        thetas: Parameter vector per species label (see :func:`continuous_species`).
        kmesh: k-point mesh.
        config: SCF settings. ``nspin = 1``, LDA or GGA, no symmetry, no dispersion.
        pressure_gpa: Basis pressure in GPa.
        mesh_shape: Real-space mesh; from the mesh cut-off by default.
        compute_gradient: When ``False`` only the SCF and the enthalpy are computed.
        timings_out: Optional dictionary filled with wall times in seconds (``scf``, ``tangents``,
            ``extended_matrices``, ``neutral_atom``, ``total``).

    Returns:
        ``(enthalpy_ev, gradient, details)``. ``gradient[label]`` is in eV per unit of the parameter
        (Bohr for radii, Hartree for :math:`V_0`). ``details`` has ``energy_ev``, ``volume_bohr3``,
        ``scf_state``, ``n_orb`` and ``n_orb_extended``.

    Invariants:
        - The gradient equals the derivative of the returned enthalpy up to the convergence of the SCF.

    SIESTA Mapping:
        ``basis_enthalpy.f90`` for the value; no counterpart for the gradient.
    """
    if config.nspin != 1 or config.use_symmetry or config.dispersion.upper() not in ("", "NONE"):
        raise NotImplementedError("The basis gradient is implemented for nspin = 1 without symmetry and dispersion.")
    if LibxcFFIEvaluator(config.xc_functional).is_mgga or exact_exchange_spec(config.xc_functional).is_hybrid:
        raise NotImplementedError("The basis gradient is implemented for LDA and GGA functionals.")
    t_start = time.perf_counter()
    labels = tuple(structure.species_labels)
    if mesh_shape is None:
        mesh_shape = choose_mesh_dimensions(
            structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion, mesh_subdivisions=config.mesh_subdivisions
        )
    mesh_static = (int(mesh_shape[0]), int(mesh_shape[1]), int(mesh_shape[2]))
    loader, tc_eval = PSMLBasisLoader(), TwoCenterEvaluator()

    t0 = time.perf_counter()
    sp_ref: dict[str, SpeciesData] = {}
    tangents: dict[str, dict[str, np.ndarray]] = {}
    for lbl in labels:
        sp, tan = continuous_species(atoms[lbl], thetas[lbl], with_tangents=compute_gradient)
        sp_ref[lbl] = sp
        if tan is not None:
            tangents[lbl] = tan
    t_tan = time.perf_counter() - t0

    t0 = time.perf_counter()
    basis = loader.build_basis(structure, sp_ref, include_soc_projectors=False)
    pat = build_sparse_pattern(structure, basis)
    tc = tc_eval.evaluate(structure, basis, pat, config)
    st, _ = run_scf(structure, basis, pat, tc, kmesh, config, mesh_shape=mesh_shape)
    obs = StaticObservableEvaluator().evaluate(
        structure, basis, pat, tc, kmesh, st, config, mesh_shape=mesh_shape, compute_forces_stress=False
    )
    e_ha = float(obs.final_post_scf_free_e_ha)
    t_scf = time.perf_counter() - t0

    n_atoms_of = {lbl: sum(1 for s in structure.species_indices if labels[s] == lbl) for lbl in labels}
    volume = sum(n_atoms_of[lbl] * sum(4.0 * np.pi / 3.0 * rc**3 for rc in sp_ref[lbl].pao_rcut) for lbl in labels)
    p_ev = pressure_gpa * _EV_PER_BOHR3_PER_GPA
    enthalpy = e_ha * HARTREE_TO_EV + p_ev * volume
    details: dict[str, Any] = {
        "energy_ev": e_ha * HARTREE_TO_EV, "volume_bohr3": volume, "scf_state": st, "n_orb": basis.n_orb,
        "n_orb_extended": basis.n_orb,
    }  # fmt: skip
    if not compute_gradient:
        if timings_out is not None:
            timings_out.update({"scf": t_scf, "tangents": t_tan, "total": time.perf_counter() - t_start})
        return enthalpy, {}, details

    # ---- extended basis: every non-zero tangent is one more radial function of its species ----
    t0 = time.perf_counter()
    offsets, n_par = {}, 0
    for lbl in labels:
        offsets[lbl] = n_par
        n_par += len(atoms[lbl].param_names)
    sp_ext: dict[str, SpeciesData] = {}
    tangent_of: dict[str, list[tuple[int, int]]] = {}  # per species: (radial function, parameter) of each extra one
    for lbl in labels:
        sp, d_pao = sp_ref[lbl], tangents[lbl]["pao"]
        extra = [(o, k) for o in range(d_pao.shape[0]) for k in range(d_pao.shape[2]) if np.any(d_pao[o, :, k] != 0.0)]
        tangent_of[lbl] = extra
        iz_next = {l_q: 1 + max(iz for iz, lq in zip(sp.pao_iz, sp.pao_l, strict=True) if lq == l_q) for l_q in set(sp.pao_l)}
        ext_iz = []
        for o, _ in extra:
            ext_iz.append(iz_next[sp.pao_l[o]])
            iz_next[sp.pao_l[o]] += 1
        sp_ext[lbl] = dataclasses.replace(
            sp,
            pao_values=jnp.concatenate([sp.pao_values, jnp.asarray(np.stack([d_pao[o, :, k] for o, k in extra]))], axis=0),
            pao_l=sp.pao_l + tuple(sp.pao_l[o] for o, _ in extra),
            pao_n=sp.pao_n + tuple(sp.pao_n[o] for o, _ in extra),
            pao_zeta=sp.pao_zeta + tuple(100 + j for j in range(len(extra))),
            pao_iz=sp.pao_iz + tuple(ext_iz),
            pao_rcut=sp.pao_rcut + tuple(sp.pao_rcut[o] for o, _ in extra),
        )
    basis_x = loader.build_basis(structure, sp_ext, include_soc_projectors=False)
    pat_x = build_sparse_pattern(structure, basis_x)
    tc_x = tc_eval.evaluate(structure, basis_x, pat_x, config)
    tc_x = _tangent_onsite_kinetic(tc_x, basis_x, pat_x, tuple(len(sp_ref[lbl].pao_l) for lbl in labels))

    # parent orbital and parameter of every orbital of the extended basis
    orb_index = {(a, s, m): i for i, (a, s, m) in enumerate(zip(basis.orb_atom, basis.orb_shell, basis.orb_m, strict=True))}
    parent = np.empty(basis_x.n_orb, dtype=np.int64)
    par_of = np.full(basis_x.n_orb, -1, dtype=np.int64)
    for i, (a, s_idx, sh, m) in enumerate(zip(basis_x.orb_atom, basis_x.orb_species, basis_x.orb_shell, basis_x.orb_m, strict=True)):
        lbl = labels[s_idx]
        n_rad = len(sp_ref[lbl].pao_l)
        if sh < n_rad:
            parent[i] = orb_index[(a, sh, m)]
        else:
            o, k = tangent_of[lbl][sh - n_rad]
            parent[i] = orb_index[(a, o, m)]
            par_of[i] = offsets[lbl] + k
    src_x, dst_x = np.asarray(pat_x.src_orb), np.asarray(pat_x.dst_unit_orb)
    shift_x = np.asarray(pat_x.cell_shifts)[np.asarray(pat_x.edge_cell_idx)]
    keys_ref = _edge_keys(
        np.asarray(pat.src_orb), np.asarray(pat.dst_unit_orb), np.asarray(pat.cell_shifts)[np.asarray(pat.edge_cell_idx)], basis.n_orb
    )
    order = np.argsort(keys_ref)
    keys_par = _edge_keys(parent[src_x], parent[dst_x], shift_x, basis.n_orb)
    loc = np.clip(np.searchsorted(keys_ref[order], keys_par), 0, keys_ref.size - 1)
    found = keys_ref[order][loc] == keys_par
    ref_edge = order[loc]
    both_ref = (par_of[src_x] < 0) & (par_of[dst_x] < 0)
    one_tan = (par_of[src_x] >= 0) ^ (par_of[dst_x] >= 0)
    if not (np.all(found[both_ref]) and np.all(found[one_tan]) and int(both_ref.sum()) == keys_ref.size):
        raise RuntimeError("The matrix elements of the extended basis do not map onto those of the basis.")

    dm = np.real(np.asarray(st.dm_out))[0]
    edm = np.real(np.asarray(st.edm_out))[0]
    dm_x = np.zeros((1, src_x.size), dtype=np.float64)
    dm_x[0, both_ref] = dm[ref_edge[both_ref]]

    n1, n2, n3 = mesh_static
    dvol = jnp.asarray(float(structure.volume) / float(n1 * n2 * n3), dtype=jnp.float64)
    na_packed = _pack_na_buffers(structure, basis)
    rho_na_g, v_na_g, rho_core_g = neutral_atom_grid_differentiable(structure.positions, structure.cell, na_packed, mesh_static)
    h_grid = _grid_hamiltonian_and_energies(
        jnp.asarray(dm_x), structure.positions, structure.cell, _pack_basis_grid_buffers(basis_x, pat_x), rho_na_g, v_na_g,
        rho_core_g, None, dvol, mesh_shape=mesh_static, nspin=1, xc_functional=config.xc_functional, use_rvv10=False,
        n_edges=int(src_x.size), sym=None, sym_arrays=None,
    )[0]  # fmt: skip
    h_x = np.asarray(build_h0_sparse(tc_x, 1)[0] + h_grid[0])
    s_x = np.asarray(tc_x.overlap)
    k_edge = np.where(par_of[src_x] >= 0, par_of[src_x], par_of[dst_x])[one_tan]
    contrib = dm[ref_edge[one_tan]] * h_x[one_tan] - edm[ref_edge[one_tan]] * s_x[one_tan]
    grad_ha = np.bincount(k_edge, weights=contrib, minlength=n_par)
    parts = {"orbital": grad_ha.copy(), "na_mesh": np.zeros(n_par), "na_pair": np.zeros(n_par)}
    t_ext = time.perf_counter() - t0

    # ---- neutral-atom reference: mesh terms (linear in the tables) and pair terms (quadratic) ----
    t0 = time.perf_counter()
    delta_rho, v_h, _ = _grid_reference(
        jnp.asarray(dm[None, :]), structure.positions, structure.cell, _pack_basis_grid_buffers(basis, pat), na_packed,
        mesh_shape=mesh_static,
    )  # fmt: skip
    eps = 2.0e-3
    w_pairs = _NeutralAtomDensityPairs(structure, basis.species)
    for i_sp, lbl in enumerate(labels):
        d_rho, d_v = tangents[lbl]["rho_na"], tangents[lbl]["v_na"]
        for k in range(d_rho.shape[1]):
            if not (np.any(d_rho[:, k] != 0.0) or np.any(d_v[:, k] != 0.0)):
                continue
            na_tan = dict(na_packed)
            na_tan["sp_rho_na"] = jnp.zeros_like(na_packed["sp_rho_na"]).at[i_sp].set(jnp.asarray(d_rho[:, k]))
            na_tan["sp_v_na"] = jnp.zeros_like(na_packed["sp_v_na"]).at[i_sp].set(jnp.asarray(d_v[:, k]))
            na_tan["sp_rho_core"] = jnp.zeros_like(na_packed["sp_rho_core"])
            g_mesh = float(
                _na_tangent_grid_term(delta_rho, v_h, v_na_g, structure.positions, structure.cell, na_tan, dvol, mesh_shape=mesh_static)
            )
            e_pm = []
            for sign in (1.0, -1.0):
                sp_k = dataclasses.replace(
                    sp_ref[lbl],
                    rho_na=sp_ref[lbl].rho_na + sign * eps * jnp.asarray(d_rho[:, k]),
                    v_na=sp_ref[lbl].v_na + sign * eps * jnp.asarray(d_v[:, k]),
                )
                species_k = tuple(sp_k if j == i_sp else s for j, s in enumerate(basis.species))
                e_pm.append(_neutral_atom_pair_terms(structure, dataclasses.replace(basis, species=species_k), density_part=False)[0])
            g_pair = (e_pm[0] - e_pm[1]) / (2.0 * eps) + w_pairs.derivative(i_sp, d_rho[:, k], d_v[:, k])
            grad_ha[offsets[lbl] + k] += g_mesh + g_pair
            parts["na_mesh"][offsets[lbl] + k] = g_mesh
            parts["na_pair"][offsets[lbl] + k] = g_pair
    t_na = time.perf_counter() - t0

    gradient: dict[str, np.ndarray] = {}
    for lbl in labels:
        g = grad_ha[offsets[lbl] : offsets[lbl] + len(atoms[lbl].param_names)] * HARTREE_TO_EV
        pos = 0
        for s in atoms[lbl].shells:
            for z in range(s.n_zeta):
                n_rad = 1 + (s.n_polarization if z == 0 else 0)  # a polarisation orbital has the first radius of its shell
                g[pos + z] += n_rad * p_ev * n_atoms_of[lbl] * 4.0 * np.pi * float(thetas[lbl][pos + z]) ** 2
            pos += s.n_zeta + 2
        gradient[lbl] = g
    details["n_orb_extended"] = basis_x.n_orb
    details["gradient_parts_ha"] = parts
    if timings_out is not None:
        timings_out.update(
            {"scf": t_scf, "tangents": t_tan, "extended_matrices": t_ext, "neutral_atom": t_na, "total": time.perf_counter() - t_start}
        )
    return enthalpy, gradient, details


__all__ = [
    "AtomReference",
    "ContinuousShell",
    "atom_reference",
    "basis_enthalpy_and_gradient",
    "continuous_species",
]
