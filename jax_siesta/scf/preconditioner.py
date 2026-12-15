r"""Kerker preconditioning of the mesh potential for Hamiltonian mixing (long-wavelength charge sloshing).

Theory:
    In a metal a change :math:`\delta v(\mathbf q)` of the input potential changes the density by
    :math:`\chi_0 \delta v \approx -(q_0^2 / 4\pi)\,\delta v` (Thomas-Fermi screening wavevector :math:`q_0`), and the
    output Hartree potential by :math:`(4\pi/q^2)\chi_0\,\delta v = -(q_0^2/q^2)\,\delta v`. The Jacobian of the
    fixed-point map :math:`v \mapsto v_{\text{out}}[v]` has eigenvalues :math:`-q_0^2/q^2`, which diverge for the
    long wavelengths of a long cell: a mixer with one weight for all wavevectors must use a weight of order
    :math:`q_{\min}^2/q_0^2` and needs a number of iterations that grows with the square of the cell length (charge
    sloshing). The Newton step for this model is

    .. math::
        v_{\text{next}} = v_{\text{in}} + P(q)\,(v_{\text{out}} - v_{\text{in}}),\qquad
        P(q) = \frac{q^2 + q_1^2}{q^2 + q_0^2},

    the Kerker preconditioner (G. Kerker, Phys. Rev. B 23, 3082 (1981)) written for the potential residual. With
    :math:`q_1 = 0` it is the plain Kerker filter; a non-zero :math:`q_1 = q_0 \sqrt{p_{\min}}` keeps a fraction
    :math:`p_{\min}` of the longest wavelengths, which an insulator or the vacuum of a slab needs (there
    :math:`\chi_0 \propto -q^2` and the plain filter would stall them). The constant (:math:`\mathbf q = 0`)
    component of the potential has no effect on the density matrix and is mixed with :math:`P = 1`.

    In jsiesta the mesh part of the Hamiltonian is :math:`H_{\text{grid}} = \mathcal P_{\text{sym}}\,
    V_{\text{mat}}[v]` with the effective potential :math:`v = V_{\text{NA}} + V_H[\delta\rho] + V_{xc}[\rho]` on the
    mesh, and :math:`H = H_0 + H_{\text{grid}}`. With ``SCFConfig.kerker_q0sq_ry > 0`` the driver mixes :math:`v`
    itself (Pulay or Broyden over the mesh residuals :math:`v_{\text{out}} - v_{\text{in}}`, weight ``w``), applies
    :math:`P` to the charge channel of the residual step, and builds the next input Hamiltonian as
    :math:`H_0 + \mathcal P_{\text{sym}} V_{\text{mat}}[v_{\text{next}}]`. Because :math:`V_{\text{mat}}` is linear
    this is the same space of Hamiltonians the default Hamiltonian mixing explores; only the step differs.

Algorithm:
    ``kerker_filter`` tabulates :math:`P` on the ``rfftn`` grid of the mesh from the cell (a traced argument, so one
    compilation serves every geometry with the same mesh); ``apply_kerker`` filters a flat mesh field by
    ``rfftn``, multiplication and ``irfftn``.

Invariants:
    - :math:`0 < P(q) \le 1`, :math:`P(0) = 1`, :math:`P \to 1` for :math:`q \gg q_0`; :math:`P` is real and even in
      :math:`\mathbf q`, so a real field stays real and a symmetric one symmetric.
    - The fixed point is unchanged: :math:`P` is invertible, so the preconditioned iteration stops only where
      :math:`v_{\text{out}} = v_{\text{in}}`.

SIESTA Mapping:
    SIESTA applies a Kerker filter only to charge-density mixing (``SCF.Mix charge`` with ``SCF.Kerker.q0sq``);
    it has no preconditioner for its density-matrix or Hamiltonian mixing. jsiesta's keyword is
    ``JSiesta.Mix.Kerker.q0sq`` with SIESTA's unit convention (an energy: :math:`q^2` in Bohr\ :sup:`-2` is
    :math:`\hbar^2 q^2/2m` in Ry).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jax_siesta.grid.mesh import reciprocal_grid_vectors

#: Mixing weight used with the Kerker filter when ``SCFConfig.mix_weight`` is not given. The automatic weight of
#: ``recommend_scf_defaults`` (0.06 to 0.13 on the benchmark of D-084) is chosen to damp the longest wavelength and
#: is far too small once the filter does that (q0^2 1 Ry with weight 0.09 took 87 iterations on an 8-layer Si(001)
#: slab, against 15 without the filter; 0.7 with q0^2 0.3 Ry was the best pair measured).
KERKER_MIX_WEIGHT = 0.7


def kerker_filter(
    cell: jax.Array, mesh_shape: tuple[int, int, int], q0sq: float | jax.Array, floor: float | jax.Array = 0.0
) -> jax.Array:
    r"""Kerker factor :math:`P(q) = (q^2 + p_{\min} q_0^2)/(q^2 + q_0^2)` on the ``rfftn`` grid of a mesh.

    Theory:
        Newton step of the Thomas-Fermi model of screening for the potential residual (module docstring);
        :math:`p_{\min}` is the factor kept at the longest wavelengths.

    Algorithm:
        :math:`|\mathbf G|^2` from ``jax_siesta.grid.mesh.reciprocal_grid_vectors``; the
        :math:`\mathbf G = 0` entry is set to 1.

    Parameters:
        cell: Lattice vectors as columns ``(3, 3)``, Bohr.
        mesh_shape: Mesh ``(n1, n2, n3)``.
        q0sq: :math:`q_0^2` in Bohr\ :sup:`-2` (numerically the energy :math:`\hbar^2 q_0^2/2m` in Ry), > 0.
        floor: :math:`p_{\min}` in ``[0, 1)``.

    Returns:
        Real array ``(n1, n2, n3 // 2 + 1)``.

    Invariants:
        Values in ``[floor, 1]`` (up to rounding) and exactly 1 at :math:`\mathbf G = 0`.

    SIESTA Mapping:
        The factor of SIESTA's charge mixing with ``SCF.Kerker.q0sq`` (there with ``floor = 0``).
    """
    _, g2 = reciprocal_grid_vectors(mesh_shape, cell)
    p = (g2 + floor * q0sq) / (g2 + q0sq)
    return p.at[0, 0, 0].set(1.0)


def apply_kerker(field: jax.Array, filt: jax.Array, mesh_shape: tuple[int, int, int]) -> jax.Array:
    r"""Apply a filter tabulated on the ``rfftn`` grid to a real field stored flat on the mesh.

    Theory:
        Multiplication in reciprocal space, :math:`(P f)(\mathbf r) = \mathcal F^{-1}[P(\mathbf G) \hat f(\mathbf G)]`.

    Algorithm:
        ``rfftn`` of the reshaped field, product with ``filt``, ``irfftn`` back to the mesh shape, flattened. Leading
        dimensions of ``field`` are batch dimensions.

    Parameters:
        field: Real array ``(..., n1 * n2 * n3)``.
        filt: Filter ``(n1, n2, n3 // 2 + 1)`` (``kerker_filter``).
        mesh_shape: Mesh ``(n1, n2, n3)``.

    Returns:
        Filtered field with the shape of ``field``.

    Invariants:
        Linear; the identity when ``filt`` is 1 everywhere (to rounding).

    SIESTA Mapping:
        The Kerker step of SIESTA's charge mixing (``SCF.Mix charge``).
    """
    lead = field.shape[:-1]
    grid = field.reshape((*lead, *mesh_shape))
    out = jnp.fft.irfftn(jnp.fft.rfftn(grid, axes=(-3, -2, -1)) * filt, s=mesh_shape, axes=(-3, -2, -1))
    return out.reshape(field.shape).astype(field.dtype)


__all__ = ["KERKER_MIX_WEIGHT", "apply_kerker", "kerker_filter"]
