r"""Static independent-particle polarisation and RPA dielectric matrix in a plane-wave product basis.

Theory:
    With Bloch states :math:`\psi_{n\mathbf{k}}`, energies :math:`\varepsilon_{n\mathbf{k}}` and occupations
    :math:`f_{n\mathbf{k}}` (per spin, between 0 and 1), cell volume :math:`V` and spin degeneracy :math:`g_s`,

    .. math::

        P_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) = \frac{g_s}{N_k V} \sum_{\mathbf{k}} \sum_{nm} \frac{f_{n\mathbf{k}} - f_{m\mathbf{k}+\mathbf{q}}}{\varepsilon_{n\mathbf{k}} - \varepsilon_{m\mathbf{k}+\mathbf{q}}}\, M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G})^*\, M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G}'),

    at zero frequency, with the matrix elements :math:`M` of ``jax_siesta.downfold.planewaves``. The symmetrised
    RPA dielectric matrix is

    .. math::

        \tilde\epsilon_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) = \delta_{\mathbf{G}\mathbf{G}'} - \frac{4\pi}{|\mathbf{q}+\mathbf{G}|\,|\mathbf{q}+\mathbf{G}'|}\, P_{\mathbf{G}\mathbf{G}'}(\mathbf{q}),

    and the macroscopic dielectric constant is :math:`1/\tilde\epsilon^{-1}_{\mathbf{0}\mathbf{0}}(\mathbf{q}\to 0)`
    (with local fields) or :math:`\tilde\epsilon_{\mathbf{0}\mathbf{0}}(\mathbf{q}\to 0)` (without).

Algorithm:
    States on a uniform mesh of the full Brillouin zone from one diagonalisation; for a wavevector of the mesh the
    states at :math:`\mathbf{k}+\mathbf{q}` are those of another mesh point, otherwise (the small wavevector used
    for the long wavelength limit) they are diagonalised at the shifted points. The matrix elements come from the
    Bloch states on the real-space mesh and one Fourier transform per pair of states.

Invariants:
    - :math:`P(\mathbf{q})` is Hermitian and negative semi-definite.
    - With time-reversal symmetry the transitions from empty to occupied states equal those from occupied to empty
      ones, so only the latter are computed.

SIESTA Mapping:
    None in SIESTA. The screening step of GW codes (``optdriver 3`` in ABINIT) computes the same matrices.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from jax_siesta.core.types import SparsePattern, Structure
from jax_siesta.downfold.planewaves import PlaneWaveMatrices, pair_matrix_elements_from_mesh, uniform_kmesh
from jax_siesta.observables.bands import band_states

__all__ = ["StaticResponse", "coulomb_kernel", "layer_geometry", "inverse_dielectric_matrix", "symmetrised_dielectric_matrix"]

_OCC_TOL = 1e-10


def _fermi(energies: np.ndarray, fermi_level_ha: float, temperature_ha: float) -> np.ndarray:
    """Fermi-Dirac occupations per spin in ``[0, 1]``; a step function at zero temperature."""
    if temperature_ha <= 0.0:
        return (energies < fermi_level_ha).astype(np.float64)
    x = np.clip((energies - fermi_level_ha) / temperature_ha, -60.0, 60.0)
    return np.asarray(1.0 / (1.0 + np.exp(x)))


class StaticResponse:
    r"""Static polarisation of the Kohn-Sham states of a converged Hamiltonian on a uniform k-mesh.

    Theory:
        See the module docstring. The occupations are Fermi-Dirac at the given Fermi level and temperature; for
        two states of equal energy the weight is the derivative of the occupation (the intraband limit).

    Algorithm:
        The constructor diagonalises the Hamiltonian on the Gamma-centred mesh ``k_divisions``. ``polarisation``
        loops over the k-points, evaluates the partially or fully occupied states at :math:`\mathbf{k}` and the
        partially occupied or empty states at :math:`\mathbf{k}+\mathbf{q}` on the real-space mesh and accumulates
        the weighted products of their plane-wave matrix elements.

    Parameters:
        structure: Atomic structure.
        planewaves: ``PlaneWaveMatrices`` of the structure, basis, pattern and real-space mesh.
        pattern: Sparse pattern of the matrices.
        h_sparse: Hamiltonian of one spin channel on the pattern ``(n_edges,)``, Hartree.
        overlap: Overlap on the pattern ``(n_edges,)``.
        k_divisions: Divisions of the Gamma-centred k-mesh.
        fermi_level_ha: Fermi level in Hartree.
        temperature_ha: Electronic temperature in Hartree (zero for a step function).
        spin_degeneracy: 2 for a spin-unpolarised calculation, 1 for one channel of a spin-polarised one.
        state_transform: Optional function ``(k_frac, energies, coefficients) -> (energies, coefficients)`` applied
            to the states of every k-point after the diagonalisation, for example ``Disentanglement.states``. The
            occupations follow the transformed energies at the same Fermi level.

    Invariants:
        The polarisation does not depend on the phases of the eigenvectors nor on the basis chosen inside a
        degenerate subspace.

    SIESTA Mapping:
        None in SIESTA.
    """

    def __init__(
        self,
        structure: Structure,
        planewaves: PlaneWaveMatrices,
        pattern: SparsePattern,
        h_sparse: Any,
        overlap: Any,
        k_divisions: tuple[int, int, int],
        fermi_level_ha: float,
        temperature_ha: float = 0.0,
        spin_degeneracy: float = 2.0,
        state_transform: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.planewaves = planewaves
        self.pattern = pattern
        self.cell = np.asarray(structure.cell, dtype=np.float64)
        self.recip = 2.0 * np.pi * np.linalg.inv(self.cell).T
        self.volume = float(abs(np.linalg.det(self.cell)))
        self.k_divisions = (int(k_divisions[0]), int(k_divisions[1]), int(k_divisions[2]))
        self.kpoints = uniform_kmesh(self.k_divisions)
        self.fermi_level_ha = float(fermi_level_ha)
        self.temperature_ha = float(temperature_ha)
        self.spin_degeneracy = float(spin_degeneracy)
        self._h = np.asarray(h_sparse, dtype=np.float64).reshape(1, -1)
        self._s = np.asarray(overlap, dtype=np.float64)
        self._transform = state_transform
        energies, coeffs = band_states(self._h, self._s, pattern, self.kpoints, 1)
        self.energies, self.coefficients = self._transformed(self.kpoints, energies[0], coeffs[0])
        self.occupations = _fermi(self.energies, self.fermi_level_ha, self.temperature_ha)
        # Centre of each orbital pair (row orbital in the home cell), for the overlap correction.
        positions = np.asarray(structure.positions, dtype=np.float64)
        orb_atom = np.asarray(planewaves._arrays[6])
        self._pair_centre = positions[orb_atom[np.asarray(pattern.src_orb)]] + 0.5 * np.asarray(pattern.edge_vectors)
        self._overlap_error: np.ndarray | None = None

    def _states_at(self, q_frac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Energies and eigenvectors at ``k + q`` for every mesh point ``k`` (re-used when ``k + q`` is on the mesh)."""
        n = np.asarray(self.k_divisions)
        scaled = q_frac * n
        if np.abs(scaled - np.round(scaled)).max() < 1e-9:
            idx = np.mod(np.round(self.kpoints * n + scaled).astype(np.int64), n)
            flat = (idx[:, 0] * n[1] + idx[:, 1]) * n[2] + idx[:, 2]
            return self.energies[flat], self.coefficients[flat]
        energies, coeffs = band_states(self._h, self._s, self.pattern, self.kpoints + q_frac[None, :], 1)
        return self._transformed(self.kpoints + q_frac[None, :], energies[0], coeffs[0])

    def _transformed(self, kpoints: np.ndarray, energies: np.ndarray, coeffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The states after ``state_transform`` (unchanged without one); arrays over the k-points."""
        if self._transform is None:
            return np.asarray(energies), np.asarray(coeffs)
        e_out = np.array(energies, dtype=np.float64)
        c_out = np.array(coeffs, dtype=np.complex128)
        for ik, k in enumerate(kpoints):
            e_out[ik], c_out[ik] = self._transform(np.asarray(k, dtype=np.float64), e_out[ik], c_out[ik])
        return e_out, c_out

    def _overlap_correction(self, q_frac: np.ndarray, g_int: np.ndarray, kq: np.ndarray) -> np.ndarray:
        """Bloch sums of the mesh error of the overlap, carried to ``q + G`` with the phase of each pair centre."""
        if self._overlap_error is None:
            self._overlap_error = self.planewaves.sparse([0.0, 0.0, 0.0], [[0, 0, 0]])[0].real - self._s
        qg = (g_int + q_frac[None, :]) @ self.recip.T
        phased = self._overlap_error[None, :] * np.exp(-1j * (qg @ self._pair_centre.T))
        return np.asarray(self.planewaves.bloch(phased, kq))

    def polarisation(
        self,
        q_frac: Any,
        g_int: Any,
        correct_overlap: str = "head",
        time_reversal: bool = True,
        closure: bool = False,
        closure_max_exhaustion: float = 0.9,
        exclude_bands: Any | None = None,
        exclude_probability: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        frequency_ha: float = 0.0,
    ) -> np.ndarray:
        r"""Static polarisation matrix :math:`P_{\mathbf{G}\mathbf{G}'}(\mathbf{q})`.

        Theory:
            The formula of the module docstring. The mesh quadrature of the matrix elements does not reproduce the
            orthogonality of the states exactly (the overlap on the mesh differs from the two-centre overlap by
            about :math:`10^{-5}`), which matters only where the exact matrix element vanishes with
            :math:`\mathbf{q}`: for :math:`\mathbf{q}+\mathbf{G} \to 0`, where it is divided by
            :math:`|\mathbf{q}|`. There the error of the mesh overlap of each orbital pair, with the plane-wave
            phase of the pair centre, is subtracted (it is the leading aliasing error of the pair density).

        Algorithm:
            For each k-point, states with non-zero occupation at :math:`\mathbf{k}` against states that are not
            full at :math:`\mathbf{k}+\mathbf{q}`. With ``time_reversal`` the reversed transitions are included by
            a factor two; otherwise they are computed.

        Parameters:
            q_frac: Wavevector in fractional reciprocal coordinates (a mesh point or any other vector).
            g_int: Integer reciprocal vectors ``(n_g, 3)`` of the product basis.
            correct_overlap: ``"head"`` corrects the plane waves with :math:`|\mathbf{q}+\mathbf{G}|` below a
                tenth of the shortest reciprocal lattice vector, ``"all"`` every plane wave, ``"none"`` none.
            time_reversal: Use time-reversal symmetry (real Hamiltonian, k-mesh symmetric under inversion).
            closure: Add the completeness correction for the states outside the orbital basis (see
                ``_closure_term``); it needs ``time_reversal``.
            closure_max_exhaustion: The correction of a state and plane wave is skipped when the states of the
                basis already carry more than this fraction of the f-sum rule.
            exclude_bands: Band indices of a target space. Transitions between two of these bands are left out,
                which gives the constrained polarisation :math:`P_r = P - P_t` of a set of separated bands.
            exclude_probability: Function ``(k_frac, energies, coefficients) -> p`` with the probability
                :math:`p_n(\mathbf{k})` of every band to belong to the target space, for example
                ``Disentanglement.probabilities``. A transition between the bands :math:`n\mathbf{k}` and
                :math:`m\mathbf{k}+\mathbf{q}` is then weighted with :math:`1 - p_n p_m` (weighted method for
                entangled bands). Not to be combined with ``exclude_bands``.
            frequency_ha: Imaginary frequency :math:`\omega` in Hartree (not negative). The weight of a
                transition with energy difference :math:`\Delta` and its time-reversed partner becomes
                :math:`2 (f_n - f_m)\Delta/(\Delta^2 + \omega^2)`, and the closure term uses the same function of
                its mean excitation energy. It needs ``time_reversal``; the matrix stays Hermitian.

        Returns:
            Complex Hermitian matrix ``(n_g, n_g)`` in atomic units (Hartree\ :sup:`-1` Bohr\ :sup:`-3`).

        Invariants:
            Hermitian and negative semi-definite; independent of the gauge of the eigenvectors.

        SIESTA Mapping:
            None.
        """
        q = np.asarray(q_frac, dtype=np.float64).reshape(3)
        g = np.atleast_2d(np.asarray(g_int, dtype=np.int64))
        pw = self.planewaves
        e_kq_all, c_kq_all = self._states_at(q)
        f_kq_all = _fermi(e_kq_all, self.fermi_level_ha, self.temperature_ha)
        qg_norm = np.linalg.norm((g + q[None, :]) @ self.recip.T, axis=1)
        fix: np.ndarray
        if correct_overlap == "all":
            fix = np.arange(g.shape[0])
        elif correct_overlap == "head":
            fix = np.flatnonzero(qg_norm < 0.1 * np.linalg.norm(self.recip, axis=0).min())
        elif correct_overlap == "none":
            fix = np.zeros(0, dtype=np.int64)
        else:
            raise ValueError(f"correct_overlap must be 'head', 'all' or 'none', not {correct_overlap!r}")

        excluded: np.ndarray | None = None
        if exclude_bands is not None:
            excluded = np.zeros(self.energies.shape[1], dtype=bool)
            excluded[np.asarray(list(exclude_bands), dtype=np.int64)] = True
        if excluded is not None and exclude_probability is not None:
            raise ValueError("give either exclude_bands or exclude_probability, not both")
        if closure and not time_reversal:
            raise ValueError("the closure correction assumes time-reversal symmetry")
        omega = float(frequency_ha)
        if omega < 0.0 or (omega > 0.0 and not time_reversal):
            raise ValueError("the imaginary frequency must not be negative and needs time-reversal symmetry")
        small = qg_norm < 0.1 * np.linalg.norm(self.recip, axis=0).min()
        p = np.zeros((g.shape[0], g.shape[0]), dtype=np.complex128)
        for ik, k in enumerate(self.kpoints):
            p_k = p_q = None
            if exclude_probability is not None:
                p_k = np.asarray(exclude_probability(k, self.energies[ik], self.coefficients[ik]))
                p_q = np.asarray(exclude_probability(k + q, e_kq_all[ik], c_kq_all[ik]))
            shared: tuple[np.ndarray, np.ndarray] | None = None
            if closure:
                term, m_all, rows_all = self._closure_term(
                    k, q, g, self.energies[ik], self.occupations[ik], self.coefficients[ik], e_kq_all[ik],
                    c_kq_all[ik], fix, small, closure_max_exhaustion, omega,
                )
                p += term
                shared = (m_all, rows_all)  # matrix elements of the occupied states with every state at k + q
            blocks = [(self.energies[ik], self.occupations[ik], self.coefficients[ik], e_kq_all[ik], f_kq_all[ik], c_kq_all[ik], False)]
            if not time_reversal:
                blocks.append(blocks[0][:6] + (True,))
            for e_k, f_k, c_k, e_q, f_q, c_q, reverse in blocks:
                rows = np.flatnonzero((f_k < 1.0 - _OCC_TOL) if reverse else (f_k > _OCC_TOL))
                cols = np.flatnonzero((f_q > _OCC_TOL) if reverse else (f_q < 1.0 - _OCC_TOL))
                if rows.size == 0 or cols.size == 0:
                    continue
                de = e_k[rows][:, None] - e_q[cols][None, :]
                df = f_k[rows][:, None] - f_q[cols][None, :]
                weight = self._weights(de, df, 0.5 * (e_k[rows][:, None] + e_q[cols][None, :]), omega)
                partial_r = (f_k[rows] > _OCC_TOL) & (f_k[rows] < 1.0 - _OCC_TOL)
                partial_c = (f_q[cols] > _OCC_TOL) & (f_q[cols] < 1.0 - _OCC_TOL)
                both_partial = partial_r[:, None] & partial_c[None, :]
                if time_reversal:
                    weight = weight * np.where(both_partial, 1.0, 2.0)
                elif reverse:
                    weight = np.where(both_partial, 0.0, weight)  # counted in the forward block
                if excluded is not None:
                    weight = np.where(excluded[rows][:, None] & excluded[cols][None, :], 0.0, weight)
                if p_k is not None and p_q is not None:
                    weight = weight * (1.0 - p_k[rows][:, None] * p_q[cols][None, :])
                if not np.any(weight):
                    continue
                if shared is not None and np.array_equal(shared[1], rows):
                    m = shared[0][:, :, cols]
                else:
                    psi_k = pw.states_on_mesh(k, c_k[:, rows])
                    psi_q = pw.states_on_mesh(k + q, c_q[:, cols])
                    m = pair_matrix_elements_from_mesh(psi_k, psi_q, q, g, pw.mesh_shape, pw.dvol)
                    if fix.size:
                        err = self._overlap_correction(q, g[fix], k + q)
                        m[fix] -= np.einsum("an,gab,bm->gnm", np.conj(c_k[:, rows]), err, c_q[:, cols])
                flat = m.reshape(g.shape[0], -1)
                p += (np.conj(flat) * weight.reshape(1, -1)) @ flat.T
        return p * (self.spin_degeneracy / (len(self.kpoints) * self.volume))

    def _closure_term(
        self,
        k: np.ndarray,
        q: np.ndarray,
        g: np.ndarray,
        e_k: np.ndarray,
        f_k: np.ndarray,
        c_k: np.ndarray,
        e_q: np.ndarray,
        c_q: np.ndarray,
        fix: np.ndarray,
        small: np.ndarray,
        max_exhaustion: float,
        omega: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Completeness correction of one k-point for the states that the orbital basis does not contain.

        The sum over states runs over the bands of the basis only. For an occupied state :math:`v` and plane waves
        :math:`\mathbf{Q}, \mathbf{Q}'` the weight outside the basis is known exactly,
        :math:`D_{\mathbf{G}\mathbf{G}'} = \langle v|e^{-i(\mathbf{G}'-\mathbf{G})\cdot\mathbf{r}}|v\rangle -
        \sum_m M_{vm}(\mathbf{G})^* M_{vm}(\mathbf{G}')` (sum over all bands of the basis), and so is its first
        energy moment from the f-sum rule, :math:`|\mathbf{Q}|^2/2 + \mathbf{Q}\cdot\langle v|\mathbf{p}|v\rangle -
        \sum_m (\varepsilon_m - \varepsilon_v)|M_{vm}|^2` (the commutator with the non-local pseudopotential is
        neglected). Their ratio is the mean excitation energy :math:`\Delta` of the missing states, and the missing
        term is approximated by :math:`-2 f_v D_{\mathbf{G}\mathbf{G}'}/\sqrt{\Delta_{\mathbf{G}}\Delta_{\mathbf{G}'}}`
        (the factor two is time reversal). For the diagonal this is a lower bound of the magnitude of the missing
        term (the harmonic mean of the energies is below their mean). No correction where the moment or the
        weight is not positive, where the basis exhausts more than ``max_exhaustion`` of the sum rule (the mean
        energy is then a ratio of two small numbers), and for plane waves with :math:`\mathbf{q}+\mathbf{G} \to 0`.
        At an imaginary frequency :math:`\omega` the factor :math:`1/\Delta` becomes
        :math:`\Delta/(\Delta^2 + \omega^2)`.
        """
        pw = self.planewaves
        n = pw.mesh_shape
        rows = np.flatnonzero(f_k > _OCC_TOL)
        out = np.zeros((g.shape[0], g.shape[0]), dtype=np.complex128)
        if rows.size == 0:
            return out, np.zeros((g.shape[0], 0, c_q.shape[1]), dtype=np.complex128), rows
        psi_v = pw.states_on_mesh(k, c_k[:, rows])
        m = pair_matrix_elements_from_mesh(psi_v, pw.states_on_mesh(k + q, c_q), q, g, n, pw.dvol)
        if fix.size:
            m[fix] -= np.einsum("an,gab,bm->gnm", np.conj(c_k[:, rows]), self._overlap_correction(q, g[fix], k + q), c_q)
        density = pw.dvol * np.fft.fftn((np.abs(psi_v) ** 2).reshape(rows.size, *n), axes=(1, 2, 3))
        dg = g[None, :, :] - g[:, None, :]  # [G, G'] -> G' - G
        idx = tuple(np.mod(dg[..., ax], n[ax]) for ax in range(3))
        # momentum of each state from the Fourier coefficients of its periodic part
        periodic = psi_v * np.exp(-2j * np.pi * (pw._point_frac @ k))[None, :]
        coeff2 = np.abs(np.fft.fftn(periodic.reshape(rows.size, *n), axes=(1, 2, 3)).reshape(rows.size, -1)) ** 2
        freq = np.stack(np.meshgrid(*[np.fft.fftfreq(mm, 1.0 / mm) for mm in n], indexing="ij"), axis=-1).reshape(-1, 3)
        momentum = ((coeff2 / coeff2.sum(axis=1, keepdims=True)) @ (freq + k[None, :])) @ self.recip.T
        qg = (g + q[None, :]) @ self.recip.T
        for iv, v in enumerate(rows):
            mv = m[:, iv, :]
            deficit = density[iv][idx] - np.conj(mv) @ mv.T
            weight = np.diag(deficit).real
            total = 0.5 * np.sum(qg * qg, axis=1) + qg @ momentum[iv]
            moment = total - (np.abs(mv) ** 2) @ (e_q - e_k[v])
            ok = (moment > 0.0) & (weight > 1e-8) & (total - moment < max_exhaustion * total) & ~small
            delta = np.where(ok, moment, 1.0) / np.where(ok, weight, 1.0)
            inv_root = np.where(ok, np.sqrt(delta / (delta * delta + omega * omega)), 0.0)
            out -= 2.0 * f_k[v] * deficit * (inv_root[:, None] * inv_root[None, :])
        return out, m, rows

    def _weights(self, de: np.ndarray, df: np.ndarray, e_mid: np.ndarray, omega: float = 0.0) -> np.ndarray:
        """``(f_n - f_m)/(e_n - e_m)``, with the derivative of the occupation where the energies coincide.

        At an imaginary frequency ``omega`` the weight is ``(f_n - f_m)(e_n - e_m)/((e_n - e_m)^2 + omega^2)``.
        """
        if omega > 0.0:
            return np.asarray(df * de / (de * de + omega * omega))
        small = np.abs(de) < 1e-9
        out = np.where(small, 0.0, df / np.where(small, 1.0, de))
        if self.temperature_ha > 0.0 and np.any(small):
            f_mid = _fermi(e_mid, self.fermi_level_ha, self.temperature_ha)
            out = np.where(small, -f_mid * (1.0 - f_mid) / self.temperature_ha, out)
        return np.asarray(out)

    def dielectric_constant(
        self, g_int: Any, direction: Any = (1.0, 2.0, 3.0), q_length: float = 1e-3, **options: Any
    ) -> tuple[float, float]:
        r"""Macroscopic RPA dielectric constant, with and without local fields.

        Theory:
            :math:`\epsilon_M = 1/\tilde\epsilon^{-1}_{\mathbf{00}}(\mathbf{q}\to 0)` with local fields and
            :math:`\tilde\epsilon_{\mathbf{00}}(\mathbf{q}\to 0)` without. The limit is taken at a small finite
            wavevector, with the states at :math:`\mathbf{k}+\mathbf{q}` from a diagonalisation at those points,
            so no velocity operator (and no commutator with the non-local pseudopotential) is needed.

        Algorithm:
            One call of ``polarisation`` at the small wavevector.

        Parameters:
            g_int: Integer reciprocal vectors of the product basis; the first one must be zero.
            direction: Direction of the small wavevector in fractional reciprocal coordinates.
            q_length: Its length in Bohr\ :sup:`-1`.
            **options: Passed to ``polarisation``.

        Returns:
            ``(with_local_fields, without_local_fields)``.

        Invariants:
            For a cubic crystal independent of the direction.

        SIESTA Mapping:
            None.
        """
        g = np.atleast_2d(np.asarray(g_int, dtype=np.int64))
        if np.any(g[0] != 0):
            raise ValueError("the first reciprocal vector must be zero")
        d = np.asarray(direction, dtype=np.float64)
        q = d * (q_length / np.linalg.norm(self.recip @ d))
        eps = symmetrised_dielectric_matrix(self.polarisation(q, g, **options), self.cell, q, g)
        return float(1.0 / np.linalg.inv(eps)[0, 0].real), float(eps[0, 0].real)


def coulomb_kernel(cell: Any, wavevectors: Any, truncation: int | None = None) -> np.ndarray:
    r"""Coulomb interaction in reciprocal space, for a crystal or for one layer in a periodic cell.

    Theory:
        For a crystal :math:`v(\mathbf{Q}) = 4\pi/Q^2`. For a layer the interaction is cut off at a distance of
        half the cell height :math:`L` along the normal, so that the periodic images of the layer do not
        interact (Ismail-Beigi, Phys. Rev. B 73, 233103 (2006)),

        .. math::

            v(\mathbf{Q}) = \frac{4\pi}{Q^2} \left[ 1 - e^{-Q_\parallel L/2} \cos(Q_z L/2) \right],

        which holds for :math:`Q_z` a multiple of :math:`2\pi/L`. It is exact when the charge of the layer is
        thinner than :math:`L/2`. For :math:`Q_z = 0` and small :math:`Q_\parallel` it tends to
        :math:`2\pi L/Q_\parallel - \pi L^2/2`, the interaction of a two-dimensional system.

    Algorithm:
        Elementwise evaluation.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        wavevectors: Cartesian wavevectors ``(n, 3)``, Bohr^-1.
        truncation: Index of the lattice vector normal to the layer, or ``None`` for a crystal. This lattice
            vector must be perpendicular to the other two.

    Returns:
        Real array ``(n,)``, Hartree Bohr^3; zero where the wavevector is zero.

    Invariants:
        Not negative.

    SIESTA Mapping:
        None; the ``cutoff`` options of plane-wave GW codes.
    """
    q = np.atleast_2d(np.asarray(wavevectors, dtype=np.float64))
    q2 = np.sum(q * q, axis=1)
    zero = q2 < 1e-20
    out = 4.0 * np.pi / np.where(zero, 1.0, q2)
    if truncation is not None:
        height, normal = layer_geometry(cell, truncation)
        q_z = q @ normal
        q_par = np.sqrt(np.maximum(q2 - q_z * q_z, 0.0))
        out = out * (1.0 - np.exp(-0.5 * q_par * height) * np.cos(0.5 * q_z * height))
    return np.asarray(np.where(zero, 0.0, np.maximum(out, 0.0)))


def layer_geometry(cell: Any, axis: int) -> tuple[float, np.ndarray]:
    r"""Height of the cell and unit normal of a layer whose normal is one of the lattice vectors.

    Theory:
        The truncated interaction needs a lattice vector perpendicular to the plane of the other two.

    Algorithm:
        Scalar products of the lattice vectors.

    Parameters:
        cell: Lattice vectors as columns, Bohr.
        axis: Index of the lattice vector normal to the layer.

    Returns:
        ``(height, normal)``: length of that lattice vector in Bohr and its direction.

    Invariants:
        Raises ``ValueError`` when the lattice vector is not perpendicular to the others.

    SIESTA Mapping:
        None.
    """
    a = np.asarray(cell, dtype=np.float64)
    height = float(np.linalg.norm(a[:, axis]))
    normal = a[:, axis] / height
    others = [c for c in range(3) if c != axis]
    if np.abs(normal @ a[:, others]).max() > 1e-8 * height:
        raise ValueError("the lattice vector normal to the layer must be perpendicular to the other two")
    return height, normal


def symmetrised_dielectric_matrix(
    polarisation: Any, cell: Any, q_frac: Any, g_int: Any, truncation: int | None = None
) -> np.ndarray:
    r"""Symmetrised RPA dielectric matrix from the polarisation.

    Theory:
        :math:`\tilde\epsilon_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) = \delta_{\mathbf{G}\mathbf{G}'} -
        4\pi P_{\mathbf{G}\mathbf{G}'}(\mathbf{q}) / (|\mathbf{q}+\mathbf{G}||\mathbf{q}+\mathbf{G}'|)`, the
        Hermitian form :math:`v^{1/2}(1 - \ldots)v^{-1/2}` of :math:`1 - vP`. In general it is
        :math:`\delta - v^{1/2} P v^{1/2}` with the interaction of ``coulomb_kernel``.

    Algorithm:
        Elementwise scaling of the polarisation matrix.

    Parameters:
        polarisation: ``(n_g, n_g)`` from ``StaticResponse.polarisation``.
        cell: Lattice vectors as columns, Bohr.
        q_frac: Wavevector in fractional reciprocal coordinates (non-zero).
        g_int: Integer reciprocal vectors ``(n_g, 3)``.
        truncation: Lattice vector normal to a layer, for the truncated interaction of ``coulomb_kernel``.

    Returns:
        Complex Hermitian matrix ``(n_g, n_g)``.

    Invariants:
        Hermitian with eigenvalues of at least one for a static polarisation.

    SIESTA Mapping:
        None; ``epsilon`` of plane-wave GW codes.
    """
    recip = 2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
    g = np.atleast_2d(np.asarray(g_int, dtype=np.float64))
    root = np.sqrt(coulomb_kernel(cell, (g + np.asarray(q_frac, dtype=np.float64)[None, :]) @ recip.T, truncation))
    p = np.asarray(polarisation, dtype=np.complex128)
    return np.asarray(np.eye(p.shape[0]) - p * (root[:, None] * root[None, :]))


def inverse_dielectric_matrix(
    polarisation: Any, cell: Any, q_frac: Any, g_int: Any, truncation: int | None = None
) -> np.ndarray:
    r"""Inverse of the symmetrised RPA dielectric matrix.

    Theory:
        :math:`\tilde\epsilon^{-1}_{\mathbf{G}\mathbf{G}'}(\mathbf{q})`; the screened interaction is
        :math:`W_{\mathbf{G}\mathbf{G}'} = 4\pi\,\tilde\epsilon^{-1}_{\mathbf{G}\mathbf{G}'} /
        (|\mathbf{q}+\mathbf{G}||\mathbf{q}+\mathbf{G}'|)`.

    Algorithm:
        Dense inversion of ``symmetrised_dielectric_matrix``.

    Parameters:
        polarisation: ``(n_g, n_g)`` from ``StaticResponse.polarisation``.
        cell: Lattice vectors as columns, Bohr.
        q_frac: Wavevector in fractional reciprocal coordinates (non-zero).
        g_int: Integer reciprocal vectors ``(n_g, 3)``.
        truncation: Lattice vector normal to a layer, for the truncated interaction of ``coulomb_kernel``.

    Returns:
        Complex Hermitian matrix ``(n_g, n_g)``.

    Invariants:
        Hermitian; the leading block depends on the size of the product basis (local fields).

    SIESTA Mapping:
        None; ``epsm1`` of ABINIT's screening files.
    """
    return np.asarray(np.linalg.inv(symmetrised_dielectric_matrix(polarisation, cell, q_frac, g_int, truncation)))
