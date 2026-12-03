"""One step of dynamical mean-field theory for a model down-folded with jsiesta, with TRIQS and its CTHYB solver.

Runs in an environment with TRIQS (jsiesta is not needed)::

    mpirun python triqs_dmft_step.py --model LABEL.downfold.h5 --subspace LABEL.subspace.h5 \
        --state dmft_state.h5 --out LABEL.dmft_out.h5 --beta 40 --cycles 20000 --iterations 1

Input: the interaction from ``DownfoldedModel.write_hdf5`` and the model Hamiltonian and Kohn-Sham occupations on
the k-mesh from ``CorrelatedSubspace.write``. Output: the dataset ``delta_n_k``, the occupation matrix of one spin of
the interacting model minus the Kohn-Sham one at every k-point, which ``read_occupation_change`` of jsiesta reads,
and diagnostics. The self-energy is kept in the state file between calls, so that a charge self-consistent cycle
can alternate one Kohn-Sham calculation and one call of this script.

Conventions. Energies in eV. One impurity (all orbitals of the model on one site); no spin polarisation. The lattice Green's function
is ``G(k, iw) = [iw + mu - h(k) - Sigma(iw)]^-1`` in the gauge of the localised orbitals. Its occupation matrix is
evaluated as the Fermi function of ``h(k) + Sigma(inf) - mu`` plus the Matsubara sum of the difference, which decays
as ``w^-3``, so no tail fit of the lattice function is needed. With ``--solver none`` the self-energy is zero and
``delta_n_k`` must vanish when ``1 / beta`` is the electronic temperature of the Kohn-Sham calculation: this is the
check of the lattice part.

Double counting: all orbitals of the model are correlated and the chemical potential is fixed by the number of
electrons, so an orbital-independent double-counting potential drops out. For orbitals that are not equivalent a
double-counting term is needed and is not implemented here.
"""

import argparse
import os

import numpy as np
import triqs.utility.mpi as mpi
from h5 import HDFArchive
from scipy.optimize import brentq


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--subspace", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--beta", type=float, default=40.0, help="inverse temperature, 1/eV")
    p.add_argument("--n-iw", type=int, default=1025)
    p.add_argument("--solver", choices=("cthyb", "none"), default="cthyb")
    p.add_argument("--iterations", type=int, default=1, help="DMFT iterations in this call")
    p.add_argument("--cycles", type=int, default=20000, help="Monte Carlo cycles per MPI rank")
    p.add_argument("--length-cycle", type=int, default=120)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--mix", type=float, default=1.0, help="fraction of the new self-energy")
    p.add_argument("--fit-min-w", type=float, default=8.0, help="lower edge of the tail-fit window, eV")
    p.add_argument("--fit-max-w", type=float, default=30.0)
    p.add_argument("--interaction", choices=("kanamori", "slater", "density"), default="kanamori")
    p.add_argument("--u-scale", type=float, default=1.0, help="factor on the interaction (for tests)")
    p.add_argument("--no-symmetrise", action="store_true", help="keep the orbital structure of the self-energy as sampled")
    return p.parse_args()


def fermi(e, beta):
    return 1.0 / (1.0 + np.exp(np.clip(beta * e, -500.0, 500.0)))


def lattice(eps, sigma, sigma_inf, mu, beta):
    """Occupation matrices ``(n_k, n_w, n_w)`` of one spin and the local Green's function ``(n_iw, n_w, n_w)``."""
    n_iw, n_w = sigma.shape[0], eps.shape[1]
    eye = np.eye(n_w)
    iw = 1j * (2 * np.arange(n_iw) + 1) * np.pi / beta
    z = (iw[:, None, None] + mu) * eye
    g = np.linalg.inv(z[None] - eps[:, None] - sigma[None])
    g_ref = np.linalg.inv(z[None] - eps[:, None] - sigma_inf[None, None])
    diff = (g - g_ref).sum(axis=1) / beta
    w, v = np.linalg.eigh(eps + sigma_inf[None] - mu * eye[None])
    n_ref = np.einsum("kin,kn,kjn->kij", v, fermi(w, beta), v.conj())
    return n_ref + diff + np.swapaxes(diff.conj(), 1, 2), g.mean(axis=0)


def chemical_potential(eps, sigma, sigma_inf, beta, n_per_spin, guess):
    count = lambda mu: np.einsum("kii->", lattice(eps, sigma, sigma_inf, mu, beta)[0]).real / eps.shape[0] - n_per_spin  # noqa: E731
    lo, hi = guess - 1.0, guess + 1.0
    while count(lo) > 0.0:
        lo -= 2.0
    while count(hi) < 0.0:
        hi += 2.0
    return brentq(count, lo, hi, xtol=1e-10)


def main():
    a = parse()
    master = mpi.is_master_node()
    say = (lambda *x: print(*x, flush=True)) if master else (lambda *x: None)

    with HDFArchive(a.subspace, "r") as f:
        eps = np.asarray(f["h_k"])
        n_ks = np.asarray(f["occupations_k"])
        n_electrons = float(f["n_electrons"])
        degeneracy = float(f["spin_degeneracy"])
        fermi_ks = float(f["fermi_level"])
        temperature = float(f["temperature"])
    n_k, n_w = eps.shape[0], eps.shape[1]
    n_per_spin = n_electrons / degeneracy
    say(f"dmft: {n_w} orbitals, {n_k} k-points, {n_electrons:.6f} electrons, beta = {a.beta} /eV "
        f"(Kohn-Sham temperature {temperature:.5f} eV, 1/beta = {1.0 / a.beta:.5f} eV)")

    sigma = np.zeros((a.n_iw, n_w, n_w), dtype=complex)
    sigma_inf = np.zeros((n_w, n_w), dtype=complex)
    mu, done = fermi_ks, 0
    if os.path.exists(a.state):
        with HDFArchive(a.state, "r") as f:
            if int(f["n_iw"]) == a.n_iw and abs(float(f["beta"]) - a.beta) < 1e-12:
                sigma, sigma_inf, mu, done = np.asarray(f["sigma_iw"]), np.asarray(f["sigma_inf"]), float(f["mu"]), int(f["iterations"])
                say(f"dmft: self-energy of {done} earlier iteration(s) read from {a.state}")

    records = {}
    if a.solver == "cthyb":
        from triqs.atom_diag import trace_rho_op
        from triqs.operators.util.hamiltonians import h_int_density, h_int_kanamori, h_int_slater
        from triqs_cthyb import Solver

        with HDFArchive(a.model, "r") as f:
            tri = f["interaction"]["triqs"]
            u4 = np.asarray(tri["U"]).real * a.u_scale
            u_equal = np.asarray(tri["U_equal_spin"]) * a.u_scale
            u_opposite = np.asarray(tri["U_opposite_spin"]) * a.u_scale
        off = ~np.eye(n_w, dtype=bool)
        j_hund = float((u_opposite - u_equal)[off].mean()) if n_w > 1 else 0.0
        spins = ["up", "down"]
        if a.interaction == "slater":
            h_int = h_int_slater(spins, n_w, u4, off_diag=True)
        elif a.interaction == "kanamori":
            h_int = h_int_kanamori(spins, n_w, u_equal, u_opposite, j_hund, off_diag=True)
        else:
            h_int = h_int_density(spins, n_w, u_equal, u_opposite, off_diag=True)
        say(f"dmft: interaction {a.interaction}: U = {np.diag(u_opposite).mean():.4f}, U' = {u_opposite[off].mean() if n_w > 1 else 0.0:.4f}, "
            f"J = {j_hund:.4f} eV")
        solver = Solver(beta=a.beta, gf_struct=[(s, n_w) for s in spins], n_iw=a.n_iw)

        for it in range(a.iterations):
            mu = chemical_potential(eps, sigma, sigma_inf, a.beta, n_per_spin, mu)
            _, g_loc = lattice(eps, sigma, sigma_inf, mu, a.beta)
            g0 = np.linalg.inv(np.linalg.inv(g_loc) + sigma)
            for _name, block in solver.G0_iw:
                block.data[a.n_iw:] = g0
                block.data[: a.n_iw] = np.swapaxes(g0.conj(), 1, 2)[::-1]
            solver.solve(
                h_int=h_int, n_cycles=a.cycles, length_cycle=a.length_cycle, n_warmup_cycles=a.warmup,
                measure_density_matrix=True, use_norm_as_weight=True, perform_tail_fit=True, fit_max_moment=4,
                fit_min_w=a.fit_min_w, fit_max_w=a.fit_max_w,
            )
            new = sum(np.asarray(solver.Sigma_iw[s].data[a.n_iw:]) for s in spins) / 2.0
            new_inf = sum(np.asarray(solver.Sigma_Hartree[s]) for s in spins) / 2.0
            occupation = sum(np.asarray(solver.G_iw[s].density()) for s in spins)
            # the same from the measured density matrix (less noise than the Green's function)
            occupation_rho = sum(float(np.sum(np.real(solver.orbital_occupations[s]))) for s in spins)
            if not a.no_symmetrise:
                # equivalent orbitals without hybridisation between them: one function for all
                diagonal = np.diagonal(g_loc[0])
                if np.abs(g_loc[0][off]).max() < 1e-3 * np.abs(diagonal).max() and np.ptp(diagonal.imag) < 1e-3 * np.abs(diagonal.imag).max():
                    new = np.einsum("nii->n", new)[:, None, None] / n_w * np.eye(n_w)
                    new_inf = np.trace(new_inf) / n_w * np.eye(n_w)
                else:
                    say("dmft: the orbitals are not equivalent; self-energy kept as sampled")
            sigma = a.mix * new + (1.0 - a.mix) * sigma
            sigma_inf = a.mix * new_inf + (1.0 - a.mix) * sigma_inf
            done += 1
            w0 = np.pi / a.beta
            z_qp = 1.0 / (1.0 - np.diagonal(sigma[0]).imag / w0)
            e_int = float(np.real(trace_rho_op(solver.density_matrix, h_int, solver.h_loc_diagonalization)))
            records = {
                "impurity_occupation": occupation.real, "quasiparticle_weight": z_qp.real, "interaction_energy": e_int,
                "average_sign": float(np.real(solver.average_sign)), "sigma_hartree": new_inf.real,
            }
            say(f"dmft: iteration {done}: mu = {mu:.5f} eV, impurity occupation {np.trace(occupation).real:.5f} ({occupation_rho:.5f} from the density matrix), "
                f"Z = {z_qp.real.mean():.4f}, Re Sigma(inf) = {np.diagonal(new_inf).real.mean():.4f} eV, "
                f"<H_int> = {e_int:.5f} eV, sign {records['average_sign']:.4f}")

    mu = chemical_potential(eps, sigma, sigma_inf, a.beta, n_per_spin, mu)
    n_dmft, g_loc = lattice(eps, sigma, sigma_inf, mu, a.beta)
    delta = n_dmft - n_ks
    local = n_dmft.mean(axis=0)
    say(f"dmft: mu = {mu:.6f} eV (Kohn-Sham Fermi level {fermi_ks:.6f}); occupations of one spin {np.diagonal(local).real}")
    say(f"dmft: largest |delta n(k)| = {np.abs(delta).max():.3e}, trace of the mean change {np.einsum('kii->', delta).real / n_k:.2e}, "
        f"largest non-Hermitian part {np.abs(delta - np.swapaxes(delta.conj(), 1, 2)).max():.1e}")
    if master:
        with HDFArchive(a.state, "w") as f:
            f["sigma_iw"], f["sigma_inf"], f["mu"], f["iterations"], f["n_iw"], f["beta"] = sigma, sigma_inf, mu, done, a.n_iw, a.beta
        with HDFArchive(a.out, "w") as f:
            f["delta_n_k"] = delta.astype(complex)
            f["occupations_k"] = n_dmft.astype(complex)
            f["local_occupations"] = local
            f["mu"] = mu
            f["beta"] = a.beta
            f["iterations"] = done
            f["sigma_inf"] = sigma_inf
            f["sigma_iw"] = sigma
            f["g_loc_iw"] = g_loc
            for key, value in records.items():
                f[key] = value


if __name__ == "__main__":
    main()
