/**
 * @file planewave.cpp
 * @brief Mesh kernels of the RPA down-folding: plane-wave matrix elements on the pattern, Bloch states on the mesh.
 *
 * @par Theory
 * See \c planewave.hpp: mesh quadrature of \f$\int \phi_\mu e^{-i\mathbf{Q}\cdot\mathbf{r}} \phi_\nu\f$ and Bloch
 * sums of the orbitals, with the phase of the lattice vector of every periodic image.
 *
 * @par Algorithm
 * Both kernels loop over the mesh points of the cached grid plan and their atom images, threaded over point ranges.
 *
 * @par Invariants
 * The plan is read-only; the kernels keep no state.
 *
 * @par SIESTA Mapping
 * None in SIESTA; the loops follow \c vmat.F90 and the wave-function output of Denchar.
 */

#include "jsiesta/planewave.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "jsiesta/grid_plan.hpp"
#include "jsiesta/threading.hpp"

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

/// Shift index of the pattern for an integer cell shift, or -1 (same table as the SCF kernels).
inline std::int32_t lookup_shift(const jsiesta::grid::FlatGridPlan& plan, std::int32_t d0, std::int32_t d1,
                                 std::int32_t d2) {
    const std::int32_t i0 = d0 - plan.s_min[0];
    if (static_cast<std::uint32_t>(i0) >= static_cast<std::uint32_t>(plan.s_dim[0])) return -1;
    const std::int32_t i1 = d1 - plan.s_min[1];
    if (static_cast<std::uint32_t>(i1) >= static_cast<std::uint32_t>(plan.s_dim[1])) return -1;
    const std::int32_t i2 = d2 - plan.s_min[2];
    if (static_cast<std::uint32_t>(i2) >= static_cast<std::uint32_t>(plan.s_dim[2])) return -1;
    return plan.shift_box[(static_cast<std::size_t>(i0) * plan.s_dim[1] + i1) * plan.s_dim[2] + i2];
}

}  // namespace

extern "C" {

int32_t jsiesta_planewave_gather(
    const double* positions, const double* cell,
    const double* pao_r_max, const double* pao_rcut, const int32_t* pao_l, const double* pao_values,
    const int32_t* orb_atom, const int32_t* orb_g_shell, const int32_t* orb_m, const double* orb_rcut,
    const int32_t* row_ptr, const int32_t* dst_unit_orb, const int32_t* edge_cell_idx, const int32_t* cell_shifts,
    int32_t n_atoms, int32_t n_orb, int32_t n_shells, int32_t n_pao_pts, int32_t n_edges, int32_t n_shifts,
    int64_t n1, int64_t n2, int64_t n3,
    const double* q_frac, int32_t n_w, const double* w_re, const double* w_im, double* out_re, double* out_im) {
    const jsiesta::grid::FlatGridPlan plan = jsiesta::grid::get_flat_grid_plan(
        positions, cell, pao_r_max, pao_rcut, pao_l, pao_values, orb_atom, orb_g_shell, orb_m, orb_rcut,
        row_ptr, dst_unit_orb, edge_cell_idx, cell_shifts,
        n_atoms, n_orb, n_shells, n_pao_pts, n_edges, n_shifts, n1, n2, n3, false);
    if (!plan.use_atom_blocks) return 1;

    const std::int64_t n_grid = plan.n_grid;
    const std::size_t blk = plan.total_blk_scalars;
    const std::size_t per_thread = 2 * static_cast<std::size_t>(n_w) * blk;  // real and imaginary blocks
    // Private blocks per thread: bound their total size (the caller chooses n_w, so one thread always fits).
    const std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL;
    const int max_threads =
        per_thread == 0 ? 1 : static_cast<int>(std::max<std::size_t>(1, max_bytes / (per_thread * sizeof(double))));
    const int n_threads = std::max(1, std::min(jsiesta::threading::thread_count(n_grid, 512), max_threads));
    std::vector<std::vector<double>> tls(static_cast<std::size_t>(n_threads), std::vector<double>(per_thread, 0.0));

    jsiesta::threading::parallel_ranges(n_grid, n_threads, [&](int t, std::int64_t p_lo, std::int64_t p_hi) {
        double* acc = tls[static_cast<std::size_t>(t)].data();
        std::vector<double> f_re(static_cast<std::size_t>(n_w)), f_im(static_cast<std::size_t>(n_w));
        for (std::int64_t p = p_lo; p < p_hi; ++p) {
            const std::int32_t beg = plan.grid_img_offsets[p];
            const std::int32_t end = plan.grid_img_offsets[p + 1];
            for (std::int32_t ia = beg; ia < end; ++ia) {
                const std::int32_t* ga = plan.img + 5 * static_cast<std::size_t>(ia);
                const int noa = plan.atom_n_orbs[ga[0]];
                // The stored value of image T is phi(r_p - tau - A T): the orbital of the home cell at r_p - A T.
                const double ang = kTwoPi * (q_frac[0] * ga[1] + q_frac[1] * ga[2] + q_frac[2] * ga[3]);
                const double ph_re = plan.dvol * std::cos(ang), ph_im = plan.dvol * std::sin(ang);
                for (std::int32_t g = 0; g < n_w; ++g) {
                    const double wr = w_re[static_cast<std::size_t>(g) * n_grid + p];
                    const double wi = w_im[static_cast<std::size_t>(g) * n_grid + p];
                    f_re[g] = wr * ph_re - wi * ph_im;
                    f_im[g] = wr * ph_im + wi * ph_re;
                }
                const double* va = plan.img_vals + ga[4];
                for (std::int32_t ib = beg; ib < end; ++ib) {
                    const std::int32_t* gb = plan.img + 5 * static_cast<std::size_t>(ib);
                    const std::int32_t c_idx = lookup_shift(plan, gb[1] - ga[1], gb[2] - ga[2], gb[3] - ga[3]);
                    if (c_idx < 0) continue;
                    const std::int32_t bid = plan.pair_block_id[
                        (static_cast<std::size_t>(ga[0]) * plan.n_atoms + gb[0]) * plan.n_shifts + c_idx];
                    if (bid < 0) continue;
                    const int nob = plan.atom_n_orbs[gb[0]];
                    const double* vb = plan.img_vals + gb[4];
                    const std::size_t off = static_cast<std::size_t>(plan.block_offset[bid]);
                    for (std::int32_t g = 0; g < n_w; ++g) {
                        double* b_re = acc + (2 * static_cast<std::size_t>(g)) * blk + off;
                        double* b_im = b_re + blk;
                        const double fr = f_re[g], fi = f_im[g];
                        for (int a = 0; a < noa; ++a) {
                            const double ar = fr * va[a], ai = fi * va[a];
                            double* r_re = b_re + static_cast<std::size_t>(a) * nob;
                            double* r_im = b_im + static_cast<std::size_t>(a) * nob;
                            for (int b = 0; b < nob; ++b) {
                                r_re[b] += ar * vb[b];
                                r_im[b] += ai * vb[b];
                            }
                        }
                    }
                }
            }
        }
    });

    std::fill(out_re, out_re + static_cast<std::size_t>(n_w) * n_edges, 0.0);
    std::fill(out_im, out_im + static_cast<std::size_t>(n_w) * n_edges, 0.0);
    const std::size_t n_map = plan.block_edge_abs.size();
    for (int t = 0; t < n_threads; ++t) {
        const double* acc = tls[static_cast<std::size_t>(t)].data();
        for (std::int32_t g = 0; g < n_w; ++g) {
            const double* b_re = acc + (2 * static_cast<std::size_t>(g)) * blk;
            const double* b_im = b_re + blk;
            double* o_re = out_re + static_cast<std::size_t>(g) * n_edges;
            double* o_im = out_im + static_cast<std::size_t>(g) * n_edges;
            for (std::size_t k = 0; k < n_map; ++k) {
                o_re[plan.block_edge_idx[k]] += b_re[plan.block_edge_abs[k]];
                o_im[plan.block_edge_idx[k]] += b_im[plan.block_edge_abs[k]];
            }
        }
    }
    return 0;
}

int32_t jsiesta_bloch_states_on_mesh(
    const double* positions, const double* cell,
    const double* pao_r_max, const double* pao_rcut, const int32_t* pao_l, const double* pao_values,
    const int32_t* orb_atom, const int32_t* orb_g_shell, const int32_t* orb_m, const double* orb_rcut,
    const int32_t* row_ptr, const int32_t* dst_unit_orb, const int32_t* edge_cell_idx, const int32_t* cell_shifts,
    int32_t n_atoms, int32_t n_orb, int32_t n_shells, int32_t n_pao_pts, int32_t n_edges, int32_t n_shifts,
    int64_t n1, int64_t n2, int64_t n3,
    const double* k_frac, int32_t n_states, const double* c_re, const double* c_im, double* out_re, double* out_im) {
    const jsiesta::grid::FlatGridPlan plan = jsiesta::grid::get_flat_grid_plan(
        positions, cell, pao_r_max, pao_rcut, pao_l, pao_values, orb_atom, orb_g_shell, orb_m, orb_rcut,
        row_ptr, dst_unit_orb, edge_cell_idx, cell_shifts,
        n_atoms, n_orb, n_shells, n_pao_pts, n_edges, n_shifts, n1, n2, n3, false);
    if (!plan.use_atom_blocks) return 1;

    // Orbitals of each atom in ascending order: the order of the stored values of an image.
    std::vector<std::int32_t> atom_first(static_cast<std::size_t>(n_atoms) + 1, 0);
    for (std::int32_t mu = 0; mu < n_orb; ++mu) atom_first[static_cast<std::size_t>(orb_atom[mu]) + 1] += 1;
    for (std::int32_t a = 0; a < n_atoms; ++a) atom_first[static_cast<std::size_t>(a) + 1] += atom_first[a];
    std::vector<std::int32_t> atom_orbs(static_cast<std::size_t>(n_orb));
    {
        std::vector<std::int32_t> fill(atom_first.begin(), atom_first.end() - 1);
        for (std::int32_t mu = 0; mu < n_orb; ++mu) atom_orbs[static_cast<std::size_t>(fill[orb_atom[mu]]++)] = mu;
    }

    const std::int64_t n_grid = plan.n_grid;
    const int n_threads = jsiesta::threading::thread_count(n_grid, 512);
    jsiesta::threading::parallel_ranges(n_grid, n_threads, [&](int, std::int64_t p_lo, std::int64_t p_hi) {
        for (std::int64_t p = p_lo; p < p_hi; ++p) {
            for (std::int32_t s = 0; s < n_states; ++s) {
                out_re[static_cast<std::size_t>(s) * n_grid + p] = 0.0;
                out_im[static_cast<std::size_t>(s) * n_grid + p] = 0.0;
            }
            for (std::int32_t ia = plan.grid_img_offsets[p]; ia < plan.grid_img_offsets[p + 1]; ++ia) {
                const std::int32_t* ga = plan.img + 5 * static_cast<std::size_t>(ia);
                const int noa = plan.atom_n_orbs[ga[0]];
                const double ang = kTwoPi * (k_frac[0] * ga[1] + k_frac[1] * ga[2] + k_frac[2] * ga[3]);
                const double ph_re = std::cos(ang), ph_im = std::sin(ang);
                const double* va = plan.img_vals + ga[4];
                const std::int32_t* orbs = atom_orbs.data() + atom_first[ga[0]];
                for (std::int32_t s = 0; s < n_states; ++s) {
                    const double* cr = c_re + static_cast<std::size_t>(s) * n_orb;
                    const double* ci = c_im + static_cast<std::size_t>(s) * n_orb;
                    double sr = 0.0, si = 0.0;
                    for (int a = 0; a < noa; ++a) {
                        sr += cr[orbs[a]] * va[a];
                        si += ci[orbs[a]] * va[a];
                    }
                    out_re[static_cast<std::size_t>(s) * n_grid + p] += sr * ph_re - si * ph_im;
                    out_im[static_cast<std::size_t>(s) * n_grid + p] += sr * ph_im + si * ph_re;
                }
            }
        }
    });
    return 0;
}

}  // extern "C"
