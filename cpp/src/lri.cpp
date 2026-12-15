/**
 * @file lri.cpp
 * @brief Batched two- and three-centre Coulomb integrals for the local resolution of the identity.
 *
 * @par Theory
 * See \c lri.hpp.
 *
 * @par Algorithm
 * The auxiliary shells are paired with the constant function once (\c ShellPair at the origin, moved by the shift
 * argument of \c eri_quartet); orbital shell pairs are built per task. Threads take tasks from an atomic counter.
 *
 * @par Invariants
 * The output of each task depends only on that task, so the result does not depend on the thread count.
 *
 * @par SIESTA Mapping
 * None in SIESTA.
 */

#include "jsiesta/lri.hpp"

#include "jsiesta/eri.hpp"
#include "jsiesta/threading.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using jsiesta::eri::Kernel;
using jsiesta::eri::ShellPair;

constexpr double kSqrt4Pi = 3.5449077018110318;  // the s shell of exponent zero with this coefficient is 1

/// Auxiliary shells paired with the constant function, centred at the origin.
std::vector<ShellPair> aux_pairs(int32_t n_aux, const int32_t* aux_l, const int32_t* aux_prim_ptr,
                                 const double* aux_exps, const double* aux_coefs) {
    std::vector<ShellPair> pairs(static_cast<std::size_t>(n_aux));
    const double origin[3] = {0.0, 0.0, 0.0};
    const double zero_exp = 0.0, one = kSqrt4Pi;
    for (int32_t k = 0; k < n_aux; ++k) {
        const int32_t p0 = aux_prim_ptr[k], np = aux_prim_ptr[k + 1] - p0;
        jsiesta::eri::make_shell_pair(aux_l[k], np, aux_exps + p0, aux_coefs + p0, origin, 0, 1, &zero_exp, &one,
                                      origin, 0.0, pairs[static_cast<std::size_t>(k)]);
    }
    return pairs;
}

Kernel make_kernel(double c_full, double c_sr, double omega) {
    Kernel kernel;
    kernel.c_full = c_full;
    kernel.c_sr = c_sr;
    kernel.omega = omega;
    kernel.prim_cut = 0.0;
    return kernel;
}

bool valid_l(int32_t n, const int32_t* l) {
    for (int32_t i = 0; i < n; ++i) {
        if (l[i] < 0 || l[i] > jsiesta::eri::kMaxL) return false;
    }
    return true;
}

/// Dot product with independent partial sums (vectorisable without reassociation flags).
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("arch=x86-64-v3", "default")))
#endif
double dot(const double* a, const double* b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

/// y[0..n) += alpha * x[0..n).
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("arch=x86-64-v3", "default")))
#endif
void axpy(double alpha, const double* x, double* y, int n) {
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}

/// Calls fn(i, t) for i in [lo, hi) on the threads, items taken from a shared counter.
template <class Fn>
void parallel_items(int64_t lo, int64_t hi, int n_threads, Fn&& fn) {
    if (hi <= lo) return;
    const int nt = static_cast<int>(std::min<int64_t>(n_threads, hi - lo));
    std::atomic<int64_t> next{lo};
    jsiesta::threading::run_threads(nt, [&](int t) {
        for (;;) {
            const int64_t i = next.fetch_add(1);
            if (i >= hi) break;
            fn(i, t);
        }
    });
}

}  // namespace

extern "C" {

int32_t jsiesta_lri_three_center(int32_t n_shell, const int32_t* shell_l, const int32_t* shell_prim_ptr,
                                 const double* exps, const double* coefs, int32_t n_aux, const int32_t* aux_l,
                                 const int32_t* aux_prim_ptr, const double* aux_exps, const double* aux_coefs,
                                 int64_t n_task, const int32_t* task_int, const double* task_pos,
                                 const int64_t* task_offset, const int64_t* task_stride, double c_full, double c_sr,
                                 double omega, double prim_tol, double* out) {
    if (!valid_l(n_shell, shell_l) || !valid_l(n_aux, aux_l)) return 2;
    const std::vector<ShellPair> kets = aux_pairs(n_aux, aux_l, aux_prim_ptr, aux_exps, aux_coefs);
    const Kernel kernel = make_kernel(c_full, c_sr, omega);
    std::atomic<int64_t> next{0};
    const int n_threads = jsiesta::threading::thread_count(n_task, 16);
    jsiesta::threading::run_threads(n_threads, [&](int) {
        ShellPair bra;
        std::vector<double> work, block;
        for (;;) {
            const int64_t t = next.fetch_add(1);
            if (t >= n_task) break;
            const int32_t* ti = task_int + 4 * t;
            const double* pos = task_pos + 9 * t;
            const int32_t sa = ti[0], sb = ti[1];
            const int32_t pa = shell_prim_ptr[sa], pb = shell_prim_ptr[sb];
            jsiesta::eri::make_shell_pair(shell_l[sa], shell_prim_ptr[sa + 1] - pa, exps + pa, coefs + pa, pos,
                                          shell_l[sb], shell_prim_ptr[sb + 1] - pb, exps + pb, coefs + pb, pos + 3,
                                          prim_tol, bra);
            const int na = 2 * shell_l[sa] + 1, nb = 2 * shell_l[sb] + 1;
            const std::int64_t str_a = task_stride[2 * t], str_b = task_stride[2 * t + 1];
            std::int64_t x0 = task_offset[t];
            for (int32_t k = ti[2]; k < ti[2] + ti[3]; ++k) {
                const int n_x = 2 * aux_l[k] + 1;
                block.assign(static_cast<std::size_t>(na) * nb * n_x, 0.0);
                if (bra.n_prim > 0) {
                    jsiesta::eri::eri_quartet(bra, kets[static_cast<std::size_t>(k)], pos + 6, kernel, block.data(), work);
                }
                for (int ma = 0; ma < na; ++ma) {
                    for (int mb = 0; mb < nb; ++mb) {
                        const double* src = block.data() + (static_cast<std::size_t>(ma) * nb + mb) * n_x;
                        double* dst = out + x0 + ma * str_a + mb * str_b;
                        for (int x = 0; x < n_x; ++x) dst[x] = src[x];
                    }
                }
                x0 += n_x;
            }
        }
    });
    return 0;
}

int32_t jsiesta_lri_two_center(int32_t n_aux, const int32_t* aux_l, const int32_t* aux_prim_ptr,
                               const double* aux_exps, const double* aux_coefs, int64_t n_task,
                               const int32_t* task_int, const double* task_disp, const int64_t* task_offset,
                               double c_full, double c_sr, double omega, double* out) {
    if (!valid_l(n_aux, aux_l)) return 2;
    const std::vector<ShellPair> pairs = aux_pairs(n_aux, aux_l, aux_prim_ptr, aux_exps, aux_coefs);
    std::vector<int32_t> first_fn(static_cast<std::size_t>(n_aux) + 1, 0);
    for (int32_t k = 0; k < n_aux; ++k) first_fn[k + 1] = first_fn[k] + 2 * aux_l[k] + 1;
    const Kernel kernel = make_kernel(c_full, c_sr, omega);
    std::atomic<int64_t> next{0};
    const int n_threads = jsiesta::threading::thread_count(n_task, 16);
    jsiesta::threading::run_threads(n_threads, [&](int) {
        std::vector<double> work, block;
        for (;;) {
            const int64_t t = next.fetch_add(1);
            if (t >= n_task) break;
            const int32_t* ti = task_int + 4 * t;
            const int32_t a0 = ti[0], na = ti[1], b0 = ti[2], nb = ti[3];
            const int32_t cols = first_fn[b0 + nb] - first_fn[b0];
            double* dst = out + task_offset[t];
            for (int32_t i = a0; i < a0 + na; ++i) {
                const int32_t ni = 2 * aux_l[i] + 1, ri = first_fn[i] - first_fn[a0];
                for (int32_t j = b0; j < b0 + nb; ++j) {
                    const int32_t nj = 2 * aux_l[j] + 1, cj = first_fn[j] - first_fn[b0];
                    block.resize(static_cast<std::size_t>(ni) * nj);
                    jsiesta::eri::eri_quartet(pairs[static_cast<std::size_t>(i)], pairs[static_cast<std::size_t>(j)],
                                              task_disp + 3 * t, kernel, block.data(), work);
                    for (int32_t p = 0; p < ni; ++p) {
                        for (int32_t q = 0; q < nj; ++q) {
                            dst[static_cast<std::int64_t>(ri + p) * cols + cj + q] = block[static_cast<std::size_t>(p) * nj + q];
                        }
                    }
                }
            }
        }
    });
    return 0;
}

int32_t jsiesta_lri_contract(int32_t n_atoms, const int32_t* n_o, const int32_t* n_x, const int32_t* op_b,
                             const int64_t* la_off, const double* la, const int64_t* op_ptr, const int32_t* pp_d,
                             const int64_t* pp_off, const int32_t* pp_v, const int64_t* pp_ptr, const int64_t* v_off,
                             const double* v, const int64_t* xs_ptr, const int32_t* xs_atom, const int32_t* xs_v,
                             const int64_t* xs_col, const int64_t* xs_ncol, const int64_t* xinv_ptr,
                             const int32_t* xinv_p, const int32_t* xinv_q, const int64_t* t1_ptr, const int32_t* t1,
                             const int64_t* t2_ptr, const int32_t* t2, const int64_t* zs_ptr, const int32_t* zs_atom,
                             const int64_t* zs_col, const int64_t* zs_ncol, const int64_t* zinv_ptr,
                             const int32_t* zinv_q, const int32_t* zinv_p, const int64_t* t4_ptr, const int32_t* t4_p,
                             const int32_t* t4_k, const int32_t* t4_q, int64_t n_block_values, const double* pflat,
                             double* k_main, double* k_t2) {
    std::fill(k_main, k_main + n_block_values, 0.0);
    std::fill(k_t2, k_t2 + n_block_values, 0.0);
    const int n_threads = jsiesta::threading::thread_count(1 << 20, 1);
    std::vector<std::vector<double>> priv(static_cast<std::size_t>(n_threads));
    for (auto& kp : priv) kp.assign(static_cast<std::size_t>(n_block_values), 0.0);
    std::vector<std::vector<double>> scratch(static_cast<std::size_t>(n_threads));
    std::vector<double> buf;

    // Phase 1, per home atom A: X^A, T1 and T2. The work inside an atom is split over the threads.
    for (int32_t a = 0; a < n_atoms; ++a) {
        const int noa = n_o[a], nxa = n_x[a], ra = noa * nxa;
        buf.assign(static_cast<std::size_t>(xs_ncol[a]) * ra, 0.0);
        double* xt = buf.data();  // xt[col][a][alpha]
        // X^A by columns: entry (D, T) collects sum_b L_p[a][b][alpha] P_q[b][d] over its (p, q).
        parallel_items(xs_ptr[a], xs_ptr[a + 1], n_threads, [&](int64_t j, int) {
            for (int64_t e = xinv_ptr[j]; e < xinv_ptr[j + 1]; ++e) {
                const int32_t p = xinv_p[e], q = xinv_q[e];
                const int nob = n_o[op_b[p]], nod = n_o[pp_d[q]];
                const double* lp = la + la_off[p];
                const double* pq = pflat + pp_off[q];
                for (int dd = 0; dd < nod; ++dd) {
                    double* dst = xt + static_cast<std::size_t>(xs_col[j] + dd) * ra;
                    for (int bb = 0; bb < nob; ++bb) {
                        const double pv = pq[bb * nod + dd];
                        if (pv == 0.0) continue;
                        for (int aa = 0; aa < noa; ++aa) axpy(pv, lp + (static_cast<std::size_t>(aa) * nob + bb) * nxa, dst + aa * nxa, nxa);
                    }
                }
            }
        });
        // T1 per pattern pair q = (A, C, S); each q writes its own block.
        parallel_items(pp_ptr[a], pp_ptr[a + 1], n_threads, [&](int64_t q, int t) {
            const int32_t c = pp_d[q];
            const int noc = n_o[c], nxc = n_x[c];
            const double* vq = v + v_off[pp_v[q]];
            double* kq = k_main + pp_off[q];
            std::vector<double>& u = scratch[static_cast<std::size_t>(t)];
            u.resize(static_cast<std::size_t>(noa) * nxc);
            int64_t e = t1_ptr[q];
            for (int64_t p2 = op_ptr[c]; p2 < op_ptr[c + 1]; ++p2, ++e) {
                if (t1[e] < 0) continue;
                const int nod = n_o[op_b[p2]];
                const double* lp2 = la + la_off[p2];
                const int64_t col0 = xs_col[xs_ptr[a] + t1[e]];
                for (int dd = 0; dd < nod; ++dd) {
                    const double* g = xt + static_cast<std::size_t>(col0 + dd) * ra;
                    std::fill(u.begin(), u.end(), 0.0);
                    for (int aa = 0; aa < noa; ++aa) {
                        for (int x = 0; x < nxa; ++x) {
                            const double gv = g[aa * nxa + x];
                            if (gv != 0.0) axpy(gv, vq + static_cast<std::size_t>(x) * nxc, u.data() + aa * nxc, nxc);
                        }
                    }
                    for (int cc = 0; cc < noc; ++cc) {
                        const double* lrow = lp2 + (static_cast<std::size_t>(cc) * nod + dd) * nxc;
                        for (int aa = 0; aa < noa; ++aa) kq[aa * noc + cc] += dot(u.data() + aa * nxc, lrow, nxc);
                    }
                }
            }
        });
        // T2 per entry (D, T) of X^A, into per-thread copies (two entries can reach the same block).
        parallel_items(xs_ptr[a], xs_ptr[a + 1], n_threads, [&](int64_t j, int t) {
            if (xs_v[j] < 0) return;
            const int32_t d = xs_atom[j];
            const int nod = n_o[d], nxd = n_x[d];
            const double* vj = v + v_off[xs_v[j]];
            std::vector<double>& y = scratch[static_cast<std::size_t>(t)];
            y.assign(static_cast<std::size_t>(noa) * nod * nxd, 0.0);
            for (int dd = 0; dd < nod; ++dd) {
                const double* g = xt + static_cast<std::size_t>(xs_col[j] + dd) * ra;
                for (int aa = 0; aa < noa; ++aa) {
                    double* yrow = y.data() + (static_cast<std::size_t>(aa) * nod + dd) * nxd;
                    for (int x = 0; x < nxa; ++x) {
                        const double gv = g[aa * nxa + x];
                        if (gv != 0.0) axpy(gv, vj + static_cast<std::size_t>(x) * nxd, yrow, nxd);
                    }
                }
            }
            double* kt = priv[static_cast<std::size_t>(t)].data();
            int64_t e = t2_ptr[j];
            for (int64_t p2 = op_ptr[d]; p2 < op_ptr[d + 1]; ++p2, ++e) {
                if (t2[e] < 0) continue;
                const int noc = n_o[op_b[p2]];
                const double* lp2 = la + la_off[p2];
                double* kq = kt + pp_off[t2[e]];
                for (int aa = 0; aa < noa; ++aa) {
                    for (int cc = 0; cc < noc; ++cc) {
                        double acc = 0.0;
                        for (int dd = 0; dd < nod; ++dd) {
                            acc += dot(y.data() + (static_cast<std::size_t>(aa) * nod + dd) * nxd,
                                       lp2 + (static_cast<std::size_t>(dd) * noc + cc) * nxd, nxd);
                        }
                        kq[aa * noc + cc] += acc;
                    }
                }
            }
        });
    }
    for (auto& kp : priv) {
        for (int64_t i = 0; i < n_block_values; ++i) k_t2[i] += kp[static_cast<std::size_t>(i)];
        std::fill(kp.begin(), kp.end(), 0.0);
    }

    // Phase 2, per atom B: Z^B by columns, then T4 over (overlap pair, column entry) into per-thread copies.
    for (int32_t b = 0; b < n_atoms; ++b) {
        const int nob = n_o[b], nxb = n_x[b], rb = nob * nxb;
        buf.assign(static_cast<std::size_t>(zs_ncol[b]) * rb, 0.0);
        double* zt = buf.data();  // zt[col][b][alpha]
        parallel_items(zs_ptr[b], zs_ptr[b + 1], n_threads, [&](int64_t k, int t) {
            const int noc = n_o[zs_atom[k]];
            std::vector<double>& m = scratch[static_cast<std::size_t>(t)];
            m.resize(static_cast<std::size_t>(nxb));
            for (int64_t e = zinv_ptr[k]; e < zinv_ptr[k + 1]; ++e) {
                const int32_t q = zinv_q[e], p2 = zinv_p[e];
                const int32_t d = pp_d[q];
                const int nod = n_o[d], nxd = n_x[d];
                const double* vq = v + v_off[pp_v[q]];
                const double* pq = pflat + pp_off[q];
                const double* lp2 = la + la_off[p2];
                for (int cc = 0; cc < noc; ++cc) {
                    double* dst = zt + static_cast<std::size_t>(zs_col[k] + cc) * rb;
                    for (int dd = 0; dd < nod; ++dd) {
                        bool any = false;
                        for (int bb = 0; bb < nob; ++bb) any = any || pq[bb * nod + dd] != 0.0;
                        if (!any) continue;
                        const double* lrow = lp2 + (static_cast<std::size_t>(dd) * noc + cc) * nxd;
                        for (int x = 0; x < nxb; ++x) m[static_cast<std::size_t>(x)] = dot(vq + static_cast<std::size_t>(x) * nxd, lrow, nxd);
                        for (int bb = 0; bb < nob; ++bb) {
                            const double pv = pq[bb * nod + dd];
                            if (pv != 0.0) axpy(pv, m.data(), dst + bb * nxb, nxb);
                        }
                    }
                }
            }
        });
        parallel_items(t4_ptr[b], t4_ptr[b + 1], n_threads, [&](int64_t e, int t) {
            const int32_t p = t4_p[e];
            const int64_t k = zs_ptr[b] + t4_k[e];
            const int noa = n_o[op_b[p]], noc = n_o[zs_atom[k]];
            const double* lp = la + la_off[p];
            double* kq = priv[static_cast<std::size_t>(t)].data() + pp_off[t4_q[e]];
            for (int cc = 0; cc < noc; ++cc) {
                const double* z = zt + static_cast<std::size_t>(zs_col[k] + cc) * rb;
                for (int aa = 0; aa < noa; ++aa) {
                    double acc = 0.0;
                    for (int bb = 0; bb < nob; ++bb) acc += dot(lp + (static_cast<std::size_t>(bb) * noa + aa) * nxb, z + bb * nxb, nxb);
                    kq[aa * noc + cc] += acc;
                }
            }
        });
    }
    for (const auto& kp : priv) {
        for (int64_t i = 0; i < n_block_values; ++i) k_main[i] += kp[static_cast<std::size_t>(i)];
    }
    return 0;
}

}  // extern "C"
