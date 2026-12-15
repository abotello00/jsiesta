/**
 * @file lri.hpp
 * @brief Batched two- and three-centre Coulomb integrals for the local resolution of the identity (exact exchange).
 *
 * @par Theory
 * In the local resolution of the identity the product of two orbitals on atoms \f$A\f$ and \f$B\f$ is expanded in
 * auxiliary functions centred on \f$A\f$ and \f$B\f$ only, \f$\phi_a\phi_b \approx \sum_{\alpha \in A \cup B}
 * C^\alpha_{ab}\,\chi_\alpha\f$, with coefficients from the Coulomb metric. The integrals needed are the
 * three-centre integrals \f$(ab|\alpha)_w = \iint \phi_a\phi_b(\mathbf{r})\, w(|\mathbf{r}-\mathbf{r}'|)\,
 * \chi_\alpha(\mathbf{r}')\f$ and the two-centre integrals \f$(\alpha|\beta)_w\f$, with the kernel
 * \f$w(r) = c_\mathrm{full}/r + c_\mathrm{sr}\,\mathrm{erfc}(\omega r)/r\f$. Orbitals and auxiliary functions are
 * contracted Gaussian shells of real solid harmonics, as in \c eri.hpp.
 *
 * @par Algorithm
 * A single function is the product of the shell with the constant function 1 (an s shell of exponent zero and
 * coefficient \f$\sqrt{4\pi}\f$, since \f$C_{00} = 1/\sqrt{4\pi}\f$), so both kinds of integral are four-centre
 * integrals of \c eri_quartet. Tasks are independent and are taken by threads from a shared counter.
 *
 * @par Invariants
 * \f$(\alpha|\beta)_w = (\beta|\alpha)_w\f$; translation invariance; the results equal \c jsiesta_eri_quartet with
 * the constant shell in place.
 *
 * @par SIESTA Mapping
 * None in SIESTA. The integrals of the LRI of ABACUS (Lin, Ren, He) and of RI-LVL in FHI-aims (Ihrig et al.,
 * New J. Phys. 17, 093020 (2015)), here over Gaussian fits of the numerical orbitals.
 */
#pragma once

#include <cstdint>

extern "C" {

/**
 * @brief Three-centre integrals \f$(ab|\alpha)_w\f$ for a list of tasks.
 *
 * @par Theory
 * See the file description.
 *
 * @par Algorithm
 * A task is one orbital shell pair \f$(a\ \text{at}\ \mathbf{A}, b\ \text{at}\ \mathbf{B})\f$ and a contiguous
 * range of auxiliary shells at \f$\mathbf{X}\f$. The value for orbital \f$m_a\f$, orbital \f$m_b\f$ and
 * auxiliary function \f$x\f$ (counted over the functions of the range) goes to
 * \f$\mathrm{offset} + m_a s_a + m_b s_b + x\f$, so that a task can write into a larger array.
 *
 * @par Invariants
 * Returns 0, or 2 for an angular momentum above \c eri::kMaxL.
 *
 * @par SIESTA Mapping
 * None.
 *
 * @param n_shell,shell_l,shell_prim_ptr,exps,coefs Orbital shells: angular momentum, offsets of the primitives
 *        (length n_shell + 1), exponents (Bohr^-2) and coefficients of \f$C_{lm} e^{-a r^2}\f$.
 * @param n_aux,aux_l,aux_prim_ptr,aux_exps,aux_coefs Auxiliary shells, same layout.
 * @param n_task Number of tasks.
 * @param task_int Per task: orbital shell a, orbital shell b, first auxiliary shell, number of auxiliary shells.
 * @param task_pos Per task: centres A, B and X (9 numbers, Bohr).
 * @param task_offset Per task: position in \p out of its first value.
 * @param task_stride Per task: strides \f$s_a, s_b\f$ of the two orbital indices.
 * @param c_full,c_sr,omega Kernel weights and range parameter (Bohr^-1).
 * @param prim_tol Primitive pairs of the orbital pair with a prefactor below this are dropped.
 * @param out Output values.
 */
int32_t jsiesta_lri_three_center(int32_t n_shell, const int32_t* shell_l, const int32_t* shell_prim_ptr,
                                 const double* exps, const double* coefs, int32_t n_aux, const int32_t* aux_l,
                                 const int32_t* aux_prim_ptr, const double* aux_exps, const double* aux_coefs,
                                 int64_t n_task, const int32_t* task_int, const double* task_pos,
                                 const int64_t* task_offset, const int64_t* task_stride, double c_full, double c_sr,
                                 double omega, double prim_tol, double* out);

/**
 * @brief Two-centre integrals \f$(\alpha|\beta)_w\f$ between two ranges of auxiliary shells, for a list of tasks.
 *
 * @par Theory
 * See the file description.
 *
 * @par Algorithm
 * A task is a range of auxiliary shells at the origin, a range at displacement \f$\mathbf{d}\f$ and the offset of
 * its output: the full block (functions of the first range) x (functions of the second range), row-major.
 *
 * @par Invariants
 * Returns 0, or 2 for an angular momentum above \c eri::kMaxL.
 *
 * @par SIESTA Mapping
 * None.
 *
 * @param n_aux,aux_l,aux_prim_ptr,aux_exps,aux_coefs Auxiliary shells (as in \c jsiesta_lri_three_center).
 * @param n_task Number of tasks.
 * @param task_int Per task: first shell and count of the first range, first shell and count of the second.
 * @param task_disp Per task: displacement of the second centre from the first (Bohr).
 * @param task_offset Per task: offset of its block in \p out.
 * @param c_full,c_sr,omega Kernel weights and range parameter (Bohr^-1).
 * @param out Output values.
 */
int32_t jsiesta_lri_two_center(int32_t n_aux, const int32_t* aux_l, const int32_t* aux_prim_ptr,
                               const double* aux_exps, const double* aux_coefs, int64_t n_task,
                               const int32_t* task_int, const double* task_disp, const int64_t* task_offset,
                               double c_full, double c_sr, double omega, double* out);

/**
 * @brief Exchange matrix of one real density matrix in the local resolution of the identity.
 *
 * @par Theory
 * \f$K_{ac} = \sum_{bd} P_{bd} \sum_{\alpha\beta} C^\alpha_{ab} V_{\alpha\beta} C^\beta_{cd}\f$ split into four terms
 * by the atoms of \f$\alpha\f$ and \f$\beta\f$ (see \c local_ri.py): \f$T_1\f$ (atoms of \f$a\f$ and \f$c\f$),
 * \f$T_2\f$ (atoms of \f$a\f$ and \f$d\f$), \f$T_4\f$ (atoms of \f$b\f$ and \f$d\f$); \f$T_3\f$ is the transpose of
 * \f$T_2\f$ for the transposed density matrix and is formed by the caller from \p k_t2.
 *
 * @par Algorithm
 * Phase 1, atom by atom: \f$X^A_{a\alpha,d} = \sum_b L_{ab\alpha} P_{bd}\f$ (threads over its column entries), then
 * \f$T_1\f$ (threads over the pattern pairs of \f$A\f$) and \f$T_2\f$ (threads over the entries of \f$X^A\f$). Phase 2,
 * atom by atom: \f$Z^B_{b\alpha,c} = \sum_{d\beta} P_{bd} V_{\alpha\beta} L_{dc\beta}\f$ (threads over its column
 * entries), then \f$T_4\f$ (threads over pairs of an overlap pair and a column entry). Terms that two threads may
 * add to the same block go to per-thread copies summed at the end. All index lists are built by the caller.
 *
 * @par Invariants
 * Linear in \p pflat; the result does not depend on the thread count up to rounding.
 *
 * @par SIESTA Mapping
 * None in SIESTA.
 *
 * @param n_atoms,n_o,n_x Atoms; orbitals and auxiliary functions per atom.
 * @param op_b,la_off,la,op_ptr Overlap pairs grouped by first atom: second atom, offset of the coefficient block
 *        \f$L_{ab\alpha}\f$ (shape (n_o[A], n_o[B], n_x[A])) in \p la, and the range of the pairs of each atom.
 * @param pp_d,pp_off,pp_v,pp_ptr Pattern pairs grouped by first atom: second atom, offset of the block in
 *        \p pflat, index of its two-centre block, range of the pairs of each atom.
 * @param v_off,v Two-centre blocks of the kernel (n_x[A] x n_x[D]).
 * @param xs_ptr,xs_atom,xs_v,xs_col,xs_ncol Column entries of \f$X^A\f$: range per atom, atom of each entry, its
 *        two-centre block for \f$T_2\f$ (-1: none), its first column; total columns per atom.
 * @param xinv_ptr,xinv_p,xinv_q Per entry of \f$X^A\f$: the (overlap pair, pattern pair) products that add to it.
 * @param t1_ptr,t1 Per pattern pair \f$(A,C)\f$ and overlap pair \f$(C,D)\f$: entry of \f$X^A\f$ (local) or -1.
 * @param t2_ptr,t2 Per entry \f$(D,T)\f$ of \f$X^A\f$ and overlap pair \f$(D,C)\f$: target pattern pair or -1.
 * @param zs_ptr,zs_atom,zs_col,zs_ncol Column entries of \f$Z^B\f$: range per atom, atom, first column, total.
 * @param zinv_ptr,zinv_q,zinv_p Per entry of \f$Z^B\f$: the (pattern pair, overlap pair) products that add to it.
 * @param t4_ptr,t4_p,t4_k,t4_q Per atom \f$B\f$: overlap pair \f$(B,A)\f$, entry of \f$Z^B\f$ (local) and target
 *        pattern pair of each \f$T_4\f$ product.
 * @param n_block_values Length of \p pflat, \p k_main and \p k_t2.
 * @param pflat Density matrix in pattern blocks.
 * @param k_main Output: \f$T_1 + T_4\f$ in pattern blocks.
 * @param k_t2 Output: \f$T_2\f$ in pattern blocks.
 * @return 0.
 */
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
                             double* k_main, double* k_t2);

}  // extern "C"
