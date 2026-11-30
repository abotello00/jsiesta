/**
 * @file planewave.hpp
 * @brief Plane-wave matrix elements of the orbitals and Bloch states on the mesh (RPA down-folding, Stage 1).
 *
 * @par Theory
 * The polarisation needs \f$M_{nm}(\mathbf{k},\mathbf{q},\mathbf{G}) = \langle\psi_{n\mathbf{k}}|
 * e^{-i(\mathbf{q}+\mathbf{G})\cdot\mathbf{r}}|\psi_{m\mathbf{k}+\mathbf{q}}\rangle\f$. In the orbital basis this is
 * a contraction of the eigenvectors with
 * \f$a_{\mu,\nu\mathbf{R}}(\mathbf{Q}) = \int \phi_\mu(\mathbf{r})\, e^{-i\mathbf{Q}\cdot\mathbf{r}}\,
 * \phi_\nu(\mathbf{r}-\mathbf{R})\, d\mathbf{r}\f$, which lives on the sparse pattern of the overlap.
 * For \f$\mathbf{q}\neq 0\f$ the plane wave is not periodic in the cell, so each periodic image of the row orbital
 * carries the phase of its lattice vector.
 *
 * @par Algorithm
 * Both kernels read the cached host grid plan (\c grid_plan.hpp): orbital values per mesh point and atom image, with
 * the lattice shift of every image.
 *
 * @par Invariants
 * Plain C ABI (called through \c ctypes); no global state apart from the plan cache.
 *
 * @par SIESTA Mapping
 * None in SIESTA. The closest routine is the mesh integration of \c vmat.F90 with a complex, quasi-periodic potential.
 */

#pragma once

#include <cstdint>

extern "C" {

/**
 * @brief Matrix elements of quasi-periodic complex weights between orbital pairs of the sparse pattern.
 *
 * @par Theory
 * For weight fields \f$w_g(\mathbf{r}_p)\f$ on the mesh and a wavevector \f$\mathbf{q}\f$ (fractional),
 * \f$\mathrm{out}_g(e) = \Delta V \sum_p w_g(\mathbf{r}_p) \sum_{\mathbf{T}} e^{2\pi i \mathbf{q}\cdot\mathbf{T}}
 * \phi_\mu(\mathbf{r}_p + \mathbf{A}\mathbf{T})\, \phi_\nu(\mathbf{r}_p + \mathbf{A}\mathbf{T} - \mathbf{R}_e)\f$
 * for the edge \f$e = (\mu, \nu, \mathbf{R}_e)\f$. With \f$w_g(\mathbf{r}) = e^{-i(\mathbf{q}+\mathbf{G}_g)\cdot
 * \mathbf{r}}\f$ this is the mesh quadrature of \f$a_{\mu,\nu\mathbf{R}}(\mathbf{q}+\mathbf{G}_g)\f$.
 *
 * @par Algorithm
 * One pass over the mesh points; for every pair of atom images at a point the outer product of the stored orbital
 * values is added to the dense atom-pair block of each weight, with the phase of the row image. Threads take
 * contiguous point ranges with private blocks, which are then reduced onto the edges.
 *
 * @par Invariants
 * - Linear in the weights. With \c n_w = 1, a real weight and \c q = 0 the real part equals the potential matrix of
 *   the SCF.
 * - \f$\mathrm{out}_g(\bar e) = e^{2\pi i\mathbf{q}\cdot\mathbf{s}_e}\,\mathrm{out}_g(e)\f$ for the transposed edge
 *   \f$\bar e\f$ and the integer shift \f$\mathbf{s}_e\f$ of \f$e\f$, to rounding.
 *
 * @par SIESTA Mapping
 * None; generalises \c vmat.F90.
 *
 * @param positions Atomic positions \c (n_atoms, 3), Bohr.
 * @param cell Lattice vectors as columns, row-major \c (3, 3), Bohr.
 * @param pao_r_max Radial table extent per shell.
 * @param pao_rcut Cut-off radius per shell.
 * @param pao_l Angular momentum per shell.
 * @param pao_values Radial tables \c (n_shells, n_pao_pts).
 * @param orb_atom Atom of each orbital.
 * @param orb_g_shell Global shell of each orbital.
 * @param orb_m Magnetic quantum number of each orbital.
 * @param orb_rcut Cut-off radius of each orbital.
 * @param row_ptr CSR row pointer of the pattern.
 * @param dst_unit_orb Column orbital of each edge.
 * @param edge_cell_idx Cell-shift index of each edge.
 * @param cell_shifts Integer cell shifts \c (n_shifts, 3).
 * @param n_atoms Number of atoms.
 * @param n_orb Number of orbitals.
 * @param n_shells Number of radial shells.
 * @param n_pao_pts Points per radial table.
 * @param n_edges Number of pattern edges.
 * @param n_shifts Number of cell shifts.
 * @param n1 Mesh points along the first axis.
 * @param n2 Mesh points along the second axis.
 * @param n3 Mesh points along the third axis.
 * @param q_frac Wavevector in fractional reciprocal coordinates (3).
 * @param n_w Number of weight fields.
 * @param w_re Real parts of the weights \c (n_w, n1 n2 n3).
 * @param w_im Imaginary parts of the weights \c (n_w, n1 n2 n3).
 * @param out_re Real parts of the result \c (n_w, n_edges).
 * @param out_im Imaginary parts of the result \c (n_w, n_edges).
 * @return 0 on success; 1 if the plan has no atom-block representation (pattern too large).
 */
int32_t jsiesta_planewave_gather(
    const double* positions, const double* cell,
    const double* pao_r_max, const double* pao_rcut, const int32_t* pao_l, const double* pao_values,
    const int32_t* orb_atom, const int32_t* orb_g_shell, const int32_t* orb_m, const double* orb_rcut,
    const int32_t* row_ptr, const int32_t* dst_unit_orb, const int32_t* edge_cell_idx, const int32_t* cell_shifts,
    int32_t n_atoms, int32_t n_orb, int32_t n_shells, int32_t n_pao_pts, int32_t n_edges, int32_t n_shifts,
    int64_t n1, int64_t n2, int64_t n3,
    const double* q_frac, int32_t n_w, const double* w_re, const double* w_im, double* out_re, double* out_im);

/**
 * @brief Values of Bloch states on the mesh points of the unit cell.
 *
 * @par Theory
 * \f$\psi_s(\mathbf{r}_p) = \sum_{\mathbf{T}} e^{2\pi i\mathbf{k}\cdot\mathbf{T}} \sum_\nu c_{s\nu}\,
 * \phi_\nu(\mathbf{r}_p - \boldsymbol{\tau}_\nu - \mathbf{A}\mathbf{T})\f$, the Bloch sum in the convention of the
 * sparse matrices (phase of the lattice vector only).
 *
 * @par Algorithm
 * One pass over the mesh points and their atom images, threaded over point ranges.
 *
 * @par Invariants
 * Linear in the coefficients; \f$\psi(\mathbf{r}_p)\f$ times \f$e^{-i\mathbf{k}\cdot\mathbf{r}_p}\f$ is periodic.
 *
 * @par SIESTA Mapping
 * The wave-function output on the mesh of \c Src/wavefunctions.F90 / Denchar.
 *
 * @param positions Atomic positions \c (n_atoms, 3), Bohr.
 * @param cell Lattice vectors as columns, row-major \c (3, 3), Bohr.
 * @param pao_r_max Radial table extent per shell.
 * @param pao_rcut Cut-off radius per shell.
 * @param pao_l Angular momentum per shell.
 * @param pao_values Radial tables \c (n_shells, n_pao_pts).
 * @param orb_atom Atom of each orbital.
 * @param orb_g_shell Global shell of each orbital.
 * @param orb_m Magnetic quantum number of each orbital.
 * @param orb_rcut Cut-off radius of each orbital.
 * @param row_ptr CSR row pointer of the pattern.
 * @param dst_unit_orb Column orbital of each edge.
 * @param edge_cell_idx Cell-shift index of each edge.
 * @param cell_shifts Integer cell shifts \c (n_shifts, 3).
 * @param n_atoms Number of atoms.
 * @param n_orb Number of orbitals.
 * @param n_shells Number of radial shells.
 * @param n_pao_pts Points per radial table.
 * @param n_edges Number of pattern edges.
 * @param n_shifts Number of cell shifts.
 * @param n1 Mesh points along the first axis.
 * @param n2 Mesh points along the second axis.
 * @param n3 Mesh points along the third axis.
 * @param k_frac Wavevector in fractional reciprocal coordinates (3).
 * @param n_states Number of states.
 * @param c_re Real parts of the coefficients \c (n_states, n_orb).
 * @param c_im Imaginary parts of the coefficients \c (n_states, n_orb).
 * @param out_re Real parts of the states \c (n_states, n1 n2 n3).
 * @param out_im Imaginary parts of the states \c (n_states, n1 n2 n3).
 * @return 0 on success; 1 if the plan has no atom-block representation.
 */
int32_t jsiesta_bloch_states_on_mesh(
    const double* positions, const double* cell,
    const double* pao_r_max, const double* pao_rcut, const int32_t* pao_l, const double* pao_values,
    const int32_t* orb_atom, const int32_t* orb_g_shell, const int32_t* orb_m, const double* orb_rcut,
    const int32_t* row_ptr, const int32_t* dst_unit_orb, const int32_t* edge_cell_idx, const int32_t* cell_shifts,
    int32_t n_atoms, int32_t n_orb, int32_t n_shells, int32_t n_pao_pts, int32_t n_edges, int32_t n_shifts,
    int64_t n1, int64_t n2, int64_t n3,
    const double* k_frac, int32_t n_states, const double* c_re, const double* c_im, double* out_re, double* out_im);

}  // extern "C"
