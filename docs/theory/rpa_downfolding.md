# Down-folding with the Constrained Random Phase Approximation

## TheoryNode: theory.downfold_effective_model
For a chosen set of bands (the target space) the aim is a lattice model with hopping integrals $t_{ij}(\mathbf R)$
between localised orbitals $w_{i\mathbf R}$ of those bands and an interaction $U_{ijkl}(\mathbf R)$ screened by every
electronic transition that is not inside the target space (constrained random phase approximation, Aryasetiawan
*et al.*, Phys. Rev. B 70, 195104 (2004)). With the independent-particle polarisation $P = P_t + P_r$ split into the
transitions inside the target space and the rest, and the bare interaction $v$,

$$W_r = (1 - v P_r)^{-1} v, \qquad U_{ijkl}(\mathbf R) = \langle w_{i\mathbf 0} w_{j\mathbf 0} | W_r | w_{k\mathbf R} w_{l\mathbf R} \rangle .$$

With $P$ in place of $P_r$ this is the fully screened interaction of the random phase approximation, and
$1 - vP$ is its dielectric matrix. The static $P$, the dielectric matrix, the one-body part $t$ and the static interaction $U$ for separated bands exist so far; the stages are listed in
`docs/design/RPA_DOWNFOLDING_PLAN.md`.

## TheoryNode: theory.plane_wave_matrix_elements
In a plane-wave product basis, with cell volume $V$, spin degeneracy $g_s$, occupations $f$ and energies
$\varepsilon$,

$$P_{\mathbf G\mathbf G'}(\mathbf q, \omega) = \frac{g_s}{N_k V} \sum_{\mathbf k n m} \frac{(f_{n\mathbf k} - f_{m\mathbf k+\mathbf q})\, M_{nm}(\mathbf k,\mathbf q,\mathbf G)^*\, M_{nm}(\mathbf k,\mathbf q,\mathbf G')}{\omega + \varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q} + i\eta}, \qquad M_{nm}(\mathbf k,\mathbf q,\mathbf G) = \langle \psi_{n\mathbf k} | e^{-i(\mathbf q+\mathbf G)\cdot\mathbf r} | \psi_{m\mathbf k+\mathbf q} \rangle ,$$

where the integral runs over one cell. The Bloch states are those of the sparse matrices,
$\psi_{n\mathbf k}(\mathbf r) = \sum_{\mathbf T} e^{i\mathbf k\cdot\mathbf T} \sum_\nu C_{\nu n}(\mathbf k)\, \phi_\nu(\mathbf r - \boldsymbol\tau_\nu - \mathbf T)$
(`band_states`), with the phase of the lattice vector only. Inserting them,

$$M_{nm}(\mathbf k,\mathbf q,\mathbf G) = C_n(\mathbf k)^\dagger\, A(\mathbf k+\mathbf q;\, \mathbf q+\mathbf G)\, C_m(\mathbf k+\mathbf q), \qquad A_{\mu\nu}(\mathbf k';\mathbf Q) = \sum_{\mathbf R} e^{i\mathbf k'\cdot\mathbf R}\, a_{\mu,\nu\mathbf R}(\mathbf Q), \qquad a_{\mu,\nu\mathbf R}(\mathbf Q) = \int \phi_\mu(\mathbf r)\, e^{-i\mathbf Q\cdot\mathbf r}\, \phi_\nu(\mathbf r - \mathbf R)\, d\mathbf r .$$

The matrix $a(\mathbf Q)$ lives on the sparse pattern of the overlap, and $a(0) = S$. Because the orbitals are real,
$a_{\nu,\mu(-\mathbf R)}(\mathbf Q) = e^{i\mathbf Q\cdot\mathbf R}\, a_{\mu,\nu\mathbf R}(\mathbf Q)$, which gives
$M_{nm}(\mathbf k,\mathbf q,\mathbf G)^* = M_{mn}(\mathbf k+\mathbf q,-\mathbf q,-\mathbf G)$. Since the basis at
$\mathbf k+\mathbf q$ is not complete, $\sum_m |M_{nm}|^2 \le 1$: the part of $e^{i\mathbf Q\cdot\mathbf r}\psi_{n\mathbf k}$
outside the basis is missing from the sum over states, which is the basis-set error of the screening.

## TheoryNode: theory.plane_wave_mesh_quadrature
Both quantities are integrated on the real-space mesh of the self-consistent calculation, with points
$\mathbf r_p$ in the home cell and volume $\Delta V$ per point. The mesh stores, for every point, the periodic
images of the atoms whose orbitals reach it. An image with lattice vector $\mathbf T$ holds
$\phi(\mathbf r_p - \boldsymbol\tau - \mathbf T)$, the value of the home-cell orbital at $\mathbf r_p - \mathbf T$.
For $\mathbf q \ne 0$ the plane wave is not periodic, so every image carries the phase of its lattice vector:

$$a_{\mu,\nu\mathbf R}(\mathbf q+\mathbf G) \approx \Delta V \sum_p e^{-i(\mathbf q+\mathbf G)\cdot\mathbf r_p} \sum_{\mathbf T} e^{i\mathbf q\cdot\mathbf T}\, \phi_\mu(\mathbf r_p - \boldsymbol\tau_\mu - \mathbf T)\, \phi_\nu(\mathbf r_p - \boldsymbol\tau_\nu - \mathbf T - \mathbf R), \qquad \psi_{n\mathbf k}(\mathbf r_p) = \sum_{\mathbf T} e^{i\mathbf k\cdot\mathbf T} \sum_\nu C_{\nu n}\, \phi_\nu(\mathbf r_p - \boldsymbol\tau_\nu - \mathbf T) .$$

The second expression gives the matrix elements directly: $\psi^*_{n\mathbf k}\psi_{m\mathbf k+\mathbf q}\, e^{-i\mathbf q\cdot\mathbf r}$
is periodic, and its discrete Fourier transform is $M_{nm}(\mathbf k,\mathbf q,\mathbf G)/\Delta V$ for all
$\mathbf G$ at once. The two routes are the same quadrature (they agree to rounding, which tests the phases), and
the second is the faster one: for silicon with 26 orbitals, 172 plane waves and a 6x6x6 mesh of k-points, 5.4 s
per $\mathbf q$ against 47 s on a laptop. The quadrature error decreases slowly with the mesh cut-off (largest
change of a matrix element against a 400 Ry mesh: $1.3\times10^{-3}$ at 100 Ry, $3\times10^{-4}$ at 200 Ry), as for
the other mesh integrals of the method.

## TheoryNode: theory.static_polarisation_dielectric_matrix
At zero frequency the polarisation is real in the sense of a Hermitian, negative semi-definite matrix,

$$P_{\mathbf G\mathbf G'}(\mathbf q) = \frac{g_s}{N_k V} \sum_{\mathbf k n m} \frac{f_{n\mathbf k} - f_{m\mathbf k+\mathbf q}}{\varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q}}\, M_{nm}(\mathbf k,\mathbf q,\mathbf G)^*\, M_{nm}(\mathbf k,\mathbf q,\mathbf G') .$$

All bands of the basis enter, and the states at $\mathbf k+\mathbf q$ come from diagonalising the Hamiltonian
there, so $\mathbf q$ does not have to belong to the mesh. For a pair of equal energies the ratio is the derivative
of the occupation function. With time-reversal symmetry the pairs (occupied, empty) and (empty, occupied) give the
same contribution, so only one of them is computed. The symmetrised dielectric matrix and the macroscopic
dielectric constant are

$$\tilde\varepsilon_{\mathbf G\mathbf G'}(\mathbf q) = \delta_{\mathbf G\mathbf G'} - \frac{4\pi}{|\mathbf q+\mathbf G|\,|\mathbf q+\mathbf G'|}\, P_{\mathbf G\mathbf G'}(\mathbf q), \qquad \varepsilon_M = \lim_{\mathbf q\to 0} \frac{1}{[\tilde\varepsilon^{-1}(\mathbf q)]_{\mathbf 0\mathbf 0}} ,$$

and $1/\tilde\varepsilon_{\mathbf 0\mathbf 0}$ in place of the inverse gives the value without local fields. The
matrix $\tilde\varepsilon^{-1}$ is what ABINIT stores in its screening file, with the index order
$(\mathbf G, \mathbf G')$ of this formula.

## TheoryNode: theory.long_wavelength_overlap_correction
For $\mathbf q \to 0$ the head of $P$ must vanish as $|\mathbf q|^2$, because
$M_{nm}(\mathbf k,\mathbf q,\mathbf 0) \to \langle\psi_{n\mathbf k}|\psi_{m\mathbf k}\rangle = 0$ for $n \ne m$. The
limit is taken at a small finite $\mathbf q$ (default $10^{-3}$ in units of the reciprocal vectors), which avoids the
velocity operator and its commutator with the non-local pseudopotential. The states are orthogonal with the
two-centre overlap $S$, but the mesh integral uses the mesh overlap $a^{\rm mesh}(0) \ne S$ (difference
$10^{-5}$ at usual cut-offs), which leaves a constant in $M$ and a $1/|\mathbf q|^2$ divergence in the dielectric
constant. For the plane waves with $|\mathbf q+\mathbf G|$ below a tenth of the shortest reciprocal vector the
matrix element is therefore corrected with the mesh error of the overlap, carried at the centre $\mathbf c_e$ of
each orbital pair $e = (\mu, \nu\mathbf R)$:

$$M_{nm} \leftarrow M_{nm} - C_n(\mathbf k)^\dagger \Big[ \sum_{\mathbf R} e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}\, \big(a^{\rm mesh}_{\mu,\nu\mathbf R}(0) - S_{\mu,\nu\mathbf R}\big)\, e^{-i(\mathbf q+\mathbf G)\cdot\mathbf c_e} \Big] C_m(\mathbf k+\mathbf q) .$$

For silicon the dielectric constant then changes by $2\times10^{-3}$ between $|\mathbf q| = 10^{-3}$ and $10^{-4}$;
without the correction it goes from 21.3 to 25.2.

## TheoryNode: theory.polarisation_closure_correction
The sum over empty states stops at the bands of the orbital basis. For an occupied state $v$ the weight missing
from the sum is known exactly from the completeness of the full Hilbert space, and the f-sum rule gives the first
energy moment of the missing transitions (with $\mathbf Q = \mathbf q+\mathbf G$, in Hartree atomic units, the
commutator of the non-local pseudopotential neglected):

$$D^v_{\mathbf G\mathbf G'} = \langle v | e^{i\mathbf Q\cdot\mathbf r} e^{-i\mathbf Q'\cdot\mathbf r} | v \rangle - \sum_{m \in \text{basis}} M_{vm}(\mathbf G)^* M_{vm}(\mathbf G'), \qquad \Delta^v_{\mathbf G} = \frac{1}{D^v_{\mathbf G\mathbf G}} \Big[ \tfrac12 |\mathbf Q|^2 + \mathbf Q\cdot\langle v|\mathbf p|v\rangle - \sum_{m \in \text{basis}} (\varepsilon_m - \varepsilon_v)\, |M_{vm}(\mathbf G)|^2 \Big] .$$

The missing transitions are replaced by one effective transition per plane wave at the energy $\Delta$, which adds

$$\delta P_{\mathbf G\mathbf G'}(\mathbf q) = -\frac{2 g_s}{N_k V} \sum_{\mathbf k v} f_{v\mathbf k}\, \frac{D^v_{\mathbf G\mathbf G'}}{\sqrt{\Delta^v_{\mathbf G}\, \Delta^v_{\mathbf G'}}}$$

to the polarisation. Nothing is fitted. The term is left out where it is a ratio of two small numbers: for a missing
weight below $10^{-8}$, a non-positive moment, a plane wave for which the basis already carries more than 90 % of
the sum rule, and the head at $\mathbf q \to 0$. Measured for silicon against ABINIT (4x4x4 mesh of k-points,
largest error of the screening $1 - \tilde\varepsilon^{-1}_{\mathbf G\mathbf G}$ over the plane waves beyond the
head, five wave vectors): DZP 38 % without and 6 % with the term; a basis with an f shell 19 % and 2 %. It is an
estimate of the missing screening, not a converged sum, and has been tested on silicon only.

## TheoryNode: theory.projected_localised_orbitals
For $N_w$ bands separated from all others and $N_w$ trial orbitals $g_j$ (linear combinations of basis orbitals,
with Bloch sums $g_{j\mathbf k}$), the projections onto the target bands and their symmetric orthonormalisation are

$$A_{nj}(\mathbf k) = \langle \psi_{n\mathbf k} | g_{j\mathbf k} \rangle = \big[ C(\mathbf k)^\dagger S(\mathbf k)\, g(\mathbf k) \big]_{nj}, \qquad T(\mathbf k) = A\,(A^\dagger A)^{-1/2} .$$

$T$ is unitary and depends only on the projector onto the target bands, not on the phases of the eigenvectors, so
the rotated states $\tilde\psi_{j\mathbf k} = \sum_n \psi_{n\mathbf k} T_{nj}(\mathbf k)$ are smooth in $\mathbf k$
as long as the singular values of $A$ stay away from zero. They define the localised orbitals and the one-body part
of the model:

$$w_{j\mathbf R}(\mathbf r) = \frac{1}{N_k} \sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R}\, \tilde\psi_{j\mathbf k}(\mathbf r), \qquad t_{ij}(\mathbf R) = \langle w_{i\mathbf 0} | H | w_{j\mathbf R} \rangle = \frac{1}{N_k} \sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R}\, \big[ T^\dagger \varepsilon\, T \big]_{ij}(\mathbf k), \qquad n_{ij} = \frac{g_s}{N_k} \sum_{\mathbf k} \big[ T^\dagger f\, T \big]_{ij}(\mathbf k) .$$

A mesh of $N_1 N_2 N_3$ k-points resolves lattice vectors modulo the corresponding supercell; the representative
inside the Wigner-Seitz cell of the supercell is used, with weight one over the number of equivalent
representatives on its surface. The sum $\sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R} t(\mathbf R)$ then gives the
target bands exactly at the mesh points and interpolates between them, with an error set by the decay of
$t(\mathbf R)$. These are the projected Wannier functions used as the starting point of Wannier90 and as projectors
in DFT+DMFT; they are not maximally localised. The orbital on the real-space mesh of the supercell follows from
$\tilde\psi_{j\mathbf k}(\mathbf r + \mathbf T) = e^{i\mathbf k\cdot\mathbf T}\tilde\psi_{j\mathbf k}(\mathbf r)$ by
one discrete Fourier transform over the k-mesh; the centre and the quadratic spread
$\langle r^2\rangle - \langle\mathbf r\rangle^2$ are integrated there with the nearest image of each point.

## TheoryNode: theory.constrained_rpa_interaction
With the pair densities $\rho_{ij}(\mathbf r) = w_{i\mathbf 0}(\mathbf r)^* w_{j\mathbf 0}(\mathbf r)$ of the localised
orbitals and their Fourier coefficients
$\rho_{ij}(\mathbf Q) = \int \rho_{ij}(\mathbf r)\, e^{-i\mathbf Q\cdot\mathbf r}\, d\mathbf r$, the Coulomb integrals in
charge-density order are

$$(ij|W|kl)(\mathbf R) = \int\!\!\int w_{i\mathbf 0}(\mathbf r)^* w_{j\mathbf 0}(\mathbf r)\, W(\mathbf r,\mathbf r')\, w_{k\mathbf R}(\mathbf r')^* w_{l\mathbf R}(\mathbf r')\, d\mathbf r\, d\mathbf r' = \frac{1}{N_q V} \sum_{\mathbf q} e^{i\mathbf q\cdot\mathbf R} \sum_{\mathbf G\mathbf G'} \rho_{ij}(\mathbf q+\mathbf G)\, W_{\mathbf G\mathbf G'}(\mathbf q)\, \rho_{lk}(\mathbf q+\mathbf G')^*, \qquad W_{\mathbf G\mathbf G'}(\mathbf q) = \frac{4\pi\, \tilde\varepsilon^{-1}_{\mathbf G\mathbf G'}(\mathbf q)}{|\mathbf q+\mathbf G|\,|\mathbf q+\mathbf G'|} ,$$

with the matrices in the index convention of the polarisation above. The bare interaction has
$\tilde\varepsilon^{-1} = 1$; the interaction $U$ of the model uses the dielectric matrix of the constrained
polarisation $P_r$, the sum over all transitions except those between two target bands. The usual on-site
parameters are $U = (ii|ii)$, $U' = (ii|jj)$ and $J = (ij|ji)$. The localised orbital is periodic in the supercell of
the k-mesh, so one Fourier transform of $w_i^* w_j$ on the real-space mesh of that supercell gives
$\rho_{ij}(\mathbf q+\mathbf G)$ for every wavevector of the mesh. The bare part is summed up to a high cut-off and
the screening part $\tilde\varepsilon^{-1} - 1$ in the smaller product basis of the dielectric matrix.

The term $\mathbf q+\mathbf G = 0$ is an integrable singularity. It is replaced by the difference between the integral
and the mesh sum of an auxiliary function with the same singularity (Gygi and Baldereschi, Phys. Rev. B 34, 4405
(1986)):

$$\frac{1}{N_q V}\, \frac{4\pi}{Q^2}\Big|_{\mathbf Q = 0} \;\to\; 4\pi D, \qquad D = \frac{1}{(2\pi)^3} \int \frac{e^{-\alpha Q^2}}{Q^2}\, d\mathbf Q - \frac{1}{N_q V} \Big[ \sum_{\mathbf Q \ne 0} \frac{e^{-\alpha Q^2}}{Q^2} - \alpha \Big] ,$$

multiplied by $\tilde\varepsilon^{-1}_{\mathbf 0\mathbf 0}(\mathbf q \to 0)$ for the screened interaction, which is
taken at a small finite wavevector; the wings of the matrix at $\mathbf q = 0$, odd in the direction of $\mathbf q$,
are left out. For a Gaussian charge in a cubic cell of 6 Bohr the sum with this term is within $3.6\times10^{-3}$ and
$4.5\times10^{-4}$ Ha of the exact self-interaction for 2 and 4 divisions (without it, 0.23 and 0.12 Ha away).

A space-group operation $\{\mathbf W|\mathbf t\}$ relates the matrices at $\mathbf Q' = \mathbf W^{-T}\mathbf Q$
(fractional reciprocal coordinates) to those at $\mathbf Q$, and time reversal those at $-\mathbf Q$:

$$X(\mathbf Q'_1, \mathbf Q'_2) = e^{2\pi i\mathbf Q'_1\cdot\mathbf t}\, X(\mathbf Q_1, \mathbf Q_2)\, e^{-2\pi i\mathbf Q'_2\cdot\mathbf t}, \qquad X(-\mathbf Q_1, -\mathbf Q_2) = X(\mathbf Q_1, \mathbf Q_2)^* ,$$

so the dielectric matrix is computed only for the wavevectors that are not related by symmetry.

## TheoryNode: theory.entangled_bands_constrained_rpa
When the bands of the model cross other bands, the target space is not a set of band indices. With $N_w$ trial
orbitals and the $N_b(\mathbf k) \ge N_w$ bands of an outer set, the projections $A = C^\dagger S g$ on these bands
give an $N_w$-dimensional subspace with the orthonormal basis

$$T(\mathbf k) = A\,(A^\dagger A)^{-1/2}, \qquad T^\dagger T = 1, \qquad T\ \text{of size}\ N_b \times N_w ,$$

and the model Hamiltonian $T^\dagger \varepsilon T$. Bands inside a frozen energy window are kept in the subspace
exactly; the trial orbitals then supply only the remaining directions, the leading left singular vectors of their
projections on the other bands. Two definitions of the constrained polarisation are in use.

Disentanglement (Miyake, Aryasetiawan and Imada, Phys. Rev. B 80, 155134 (2009)). The Hamiltonian is diagonalised
inside the subspace and inside its orthogonal complement within the outer bands, and the coupling between the two is
dropped:

$$\tilde\psi_{a\mathbf k} = \sum_n \psi_{n\mathbf k}\, [T V]_{na}, \quad V^\dagger (T^\dagger \varepsilon T) V = \tilde\varepsilon^{\,d}; \qquad \tilde\psi_{r\mathbf k} = \sum_n \psi_{n\mathbf k}\, [T_\perp V_\perp]_{nr}, \quad V_\perp^\dagger (T_\perp^\dagger \varepsilon T_\perp) V_\perp = \tilde\varepsilon^{\,r} .$$

In this band structure the model states are separated from the rest by construction, and $P_r$ is the polarisation
of all its transitions except those between two model states. The rotation is unitary within the outer bands, so
the space of all states is unchanged.

Weighted method (Şaşıoğlu, Friedrich and Blügel, Phys. Rev. B 83, 121101 (2011)). The Kohn-Sham states are kept and
each transition is weighted with the probability that not both of its states are in the target space,

$$P_r = \sum_{n\mathbf k,\, m\mathbf k+\mathbf q} \big[ 1 - p_n(\mathbf k)\, p_m(\mathbf k+\mathbf q) \big]\, (\ldots), \qquad p_n(\mathbf k) = \sum_{j \in \mathrm{corr}} |T_{nj}(\mathbf k)|^2 ,$$

where the sum over $j$ runs over the orbitals whose mutual screening is removed (all of them, or the correlated
shell of a larger model). For separated bands $T$ is unitary, the disentangled states are the target bands and
$p_n = 1$ for them, so both definitions reduce to the exclusion of the target bands; this limit is tested. For
entangled bands they differ by construction, and both are reported.

## TheoryNode: theory.truncated_coulomb_layer

A layer is computed in a cell that repeats it along its normal with a period $L$. The Coulomb interaction between
the layer and its periodic images is long-ranged, so the screening and the interaction of the model depend on $L$
and converge slowly. The interaction is therefore cut off at a distance $L/2$ along the normal (Ismail-Beigi, Phys.
Rev. B 73, 233103 (2006)). For wavevectors with $Q_z$ a multiple of $2\pi/L$ its Fourier transform is

$$v(\mathbf Q) = \frac{4\pi}{Q^2} \Big[ 1 - e^{-Q_\parallel L/2} \cos(Q_z L/2) \Big] ,$$

which is exact when the charge of the layer is thinner than $L/2$. It is used in the dielectric matrix,
$\tilde\epsilon = 1 - v^{1/2} P v^{1/2}$, and in the interaction, $W = v^{1/2} \tilde\epsilon^{-1} v^{1/2}$. For
$Q_z = 0$ and small $Q_\parallel$ it tends to $2\pi L/Q_\parallel - \pi L^2/2$, the interaction of a
two-dimensional system, and two things change with respect to a crystal.

The singularity of the sum over wavevectors is $1/Q_\parallel$ in a plane. With the auxiliary function
$2\pi L\, e^{-\alpha Q^2}/Q$ on the wavevectors of the plane $Q_z = 0$ the term of zero wavevector is replaced by

$$\frac{1}{2}\sqrt{\frac{\pi}{\alpha}} - \frac{1}{N_q V} \Big[ \sum_{\mathbf Q_\parallel \ne 0} \frac{2\pi L\, e^{-\alpha Q_\parallel^2}}{Q_\parallel} + \frac{\pi L^2}{2} \Big]$$

times the pair densities at zero wavevector.

A layer does not screen at long wavelength. The polarisation of an insulating layer vanishes as $Q_\parallel^2$
and the interaction diverges as $1/Q_\parallel$, so the head of the inverse dielectric matrix is

$$\tilde\epsilon^{-1}_{\mathbf{00}}(\mathbf q) \simeq \frac{1}{1 + a q}, \qquad a = 2\pi\alpha_{2D} ,$$

with the polarisability $\alpha_{2D}$ of the layer. The screening part of the head, $(\tilde\epsilon^{-1}_{\mathbf{00}} - 1)\, v$,
has the finite limit $-2\pi L a$ and varies on the scale $1/a$, which is not small against the spacing of the
mesh. The term of $\mathbf q = 0$ is therefore the mean of this expression over a disc of radius $r$ with the area
of one wavevector of the mesh,

$$\Big\langle (\tilde\epsilon^{-1}_{\mathbf{00}} - 1)\, v \Big\rangle = -2\pi L a\, \frac{2\,[\,a r - \ln(1 + a r)\,]}{(a r)^2}, \qquad \pi r^2 = \frac{(2\pi)^2 L}{N_q V} ,$$

with $a$ from the head at a small wavevector in the plane. At long distance the interaction of the model is the
bare one, $1/R$.

## TheoryNode: theory.frequency_and_spin_dependent_screening

At an imaginary frequency $i\omega$ the polarisation is

$$P_{\mathbf G\mathbf G'}(\mathbf q, i\omega) = \frac{g_s}{N_k V} \sum_{\mathbf k} \sum_{nm} \frac{f_{n\mathbf k} - f_{m\mathbf k+\mathbf q}}{\varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q} + i\omega}\, M_{nm}^*(\mathbf G)\, M_{nm}(\mathbf G') .$$

With time-reversal symmetry a transition and its reversed partner have the same matrix elements, and their sum
replaces $1/\Delta$ by a real, even function of the frequency,

$$\frac{1}{\Delta + i\omega} + \frac{1}{\Delta - i\omega} = \frac{2\Delta}{\Delta^2 + \omega^2}, \qquad \Delta = \varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q} ,$$

so the matrix stays Hermitian and negative semi-definite, decreases in magnitude with the frequency and falls as
$\omega^{-2}$. No broadening enters. The closure term for the states outside the basis uses the same function of
its mean excitation energy; because it is built from the missing part of the f-sum rule, the coefficient of
$\omega^{-2}$ is then the complete one. The screened interaction $W_r(i\omega)$ rises from the static value to the
bare interaction.

For a spin-polarised calculation each spin channel has its own states and its own polarisation $P^\sigma$ (the
formula above with $g_s = 1$). The screening acts on the charge, so the dielectric matrix contains their sum,

$$\tilde\epsilon = 1 - v^{1/2} \big( P^\uparrow + P^\downarrow \big) v^{1/2} ,$$

with the transitions inside the target bands left out in each channel. The localised orbitals depend on the spin,
and the interaction is given for every pair of spins,

$$U^{\sigma\sigma'}_{ijkl}(\mathbf R) = \frac{1}{N_q V} \sum_{\mathbf q} e^{-i\mathbf q\cdot\mathbf R} \sum_{\mathbf G\mathbf G'} \rho^{\sigma}_{ji}(\mathbf q+\mathbf G)^*\, W_{\mathbf G\mathbf G'}(\mathbf q)\, \rho^{\sigma'}_{kl}(\mathbf q+\mathbf G') .$$

For equal channels this is the interaction of the unpolarised calculation.

## TheoryNode: theory.downfolded_model_conventions

The result of the down-folding is the lattice model

$$H = \sum_{ij\mathbf R\sigma} t_{ij}(\mathbf R)\, c^\dagger_{i\mathbf 0\sigma} c_{j\mathbf R\sigma} + \frac{1}{2} \sum_{ijkl}\sum_{\sigma\sigma'} U_{ijkl}\, c^\dagger_{i\sigma} c^\dagger_{j\sigma'} c_{l\sigma'} c_{k\sigma} , \qquad U_{ijkl} = (ik|U|jl) ,$$

written here for the interaction inside one cell. The integrals are stored in charge-density order, $(ij|U|kl)$
with the orbitals $i$, $j$ of one electron and $k$, $l$ of the other; the array $U_{ijkl}$ of the operator order
above, which is the one of the interaction Hamiltonians of TRIQS, is its transposition. For a density-density
Hamiltonian the two-index matrices are

$$U^{\sigma\bar\sigma}_{ij} = (ii|U|jj), \qquad U^{\sigma\sigma}_{ij} = (ii|U|jj) - (ij|U|ji) .$$

The hopping integrals $t_{ij}(\mathbf R) = \langle w_{i\mathbf 0}|H_{KS}|w_{j\mathbf R}\rangle$ are given on the
lattice vectors of the Wigner-Seitz cell of the supercell of the k-mesh with their degeneracies $d(\mathbf R)$, so
that $H(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\, t(\mathbf R)/d(\mathbf R)$; this is the content
and the convention of the `_hr.dat` file of Wannier90.

The Kohn-Sham Hamiltonian already contains a mean field of the electrons of the model. The model is therefore
given together with the occupation matrix $n_{ij} = \langle w_i|\hat\rho|w_j\rangle$ (both spins) and the Hartree and
exchange potentials of the model interaction in the cell,

$$v^H_{ij} = \sum_{kl} (ij|U|lk)\, n_{kl}, \qquad v^x_{ij} = -\frac{1}{2} \sum_{kl} (ik|U|lj)\, n_{kl} ,$$

from which a model solver builds the double-counting correction of its choice. The interaction energy of the
mean-field state, $\frac{1}{2}\sum_{ij} (v^H + v^x)_{ij}\, n_{ji}$, equals the expectation value of the second term
of $H$ evaluated with Wick's theorem; this identity ties the two index conventions together and is tested.

## TheoryNode: theory.charge_self_consistency

A many-body solution of the model changes the occupations of the target bands, and with them the electron density
from which the Kohn-Sham potential was built. In the gauge of the localised orbitals the Kohn-Sham occupation
matrix of one spin at a k-point is $N^{KS}(\mathbf k) = T^\dagger(\mathbf k) f(\mathbf k) T(\mathbf k)$. Dynamical
mean-field theory gives the lattice Green's function with a local self-energy and its occupation matrix,

$$G(\mathbf k, i\omega_n) = \big[ (i\omega_n + \mu) - H^w(\mathbf k) - \Sigma(i\omega_n) \big]^{-1}, \qquad N(\mathbf k) = \frac{1}{\beta} \sum_n G(\mathbf k, i\omega_n)\, e^{i\omega_n 0^+} ,$$

with the chemical potential $\mu$ fixed by the number of electrons of the model. The sum is evaluated as the Fermi function of $H^w(\mathbf k) + \Sigma(\infty) - \mu$ plus the sum of the difference between $G$ and the Green's function of that static Hamiltonian, which decays as $\omega^{-3}$. The density matrix of the crystal changes by

$$\Delta D_{\mu,\nu\mathbf R} = \frac{g_s}{N_k} \sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R} \big[ A(\mathbf k)\, \big( N(\mathbf k) - N^{KS}(\mathbf k) \big)\, A^\dagger(\mathbf k) \big]_{\mu\nu}, \qquad A(\mathbf k) = C(\mathbf k)\, T(\mathbf k) ,$$

where $A$ holds the coefficients of the rotated Bloch states in the orbital basis. Because the two occupation
matrices have the same trace, the correction carries no charge. The Kohn-Sham equations are then solved for the
density of $D^{KS}[H] + \Delta D$ with $\Delta D$ fixed, which gives new bands, a new model and a new correction;
the fixed point of this outer cycle is the charge self-consistent solution. The Kohn-Sham energy functional
evaluated with the corrected density matrix contains the one-body energy of the redistributed electrons,
$\mathrm{Tr}[\Delta D\, H_0]$; the interaction energy of the model and its double counting are added by the solver.

Two identities test the cycle without a many-body solver. With $\Sigma = 0$ and $\beta^{-1}$ equal to the
electronic temperature, $N = N^{KS}$ and the correction vanishes. With a "solver" that returns the Fermi-Dirac
occupations of the model bands at another temperature, the fixed point of the cycle is the ordinary Kohn-Sham
calculation at that temperature, when the target bands are the only partially occupied ones.

When all orbitals of the model are correlated and equivalent, an orbital-independent double-counting potential
only shifts $\mu$ and drops out. Otherwise a double-counting term must be chosen; none is implemented.

