#ifndef CADO_LINGEN_GPU_BASECASE_HPP
#define CADO_LINGEN_GPU_BASECASE_HPP

/* Device side of lingen's binary basecase on the GPU (lingen_qcode_binary.cpp).
 *
 * The CPU keeps every decision (generator detection, the PLE of E_t, the
 * inverse of its L part) and turns each step's row permutation and inverse
 * into one explicit b x b bit matrix M; the GPU keeps pi (b x b, DX
 * coefficients) and E (b x m, L coefficients) resident as 0/1 bytes and
 * does the expensive part, M [pi_0 | ... | pi_{len-1} | E_{t+1} | ... ],
 * as INT8 GEMMs, then the shift by X of the pivot rows.
 *
 * Bit matrices cross the interface in bblas's bpack layout: 64 x 64
 * cells of 64 uint64_t rows, cell (bi, bj) at bi * nb + bj, element
 * (r, c) at bit c % 64 of row r % 64 of cell (r / 64, c / 64). */

#include <cstddef>
#include <cstdint>

struct lingen_gpu_bc;

/* NULL if there is no usable GPU or not enough memory. The context is
 * kept for the next call (destroy parks it) and reused when it fits. */
lingen_gpu_bc * lingen_gpu_bc_create(unsigned int b, unsigned int m, unsigned int L, unsigned int DX);
void lingen_gpu_bc_destroy(lingen_gpu_bc *);

/* seg 0: pi (coefficients of b columns), seg 1: E (m columns). Load nk
 * consecutive coefficients from bpack cells (each coefficient b x width) */
bool lingen_gpu_bc_load(lingen_gpu_bc *, int seg, unsigned int k0, unsigned int nk, const uint64_t * cells);
/* coefficient k of a segment into bpack cells */
bool lingen_gpu_bc_get(lingen_gpu_bc *, int seg, unsigned int k, uint64_t * cells);
/* pi_k <- M pi_k for k < pi_len, E_k <- M E_k for t < k < L (M: b x b bpack) */
bool lingen_gpu_bc_apply(lingen_gpu_bc *, const uint64_t * Mcells, unsigned int t, unsigned int pi_len);
/* rows r < ps: pi_{d+1} <- pi_d for d < pi_len - full, pi_0 <- 0; E_{d+1} <- E_d for t <= d < L - 1, E_t <- 0 */
bool lingen_gpu_bc_shift(lingen_gpu_bc *, unsigned int ps, unsigned int t, unsigned int pi_len, int full);
/* whether coefficient k of pi has a non-zero bit */
bool lingen_gpu_bc_pi_nonzero(lingen_gpu_bc *, unsigned int k, bool & nz);

/* One whole step, queued on the GPU's stream: E_t <- Et_post (E_t as the
 * PLE left it), then apply (M, on pi_0 .. pi_{u-1} and E_{t+1} ..) and
 * shift (ps, t, u, full) as above, u being an upper bound on pi's length
 * (coefficients beyond the length are zero, which M and the shift keep
 * zero). Before that work, E_{t+1} as it will be after the step (rows
 * < ps from Et_post, the others from M E_{t+1}) is computed and copied to
 * Enext (when t + 1 < L); the call returns once Enext is there, while
 * the rest of the step goes on on the GPU. */
bool lingen_gpu_bc_step(lingen_gpu_bc *, const uint64_t * Mcells, const uint64_t * Et_post,
                        unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext);
/* The same step with M built on the GPU: from L (b x m bpack, as
 * extract_LU leaves it: unit diagonal and the strictly lower part), M =
 * Lhat^-1 P, Lhat = [[L_top, 0], [L_bot, I]] (what mul_lt_ge after
 * invert_lower_triangular applies, the inverse being unique), P the row
 * permutation given by sigma^-1 (M[i][k] = Lhat^-1[i][sigma^-1(k)],
 * (P X)[i] = X[sigma(i)]). */
bool lingen_gpu_bc_step_L(lingen_gpu_bc *, const uint64_t * Lcells, const uint32_t * sigma_inv, const uint64_t * Et_post,
                          unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext);
/* the M of the last step, as bpack cells (checks) */
bool lingen_gpu_bc_get_M(lingen_gpu_bc *, uint64_t * Mcells);
/* nk consecutive coefficients of a segment into bpack cells, in one transfer */
bool lingen_gpu_bc_get_range(lingen_gpu_bc *, int seg, unsigned int k0, unsigned int nk, uint64_t * cells);
/* waits for the queued steps; len = 1 + the highest non-zero coefficient of pi */
bool lingen_gpu_bc_pi_length(lingen_gpu_bc *, unsigned int & len);

/* GPU PLE factorization of a b x m GF(2) matrix E_t (bpack layout) with row
 * priorities delta[0..b-1], bit-exact to bpack_view<uint64_t>::ple(delta).
 * Overwrites E_t in place with L\U and writes the npivs pivot row indices to
 * pivs_out[0..npivs-1]. Returns false if GPU resources are unavailable. */
bool lingen_gpu_bc_ple(lingen_gpu_bc *, uint64_t * Et_cells, const unsigned int * delta,
                       unsigned int * pivs_out, unsigned int & npivs);

#endif	/* CADO_LINGEN_GPU_BASECASE_HPP */
