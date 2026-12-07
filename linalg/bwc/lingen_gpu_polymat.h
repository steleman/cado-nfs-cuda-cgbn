#ifndef CADO_LINGEN_GPU_POLYMAT_H
#define CADO_LINGEN_GPU_POLYMAT_H

/* Products of matrices of GF(2) polynomials on the GPU, for lingen_b64.
 *
 * A matrix is stored as lingen's matpoly<true> stores it: entry (i, j) of
 * a p x q matrix is a polynomial in w consecutive 64-bit words at
 * x + (i*q + j)*w, bit k being the coefficient of x^k.
 *
 * C = A * B over GF(2)[x] is the integer product of the 0/1 polynomial
 * matrices reduced mod 2, so the GPU computes it with INT8 tensor-core
 * GEMMs: for short polynomials one strided-batched GEMM over all output
 * coefficients; for long ones an exact NTT modulo a prime above the
 * coefficient counts, the frequency-wise products of the matrices mod
 * that prime being INT8 GEMMs on balanced base-256 digits. The result is
 * bit for bit the CPU's (gf2x_mul per entry).
 *
 * CADO_LINGEN_GPU=0 keeps everything on the CPU; CADO_LINGEN_GPU_CHECK=1
 * computes every GPU product on the CPU too and aborts on a difference;
 * CADO_LINGEN_GPU_VERBOSE=1 prints every product; CADO_LINGEN_GPU_DEVICE
 * picks the device (default: the first). */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if a GPU is usable for the products (CADO_LINGEN_GPU is not 0, a
 * device is there, and the kernels load on it). lingen_gpu=1 checks
 * this before it starts. */
int lingen_gpu_usable(void);

/* 1 if the product of a p x q matrix of La-coefficient polynomials by a
 * q x r one of Lb coefficients is to be done on the GPU: a usable GPU,
 * enough work, and within the range of the transforms. */
int lingen_gpu_wants(unsigned int p, unsigned int q, unsigned int r,
                     size_t La, size_t Lb);

/* C (p x r entries of wc words) ^= coefficients [u0, u0+nu) of A * B,
 * shifted down by u0 (u0 = 0, nu = La + Lb - 1: the product; the middle
 * product takes u0 = min(La, Lb) - 1). A has wa words per entry, B wb.
 * Bits of C at or beyond nu are not touched. Returns 1 if done, 0 if not
 * (the caller then computes it). */
int lingen_gpu_polymat_mul(uint64_t * C, size_t wc,
                           const uint64_t * A, size_t wa,
                           const uint64_t * B, size_t wb,
                           unsigned int p, unsigned int q, unsigned int r,
                           size_t La, size_t Lb, size_t u0, size_t nu);

#ifdef __cplusplus
}
#endif

#endif	/* CADO_LINGEN_GPU_POLYMAT_H */
