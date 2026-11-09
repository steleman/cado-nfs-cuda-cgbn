#ifndef CADO_MATMUL_CUDA_KERNELS_H
#define CADO_MATMUL_CUDA_KERNELS_H

/* GPU sparse matrix times vector over GF(2), for the bwc "cuda" matmul
 * backend (matmul-cuda.cpp). Plain C interface so that the C++ side
 * needs no CUDA headers.
 *
 * The matrix comes in the cado-nfs matrix_u32 layout: for each "major"
 * index i (a row, or a column if stored transposed), its length, then
 * that many "minor" indices. It is uploaded as is.
 *
 *   gather  (the fast direction): dst[i] = XOR of src[j] over row i
 *   scatter (the other one):      dst[j] ^= src[i] for every entry
 *
 * Vector elements are "words" 64-bit words wide (1 for b64, 2 for b128,
 * 4 for b256).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bwc_cuda_mat;

/* Picks the device itself (see the .cu file), uploads q. Returns NULL
 * and prints a message on failure. */
struct bwc_cuda_mat * bwc_cuda_mat_create(const uint32_t * q, size_t qsize,
        unsigned int nmajor, unsigned int nminor, unsigned int words);

void bwc_cuda_mat_free(struct bwc_cuda_mat * M);

/* Host vectors. gather != 0: src has nminor elements, dst nmajor.
 * gather == 0: src has nmajor elements, dst nminor. */
void bwc_cuda_mat_mul(struct bwc_cuda_mat * M, void * dst, const void * src,
        int gather);

/* Device in use, and accumulated seconds in the kernel and in copies. */
int bwc_cuda_mat_device(const struct bwc_cuda_mat * M);
void bwc_cuda_mat_times(const struct bwc_cuda_mat * M, double * kernel,
        double * copies, unsigned long * calls);

#ifdef __cplusplus
}
#endif

#endif
