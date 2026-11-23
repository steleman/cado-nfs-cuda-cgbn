#ifndef CADO_SQRT_GPU_MUL_DEV_H
#define CADO_SQRT_GPU_MUL_DEV_H

/* Device-resident interface of the GPU multiplication (sqrt_gpu_mul.cu),
 * for code that keeps its integers on the GPU (the batch cofactorization,
 * sieve/ecm/batch-gpu.cu). Integers are arrays of 64-bit limbs, least
 * significant first, in the memory of the calling thread's GPU (the one
 * sgm_init / sgm_init_device gave it); the work goes in that thread's
 * stream (sgm_stream), asynchronously: synchronize the stream before
 * reading a result on the host. */

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

/* d_r[0 .. na+nb) = d_a[0 .. na) * d_b[0 .. nb); d_r must not overlap the
 * inputs (na, nb >= 1). Returns 1, or 0 if the GPU has no memory for this
 * product (d_r not written, the stream synchronized). */
int sgm_mul_dev(uint64_t * d_r, const uint64_t * d_a, size_t na,
        const uint64_t * d_b, size_t nb);

/* the calling thread's stream (and makes its GPU current) */
cudaStream_t sgm_stream(void);

#endif
