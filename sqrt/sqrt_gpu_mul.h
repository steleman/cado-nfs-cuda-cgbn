#ifndef CADO_SQRT_GPU_MUL_H
#define CADO_SQRT_GPU_MUL_H

/* Multiplication of large integers on the GPU (sqrt_gpu_mul.cu), for the
 * square root's product trees and lifting, whose time is GMP's FFT
 * multiplication of numbers of millions of bits. These are far beyond the
 * fixed widths of CGBN; this is an NTT: the operands are cut into 64-bit
 * pieces, convolved modulo three primes below 2^62 (each convolution
 * coefficient is below n 2^128 < 2^183, the product of the primes),
 * recombined by CRT, and the carries are propagated on the GPU too
 * (carry-lookahead scan); sqrt_gpu_mul_dev.h keeps everything there. The
 * product is exact: the same integer as mpz_mul's.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 0 if there is no usable GPU */
int sgm_init(void);
/* the same, on that one device only (modulo the device count): the las
 * batch cofactorization uses the GPU its las claimed. Only the first
 * call of sgm_init / sgm_init_device chooses. */
int sgm_init_device(int device);

/* r[0 .. na+nb) = a[0 .. na) * b[0 .. nb), 64-bit limbs, least
 * significant first (na, nb >= 1). Thread-safe: the products of several
 * threads run at the same time, the large ones as the GPU's memory allows
 * (they wait for each other). Returns 1, or 0 if the GPU has no memory
 * for this product (r not written: the caller multiplies on the CPU). */
int sgm_mul(uint64_t * r, const uint64_t * a, size_t na,
        const uint64_t * b, size_t nb);

/* time and number of the GPU products, number of products refused */
void sgm_stats(double * seconds, unsigned long * calls,
        unsigned long * cpu_calls);
/* the number of GPUs used (logical ones with CADO_GPU_SIMULATE_NDEV) */
int sgm_ngpu(void);

#ifdef __cplusplus
}
#endif

#endif
