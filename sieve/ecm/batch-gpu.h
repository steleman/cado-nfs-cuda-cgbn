#ifndef CADO_SIEVE_ECM_BATCH_GPU_H
#define CADO_SIEVE_ECM_BATCH_GPU_H

/* Batch cofactorization on the GPU (batch-gpu.cu): the parts of
 * batch.cpp that run entirely in GPU memory. Only built with CUDA; the
 * GPU multiplication (sqrt/sqrt_gpu_mul.cu) must be initialized first
 * (batch.cpp, batch_gpu_init). */

#include <gmp.h>
#include <stddef.h>

/* r = P mod T, for T of exactly N bits and X = floor(2^(2N) / T): Barrett
 * reduction over P in limb-aligned blocks of at most N bits, from the top,
 * entirely on the GPU. P is kept on the GPU between calls (the batch
 * product of primes does not change during a run; it is uploaded again if
 * a different one is given). Returns false (r unchanged) if the GPU has no
 * memory for it. */
bool batch_gpu_mod (mpz_ptr r, mpz_srcptr P, mpz_srcptr T, mpz_srcptr X,
        size_t N);

/* keep[i] = whether find_smooth_groups keeps cofactor c[i] (two 64-bit
 * limbs each, below 2^128): c = 1, c <= 2^lpb, or 2^(2 batchlpb) <= c <=
 * 2^batchmfb and c composite by the same BPSW test as GMP's
 * mpz_probab_prime_p(c, 1). False if the bounds do not fit 128 bits or
 * the GPU has no memory (keep not written). */
#include <stdint.h>
bool batch_gpu_classify (uint8_t * keep, const uint64_t * c, size_t n,
        unsigned lpb, unsigned batchlpb, unsigned batchmfb);

/* The whole smoothness test of find_smooth_groups for one side, on the
 * GPU: product tree of the cofactors c[i] (two limbs each, below 2^128),
 * the root's scaled remainder by root(T, nbits(T), guard, arg) (the host
 * computes floor((P mod T) 2^(nbits + guard) / T) in place, see
 * batch.cpp), the scaled remainder tree, the leaves' gcd loops and the
 * decisions (as batch_gpu_classify). times (if not null): product tree,
 * root, the rest (seconds). False if the bounds do not fit 128 bits or
 * the GPU has no memory (keep not written). */
bool batch_gpu_smooth (uint8_t * keep, const uint64_t * c, size_t n,
        void (*root)(mpz_ptr, size_t, size_t, void *), void * arg,
        unsigned lpb, unsigned batchlpb, unsigned batchmfb, double * times);

/* factor() on the GPU, one side at a time (batch.cpp): for each candidate
 * the norm |F(a, b)| (coefficients and the result in nw limbs, two's
 * complement: the host makes sure the norm fits), divided exactly by the
 * cofactor (two limbs, 0 for none) and the special-q's primes on that
 * side (up to 4), then trial divided by the small primes SP (with the
 * cofactor). Out: n and cofac after that, the small primes found (with
 * multiplicity, up to BGF_MAXSP), and a flag for items to redo on the
 * CPU. False if the GPU cannot do it at all. */
#define BGF_MAXSP_H 64
struct bgf_side {
    size_t n;
    int nw, deg;
    const uint64_t * coeffs;    /* (deg + 1) nw limbs */
    const int64_t * a;
    const uint64_t * b;
    const uint64_t * cof;       /* 2 n */
    const uint64_t * sq;        /* 4 n */
    const uint8_t * nsq;        /* n */
    const uint32_t * SP;
    size_t nSP;
};
struct bgf_out {
    uint64_t * N;       /* n nw */
    uint64_t * C;       /* 2 n */
    uint8_t * flag;     /* n */
    uint32_t * sp;      /* n BGF_MAXSP_H */
    uint16_t * nsp;     /* n */
};
bool batch_gpu_factor_side (bgf_side const & in, bgf_out & out);

/* prime[i] = the BPSW verdict for c[i] (tests) */
bool batch_gpu_bpsw (uint8_t * prime, const uint64_t * c, size_t n);

#endif
