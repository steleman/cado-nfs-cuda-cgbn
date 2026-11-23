#ifndef CADO_SQRT_GPU_MPZ_HPP
#define CADO_SQRT_GPU_MPZ_HPP

/* mpz_t front end of the GPU multiplication (sqrt_gpu_mul.cu), shared by
 * the square root (sqrt_gpu.cpp) and the batch cofactorization
 * (sieve/ecm/batch.cpp). Both install sgm_mpz_mul as cado_mpz_mul_hook
 * (utils/gmp_mul_hook.hpp). Only built with CUDA. */

#include <gmp.h>

/* r = a * b, the same integer as mpz_mul's. r may be a or b. Falls back
 * to mpz_mul when the GPU has no memory for the product. */
void sgm_mpz_mul (mpz_ptr r, mpz_srcptr a, mpz_srcptr b);

/* when set, every GPU product is compared with mpz_mul (abort on a
 * difference); `who` names the caller in the message */
void sgm_mpz_set_check (bool check, const char * who);

#endif
