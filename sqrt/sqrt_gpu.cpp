#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <gmp.h>

#include "gmp_mul_hook.hpp"
#include "macros.h"
#include "sqrt_gpu.hpp"

#ifdef HAVE_CUDA
#include "sqrt_gpu_mul.h"
#include "sqrt_gpu_mpz.hpp"

void sqrt_gpu_init ()
{
    static_assert (sizeof (mp_limb_t) == sizeof (uint64_t), "64-bit limbs");
    const char * e = getenv ("CADO_SQRT_GPU");
    if (e && e[0] == '0')
        return;
    if (!sgm_init ())
        return;
    sgm_mpz_set_check (getenv ("CADO_SQRT_GPU_CHECK") != nullptr, "sqrt GPU");
    const char * m = getenv ("CADO_SQRT_GPU_MIN");
    cado_mpz_mul_hook_threshold = m ? strtoul (m, nullptr, 10) : 32768;
    cado_mpz_mul_hook = sgm_mpz_mul;
}

void sqrt_gpu_report ()
{
    if (!cado_mpz_mul_hook || !getenv ("CADO_SQRT_GPU_VERBOSE"))
        return;
    double sec;
    unsigned long calls, cpu_calls;
    sgm_stats (&sec, &calls, &cpu_calls);
    fprintf (stderr, "# sqrt GPU: %lu products of >= %zu limbs in %.2f s"
             " on %d GPU(s), %lu on the CPU (no GPU memory)\n",
             calls, cado_mpz_mul_hook_threshold, sec, sgm_ngpu (), cpu_calls);
}

#else

void sqrt_gpu_init () {}
void sqrt_gpu_report () {}

#endif
