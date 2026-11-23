#include "cado.h" // IWYU pragma: keep

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <gmp.h>

#include "sqrt_gpu_mpz.hpp"
#include "sqrt_gpu_mul.h"

static bool sgm_mpz_check = false;
static const char * sgm_mpz_who = "GPU";

void sgm_mpz_set_check (bool check, const char * who)
{
    sgm_mpz_check = check;
    sgm_mpz_who = who;
}

void sgm_mpz_mul (mpz_ptr r, mpz_srcptr a, mpz_srcptr b)
{
    static_assert (sizeof (mp_limb_t) == sizeof (uint64_t), "64-bit limbs");
    const size_t na = mpz_size (a), nb = mpz_size (b);
    if (na == 0 || nb == 0) {
        mpz_set_ui (r, 0);
        return;
    }
    const int sign = mpz_sgn (a) * mpz_sgn (b);
    /* r may be a or b */
    std::vector<uint64_t> out (na + nb);
    const uint64_t * pa = (const uint64_t *) mpz_limbs_read (a);
    const uint64_t * pb = (a == b) ? pa : (const uint64_t *) mpz_limbs_read (b);
    if (!sgm_mul (out.data (), pa, na, pb, nb)) {
        /* no GPU memory for it: GMP */
        mpz_mul (r, a, b);
        return;
    }
    size_t n = na + nb;
    while (n && out[n - 1] == 0)
        n--;
    if (sgm_mpz_check) {
        mpz_t ref;
        mpz_init (ref);
        mpz_mul (ref, a, b);
        mpz_t got;
        mpz_roinit_n (got, (const mp_limb_t *) out.data (), sign < 0 ? -(mp_size_t) n : (mp_size_t) n);
        if (mpz_cmp (ref, got) != 0) {
            fprintf (stderr, "%s check: wrong product of %zu x %zu limbs\n",
                     sgm_mpz_who, na, nb);
            abort ();
        }
        mpz_clear (ref);
    }
    mp_limb_t * pr = mpz_limbs_write (r, (mp_size_t) (n ? n : 1));
    for (size_t i = 0; i < n; i++)
        pr[i] = out[i];
    mpz_limbs_finish (r, sign < 0 ? -(mp_size_t) n : (mp_size_t) n);
}
