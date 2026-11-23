/* Benchmark and check of the batch smoothness test (batch.cpp) on
 * synthetic cofactors: a fraction of them are products of 2 or 3 primes
 * between B and 2^L (smooth), the others random numbers of the same size.
 *
 *   batch_gpu_bench -B <lim> -L <batchlpb> -n <candidates> [-bits <b>]
 *                   [-seed <s>] [-t <threads>] [-batchfile <f>]
 *
 * Prints the number of smooth candidates found and a checksum of their
 * indices, then the timings of batch.cpp. Run it with CADO_BATCH_GPU=0 and
 * without (CADO_BATCH_GPU_MIN=<limbs> to force small products to the GPU)
 * and compare the first lines: they must be the same.
 */
#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <vector>

#include <gmp.h>

#include "batch.hpp"
#include "cxx_mpz.hpp"
#include "mpz_poly.h"
#include "timing.h"
#ifdef HAVE_CUDA
#include "batch-gpu.h"
#include "sqrt_gpu_mul.h"
#endif

/* -bpsw <count>: the GPU BPSW verdicts against mpz_probab_prime_p(c, 1) on
 * known pseudoprimes, squares, products of primes and random numbers up
 * to 2^128 */
static int bpsw_test (unsigned long count, unsigned long seed)
{
#ifdef HAVE_CUDA
    if (!sgm_init ()) { fprintf (stderr, "no GPU\n"); return 1; }
    std::vector<cxx_mpz> v;
    char const * known[] = {
        /* strong pseudoprimes base 2 */
        "2047", "3277", "4033", "4681", "8321", "15841", "29341", "42799",
        "3215031751", "2152302898747", "3474749660383", "341550071728321",
        "3825123056546413051", "318665857834031151167461",
        "3317044064679887385961981",
        /* strong Lucas pseudoprimes (Selfridge) */
        "5459", "5777", "10877", "16109", "18971", "22499", "24569",
        "25199", "40309", "58519", "75077", "97439",
        /* Carmichael numbers */
        "561", "1105", "1729", "2465", "2821", "6601", "8911",
        "9746347772161", "1436697831295441",
        /* around 2^64 and 2^128 */
        "18446744073709551557", "18446744073709551615", "18446744073709551617",
        "340282366920938463463374607431768211297",
        "340282366920938463463374607431768211455",
        "170141183460469231731687303715884105727",
    };
    for (auto const * k : known) {
        cxx_mpz x;
        mpz_set_str (x, k, 10);
        v.push_back (x);
    }
    gmp_randstate_t rs;
    gmp_randinit_default (rs);
    gmp_randseed_ui (rs, seed);
    cxx_mpz p, q, x;
    for (unsigned long i = 0; i < count; i++) {
        unsigned const bits = 7 + (unsigned) (i % 121);
        switch (i % 4) {
        case 0: /* random odd */
            mpz_urandomb (x, rs, bits);
            mpz_setbit (x, bits - 1);
            mpz_setbit (x, 0);
            break;
        case 1: /* prime */
            mpz_urandomb (x, rs, bits);
            mpz_setbit (x, bits - 1);
            mpz_nextprime (x, x);
            break;
        case 2: /* product of two primes */
            mpz_urandomb (p, rs, bits / 2 + 1);
            mpz_nextprime (p, p);
            mpz_urandomb (q, rs, bits - bits / 2);
            mpz_nextprime (q, q);
            mpz_mul (x, p, q);
            break;
        default: /* square of a prime */
            mpz_urandomb (p, rs, bits / 2 + 1);
            mpz_nextprime (p, p);
            mpz_mul (x, p, p);
            break;
        }
        if (mpz_sizeinbase (x, 2) > 128) continue;
        v.push_back (x);
    }
    gmp_randclear (rs);
    std::vector<uint64_t> c (2 * v.size ());
    for (size_t i = 0; i < v.size (); i++) {
        c[2 * i] = mpz_getlimbn (v[i], 0);
        c[2 * i + 1] = mpz_getlimbn (v[i], 1);
    }
    std::vector<uint8_t> pr (v.size ());
    if (!batch_gpu_bpsw (pr.data (), c.data (), v.size ())) { fprintf (stderr, "GPU failed\n"); return 1; }
    size_t wrong = 0, primes = 0;
    for (size_t i = 0; i < v.size (); i++) {
        bool const ref = mpz_probab_prime_p (v[i], 1) != 0;
        primes += ref;
        if (ref != (bool) pr[i]) {
            if (wrong < 10)
                gmp_fprintf (stderr, "BPSW mismatch: %Zd GMP %d GPU %d\n",
                        (mpz_srcptr) v[i], (int) ref, (int) pr[i]);
            wrong++;
        }
    }
    printf ("bpsw: %zu numbers (%zu prime), %zu wrong\n", v.size (), primes, wrong);
    return wrong != 0;
#else
    (void) count; (void) seed;
    fprintf (stderr, "no CUDA\n");
    return 1;
#endif
}

int main (int argc, char const * argv[])
{
    unsigned long B = 1UL << 20, L = 26, n = 100000, bits = 0, seed = 1;
    int nthreads = 1;
    std::string batchfile;
    unsigned long bpsw = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        char const * k = argv[i];
        char const * v = argv[i + 1];
        if (!strcmp (k, "-B")) B = strtoul (v, nullptr, 0);
        else if (!strcmp (k, "-L")) L = strtoul (v, nullptr, 0);
        else if (!strcmp (k, "-n")) n = strtoul (v, nullptr, 0);
        else if (!strcmp (k, "-bits")) bits = strtoul (v, nullptr, 0);
        else if (!strcmp (k, "-seed")) seed = strtoul (v, nullptr, 0);
        else if (!strcmp (k, "-t")) nthreads = atoi (v);
        else if (!strcmp (k, "-batchfile")) batchfile = v;
        else if (!strcmp (k, "-bpsw")) bpsw = strtoul (v, nullptr, 0);
        else { fprintf (stderr, "unknown option %s\n", k); return 1; }
    }
    if (bpsw)
        return bpsw_test (bpsw, seed);
    if (bits == 0)
        bits = 3 * L;

    /* a linear polynomial: all primes enter the product */
    cxx_mpz_poly f;
    mpz_poly_set_xi (f, 1);

    double extra = 0;
    cxx_mpz P;
    double t0 = wct_seconds ();
    create_batch_file (batchfile, P, B, 1UL << L, f, stdout, nthreads, extra);
    double const tP = wct_seconds () - t0;

    gmp_randstate_t rs;
    gmp_randinit_default (rs);
    gmp_randseed_ui (rs, seed);

    std::list<cofac_candidate> l;
    cxx_mpz p, c;
    for (unsigned long i = 0; i < n; i++) {
        std::vector<cxx_mpz> cof (1);
        if (i % 4 == 0) {
            /* smooth: product of primes in (B, 2^L) up to `bits` bits */
            mpz_set_ui (c, 1);
            for (;;) {
                mpz_urandomb (p, rs, L);
                if (mpz_cmp_ui (p, B) <= 0)
                    continue;
                mpz_nextprime (p, p);
                if (mpz_sizeinbase (p, 2) > L)
                    continue;
                if (mpz_sizeinbase (c, 2) + mpz_sizeinbase (p, 2) > bits)
                    break;
                mpz_mul (c, c, p);
            }
        } else {
            mpz_urandomb (c, rs, bits);
            mpz_setbit (c, bits - 1);
        }
        cof[0] = c;
        l.emplace_back ((int64_t) i, (uint64_t) 1, cof);
    }
    gmp_randclear (rs);

    std::vector<cxx_mpz> batchP { P };
    std::vector<unsigned int> batchlpb { (unsigned int) L };
    std::vector<unsigned int> lpb { (unsigned int) L };
    std::vector<unsigned int> batchmfb { (unsigned int) bits };

    t0 = wct_seconds ();
    size_t const found = find_smooth (l, batchP, batchlpb, lpb, batchmfb,
            stdout, nthreads, extra);
    double const tS = wct_seconds () - t0;

    unsigned long sum = 0;
    for (auto const & x : l)
        sum = sum * 1000003UL + (unsigned long) x.a;
    printf ("smooth %zu of %lu, checksum %016lx\n", found, n, sum);
    printf ("time: product of primes (%zu bits) %.2f s, smoothness test %.2f s\n",
            mpz_sizeinbase (P, 2), tP, tS);
    return 0;
}
