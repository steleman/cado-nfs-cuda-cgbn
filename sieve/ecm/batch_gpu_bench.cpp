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

int main (int argc, char const * argv[])
{
    unsigned long B = 1UL << 20, L = 26, n = 100000, bits = 0, seed = 1;
    int nthreads = 1;
    std::string batchfile;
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
        else { fprintf (stderr, "unknown option %s\n", k); return 1; }
    }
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
