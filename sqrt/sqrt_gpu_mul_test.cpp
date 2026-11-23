/* sqrt_gpu_mul_test: GPU products against mpz_mul, with timings */
#include "cado.h" // IWYU pragma: keep
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gmp.h>
#include "sqrt_gpu_mul.h"
#include "sqrt_gpu_mul_dev.h"
#include <cuda_runtime.h>

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv)
{
    if (!sgm_init()) { fprintf(stderr, "no GPU\n"); return 1; }
    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, argc > 1 ? atoi(argv[1]) : 1);
    int bad = 0;
    /* correctness: many sizes, all-ones operands, squares */
    for (int t = 0; t < 400; t++) {
        const size_t na = 1 + gmp_urandomm_ui(rs, t < 300 ? 3000 : 200000);
        const size_t nb = (t % 5 == 0) ? na : 1 + gmp_urandomm_ui(rs, na);
        mpz_t a, b, r;
        mpz_inits(a, b, r, NULL);
        if (t % 7 == 0) {
            mpz_set_ui(a, 1); mpz_mul_2exp(a, a, 64 * na); mpz_sub_ui(a, a, 1);
            mpz_set_ui(b, 1); mpz_mul_2exp(b, b, 64 * nb); mpz_sub_ui(b, b, 1);
        } else {
            mpz_urandomb(a, rs, 64 * na);
            mpz_urandomb(b, rs, 64 * nb);
            mpz_setbit(a, 64 * na - 1);
            mpz_setbit(b, 64 * nb - 1);
        }
        const bool sq = t % 5 == 0;
        if (sq) mpz_set(b, a);
        mpz_mul(r, a, b);
        std::vector<uint64_t> out(na + nb);
        const uint64_t * pa = (const uint64_t *) mpz_limbs_read(a);
        if (!sgm_mul(out.data(), pa, na, sq ? pa : (const uint64_t *) mpz_limbs_read(b), nb)) {
            fprintf(stderr, "GPU product refused (no memory)\n");
            bad++;
        }
        for (size_t i = 0; i < na + nb; i++)
            if (out[i] != (i < mpz_size(r) ? mpz_getlimbn(r, i) : 0)) { bad++; break; }
        mpz_clears(a, b, r, NULL);
    }
    printf("400 products (up to 200000 limbs): %d wrong\n", bad);
    /* batches (sgm_mul_batch_dev): m products of wa x wb limbs with strides,
     * random and all-ones limbs, leading zero limbs */
    {
        int bbad = 0, nb_tests = 0;
        const size_t shapes[][3] = { {1, 1, 1000}, {2, 2, 5000}, {3, 2, 777},
            {4, 4, 4096}, {5, 3, 100}, {16, 8, 2000}, {64, 64, 300},
            {129, 64, 50}, {1000, 1000, 7}, {4096, 2048, 3}, {1, 1, 100000} };
        for (auto const & sh : shapes) {
            const size_t wa = sh[0], wb = sh[1], m = sh[2];
            const size_t sa = wa + 1, sb = 2 * wb, sr = wa + wb + 3;
            std::vector<uint64_t> A(m * sa), B(m * sb), R(m * sr, 0xdeadbeef);
            for (size_t k = 0; k < m; k++) {
                for (size_t i = 0; i < wa; i++) {
                    A[k * sa + i] = (k % 3 == 0) ? ~(uint64_t) 0 : gmp_urandomb_ui(rs, 32) << 32 | gmp_urandomb_ui(rs, 32);
                    if (k % 5 == 1 && i + 1 == wa) A[k * sa + i] = 0;  /* leading zero */
                }
                for (size_t i = 0; i < wb; i++)
                    B[k * sb + i] = (k % 3 == 0) ? ~(uint64_t) 0 : gmp_urandomb_ui(rs, 32) << 32 | gmp_urandomb_ui(rs, 32);
            }
            uint64_t * dA, * dB, * dR;
            cudaStream_t st = sgm_stream();
            cudaMalloc(&dA, A.size() * 8); cudaMalloc(&dB, B.size() * 8); cudaMalloc(&dR, R.size() * 8);
            cudaMemcpy(dA, A.data(), A.size() * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dB, B.data(), B.size() * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dR, R.data(), R.size() * 8, cudaMemcpyHostToDevice);
            if (!sgm_mul_batch_dev(dR, sr, dA, sa, wa, dB, sb, wb, m)) { bbad++; continue; }
            cudaStreamSynchronize(st);
            cudaMemcpy(R.data(), dR, R.size() * 8, cudaMemcpyDeviceToHost);
            cudaFree(dA); cudaFree(dB); cudaFree(dR);
            for (size_t k = 0; k < m; k++) {
                mpz_t a, b, r;
                mpz_inits(a, b, r, NULL);
                mpz_import(a, wa, -1, 8, 0, 0, &A[k * sa]);
                mpz_import(b, wb, -1, 8, 0, 0, &B[k * sb]);
                mpz_mul(r, a, b);
                nb_tests++;
                for (size_t i = 0; i < wa + wb; i++)
                    if (R[k * sr + i] != (i < mpz_size(r) ? mpz_getlimbn(r, i) : 0)) { bbad++; break; }
                for (size_t i = wa + wb; i < sr; i++)
                    if (R[k * sr + i] != 0xdeadbeef) { bbad++; break; }
                mpz_clears(a, b, r, NULL);
            }
        }
        printf("%d batched products: %d wrong\n", nb_tests, bbad);
        bad += bbad;
    }
    /* timings */
    for (size_t n = 1024; n <= (1u << 20); n *= 2) {
        mpz_t a, b, r;
        mpz_inits(a, b, r, NULL);
        mpz_urandomb(a, rs, 64 * n);
        mpz_urandomb(b, rs, 64 * n);
        std::vector<uint64_t> out(2 * n);
        double t0 = now();
        int k = 0;
        do { mpz_mul(r, a, b); k++; } while (now() - t0 < 0.3);
        const double tc = (now() - t0) / k;
        sgm_mul(out.data(), (const uint64_t *) mpz_limbs_read(a), n, (const uint64_t *) mpz_limbs_read(b), n);
        t0 = now();
        k = 0;
        do { sgm_mul(out.data(), (const uint64_t *) mpz_limbs_read(a), n, (const uint64_t *) mpz_limbs_read(b), n); k++; } while (now() - t0 < 0.3);
        const double tg = (now() - t0) / k;
        printf("%8zu limbs (%9zu bits): GMP %9.3f ms, GPU %8.3f ms\n", n, 64 * n, tc * 1e3, tg * 1e3);
        mpz_clears(a, b, r, NULL);
    }
    return bad != 0;
}
