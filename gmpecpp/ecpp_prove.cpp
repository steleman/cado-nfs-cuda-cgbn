/* ecpp_prove: an ECPP (Atkin-Morain) primality proof of N with
 * libgmpecpp, written as a certificate that the cado-nfs scripts check
 * on their own (scripts/cadofactor/gmpecpp_stage.py, verify_certificate)
 * with no code in common with the prover.
 *
 * This program links libgmpecpp (gmp-ecpp-cuda), which is
 * GPL-3.0-or-later; so is this program.
 *
 * Certificate (text, one item per line):
 *     N <n>
 *     steps <k>
 *     step <i>            (i = 1 .. k, then the six lines below)
 *     n <n_i>             n_1 = N, n_{i+1} = q_i
 *     a <a>  b <b>        y^2 = x^3 + a x + b mod n_i
 *     m <m>  q <q>        m the curve order, q | m, q > (n_i^(1/4) + 1)^2
 *     P <x> <y>           a point of the curve
 *     P2 <x> <y>          [m/q]P, not the point at infinity, [q]P2 is
 *     D <d>               the discriminant (information only)
 * Step i proves n_i prime if q_i is; the last q is small enough for
 * trial division.
 *
 * Output on stdout: "status proven|composite|gave-up", then "steps K",
 * "backend cpu|cuda", "seconds T", and "factor F" when a composite N
 * was split. Exit status: 0 proven, 1 composite, 3 gave up (Dmax or
 * Bmax ceiling), 2 error.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include <gmpecpp.h>

static void usage(char const * argv0)
{
    fprintf(stderr,
            "usage: %s [options] N\n"
            "  -o FILE    write the certificate there (default: none)\n"
            "  -t T       threads of the discriminant sweep (default 1;"
            " 0: one per CPU)\n"
            "  -gpu       the ECM of the proof on the GPU (CGBN) when it"
            " helps\n"
            "  -s SEED    seed (default 1; 0: from the clock)\n"
            "  -p BITS    floating point precision (default 1000)\n"
            "N is decimal; \"-\" reads it from stdin.\n", argv0);
}

int main(int argc, char ** argv)
{
    std::string n, out;
    unsigned long threads = 1, seed = 1, precision = 0;
    bool gpu = false;
    for (int i = 1; i < argc; i++) {
        std::string const a = argv[i];
        bool const has_value = i + 1 < argc;
        if (a == "-o" && has_value) {
            out = argv[++i];
        } else if (a == "-t" && has_value) {
            threads = strtoul(argv[++i], nullptr, 10);
        } else if (a == "-s" && has_value) {
            seed = strtoul(argv[++i], nullptr, 10);
        } else if (a == "-p" && has_value) {
            precision = strtoul(argv[++i], nullptr, 10);
        } else if (a == "-gpu") {
            gpu = true;
        } else if (a == "-") {
            if (!(std::cin >> n)) {
                usage(argv[0]);
                return 2;
            }
        } else if (!a.empty() && a[0] != '-' && n.empty()) {
            n = a;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (n.empty() || n.find_first_not_of("0123456789") != std::string::npos) {
        usage(argv[0]);
        return 2;
    }

    gmpecpp_config_t * cfg = gmpecpp_config_new();
    if (!cfg) {
        fprintf(stderr, "ecpp_prove: out of memory\n");
        return 2;
    }
    gmpecpp_config_set_seed(cfg, seed);
    if (precision)
        gmpecpp_config_set_precision(cfg, precision);
    /* the library prefers sweep threads to ECM threads when both apply */
    gmpecpp_config_set_sweep_threads(cfg, (unsigned int) threads);
    if (gpu)
        gmpecpp_config_set_backend(cfg, GMPECPP_BACKEND_CUDA);

    gmpecpp_certificate_t * cert = nullptr;
    gmpecpp_status_t const st = gmpecpp_prove(cfg, n.c_str(), &cert);
    gmpecpp_config_free(cfg);

    int code;
    switch (st) {
    case GMPECPP_PROVEN_PRIME:
        printf("status proven\n");
        code = 0;
        break;
    case GMPECPP_COMPOSITE:
        printf("status composite\n");
        code = 1;
        break;
    case GMPECPP_OUT_OF_DISCRIMINANTS:
    case GMPECPP_FACTORING_BOUND:
        printf("status gave-up\n");
        code = 3;
        break;
    default:
        fprintf(stderr, "ecpp_prove: %s\n", gmpecpp_status_string(st));
        if (cert)
            gmpecpp_certificate_free(cert);
        return 2;
    }

    size_t const k = cert ? gmpecpp_certificate_num_steps(cert) : 0;
    printf("steps %zu\n", k);
    if (cert) {
        printf("backend %s\n",
               gmpecpp_certificate_backend(cert) == GMPECPP_BACKEND_CUDA
                   ? "cuda" : "cpu");
        printf("seconds %.3f\n", gmpecpp_certificate_elapsed(cert));
        if (st == GMPECPP_COMPOSITE && gmpecpp_certificate_factor(cert))
            printf("factor %s\n", gmpecpp_certificate_factor(cert));
    }

    if (code == 0 && !out.empty()) {
        FILE * f = fopen(out.c_str(), "w");
        if (!f) {
            perror(out.c_str());
            gmpecpp_certificate_free(cert);
            return 2;
        }
        fprintf(f, "# ECPP certificate (Atkin-Morain), %s\n"
                "# step i proves n_i prime if q_i is: P2 = [m/q]P is not"
                " O, [q]P2 is,\n"
                "# q > (n^(1/4) + 1)^2; n_(i+1) = q_i; the last q by"
                " trial division\n",
                gmpecpp_version_string());
        fprintf(f, "N %s\nsteps %zu\n", n.c_str(), k);
        for (size_t i = 0; i < k; i++) {
            gmpecpp_step_t s;
            if (gmpecpp_certificate_get_step(cert, i, &s) != 0)
                break;
            fprintf(f, "step %zu\nn %s\na %s\nb %s\nm %s\nq %s\n"
                    "P %s %s\nP2 %s %s\nD %ld\n", i + 1, s.n, s.a, s.b,
                    s.m, s.q, s.px, s.py, s.p2x, s.p2y, s.discriminant);
        }
        if (fclose(f) != 0) {
            perror(out.c_str());
            gmpecpp_certificate_free(cert);
            return 2;
        }
    }
    if (cert)
        gmpecpp_certificate_free(cert);
    return code;
}
