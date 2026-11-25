/* This file is _NOT_ a standalone compilation unit. It is included by
 * bench_arith_*.cpp, after one of the mod*_default.h
 * headers of the old arith layer, and written with the generic mod_*
 * names.
 */
#include "cado.h" // IWYU pragma: keep

#ifndef BENCH_ARITH_READY_TO_INCLUDE_IMPL_CODE
#error "This file must not be used as a standalone compilation unit"
#endif

#include <climits>
#include <cstddef>
#include <cstdint>
#include <random>

#include <gmp.h>

#include "arith.hpp"
#include "cxx_mpz.hpp"

// scan-headers: skip

namespace cado::bench {

static
cxx_mpz find_probable_prime(unsigned int nbits, gmp_randstate_t r) {
    cxx_mpz M;
    do {
        mpz_urandomb(M, r, nbits);
        // Add check that M actually has bits() bits?
        // (It's not quite clear get_z_bits gives *exactly* a z bit number
    } while(!mpz_probab_prime_p(M, 25) || M.bits() != nbits);

    return M;
}

struct MOD_APPEND_TYPE(bench_arith) : public benchmark {
    MOD_APPEND_TYPE(bench_arith)(cxx_param_list& pl)
    : benchmark(pl), pms(pl), w(make_scratch(0)) {}

    void prepare_batch(unsigned int iters) override;
    std::string get_name() override;
    double do_batch() override;

    bench_arith_params pms;

    struct scratch {
        scratch(unsigned int nbits, unsigned int iters,
                cxx_gmp_randstate& random) : exponents(iters) {
            auto Mz = find_probable_prime(nbits, random);
            modint_t M; mod_intinit(M);

            unsigned long* w = (decltype(w))malloc(nbits/8 + 1);
            size_t n;
            mpz_export(w, &n, -1, sizeof(unsigned long), 0, 0, Mz);
            mod_intset_uls(M, w, n);
            free(w);
            mod_initmod_int(m, M);

            mod_intclear(M);       

            residue_t * all[] = {
                &x, &y, &z,
                &px, &pz, &qx, &qz, &dx, &dz,
                &u, &v, &t };
            for (auto * r : all)
                mod_init(*r, m);
        
            /* y and z are full-size: small operands would favour mod_mpz,
             * whose residues shrink with their value */
            mod_set_ul(x, 3, m); mod_set_ul(y, 5, m); mod_set_ul(z, 7, m);
            mod_inv(y, y, m); mod_inv(z, z, m);
            mod_set_ul(px, 11, m); mod_set_ul(pz, 13, m);
            mod_set_ul(qx, 17, m); mod_set_ul(qz, 19, m);
            mod_set_ul(dx, 23, m); mod_set_ul(dz, 29, m);
 
            mod_intinit(g);

            std::default_random_engine r(gmp_urandomb_ui(random, 32));
            std::uniform_int_distribution<uint64_t> u;
            for(auto& e : exponents) {
                e = u(r);
            }
        };

        ~scratch() {
            mod_intclear(g);
            residue_t * all[] = {
                &x, &y, &z,
                &px, &pz, &qx, &qz, &dx, &dz,
                &u, &v, &t };
            for (auto * r : all)
                mod_clear(*r, m);
            mod_clearmod(m);
        }

        scratch& operator=(scratch& o) = delete;

        scratch& operator=(scratch&& o) {
            std::swap(m, o.m);
            std::swap(x, o.x);
            std::swap(y, o.y);
            std::swap(z, o.z);
            std::swap(px, o.px);
            std::swap(pz, o.pz);
            std::swap(qx, o.qx);
            std::swap(qz, o.qz);
            std::swap(dx, o.dx);
            std::swap(dz, o.dz);

            std::swap(g, o.g);
            std::swap(exponents, o.exponents);
            return *this;
        };

        modulus_t m;
        residue_t x,y,z,
                px, pz, qx, qz, dx, dz,
                u, v, t;

        modint_t g;

        std::vector<uint64_t> exponents;
    } w;
private:
    scratch make_scratch(unsigned int iters);
};

MOD_APPEND_TYPE(bench_arith)::scratch
MOD_APPEND_TYPE(bench_arith)::make_scratch(unsigned int iters) {
    return scratch(pms.bits(), iters, get_randstate());
}

void MOD_APPEND_TYPE(bench_arith)::prepare_batch(unsigned int iters) {
    w = make_scratch(iters);
}

template<typename T>
static void do_iters(unsigned int amount, T f) {
    for(unsigned int i = 0; i < amount; ++i) { f (); }
};

double MOD_APPEND_TYPE(bench_arith)::do_batch() {
    if(pms.bench() == "mul") {
        do_iters(pms.iter(), [&](){mod_mul(w.x, w.x, w.y, w.m);});
    } else if(pms.bench() == "sqr") {
        do_iters(pms.iter(), [&](){mod_sqr(w.x, w.x, w.m);});
    } else if(pms.bench() == "add+sub") {
        do_iters(pms.iter(), [&]() {
            mod_add(w.x, w.x, w.y, w.m);
            mod_sub(w.x, w.x, w.z, w.m);
        });
    } else if(pms.bench() == "dadd") {
        do_iters(pms.iter(), [&]() {
            /* differential addition on a Montgomery curve, 4M+2S */
            mod_sub(w.u, w.px, w.pz, w.m);
            mod_add(w.v, w.qx, w.qz, w.m);
            mod_mul(w.u, w.u, w.v, w.m);
            mod_add(w.t, w.px, w.pz, w.m);
            mod_sub(w.v, w.qx, w.qz, w.m);
            mod_mul(w.v, w.t, w.v, w.m);
            mod_add(w.t, w.u, w.v, w.m);
            mod_sub(w.v, w.u, w.v, w.m);
            mod_sqr(w.t, w.t, w.m);
            mod_sqr(w.v, w.v, w.m);
            mod_mul(w.px, w.t, w.dz, w.m);
            mod_mul(w.pz, w.v, w.dx, w.m);
        });
    } else if(pms.bench() == "div3") {
        do_iters(pms.iter(), [&]() {
            mod_div3(w.x, w.x, w.m);
        });
    } else if(pms.bench() == "2pow") {
        for(auto exp : w.exponents) {
            mod_2pow_ul(w.x, exp, w.m);
        }
    } else if(pms.bench() == "pow") {
        for(auto exp : w.exponents) {
            mod_pow_ul(w.x, w.x, exp, w.m);
            mod_add1(w.x, w.x, w.m);
        }
    } else if(pms.bench() == "inv") {
        do_iters(pms.iter(), [&]() {
            mod_inv(w.x, w.x, w.m);
            mod_add1(w.x, w.x, w.m);
        });
    } else if(pms.bench() == "gcd") {
        do_iters(pms.iter(), [&]() {
            mod_gcd(w.g, w.x, w.m);
            mod_add(w.x, w.x, w.y, w.m);
        });
    } else if(pms.bench() == "isprime") {
        int (* volatile isprime)(modulus_t const) = [](modulus_t const mm) {
            return int(mod_isprime(mm));
        };

        do_iters(pms.iter(), [&]() {
            isprime(w.m);
        });
    }
    return 0.0;//(double)((uint64_t)(w.m.get(w.x) + w.g));
}

std::unique_ptr<benchmark>
MOD_APPEND_TYPE(get_bench_arith) (cxx_param_list& pl) {
    return std::make_unique<MOD_APPEND_TYPE(bench_arith)>(pl);
}

std::string MOD_APPEND_TYPE(bench_arith)::get_name() {

#ifdef BENCH_ARITH_UL
    return pms.bench() + "(modredc_ul)";
#endif

#ifdef BENCH_ARITH_15UL
    return pms.bench() + "(modredc_15ul)";
#endif

#ifdef BENCH_ARITH_2UL2
    return pms.bench() + "(modredc_2ul2)";
#endif

#ifdef BENCH_ARITH_MPZ
    return pms.bench() + "(modredc_mpz)";
#endif
}

}
