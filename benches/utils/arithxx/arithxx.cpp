#include "cado.h"       // IWYU pragma: keep
#include "arithxx.hpp"
#include <random>

namespace cado::bench {

static
cxx_mpz find_probable_prime(unsigned int nbits, cxx_gmp_randstate& r) {
    cxx_mpz M;
    do {
        mpz_urandomb(M, r, nbits);
        // Add check that M actually has bits() bits?
        // (It's not quite clear get_z_bits gives *exactly* a z bit number
    } while(!mpz_probab_prime_p(M, 25) || M.bits() != nbits);

    return M;
}

template<typename layer>
bench_arithxx<layer>::scratch::scratch(unsigned int nbits,
                                       unsigned int iters,
                                       cxx_gmp_randstate& random)
    : m(Integer(find_probable_prime(nbits, random))),
    x(m), y(m), z(m),
    px(m), pz(m), qx(m), qz(m), dx(m), dz(m),
    u(m), v(m), t(m),
    g(0),
    exponents(iters) 
{
    m.set(x, uint64_t(3)); m.set(y, uint64_t(5)); m.set(z, uint64_t(7));
    m.inv(y, y); m.inv(z, z);

    m.set(px, uint64_t(11)); m.set(pz, uint64_t(13));
    m.set(qx, uint64_t(17)); m.set(qz, uint64_t(19));
    m.set(dx, uint64_t(23)); m.set(dz, uint64_t(29));

    std::default_random_engine r(gmp_urandomb_ui(random, 32));
    std::uniform_int_distribution<uint64_t> u;
    for(auto& e : exponents) {
        e = u(r);
    }
}

template<typename layer>
bench_arithxx<layer>::scratch
bench_arithxx<layer>::make_scratch(unsigned int iters) {
    return scratch(pms.bits(), iters, get_randstate());
}

template<typename layer>
void bench_arithxx<layer>::prepare_batch(unsigned int iters) {
    w = make_scratch(iters);
};

template<typename T>
static void do_iters(unsigned int amount, T f) {
    for(unsigned int i = 0; i < amount; ++i) { f (); }
};

template<typename layer>
double bench_arithxx<layer>::do_batch() {
    unsigned int iters = w.exponents.size();

    if(pms.bench() == "mul") {
        do_iters(iters, [&](){w.m.mul(w.x, w.x, w.y);});
    } else if(pms.bench() == "sqr") {
        do_iters(iters, [&](){w.m.sqr(w.x, w.x);});
    } else if(pms.bench() == "add+sub") {
        do_iters(iters, [&]() {
            w.m.add(w.x, w.x, w.y);
            w.m.sub(w.x, w.x, w.z);
        });
    } else if(pms.bench() == "dadd") {
        do_iters(iters, [&]() {
            /* differential addition on a Montgomery curve, 4M+2S */
            w.m.sub(w.u, w.px, w.pz);
            w.m.add(w.v, w.qx, w.qz);
            w.m.mul(w.u, w.u, w.v);
            w.m.add(w.t, w.px, w.pz);
            w.m.sub(w.v, w.qx, w.qz);
            w.m.mul(w.v, w.t, w.v);
            w.m.add(w.t, w.u, w.v);
            w.m.sub(w.v, w.u, w.v);
            w.m.sqr(w.t, w.t);
            w.m.sqr(w.v, w.v);
            w.m.mul(w.px, w.t, w.dz);
            w.m.mul(w.pz, w.v, w.dx);
        });
    } else if(pms.bench() == "div3") {
        do_iters(iters, [&]() {
            w.m.div3(w.x, w.x);
        });
    } else if(pms.bench() == "2pow") {
        for(auto exp : w.exponents) {
            w.m.pow2(w.x, exp);
        }
    } else if(pms.bench() == "pow") {
        for(auto exp : w.exponents) {
            w.m.pow(w.x, w.x, exp);
            w.m.add1(w.x, w.x);
        }
    } else if(pms.bench() == "inv") {
        do_iters(iters, [&]() {
            w.m.inv(w.x, w.x);
            w.m.add1(w.x, w.x);
        });
    } else if(pms.bench() == "gcd") {
        do_iters(iters, [&]() {
            w.m.gcd(w.g, w.x);
            w.m.add(w.x, w.x, w.y);
        });
    } else if(pms.bench() == "isprime") {
        do_iters(iters, [&]() {
            w.m.is_prime();
        });
    }
    return 0.0;//(double)((uint64_t)(w.m.get(w.x) + w.g));
}


template<>
std::string bench_arithxx<arithxx_modredc64>::get_name() {
    return pms.bench() + "(modredc64)";
}

template<>
std::string bench_arithxx<arithxx_modredc96>::get_name() {
    return pms.bench() + "(modredc96)";
}

template<>
std::string bench_arithxx<arithxx_modredc126>::get_name() {
    return pms.bench() + "(modredc126)";
}

template<>
std::string bench_arithxx<arithxx_mod_mpz_new>::get_name() {
    return pms.bench() + "(mod_mpz_new)";
}

void configure(cxx_param_list& pl) {
   bench_arithxx_params::configure(pl); 
}

std::unique_ptr<benchmark> get_bench(cxx_param_list& pl) {
    bench_arithxx_params pms(pl);

    if(pms.bits() <= 2) {
        pl.fail("Modulus prime bits should be >2");
    } else if(pms.bits() <= 64) {
        return std::make_unique<bench_arithxx<arithxx_modredc64>>(pl);
    } else if(pms.bits() <= 96) {
        return std::make_unique<bench_arithxx<arithxx_modredc96>>(pl);
    } else if(pms.bits() <= 126) {
        return std::make_unique<bench_arithxx<arithxx_modredc126>>(pl);
    }

    return std::make_unique<bench_arithxx<arithxx_mod_mpz_new>>(pl);
}

}
