#ifndef CADO_BENCH_ARITHXX
#define CADO_BENCH_ARITHXX

#include "benchmark.hpp"
#include "arithxx/mod_mpz_new.hpp"
#include "arithxx/modredc126.hpp"
#include "arithxx/modredc64.hpp"
#include "arithxx/modredc96.hpp"

namespace cado::bench {

struct bench_arithxx_params {
    static void configure(cxx_param_list& pl) {
        decltype(bench)::configure(pl);
        decltype(bits)::configure(pl);
    }

    parameter_with_default<std::string,
        "bench",
        "which bench to run"
        "(mul, sqr, add+sub, dadd, div3, pow, 2pow, inv, gcd, isprime)",
        "mul"> bench;
    parameter_with_default<unsigned int,
        "bits",
        "modulus size in bits",
        "50"> bits;

    bench_arithxx_params(cxx_param_list& pl)
    : bench(pl),
      bits(pl) {
        const std::array<std::string, 10> legal_benches =
            {"mul", "sqr", "add+sub", "dadd", "div3", "pow", "2pow", "inv",
             "gcd", "isprime"};
        if(std::find(legal_benches.begin(), legal_benches.end(), bench())
           == legal_benches.end()) {
            pl.fail("Unknown benchmark '{}' requested", bench());
        }
    }
};

template<typename layer>
struct bench_arithxx : public benchmark {

    using Modulus = typename layer::Modulus;
    using Residue = typename layer::Residue;
    using Integer = typename layer::Integer;

    bench_arithxx(cxx_param_list& pl)
    : benchmark(pl), pms(pl), w(make_scratch(0)) {}

    void prepare_batch(unsigned int iters) override;
    std::string get_name() override;
    double do_batch() override;

    bench_arithxx_params pms;

    struct scratch {
        scratch(unsigned int nbits, unsigned int iters,
                cxx_gmp_randstate& random);
        scratch(scratch&&) = default;
        scratch& operator=(scratch&&) = default;

        Modulus m;
        Residue x,y,z,
                px, pz, qx, qz, dx, dz,
                u, v, t;

        Integer g;

        std::vector<uint64_t> exponents;
    } w;
private:
    scratch make_scratch(unsigned int iters);
};

}
// Do dispatch in get_bench !!

#endif
