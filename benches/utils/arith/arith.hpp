#ifndef CADO_BENCH_ARITH
#define CADO_BENCH_ARITH

#include "benchmark.hpp"

namespace cado::bench {

struct bench_arith_params {
    static void configure(cxx_param_list& pl) {
        decltype(bench)::configure(pl);
        decltype(iter)::configure(pl);
        decltype(bits)::configure(pl);
    }

    parameter_with_default<std::string,
        "bench",
        "which bench to run"
        "(mul, sqr, add+sub, dadd, div3, pow, 2pow, inv, gcd, isprime)",
        "mul"> bench;
    parameter_with_default<size_t,
        "iter",
        "number of iterations per batch",
        "1000"> iter;
    parameter_with_default<unsigned int,
        "bits",
        "modulus size in bits",
        "50"> bits;

    bench_arith_params(cxx_param_list& pl)
    : bench(pl),
      iter(pl),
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

/* We need these because we don't want to define bench_arith_{ul,15ul,2ul2,mpz}
   here, since their members depend on what default mod_ is...
*/
std::unique_ptr<benchmark> get_bench_arith_ul(cxx_param_list& pl);
std::unique_ptr<benchmark> get_bench_arith_15ul(cxx_param_list& pl);
std::unique_ptr<benchmark> get_bench_arith_2ul2(cxx_param_list& pl);
std::unique_ptr<benchmark> get_bench_arith_mpz(cxx_param_list& pl);

}
#endif
