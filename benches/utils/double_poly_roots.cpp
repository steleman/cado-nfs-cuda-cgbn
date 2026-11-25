#include "cado.h"       // IWYU pragma: keep

#include <cstddef>

#include <algorithm>
#include <vector>
#include <string>
#include <stdexcept>

#include <cstdint>
#include <cmath>

#include "mpz_poly.h"
#include "polynomial.hpp"
#include "double_poly.h"
#include "gmp_aux.h"

#include "benchmark.hpp"

namespace cado::bench {

struct double_poly_roots_tester : public benchmark {
    parameter_with_default<std::string,
        "bench",
        "which bench to run (eval, legacy_eval, positive_roots, legacy_positive_roots)",
        "eval"> bench;
    parameter_with_default<int,
        "bits",
        "average coeff bits", "60"> bits;
    parameter<int,
        "skewbits",
        "typical skewness bits"> skewbits;
    parameter_with_default<int,
        "deg",
        "degree", "6"> deg;

    static void configure(cxx_param_list & pl)
    {
        decltype(bench)::configure(pl);
        decltype(bits)::configure(pl);
        decltype(skewbits)::configure(pl);
        decltype(deg)::configure(pl);
    }


    explicit double_poly_roots_tester(cxx_param_list & pl)
        : benchmark(pl)
        , bench(pl)
        , bits(pl)
        , skewbits(pl)
        , deg(pl)
    {
        if (skewbits())
            pl.fail("skewbits != 0 is not yet implemented");

        // FIXME Consider moving this upstream in param.hpp at some point
        const std::array<std::string, 4> legal_benches =
            {"eval",
             "legacy_eval", "positive_roots", "legacy_positive_roots"};
        if(std::find(legal_benches.begin(), legal_benches.end(), bench())
           == legal_benches.end()) {
            pl.fail("Unknown benchmark '{}' requested", bench());
        }

        prepare_batch(0);
    }

    std::vector<cxx_mpz_poly> fv;

    template<typename T>
        double do_test(std::string const & name MAYBE_UNUSED, T t)
        {
            double s = 0.0;
            for(const auto& f : fv) {
                    s += t(f);
            }
            return s;
        }

    void prepare_batch(unsigned int iters) override {
        constexpr auto flags = MPZ_POLY_SIGNED_COEFFICIENTS;
        auto& randstate = get_randstate();

        fv.resize(iters);

        for(auto& f : fv) {
            mpz_poly_set_randomb(f, deg(), randstate, bits(), flags);
        }
    }


    std::string get_name() override {
        return bench();
    }


    double do_batch() override {
        auto const& s = bench();
        if (s == "positive_roots") {
            return do_test(s, [&](const cxx_mpz_poly& f) {
                   auto c = polynomial<double>(f).positive_roots();
                   double s = 0;
                   for(auto x : c) s += x;
                   return s;
                  });
         } else if (s == "legacy_positive_roots") {
            return do_test(s, [&](const cxx_mpz_poly& f) {
               double_poly p;
               double_poly_init(p, deg());
               std::vector<double> roots(deg(), 0);
               double_poly_set_mpz_poly(p, f);
               double B = double_poly_bound_roots(p);
               unsigned int nroots = double_poly_compute_roots(roots.data(), p, B);
               double s = 0;
               for(unsigned int i = 0 ; i < nroots ; i++) 
                    s += roots[i];
               double_poly_clear(p);
               return s;
               });
       } else if (s == "eval") {
           return do_test(s, [&](const cxx_mpz_poly& f) {
               return polynomial<double>(f)(1.234);
               });
       } else if (s == "legacy_eval") {
           return do_test(s, [&](const cxx_mpz_poly& f) {
               double_poly p;
               double_poly_init(p, deg());
               double_poly_set_mpz_poly(p, f);
               double s = double_poly_eval(p, 1.234);
               double_poly_clear(p);
               return s;
               });
       } else {
           throw std::invalid_argument(s);
       }
    }
};

std::unique_ptr<benchmark> get_bench(cxx_param_list& pl) {
    return std::make_unique<double_poly_roots_tester>(pl);
}

void configure(cxx_param_list& pl) {
    double_poly_roots_tester::configure(pl);
}

}
