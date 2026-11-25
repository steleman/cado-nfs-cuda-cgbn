#include "cado.h"       // IWYU pragma: keep
#include "arith.hpp"
#include "arith/modredc_15ul.h"
#include "arith/modredc_2ul2.h"
#include "arith/modredc_ul.h"

namespace cado::bench {

std::unique_ptr<benchmark> get_bench(cxx_param_list& pl) {
    bench_arith_params pms(pl);

    if(pms.bits() <= 2) {
        pl.fail("Modulus prime bits should be >2");
    } else if(pms.bits() <= MODREDCUL_MAXBITS) {
        return get_bench_arith_ul(pl);
    } else if(pms.bits() <= MODREDC15UL_MAXBITS) {
        return get_bench_arith_15ul(pl);
    } else if(pms.bits() <= MODREDC2UL2_MAXBITS) {
        return get_bench_arith_2ul2(pl);
    }

    return get_bench_arith_mpz(pl);
}

void configure(cxx_param_list& pl) {bench_arith_params::configure(pl);}

}
