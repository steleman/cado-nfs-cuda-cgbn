#include "cado.h"       // IWYU pragma: keep
#include "benchmark.hpp"
#include <iostream>
#include <cstdlib>

/*
    External benchmarks should define this:
*/

namespace cado::bench {

extern void configure(cxx_param_list& pl);
extern std::unique_ptr<benchmark>
get_bench(cxx_param_list& pl);

int main_(int argc, char const * argv[]) {
	cxx_param_list pl;

    benchmark::configure(pl);
    configure(pl);

    if(argc) {
        pl.usage_header = argv[0] + pl.usage_header;
    }

    pl.process_command_line(argc, argv);

    auto bptr = get_bench(pl);
    auto results = bptr->bench();

    std::cout << bptr->get_name() << results.get_stats() << std::endl;
	return 0;
}

}

int main(int argc, char const * argv[]) {
    // We avoid using cado_main.hpp, which is relatively recent.
    try {
	    return cado::bench::main_(argc, argv);
    } catch (std::exception& e) {
        fflush(stdout);
        std::cout.flush();

        std::string msg = e.what();
        if (!msg.ends_with('\n'))
            msg += '\n';

        std::cerr << msg;
        return EXIT_FAILURE;
    }
}
