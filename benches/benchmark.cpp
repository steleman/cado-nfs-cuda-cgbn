#include "cado.h"       // IWYU pragma: keep
#include "benchmark.hpp"

namespace cado::bench {

void bench_result::accumulate(double sample) {
    samples.push_back(sample);
}

bench_stats bench_result::get_stats(double outlier_threshold) {
    std::sort(samples.begin(), samples.end());

    auto effective_end = samples.begin() +
        outlier_threshold*(samples.end() - samples.begin());

    // Keep at least one sample; note that samples.begin() + 1 <= samples.end()
    // because we were able to construct bench_result.
    effective_end = std::min(effective_end, samples.end());
    effective_end = std::max(samples.begin() + 1, effective_end);

    bench_stats rv;
    rv.atom = atom;
    rv.nruns = effective_end - samples.begin();

    rv.min = *samples.begin();
    rv.max = *(samples.end() - 1);

    for(auto it = samples.begin(); it != effective_end; ++it) {
        rv.mean += *it;
        rv.variance += (*it) * (*it);
    }
    rv.mean /= rv.nruns;
    rv.variance = (rv.variance / rv.nruns) - rv.mean*rv.mean;

    return rv;
}

benchmark::benchmark(cxx_param_list& pl)
    : work_amount(parse_work_amount(pl)),
      r(parse_random_seed(pl)) {

    if(!pl.parse("iters", iters)) {
        iters = 1000;
    }
}

decltype(benchmark::work_amount)
benchmark::parse_work_amount(cxx_param_list& pl) {
    double walltime; unsigned int nreps;

    if(!pl.parse("walltime", walltime) || !(walltime > 0.0) ) {
        if(!pl.parse("reps", nreps) || nreps == 0) {
            pl.fail("Benchmarks need either a target walltime or"
                        " a number of repetitions");
            // This is unreachable, but in older revisions fail() was not
            // declared [[noreturn]]
            throw std::logic_error("Error: cxx_param_list::fail returned\n");
        } else {
            return nreps;
        }
    } else {
        return walltime;
    }
}

cxx_gmp_randstate
benchmark::parse_random_seed(cxx_param_list& pl) {
    cxx_gmp_randstate st;

    unsigned long int seed;
    if(pl.parse("seed", seed)) {
        gmp_randseed_ui(st, seed);
    }

    return st;
}

void benchmark::configure(cxx_param_list& pl) {
	pl.usage_header =
		"[walltime=<T> | reps=<N>] [seed=<s>] <bench parameters...>";

	pl.declare_usage("reps",
		"fixed number of repetitions for the test.");
    pl.configure_alias("reps", "-r");

	pl.declare_usage("walltime",
		"walltime target (in seconds).");
    pl.configure_alias("walltime", "-w");

    pl.declare_usage("seed",
        "random seed");

    pl.declare_usage("iters",
        "number of iterations per batch (default 1000)");

}

double benchmark::do_one_run() {
    prepare_batch(iters);

    const auto begin = std::chrono::steady_clock::now();
    do_batch();
    std::chrono::duration<double> duration
        = std::chrono::steady_clock::now() - begin;

    return duration.count();
}

bench_result benchmark::bench() {
    const auto begin = std::chrono::steady_clock::now();
    bench_result res(do_one_run(), iters);

    if(std::holds_alternative<double>(work_amount)) {
        double walltime = std::get<double>(work_amount);
        auto elapsed_time = [&]() {
            return std::chrono::duration<double>
                (std::chrono::steady_clock::now() - begin).count();
        };

        while(elapsed_time() < walltime) {
            res.accumulate(do_one_run());
        }
    } else {
        unsigned int nreps = std::get<unsigned int>(work_amount);
        while(res.samples.size() < nreps) {
            res.accumulate(do_one_run());
        }
    }

    return res;
}

cxx_gmp_randstate& benchmark::get_randstate() {
    return r;
}

std::ostream& operator<<(std::ostream& o, bench_stats b) {
    return o << '\t' << b.mean/b.atom <<  "\t(" << b.mean
             << "\t+-" << std::sqrt(b.variance)
             << "\tmin=" << b.min
             << "\tmax=" << b.max
             << "\truns=" << b.nruns << "x" << b.atom << ")\tTIME_s\n";
}

}
