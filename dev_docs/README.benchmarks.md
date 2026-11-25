# Integrated benchmarking module

There are two main entry points for benchmarking cado,
`benches/bench_revision.sh` and `benches/compare_revisions.sh`.
Usage of these scripts requires that the cado source is a git worktree.
(I.e., if you got your source from a tarball, you're out of luck.)

There is no need to build cado by itself before executing these scripts.
However, note that the currently checked-out revision *has* an influence on
the benchmarks' output.

## Top-level scripts

### `bench_revision.sh`
The synopsis is as follows, from the top of the source directory:
```bash
$ ./benches/bench_revision.sh rev_hash
```
where `rev_hash` is the hash of the revision to be benched. A typical invocation
could be
```bash
$ ./benches/bench_revision.sh $(git rev-parse master)
```

This script:
1. Create another working copy of the repository, checked out at `rev_hash`.
2. Copies the `benches` subdirectory of the _original_ worktree to the copy.
3. Execute a build, then a build of utilities specific to benchmarking. Some
targets in that second build may fail because of incompatibilities between
the benchmarking code and the target revision.
4. Run benchmarks specified in various `benchlist.csv` files under `benches`.
5. Accumulate valid results in `bench_results` at the top of the original source tree.

This script understands the following environment variables:
- `EXCEPT_THESE_BENCH_PATHS`. Paths listed in `EXCEPT_THESE_BENCH_PATHS`
are understood as paths inside `benches` whose `benchlist.csv` should not be run.
- `ONLY_THESE_BENCHS`. This environment variable selects which specific
benchmarks should be run at all. The selected benchmarks must not have been
excluded by `EXCEPT_THESE_BENCH_PATHS` and are selected by _benchmark name_.
- `CMAKE_BUILD_PARALLEL_LEVEL`. Determines the parallelism level of the build.

### `compare_revisions.sh`
This script is similar to `bench_revision.sh`. Here's its synopsis
```bash
$ ./benches/compare_revisions.sh
```

It does much the same steps as `bench_revision.sh`, except that it benchmarks
_two_ revisions, the current `HEAD` and `master`. If timings significantly
differ in some benchmarks, they will be (alternately) rerun to try to decide
whether there truly is a performance difference. All timing results will go
to a file defined by the environment variable `results` if it is defined.
Again, usage of `CMAKE_BUILD_PARALLEL_LEVEL` is understood (and recommended!).


## Data formats

### Format of the results files
Result files contain one measurement per line, and are space-separated CSV.
The columns are as follows:
```
[hostname] [revision of the benchmarks' code] [benchmarked revision] [name] [value] [kind]
```
where `[value]` is a numeric value and `[kind]` is a type of measurement, currently
either `TIME_s` or `MEMORY_kB`. The string `[name]` is the name of the benchmark.
Of course, a benchmark can report multiple types of measurement.

The scripts described above give the benchmarking code's revision as the
earliest ancestor of `HEAD` that has an up-to-date `benches` subdirectory.

By convention, `TIME_s` values represent walltimes and `MEMORY_kB` peak
RSS values. Interpretation of data (conversion to core-seconds, time per
special q and so on) is preferably left to after-the-fact processing.

### Format of `benchlist.csv` files
Benchmark lists are CSV files. They are installed in the build directory when
benchmarks are built.

The following columns are recognized:
- "Name" : names the benchmark in that line
- "Command line" : the command line to be run. The working directory when this
command is run is the directory of the benchmark list.
- "Type" : currently either "Embedded" or "External". Embedded benchmarks
report their results on stdout, following a specific syntax (described below).
External benchmarks are run through `time` to extract memory usage and wallclock time.
- "Environment" : a set of environment variables to be set before launching the
benchmark.

Any extra column is ignored, but may be used in the future.

### Embedded benchmarks' output
Embedded benchmarks output their results on stdout. One result is printed per
line, with the following format:
```
[common name]\t[value]\t[freeform data, possibly with tabulations]\t[kind]
```
where `[kind]` is one of the accepted types of data point. The `[common name]`
is _not_ the name that will end up in the result files (this is given by the
benchlist files). Regular output can be mixed with these result lines.
This format is permissive so that embedded benchmarks can print human readable
auxiliary data (specific algorithm used, estimated jitter, etc.) without
compromising automated result collection.

All three data formats use different delimiters. This is done in the hope that
any illegal funneling will loudly crash.

## Adding new benchmarks
Adding external benchmarks is easy. When implementing embedded benchmarks,
please keep in mind a few things:
- If applicable, you should use the benchmarking harness defined in
`benchmark.{hpp,cpp}` and `harness.cpp`. This ensures consistency in measuring
methods, command-line interface and so on.
- Avoid relying on things outside `benches`. To parse arguments, there's
`bench_params`. Since the `benches` subdirectory may be transplanted on an older
revision of cado, any unnecessary dependency will cause your benchmark to fail
when it could've otherwise been meaningful.
- For consistency, when timing parts of a script, use the system's `time`
executable. Contrary to bash's builtin, it provides memory usage and other niceties.
