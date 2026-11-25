#!/usr/bin/env bash

source ./benches/bench_utils.sh
source ./benches/guards.sh

guard_hostfile
build_find_cmdline

# Compare current HEAD with master
repocopy_head="$(mktemp -p /tmp -d cado-copy.XXXXXXXXX)"
repocopy_master="$(mktemp -p /tmp -d cado-copy.XXXXXXXXX)"
builddir_head="$(mktemp -p /tmp -d cado-build.XXXXXXXXX)"
builddir_master="$(mktemp -p /tmp -d cado-build.XXXXXXXXX)"
repo="$(pwd)"

originrev=$(git rev-parse HEAD)
masterrev=$(git rev-parse master)

benchcode_rev=$(git log --pretty=oneline -- benches \
            | head -n 1 | cut --delimiter=' ' --fields=1)

results=${results:="$(mktemp -p /tmp cado-measure.XXXXXXXXX)"}

# Collect measurements from rev $1 in results, builddir $2 and with selector $3
collect_measurements() {
local onlylist="$ONLY_THESE_BENCHS $3"
"$repo/benches/run_benches.py" --coderev $1 \
    --benchrev $benchcode_rev $(find "$2"/benches $findcmd) \
    --output "$results" ${onlylist+--only $onlylist};
}

build_instrumented_revision $originrev "$builddir_head" "$repocopy_head"
build_instrumented_revision $masterrev "$builddir_master" "$repocopy_master"

collect_measurements $originrev "$builddir_head"
collect_measurements $masterrev "$builddir_master"

outlying_tests="$("$repo"/benches/analyze_results.py $originrev $masterrev "$results")"

retries=0
while [ -n "$outlying_tests" ] && [ $retries -lt 10 ]; do
    echo "Redoing outlying results" $outlying_tests
    collect_measurements $originrev "$builddir_head"   "$outlying_tests"
    collect_measurements $masterrev "$builddir_master" "$outlying_tests"
    outlying_tests="$("$repo"/benches/analyze_results.py $originrev $masterrev "$results")"
    retries=$(( $retries + 1 ))
done

echo "Benchmarks done. Result:"

"$repo"/benches/analyze_results.py $originrev $masterrev "$results" --summarize
ret=$?

destroy_instrumented_revision "$builddir_head" "$repocopy_head"
destroy_instrumented_revision "$builddir_master" "$repocopy_master"

if [ $ret -gt 0 ]; then
echo "Regressions are likely!"
else
echo "No regression detected"
fi

exit $ret
