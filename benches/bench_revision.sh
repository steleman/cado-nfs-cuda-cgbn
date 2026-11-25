#!/usr/bin/env bash

if ! [ "$1" ] ; then
    echo "Usage ./benches/bench_revision.sh [revision]"
    exit 1
fi

source ./benches/bench_utils.sh
source ./benches/guards.sh

guard_hostfile
build_find_cmdline

repocopy="$(mktemp -p /tmp -d cado-copy.XXXXXXXXX)"

# The build directory will be the same among all hosts. To be sure that
# there are no problems, we should ensure that the created directory does not
# exist _anywhere_. In practice this is probably fine.
builddir="$(mktemp -u -p /tmp -d cado-build.XXXXXXXXX)"
repo=$(pwd)

benchcode_rev=$(git log --pretty=oneline -- benches \
            | head -n 1 | cut --delimiter=' ' --fields=1)

: ${resultfile:="$repo/bench_results"}

build_instrumented_revision "$1" "$builddir" "$repocopy"

benchfiles="$(find "$builddir/benches" $findcmd)"
echo $benchfiles
"$repocopy/benches/run_benches.py" --coderev $1 --benchrev "$benchcode_rev" \
    --output "$resultfile" $benchfiles \
    ${ONLY_THESE_BENCHS:+--only $ONLY_THESE_BENCHS} 2>&1
    # Get progress reports on stdout

destroy_instrumented_revision "$builddir" "$repocopy"
