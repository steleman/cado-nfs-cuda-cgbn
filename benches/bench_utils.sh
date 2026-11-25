export CFLAGS="-O2 -DNDEBUG"
export CXXFLAGS="-O2 -DNDEBUG"
export PTHREADS=1

: ${SSH:=ssh}
export SSH

repo=$(pwd)

# Consider setting CMAKE_BUILD_PARALLEL_LEVEL to an appropriate value
# Build revision $1, with instrumentation, at $2. Uses source directory at $3.
build_instrumented_revision() {
    local MPI=1 # Force a build with MPI support, for reproductibility.
    # This is a local variable because we want the calling script to be able
    # to set MPI to the MPI binaries' directory if need be.

    git worktree add -d "$3"

    git -C "$3" checkout $1 --quiet --force
    cp "$repo/benches" -r "$3"
    if ! (grep "add_subdirectory[[:blank:]]*(benches" "$3/CMakeLists.txt"); then
        echo "Revision " $1 " does not support benchmarks, patching in..."
        echo "add_subdirectory(benches EXCLUDE_FROM_ALL)">>"$3/CMakeLists.txt"
    fi

    arch="$(gcc -march=native -Q --help=target | grep "march" | head -n 1 \
            | cut --delimiter='=' --fields=2 | tr -d '[:space:]')"
    echo "Detected architecture" $arch
    CFLAGS="$CFLAGS -march=$arch -mtune=$arch"
    CXXFLAGS="$CXXFLAGS -march=$arch -mtune=$arch"

    if type -p nix > /dev/null 2>&1 && [ -f "$3/shell.nix" ] ; then
        echo "Trying to make a reproducible build..."

        nix-build "$3/shell.nix" --argstr CFLAGS "$CFLAGS" \
                            --argstr CXXFLAGS "$CXXFLAGS" \
                            ${MPI:+ --arg MPI true} \
                            --arg doBench true
        if [ $? -eq 0 ] ; then
            echo "Reproducible build succeeded!"
            rm -rf "$2"
            ln -s $(realpath result/lib/cado-nfs-*) "$2"
            echo "$2" "is now a symlink to inside a nix-build."

            for rhost in $(uniq $HOSTFILE); do
                if [ $rhost == $(hostname) ]; then
                    continue
                fi

                echo "Copying the build to $rhost..."
                rdir=$($SSH $rhost "mktemp -d")
                scp -S $SSH -r result "$rhost":"$rdir"
                $SSH $rhost bash -c "ln -s $rdir'/lib/cado-nfs-*'" "$2"

                # This ensures that runtime dependencies are downloaded in
                # the store.
                echo "Ensuring that runtime dependencies are available on $rhost..."
                scp -S $SSH -r "$3/*.nix" "$rhost":"$rdir"
                $SSH $rhost "nix-shell $rdir/shell.nix"
            done

            return 0
        fi
    fi

    cmake -S "$3" -B "$2"
    cmake --build "$2"
    cmake --build "$2" --target benchmarks -- -k

    # Propagate the build to all hosts, at the same location.
    for rhost in $(uniq $HOSTFILE); do
        if [ $rhost == $(hostname) ]; then
            continue
        fi

        echo "Copying the build to $rhost..."
        scp -S $SSH -r "$2" "$rhost":"$2" 1>/dev/null
    done
}

# Cleanup build directory at $1 and git worktree at $2
destroy_instrumented_revision() {
    rm -rf "$1"
    git worktree remove --force "$2"
}

# Build the trailing part of a find commandline in findcmd, understands
# `EXCEPT_THESE_BENCH_PATHS` to prune subpaths.
build_find_cmdline() {
    local exceptcmd=""
    if [ "$EXCEPT_THESE_BENCH_PATHS" ] ; then
        for path in "$EXCEPT_THESE_BENCH_PATHS" ; do
            exceptcmd="$exceptcmd -path $builddir/benches/$path -prune -o "
        done
    fi
    findcmd="$exceptcmd -name benchlist.csv -print"
}
