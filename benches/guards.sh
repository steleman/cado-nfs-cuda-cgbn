guard_hostfile() {
    if ! [ "$HOSTFILE" ]; then
        echo "No hostfile given, creating a dummy one."
        HOSTFILE=$(mktemp)
        hostname>"$HOSTFILE"
    fi

    if ! [ -f "$HOSTFILE" ]; then
        echo "Given \$HOSTFILE ($HOSTFILE) is not a file!" 1>&2
        exit 1
    fi

    # Try to check if all nodes are from the same cluster.
    # This is g5k specific.
    local short_hostname=$(hostname | cut --delimiter='-' --fields=1)
    if grep --invert-match "^$short_hostname" "$HOSTFILE"; then
        echo "Warning: cannot ensure that compute nodes are homogeneous."
        echo "Note that in this case the result tagging system cannot ensure" \
             "full traceability"
    fi
    export HOSTFILE
}


guard_node_amount() {
    local namnt=$(sort "$HOSTFILE" | uniq | wc -l)
    echo "Found" $namnt "nodes"
    if [ $namnt -lt "$1" ] ; then
        echo "This benchmark requires" $1 "nodes at least." 1>&2
        exit 1
    fi
}

# We need to pin external files somehow, because we can't control them from
# the worktree and they may affect performance.
guard_external_file() {
    if ! [ -f "$1" ] ; then
        echo "Supplied file" $1 "does not exist!" 1>&2
        exit 1
    fi

    local digest=$(sha1sum -b "$1" | cut --delim=' ' --fields=1)
    if [ "$digest" != "$2" ] ; then
        echo "Supplied file" $1 "changed! (expected $2 got $digest)" 1>&2
        echo "If this is intentional, change the checksum at " \
             "${BASH_SOURCE[1]}:${BASH_LINENO[0]}" 1>&2
        exit 1
    fi
}

guard_mpi() {
    if ! [ "$MPI" ]; then
        cnt=$(which -a mpiexec | wc -w)
        if [ $cnt -eq 0 ]; then
            echo "Cannot locate MPI. Set \$MPI such that \$MPI/bin/mpiexec resolves." 1>&2
            exit 1
        fi
        if [ $cnt -gt 1 ]; then
            echo "Found multiple MPI installations. Set \$MPI to" \
                 "the root of the one you wish to use." 1>&2
            exit 1
        fi

        MPI=$(realpath $(which mpiexec)/../..)
        if [ -p "$MPI/bin/mpiexec" ]; then
            echo "mpiexec is not in a /bin/ folder. This is strange." 1>&2
            exit 1
        fi
    fi
}
