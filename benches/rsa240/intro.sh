ensure_factor_bases() {
    if ! [ -f "$DATA/rsa240.fb1.gz" ] ; then
        echo "Creating side 1 factor base..." 1>&2
        ../../sieve/makefb -poly rsa240.poly -side 1 -lim 2100000000 \
        -maxbits 16 -t 16 -out $DATA/rsa240.fb1.gz
    fi

    if ! [ -f "$CACHEDIR/rsa240.fbc" ] ; then
        echo "Creating side 0 factor base cache..." 1>&2
        ../../sieve/las -poly rsa240.poly -fb1 $DATA/rsa240.fb1.gz \
         -lim0 1800000000 -lim1 2100000000 -lpb0 36 -lpb1 37 -q0 $q0 -q1 $q1\
         -sqside 1 -A 32 -mfb0 72 -mfb1 111 -lambda0 2.2 -lambda1 3.2 \
         -random-sample 0 -t auto -bkmult 1,1l:1.15,1s:1.4,2s:1.1\
         -bkthresh1 90000000 -adjust-strategy 2\
         -production \
         -fbc $CACHEDIR/rsa240.fbc
    fi
}

ensure_primeproduct() {
    if ! [ -f "$DATA/rsa240.batch0" ] ; then
        echo "Creating side 0 batch product file..." 1>&2
        ../../sieve/ecm/precompbatch -poly rsa240.poly \
        -lim0 0 -lim1 2100000000 \
        -batchfile0 $DATA/rsa240.batch0 -batchfile1 /dev/null \
        -batchlpb0 31 -batchlpb1 30
    fi
}

cleanup() {
    if [ "$CACHEDIR" ]; then
        rm -rf "$CACHEDIR" 2>&1 > /dev/null
    fi

    if [ "$DATA" ]; then
        rm -rf "$DATA" 2>&1 > /dev/null
    fi
}
