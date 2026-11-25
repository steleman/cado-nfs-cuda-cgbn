#!/usr/bin/env bash

set -e

source intro.sh


q0=800000000
q1=2100000000

while [ $# -ne 0 ] ; do
    if [ $# -gt 1 ] && [[ $2 =~ ^[0-9]+$ ]] && [[ $1 =~ ^-(q[01])$ ]] ; then
        eval "${BASH_REMATCH[1]}=$2"
        shift 2
    else
        echo "unknown argument $1"
        exit 1
    fi
done

DATA="$(mktemp -d)"
CACHEDIR="$DATA"

ensure_factor_bases

tfile=$(mktemp)

echo "Running sieving bench..." 1>&2
/usr/bin/env time --output "$tfile" --format "%e %M" \
  ../../sieve/las -poly rsa240.poly \
  -fb1 $DATA/rsa240.fb1.gz -lim0 1800000000 -lim1 2100000000 -lpb0 36 -lpb1 37\
  -q0 $q0 -q1 $q1 -sqside 1 -A 32 -mfb0 72 -mfb1 111 -lambda0 2.2 -lambda1 3.2 \
  -random-sample 1024 -t auto -bkmult 1,1l:1.15,1s:1.4,2s:1.1 \
   -bkthresh1 90000000 -adjust-strategy 2 -fbc $CACHEDIR/rsa240.fbc \
   -production \
   1>$DATA/las_log


t=$(cut --delimiter=' ' --fields=1 < "$tfile")
m=$(cut --delimiter=' ' --fields=2 < "$tfile")
echo -e "rsa240_2sided_sieve\t$t\tTIME_s"
echo -e "rsa240_2sided_sieve\t$m\tMEMORY_kB"
cleanup
rm $tfile
