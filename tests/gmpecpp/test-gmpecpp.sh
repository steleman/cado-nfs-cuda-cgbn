#!/usr/bin/env bash
# Tests of the gmp-ecpp stage (gmpecpp/README.md). $wdir is a temporary
# directory (provide-wdir.sh --env wdir).
#
#   test-gmpecpp.sh ecpp <source dir> <ecpp_prove>
#       a 60-digit prime proven, its certificate checked by
#       scripts/cadofactor/gmpecpp_stage.py, a tampered one rejected,
#       a composite reported as such
#   test-gmpecpp.sh ecm <ecm_gpu>
#       GPU ECM finds the 20-digit factor of a c120 (skipped: 77 without
#       a GPU)
#   test-gmpecpp.sh split <source dir>
#       the ECM driver of gmpecpp_stage.py, with ecm_gpu replaced by a
#       stub that first returns a composite factor p*q: p*q must be split
#       (no GPU needed)
#   test-gmpecpp.sh pipeline <cado-nfs.py>
#       cado-nfs.py on the same c120: ECM splits it, no NFS, both factors
#       printed (skipped without a GPU)

set -e

P60=826993228973320934591431305431053088603431230045106038780851
P20=33520139590742982907
P100=9536812418339909110267272166829235231596573107120397090067523779566288154364366744065335506902848701
C120=319675283513484918058163551025499894077534083281274173533659534645679078236490828955153152212286684999019169684450153807

: ${wdir:?missing}

have_gpu() {
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q '^GPU'
}

case "$1" in
ecpp)
    src="$2"
    prove="$3"
    "$prove" -o "$wdir/p60.cert" $P60 > "$wdir/out"
    grep -q '^status proven$' "$wdir/out"
    PYTHONPATH="$src/scripts" python3 - "$wdir/p60.cert" $P60 <<'EOF'
import re, sys
from cadofactor.gmpecpp_stage import verify_certificate
good, n = open(sys.argv[1]).read(), int(sys.argv[2])
ok, info = verify_certificate(good, n)
assert ok, info
print("certificate of %d steps checked" % info)
# the first step's q, plus 2
bad = re.sub(r"^q (\d+)$", lambda m: "q %d" % (int(m.group(1)) + 2), good,
             count=1, flags=re.M)
assert bad != good
ok, info = verify_certificate(bad, n)
assert not ok, "a tampered certificate was accepted"
print("tampered certificate rejected:", info)
EOF
    c=$(python3 -c "print($P20 * $P60)")
    rc=0
    "$prove" $c > "$wdir/out" || rc=$?
    [ $rc = 1 ] && grep -q '^status composite$' "$wdir/out"
    ;;
ecm)
    have_gpu || { echo "no GPU: skipped" ; exit 77 ; }
    out=$(echo $C120 | "$2" -b1 11000 -c 1 -s 1 -)
    echo "$out"
    echo "$out" | grep -q "^factor $P20$"
    ;;
split)
    PYTHONPATH="$2/scripts" python3 - "$2" <<'EOF'
import os, sys
from cadofactor import gmpecpp_stage as g, cadoparams
p, q = 100000000003, 1000000000039
r = 33520139590742982907 * 1846453486864959488617
N = p * q * r
class Stub(g.GmpEcppStage):
    def _ecm_command(self, prm):
        return ["stub"]
    def _ecm_gpu(self, cmd, n, b1, b2, curves, seed, seconds):
        if n % (p * q) == 0 and n != p * q:
            return p * q, curves, seed + 1, 0.0  # two primes on one curve
        if n == p * q:
            return p, curves, seed + 1, 0.0
        return None, curves, seed + 1, 0.0
st = Stub(os.devnull, os.path.join(sys.argv[1], "parameters"))
prm = cadoparams.Parameters()
prm.readparams(["gmpecpp.ecm_digits=15"])
primes, left = st.run_ecm(N, prm)
assert primes == [p, q], primes
assert left == [r], left
print("p*q split; left:", left)
EOF
    ;;
pipeline)
    have_gpu || { echo "no GPU: skipped" ; exit 77 ; }
    out=$("$2" $C120 --workdir "$wdir/c120" | tail -1)
    echo "$out"
    [ "$out" = "$P20 $P100" ]
    ;;
*)
    echo "usage: $0 ecpp|ecm|pipeline ..." >&2
    exit 1
    ;;
esac
