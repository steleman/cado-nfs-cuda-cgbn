#!/usr/bin/env bash

source ../guards.sh
source intro.sh

guard_node_amount 8
guard_mpi # Included last, because its warnings are harder to understand
# in a single-node environment.

if ! [ $RSA240_MAT10_200 ]; then
    echo "rsa240_matmul.sh needs \$RSA240_MAT10_200 to point to a matrix." 2>&1
    exit 1
fi

DATA="$(mktemp -d)"
cdir="$DATA/cache"

matrix_bn=$(basename $RSA240_MAT10_200 .bin)
matrix_dir=$(dirname $RSA240_MAT10_200)

ln -s "$RSA240_MAT10_200" "$DATA/$matrix_bn.bin"
ln -s "$matrix_dir/$matrix_bn.rw.bin" "$DATA/$matrix_bn.rw.bin"
ln -s "$matrix_dir/$matrix_bn.cw.bin" "$DATA/$matrix_bn.cw.bin"

guard_external_file "$matrix_dir/$matrix_bn.rw.bin" \
    bb2740ff4a3e549d67e507b24dea3ff6e9cde93f
echo "Validated $matrix_dir/$matrix_bn.rw.bin"
guard_external_file "$matrix_dir/$matrix_bn.cw.bin" \
    2f0824d541bdc2fe4b802e06055e1d6c782fbda1
echo "Validated $matrix_dir/$matrix_bn.rw.bin"
guard_external_file "$RSA240_MAT10_200" \
    17c06d454cc2b93458337915f14f690e688ff16d
echo "Validated $matrix_dir/$matrix_bn.bin"

mpi=(
$MPI/bin/mpiexec -n 8
    -machinefile $HOSTFILE
    --map-by node
    --mca plm_rsh_agent ${SSH:-ssh}
    --mca mtl ofi
    --mca mtl_ofi_prov psm2
    --mca btl '^openib'
)
cargs=(
    m=128 n=64 prime=2
    mpi=4x2 thr=2x32
    # This line and the CPU bindings make this bench very picky about cluster geometry.
    # We could explore ways of making this a tad more general.
    sequential_cache_build=16
    sequential_cache_read=2
    ys=0..64
    wdir=$DATA
    static_random_matrix="$matrix_bn.bin"
    cpubinding="Package=>2x1 L2Cache*16=>1x32 PU*2=>1x1"
)

"${mpi[@]}" ../../linalg/bwc/dispatch "${cargs[@]}"

tfile=$(mktemp)
/usr/bin/env time --output "$tfile" --format "%e %M" \
${mpi[@]} ../../linalg/bwc/krylov "${cargs[@]}" start=0 interval=128 end=128 \
1>$DATA/krylov_log

t=$(cut --delimiter=' ' --fields=1 < "$tfile")
m=$(cut --delimiter=' ' --fields=2 < "$tfile")
echo -e "rsa240_matmul\t$t\tTIME_s"
echo -e "rsa240_matmul\t$m\tMEMORY_kB"
cleanup
rm $tfile

