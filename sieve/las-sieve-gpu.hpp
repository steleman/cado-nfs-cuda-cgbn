#ifndef CADO_LAS_SIEVE_GPU_HPP
#define CADO_LAS_SIEVE_GPU_HPP

/* GPU siever, see las-sieve-gpu.cpp. */

class nfs_work;
struct qlattice_basis;

/* Sieves the special-q on the GPU (after small_sieve_init). For now
 * only in check mode (CADO_LAS_GPU_SIEVE_CHECK=1); returns whether it
 * ran. */
bool las_sieve_gpu_run(nfs_work & ws, qlattice_basis const & Q);

/* check mode: compares the CPU sieve array of a bucket region (after
 * SminusS) with the GPU's */
void las_sieve_gpu_check_region(nfs_work const & ws, int side, unsigned int N,
        unsigned char const * S);

void las_sieve_gpu_report();

#endif /* CADO_LAS_SIEVE_GPU_HPP */
