/* Prints the number of usable CUDA devices (0 if none or on any error).
 * bwc.pl runs it to decide whether the linear algebra goes to the GPU.
 *
 * CADO_BWC_SIMULATE_GPUS=<n> (testing only) reports n devices when there
 * is at least one; the matrices then share the real ones (device choice
 * is modulo the real count) and NCCL is allowed several ranks per GPU.
 * That exercises the multi-GPU code on one card, without any speedup.
 *
 * cuda_devices --nccl prints 1 if this bwc was built with NCCL, else 0
 * (bwc.pl's comm=nccl, cado-nfs.py --nccl).
 *
 * cuda_devices --min-free prints the smallest free memory, in bytes, over
 * the devices (0 if none): bwc.pl's mksol_split=auto checks that a whole
 * copy of the matrix fits on one GPU. */
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

int main(int argc, char ** argv)
{
    if (argc > 1 && strcmp(argv[1], "--nccl") == 0) {
#ifdef CADO_BWC_HAVE_NCCL
        printf("1\n");
#else
        printf("0\n");
#endif
        return 0;
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        n = 0;
    if (argc > 1 && strcmp(argv[1], "--min-free") == 0) {
        size_t lowest = 0;
        for (int d = 0 ; d < n ; d++) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(d) != cudaSuccess
                    || cudaMemGetInfo(&fr, &tot) != cudaSuccess)
                continue;
            if (d == 0 || fr < lowest)
                lowest = fr;
        }
        printf("%zu\n", lowest);
        return 0;
    }
    const char * sim = getenv("CADO_BWC_SIMULATE_GPUS");
    if (n > 0 && sim && atoi(sim) > 0)
        n = atoi(sim);
    printf("%d\n", n);
    return 0;
}
