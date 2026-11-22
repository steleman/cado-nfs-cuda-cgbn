#ifndef CADO_CUDA_CHECK_CUH
#define CADO_CUDA_CHECK_CUH

/* Whether this binary has GPU code that the current device can run.
 * A binary built for other GPUs (CMAKE_CUDA_ARCHITECTURES=native on a
 * development card, then copied to a B200) would otherwise fail at its
 * first kernel launch. The probe kernel is compiled into each CUDA file
 * with the same architectures as its other kernels. */

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

namespace {

__global__ void cado_cuda_probe_kernel() {}

/* who: the module, for the message (printed once per module) */
inline bool cado_cuda_can_run(const char * who)
{
    cudaFuncAttributes a;
    cudaError_t const e = cudaFuncGetAttributes(&a, cado_cuda_probe_kernel);
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    static bool said = false;
    if (!said) {
        said = true;
        int dev = -1, maj = 0, mnr = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        fprintf(stderr, "# %s: this binary has no GPU code for device %d"
                " (compute capability %d.%d: %s); using the CPU. Rebuild with"
                " CMAKE_CUDA_ARCHITECTURES (or CADO_CUDA_ARCHITECTURES)"
                " including %d%d.\n", who, dev, maj, mnr,
                cudaGetErrorString(e), maj, mnr);
    }
    return false;
}

/* Device memory that may wait for memory to come back. Several threads
 * of a process (the las subjobs) share a GPU; each one's scratch (sort
 * keys, CUB's temporary storage) is in use for a few milliseconds of
 * each special-q, so when an allocation does not fit, it fits again
 * soon. Instead of failing at once, give back the free memory that the
 * device's default pool holds (stream-ordered allocations of this
 * process), wait 20 ms and try again, for up to CADO_GPU_OOM_WAIT
 * seconds (default 300; 0: fail at once). The c180 (I=15, 8 subjobs on
 * 32 GB) lost workunits to cudaMalloc failures in the sort buffers.
 * stream: nullptr for cudaMalloc, else cudaMallocAsync on that stream. */
inline cudaError_t cado_cuda_malloc_wait(void ** p, size_t bytes,
        const char * who, cudaStream_t stream = nullptr, bool async = false)
{
    static double const limit = [] {
        const char * e = getenv("CADO_GPU_OOM_WAIT");
        return e ? atof(e) : 300.0;
    }();
    double waited = 0;
    for (;;) {
        cudaError_t const r = async ? cudaMallocAsync(p, bytes, stream)
                                    : cudaMalloc(p, bytes);
        if (r != cudaErrorMemoryAllocation || waited >= limit)
            return r;
        (void) cudaGetLastError();
        int dev = 0;
        cudaMemPool_t mp;
        if (cudaGetDevice(&dev) == cudaSuccess
                && cudaDeviceGetDefaultMemPool(&mp, dev) == cudaSuccess)
            (void) cudaMemPoolTrimTo(mp, 0);
        (void) cudaGetLastError();
        if (waited == 0) {
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            fprintf(stderr, "# %s: %zu MB of GPU memory not available"
                    " (%zu MB free), waiting\n", who, bytes >> 20, fr >> 20);
        }
        struct timespec const ts = { 0, 20 * 1000 * 1000 };
        nanosleep(&ts, nullptr);
        waited += 0.02;
    }
}

}  /* namespace */

#endif
