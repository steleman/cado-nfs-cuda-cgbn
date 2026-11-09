/* GPU sparse matrix times vector over GF(2) for bwc (see
 * matmul-cuda-kernels.h).
 *
 * Gather: one warp per major index (row). The lanes read the row's
 * indices with coalesced loads, XOR the source elements they name, and
 * the warp combines the 32 partial sums with shuffles. The source vector
 * (8 bytes per index for b64) is small enough to stay in L2, so the cost
 * is mostly the index stream.
 *
 * Scatter: same walk, but each lane XORs src[i] into dst[j] atomically.
 * bwc only uses it outside the iterations (the matrix is stored for the
 * gather direction).
 *
 * Device choice: the n-th matrix created in a process goes to device
 * (local_rank + n * local_size) % ndev, where local_rank/local_size come
 * from the MPI launcher's environment (Open MPI, MPICH, Slurm) and are
 * 0/1 without one. So T threads in one process spread over the GPUs, and
 * so do R ranks on a node with one thread each. CADO_BWC_CUDA_DEVICE
 * overrides the choice (a fixed device for every matrix).
 */

#include "matmul-cuda-kernels.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x) do {                                              \
        cudaError_t const e_ = (x);                                     \
        if (e_ != cudaSuccess) {                                        \
            fprintf(stderr, "bwc cuda: %s failed at %s:%d: %s\n",       \
                    #x, __FILE__, __LINE__, cudaGetErrorString(e_));    \
            abort();                                                    \
        }                                                               \
    } while (0)

struct bwc_cuda_mat {
    int dev;
    unsigned int nmajor, nminor, words;
    uint32_t * q;           /* device copy of the matrix_u32 data */
    uint64_t * start;       /* nmajor + 1 offsets into q: first index */
    uint64_t * vin;         /* device vectors, max(nmajor,nminor) elts */
    uint64_t * vout;
    cudaStream_t stream;
    cudaEvent_t ev[4];
    double t_kernel, t_copies;
    unsigned long calls;
};

static int env_int(const char * const * names, int dflt)
{
    for ( ; *names ; names++) {
        const char * v = getenv(*names);
        if (v && *v) return atoi(v);
    }
    return dflt;
}

static int pick_device()
{
    static std::atomic<int> counter { 0 };
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    const char * fixed = getenv("CADO_BWC_CUDA_DEVICE");
    if (fixed && *fixed) return atoi(fixed) % ndev;
    static const char * const lr[] = { "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID", "SLURM_LOCALID", nullptr };
    static const char * const ls[] = { "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MPI_LOCALNRANKS", "SLURM_NTASKS_PER_NODE", nullptr };
    int const local_rank = env_int(lr, 0);
    int const local_size = env_int(ls, 1);
    int const n = counter++;
    return (local_rank + n * local_size) % ndev;
}

/* XOR-reduce a 64-bit value across the warp */
static __device__ __forceinline__ uint64_t warp_xor(uint64_t v)
{
    for (int o = 16 ; o ; o >>= 1)
        v ^= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template<int W>
static __global__ void __launch_bounds__(256)
gather_kernel(const uint32_t * __restrict__ q,
        const uint64_t * __restrict__ start, unsigned int nmajor,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (row >= nmajor) return;
    uint64_t const b = start[row];
    uint64_t const e = start[row + 1] - 1;      /* skip the next length */
    uint64_t acc[W];
#pragma unroll
    for (int w = 0 ; w < W ; w++) acc[w] = 0;
    for (uint64_t k = b + lane ; k < e ; k += 32) {
        uint32_t const j = __ldg(q + k);
#pragma unroll
        for (int w = 0 ; w < W ; w++)
            acc[w] ^= __ldg(src + (size_t) j * W + w);
    }
#pragma unroll
    for (int w = 0 ; w < W ; w++) acc[w] = warp_xor(acc[w]);
    if (lane == 0) {
#pragma unroll
        for (int w = 0 ; w < W ; w++)
            dst[(size_t) row * W + w] = acc[w];
    }
}

/* any width: one word per pass */
static __global__ void __launch_bounds__(256)
gather_kernel_any(const uint32_t * __restrict__ q,
        const uint64_t * __restrict__ start, unsigned int nmajor,
        unsigned int words,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (row >= nmajor) return;
    uint64_t const b = start[row];
    uint64_t const e = start[row + 1] - 1;
    for (unsigned int w = 0 ; w < words ; w++) {
        uint64_t acc = 0;
        for (uint64_t k = b + lane ; k < e ; k += 32)
            acc ^= src[(size_t) q[k] * words + w];
        acc = warp_xor(acc);
        if (lane == 0) dst[(size_t) row * words + w] = acc;
    }
}

static __global__ void __launch_bounds__(256)
scatter_kernel(const uint32_t * __restrict__ q,
        const uint64_t * __restrict__ start, unsigned int nmajor,
        unsigned int words,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (row >= nmajor) return;
    uint64_t const b = start[row];
    uint64_t const e = start[row + 1] - 1;
    for (unsigned int w = 0 ; w < words ; w++) {
        uint64_t const v = src[(size_t) row * words + w];
        if (!v) continue;
        for (uint64_t k = b + lane ; k < e ; k += 32)
            atomicXor((unsigned long long *) dst + (size_t) q[k] * words + w,
                    (unsigned long long) v);
    }
}

extern "C" struct bwc_cuda_mat * bwc_cuda_mat_create(const uint32_t * q,
        size_t qsize, unsigned int nmajor, unsigned int nminor,
        unsigned int words)
{
    /* offsets of each major's first index */
    std::vector<uint64_t> start(nmajor + 1);
    size_t pos = 0;
    for (unsigned int i = 0 ; i < nmajor ; i++) {
        if (pos >= qsize) {
            fprintf(stderr, "bwc cuda: matrix data too short\n");
            return nullptr;
        }
        start[i] = pos + 1;
        pos += 1 + (size_t) q[pos];
    }
    if (pos != qsize) {
        fprintf(stderr, "bwc cuda: matrix data has %zu words, expected %zu\n",
                qsize, pos);
        return nullptr;
    }
    start[nmajor] = pos + 1;

    auto * M = new bwc_cuda_mat();
    M->dev = pick_device();
    M->nmajor = nmajor;
    M->nminor = nminor;
    M->words = words;
    CUDA_CHECK(cudaSetDevice(M->dev));
    size_t const vmax = (size_t) (nmajor > nminor ? nmajor : nminor) * words;
    CUDA_CHECK(cudaMalloc(&M->q, (qsize ? qsize : 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&M->start, start.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&M->vin, (vmax ? vmax : 1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&M->vout, (vmax ? vmax : 1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(M->q, q, qsize * sizeof(uint32_t),
                cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(M->start, start.data(),
                start.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamCreateWithFlags(&M->stream, cudaStreamNonBlocking));
    for (auto & e : M->ev) CUDA_CHECK(cudaEventCreate(&e));
    return M;
}

extern "C" void bwc_cuda_mat_free(struct bwc_cuda_mat * M)
{
    if (!M) return;
    cudaSetDevice(M->dev);
    cudaStreamSynchronize(M->stream);
    for (auto & e : M->ev) cudaEventDestroy(e);
    cudaStreamDestroy(M->stream);
    cudaFree(M->q);
    cudaFree(M->start);
    cudaFree(M->vin);
    cudaFree(M->vout);
    delete M;
}

extern "C" void bwc_cuda_mat_mul(struct bwc_cuda_mat * M, void * dst,
        const void * src, int gather)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    size_t const W = M->words;
    size_t const nin = (gather ? M->nminor : M->nmajor) * W * sizeof(uint64_t);
    size_t const nout = (gather ? M->nmajor : M->nminor) * W * sizeof(uint64_t);
    unsigned int const threads = 256;
    unsigned int const blocks = (unsigned int)
        (((size_t) M->nmajor * 32 + threads - 1) / threads);
    cudaStream_t const s = M->stream;

    CUDA_CHECK(cudaEventRecord(M->ev[0], s));
    CUDA_CHECK(cudaMemcpyAsync(M->vin, src, nin, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(M->ev[1], s));
    if (blocks) {
        if (gather) {
            switch (W) {
            case 1: gather_kernel<1><<<blocks, threads, 0, s>>>(M->q,
                            M->start, M->nmajor, M->vin, M->vout); break;
            case 2: gather_kernel<2><<<blocks, threads, 0, s>>>(M->q,
                            M->start, M->nmajor, M->vin, M->vout); break;
            case 4: gather_kernel<4><<<blocks, threads, 0, s>>>(M->q,
                            M->start, M->nmajor, M->vin, M->vout); break;
            default: gather_kernel_any<<<blocks, threads, 0, s>>>(M->q,
                            M->start, M->nmajor, M->words, M->vin, M->vout);
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(M->vout, 0, nout, s));
            scatter_kernel<<<blocks, threads, 0, s>>>(M->q, M->start,
                    M->nmajor, M->words, M->vin, M->vout);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemsetAsync(M->vout, 0, nout, s));
    }
    CUDA_CHECK(cudaEventRecord(M->ev[2], s));
    CUDA_CHECK(cudaMemcpyAsync(dst, M->vout, nout, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord(M->ev[3], s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    float a, b, c;
    cudaEventElapsedTime(&a, M->ev[0], M->ev[1]);
    cudaEventElapsedTime(&b, M->ev[1], M->ev[2]);
    cudaEventElapsedTime(&c, M->ev[2], M->ev[3]);
    M->t_copies += (a + c) * 1e-3;
    M->t_kernel += b * 1e-3;
    M->calls++;
}

extern "C" int bwc_cuda_mat_device(const struct bwc_cuda_mat * M)
{
    return M->dev;
}

extern "C" void bwc_cuda_mat_times(const struct bwc_cuda_mat * M,
        double * kernel, double * copies, unsigned long * calls)
{
    *kernel = M->t_kernel;
    *copies = M->t_copies;
    *calls = M->calls;
}
