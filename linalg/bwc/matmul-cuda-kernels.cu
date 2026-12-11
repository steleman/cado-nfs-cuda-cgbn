/* GPU sparse matrix times vector over GF(2) for bwc (see
 * matmul-cuda-kernels.h).
 *
 * Work is cut into items of at most CHUNK indices: a row up to CHUNK
 * long is one item, a longer one several (row lengths are very uneven:
 * on a c120 block the median is 33, the longest 182,916, and one warp on
 * that row used to finish long after the rest). The long rows' items
 * come first so they start early.
 *
 * Gather: one warp per item. The lanes read the indices with coalesced
 * streaming loads, XOR the source elements they name, and the warp
 * combines the 32 partial sums with shuffles; a row's only item stores
 * its result, the items of a long row XOR theirs in atomically. The cost
 * is the index stream (0.40 ms of the 0.95 ms per product on the c120
 * block) plus the random reads from the source vector, which stays in
 * L2. A read fetches a 32-byte sector, so wider elements cost little
 * more: b128 the same as b64, b256 1.3 times.
 *
 * Column bands: when the source vector of the gather is larger than
 * half the L2 cache (c160 block: 5.2 million 16-byte elements, 84 MB,
 * against 64 MB on the RTX PRO 4500), the gathers miss L2. The indices
 * are then regrouped by column band at upload (each band's part of each
 * row: the same entries, in the same order within a row), and the
 * gather runs one band after the other, each XORing its partial sums
 * into dst (cleared first), so that each band reads only a slice of the
 * source that fits in L2. CADO_BWC_CUDA_BANDS=<n> sets the number of
 * bands (1: none).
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
#include "cado_cuda_check.cuh"
#include <cub/cub.cuh>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#define CUDA_CHECK(x) do {                                              \
        cudaError_t const e_ = (x);                                     \
        if (e_ != cudaSuccess) {                                        \
            fprintf(stderr, "bwc cuda: %s failed at %s:%d: %s\n",       \
                    #x, __FILE__, __LINE__, cudaGetErrorString(e_));    \
            abort();                                                    \
        }                                                               \
    } while (0)

/* at most this many indices per work item */
#define CHUNK 4096

struct item {
    uint64_t begin;         /* offset of the first index in q */
    uint32_t len;           /* <= CHUNK */
    uint32_t row;           /* major index; top bit: XOR atomically */
};
#define ITEM_ATOMIC 0x80000000u

#define MAX_BANDS 64

/* the matrix on the device, for the gather in one direction */
struct layout {
    uint32_t * q = nullptr; /* device copy of the matrix_u32 data, or of
                               its indices regrouped by band */
    item * items = nullptr;
    unsigned int nitems = 0;
    unsigned int nbands = 1;    /* 1: no bands */
    unsigned int band_items[MAX_BANDS + 1] = { 0 };  /* items of band b:
                               [band_items[b], band_items[b + 1]) */
    int has_split = 0;      /* some row has several items */
    size_t qsize = 0;
};

/* the other direction (the scatter, which secure and the bwc gather
 * program use) is an atomic XOR per entry: c160, 64 bits, 45 ms a
 * product, against 16 ms for a gather of 128 bits. After this many
 * scatter products, the transposed matrix is built (once, if the GPU
 * has the memory for it) and they become gathers. */
#define TRANSPOSE_AFTER 8

struct bwc_cuda_mat {
    int dev;
    unsigned int nmajor, nminor, words;
    layout L[2];            /* [0]: as stored (gather: dst indexed by the
                               stored rows); [1]: transposed, built when
                               scatter products repeat */
    int tr_state;           /* L[1]: 0 not tried, 1 built, -1 not built */
    unsigned long nscatter;
    uint64_t * vin;         /* device vectors, max(nmajor,nminor) elts */
    uint64_t * vout;
    cudaStream_t stream;
    cudaEvent_t ev[4];
    int pending;            /* a device product's events not read yet */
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

template<int W> struct vload;
template<> struct vload<1> {
    static __device__ __forceinline__ void x(uint64_t * a, const uint64_t * p)
    { a[0] ^= __ldg(p); }
};
template<> struct vload<2> {
    static __device__ __forceinline__ void x(uint64_t * a, const uint64_t * p)
    {
        ulonglong2 const v = __ldg((const ulonglong2 *) p);
        a[0] ^= v.x; a[1] ^= v.y;
    }
};
template<> struct vload<4> {
    static __device__ __forceinline__ void x(uint64_t * a, const uint64_t * p)
    {
        ulonglong2 const v = __ldg((const ulonglong2 *) p);
        ulonglong2 const u = __ldg((const ulonglong2 *) p + 1);
        a[0] ^= v.x; a[1] ^= v.y; a[2] ^= u.x; a[3] ^= u.y;
    }
};

/* ACC: XOR the result into dst (bands after the first), else store it */
template<int W, bool ACC>
static __global__ void __launch_bounds__(256)
gather_kernel(const uint32_t * __restrict__ q,
        const item * __restrict__ items, unsigned int nitems,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (w >= nitems) return;
    item const it = items[w];
    const uint32_t * qq = q + it.begin;
    uint64_t acc[W];
#pragma unroll
    for (int u = 0 ; u < W ; u++) acc[u] = 0;
    unsigned int k = lane;
    /* two loads in flight per lane */
    for ( ; k + 32 < it.len ; k += 64) {
        uint32_t const j0 = __ldcs(qq + k);
        uint32_t const j1 = __ldcs(qq + k + 32);
        vload<W>::x(acc, src + (size_t) j0 * W);
        vload<W>::x(acc, src + (size_t) j1 * W);
    }
    if (k < it.len)
        vload<W>::x(acc, src + (size_t) __ldcs(qq + k) * W);
#pragma unroll
    for (int u = 0 ; u < W ; u++) acc[u] = warp_xor(acc[u]);
    if (lane == 0) {
        size_t const r = (size_t) (it.row & ~ITEM_ATOMIC) * W;
        if (it.row & ITEM_ATOMIC) {
#pragma unroll
            for (int u = 0 ; u < W ; u++)
                atomicXor((unsigned long long *) dst + r + u,
                        (unsigned long long) acc[u]);
        } else if (ACC) {
#pragma unroll
            for (int u = 0 ; u < W ; u++) dst[r + u] ^= acc[u];
        } else {
#pragma unroll
            for (int u = 0 ; u < W ; u++) dst[r + u] = acc[u];
        }
    }
}

/* any width: one word per pass */
static __global__ void __launch_bounds__(256)
gather_kernel_any(const uint32_t * __restrict__ q,
        const item * __restrict__ items, unsigned int nitems,
        unsigned int words, bool accumulate,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (w >= nitems) return;
    item const it = items[w];
    const uint32_t * qq = q + it.begin;
    size_t const r = (size_t) (it.row & ~ITEM_ATOMIC) * words;
    for (unsigned int u = 0 ; u < words ; u++) {
        uint64_t acc = 0;
        for (unsigned int k = lane ; k < it.len ; k += 32)
            acc ^= src[(size_t) qq[k] * words + u];
        acc = warp_xor(acc);
        if (lane == 0) {
            if (it.row & ITEM_ATOMIC)
                atomicXor((unsigned long long *) dst + r + u,
                        (unsigned long long) acc);
            else if (accumulate)
                dst[r + u] ^= acc;
            else
                dst[r + u] = acc;
        }
    }
}

static __global__ void __launch_bounds__(256)
scatter_kernel(const uint32_t * __restrict__ q,
        const item * __restrict__ items, unsigned int nitems,
        unsigned int words,
        const uint64_t * __restrict__ src, uint64_t * __restrict__ dst)
{
    unsigned int const w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (w >= nitems) return;
    item const it = items[w];
    const uint32_t * qq = q + it.begin;
    size_t const r = (size_t) (it.row & ~ITEM_ATOMIC) * words;
    for (unsigned int u = 0 ; u < words ; u++) {
        uint64_t const v = src[r + u];
        if (!v) continue;
        for (unsigned int k = lane ; k < it.len ; k += 32)
            atomicXor((unsigned long long *) dst + (size_t) qq[k] * words + u,
                    (unsigned long long) v);
    }
}

/* the number of column bands: CADO_BWC_CUDA_BANDS, else enough for each
 * band's slice of the source vector to take at most 3/4 of the L2. c160
 * block (84 MB vector, 64 MB L2), ms per 128-bit product: 1 band 30.8,
 * 2 bands 15.8, 3 18.0, 4 20.8, 6 26.0 (each band rewrites dst) */
static unsigned int choose_bands(int dev, unsigned int nminor,
        unsigned int words)
{
    const char * e = getenv("CADO_BWC_CUDA_BANDS");
    long nb = 0;
    if (e && *e) {
        nb = atol(e);
    } else {
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        size_t const vbytes = (size_t) nminor * words * sizeof(uint64_t);
        size_t const slice = (size_t) l2 / 4 * 3;
        nb = slice ? (long) ((vbytes + slice - 1) / slice) : 1;
    }
    if (nb < 1) nb = 1;
    if (nb > MAX_BANDS) nb = MAX_BANDS;
    if ((unsigned long) nb > nminor) nb = nminor ? nminor : 1;
    return (unsigned int) nb;
}

/* items without column banding (single band, items point into q itself) */
static int make_items_unbanded(const uint32_t * q, size_t qsize,
        unsigned int nmajor, std::vector<item> & items, int & has_split)
{
    std::vector<item> heavy, light;
    light.reserve(nmajor);
    size_t pos = 0;
    for (unsigned int i = 0 ; i < nmajor ; i++) {
        if (pos >= qsize || pos + 1 + (size_t) q[pos] > qsize) {
            fprintf(stderr, "bwc cuda: matrix data too short\n");
            return 0;
        }
        size_t const len = q[pos];
        size_t const b = pos + 1;
        pos = b + len;
        if (len <= CHUNK) {
            light.push_back(item { b, (uint32_t) len, i });
        } else {
            for (size_t c = 0 ; c < len ; c += CHUNK)
                heavy.push_back(item { b + c,
                        (uint32_t) (len - c < CHUNK ? len - c : CHUNK),
                        i | ITEM_ATOMIC });
        }
    }
    if (pos != qsize) {
        fprintf(stderr, "bwc cuda: matrix data has %zu words, expected %zu\n",
                qsize, pos);
        return 0;
    }
    has_split = !heavy.empty();
    items.reserve(heavy.size() + light.size());
    items.insert(items.end(), heavy.begin(), heavy.end());
    items.insert(items.end(), light.begin(), light.end());
    return 1;
}

static unsigned int layout_threads(size_t qsize, unsigned int nmajor)
{
    if (qsize < (1u << 18) || nmajor <= 1) return 1;
    const char * e = getenv("CADO_BWC_CUDA_THREADS");
    unsigned int nth = 0;
    if (e && *e) {
        int const n = atoi(e);
        nth = n > 1 ? (unsigned int) n : 1u;
    } else {
        nth = std::thread::hardware_concurrency();
        if (!nth) nth = 1;
        static const char * const ls[] = { "OMPI_COMM_WORLD_LOCAL_SIZE",
            "MPI_LOCALNRANKS", "SLURM_NTASKS_PER_NODE", nullptr };
        int const local_size = env_int(ls, 1);
        if (local_size > 1)
            nth = (nth + (unsigned int) local_size - 1) / (unsigned int) local_size;
        if (nth > 32) nth = 32;
    }
    if (nth > nmajor) nth = nmajor;
    return nth ? nth : 1u;
}

struct band_chunk_stats {
    size_t ent[MAX_BANDS] = { 0 };
    size_t nheavy[MAX_BANDS] = { 0 };
    size_t nlight[MAX_BANDS] = { 0 };
};

template<int NB>
static void count_chunk_banded(const uint32_t * q, const size_t * roff,
        unsigned int r0, unsigned int r1, unsigned int nminor,
        const uint32_t * cut, unsigned int nbands, band_chunk_stats & out)
{
    unsigned int const nb = NB ? (unsigned int) NB : nbands;
    uint32_t const c1 = cut[1];
    uint32_t const c2 = nb > 2 ? cut[2] : 0;
    uint32_t const c3 = nb > 3 ? cut[3] : 0;
    size_t ent[MAX_BANDS] = { 0 };
    size_t nheavy[MAX_BANDS] = { 0 };
    size_t nlight[MAX_BANDS] = { 0 };

    for (unsigned int i = r0 ; i < r1 ; i++) {
        uint32_t rc[MAX_BANDS];
        for (unsigned int b = 0 ; b < nb ; b++) rc[b] = 0;
        const uint32_t * p = q + roff[i] + 1;
        const uint32_t * const pend = q + roff[i + 1];
        for ( ; p < pend ; ++p) {
            uint32_t const col = *p;
            if (col >= nminor) continue;
            unsigned int b;
            if constexpr (NB == 2) {
                b = (unsigned int) (col >= c1);
            } else if constexpr (NB == 3) {
                b = (unsigned int) (col >= c1) + (unsigned int) (col >= c2);
            } else if constexpr (NB == 4) {
                b = (unsigned int) (col >= c1) + (unsigned int) (col >= c2)
                    + (unsigned int) (col >= c3);
            } else if (nb <= 8) {
                b = 0;
                for (unsigned int j = 1 ; j < nb ; j++)
                    b += (unsigned int) (col >= cut[j]);
            } else {
                unsigned int lo = 0, hi = nb;
                while (lo + 1 < hi) {
                    unsigned int const mid = (lo + hi) >> 1;
                    if (col >= cut[mid]) lo = mid;
                    else hi = mid;
                }
                b = lo;
            }
            rc[b]++;
        }
        for (unsigned int b = 0 ; b < nb ; b++) {
            uint32_t const len = rc[b];
            if (!len) continue;
            ent[b] += len;
            if (len <= CHUNK)
                nlight[b]++;
            else
                nheavy[b] += ((size_t) len + CHUNK - 1) / CHUNK;
        }
    }
    for (unsigned int b = 0 ; b < nb ; b++) {
        out.ent[b] = ent[b];
        out.nheavy[b] = nheavy[b];
        out.nlight[b] = nlight[b];
    }
}

template<int NB>
static void fill_chunk_banded(const uint32_t * q, const size_t * roff,
        unsigned int r0, unsigned int r1, unsigned int nminor,
        const uint32_t * cut, unsigned int nbands,
        uint32_t * qb_base, item * items_base,
        const size_t * qb_off, const size_t * heavy_off,
        const size_t * light_off)
{
    unsigned int const nb = NB ? (unsigned int) NB : nbands;
    uint32_t const c1 = cut[1];
    uint32_t const c2 = nb > 2 ? cut[2] : 0;
    uint32_t const c3 = nb > 3 ? cut[3] : 0;
    uint32_t * qptr[MAX_BANDS];
    item * hptr[MAX_BANDS];
    item * lptr[MAX_BANDS];
    for (unsigned int b = 0 ; b < nb ; b++) {
        qptr[b] = qb_base + qb_off[b];
        hptr[b] = items_base + heavy_off[b];
        lptr[b] = items_base + light_off[b];
    }

    for (unsigned int i = r0 ; i < r1 ; i++) {
        uint32_t * row_start[MAX_BANDS];
        for (unsigned int b = 0 ; b < nb ; b++) row_start[b] = qptr[b];
        const uint32_t * p = q + roff[i] + 1;
        const uint32_t * const pend = q + roff[i + 1];
        for ( ; p < pend ; ++p) {
            uint32_t const col = *p;
            if (col >= nminor) continue;
            unsigned int b;
            if constexpr (NB == 2) {
                b = (unsigned int) (col >= c1);
            } else if constexpr (NB == 3) {
                b = (unsigned int) (col >= c1) + (unsigned int) (col >= c2);
            } else if constexpr (NB == 4) {
                b = (unsigned int) (col >= c1) + (unsigned int) (col >= c2)
                    + (unsigned int) (col >= c3);
            } else if (nb <= 8) {
                b = 0;
                for (unsigned int j = 1 ; j < nb ; j++)
                    b += (unsigned int) (col >= cut[j]);
            } else {
                unsigned int lo = 0, hi = nb;
                while (lo + 1 < hi) {
                    unsigned int const mid = (lo + hi) >> 1;
                    if (col >= cut[mid]) lo = mid;
                    else hi = mid;
                }
                b = lo;
            }
            *qptr[b]++ = col;
        }
        for (unsigned int b = 0 ; b < nb ; b++) {
            size_t const len = (size_t) (qptr[b] - row_start[b]);
            if (!len) continue;
            size_t const b0 = (size_t) (row_start[b] - qb_base);
            if (len <= CHUNK) {
                *lptr[b]++ = item { b0, (uint32_t) len, i };
            } else {
                for (size_t c = 0 ; c < len ; c += CHUNK) {
                    uint32_t const clen = (uint32_t)
                        (len - c < CHUNK ? len - c : CHUNK);
                    *hptr[b]++ = item { b0 + c, clen, i | ITEM_ATOMIC };
                }
            }
        }
    }
}

/* two-pass threaded regrouping into nbands (> 1) column bands, producing
 * the same qb and items arrays (long rows' pieces first in each band) */
static int make_items_banded(const uint32_t * q, size_t qsize,
        unsigned int nmajor, unsigned int nminor, unsigned int nbands,
        std::unique_ptr<uint32_t[]> & qb, size_t & qb_size,
        std::unique_ptr<item[]> & items, size_t & nitems,
        unsigned int * band_items, int & has_split)
{
    std::vector<size_t> row_off(nmajor + 1);
    size_t pos = 0;
    for (unsigned int i = 0 ; i < nmajor ; i++) {
        if (pos >= qsize || pos + 1 + (size_t) q[pos] > qsize) {
            fprintf(stderr, "bwc cuda: matrix data too short\n");
            return 0;
        }
        row_off[i] = pos;
        pos += 1 + (size_t) q[pos];
    }
    if (pos != qsize) {
        fprintf(stderr, "bwc cuda: matrix data has %zu words, expected %zu\n",
                qsize, pos);
        return 0;
    }
    row_off[nmajor] = pos;

    uint32_t cut[MAX_BANDS + 1];
    for (unsigned int b = 0 ; b <= nbands ; b++)
        cut[b] = (uint32_t) ((uint64_t) nminor * b / nbands);

    unsigned int const nth = layout_threads(qsize, nmajor);
    std::vector<unsigned int> rsplit(nth + 1);
    rsplit[0] = 0;
    rsplit[nth] = nmajor;
    for (unsigned int t = 1 ; t < nth ; t++) {
        size_t const target = (qsize / nth) * t + (qsize % nth) * t / nth;
        rsplit[t] = (unsigned int) (std::lower_bound(row_off.begin(),
                    row_off.end(), target) - row_off.begin());
    }

    std::vector<band_chunk_stats> stats(nth);
    const size_t * const roff = row_off.data();

    auto run_count = [&](unsigned int t) {
        unsigned int const r0 = rsplit[t], r1 = rsplit[t + 1];
        if (r0 >= r1) return;
        switch (nbands) {
        case 2: count_chunk_banded<2>(q, roff, r0, r1, nminor, cut, 2, stats[t]); break;
        case 3: count_chunk_banded<3>(q, roff, r0, r1, nminor, cut, 3, stats[t]); break;
        case 4: count_chunk_banded<4>(q, roff, r0, r1, nminor, cut, 4, stats[t]); break;
        default: count_chunk_banded<0>(q, roff, r0, r1, nminor, cut, nbands, stats[t]); break;
        }
    };
    if (nth == 1) {
        run_count(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(nth - 1);
        for (unsigned int t = 1 ; t < nth ; t++)
            th.emplace_back(run_count, t);
        run_count(0);
        for (auto & x : th) x.join();
    }

    struct chunk_offsets {
        size_t qb[MAX_BANDS];
        size_t heavy[MAX_BANDS];
        size_t light[MAX_BANDS];
    };
    std::vector<chunk_offsets> offs(nth);

    size_t qb_total = 0;
    for (unsigned int b = 0 ; b < nbands ; b++) {
        for (unsigned int t = 0 ; t < nth ; t++) {
            offs[t].qb[b] = qb_total;
            qb_total += stats[t].ent[b];
        }
    }

    size_t item_total = 0;
    int split = 0;
    for (unsigned int b = 0 ; b < nbands ; b++) {
        band_items[b] = (unsigned int) item_total;
        for (unsigned int t = 0 ; t < nth ; t++) {
            offs[t].heavy[b] = item_total;
            item_total += stats[t].nheavy[b];
            if (stats[t].nheavy[b]) split = 1;
        }
        for (unsigned int t = 0 ; t < nth ; t++) {
            offs[t].light[b] = item_total;
            item_total += stats[t].nlight[b];
        }
    }
    band_items[nbands] = (unsigned int) item_total;
    has_split = split;
    qb_size = qb_total;
    nitems = item_total;

    /* default-initialized (not zeroed) so worker threads fault pages in parallel */
    qb.reset(qb_total ? new uint32_t[qb_total] : nullptr);
    items.reset(item_total ? new item[item_total] : nullptr);

    auto run_fill = [&](unsigned int t) {
        unsigned int const r0 = rsplit[t], r1 = rsplit[t + 1];
        if (r0 >= r1) return;
        switch (nbands) {
        case 2: fill_chunk_banded<2>(q, roff, r0, r1, nminor, cut, 2,
                    qb.get(), items.get(), offs[t].qb, offs[t].heavy, offs[t].light); break;
        case 3: fill_chunk_banded<3>(q, roff, r0, r1, nminor, cut, 3,
                    qb.get(), items.get(), offs[t].qb, offs[t].heavy, offs[t].light); break;
        case 4: fill_chunk_banded<4>(q, roff, r0, r1, nminor, cut, 4,
                    qb.get(), items.get(), offs[t].qb, offs[t].heavy, offs[t].light); break;
        default: fill_chunk_banded<0>(q, roff, r0, r1, nminor, cut, nbands,
                    qb.get(), items.get(), offs[t].qb, offs[t].heavy, offs[t].light); break;
        }
    };
    if (nth == 1) {
        run_fill(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(nth - 1);
        for (unsigned int t = 1 ; t < nth ; t++)
            th.emplace_back(run_fill, t);
        run_fill(0);
        for (auto & x : th) x.join();
    }
    return 1;
}

static double wct_seconds()
{
    return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* CADO_BWC_CUDA_LAYOUT_SUM=1 (with CADO_BWC_CUDA_VERBOSE): a checksum of
 * the indices and of the items of each layout, to compare two builds */
static uint64_t layout_sum(const void * p, size_t nwords32)
{
    const uint32_t * w = (const uint32_t *) p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t k = 0 ; k < nwords32 ; k++)
        h = (h ^ w[k]) * 0x100000001b3ull;
    return h;
}

static void free_layout(layout & L)
{
    cudaFree(L.q);
    cudaFree(L.items);
    L = layout();
}

/* the items (and bands) of a matrix_u32 block of nmajor rows, uploaded
 * to L. need_room: fail (0, L empty) rather than abort if the device
 * lacks the memory, keeping 256 MB free */
static int build_layout(int dev, const uint32_t * q, size_t qsize,
        unsigned int nmajor, unsigned int nminor, unsigned int words,
        layout & L, int need_room)
{
    if (nmajor & ITEM_ATOMIC) {
        fprintf(stderr, "bwc cuda: too many rows (%u)\n", nmajor);
        return 0;
    }
    unsigned int const nbands = choose_bands(dev, nminor, words);
    double const t0 = wct_seconds();
    std::vector<item> items_vec;
    std::unique_ptr<uint32_t[]> qb;
    std::unique_ptr<item[]> items_buf;
    const uint32_t * q_ptr = q;
    size_t q_len = qsize;
    const item * items_ptr = nullptr;
    size_t nitems = 0;
    unsigned int band_items[MAX_BANDS + 1] = { 0 };
    int has_split = 0;

    if (nbands == 1) {
        if (!make_items_unbanded(q, qsize, nmajor, items_vec, has_split))
            return 0;
        items_ptr = items_vec.data();
        nitems = items_vec.size();
        band_items[0] = 0;
        band_items[1] = (unsigned int) nitems;
    } else {
        if (!make_items_banded(q, qsize, nmajor, nminor, nbands,
                    qb, q_len, items_buf, nitems, band_items, has_split))
            return 0;
        q_ptr = qb.get();
        items_ptr = items_buf.get();
    }
    size_t const bytes = (q_len ? q_len : 1) * sizeof(uint32_t)
        + (nitems ? nitems : 1) * sizeof(item);
    double const t1 = wct_seconds();
    if (need_room) {
        size_t fr = 0, tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        if (fr < bytes + ((size_t) 256 << 20)) return 0;
    }
    L.nbands = nbands;
    L.has_split = has_split;
    for (unsigned int b = 0 ; b <= nbands ; b++)
        L.band_items[b] = band_items[b];
    CUDA_CHECK(cudaMalloc(&L.q, (q_len ? q_len : 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&L.items, (nitems ? nitems : 1) * sizeof(item)));
    L.nitems = (unsigned int) nitems;
    L.qsize = q_len;
    if (q_len)
        CUDA_CHECK(cudaMemcpy(L.q, q_ptr, q_len * sizeof(uint32_t),
                    cudaMemcpyHostToDevice));
    if (nitems)
        CUDA_CHECK(cudaMemcpy(L.items, items_ptr, nitems * sizeof(item),
                    cudaMemcpyHostToDevice));
    if (getenv("CADO_BWC_CUDA_VERBOSE")) {
        fprintf(stderr, "mm_impl=cuda: layout of %u rows, %u band(s), %zu"
                " items, %zu indices: items %.2f s, upload %.2f s\n",
                nmajor, nbands, nitems, q_len, t1 - t0,
                wct_seconds() - t1);
        if (getenv("CADO_BWC_CUDA_LAYOUT_SUM"))
            fprintf(stderr, "mm_impl=cuda: layout sums %016llx %016llx\n",
                    (unsigned long long) layout_sum(q_ptr, q_len),
                    (unsigned long long) layout_sum(items_ptr,
                        nitems * (sizeof(item) / sizeof(uint32_t))));
    }
    return 1;
}

/* the transposition on the device: entries per column, then each entry
 * at its column's next free place (an atomic counter per column: the
 * order of the rows within a column varies, the products do not) */
static __global__ void tr_count(const uint32_t * __restrict__ q,
        const item * __restrict__ items, unsigned int nitems,
        unsigned int * cnt)
{
    unsigned int const w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (w >= nitems) return;
    item const it = items[w];
    for (unsigned int k = lane ; k < it.len ; k += 32)
        atomicAdd(cnt + q[it.begin + k], 1u);
}

/* hdr: exclusive prefix sum of (cnt + 1): where column j's length goes */
static __global__ void tr_heads(const unsigned int * cnt,
        const unsigned long long * hdr, unsigned int n, uint32_t * qt,
        unsigned long long * pos)
{
    unsigned int const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    qt[hdr[j]] = cnt[j];
    pos[j] = hdr[j] + 1;
}

static __global__ void tr_fill(const uint32_t * __restrict__ q,
        const item * __restrict__ items, unsigned int nitems,
        unsigned long long * pos, uint32_t * qt)
{
    unsigned int const w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int const lane = threadIdx.x & 31;
    if (w >= nitems) return;
    item const it = items[w];
    uint32_t const r = it.row & ~ITEM_ATOMIC;
    for (unsigned int k = lane ; k < it.len ; k += 32)
        qt[atomicAdd(pos + q[it.begin + k], 1ull)] = r;
}

static __global__ void tr_plus_one(const unsigned int * cnt,
        unsigned long long * out, unsigned int n)
{
    unsigned int const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = (unsigned long long) cnt[j] + 1;
}

/* M->L[1] from M->L[0]: column j of the stored block becomes row j,
 * transposed on the device, then its items made on the host as for
 * L[0]. 1 if built. */
static int build_transpose(struct bwc_cuda_mat * M)
{
    layout const & A = M->L[0];
    unsigned int const n = M->nminor;
    cudaStream_t const s = M->stream;
    double const t0 = wct_seconds();
    size_t nent = 0;    /* A.q may hold the row lengths too (no bands) */
    {
        std::vector<item> items(A.nitems);
        CUDA_CHECK(cudaMemcpyAsync(items.data(), A.items,
                    A.nitems * sizeof(item), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (auto const & it : items) nent += it.len;
    }
    size_t const total = nent + n;
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes,
                (const unsigned long long *) nullptr,
                (unsigned long long *) nullptr, (int) n, s));
    /* room for the work arrays now, and for L[1] (about L[0]'s size)
     * once they are freed */
    size_t const work = total * sizeof(uint32_t) + (size_t) n * 20 + tmp_bytes;
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    if (fr < work + ((size_t) 256 << 20)
            || fr < total * sizeof(uint32_t) + (size_t) n * sizeof(item)
                    + A.nitems * sizeof(item) + ((size_t) 256 << 20))
        return 0;
    uint32_t * qt;
    unsigned int * cnt;
    unsigned long long * hdr, * pos;
    void * tmp;
    CUDA_CHECK(cudaMalloc(&qt, total * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&cnt, (size_t) n * sizeof(unsigned int) + 1));
    CUDA_CHECK(cudaMalloc(&hdr, (size_t) n * sizeof(unsigned long long) + 1));
    CUDA_CHECK(cudaMalloc(&pos, (size_t) n * sizeof(unsigned long long) + 1));
    CUDA_CHECK(cudaMalloc(&tmp, tmp_bytes + 1));
    CUDA_CHECK(cudaMemsetAsync(cnt, 0, (size_t) n * sizeof(unsigned int), s));
    unsigned int const bl = (unsigned int) (((size_t) A.nitems * 32 + 255) / 256);
    if (bl) tr_count<<<bl, 256, 0, s>>>(A.q, A.items, A.nitems, cnt);
    /* pos holds cnt + 1 for the scan, then the next free places */
    if (n) tr_plus_one<<<(n + 255) / 256, 256, 0, s>>>(cnt, pos, n);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(tmp, tmp_bytes,
                (const unsigned long long *) pos, hdr, (int) n, s));
    if (n) tr_heads<<<(n + 255) / 256, 256, 0, s>>>(cnt, hdr, n, qt, pos);
    if (bl) tr_fill<<<bl, 256, 0, s>>>(A.q, A.items, A.nitems, pos, qt);
    CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> h(total);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), qt, total * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(qt); cudaFree(cnt); cudaFree(hdr); cudaFree(pos); cudaFree(tmp);
    double const t1 = wct_seconds();
    int const ok = build_layout(M->dev, h.data(), h.size(), n, M->nmajor,
            M->words, M->L[1], 1);
    if (getenv("CADO_BWC_CUDA_VERBOSE"))
        fprintf(stderr, "mm_impl=cuda: transpose %.2f s on the GPU,"
                " items and upload %.2f s\n", t1 - t0, wct_seconds() - t1);
    return ok;
}

extern "C" struct bwc_cuda_mat * bwc_cuda_mat_create(const uint32_t * q,
        size_t qsize, unsigned int nmajor, unsigned int nminor,
        unsigned int words)
{
    if (nmajor & ITEM_ATOMIC) {
        fprintf(stderr, "bwc cuda: too many rows (%u)\n", nmajor);
        return nullptr;
    }
    int const dev = pick_device();
    CUDA_CHECK(cudaSetDevice(dev));
    /* bwc chose mm_impl=cuda: there is no CPU fallback from here */
    if (!cado_cuda_can_run("bwc cuda matmul")) {
        fprintf(stderr, "# bwc: mm_impl=cuda cannot run on this GPU; rebuild"
                " for it, or use another mm_impl\n");
        exit(EXIT_FAILURE);
    }
    auto * M = new bwc_cuda_mat();
    M->dev = dev;
    M->nmajor = nmajor;
    M->nminor = nminor;
    M->words = words;
    if (!build_layout(dev, q, qsize, nmajor, nminor, words, M->L[0], 0)) {
        delete M;
        return nullptr;
    }
    size_t const vmax = (size_t) (nmajor > nminor ? nmajor : nminor) * words;
    CUDA_CHECK(cudaMalloc(&M->vin, (vmax ? vmax : 1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&M->vout, (vmax ? vmax : 1) * sizeof(uint64_t)));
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
    free_layout(M->L[0]);
    free_layout(M->L[1]);
    cudaFree(M->vin);
    cudaFree(M->vout);
    delete M;
}

/* the gather of layout L (nout bytes of dst), queued on stream s */
static void launch_gather(layout const & L, size_t W, size_t nout,
        uint64_t * dst, const uint64_t * src, cudaStream_t s)
{
    unsigned int const threads = 256;
    /* split rows and bands accumulate; without bands, rows without
     * entries are items too, so the plain gather writes every element */
    if (L.has_split || L.nbands > 1 || !L.nitems)
        CUDA_CHECK(cudaMemsetAsync(dst, 0, nout, s));
    /* the bands one after the other, each XORing into dst (the first can
     * store: dst is cleared and the band's rows are distinct) */
    for (unsigned int b = 0 ; b < L.nbands ; b++) {
        unsigned int const i0 = L.band_items[b];
        unsigned int const ni = L.band_items[b + 1] - i0;
        if (!ni) continue;
        unsigned int const bl = (unsigned int)
            (((size_t) ni * 32 + threads - 1) / threads);
        item const * const it = L.items + i0;
        bool const acc = b > 0;
        switch (W) {
#define GK(w) (acc ? gather_kernel<w, true><<<bl, threads, 0, s>>>(L.q, it, ni, src, dst) \
               : gather_kernel<w, false><<<bl, threads, 0, s>>>(L.q, it, ni, src, dst))
        case 1: GK(1); break;
        case 2: GK(2); break;
        case 4: GK(4); break;
#undef GK
        default: gather_kernel_any<<<bl, threads, 0, s>>>(L.q,
                        it, ni, (unsigned int) W, acc, src, dst);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

/* the product on the device buffers, queued on M's stream */
static void launch_mul(struct bwc_cuda_mat * M, uint64_t * dst,
        const uint64_t * src, int gather)
{
    size_t const W = M->words;
    size_t const nout = (gather ? M->nmajor : M->nminor) * W * sizeof(uint64_t);
    cudaStream_t const s = M->stream;
    if (gather) {
        launch_gather(M->L[0], W, nout, dst, src, s);
        return;
    }
    if (!M->tr_state && ++M->nscatter >= TRANSPOSE_AFTER) {
        const char * e = getenv("CADO_BWC_CUDA_TRANSPOSE");
        M->tr_state = (e && *e == '0') ? -1 : build_transpose(M) ? 1 : -1;
        if (getenv("CADO_BWC_CUDA_VERBOSE"))
            fprintf(stderr, "mm_impl=cuda: GPU %d, transposed matrix %s\n",
                    M->dev, M->tr_state > 0 ? "built" : "not built");
    }
    if (M->tr_state > 0) {
        launch_gather(M->L[1], W, nout, dst, src, s);
        return;
    }
    /* the scatter accumulates */
    layout const & L = M->L[0];
    CUDA_CHECK(cudaMemsetAsync(dst, 0, nout, s));
    unsigned int const threads = 256;
    unsigned int const blocks = (unsigned int)
        (((size_t) L.nitems * 32 + threads - 1) / threads);
    if (!blocks) return;
    scatter_kernel<<<blocks, threads, 0, s>>>(L.q, L.items, L.nitems,
            M->words, src, dst);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void bwc_cuda_mat_mul(struct bwc_cuda_mat * M, void * dst,
        const void * src, int gather)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    bwc_cuda_sync(M);
    size_t const W = M->words;
    size_t const nin = (gather ? M->nminor : M->nmajor) * W * sizeof(uint64_t);
    size_t const nout = (gather ? M->nmajor : M->nminor) * W * sizeof(uint64_t);
    cudaStream_t const s = M->stream;

    CUDA_CHECK(cudaEventRecord(M->ev[0], s));
    CUDA_CHECK(cudaMemcpyAsync(M->vin, src, nin, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(M->ev[1], s));
    launch_mul(M, M->vout, M->vin, gather);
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

/* {{{ vectors on the device */
extern "C" void * bwc_cuda_alloc(struct bwc_cuda_mat * M, size_t bytes)
{
    void * p = nullptr;
    CUDA_CHECK(cudaSetDevice(M->dev));
    CUDA_CHECK(cudaMalloc(&p, bytes ? bytes : 1));
    return p;
}

extern "C" void bwc_cuda_free(struct bwc_cuda_mat * M, void * p)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    bwc_cuda_sync(M);
    cudaFree(p);
}

extern "C" void bwc_cuda_upload(struct bwc_cuda_mat * M, void * dev,
        const void * host, size_t bytes)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    /* pageable source: returns once the data is staged */
    CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice,
                M->stream));
}

extern "C" void bwc_cuda_download(struct bwc_cuda_mat * M, void * host,
        const void * dev, size_t bytes)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost,
                M->stream));
    bwc_cuda_sync(M);
}

extern "C" void bwc_cuda_zero(struct bwc_cuda_mat * M, void * dev,
        size_t bytes)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    CUDA_CHECK(cudaMemsetAsync(dev, 0, bytes, M->stream));
}

extern "C" void bwc_cuda_sync(struct bwc_cuda_mat * M)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    CUDA_CHECK(cudaStreamSynchronize(M->stream));
    if (M->pending) {
        float b;
        CUDA_CHECK(cudaEventElapsedTime(&b, M->ev[1], M->ev[2]));
        M->t_kernel += b * 1e-3;
        M->calls++;
        M->pending = 0;
    }
}

extern "C" void bwc_cuda_mul_dev(struct bwc_cuda_mat * M, void * dst,
        const void * src, int gather)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    /* one product timed at a time */
    if (M->pending) bwc_cuda_sync(M);
    CUDA_CHECK(cudaEventRecord(M->ev[1], M->stream));
    launch_mul(M, (uint64_t *) dst, (const uint64_t *) src, gather);
    CUDA_CHECK(cudaEventRecord(M->ev[2], M->stream));
    M->pending = 1;
}

extern "C" void bwc_cuda_copy(struct bwc_cuda_mat * M, void * dst,
        const void * src, size_t bytes)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    if (bytes)
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                    M->stream));
}

static __global__ void xor_slots_kernel(uint64_t * __restrict__ dst,
        const uint64_t * __restrict__ slots, unsigned int nslots,
        size_t nwords)
{
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x ;
            i < nwords ; i += (size_t) gridDim.x * blockDim.x) {
        uint64_t a = 0;
        for (unsigned int k = 0 ; k < nslots ; k++)
            a ^= slots[(size_t) k * nwords + i];
        dst[i] = a;
    }
}

extern "C" void bwc_cuda_xor_slots(struct bwc_cuda_mat * M, void * dst,
        const void * slots, unsigned int nslots, size_t nwords)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    if (!nwords) return;
    size_t const want = (nwords + 255) / 256;
    unsigned int const blocks = (unsigned int) (want < 4096 ? want : 4096);
    xor_slots_kernel<<<blocks, 256, 0, M->stream>>>((uint64_t *) dst,
            (const uint64_t *) slots, nslots, nwords);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void bwc_cuda_set_device(struct bwc_cuda_mat * M)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
}

extern "C" void * bwc_cuda_stream(struct bwc_cuda_mat * M)
{
    return (void *) M->stream;
}

static __global__ void xdot_kernel(uint64_t * __restrict__ dst,
        const uint32_t * __restrict__ pos, unsigned int m, unsigned int nx,
        unsigned int words, const uint64_t * __restrict__ v)
{
    unsigned int const t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m * words) return;
    unsigned int const j = t / words, u = t % words;
    uint64_t acc = 0;
    for (unsigned int k = 0 ; k < nx ; k++) {
        uint32_t const p = pos[j * nx + k];
        if (p != UINT32_MAX) acc ^= v[(size_t) p * words + u];
    }
    dst[t] ^= acc;
}

extern "C" void bwc_cuda_xdot(struct bwc_cuda_mat * M, void * dst,
        const uint32_t * pos, unsigned int m, unsigned int nx, const void * v)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    unsigned int const n = m * M->words;
    if (!n) return;
    xdot_kernel<<<(n + 255) / 256, 256, 0, M->stream>>>((uint64_t *) dst,
            pos, m, nx, M->words, (const uint64_t *) v);
    CUDA_CHECK(cudaGetLastError());
}

/* addmul_tiny with 4-bit tables in shared memory: table t (16K of them)
 * holds the 16 combinations of F's rows 4t..4t+3, L words each, so
 * that is 16K * 16 * L words (32 KB for K = L = 4). */
template<int K, int L>
static __global__ void __launch_bounds__(256)
addmul_tiny_kernel(uint64_t * __restrict__ w, const uint64_t * __restrict__ u,
        const uint64_t * __restrict__ F, size_t n)
{
    extern __shared__ uint64_t tab[];
    for (unsigned int e = threadIdx.x ; e < 16 * K * 16 * L ; e += blockDim.x) {
        unsigned int const l = e % L;
        unsigned int const x = (e / L) % 16;
        unsigned int const t = e / (16 * L);
        uint64_t a = 0;
        for (unsigned int b = 0 ; b < 4 ; b++)
            if (x >> b & 1) a ^= F[(size_t) (4 * t + b) * L + l];
        tab[e] = a;
    }
    __syncthreads();
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x ; j < n ;
            j += (size_t) gridDim.x * blockDim.x) {
        uint64_t acc[L];
#pragma unroll
        for (int l = 0 ; l < L ; l++) acc[l] = 0;
#pragma unroll
        for (int k = 0 ; k < K ; k++) {
            uint64_t a = u[j * K + k];
#pragma unroll
            for (int nib = 0 ; nib < 16 ; nib++, a >>= 4) {
                const uint64_t * e = tab + ((k * 16 + nib) * 16 + (a & 15)) * L;
#pragma unroll
                for (int l = 0 ; l < L ; l++) acc[l] ^= e[l];
            }
        }
#pragma unroll
        for (int l = 0 ; l < L ; l++) w[j * L + l] ^= acc[l];
    }
}

/* any K, L: bit by bit */
static __global__ void __launch_bounds__(256)
addmul_tiny_any(uint64_t * __restrict__ w, const uint64_t * __restrict__ u,
        const uint64_t * __restrict__ F, size_t n, unsigned int K,
        unsigned int L)
{
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x ; j < n ;
            j += (size_t) gridDim.x * blockDim.x) {
        for (unsigned int l = 0 ; l < L ; l++) {
            uint64_t acc = 0;
            for (unsigned int k = 0 ; k < K ; k++) {
                uint64_t const a = u[j * K + k];
                for (unsigned int b = 0 ; b < 64 ; b++)
                    if (a >> b & 1) acc ^= F[(size_t) (64 * k + b) * L + l];
            }
            w[j * L + l] ^= acc;
        }
    }
}

extern "C" void bwc_cuda_addmul_tiny(struct bwc_cuda_mat * M, void * w,
        const void * u, const void * F, size_t n, unsigned int K,
        unsigned int L)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    if (!n) return;
    int dev_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, M->dev));
    /* enough blocks to fill the GPU, each building its tables once */
    size_t const want = (n + 255) / 256;
    unsigned int const blocks = (unsigned int)
        (want < (size_t) dev_sms * 8 ? want : (size_t) dev_sms * 8);
    size_t const shm = (size_t) 16 * K * 16 * L * sizeof(uint64_t);
    auto * xw = (uint64_t *) w;
    auto const * xu = (const uint64_t *) u;
    auto const * xF = (const uint64_t *) F;
    cudaStream_t const s = M->stream;
#define AMT(k_, l_) else if (K == k_ && L == l_)                            \
        addmul_tiny_kernel<k_, l_><<<blocks, 256, shm, s>>>(xw, xu, xF, n)
    if (0) {}
    AMT(1,1); AMT(1,2); AMT(2,1); AMT(2,2);
    AMT(1,4); AMT(4,1); AMT(2,4); AMT(4,2); AMT(4,4);
    else addmul_tiny_any<<<blocks, 256, 0, s>>>(xw, xu, xF, n, K, L);
#undef AMT
    CUDA_CHECK(cudaGetLastError());
}
/* }}} */

/* several (u, F) pairs, one pass over w; tables for all of them in shared
 * memory */
struct amt_multi_args { const uint64_t * u[4]; const uint64_t * F[4]; };
template<int K, int L, int NU>
static __global__ void __launch_bounds__(256)
addmul_tiny_multi_kernel(uint64_t * __restrict__ w, amt_multi_args a, size_t n)
{
    extern __shared__ uint64_t tab[];
    constexpr unsigned int TS = 16 * K * 16 * L;
    for (unsigned int e = threadIdx.x ; e < NU * TS ; e += blockDim.x) {
        unsigned int const i = e / TS, ee = e % TS;
        unsigned int const l = ee % L;
        unsigned int const x = (ee / L) % 16;
        unsigned int const t = ee / (16 * L);
        uint64_t v = 0;
        for (unsigned int b = 0 ; b < 4 ; b++)
            if (x >> b & 1) v ^= a.F[i][(size_t) (4 * t + b) * L + l];
        tab[e] = v;
    }
    __syncthreads();
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x ; j < n ;
            j += (size_t) gridDim.x * blockDim.x) {
        uint64_t acc[L];
#pragma unroll
        for (int l = 0 ; l < L ; l++) acc[l] = 0;
#pragma unroll
        for (int i = 0 ; i < NU ; i++) {
#pragma unroll
            for (int k = 0 ; k < K ; k++) {
                uint64_t x = a.u[i][j * K + k];
#pragma unroll
                for (int nib = 0 ; nib < 16 ; nib++, x >>= 4) {
                    const uint64_t * e = tab + i * TS + ((k * 16 + nib) * 16 + (x & 15)) * L;
#pragma unroll
                    for (int l = 0 ; l < L ; l++) acc[l] ^= e[l];
                }
            }
        }
#pragma unroll
        for (int l = 0 ; l < L ; l++) w[j * L + l] ^= acc[l];
    }
}

extern "C" void bwc_cuda_addmul_tiny_multi(struct bwc_cuda_mat * M, void * w,
        const void * const * u, const void * const * F, unsigned int nu,
        size_t n, unsigned int K, unsigned int L)
{
    CUDA_CHECK(cudaSetDevice(M->dev));
    if (!n || !nu) return;
    amt_multi_args a;
    for (unsigned int i = 0 ; i < 4 ; i++) {
        a.u[i] = (const uint64_t *) (i < nu ? u[i] : nullptr);
        a.F[i] = (const uint64_t *) (i < nu ? F[i] : nullptr);
    }
    int dev_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, M->dev));
    size_t const want = (n + 255) / 256;
    unsigned int const blocks = (unsigned int)
        (want < (size_t) dev_sms * 8 ? want : (size_t) dev_sms * 8);
    size_t const shm = (size_t) nu * 16 * K * 16 * L * sizeof(uint64_t);
    cudaStream_t const s = M->stream;
    auto * xw = (uint64_t *) w;
#define AMM(k_, l_, nu_) else if (K == k_ && L == l_ && nu == nu_) {           \
        CUDA_CHECK(cudaFuncSetAttribute(addmul_tiny_multi_kernel<k_, l_, nu_>,  \
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));   \
        addmul_tiny_multi_kernel<k_, l_, nu_><<<blocks, 256, shm, s>>>(xw, a, n); }
    if (0) {}
    AMM(1,1,2) AMM(1,2,2) AMM(1,4,2) AMM(1,1,4) AMM(1,2,4) AMM(1,4,4)
    AMM(2,2,2) AMM(2,4,2)
    else {
        for (unsigned int i = 0 ; i < nu ; i++)
            bwc_cuda_addmul_tiny(M, w, u[i], F[i], n, K, L);
    }
#undef AMM
    CUDA_CHECK(cudaGetLastError());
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
