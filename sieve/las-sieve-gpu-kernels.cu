/* GPU siever, see las-sieve-gpu-kernels.h.
 *
 * Compile without FMA contraction (-fmad=false): the lognorms must be
 * computed with the same double operations as las-norms.cpp, which GCC
 * compiles without fused multiply-adds (no -mfma).
 *
 * Kernels, per side:
 *   lsg_norms   one warp per row: lognorm_smart::fill_rat_inner /
 *               fill_alg for that row (row 0: only (1,0) is not 255)
 *   lsg_large   one thread per bucket-sieved (entry, root): transform,
 *               reduce, walk the p-lattice over the whole region, adding
 *               logp to 16-bit sums
 *   lsg_small   one block per tile of the region, a warp per (entry,
 *               row): the small sieve entries into 16-bit sums in shared
 *               memory, then
 *               S = max(norm - ((large + small) mod 256), 0)
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include <cuda_runtime.h>

#include "las-sieve-gpu-kernels.h"
#include "las-gpu-lattice.cuh"

#define CK(x) do {                                                      \
    cudaError_t const e_ = (x);                                         \
    if (e_ != cudaSuccess) {                                            \
        fprintf(stderr, "las-sieve-gpu: %s failed: %s\n", #x,           \
                cudaGetErrorString(e_));                                \
        abort();                                                        \
    }                                                                   \
} while (0)

#define LOGNORM_GUARD_BITS 1
#define TILE_LOG 15     /* positions per small sieve tile */

/* {{{ lognorms: las-norms.cpp, line by line */
__device__ __forceinline__ uint8_t compute_y(double G, double offset, double modscale)
{
    double const v = G + 1.;
    /* lg2_raw: the top 32 bits of the double, as a number */
    double const raw = (double) ((unsigned long long) __double_as_longlong(v) >> 32);
    double const y = (raw - offset) * modscale;
    /* double -> unsigned char as x86 GCC does it: through int */
    return (uint8_t) (int) y;
}

/* The lognorm algorithm is sequential along a row. All 32 lanes of a
 * warp run it (same values, no divergence), and write each run of equal
 * values together. */
__device__ __forceinline__ void dmemset(uint8_t * S, uint8_t y, size_t n)
{
    unsigned const lane = threadIdx.x & 31;
    for (size_t k = lane; k < n; k += 32) S[k] = y;
}
__device__ __forceinline__ void dput(uint8_t * S, uint8_t y)
{
    if ((threadIdx.x & 31) == 0) *S = y;
}

/* fill_rat_inner for one row j */
__device__ void fill_rat_row(uint8_t * S, int i0, int i1, unsigned int j,
        double u0, double u1, double c, lsg_norm const & N)
{
    double const offset = N.offset, modscale = N.modscale;
    if (u1 == 0) {
        double const g = fabs(u0 * j + c);
        uint8_t const y = compute_y(g, offset, modscale);
        dmemset(S, y, i1 - i0);
        return;
    }
    double const u1_abs = fabs(u1);
    double const inv_u1_abs = 1 / u1_abs;

    int i = i0;
    double const t0 = u0 * j + c;
    double g = fabs(t0 + u1 * i0);
    uint8_t y;
    double const root = -t0 / u1;
    bool root_ahead = false;

    if (g * (double) (1ULL << 51) >= fabs(u0 * j) + fabs(c)) {
        y = compute_y(g, offset, modscale);
        root_ahead = root >= i0;
    } else {
        y = LOGNORM_GUARD_BITS;
    }

    if (root_ahead) {
        for (; i < i1; y--) {
            double ix = root - N.cexp2[y] * inv_u1_abs;
            ix += (ix >= 0);
            if (ix >= (double) i1)
                ix = i1;
            size_t const di = (size_t) ((int) ix - i);
            i = (int) ix;
            if (!di)
                break;
            dmemset(S, y, di);
            S += di;
        }
        if (i >= i1)
            return;
        g = t0 + u1 * i;
        for (; i < i1 && signbit(g) != signbit(u1); i++) {
            dput(S++, compute_y(fabs(g), offset, modscale));
            g += u1;
        }
        if (i >= i1)
            return;
        g = fabs(g);
        y = compute_y(g, offset, modscale);
    }

    for (; i < i1;) {
        dput(S++, y);
        i++;
        g += u1_abs;
        uint8_t const oy = y;
        y = compute_y(g, offset, modscale);
        if (y == oy)
            break;
    }
    if (i >= i1)
        return;

    for (; i < i1; y++) {
        double ix = root + N.cexp2[(unsigned int) y + 1] * inv_u1_abs;
        ix += (ix >= 0);
        if (ix >= (double) i) {
            if (ix >= i1)
                ix = i1;
            size_t const di = (size_t) ((int) ix - i);
            i = (int) ix;
            dmemset(S, y, di);
            S += di;
        }
    }
}

__global__ void lsg_norms(uint8_t * S, lsg_norm N, const double * G_end,
        const double * G_eq, int logI, uint32_t J)
{
    /* one warp per row */
    uint32_t const j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (j >= J) return;
    int const I = 1 << logI;
    int const i0 = -I / 2, i1 = I / 2;
    uint8_t * row = S + ((size_t) j << logI);
    if (j == 0) {
        dmemset(row, 255, I);
        __syncwarp();
        dput(row + 1 - i0, N.origin);
        return;
    }
    if (N.degree <= 1) {
        double const c = (N.u0 * 0.0 + N.u1 * 0.0) / 1;
        fill_rat_row(row, i0, i1, j, N.u0, N.u1, c, N);
        return;
    }
    /* fill_alg */
    double const dj = 0.0, di = 0.0;
    int Gi0 = i0;
    double const jr = j + dj;
    double mj1 = jr;
    for (int d = N.degree; --d > 1;)
        mj1 *= jr;
    for (uint32_t k = 0; k < N.nseg; k++) {
        double const r1 = G_end[k + 1];
        double const e0 = G_eq[2 * k], e1 = G_eq[2 * k + 1];
        double const x1 = jr * r1 - di;
        int Gi1 = (int) (x1 + (x1 >= 0));
        if (Gi0 >= i1) {
            break;
        } else if (Gi1 > Gi0) {
            Gi1 = min(Gi1, i1);
            fill_rat_row(row, Gi0, Gi1, j, e0 * mj1, e1 * mj1,
                    (e0 * dj + e1 * di) * mj1, N);
            row += Gi1 - Gi0;
            Gi0 = Gi1;
        }
    }
}
/* }}} */

/* {{{ large primes */
/* setup_lattice of las-gpu-lattice.cuh, but every lattice is walked
 * (the CPU's special cases enumerate the same points) */
__device__ bool setup_walk(lsg_lat const & E, lfg_qinfo const & Q, lfg_state & st)
{
    lfg_lat const & lat = E.L;
    for (int k = 0; k < Q.nqfac; k++)
        if (Q.qfac[k] == lat.p) return false;
    uint32_t const p = lat.q;
    uint32_t r;
    bool proj;
    if (E.transformed) {
        r = lat.r;
        proj = lat.proj;
    } else {
        int64_t aux1, aux2;
        if (!lat.proj) {
            aux1 = (int64_t) lat.r * Q.b1 - Q.a1;
            aux2 = Q.a0 - (int64_t) lat.r * Q.b0;
        } else {
            aux1 = Q.b1 - (int64_t) lat.r * Q.a1;
            aux2 = (int64_t) lat.r * Q.a0 - Q.b0;
        }
        uint32_t const u = mod_signed(aux1, p);
        uint32_t const v = mod_signed(aux2, p);
        uint32_t const iv = inv_mod(v, p);
        if (iv) {
            r = (uint32_t) (((uint64_t) u * iv) % p);
            proj = false;
        } else {
            uint32_t const iu = inv_mod(u, p);
            if (!iu) return false;
            r = (uint32_t) (((uint64_t) v * iu) % p);
            proj = true;
        }
    }
    uint32_t const I = 1u << Q.logI;
    pli_t L;
    if (!proj) {
        L.mi0 = p; L.j0 = 0; L.i1 = r; L.j1 = 1;
    } else {
        unsigned long t;
        unsigned long const g = xgcd_ul(&t, r, p);
        L.mi0 = (uint32_t) (p / g); L.j0 = 0; L.i1 = (uint32_t) t; L.j1 = (uint32_t) g;
    }
    reduce(L, I);
    int const logI = Q.logI;
    st.inc_warp = ((uint64_t) L.j0 << logI) + (int64_t) (-(int32_t) L.mi0);
    st.inc_step = (L.i1 >> logI) ? UINT64_MAX
                : ((uint64_t) L.j1 << logI) + (int64_t) L.i1;
    st.bound_step = L.mi0;
    st.bound_warp = (L.i1 >> logI) ? 0 : I - L.i1;
    st.x = (uint64_t) 1 << (logI - 1);
    {
        uint32_t const i = st.x & (I - 1);
        if (i >= st.bound_warp) st.x += st.inc_warp;
        if (i < st.bound_step) st.x += st.inc_step;
    }
    if (L.mi0 == 0 && L.j0 == 0) return false;
    return true;
}

__global__ void lsg_large(const lsg_lat * lats, uint32_t n, lfg_qinfo Q,
        uint32_t * SS)
{
    uint32_t const t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    lsg_lat const E = lats[t];
    lfg_state st;
    if (!setup_walk(E, Q, st)) return;
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const even_mask = ((uint64_t) 1 << Q.logI) | 1;
    uint64_t const end = (uint64_t) Q.J << Q.logI;
    uint32_t const add = E.logp;
    for (; st.x < end; step(st, maskI))
        if (st.x & even_mask)
            atomicAdd(&SS[st.x >> 1], add << (16 * (st.x & 1)));
}
/* }}} */

/* {{{ small primes, and the final values */
__global__ void lsg_small_tiles(const lsg_small * E, uint32_t n,
        uint32_t nwarp_entries, int logI,
        const uint32_t * SSl, const uint8_t * norms, uint8_t * S)
{
    extern __shared__ uint32_t sh[];     /* 2^TILE_LOG 16-bit sums */
    uint32_t const npos = 1u << TILE_LOG;
    uint64_t const base = (uint64_t) blockIdx.x << TILE_LOG;
    for (uint32_t k = threadIdx.x; k < npos / 2; k += blockDim.x) sh[k] = 0;
    __syncthreads();

    int const I = 1 << logI;
    /* rows of the tile, and the part of each row that the tile covers */
    uint32_t const j0 = (uint32_t) (base >> logI);
    uint32_t const nrows = logI >= TILE_LOG ? 1 : 1u << (TILE_LOG - logI);
    uint32_t const ilo = logI >= TILE_LOG ? (uint32_t) (base & (I - 1)) : 0;
    uint32_t const rowlen = logI >= TILE_LOG ? npos : (uint32_t) I;

    /* a warp per (entry, row), the lanes along the row */
    unsigned const lane = threadIdx.x & 31;
    uint32_t const warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    uint32_t const hI = (uint32_t) (I / 2);
    uint32_t const npairs = n * nrows;
    /* entries are sorted by q (host): the first nwarp_entries have many
     * hits per row and get a warp per (entry, row); the others a lane */
    uint32_t const nw = nwarp_entries * nrows;
    for (uint32_t pr = warp; pr < nw; pr += nwarps) {
        uint32_t const e = pr / nrows, dr = pr - e * nrows;
        lsg_small const s = E[e];
        uint32_t const q = s.q;
        uint32_t const j = j0 + dr;
        uint32_t jj = j;
        if (s.kind != 0) {
            if (j % s.g) continue;
            jj = j / s.g;
        }
        uint64_t const v = (uint64_t) s.r * jj + hI;
        uint32_t start = v >> 32 ? (uint32_t) (v % q) : (uint32_t) v % q;
        if (start < ilo) start += ((ilo - start + q - 1) / q) * q;
        uint32_t const iend = ilo + rowlen;
        uint32_t const add = (uint32_t) s.logp;
        for (uint32_t i = start + lane * q; i < iend; i += 32 * q) {
            uint32_t const x = dr * rowlen + (i - ilo);
            atomicAdd(&sh[x >> 1], add << (16 * (x & 1)));
        }
    }
    for (uint32_t pr = nw + threadIdx.x; pr < npairs; pr += blockDim.x) {
        uint32_t const e = pr / nrows, dr = pr - e * nrows;
        lsg_small const s = E[e];
        uint32_t const q = s.q;
        uint32_t const j = j0 + dr;
        uint32_t jj = j;
        if (s.kind != 0) {
            if (j % s.g) continue;
            jj = j / s.g;
        }
        uint64_t const v = (uint64_t) s.r * jj + hI;
        uint32_t start = v >> 32 ? (uint32_t) (v % q) : (uint32_t) v % q;
        if (start < ilo) start += ((ilo - start + q - 1) / q) * q;
        uint32_t const iend = ilo + rowlen;
        uint32_t const add = (uint32_t) s.logp;
        for (uint32_t i = start; i < iend; i += q) {
            uint32_t const x = dr * rowlen + (i - ilo);
            atomicAdd(&sh[x >> 1], add << (16 * (x & 1)));
        }
    }
    __syncthreads();
    for (uint32_t k = threadIdx.x; k < npos; k += blockDim.x) {
        uint64_t const x = base + k;
        uint32_t const sl = (SSl[x >> 1] >> (16 * (x & 1))) & 0xffff;
        uint32_t const ss = (sh[k >> 1] >> (16 * (k & 1))) & 0xffff;
        uint8_t const sum = (uint8_t) (sl + ss);
        uint8_t const nv = norms[x];
        S[x] = nv > sum ? nv - sum : 0;
    }
}
/* }}} */

/* {{{ survivors and resieving */
__device__ __forceinline__ bool coprime_ij(uint64_t x, int logI)
{
    long const i = (long) (x & ((1u << logI) - 1)) - (1L << (logI - 1));
    unsigned long const j = x >> logI;
    if (j == 0) return i == 1;
    unsigned long a = i < 0 ? -i : i, b = j;
    if (a == 0) return b == 1;
    /* binary gcd */
    int const k = __ffsll((long long) (a | b)) - 1;
    if (k) return false;
    a >>= __ffsll((long long) a) - 1;
    do {
        b >>= __ffsll((long long) b) - 1;
        if (a > b) { unsigned long const t = a; a = b; b = t; }
        b -= a;
    } while (b);
    return a == 1;
}

/* The bitmap of the survivors, and a summary of it: one bit per granule
 * of 2^glog positions, at most SUMMARY_WORDS words, which fits in shared
 * memory. */
#define SUMMARY_WORDS 4096
__global__ void lsg_survivors(const uint8_t * S0, const uint8_t * S1,
        uint64_t area, int logI, uint8_t b0, uint8_t b1,
        lsg_survivor * surv, uint32_t * nsurv, uint32_t cap, uint32_t * bitmap,
        uint32_t * summary, int glog)
{
    uint64_t const x = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= area) return;
    uint8_t const s0 = S0[x], s1 = S1[x];
    if (s0 > b0 || s1 > b1) return;
    if (!coprime_ij(x, logI)) return;
    uint32_t const k = atomicAdd(nsurv, 1u);
    if (k < cap) {
        lsg_survivor v;
        v.x = (uint32_t) x; v.S[0] = s0; v.S[1] = s1; v.pad = 0;
        surv[k] = v;
    }
    atomicOr(&bitmap[x >> 5], 1u << (x & 31));
    uint64_t const g = x >> glog;
    atomicOr(&summary[g >> 5], 1u << (g & 31));
}

__global__ void lsg_resieve_large(const lsg_lat * lats, uint32_t n, lfg_qinfo Q,
        const uint32_t * bitmap, const uint32_t * summary, int glog,
        uint32_t nsummary, uint32_t side, lsg_hit_large * hits,
        uint32_t * nhits, uint32_t cap)
{
    __shared__ uint32_t sum_sh[SUMMARY_WORDS];
    for (uint32_t k = threadIdx.x; k < nsummary; k += blockDim.x) sum_sh[k] = summary[k];
    __syncthreads();
    uint32_t const t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    lsg_lat const E = lats[t];
    lfg_state st;
    if (!setup_walk(E, Q, st)) return;
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const end = (uint64_t) Q.J << Q.logI;
    for (; st.x < end; step(st, maskI)) {
        uint64_t const g = st.x >> glog;
        if (!((sum_sh[g >> 5] >> (g & 31)) & 1)) continue;
        if (!((__ldg(bitmap + (st.x >> 5)) >> (st.x & 31)) & 1)) continue;
        uint32_t const k = atomicAdd(nhits, 1u);
        if (k < cap) {
            lsg_hit_large h;
            h.x = (uint32_t) st.x; h.slice = E.L.slice; h.hint = E.L.hint; h.side = side;
            hits[k] = h;
        }
    }
}

__global__ void lsg_resieve_small(const lsg_survivor * surv, uint32_t nsurv,
        const lsg_small * E, uint32_t n, int logI, uint32_t side,
        lsg_hit_small * hits, uint32_t * nhits, uint32_t cap)
{
    uint32_t const t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nsurv) return;
    uint32_t const x = surv[t].x;
    uint32_t const ir = x & ((1u << logI) - 1);   /* i + I/2 */
    uint32_t const j = x >> logI;
    uint32_t const hI = 1u << (logI - 1);
    for (uint32_t e = 0; e < n; e++) {
        lsg_small const s = E[e];
        if (!s.resieve) continue;
        bool hit;
        if (s.kind == 0) {
            hit = ir % s.q == (uint32_t) (((uint64_t) s.r * j + hI) % s.q);
        } else {
            hit = (j % s.g == 0) && ir % s.q == (uint32_t) (((uint64_t) s.r * (j / s.g) + hI) % s.q);
        }
        if (!hit) continue;
        uint32_t const k = atomicAdd(nhits, 1u);
        if (k < cap) {
            lsg_hit_small h;
            h.x = x; h.p = s.kind == 0 ? s.q : s.g; h.side = side;
            hits[k] = h;
        }
    }
}
/* }}} */

/* {{{ host */
struct lsg_ctx {
    int device = 0;
    cudaStream_t stream;
    uint8_t * d_norms[2] = { nullptr, nullptr }; size_t cap_norms[2] = { 0, 0 };
    uint32_t * d_SS[2] = { nullptr, nullptr }; size_t cap_SS[2] = { 0, 0 };
    double * d_Gs[2] = { nullptr, nullptr }; size_t cap_Gs[2] = { 0, 0 };
    uint8_t * d_S[2] = { nullptr, nullptr }; size_t cap_S[2] = { 0, 0 };
    lsg_lat * d_lats[2] = { nullptr, nullptr }; size_t cap_lats[2] = { 0, 0 };
    lsg_small * d_small[2] = { nullptr, nullptr }; size_t cap_small[2] = { 0, 0 };
    uint32_t * d_bitmap = nullptr; size_t cap_bitmap = 0;
    uint32_t * d_summary = nullptr;
    uint32_t * d_counts = nullptr;      /* survivors, large hits, small hits */
    uint32_t * h_counts = nullptr;
    lsg_survivor * d_surv = nullptr; size_t cap_surv = 0;
    lsg_hit_large * d_hl = nullptr; size_t cap_hl = 0;
    lsg_hit_small * d_hs = nullptr; size_t cap_hs = 0;
    lsg_survivor * h_surv = nullptr; size_t cap_h_surv = 0;
    lsg_hit_large * h_hl = nullptr; size_t cap_h_hl = 0;
    lsg_hit_small * h_hs = nullptr; size_t cap_h_hs = 0;
    double seconds = 0;
    unsigned long calls = 0;
};

template<typename T> static void grow(T *& p, size_t & cap, size_t n)
{
    if (n <= cap) return;
    cudaFree(p);
    cap = n + n / 8 + 16;
    CK(cudaMalloc(&p, cap * sizeof(T)));
}
template<typename T> static void grow_host(T *& p, size_t & cap, size_t n)
{
    if (n <= cap) return;
    cudaFreeHost(p);
    cap = n + n / 8 + 16;
    CK(cudaMallocHost(&p, cap * sizeof(T)));
}

struct lsg_table {
    lsg_lat * d = nullptr;
    size_t n = 0;
};

struct lsg_table * lsg_table_create(const struct lsg_lat * lats, size_t n)
{
    auto * t = new lsg_table;
    t->n = n;
    if (n) {
        CK(cudaMalloc(&t->d, n * sizeof(lsg_lat)));
        CK(cudaMemcpy(t->d, lats, n * sizeof(lsg_lat), cudaMemcpyHostToDevice));
    }
    return t;
}

void lsg_table_free(struct lsg_table * t)
{
    if (!t) return;
    cudaFree(t->d);
    delete t;
}

struct lsg_ctx * lsg_ctx_create(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return nullptr;
    auto * c = new lsg_ctx;
    const char * e = getenv("CADO_LAS_GPU_DEVICE");
    if (!e) e = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (!e) e = getenv("SLURM_LOCALID");
    c->device = (e ? atoi(e) : 0) % ndev;
    CK(cudaSetDevice(c->device));
    CK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
    CK(cudaMalloc(&c->d_counts, 4 * sizeof(uint32_t)));
    CK(cudaMalloc(&c->d_summary, SUMMARY_WORDS * sizeof(uint32_t)));
    CK(cudaMallocHost(&c->h_counts, 4 * sizeof(uint32_t)));
    size_t const sh = (size_t(1) << TILE_LOG) * 2;
    CK(cudaFuncSetAttribute(lsg_small_tiles,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh));
    return c;
}

void lsg_ctx_free(struct lsg_ctx * c)
{
    if (!c) return;
    cudaSetDevice(c->device);
    for (int k = 0; k < 2; k++) {
        cudaFree(c->d_norms[k]); cudaFree(c->d_SS[k]); cudaFree(c->d_S[k]);
        cudaFree(c->d_Gs[k]);
    }
    for (int k = 0; k < 2; k++) { cudaFree(c->d_lats[k]); cudaFree(c->d_small[k]); }
    cudaFree(c->d_bitmap); cudaFree(c->d_counts); cudaFree(c->d_summary);
    cudaFree(c->d_surv); cudaFree(c->d_hl); cudaFree(c->d_hs);
    cudaFreeHost(c->h_counts); cudaFreeHost(c->h_surv); cudaFreeHost(c->h_hl);
    cudaFreeHost(c->h_hs);
    cudaStreamDestroy(c->stream);
    delete c;
}

void lsg_sieve(struct lsg_ctx * c, const struct lsg_qinfo * Qi,
        const struct lsg_side * sides, int nsides, uint8_t ** S,
        const uint8_t * bound, struct lsg_out * out)
{
    CK(cudaSetDevice(c->device));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, c->stream));

    size_t const area = (size_t) Qi->J << Qi->logI;

    lfg_qinfo Q {};
    Q.a0 = Qi->a0; Q.b0 = Qi->b0; Q.a1 = Qi->a1; Q.b1 = Qi->b1;
    for (int k = 0; k < Qi->nqfac; k++) Q.qfac[k] = Qi->qfac[k];
    Q.nqfac = Qi->nqfac;
    Q.logI = Qi->logI;
    Q.J = Qi->J;

    /* both sides, one after the other in the stream, no wait in between:
     * each side has its own buffers */
    for (int side = 0; side < nsides; side++) {
        lsg_side const & sd = sides[side];
        grow(c->d_norms[side], c->cap_norms[side], area);
        grow(c->d_SS[side], c->cap_SS[side], area / 2);
        grow(c->d_S[side], c->cap_S[side], area);
        uint8_t * const norms = c->d_norms[side];
        uint32_t * const SS = c->d_SS[side];
        /* lognorms */
        size_t const ng = sd.norm.degree > 1 ? 3 * sd.norm.nseg + 1 : 1;
        grow(c->d_Gs[side], c->cap_Gs[side], ng);
        double * const G = c->d_Gs[side];
        if (sd.norm.degree > 1) {
            CK(cudaMemcpyAsync(G, sd.G_endpoints, (sd.norm.nseg + 1) * sizeof(double),
                        cudaMemcpyHostToDevice, c->stream));
            CK(cudaMemcpyAsync(G + sd.norm.nseg + 1, sd.G_equations,
                        2 * sd.norm.nseg * sizeof(double), cudaMemcpyHostToDevice, c->stream));
        }
        lsg_norms<<<(Qi->J + 3) / 4, 128, 0, c->stream>>>(norms, sd.norm,
                G, G + sd.norm.nseg + 1, Qi->logI, Qi->J);
        CK(cudaGetLastError());
        /* large primes: the table, then the ones of this q */
        CK(cudaMemsetAsync(SS, 0, area / 2 * sizeof(uint32_t), c->stream));
        if (sd.table && sd.table->n)
            lsg_large<<<(unsigned) ((sd.table->n + 127) / 128), 128, 0, c->stream>>>(
                    sd.table->d, (uint32_t) sd.table->n, Q, SS);
        grow(c->d_lats[side], c->cap_lats[side], sd.nlats + 1);
        if (sd.nlats) {
            CK(cudaMemcpyAsync(c->d_lats[side], sd.lats, sd.nlats * sizeof(lsg_lat),
                        cudaMemcpyHostToDevice, c->stream));
            lsg_large<<<(unsigned) ((sd.nlats + 127) / 128), 128, 0, c->stream>>>(
                    c->d_lats[side], (uint32_t) sd.nlats, Q, SS);
        }
        CK(cudaGetLastError());
        /* small primes and the final values */
        grow(c->d_small[side], c->cap_small[side], sd.nsmall + 1);
        if (sd.nsmall)
            CK(cudaMemcpyAsync(c->d_small[side], sd.small, sd.nsmall * sizeof(lsg_small),
                        cudaMemcpyHostToDevice, c->stream));
        unsigned const ntiles = (unsigned) (area >> TILE_LOG);
        /* entries with fewer than 64 hits per tile row go to lanes */
        uint32_t const rowlen = Qi->logI >= TILE_LOG ? (1u << TILE_LOG) : (1u << Qi->logI);
        uint32_t nwe = 0;
        while (nwe < sd.nsmall && sd.small[nwe].q * 64 <= rowlen) nwe++;
        lsg_small_tiles<<<ntiles, 512, (size_t(1) << TILE_LOG) * 2, c->stream>>>(
                c->d_small[side], (uint32_t) sd.nsmall, nwe, Qi->logI, SS, norms,
                c->d_S[side]);
        CK(cudaGetLastError());
        if (S && S[side])
            CK(cudaMemcpyAsync(S[side], getenv("CADO_LAS_GPU_SIEVE_NORMS") ?
                        norms : c->d_S[side], area, cudaMemcpyDeviceToHost,
                        c->stream));
    }
    CK(cudaStreamSynchronize(c->stream));

    if (out && nsides == 2) {
        /* survivors, then resieving, retried with more room if needed */
        size_t const nwords = (area + 31) / 32;
        grow(c->d_bitmap, c->cap_bitmap, nwords);
        CK(cudaMemsetAsync(c->d_bitmap, 0, nwords * sizeof(uint32_t), c->stream));
        /* granules: the smallest power of 2 such that the summary fits */
        int glog = 6;
        while ((area >> glog) > (size_t) SUMMARY_WORDS * 32) glog++;
        uint32_t const nsummary = (uint32_t) (((area >> glog) + 31) / 32);
        CK(cudaMemsetAsync(c->d_summary, 0, SUMMARY_WORDS * sizeof(uint32_t), c->stream));
        size_t cap = std::max<size_t>(c->cap_surv, 65536);
        for (;;) {
            grow(c->d_surv, c->cap_surv, cap);
            CK(cudaMemsetAsync(c->d_counts, 0, 4 * sizeof(uint32_t), c->stream));
            lsg_survivors<<<(unsigned) ((area + 255) / 256), 256, 0, c->stream>>>(
                    c->d_S[0], c->d_S[1], area, Qi->logI, bound[0], bound[1],
                    c->d_surv, c->d_counts, (uint32_t) c->cap_surv, c->d_bitmap,
                    c->d_summary, glog);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(c->h_counts, c->d_counts, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, c->stream));
            CK(cudaStreamSynchronize(c->stream));
            if (c->h_counts[0] <= c->cap_surv) break;
            cap = c->h_counts[0];
        }
        uint32_t const nsurv = c->h_counts[0];
        size_t capl = std::max<size_t>(c->cap_hl, 16 * (size_t) nsurv + 1024);
        size_t caps = std::max<size_t>(c->cap_hs, 16 * (size_t) nsurv + 1024);
        for (;;) {
            grow(c->d_hl, c->cap_hl, capl);
            grow(c->d_hs, c->cap_hs, caps);
            CK(cudaMemsetAsync(c->d_counts + 1, 0, 2 * sizeof(uint32_t), c->stream));
            for (int side = 0; side < 2; side++) {
                lsg_side const & sd = sides[side];
                if (sd.table && sd.table->n)
                    lsg_resieve_large<<<(unsigned) ((sd.table->n + 127) / 128), 128, 0, c->stream>>>(
                            sd.table->d, (uint32_t) sd.table->n, Q, c->d_bitmap,
                            c->d_summary, glog, nsummary, side,
                            c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl);
                if (sd.nlats)
                    lsg_resieve_large<<<(unsigned) ((sd.nlats + 127) / 128), 128, 0, c->stream>>>(
                            c->d_lats[side], (uint32_t) sd.nlats, Q, c->d_bitmap,
                            c->d_summary, glog, nsummary, side,
                            c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl);
                if (nsurv && sd.nsmall)
                    lsg_resieve_small<<<(nsurv + 127) / 128, 128, 0, c->stream>>>(
                            c->d_surv, nsurv, c->d_small[side], (uint32_t) sd.nsmall,
                            Qi->logI, side, c->d_hs, c->d_counts + 2, (uint32_t) c->cap_hs);
            }
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(c->h_counts, c->d_counts, 3 * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, c->stream));
            CK(cudaStreamSynchronize(c->stream));
            if (c->h_counts[1] <= c->cap_hl && c->h_counts[2] <= c->cap_hs) break;
            capl = std::max<size_t>(capl, c->h_counts[1]);
            caps = std::max<size_t>(caps, c->h_counts[2]);
        }
        uint32_t const nl = c->h_counts[1], ns = c->h_counts[2];
        grow_host(c->h_surv, c->cap_h_surv, nsurv + 1);
        grow_host(c->h_hl, c->cap_h_hl, nl + 1);
        grow_host(c->h_hs, c->cap_h_hs, ns + 1);
        if (nsurv) CK(cudaMemcpyAsync(c->h_surv, c->d_surv, nsurv * sizeof(lsg_survivor),
                    cudaMemcpyDeviceToHost, c->stream));
        if (nl) CK(cudaMemcpyAsync(c->h_hl, c->d_hl, nl * sizeof(lsg_hit_large),
                    cudaMemcpyDeviceToHost, c->stream));
        if (ns) CK(cudaMemcpyAsync(c->h_hs, c->d_hs, ns * sizeof(lsg_hit_small),
                    cudaMemcpyDeviceToHost, c->stream));
        CK(cudaStreamSynchronize(c->stream));
        out->surv = c->h_surv; out->nsurv = nsurv;
        out->large = c->h_hl; out->nlarge = nl;
        out->small = c->h_hs; out->nsmall = ns;
    }
    CK(cudaEventRecord(e1, c->stream));
    CK(cudaStreamSynchronize(c->stream));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    c->seconds += ms * 1e-3;
    c->calls++;
}

void lsg_ctx_stats(const struct lsg_ctx * c, double * seconds, unsigned long * calls)
{
    *seconds = c->seconds;
    *calls = c->calls;
}
/* }}} */

/* vim: set sw=4 fdm=marker: */
