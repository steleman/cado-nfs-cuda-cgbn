/* GPU siever, see las-sieve-gpu-kernels.h.
 *
 * Compile without FMA contraction (-fmad=false): the lognorms must be
 * computed with the same double operations as las-norms.cpp, which GCC
 * compiles without fused multiply-adds (no -mfma).
 *
 * Kernels, per side:
 *   lsg_norms   one thread per row: lognorm_smart::fill_rat_inner /
 *               fill_alg for that row (row 0: only (1,0) is not 255)
 *   lsg_large   one thread per bucket-sieved (entry, root): transform,
 *               reduce, walk the p-lattice over the whole region, adding
 *               logp to 16-bit sums
 *   lsg_small   one block per tile of the region: the small sieve entries
 *               into 16-bit sums in shared memory, then
 *               S = max(norm - ((large + small) mod 256), 0)
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__device__ __forceinline__ void dmemset(uint8_t * S, uint8_t y, size_t n)
{
    for (size_t k = 0; k < n; k++) S[k] = y;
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
            *S++ = compute_y(fabs(g), offset, modscale);
            g += u1;
        }
        if (i >= i1)
            return;
        g = fabs(g);
        y = compute_y(g, offset, modscale);
    }

    for (; i < i1;) {
        *S++ = y;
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
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= J) return;
    int const I = 1 << logI;
    int const i0 = -I / 2, i1 = I / 2;
    uint8_t * row = S + ((size_t) j << logI);
    if (j == 0) {
        dmemset(row, 255, I);
        row[1 - i0] = N.origin;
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
__global__ void lsg_small_tiles(const lsg_small * E, uint32_t n, int logI,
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

    for (uint32_t e = 0; e < n; e++) {
        lsg_small const s = E[e];
        uint32_t const q = s.q;
        uint32_t const nk = (rowlen + q - 1) / q + 1;
        uint32_t const total = nrows * nk;
        for (uint32_t f = threadIdx.x; f < total; f += blockDim.x) {
            uint32_t const dr = f / nk, k = f % nk;
            uint32_t const j = j0 + dr;
            uint64_t start;     /* i + I/2 of the first hit at or after ilo */
            if (s.kind == 0) {
                start = ((uint64_t) s.r * j + (uint32_t) (I / 2)) % q;
            } else {
                if (j % s.g) continue;
                start = ((uint64_t) s.r * (j / s.g) + (uint32_t) (I / 2)) % q;
            }
            /* first hit at or after ilo */
            if (start < ilo) start += (uint64_t) ((ilo - start + q - 1) / q) * q;
            uint64_t const i = start + (uint64_t) k * q;
            if (i >= ilo + rowlen) continue;
            uint32_t const x = dr * rowlen + (uint32_t) (i - ilo);
            atomicAdd(&sh[x >> 1], (uint32_t) s.logp << (16 * (x & 1)));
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

/* {{{ host */
struct lsg_ctx {
    int device = 0;
    cudaStream_t stream;
    uint8_t * d_norms = nullptr; size_t cap_norms = 0;
    uint32_t * d_SS = nullptr; size_t cap_SS = 0;
    uint8_t * d_S[2] = { nullptr, nullptr }; size_t cap_S[2] = { 0, 0 };
    lsg_lat * d_lats = nullptr; size_t cap_lats = 0;
    lsg_small * d_small = nullptr; size_t cap_small = 0;
    double * d_G = nullptr; size_t cap_G = 0;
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
    size_t const sh = (size_t(1) << TILE_LOG) * 2;
    CK(cudaFuncSetAttribute(lsg_small_tiles,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh));
    return c;
}

void lsg_ctx_free(struct lsg_ctx * c)
{
    if (!c) return;
    cudaSetDevice(c->device);
    cudaFree(c->d_norms); cudaFree(c->d_SS); cudaFree(c->d_S[0]); cudaFree(c->d_S[1]);
    cudaFree(c->d_lats); cudaFree(c->d_small); cudaFree(c->d_G);
    cudaStreamDestroy(c->stream);
    delete c;
}

void lsg_sieve(struct lsg_ctx * c, const struct lsg_qinfo * Qi,
        const struct lsg_side * sides, int nsides, uint8_t ** S)
{
    CK(cudaSetDevice(c->device));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, c->stream));

    size_t const area = (size_t) Qi->J << Qi->logI;
    grow(c->d_norms, c->cap_norms, area);
    grow(c->d_SS, c->cap_SS, area / 2);

    lfg_qinfo Q {};
    Q.a0 = Qi->a0; Q.b0 = Qi->b0; Q.a1 = Qi->a1; Q.b1 = Qi->b1;
    for (int k = 0; k < Qi->nqfac; k++) Q.qfac[k] = Qi->qfac[k];
    Q.nqfac = Qi->nqfac;
    Q.logI = Qi->logI;
    Q.J = Qi->J;

    for (int side = 0; side < nsides; side++) {
        lsg_side const & sd = sides[side];
        grow(c->d_S[side], c->cap_S[side], area);
        /* lognorms */
        size_t const ng = sd.norm.degree > 1 ? 3 * sd.norm.nseg + 1 : 1;
        grow(c->d_G, c->cap_G, ng);
        if (sd.norm.degree > 1) {
            CK(cudaMemcpyAsync(c->d_G, sd.G_endpoints, (sd.norm.nseg + 1) * sizeof(double),
                        cudaMemcpyHostToDevice, c->stream));
            CK(cudaMemcpyAsync(c->d_G + sd.norm.nseg + 1, sd.G_equations,
                        2 * sd.norm.nseg * sizeof(double), cudaMemcpyHostToDevice, c->stream));
        }
        lsg_norms<<<(Qi->J + 63) / 64, 64, 0, c->stream>>>(c->d_norms, sd.norm,
                c->d_G, c->d_G + sd.norm.nseg + 1, Qi->logI, Qi->J);
        CK(cudaGetLastError());
        /* large primes */
        CK(cudaMemsetAsync(c->d_SS, 0, area / 2 * sizeof(uint32_t), c->stream));
        grow(c->d_lats, c->cap_lats, sd.nlats);
        if (sd.nlats) {
            CK(cudaMemcpyAsync(c->d_lats, sd.lats, sd.nlats * sizeof(lsg_lat),
                        cudaMemcpyHostToDevice, c->stream));
            lsg_large<<<(unsigned) ((sd.nlats + 127) / 128), 128, 0, c->stream>>>(
                    c->d_lats, (uint32_t) sd.nlats, Q, c->d_SS);
            CK(cudaGetLastError());
        }
        /* small primes and the final values */
        grow(c->d_small, c->cap_small, sd.nsmall + 1);
        if (sd.nsmall)
            CK(cudaMemcpyAsync(c->d_small, sd.small, sd.nsmall * sizeof(lsg_small),
                        cudaMemcpyHostToDevice, c->stream));
        unsigned const ntiles = (unsigned) (area >> TILE_LOG);
        lsg_small_tiles<<<ntiles, 512, (size_t(1) << TILE_LOG) * 2, c->stream>>>(
                c->d_small, (uint32_t) sd.nsmall, Qi->logI, c->d_SS, c->d_norms,
                c->d_S[side]);
        CK(cudaGetLastError());
        if (S && S[side])
            CK(cudaMemcpyAsync(S[side], getenv("CADO_LAS_GPU_SIEVE_NORMS") ?
                        c->d_norms : c->d_S[side], area, cudaMemcpyDeviceToHost,
                        c->stream));
        /* the inputs are host memory that the caller may reuse */
        CK(cudaStreamSynchronize(c->stream));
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
