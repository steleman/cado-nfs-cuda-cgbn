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
#include <cmath>
#include <cub/cub.cuh>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>
#include "cado_cuda_check.cuh"
#include "gpu_claim.h"

#include "las-sieve-gpu-kernels.h"
#include "las-sieve-gpu-cofilter.h"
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
#define TILE_LOG 14     /* positions per small sieve tile (32 KB of
                           shared sums: 3 blocks an SM; 2^15 allowed 1) */
/* positions sieved at a time. The arrays of a slab (norms, sums and S of
 * both sides, 16 bytes a position) of the dozen subjobs sharing a GPU
 * compete for its L2 cache (64 MB on an RTX PRO 4500): 2^22 positions,
 * 64 MB per subjob, against 2^25 before. 16 subjobs: 4% faster at I=12
 * (one slab -> 2), 2.1x at I=14, 2.0x at I=15; 2^21 and 2^23 slower. */
#define SLAB_LOG 21     /* for a 64 MB L2 and the c120's factor base;
                           see slab_log() */
#define SLAB_LOG_MIN 17         /* whole rows (logI <= 16), whole tiles */
#define SLAB_LOG_MAX 26
static_assert(SLAB_LOG_MIN > 16 && SLAB_LOG_MIN >= TILE_LOG, "slabs of whole rows, whole tiles");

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

/* Warp-cooperative lognorm writer: lane 0 executes the exact sequential
 * FP64 row algorithm (avoiding 32x FP64 pipe pressure) and records each
 * fill of >= 64 bytes into a small per-warp shared-memory command list;
 * all 32 lanes then write those runs as coalesced 512-byte/warp uint4
 * stripes. Stores stay strictly within [pos, pos + n) so segments of
 * lsg_norms_alg never overwrite each other, and there is no local buf[]. */
#define NORM_WARPS 4
#define NORM_CMDS 64
struct warp_writer {
    uint8_t * base;     /* the row, 16-byte aligned */
    uint32_t pos;       /* next position in the row */
    uint64_t * cmds;    /* per-warp shared command buffer (NORM_CMDS entries) */
    uint32_t ncmd;
    __device__ __forceinline__ void put(uint8_t y)
    {
        base[pos++] = y;
    }
    __device__ __forceinline__ void fill(uint8_t y, size_t n)
    {
        if (!n) return;
        if (n >= 64 && ncmd < NORM_CMDS) {
            cmds[ncmd++] = ((uint64_t) y << 48) | ((uint64_t) pos << 24) | (uint64_t) n;
            pos += (uint32_t) n;
            return;
        }
        uint32_t p = pos;
        uint32_t const end = p + (uint32_t) n;
        for ( ; p < end && (p & 15u) ; p++) base[p] = y;
        uint32_t const r = 0x01010101u * y;
        for ( ; p + 16u <= end ; p += 16u)
            *(uint4 *) (base + p) = make_uint4(r, r, r, r);
        for ( ; p < end ; p++) base[p] = y;
        pos = end;
    }
};

__device__ __forceinline__ void warp_flush_fills(uint8_t * base, const uint64_t * cmds,
        uint32_t ncmd, uint32_t lane)
{
    ncmd = __shfl_sync(0xffffffffu, ncmd, 0);
    for (uint32_t c = 0; c < ncmd; c++) {
        uint64_t const cmd = cmds[c];
        uint8_t const y = (uint8_t) (cmd >> 48);
        uint32_t const pos = (uint32_t) ((cmd >> 24) & 0xffffffu);
        uint32_t const end = pos + (uint32_t) (cmd & 0xffffffu);
        uint32_t const p_lo = (pos + 15u) & ~15u;
        uint32_t const p_hi = end & ~15u;
        if (lane < p_lo - pos) base[pos + lane] = y;
        uint32_t const r = 0x01010101u * y;
        uint4 const v4 = make_uint4(r, r, r, r);
        for (uint32_t p = p_lo + lane * 16u; p < p_hi; p += 512u)
            *(uint4 *) (base + p) = v4;
        if (lane < end - p_hi) base[p_hi + lane] = y;
    }
}

/* fill_rat_inner for one row j, positions i0 .. i1 (the writer is at i0) */
template<typename W_t>
__device__ void fill_rat_row(W_t & W, int i0, int i1, unsigned int j,
        double u0, double u1, double c, lsg_norm const & N)
{
    double const offset = N.offset, modscale = N.modscale;
    if (u1 == 0) {
        double const g = fabs(u0 * j + c);
        uint8_t const y = compute_y(g, offset, modscale);
        W.fill(y, i1 - i0);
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
            W.fill(y, di);
        }
        if (i >= i1)
            return;
        g = t0 + u1 * i;
        for (; i < i1 && signbit(g) != signbit(u1); i++) {
            W.put(compute_y(fabs(g), offset, modscale));
            g += u1;
        }
        if (i >= i1)
            return;
        g = fabs(g);
        y = compute_y(g, offset, modscale);
    }

    for (; i < i1;) {
        W.put(y);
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
            W.fill(y, di);
        }
    }
}

__global__ void lsg_norms(uint8_t * S, lsg_norm N, const double * G_end,
        const double * G_eq, int logI, uint32_t j_lo, uint32_t nrows)
{
    /* one warp per row; lane 0 runs FP64 fill_rat_row, all 32 lanes coalesce stores */
    __shared__ uint64_t sh_cmds[NORM_WARPS][NORM_CMDS];
    uint32_t const lane = threadIdx.x & 31u;
    uint32_t const lwarp = threadIdx.x >> 5;
    uint32_t const drow = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (drow >= nrows) return;
    uint8_t * const row = S + ((size_t) drow << logI);
    uint32_t ncmd = 0;
    if (lane == 0) {
        uint32_t const j = j_lo + drow;
        int const I = 1 << logI;
        int const i0 = -I / 2, i1 = I / 2;
        warp_writer W { row, 0, sh_cmds[lwarp], 0 };
        if (j == 0) {
            W.fill(255, 1 - i0);
            W.put(N.origin);
            W.fill(255, I - (1 - i0) - 1);
        } else if (N.degree <= 1) {
            double const c = (N.u0 * 0.0 + N.u1 * 0.0) / 1;
            fill_rat_row(W, i0, i1, j, N.u0, N.u1, c, N);
        } else {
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
                    fill_rat_row(W, Gi0, Gi1, j, e0 * mj1, e1 * mj1,
                            (e0 * dj + e1 * di) * mj1, N);
                    Gi0 = Gi1;
                }
            }
        }
        ncmd = W.ncmd;
    }
    warp_flush_fills(row, sh_cmds[lwarp], ncmd, lane);
}
/* Stack-free 1-thread-per-segment writer for lsg_norms_alg (no buf[4] local
 * array spills, writes strictly within [pos, pos + n) so neighboring segments
 * never overwrite each other). */
struct direct_writer {
    uint8_t * base;
    uint32_t pos;
    __device__ __forceinline__ void put(uint8_t y)
    {
        base[pos++] = y;
    }
    __device__ __forceinline__ void fill(uint8_t y, size_t n)
    {
        uint32_t p = pos;
        uint32_t const end = p + (uint32_t) n;
        for ( ; p < end && (p & 15u) ; p++) base[p] = y;
        uint32_t const r = 0x01010101u * y;
        for ( ; p + 16u <= end ; p += 16u)
            *(uint4 *) (base + p) = make_uint4(r, r, r, r);
        for ( ; p < end ; p++) base[p] = y;
        pos = end;
    }
};

/* The algebraic side (degree > 1): one thread per (segment, row), keeping
 * warp-slot footprint low for concurrent subjobs while avoiding local stack. */
__global__ void lsg_norms_alg(uint8_t * S, lsg_norm N, const double * G_end,
        const double * G_eq, int logI, uint32_t j_lo, uint32_t nrows)
{
    uint64_t const t = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t const k = (uint32_t) (t / nrows), drow = (uint32_t) (t % nrows);
    if (k >= N.nseg) return;
    uint32_t const j = j_lo + drow;
    int const I = 1 << logI;
    int const i0 = -I / 2, i1 = I / 2;
    uint8_t * const row = S + ((size_t) drow << logI);
    if (j == 0) {
        if (k) return;
        direct_writer W { row, 0 };
        W.fill(255, 1 - i0);
        W.put(N.origin);
        W.fill(255, I - (1 - i0) - 1);
        return;
    }
    double const dj = 0.0, di = 0.0;
    double const jr = j + dj;
    double mj1 = jr;
    for (int d = N.degree; --d > 1;)
        mj1 *= jr;
    int Gi0 = i0;
    for (uint32_t k2 = 0; k2 < k; k2++) {
        double const x1 = jr * G_end[k2 + 1] - di;
        int const Gi1 = (int) (x1 + (x1 >= 0));
        if (Gi0 >= i1) return;
        if (Gi1 > Gi0) Gi0 = min(Gi1, i1);
    }
    if (Gi0 >= i1) return;
    double const r1 = G_end[k + 1];
    double const e0 = G_eq[2 * k], e1 = G_eq[2 * k + 1];
    double const x1 = jr * r1 - di;
    int Gi1 = (int) (x1 + (x1 >= 0));
    if (Gi1 <= Gi0) return;
    Gi1 = min(Gi1, i1);
    direct_writer W { row, (uint32_t) (Gi0 - i0) };
    fill_rat_row(W, Gi0, Gi1, j, e0 * mj1, e1 * mj1,
            (e0 * dj + e1 * di) * mj1, N);
}
/* }}} */

/* {{{ large primes */
/* setup_lattice of las-gpu-lattice.cuh, but every lattice is walked
 * (the CPU's special cases enumerate the same points) */
__device__ __forceinline__ bool setup_walk(lsg_lat const & E, lfg_qinfo const & Q, lfg_state & st,
        pli_t & Lout)
{
    lfg_lat const & lat = E.L;
    uint64_t const lp = lat.p;
    int const nq = Q.nqfac;
    if (nq > 0 && Q.qfac[0] == lp) return false;
    if (nq > 1) {
        if (Q.qfac[1] == lp) return false;
        if (nq > 2 && Q.qfac[2] == lp) return false;
        if (nq > 3 && Q.qfac[3] == lp) return false;
        if (nq > 4 && Q.qfac[4] == lp) return false;
        if (nq > 5 && Q.qfac[5] == lp) return false;
        if (nq > 6 && Q.qfac[6] == lp) return false;
        if (nq > 7 && Q.qfac[7] == lp) return false;
    }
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
        uint32_t t;
        uint32_t const g = xgcd_u32(&t, r, p);
        L.mi0 = p / g; L.j0 = 0; L.i1 = t; L.j1 = g;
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
    Lout = L;
    if (L.mi0 == 0 && L.j0 == 0) return false;
    return true;
}

/* The walk of each p-lattice over the slab [lo, hi) of the region. Its
 * state is split: the steps (lsg_cst, fixed for the special-q, written
 * once by setup_walk in the first slab) and the position x (32 bits, see
 * pos32). Only x changes from slab to slab; a lattice with no point in a
 * slab (its x is past hi) costs reading x alone, 4 bytes. The host passes
 * the same array as x_cur and x_next: the positions are updated in place,
 * and written only when they change (a slab is not redone: lsg_sieve
 * starts the special-q again after an overflow). The kernels still allow
 * two arrays (then every position is copied). lo is even. */
/* The steps are kept as the reduced basis, in 16 bytes (one aligned load,
 * half a 32-byte sector; they were the 64-bit increments, 24 bytes across
 * two sectors), and load_walk derives the increments as setup_walk did.
 * i1: bits 0..23 i1, or 0xffffff when i1 >= I (no such step: i1 < I <=
 * 2^16 otherwise); bits 24..31 logp (lsg_large then need not read the
 * lattice). */
struct __align__(16) lsg_cst {
    uint32_t mi0, j0, j1, i1;
};

__device__ __forceinline__ lsg_cst make_cst(pli_t const & L, int logI, uint32_t logp)
{
    lsg_cst C;
    C.mi0 = L.mi0; C.j0 = L.j0; C.j1 = L.j1;
    C.i1 = ((L.i1 >> logI) ? 0xffffffu : L.i1) | (logp << 24);
    return C;
}

__device__ __forceinline__ uint32_t cst_logp(lsg_cst const & C) { return C.i1 >> 24; }

/* positions are stored in 32 bits: below the area (at most 2^31) exactly,
 * past it (the walk is over for this q) as at least 2^31; at c160 the
 * positions were the largest part of the walk kernels' DRAM traffic */
__device__ __forceinline__ uint32_t pos32(uint64_t x)
{
    return x > UINT32_MAX ? UINT32_MAX : (uint32_t) x;
}

__device__ __forceinline__ void load_walk(lfg_state & st, uint64_t x, lsg_cst const & C,
        int logI)
{
    st.x = x;
    st.inc_warp = ((uint64_t) C.j0 << logI) + (int64_t) (-(int32_t) C.mi0);
    uint32_t const i1 = C.i1 & 0xffffffu;
    if (i1 == 0xffffffu) {
        st.inc_step = UINT64_MAX;
        st.bound_warp = 0;
    } else {
        st.inc_step = ((uint64_t) C.j1 << logI) + (int64_t) i1;
        st.bound_warp = (1u << logI) - i1;
    }
    st.bound_step = C.mi0;
}

/* first: compute the walk (cst, and x: the start); else x from x_cur.
 * x_next (no resieving pass after this one): where the slab ends. */
__global__ void lsg_large(const lsg_lat * lats, uint32_t n, lfg_qinfo Q,
        bool first, uint32_t * x_cur, lsg_cst * cst, uint32_t * x_next,
        uint64_t lo, uint64_t hi, uint32_t * SS)
{
    uint32_t const t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    lfg_state st;
    uint32_t add;
    if (first) {
        lsg_lat const E = lats[t];
        pli_t L {};
        if (!setup_walk(E, Q, st, L)) st.x = UINT64_MAX;
        cst[t] = make_cst(L, Q.logI, E.logp);
        x_cur[t] = pos32(st.x);
        add = E.logp;
    } else {
        uint64_t const x = x_cur[t];
        if (x >= hi) {
            if (x_next && x_next != x_cur) x_next[t] = x;
            return;
        }
        lsg_cst const C = cst[t];
        load_walk(st, x, C, Q.logI);
        add = cst_logp(C);
    }
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const even_mask = ((uint64_t) 1 << Q.logI) | 1;
    for (; st.x < hi; step(st, maskI))
        if (st.x & even_mask) {
            uint64_t const y = st.x - lo;
            atomicAdd(&SS[y >> 1], add << (16 * (y & 1)));
        }
    if (x_next) x_next[t] = pos32(st.x);
}
/* }}} */

/* {{{ small primes, and the final values */

/* compact entry for lsg_small_tiles (16 bytes, one uint4 load):
 * mg = floor(2^32 / q) for division-free 32-bit Barrett modulo;
 * g_lp packs g (0 for affine kind==0) in bits 0..23 and logp in bits 24..31 */
struct __align__(16) lsg_tile_entry {
    uint32_t q, r, mg, g_lp;
};

/* The logp of the entries P (q a power of 2, <= 256) that hit positions
 * i..i+3 of row j, one byte each: i == r j + I/2 (mod q), with j / g for
 * the projective ones (kind 1) on the rows j == 0 (mod g); bytewise sums,
 * modulo 256 */
__device__ __forceinline__ uint32_t pattern_word(const lsg_small * P, uint32_t n,
        uint32_t j, uint32_t i, uint32_t hI)
{
    uint32_t sum = 0;
    for (uint32_t e = 0; e < n; e++) {
        lsg_small const s = P[e];
        uint32_t const q = s.q;
        uint32_t jj = j;
        if (s.kind != 0) {
            uint32_t const g = s.g;
            if (!(g & (g - 1u))) {
                if (j & (g - 1u)) continue;
                jj = j >> (__ffs(g) - 1);
            } else {
                if (j % g) continue;
                jj = j / g;
            }
        }
        uint64_t const v = (uint64_t) s.r * jj + hI;
        for (uint32_t o = (uint32_t) (v - i) & (q - 1); o < 4; o += q)
            sum = __vadd4(sum, (uint32_t) s.logp << (8 * o));
    }
    return sum;
}

__device__ __forceinline__ uint32_t fast_mod_q(uint64_t v, uint32_t q, uint32_t mg)
{
    if (!(v >> 32)) {
        if (q == 1u) return 0u;
        uint32_t const v32 = (uint32_t) v;
        uint32_t rem = v32 - __umulhi(v32, mg) * q;
        if (rem >= q) rem -= q;
        return rem;
    }
    return (uint32_t) (v % q);
}

/* threads of lsg_small_tiles, and the groups of 4 positions per thread */
#define SMALL_THREADS 512
#define SMALL_GROUPS ((1u << TILE_LOG) / (4 * SMALL_THREADS))
template<bool ONE_ROW>
__global__ void __launch_bounds__(SMALL_THREADS, 3) lsg_small_tiles(
        const lsg_tile_entry * E, uint32_t n, uint32_t nwarp_entries,
        const lsg_small * P, uint32_t npat, uint32_t nodd,
        int logI, uint64_t lo,
        const uint32_t * SSl, const uint8_t * norms, uint8_t * S,
        const uint32_t * bk, uint32_t bkcap, const uint32_t * bkcnt)
{
    extern __shared__ uint32_t sh[];     /* 2^TILE_LOG 16-bit sums */
    uint32_t const npos = 1u << TILE_LOG;
    uint64_t const rel = (uint64_t) blockIdx.x << TILE_LOG;
    uint64_t const base = lo + rel;
    for (uint32_t k = threadIdx.x; k < npos / 2; k += blockDim.x) sh[k] = 0;
    __syncthreads();

    int const I = 1 << logI;
    uint32_t const j0 = (uint32_t) (base >> logI);
    uint32_t const nrows = ONE_ROW ? 1u : (logI >= TILE_LOG ? 1u : 1u << (TILE_LOG - logI));
    uint32_t const ilo = ONE_ROW ? 0u : (logI >= TILE_LOG ? (uint32_t) (base & (I - 1)) : 0u);
    uint32_t const rowlen = ONE_ROW ? npos : (logI >= TILE_LOG ? npos : (uint32_t) I);

    bool const pat = npat != 0;
    /* the bucket of the tile (lsg_bucket_fill), vectorized uint4 loads */
    if (bk) {
        uint32_t const nb = min(bkcnt[blockIdx.x], bkcap);
        uint32_t const * const b = bk + (size_t) blockIdx.x * bkcap;
        uint32_t const nb4 = nb >> 2;
        const uint4 * const b4 = (const uint4 *) b;
        for (uint32_t k = threadIdx.x; k < nb4; k += blockDim.x) {
            uint4 const v4 = __ldg(b4 + k);
            uint32_t const vs[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (int u = 0; u < 4; u++) {
                uint32_t const x = vs[u] >> 8;
                atomicAdd(&sh[x >> 1], (vs[u] & 0xffu) << (16 * (x & 1)));
            }
        }
        uint32_t const ktail = (nb4 << 2) + threadIdx.x;
        if (ktail < nb) {
            uint32_t const v = b[ktail];
            uint32_t const x = v >> 8;
            atomicAdd(&sh[x >> 1], (v & 0xffu) << (16 * (x & 1)));
        }
    }
    unsigned const lane = threadIdx.x & 31;
    uint32_t const warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    uint32_t const hI = (uint32_t) (I / 2);
    uint32_t const npairs = ONE_ROW ? n : n * nrows;
    uint32_t const nw = ONE_ROW ? nwarp_entries : nwarp_entries * nrows;
    for (uint32_t pr = warp; pr < nw; pr += nwarps) {
        uint32_t const e = ONE_ROW ? pr : pr / nrows;
        uint32_t const dr = ONE_ROW ? 0u : pr - e * nrows;
        uint4 const ew = __ldg((const uint4 *) (E + e));
        uint32_t const q = ew.x, r = ew.y, mg = ew.z, g_lp = ew.w;
        uint32_t const j = j0 + dr;
        uint32_t jj = j;
        uint32_t const g = g_lp & 0xffffffu;
        if (g) {
            if (j % g) continue;
            jj = j / g;
        }
        uint32_t start = fast_mod_q((uint64_t) r * jj + hI, q, mg);
        if constexpr (!ONE_ROW) {
            if (start < ilo) start += ((ilo - start + q - 1) / q) * q;
        }
        uint32_t const iend = ONE_ROW ? npos : ilo + rowlen;
        uint32_t const add = g_lp >> 24;
        for (uint32_t i = start + lane * q; i < iend; i += 32 * q) {
            if (j == 0 && i == hI) continue;
            uint32_t const x = ONE_ROW ? i : dr * rowlen + (i - ilo);
            atomicAdd(&sh[x >> 1], add << (16 * (x & 1)));
        }
    }
    for (uint32_t pr = nw + threadIdx.x; pr < npairs; pr += blockDim.x) {
        uint32_t const e = ONE_ROW ? pr : pr / nrows;
        uint32_t const dr = ONE_ROW ? 0u : pr - e * nrows;
        uint4 const ew = __ldg((const uint4 *) (E + e));
        uint32_t const q = ew.x, r = ew.y, mg = ew.z, g_lp = ew.w;
        uint32_t const j = j0 + dr;
        uint32_t jj = j;
        uint32_t const g = g_lp & 0xffffffu;
        if (g) {
            if (j % g) continue;
            jj = j / g;
        }
        uint32_t start = fast_mod_q((uint64_t) r * jj + hI, q, mg);
        if constexpr (!ONE_ROW) {
            if (start < ilo) start += ((ilo - start + q - 1) / q) * q;
        }
        uint32_t const iend = ONE_ROW ? npos : ilo + rowlen;
        uint32_t const add = g_lp >> 24;
        for (uint32_t i = start; i < iend; i += q) {
            if (j == 0 && i == hI) continue;
            uint32_t const x = ONE_ROW ? i : dr * rowlen + (i - ilo);
            atomicAdd(&sh[x >> 1], add << (16 * (x & 1)));
        }
    }
    uint32_t w[SMALL_GROUPS];
#pragma unroll
    for (uint32_t m = 0; m < SMALL_GROUPS; m++) w[m] = 0;
    uint32_t const logrow = logI >= TILE_LOG ? TILE_LOG : logI;
    for (uint32_t e = 0; e < nodd; e++) {
        lsg_small const s = P[npat + e];
        uint32_t const q = s.q;
        uint32_t const mg = 0xffffffffu / q + 1;
#define MODQ(n) ((n) - q * __umulhi((n), mg))
        uint32_t const hq = MODQ(hI), rq = MODQ(s.r);
        uint32_t const d = MODQ(SMALL_THREADS * 4);
        if constexpr (ONE_ROW) {
            uint32_t jj = j0;
            if (s.kind != 0) {
                if (j0 % s.g) continue;
                jj = j0 / s.g;
            }
            uint32_t o = MODQ(rq * MODQ(jj) + hq) + q - MODQ(4 * threadIdx.x);
            if (o >= q) o -= q;
#pragma unroll
            for (uint32_t m = 0; m < SMALL_GROUPS; m++) {
                if (o < 4) w[m] = __vadd4(w[m], (uint32_t) s.logp << (8 * o));
                if (o + q < 4) w[m] = __vadd4(w[m], (uint32_t) s.logp << (8 * (o + q)));
                o = o >= d ? o - d : o + q - d;
            }
        } else {
            uint32_t prow = UINT32_MAX, o = 0;
            bool skip = false;
#pragma unroll
            for (uint32_t m = 0; m < SMALL_GROUPS; m++) {
                uint32_t const k = 4 * (threadIdx.x + SMALL_THREADS * m);
                uint32_t const dr = k >> logrow;
                if (dr != prow) {
                    prow = dr;
                    uint32_t const j = j0 + dr;
                    uint32_t jj = j;
                    skip = false;
                    if (s.kind != 0) {
                        skip = j % s.g;
                        jj = j / s.g;
                    }
                    o = MODQ(rq * MODQ(jj) + hq) + q - MODQ(ilo + (k & (rowlen - 1)));
                    if (o >= q) o -= q;
                } else {
                    o = o >= d ? o - d : o + q - d;
                }
                if (skip) continue;
                if (o < 4) w[m] = __vadd4(w[m], (uint32_t) s.logp << (8 * o));
                if (o + q < 4) w[m] = __vadd4(w[m], (uint32_t) s.logp << (8 * (o + q)));
            }
        }
#undef MODQ
    }
    __syncthreads();
    uint32_t prow = UINT32_MAX, psum = 0;
    if constexpr (ONE_ROW) {
        if (pat) psum = pattern_word(P, npat, j0, 4 * threadIdx.x, hI);
    }
#pragma unroll
    for (uint32_t m = 0; m < SMALL_GROUPS; m++) {
        uint32_t const k = 4 * (threadIdx.x + SMALL_THREADS * m);
        uint64_t const x = rel + k;
        if constexpr (!ONE_ROW) {
            if (pat) {
                uint32_t const dr = k >> logrow;
                if (dr != prow) {
                    prow = dr;
                    psum = pattern_word(P, npat, j0 + dr, ilo + (k & (rowlen - 1)), hI);
                }
            }
        }
        uint2 const a = *(const uint2 *) (SSl + (x >> 1));
        uint2 const b = *(const uint2 *) (sh + (k >> 1));
        uint32_t sum = __byte_perm(__vadd2(a.x, b.x), __vadd2(a.y, b.y), 0x6420);
        sum = __vadd4(__vadd4(sum, psum), w[m]);
        uint32_t const nv = *(const uint32_t *) (norms + x);
        *(uint32_t *) (S + x) = __vsubus4(nv, sum);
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
/* a position whose values are within the bounds */
__device__ __forceinline__ void lsg_survivor_at(uint64_t y, uint8_t s0, uint8_t s1,
        uint64_t lo, int logI, lsg_survivor * surv, uint32_t * nsurv,
        uint32_t cap, uint32_t * bitmap, uint32_t * summary, int glog,
        const uint32_t * accept)
{
    if (accept) {
        uint32_t const k = (uint32_t) s0 * 256 + s1;
        if (!((__ldg(accept + (k >> 5)) >> (k & 31)) & 1)) return;
    }
    uint64_t const x = lo + y;
    if (!coprime_ij(x, logI)) return;
    uint32_t const k = atomicAdd(nsurv, 1u);
    if (k < cap) {
        lsg_survivor v;
        v.x = (uint32_t) x; v.S[0] = s0; v.S[1] = s1; v.pad = 0;
        surv[k] = v;
    }
    atomicOr(&bitmap[y >> 5], 1u << (y & 31));
    uint64_t const g = y >> glog;
    atomicOr(&summary[g >> 5], 1u << (g & 31));
}

/* A thread per 16 positions (npos is a multiple of 16), read 16 bytes at
 * a time and compared 4 at a time: one thread per position, reading two
 * bytes each, made this kernel the largest by threads times time (41% at
 * c140) for about a thousand survivors a slab. y is relative to the
 * slab, x absolute; the bitmaps are per slab. */
__global__ void lsg_survivors(const uint8_t * S0, const uint8_t * S1,
        uint64_t lo, uint64_t npos, int logI, uint8_t b0, uint8_t b1,
        lsg_survivor * surv, uint32_t * nsurv, uint32_t cap, uint32_t * bitmap,
        uint32_t * summary, int glog, const uint32_t * accept)
{
    uint64_t const c = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t const y0 = c * 16;
    if (y0 >= npos) return;
    uint4 const a = *(const uint4 *) (S0 + y0);
    uint4 const b = *(const uint4 *) (S1 + y0);
    uint32_t const B0 = 0x01010101u * b0, B1 = 0x01010101u * b1;
    uint32_t const m[4] = {
        __vcmpleu4(a.x, B0) & __vcmpleu4(b.x, B1),
        __vcmpleu4(a.y, B0) & __vcmpleu4(b.y, B1),
        __vcmpleu4(a.z, B0) & __vcmpleu4(b.z, B1),
        __vcmpleu4(a.w, B0) & __vcmpleu4(b.w, B1) };
    if (!(m[0] | m[1] | m[2] | m[3])) return;
    uint32_t const wa[4] = { a.x, a.y, a.z, a.w }, wb[4] = { b.x, b.y, b.z, b.w };
    for (int w = 0; w < 4; w++)
        for (int k = 0; k < 4; k++)
            if ((m[w] >> (8 * k)) & 0xff)
                lsg_survivor_at(y0 + 4 * w + k, (uint8_t) (wa[w] >> (8 * k)),
                        (uint8_t) (wb[w] >> (8 * k)), lo, logI, surv, nsurv, cap,
                        bitmap, summary, glog, accept);
}

/* from x_cur to x_next (the same array: in place) */
__global__ void lsg_resieve_large(const lsg_lat * lats, uint32_t n, lfg_qinfo Q,
        const uint32_t * x_cur, const lsg_cst * cst, uint32_t * x_next,
        uint64_t lo, uint64_t hi,
        const uint32_t * bitmap, const uint32_t * summary, int glog,
        uint32_t nsummary, uint32_t side, lsg_hit_large * hits,
        uint32_t * nhits, uint32_t cap)
{
    extern __shared__ uint32_t sum_sh[];
    for (uint32_t k = threadIdx.x; k < nsummary; k += blockDim.x) sum_sh[k] = summary[k];
    __syncthreads();
    uint32_t const maskI = (1u << Q.logI) - 1;
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
            t += gridDim.x * blockDim.x) {
    uint64_t const x = x_cur[t];
    if (x >= hi) {
        if (x_next != x_cur) x_next[t] = x;
        continue;
    }
    lfg_state st;
    load_walk(st, x, cst[t], Q.logI);
    for (; st.x < hi; step(st, maskI)) {
        uint64_t const y = st.x - lo;
        uint64_t const g = y >> glog;
        if (!((sum_sh[g >> 5] >> (g & 31)) & 1)) continue;
        if (!((__ldg(bitmap + (y >> 5)) >> (y & 31)) & 1)) continue;
        uint32_t const k = atomicAdd(nhits, 1u);
        if (k < cap) {
            lfg_lat const L = lats[t].L;
            lsg_hit_large h;
            h.x = (uint32_t) st.x; h.slice = L.slice; h.hint = L.hint; h.side = side;
            h.p = L.p;
            hits[k] = h;
        }
    }
    x_next[t] = pos32(st.x);
    }
}

/* lsg_resieve_large on the slab [lo, hi), then lsg_large on the next one
 * [hi, hi2) (its sums SS2, cleared). Uses dynamic shared memory sized to
 * nsummary words (8 KB at slab=2^22 instead of 16 KB static). */
__global__ void lsg_resieve_sieve(const lsg_lat * lats, uint32_t n, lfg_qinfo Q,
        const uint32_t * x_cur, const lsg_cst * cst, uint32_t * x_next,
        uint64_t lo, uint64_t hi, uint64_t hi2,
        const uint32_t * bitmap, const uint32_t * summary, int glog,
        uint32_t nsummary, uint32_t side, lsg_hit_large * hits,
        uint32_t * nhits, uint32_t cap, uint32_t * SS2)
{
    extern __shared__ uint32_t sum_sh[];
    for (uint32_t k = threadIdx.x; k < nsummary; k += blockDim.x) sum_sh[k] = summary[k];
    __syncthreads();
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const even_mask = ((uint64_t) 1 << Q.logI) | 1;
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
            t += gridDim.x * blockDim.x) {
        uint64_t const x = x_cur[t];
        if (x >= hi2) {
            if (x_next != x_cur) x_next[t] = (uint32_t) x;
            continue;
        }
        lsg_cst const C = cst[t];
        lfg_state st;
        load_walk(st, x, C, Q.logI);
        for (; st.x < hi; step(st, maskI)) {
            uint64_t const y = st.x - lo;
            uint64_t const g = y >> glog;
            if (!((sum_sh[g >> 5] >> (g & 31)) & 1)) continue;
            if (!((__ldg(bitmap + (y >> 5)) >> (y & 31)) & 1)) continue;
            uint32_t const k = atomicAdd(nhits, 1u);
            if (k < cap) {
                lfg_lat const L = lats[t].L;
                lsg_hit_large h;
                h.x = (uint32_t) st.x; h.slice = L.slice; h.hint = L.hint; h.side = side;
                h.p = L.p;
                hits[k] = h;
            }
        }
        if (st.x != x || x_next != x_cur) x_next[t] = pos32(st.x);
        uint32_t const add = cst_logp(C);
        for (; st.x < hi2; step(st, maskI))
            if (st.x & even_mask) {
                uint64_t const y = st.x - hi;
                atomicAdd(&SS2[y >> 1], add << (16 * (y & 1)));
            }
    }
}

/* {{{ bucket sieving of the largest primes
 *
 * The walks above visit every lattice in every slab: with lim 2^30 at I=16
 * (54 million lattices a side, 256 slabs) reading the positions alone is
 * ~55 GB a side and special-q, most of it for lattices with no point in
 * the slab, and the GPU's lead over the CPU fell from 5.4x (lim 2^26) to
 * 3.6x. The lattices of q >= 2^bucket_log are walked instead once per
 * superslab (a few slabs), and each point (not both coordinates even) is
 * appended to the bucket of its tile (2^TILE_LOG positions): position in
 * the tile << 8 | logp in bk, the lattice in bkl (lsg_small_tiles reads
 * bk only). lsg_small_tiles adds a tile's bucket in
 * shared memory (those points never touch the global sums), and
 * lsg_bucket_resieve scans a slab's buckets for the survivors. A bucket
 * holds bkcap updates; more (bkcnt past it, ovf) restarts the special-q
 * with larger buckets. */
/* A block walks its lattices (blockDim at a time) through windows of
 * FILL_WT tiles, staging their points per tile in shared memory (a shared
 * atomic each) and flushing each tile's points at the end of the window
 * with one global atomic and contiguous writes: with a global atomic per
 * point (its result needed for the address) and two scattered 4-byte
 * writes, the fill of all the bucket-sieved primes took 9.2 s of kernel
 * time at c160, more than the walk with atomic sums it replaced. Windows
 * where no lattice of the block has a point are skipped (but with the
 * lattices of q >= the window, about every window has a point of one of
 * the block's lattices: those go through lsg_bucket_fill_direct; with
 * all in this kernel the c160 took 22 s). A tile's staging that is full
 * sends the point directly. */
#define FILL_WT 32
#define FILL_S 128
__global__ void __launch_bounds__(256) lsg_bucket_fill(const lsg_lat * lats, uint32_t t0, uint32_t t1,
        lfg_qinfo Q, bool first, bool last, uint32_t * X, lsg_cst * cst,
        uint64_t ulo, uint64_t uhi, uint32_t * bk, uint32_t * bkl, uint32_t bkcap,
        uint32_t * bkcnt, uint32_t * ovf)
{
    __shared__ uint32_t s_val[FILL_WT][FILL_S];
    __shared__ uint32_t s_lat[FILL_WT][FILL_S];
    __shared__ uint32_t s_cnt[FILL_WT];
    __shared__ unsigned long long s_min;
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const even_mask = ((uint64_t) 1 << Q.logI) | 1;
    uint64_t const W = (uint64_t) FILL_WT << TILE_LOG;
    for (uint32_t k = threadIdx.x; k < FILL_WT; k += blockDim.x) s_cnt[k] = 0;
    auto const direct = [&](uint32_t tile, uint32_t v, uint32_t t) {
        uint32_t const k = atomicAdd(&bkcnt[tile], 1u);
        if (k < bkcap) {
            size_t const o = (size_t) tile * bkcap + k;
            bk[o] = v; bkl[o] = t;
        } else atomicMax(ovf, k + 1);
    };
    for (uint64_t g0 = t0 + (uint64_t) blockIdx.x * blockDim.x; g0 < t1;
            g0 += (uint64_t) gridDim.x * blockDim.x) {
        uint32_t const t = (uint32_t) (g0 + threadIdx.x);
        lfg_state st;
        st.x = UINT64_MAX;
        uint32_t add = 0;
        if (t < t1) {
            if (first) {
                lsg_lat const E = lats[t];
                pli_t L {};
                if (!setup_walk(E, Q, st, L)) st.x = UINT64_MAX;
                if (!last) cst[t] = make_cst(L, Q.logI, E.logp);
                add = E.logp;
            } else {
                uint64_t const x = X[t];
                if (x < uhi) {
                    lsg_cst const C = cst[t];
                    load_walk(st, x, C, Q.logI);
                    add = cst_logp(C);
                }
            }
        }
        for (;;) {
            /* the window of the block's first point */
            if (threadIdx.x == 0) s_min = UINT64_MAX;
            __syncthreads();
            if (st.x < uhi) atomicMin(&s_min, (unsigned long long) st.x);
            __syncthreads();
            uint64_t const m = s_min;
            if (m >= uhi) break;
            uint64_t const wlo = ulo + ((m - ulo) / W) * W;
            uint64_t const whi = min(uhi, wlo + W);
            for (; st.x < whi; step(st, maskI))
                if (st.x & even_mask) {
                    uint32_t const y = (uint32_t) (st.x - ulo);
                    uint32_t const v = ((y & ((1u << TILE_LOG) - 1)) << 8) | add;
                    uint32_t const tl = (uint32_t) ((st.x - wlo) >> TILE_LOG);
                    uint32_t const k = atomicAdd(&s_cnt[tl], 1u);
                    if (k < FILL_S) { s_val[tl][k] = v; s_lat[tl][k] = t; }
                    else direct(y >> TILE_LOG, v, t);
                }
            __syncthreads();
            /* a warp per tile of the window */
            uint32_t const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
            uint32_t const tile0 = (uint32_t) ((wlo - ulo) >> TILE_LOG);
            for (uint32_t tl = warp; tl < FILL_WT; tl += blockDim.x >> 5) {
                uint32_t const n = min(s_cnt[tl], (uint32_t) FILL_S);
                if (!n) continue;
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&bkcnt[tile0 + tl], n);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (lane == 0 && base + n > bkcap) atomicMax(ovf, base + n);
                size_t const o = (size_t) (tile0 + tl) * bkcap;
                for (uint32_t k = lane; k < n; k += 32)
                    if (base + k < bkcap) {
                        bk[o + base + k] = s_val[tl][k];
                        bkl[o + base + k] = s_lat[tl][k];
                    }
            }
            __syncthreads();
            for (uint32_t k = threadIdx.x; k < FILL_WT; k += blockDim.x) s_cnt[k] = 0;
            __syncthreads();
        }
        if (!last && t < t1 && (first || st.x != UINT64_MAX)) X[t] = pos32(st.x);
    }
}

/* the lattices of q >= the fill window (FILL_WT tiles): a few points a
 * window, each sent directly (a global atomic, two writes).
 * When last is true (the final or only superslab), cst and X are never
 * read again and their writes are skipped. */
__global__ void lsg_bucket_fill_direct(const lsg_lat * lats, uint32_t t0, uint32_t t1,
        lfg_qinfo Q, bool first, bool last, uint32_t * X, lsg_cst * cst,
        uint64_t ulo, uint64_t uhi, uint32_t * bk, uint32_t * bkl, uint32_t bkcap,
        uint32_t * bkcnt, uint32_t * ovf)
{
    uint32_t const t = t0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= t1) return;
    lfg_state st;
    uint32_t add;
    if (first) {
        lsg_lat const E = lats[t];
        pli_t L {};
        if (!setup_walk(E, Q, st, L)) st.x = UINT64_MAX;
        if (!last) cst[t] = make_cst(L, Q.logI, E.logp);
        add = E.logp;
        if (st.x >= uhi) {
            if (!last) X[t] = pos32(st.x);
            return;
        }
    } else {
        uint64_t const x = X[t];
        if (x >= uhi) return;
        lsg_cst const C = cst[t];
        load_walk(st, x, C, Q.logI);
        add = cst_logp(C);
    }
    uint32_t const maskI = (1u << Q.logI) - 1;
    uint64_t const even_mask = ((uint64_t) 1 << Q.logI) | 1;
    for (; st.x < uhi; step(st, maskI))
        if (st.x & even_mask) {
            uint32_t const y = (uint32_t) (st.x - ulo);
            uint32_t const tile = y >> TILE_LOG;
            uint32_t const k = atomicAdd(&bkcnt[tile], 1u);
            if (k < bkcap) {
                size_t const o = (size_t) tile * bkcap + k;
                bk[o] = ((y & ((1u << TILE_LOG) - 1)) << 8) | add;
                bkl[o] = t;
            } else
                atomicMax(ovf, k + 1);
        }
    if (!last) X[t] = pos32(st.x);
}

/* One block per tile of the slab: reads only this tile's summary slice
 * (at most 8 words = 32 bytes), skips empty tiles immediately, and scans
 * only the actual bkcnt[tile] entries with uint4 loads (zero u/bkcap
 * divisions and zero empty padding slots scanned). */
__global__ void lsg_bucket_resieve(const lsg_lat * lats, const uint32_t * bk,
        const uint32_t * bkl, uint32_t bkcap, const uint32_t * bkcnt, uint32_t ntiles, uint64_t lo,
        const uint32_t * bitmap, const uint32_t * summary, int glog,
        uint32_t side, lsg_hit_large * hits,
        uint32_t * nhits, uint32_t cap)
{
    uint32_t const tile = blockIdx.x;
    if (tile >= ntiles) return;
    uint32_t const nw_tile = 1u << (TILE_LOG - glog - 5);
    uint32_t const w0 = tile * nw_tile;
    __shared__ uint32_t tsum[8];
    __shared__ uint32_t any_surv;
    if (threadIdx.x == 0) any_surv = 0;
    __syncthreads();
    if (threadIdx.x < nw_tile) {
        uint32_t const w = summary[w0 + threadIdx.x];
        tsum[threadIdx.x] = w;
        if (w) atomicOr(&any_surv, 1u);
    }
    __syncthreads();
    if (!any_surv) return;

    uint32_t const nb = min(bkcnt[tile], bkcap);
    size_t const base = (size_t) tile * bkcap;
    const uint32_t * const b = bk + base;
    const uint32_t * const bl = bkl + base;
    uint32_t const tile_y = tile << TILE_LOG;
    auto const check_one = [&](uint32_t v, uint32_t idx) {
        uint32_t const local_y = v >> 8;
        uint32_t const lg = local_y >> glog;
        if (!((tsum[lg >> 5] >> (lg & 31)) & 1u)) return;
        uint32_t const y = tile_y | local_y;
        if (!((__ldg(bitmap + (y >> 5)) >> (y & 31)) & 1u)) return;
        uint32_t const kk = atomicAdd(nhits, 1u);
        if (kk < cap) {
            lfg_lat const L = lats[bl[idx]].L;
            lsg_hit_large h;
            h.x = (uint32_t) (lo + y); h.slice = L.slice; h.hint = L.hint; h.side = side;
            h.p = L.p;
            hits[kk] = h;
        }
    };
    uint32_t const nb4 = nb >> 2;
    const uint4 * const b4 = (const uint4 *) b;
    for (uint32_t k4 = threadIdx.x; k4 < nb4; k4 += blockDim.x) {
        uint4 const v4 = __ldg(b4 + k4);
        uint32_t const k0 = k4 << 2;
        check_one(v4.x, k0);
        check_one(v4.y, k0 + 1u);
        check_one(v4.z, k0 + 2u);
        check_one(v4.w, k0 + 3u);
    }
    uint32_t const kt = (nb4 << 2) + threadIdx.x;
    if (kt < nb) check_one(b[kt], kt);
}
/* }}} */

/* the primes of the hits, keyed by position and side, for the cofactor
 * filter: (x << 33) | (side << 32) | p */
__global__ void lsg_hit_keys(const lsg_hit_large * hl, uint32_t nl,
        const lsg_hit_small * hs, uint32_t ns, uint64_t * keys)
{
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nl) {
        lsg_hit_large const h = hl[k];
        keys[k] = ((uint64_t) h.x << 33) | ((uint64_t) h.side << 32) | h.p;
    } else if (k < nl + ns) {
        lsg_hit_small const h = hs[k - nl];
        keys[k] = ((uint64_t) h.x << 33) | ((uint64_t) h.side << 32) | h.p;
    }
}

/* after the cofactor filter: the kept survivors, sorted by position, and
 * only the hits at them, so that the host gets no more than it uses.
 * Keys (x << 32) | (S0 << 24) | (S1 << 16), UINT64_MAX for a dropped one;
 * counts[0] = the number kept. */
__global__ void lsg_pack_kept(const lsg_survivor * surv, uint32_t n,
        uint64_t * keys, uint32_t * counts)
{
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    lsg_survivor const v = surv[k];
    if (v.pad) {
        keys[k] = UINT64_MAX;
        return;
    }
    keys[k] = ((uint64_t) v.x << 32) | ((uint64_t) v.S[0] << 24) | ((uint64_t) v.S[1] << 16);
    atomicAdd(counts, 1u);
}

__global__ void lsg_unpack_kept(const uint64_t * keys, const uint32_t * counts,
        lsg_survivor * surv)
{
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= counts[0]) return;
    uint64_t const e = keys[k];
    lsg_survivor v;
    v.x = (uint32_t) (e >> 32); v.S[0] = (uint8_t) (e >> 24); v.S[1] = (uint8_t) (e >> 16);
    v.pad = 0;
    surv[k] = v;
}

__device__ __forceinline__ bool lsg_is_kept(const uint64_t * keys, uint32_t n, uint32_t x)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t const mid = (lo + hi) / 2;
        if ((uint32_t) (keys[mid] >> 32) < x) lo = mid + 1; else hi = mid;
    }
    return lo < n && (uint32_t) (keys[lo] >> 32) == x;
}

template<typename H>
__global__ void lsg_keep_hits(const H * in, uint32_t n, const uint64_t * keys,
        const uint32_t * counts, H * out, uint32_t * nout)
{
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    H const h = in[k];
    if (!lsg_is_kept(keys, counts[0], h.x)) return;
    out[atomicAdd(nout, 1u)] = h;
}

/* compact resieve-only affine odd-q entry (16 bytes, one uint4 load):
 * divisibility |v - ir| % q == 0 tested as (uint32_t)(ad * inv) <= lim */
struct __align__(16) lsg_rs_fast {
    uint32_t q, r, inv, lim;
};

static inline uint32_t inv_mod_2_32(uint32_t q)
{
    uint32_t inv = q;
    inv *= 2u - q * inv;
    inv *= 2u - q * inv;
    inv *= 2u - q * inv;
    inv *= 2u - q * inv;
    return inv;
}

/* a warp per survivor, its lanes over the compact resieve-only entries:
 * fast path uses Granlund-Montgomery odd-modulus inverse (1 mul + 1 cmp
 * instead of 2 integer divisions); slow tail handles projective / even q */
__global__ void lsg_resieve_small(const lsg_survivor * surv,
        const uint32_t * count, uint32_t first, uint32_t cap_surv,
        const lsg_rs_fast * RS, uint32_t nfast,
        const lsg_small * RS_slow, uint32_t nslow,
        int logI, uint32_t side,
        lsg_hit_small * hits, uint32_t * nhits, uint32_t cap)
{
    uint32_t const lane = threadIdx.x & 31;
    uint32_t const nsurv = min(*count, cap_surv) - first;
    uint32_t const nwarps = (gridDim.x * blockDim.x) >> 5;
    uint32_t const maskI = (1u << logI) - 1;
    uint32_t const hI = 1u << (logI - 1);
    for (uint32_t t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; t < nsurv; t += nwarps) {
        uint32_t const x = surv[t].x;
        uint32_t const ir = x & maskI;
        uint32_t const j = x >> logI;
        for (uint32_t e = lane; e < nfast; e += 32) {
            uint4 const w = __ldg((const uint4 *) (RS + e));
            uint32_t const q = w.x, r = w.y, inv = w.z, lim = w.w;
            uint64_t const v = (uint64_t) r * j + hI;
            bool hit;
            if (!(v >> 32)) {
                uint32_t const v32 = (uint32_t) v;
                uint32_t const ad = v32 >= ir ? v32 - ir : ir - v32;
                hit = (uint32_t) (ad * inv) <= lim;
            } else {
                uint64_t const ad = v >= ir ? v - ir : ir - v;
                hit = (ad % q) == 0;
            }
            if (!hit) continue;
            uint32_t const k = atomicAdd(nhits, 1u);
            if (k < cap) {
                lsg_hit_small h;
                h.x = x; h.p = q; h.side = side;
                hits[k] = h;
            }
        }
        for (uint32_t e = lane; e < nslow; e += 32) {
            lsg_small const s = RS_slow[e];
            uint32_t jj = j;
            if (s.kind != 0) {
                if (j % s.g) continue;
                jj = j / s.g;
            }
            uint64_t const v = (uint64_t) s.r * jj + hI;
            uint32_t const rv = v >> 32 ? (uint32_t) (v % s.q) : (uint32_t) v % s.q;
            if (ir % s.q != rv) continue;
            uint32_t const k = atomicAdd(nhits, 1u);
            if (k < cap) {
                lsg_hit_small h;
                h.x = x; h.p = s.kind == 0 ? s.q : s.g; h.side = side;
                hits[k] = h;
            }
        }
    }
}
/* }}} */

/* {{{ host */
struct lsg_ctx {
    int device = 0;
    int nsm = 1;
    int slab_log = SLAB_LOG;    /* positions sieved at a time, log2 */
    bool slab_log_set = false;  /* by CADO_LAS_GPU_SLAB_LOG */
    cudaStream_t stream;
    /* waits on the stream sleep on this event instead of spinning in
     * cudaStreamSynchronize: with a dozen subjobs per GPU, the spinning
     * threads took 3/4 of las's CPU time, much of it from hyperthreads
     * whose siblings were cofactoring. CADO_LAS_GPU_SPIN=1: spin. */
    cudaEvent_t ev_wait;
    bool spin = false;
    uint8_t * d_norms[2] = { nullptr, nullptr }; size_t cap_norms[2] = { 0, 0 };
    uint32_t * d_SS[2] = { nullptr, nullptr }; size_t cap_SS[2] = { 0, 0 };
    double * d_Gs[2] = { nullptr, nullptr }; size_t cap_Gs[2] = { 0, 0 };
    uint8_t * d_S[2] = { nullptr, nullptr }; size_t cap_S[2] = { 0, 0 };
    lsg_lat * d_lats[2] = { nullptr, nullptr }; size_t cap_lats[2] = { 0, 0 };
    lsg_tile_entry * d_tile[2] = { nullptr, nullptr }; size_t cap_tile[2] = { 0, 0 };
    lsg_small * d_small[2] = { nullptr, nullptr }; size_t cap_small[2] = { 0, 0 };
    lsg_rs_fast * d_rs_fast[2] = { nullptr, nullptr }; size_t cap_rs_fast[2] = { 0, 0 };
    lsg_small * d_rs_slow[2] = { nullptr, nullptr }; size_t cap_rs_slow[2] = { 0, 0 };
    uint32_t * d_bitmap = nullptr; size_t cap_bitmap = 0;
    uint32_t * d_summary = nullptr;
    uint32_t * d_accept = nullptr;      /* 65536 bits, see lsg_sieve */
    /* the cofactor filter: its sort keys, CUB's storage and the kept
     * hits are scratch of the call (DSCRATCH); the trial division primes */
    uint32_t * d_kcounts = nullptr, * h_kcounts = nullptr;
    size_t last_rejected = 0;   /* by the cofactor filter, this call */
    uint32_t * d_td[2] = { nullptr, nullptr }; size_t cap_td[2] = { 0, 0 };
    uint64_t td_version = 0;
    
    uint64_t accept_version = 0;
    uint32_t * d_x[2][2] = { { nullptr, nullptr }, { nullptr, nullptr } };
    size_t cap_x[2][2] = { { 0, 0 }, { 0, 0 } };
    lsg_cst * d_cst[2] = { nullptr, nullptr }; size_t cap_cst[2] = { 0, 0 };
    /* bucket sieving (lsg_bucket_fill): the table's lattices of q >=
     * 2^(slab_log + bucket_shift), walked once per superslab of
     * 2^(slab_log + super_shift) positions; per side, the buckets of a
     * superslab's tiles (bkcap updates each) and their counts */
    int buckets = -1;           /* CADO_LAS_GPU_BUCKETS: 0 off, 1 on, -1 auto */
    int bucket_shift = 0;
    int fill_wlog = 5;          /* log2 FILL_WT: staged fill below 2^(TILE_LOG + this) */
    int super_shift = -1;       /* CADO_LAS_GPU_SUPER_SHIFT; -1: from the budget */
    size_t bucket_budget = 0;   /* bytes of buckets for this subjob */
    bool bucket_budget_set = false;     /* 40% of the GPU's memory (25% from I=15), shared */
    int nsubjobs = 1;
    uint32_t * d_bk[2] = { nullptr, nullptr }, * d_bkl[2] = { nullptr, nullptr };
    size_t cap_bk[2] = { 0, 0 }, cap_bkl[2] = { 0, 0 };
    uint32_t bkcap[2] = { 256, 256 };
    uint32_t * d_bkcnt[2] = { nullptr, nullptr }; size_t cap_bkcnt[2] = { 0, 0 };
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
    /* CADO_LAS_GPU_PROF=1: per-phase CUDA event profiling */
    bool prof = false;
    enum {
        PF_SETUP = 0, PF_BKFILL, PF_NORMS_RAT, PF_NORMS_ALG, PF_LARGE,
        PF_SMALL, PF_SURV, PF_RES_SIEVE, PF_RES_LARGE, PF_BKRES,
        PF_RES_SMALL, PF_COFILT, PF_D2H, PF_N
    };
    double pf_ms[PF_N] = { 0 };
    unsigned long pf_restarts = 0, pf_bk_ovf = 0, pf_list_ovf = 0;
    unsigned long pf_superslabs = 0, pf_slabs = 0;
    size_t pf_ndense[2] = { 0, 0 }, pf_ntab[2] = { 0, 0 }, pf_nsmall[2] = { 0, 0 };
    int pf_slab_log = 0;
    size_t pf_super = 0;
};

/* device memory; when the GPU has none left, waits for the other
 * subjobs' scratch to come back (cado_cuda_malloc_wait) */
#define DMALLOC(p, bytes) CK(cado_cuda_malloc_wait((void **) &(p), (bytes), "las GPU siever"))
/* scratch of one call, from the device's pool, shared by the subjobs:
 * held for a few milliseconds, where buffers of their own kept each
 * subjob's largest special-q (sort keys, CUB, hits: 8 subjobs at c180) */
#define DSCRATCH(p, bytes, s) CK(cado_cuda_malloc_wait((void **) &(p), \
            std::max<size_t>((bytes), 16), "las GPU siever", (s), true))
#define DSCRATCH_FREE(p, s) do { if (p) CK(cudaFreeAsync((p), (s))); (p) = nullptr; } while (0)

template<typename T> static void grow(T *& p, size_t & cap, size_t n)
{
    if (n <= cap) return;
    cudaFree(p);
    p = nullptr;
    cap = n + n / 8 + 16;
    DMALLOC(p, cap * sizeof(T));
}
/* grows, keeping the first `keep` elements */
template<typename T> static void grow_keep(T *& p, size_t & cap, size_t n,
        size_t keep, cudaStream_t stream)
{
    if (n <= cap) return;
    T * q = nullptr;
    size_t const ncap = n + n / 4 + 16;
    DMALLOC(q, ncap * sizeof(T));
    if (keep) CK(cudaMemcpyAsync(q, p, keep * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    cudaFree(p);
    p = q;
    cap = ncap;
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
    /* first_ge[b]: the first index from which every entry's q is at
     * least 2^b (the table is sorted by q) */
    size_t first_ge[33];
    /* inv_ge[b]: the sum of 1/q over the entries from first_ge[b] (the
     * points a position gets from them, on average) */
    double inv_ge[33];
};

struct lsg_table * lsg_table_create(const struct lsg_lat * lats0, size_t n)
{
    auto * t = new lsg_table;
    t->n = n;
    /* grouped by the bit length of q, in the factor base's order within
     * a group (a stable counting sort): first_ge then splits the table at
     * any power of 2 (the factor base's order has a few runs: one small q
     * late in a side's table kept most of it out of the buckets). A full
     * sort by q was slower: the CPU then gets the hits of a survivor out
     * of the slices' order (c160 dense +0.5 s), and the sort took 0.45 s
     * a table under get_table's lock. */
    std::vector<lsg_lat> sorted;
    const lsg_lat * lats = lats0;
    {
        auto const bits = [](uint32_t q) { return q ? 32 - __builtin_clz(q) : 0; };
        /* only the tables large enough for buckets (from 2^21 entries:
         * the c160's have 2.3 and 3 million, the c140's 0.7 and 0.9): the
         * grouping took ~14 ms a table, under get_table's lock */
        bool grouped = true;
        if (n >= ((size_t) 1 << 21))
            for (size_t i = 1; grouped && i < n; i++)
                grouped = bits(lats0[i].L.q) >= bits(lats0[i - 1].L.q);
        if (!grouped) {
            sorted.resize(n);
            size_t cnt[34] = { 0 };
            for (size_t i = 0; i < n; i++) cnt[bits(lats0[i].L.q) + 1]++;
            for (int b = 1; b < 34; b++) cnt[b] += cnt[b - 1];
            for (size_t i = 0; i < n; i++) sorted[cnt[bits(lats0[i].L.q)]++] = lats0[i];
            lats = sorted.data();
        }
    }
    {
        /* from the end: the smallest q of each suffix */
        size_t i = n;
        uint32_t qmin = UINT32_MAX;
        for (int b = 32; b >= 0; b--) {
            uint64_t const lim = (uint64_t) 1 << b;
            while (i > 0 && std::min(qmin, lats[i - 1].L.q) >= lim)
                qmin = std::min(qmin, lats[--i].L.q);
            t->first_ge[b] = i;
        }
        double sinv = 0;
        size_t k = n;
        for (int b = 32; b >= 0; b--) {
            while (k > t->first_ge[b]) sinv += 1.0 / lats[--k].L.q;
            t->inv_ge[b] = sinv;
        }
    }
    if (n) {
        DMALLOC(t->d, n * sizeof(lsg_lat));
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

/* the environment variable is set to 0 */
static bool getenv_flag_off(const char * name)
{
    const char * e = getenv(name);
    return e && strcmp(e, "0") == 0;
}

/* the environment variable is set to something other than 0 */
static bool getenv_flag(const char * name)
{
    const char * e = getenv(name);
    return e && strcmp(e, "0") != 0;
}

/* everything queued on c->stream so far is done */
static void lsg_wait(lsg_ctx * c)
{
    CK(cudaEventRecord(c->ev_wait, c->stream));
    CK(cudaEventSynchronize(c->ev_wait));
}

int lsg_device_count(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

static void lsg_ctx_memreport(const lsg_ctx * c)
{
    /* the subjob's own device memory at its end (its largest) */
    size_t bk = 0, slab = 0, walk = 0, hits = 0;
    for (int k = 0; k < 2; k++) {
        bk += (c->cap_bk[k] + c->cap_bkl[k] + c->cap_bkcnt[k]) * sizeof(uint32_t);
        slab += c->cap_norms[k] + c->cap_S[k] + c->cap_SS[k] * sizeof(uint32_t);
        walk += (c->cap_x[k][0] + c->cap_x[k][1]) * sizeof(uint32_t)
            + c->cap_cst[k] * sizeof(lsg_cst) + c->cap_lats[k] * sizeof(lsg_lat)
            + c->cap_small[k] * sizeof(lsg_small);
    }
    hits = c->cap_surv * sizeof(lsg_survivor) + c->cap_hl * sizeof(lsg_hit_large)
        + c->cap_hs * sizeof(lsg_hit_small);
    fprintf(stderr, "# las GPU siever: subjob memory: buckets %zu MB"
            " (bkcap %u/%u, budget %zu MB), slab %zu MB, walk %zu MB,"
            " hits %zu MB\n", bk >> 20, c->bkcap[0], c->bkcap[1],
            c->bucket_budget >> 20, slab >> 20, walk >> 20, hits >> 20);
}

/* CADO_LAS_GPU_MEMSTATS=1: each subjob's report when las exits (the
 * contexts live until then) */
static std::mutex lsg_live_mutex;
static std::vector<const lsg_ctx *> lsg_live;
static void lsg_prof_report_all()
{
    std::lock_guard<std::mutex> const lock(lsg_live_mutex);
    double tot[lsg_ctx::PF_N] = { 0 };
    double tot_s = 0;
    unsigned long calls = 0, restarts = 0, bk_ovf = 0, list_ovf = 0, s_slabs = 0, slabs = 0;
    const lsg_ctx * c0 = nullptr;
    for (auto const * c : lsg_live) {
        if (!c->prof) continue;
        c0 = c;
        for (int i = 0; i < lsg_ctx::PF_N; i++) tot[i] += c->pf_ms[i];
        tot_s += c->seconds;
        calls += c->calls;
        restarts += c->pf_restarts;
        bk_ovf += c->pf_bk_ovf;
        list_ovf += c->pf_list_ovf;
        s_slabs += c->pf_superslabs;
        slabs += c->pf_slabs;
    }
    if (!c0 || !calls) return;
    static const char * const names[lsg_ctx::PF_N] = {
        "setup_h2d", "bucket_fill", "norms_rat", "norms_alg", "large_s0",
        "small_tiles", "survivors", "resieve_sieve", "resieve_large",
        "bucket_resieve", "resieve_small", "cofilter", "d2h_out"
    };
    double sum = 0;
    for (int i = 0; i < lsg_ctx::PF_N; i++) sum += tot[i];
    fprintf(stderr, "# === LAS GPU PROF (%lu calls, slab=2^%d, super=2^%.0f, ndense=%zu/%zu of ntab=%zu/%zu, nsmall=%zu/%zu) ===\n",
            calls, c0->pf_slab_log, c0->pf_super ? log2((double) c0->pf_super) : 0.0,
            c0->pf_ndense[0], c0->pf_ndense[1], c0->pf_ntab[0], c0->pf_ntab[1],
            c0->pf_nsmall[0], c0->pf_nsmall[1]);
    fprintf(stderr, "# restarts=%lu (bk_ovf=%lu, list_ovf=%lu), superslabs/q=%.2f, slabs/q=%.1f, stream_s=%.2f, summed_phase_s=%.2f\n",
            restarts, bk_ovf, list_ovf, (double) s_slabs / calls, (double) slabs / calls, tot_s, sum * 1e-3);
    for (int i = 0; i < lsg_ctx::PF_N; i++)
        fprintf(stderr, "#   %-16s %8.3f s  (%5.1f%%)  %6.3f ms/q\n",
                names[i], tot[i] * 1e-3, sum ? 100.0 * tot[i] / sum : 0.0, tot[i] / calls);
}

static void lsg_memreport_all()
{
    std::lock_guard<std::mutex> const lock(lsg_live_mutex);
    for (auto const * c : lsg_live) lsg_ctx_memreport(c);
}

struct lsg_ctx * lsg_ctx_create(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return nullptr;
    auto * c = new lsg_ctx;
    const char * e = getenv("CADO_LAS_GPU_DEVICE");
    if (!e) e = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (!e) e = getenv("SLURM_LOCALID");
    c->device = (e ? atoi(e) : cado_gpu_claim("las", ndev)) % ndev;
    CK(cudaSetDevice(c->device));
    if (!cado_cuda_can_run("las GPU siever")) { delete c; return nullptr; }
    CK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
    {
        /* the subjobs' scratch (DSCRATCH) comes from the device's default
         * pool: it keeps up to 1 GB of what they gave back between
         * special-q instead of returning it at every synchronization (a
         * wait for memory, cado_cuda_malloc_wait, gives it back) */
        cudaMemPool_t mp;
        if (cudaDeviceGetDefaultMemPool(&mp, c->device) == cudaSuccess) {
            uint64_t thr = (uint64_t) 1 << 30;
            (void) cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &thr);
        }
        (void) cudaGetLastError();
    }
    {
        char const * sp = getenv("CADO_LAS_GPU_SPIN");
        c->spin = sp && strcmp(sp, "0") != 0;
    }
    CK(cudaEventCreateWithFlags(&c->ev_wait, cudaEventDisableTiming
                | (c->spin ? 0 : cudaEventBlockingSync)));
    CK(cudaDeviceGetAttribute(&c->nsm, cudaDevAttrMultiProcessorCount, c->device));
    {
        /* SLAB_LOG was best with the 64 MB L2 of the RTX PRO 4500 (16
         * subjobs, c120: 2^21 against 2^22 and 2^23); other GPUs get one more
         * for each doubling of the L2 (rounded: RTX PRO 6000 and B200, 
         * 128 and 126 MB, get one more). That is an estimate, not measured
         * on them; CADO_LAS_GPU_SLAB_LOG sets it. */
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, c->device);
        int sl = SLAB_LOG;
        if (l2 > 0)
            sl += (int) lround(log2((double) l2 / (64.0 * 1024 * 1024)));
        if (const char * e = getenv("CADO_LAS_GPU_SLAB_LOG"))
            if (atoi(e) > 0) { sl = atoi(e); c->slab_log_set = true; }
        c->slab_log = std::max(SLAB_LOG_MIN, std::min(SLAB_LOG_MAX, sl));
    }
    if (const char * e = getenv("CADO_LAS_GPU_BUCKETS")) c->buckets = atoi(e) != 0;
    if (const char * e = getenv("CADO_LAS_GPU_BUCKET_SHIFT")) c->bucket_shift = atoi(e);
    if (const char * e = getenv("CADO_LAS_GPU_SUPER_SHIFT")) c->super_shift = std::max(0, atoi(e));
    if (const char * e = getenv("CADO_LAS_GPU_BUCKET_MB")) {
        c->bucket_budget = (size_t) atol(e) << 20;
        c->bucket_budget_set = true;
    }
    CK(cudaMalloc(&c->d_counts, 5 * sizeof(uint32_t)));
    CK(cudaMalloc(&c->d_summary, SUMMARY_WORDS * sizeof(uint32_t)));
    CK(cudaMallocHost(&c->h_counts, 5 * sizeof(uint32_t)));
    c->prof = getenv_flag("CADO_LAS_GPU_PROF");
    if (getenv_flag("CADO_LAS_GPU_MEMSTATS") || c->prof) {
        std::lock_guard<std::mutex> const lock(lsg_live_mutex);
        if (lsg_live.empty()) {
            if (getenv_flag("CADO_LAS_GPU_MEMSTATS")) atexit(lsg_memreport_all);
            if (c->prof) atexit(lsg_prof_report_all);
        }
        lsg_live.push_back(c);
    }
    size_t const sh = (size_t(1) << TILE_LOG) * 2;
    CK(cudaFuncSetAttribute(lsg_small_tiles<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh));
    CK(cudaFuncSetAttribute(lsg_small_tiles<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh));
    return c;
}

/* the subjobs that share the GPU: each gets its part of the bucket budget */
void lsg_ctx_set_subjobs(struct lsg_ctx * c, int n)
{
    if (c) c->nsubjobs = std::max(1, n);
}

void lsg_ctx_free(struct lsg_ctx * c)
{
    if (!c) return;
    cudaSetDevice(c->device);
    if (getenv_flag("CADO_LAS_GPU_MEMSTATS") || c->prof) {
        std::lock_guard<std::mutex> const lock(lsg_live_mutex);
        auto const it = std::find(lsg_live.begin(), lsg_live.end(), c);
        if (it != lsg_live.end()) {
            if (getenv_flag("CADO_LAS_GPU_MEMSTATS")) lsg_ctx_memreport(c);
            lsg_live.erase(it);
        }
    }
    for (int k = 0; k < 2; k++) {
        cudaFree(c->d_norms[k]); cudaFree(c->d_SS[k]); cudaFree(c->d_S[k]);
        cudaFree(c->d_Gs[k]); cudaFree(c->d_x[k][0]); cudaFree(c->d_x[k][1]); cudaFree(c->d_cst[k]);
        cudaFree(c->d_bk[k]); cudaFree(c->d_bkl[k]); cudaFree(c->d_bkcnt[k]);
    }
    for (int k = 0; k < 2; k++) {
        cudaFree(c->d_lats[k]); cudaFree(c->d_tile[k]); cudaFree(c->d_small[k]);
        cudaFree(c->d_rs_fast[k]); cudaFree(c->d_rs_slow[k]);
    }
    cudaFree(c->d_bitmap); cudaFree(c->d_counts); cudaFree(c->d_summary);
    cudaFree(c->d_accept);
    cudaFree(c->d_kcounts); cudaFreeHost(c->h_kcounts);
    cudaFree(c->d_td[0]); cudaFree(c->d_td[1]);
    cudaFree(c->d_surv); cudaFree(c->d_hl); cudaFree(c->d_hs);
    cudaFreeHost(c->h_counts); cudaFreeHost(c->h_surv); cudaFreeHost(c->h_hl);
    cudaFreeHost(c->h_hs);
    cudaEventDestroy(c->ev_wait);
    cudaStreamDestroy(c->stream);
    delete c;
}

void lsg_sieve(struct lsg_ctx * c, const struct lsg_qinfo * Qi,
        const struct lsg_side * sides, int nsides, uint8_t ** S,
        const uint8_t * bound, struct lsg_out * out,
        const uint32_t * accept, uint64_t accept_version,
        const struct lsg_cofilter * cof)
{
    CK(cudaSetDevice(c->device));
    c->last_rejected = 0;
    if (accept && accept_version != c->accept_version) {
        if (!c->d_accept)
            CK(cudaMalloc(&c->d_accept, 65536 / 8));
        CK(cudaMemcpyAsync(c->d_accept, accept, 65536 / 8, cudaMemcpyHostToDevice,
                    c->stream));
        c->accept_version = accept_version;
    }
    cudaEvent_t e0, e1, pe0 = nullptr, pe1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    if (c->prof) {
        CK(cudaEventCreate(&pe0));
        CK(cudaEventCreate(&pe1));
    }
    auto const pf_begin = [&]() {
        if (c->prof) CK(cudaEventRecord(pe0, c->stream));
    };
    auto const pf_end = [&](int idx) {
        if (!c->prof) return;
        CK(cudaEventRecord(pe1, c->stream));
        CK(cudaEventSynchronize(pe1));
        float dt = 0;
        CK(cudaEventElapsedTime(&dt, pe0, pe1));
        c->pf_ms[idx] += dt;
    };
    CK(cudaEventRecord(e0, c->stream));
    pf_begin();

    int const logI = Qi->logI;
    size_t const area = (size_t) Qi->J << logI;
    /* slabs of whole rows (logI <= 16 < slab_log), whole tiles. Every
     * lattice's position is read and written for each slab, so a larger
     * factor base wants larger slabs, the L2 smaller ones: a quarter of a
     * power of 2 per doubling of the bucket-sieved entries, from the
     * 426,000 of the c120. Measured best with the fused resieving pass and
     * the split walk state (Machine,16,2, RTX PRO 4500): c120 (I=12,
     * 426,000 entries) 2^21; c140 (I=13, 1.63 million) 2^21 = 2^22; c160
     * (I=14, ~5.3 million) 2^22, 2^23 5% and 2^24 57% slower. (The half
     * power of 2 used before, fitted before those two changes, gave 2^22,
     * 2^23, 2^24: 6%, 17%, 57% slower.) */
    int slab_log = c->slab_log;
    if (!c->slab_log_set) {
        size_t nt = 0;
        for (int side = 0; side < nsides; side++)
            nt += sides[side].table ? sides[side].table->n : 0;
        if (nt)
            slab_log += (int) lround(0.25 * log2((double) nt / 426000.0));
        slab_log = std::max(SLAB_LOG_MIN, std::min(SLAB_LOG_MAX, slab_log));
    }
    size_t const slab = std::min(area, (size_t) 1 << slab_log);

    lfg_qinfo Q {};
    Q.a0 = Qi->a0; Q.b0 = Qi->b0; Q.a1 = Qi->a1; Q.b1 = Qi->b1;
    for (int k = 0; k < Qi->nqfac; k++) Q.qfac[k] = Qi->qfac[k];
    Q.nqfac = Qi->nqfac;
    Q.logI = logI;
    Q.J = Qi->J;

    /* per side: inputs of this q, buffers, walk states (table, then the
     * extra lattices) */
    uint32_t ntile_e[2] = { 0, 0 }, nwe[2] = { 0, 0 }, npat[2] = { 0, 0 }, nodd[2] = { 0, 0 };
    uint32_t nrs_fast[2] = { 0, 0 }, nrs_slow[2] = { 0, 0 };
    /* odd q below this are summed per thread in lsg_small_tiles (at most
     * 256: its MODQ). By default 3 and 5, when a tile is in one row (I >=
     * 2^TILE_LOG): with several rows per tile, each row's start costs more
     * than the atomics saved (small tiles +8% at c120, +4% at c140; -6%
     * at c160). */
    static long const qodd_env = [] {
        char const * e = getenv("CADO_LAS_GPU_PATTERN_ODD");
        return e ? std::min(256L, std::max(0L, atol(e))) : -1L;
    }();
    uint32_t const qodd = qodd_env >= 0 ? (uint32_t) qodd_env : logI >= TILE_LOG ? 6u : 0u;
    size_t ntab[2] = { 0, 0 }, nlat[2] = { 0, 0 };
    for (int side = 0; side < nsides; side++) {
        lsg_side const & sd = sides[side];
        grow(c->d_norms[side], c->cap_norms[side], slab);
        grow(c->d_SS[side], c->cap_SS[side], slab / 2);
        grow(c->d_S[side], c->cap_S[side], slab);
        size_t const ng = sd.norm.degree > 1 ? 3 * sd.norm.nseg + 1 : 1;
        grow(c->d_Gs[side], c->cap_Gs[side], ng);
        if (sd.norm.degree > 1) {
            CK(cudaMemcpyAsync(c->d_Gs[side], sd.G_endpoints, (sd.norm.nseg + 1) * sizeof(double),
                        cudaMemcpyHostToDevice, c->stream));
            CK(cudaMemcpyAsync(c->d_Gs[side] + sd.norm.nseg + 1, sd.G_equations,
                        2 * sd.norm.nseg * sizeof(double), cudaMemcpyHostToDevice, c->stream));
        }
        ntab[side] = sd.table ? sd.table->n : 0;
        nlat[side] = sd.nlats;
        grow(c->d_lats[side], c->cap_lats[side], sd.nlats + 1);
        if (sd.nlats)
            CK(cudaMemcpyAsync(c->d_lats[side], sd.lats, sd.nlats * sizeof(lsg_lat),
                        cudaMemcpyHostToDevice, c->stream));
        uint32_t const rowlen = logI >= TILE_LOG ? (1u << TILE_LOG) : (1u << logI);
        uint32_t nwe_raw = 0;
        while (nwe_raw < sd.nsmall && sd.small[nwe_raw].q * 64 <= rowlen) nwe_raw++;
        bool const use_pat = logI >= 8 && !getenv_flag_off("CADO_LAS_GPU_PATTERN");
        static thread_local std::vector<lsg_tile_entry> tv;
        static thread_local std::vector<lsg_small> pv;
        tv.clear(); pv.clear();
        npat[side] = nodd[side] = 0;
        if (use_pat) {
            for (uint32_t e = 0; e < nwe_raw; e++)
                if (!(sd.small[e].q & (sd.small[e].q - 1))) {
                    pv.push_back(sd.small[e]);
                    npat[side]++;
                }
            for (uint32_t e = 0; e < sd.nsmall && sd.small[e].q < qodd; e++)
                if ((sd.small[e].q & 1) && sd.small[e].q > 1) {
                    pv.push_back(sd.small[e]);
                    nodd[side]++;
                }
        }
        uint32_t const qodd_eff = nodd[side] ? qodd : 0u;
        nwe[side] = 0;
        for (uint32_t e = 0; e < sd.nsmall; e++) {
            lsg_small const & s = sd.small[e];
            uint32_t const q = s.q;
            if (e < nwe_raw && npat[side] && !(q & (q - 1))) continue;
            if ((q & 1) && q > 1 && q < qodd_eff) continue;
            uint32_t const mg = q > 1u ? (uint32_t) ((1ULL << 32) / q) : 0u;
            uint32_t const g_lp = (s.kind != 0 ? (s.g & 0xffffffu) : 0u) | ((uint32_t) s.logp << 24);
            tv.push_back(lsg_tile_entry { q, s.r, mg, g_lp });
            if (e < nwe_raw) nwe[side]++;
        }
        ntile_e[side] = (uint32_t) tv.size();
        grow(c->d_tile[side], c->cap_tile[side], tv.size() + 1);
        if (!tv.empty())
            CK(cudaMemcpyAsync(c->d_tile[side], tv.data(), tv.size() * sizeof(lsg_tile_entry),
                        cudaMemcpyHostToDevice, c->stream));
        grow(c->d_small[side], c->cap_small[side], pv.size() + 1);
        if (!pv.empty())
            CK(cudaMemcpyAsync(c->d_small[side], pv.data(), pv.size() * sizeof(lsg_small),
                        cudaMemcpyHostToDevice, c->stream));
        if (out && nsides == 2) {
            static thread_local std::vector<lsg_rs_fast> rsf;
            static thread_local std::vector<lsg_small> rss;
            rsf.clear(); rss.clear();
            for (size_t e = 0; e < sd.nsmall; e++) {
                lsg_small const & s = sd.small[e];
                if (!s.resieve) continue;
                if (s.kind == 0 && (s.q & 1u)) {
                    rsf.push_back(lsg_rs_fast { s.q, s.r, inv_mod_2_32(s.q), 0xffffffffu / s.q });
                } else {
                    rss.push_back(s);
                }
            }
            nrs_fast[side] = (uint32_t) rsf.size();
            nrs_slow[side] = (uint32_t) rss.size();
            grow(c->d_rs_fast[side], c->cap_rs_fast[side], rsf.size() + 1);
            if (!rsf.empty())
                CK(cudaMemcpyAsync(c->d_rs_fast[side], rsf.data(), rsf.size() * sizeof(lsg_rs_fast),
                            cudaMemcpyHostToDevice, c->stream));
            grow(c->d_rs_slow[side], c->cap_rs_slow[side], rss.size() + 1);
            if (!rss.empty())
                CK(cudaMemcpyAsync(c->d_rs_slow[side], rss.data(), rss.size() * sizeof(lsg_small),
                            cudaMemcpyHostToDevice, c->stream));
        }
        grow(c->d_x[side][0], c->cap_x[side][0], ntab[side] + nlat[side] + 1);
        grow(c->d_cst[side], c->cap_cst[side], ntab[side] + nlat[side] + 1);
    }
    pf_end(lsg_ctx::PF_SETUP);

    bool const want_out = out && nsides == 2;
    size_t const nwords = (slab + 31) / 32;
    int glog = 6;
    while ((slab >> glog) > (size_t) SUMMARY_WORDS * 32) glog++;
    uint32_t const nsummary = (uint32_t) (((slab >> glog) + 31) / 32);
    if (want_out) {
        grow(c->d_bitmap, c->cap_bitmap, nwords);
        CK(cudaMemsetAsync(c->d_counts, 0, 5 * sizeof(uint32_t), c->stream));
        grow(c->d_surv, c->cap_surv, 65536);
        grow(c->d_hl, c->cap_hl, 1 << 20);
        grow(c->d_hs, c->cap_hs, 1 << 20);
    }
    uint32_t done[3] = { 0, 0, 0 };   /* survivors, large hits, small hits so far */

    /* the resieving of a slab and the sieving of the next in one pass
     * (lsg_resieve_sieve); CADO_LAS_GPU_FUSE=0: separately */
    bool const fuse = want_out && !getenv_flag_off("CADO_LAS_GPU_FUSE");

    /* bucket sieving (see lsg_bucket_fill): by default from 32 slabs a
     * special-q, over superslabs as large as the subjob's bucket budget
     * allows (the whole region if it can), in the memory the GPU has free.
     * Measured (relations identical): c160 (I=14, 32 slabs, Machine,16,2)
     * 8.49 -> 8.27 s with the whole region, 8.4 s with superslabs of 16
     * slabs, 9.07 s of 4; c140 (16 slabs) 3.96 -> 4.22 s (off there); I=16
     * (256 slabs, Machine,4,8, superslabs of 16 slabs), per special-q:
     * lim 2^28 0.279 -> 0.251 s, lim 2^30 0.50 -> 0.42 s. */
    size_t ndense[2];
    bool bucket[2];
    int const bshift = std::max(0, std::min(32, slab_log + c->bucket_shift));
    size_t const nslabs = (area + slab - 1) >> slab_log;
    size_t nbk_primes = 0;
    for (int side = 0; side < nsides; side++)
        if (ntab[side] && sides[side].table->first_ge[bshift] < ntab[side])
            nbk_primes += ntab[side] - sides[side].table->first_ge[bshift];
    bool const auto_buckets = c->buckets < 0
        ? (nslabs >= 32 || (nslabs >= 8 && nbk_primes >= 2000000))
        : c->buckets > 0;
    size_t super = 0;
    uint32_t ntiles_super = 0;
    if (auto_buckets && !c->bucket_budget_set) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        /* 40% of the GPU's memory for the buckets of all subjobs; 25%
         * from sieve regions of 2^29 positions (I=15), whose other
         * buffers are larger: c180 (I=15, Machine,8,4, 32 GB) peaked at
         * 30.4 GB with 40% and some workunits ran out of GPU memory in
         * the full run; 25%: 24.6 GB, 52.6 -> 54.9 s for 10000 q.
         * c160 (I=14) peaks at 14.4 GB and keeps 40%. */
        size_t const frac = area >= ((size_t) 1 << 29) ? 25 : 40;
        c->bucket_budget = tot / 100 * frac / (size_t) c->nsubjobs;
        c->bucket_budget_set = true;
    }
    if (auto_buckets) {
        /* a bucket's expected size: 3/4 (not both coordinates even) of the
         * points of a tile; some tiles get a third more (lim 2^28, I=16:
         * 3453 where 2628 were expected) */
        for (int side = 0; side < nsides; side++) {
            if (!ntab[side] || sides[side].table->first_ge[bshift] == ntab[side]) continue;
            double const e = 0.75 * (double) (1u << TILE_LOG) * sides[side].table->inv_ge[bshift];
            c->bkcap[side] = std::max(c->bkcap[side], ((uint32_t) (1.4 * e + 64) + 3u) & ~3u);
        }
    }
    for (bool restart = true; restart; ) {
    restart = false;
    /* the plan of the buckets, again after a bucket overflowed (bkcap
     * grew: smaller superslabs, so that they keep to the budget) */
    ndense[0] = ntab[0]; ndense[1] = ntab[1];
    bucket[0] = bucket[1] = false;
    super = 0;
    if (auto_buckets) {
        int k = 0;
        while ((slab << k) < area) k++;
        if (c->super_shift >= 0) k = std::min(k, c->super_shift);
        else
            for (; k >= 2; k--) {
                size_t const nt = std::min(area, slab << k) >> TILE_LOG;
                size_t need = 0;
                for (int side = 0; side < nsides; side++)
                    if (ntab[side] && sides[side].table->first_ge[bshift] < ntab[side])
                        need += nt * c->bkcap[side] * 2 * sizeof(uint32_t);
                if (need <= c->bucket_budget) break;
            }
        if (k >= 2 || c->super_shift >= 0) super = std::min(area, slab << k);
    }
    ntiles_super = super ? (uint32_t) ((super + (1u << TILE_LOG) - 1) >> TILE_LOG) : 0;
    auto const bucket_room = [&](int side, uint32_t bkcap) {
        size_t const want = (size_t) ntiles_super * bkcap;
        if (want <= c->cap_bk[side] && want <= c->cap_bkl[side]) return true;
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return false;
        size_t const need = 2 * (want + want / 8 + 16) * sizeof(uint32_t);
        return need + need / 4 + ((size_t) 256 << 20) < fr;
    };
    for (int side = 0; side < nsides; side++) {
        if (!super || !ntab[side]) continue;
        if (sides[side].table->first_ge[bshift] == ntab[side]) continue;
        if (!bucket_room(side, c->bkcap[side])) continue;
        ndense[side] = sides[side].table->first_ge[bshift];
        bucket[side] = true;
        grow(c->d_bkcnt[side], c->cap_bkcnt[side], ntiles_super + 1);
        grow(c->d_bk[side], c->cap_bk[side], (size_t) ntiles_super * c->bkcap[side]);
        grow(c->d_bkl[side], c->cap_bkl[side], (size_t) ntiles_super * c->bkcap[side]);
    }
    /* The walk positions are updated in place, and only those that move
     * (at c160 a lattice of the largest primes has a point in about one
     * slab in five): a slab cannot be redone from its start, so when a
     * list overflows, the special-q starts again with more room (the
     * room is kept for the next ones; this is rare). */
    if (c->prof) {
        c->pf_slab_log = slab_log;
        c->pf_super = super;
        for (int s = 0; s < 2; s++) {
            c->pf_ndense[s] = ndense[s];
            c->pf_ntab[s] = ntab[s];
            c->pf_nsmall[s] = s < nsides ? sides[s].nsmall : 0;
        }
    }
    for (int k = 0; k < 3; k++) done[k] = 0;
    for (size_t lo = 0; lo < area; lo += slab) {
        if (c->prof) c->pf_slabs++;
        size_t const hi = std::min(area, lo + slab);
        size_t const hi2 = std::min(area, hi + slab);   /* the next slab's end */
        size_t const npos = hi - lo;
        uint32_t const j_lo = (uint32_t) (lo >> logI);
        uint32_t const nrows = (uint32_t) (npos >> logI);
        bool const first = lo == 0;
        /* the buckets of the superslab [ulo, ulo + super) */
        size_t const ulo = super ? lo - lo % super : 0;
        uint32_t const tile_off = (uint32_t) ((lo - ulo) >> TILE_LOG);
        if (lo == ulo && (bucket[0] || bucket[1])) {
            if (c->prof) c->pf_superslabs++;
            size_t const uhi = std::min(area, ulo + super);
            bool const last_super = uhi >= area;
            pf_begin();
            CK(cudaMemsetAsync(c->d_counts + 3, 0, 2 * sizeof(uint32_t), c->stream));
            for (int side = 0; side < nsides; side++) {
                if (!bucket[side]) continue;
                CK(cudaMemsetAsync(c->d_bkcnt[side], 0, ntiles_super * sizeof(uint32_t), c->stream));
                uint32_t const t0 = (uint32_t) ndense[side], t1 = (uint32_t) ntab[side];
                /* staged below the window size, direct above */
                uint32_t const tm = (uint32_t) std::max(ndense[side],
                        sides[side].table->first_ge[std::min(32, TILE_LOG + c->fill_wlog)]);
                if (tm > t0)
                    lsg_bucket_fill<<<(unsigned) std::min<size_t>((tm - t0 + 255) / 256, 4 * (size_t) c->nsm), 256, 0, c->stream>>>(
                            sides[side].table->d, t0, tm, Q, first, last_super, c->d_x[side][0],
                            c->d_cst[side], ulo, uhi,
                            c->d_bk[side], c->d_bkl[side], c->bkcap[side],
                            c->d_bkcnt[side], c->d_counts + 3 + side);
                if (t1 > tm)
                    lsg_bucket_fill_direct<<<(t1 - tm + 255) / 256, 256, 0, c->stream>>>(
                            sides[side].table->d, tm, t1, Q, first, last_super, c->d_x[side][0],
                            c->d_cst[side], ulo, uhi,
                            c->d_bk[side], c->d_bkl[side], c->bkcap[side],
                            c->d_bkcnt[side], c->d_counts + 3 + side);
            }
            pf_end(lsg_ctx::PF_BKFILL);
            CK(cudaMemcpyAsync(c->h_counts + 3, c->d_counts + 3, 2 * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, c->stream));
            lsg_wait(c);
            for (int side = 0; side < nsides; side++)
                if (bucket[side] && c->h_counts[3 + side] > c->bkcap[side]) {
                    c->bkcap[side] = (c->h_counts[3 + side] + c->h_counts[3 + side] / 4 + 67u) & ~3u;
                    restart = true;
                }
            if (restart) {
                if (c->prof) { c->pf_restarts++; c->pf_bk_ovf++; }
                break;
            }
        }
        for (int side = 0; side < nsides; side++) {
            lsg_side const & sd = sides[side];
            uint8_t * const norms = c->d_norms[side];
            uint32_t * const SS = c->d_SS[side];
            double * const G = c->d_Gs[side];
            pf_begin();
            if (sd.norm.degree > 1 && sd.norm.nseg > 1 && !getenv_flag("CADO_LAS_GPU_NORMS_ROW")) {
                size_t const nt = (size_t) sd.norm.nseg * nrows;
                lsg_norms_alg<<<(unsigned) ((nt + 63) / 64), 64, 0, c->stream>>>(norms,
                        sd.norm, G, G + sd.norm.nseg + 1, logI, j_lo, nrows);
                pf_end(lsg_ctx::PF_NORMS_ALG);
            } else {
                lsg_norms<<<(nrows + NORM_WARPS - 1) / NORM_WARPS, NORM_WARPS * 32, 0, c->stream>>>(norms, sd.norm,
                        G, G + sd.norm.nseg + 1, logI, j_lo, nrows);
                pf_end(lsg_ctx::PF_NORMS_RAT);
            }
            /* with fusing, the previous slab's resieving pass did this
             * slab's sums already */
            if (!(fuse && !first)) {
            pf_begin();
            CK(cudaMemsetAsync(SS, 0, npos / 2 * sizeof(uint32_t), c->stream));
            /* the table's lattices, then this q's: x and cst in that order;
             * without a resieving pass, lsg_large writes x_next itself */
            uint32_t * const xc = c->d_x[side][0];
            uint32_t * const xn = want_out ? nullptr : xc;
            lsg_cst * const cs = c->d_cst[side];
            if (ndense[side])
                lsg_large<<<(unsigned) ((ndense[side] + 127) / 128), 128, 0, c->stream>>>(
                        sd.table->d, (uint32_t) ndense[side], Q, first, xc, cs, xn,
                        lo, hi, SS);
            if (nlat[side])
                lsg_large<<<(unsigned) ((nlat[side] + 127) / 128), 128, 0, c->stream>>>(
                        c->d_lats[side], (uint32_t) nlat[side], Q, first,
                        xc + ntab[side], cs + ntab[side], xn ? xn + ntab[side] : nullptr,
                        lo, hi, SS);
            pf_end(lsg_ctx::PF_LARGE);
            }
            pf_begin();
            if (logI == TILE_LOG)
                lsg_small_tiles<true><<<(unsigned) (npos >> TILE_LOG), SMALL_THREADS, (size_t(1) << TILE_LOG) * 2, c->stream>>>(
                        c->d_tile[side], ntile_e[side], nwe[side],
                        npat[side] + nodd[side] ? c->d_small[side] : nullptr, npat[side],
                        nodd[side], logI, lo, SS, norms, c->d_S[side],
                        bucket[side] ? c->d_bk[side] + (size_t) tile_off * c->bkcap[side] : nullptr,
                        c->bkcap[side], bucket[side] ? c->d_bkcnt[side] + tile_off : nullptr);
            else
                lsg_small_tiles<false><<<(unsigned) (npos >> TILE_LOG), SMALL_THREADS, (size_t(1) << TILE_LOG) * 2, c->stream>>>(
                        c->d_tile[side], ntile_e[side], nwe[side],
                        npat[side] + nodd[side] ? c->d_small[side] : nullptr, npat[side],
                        nodd[side], logI, lo, SS, norms, c->d_S[side],
                        bucket[side] ? c->d_bk[side] + (size_t) tile_off * c->bkcap[side] : nullptr,
                        c->bkcap[side], bucket[side] ? c->d_bkcnt[side] + tile_off : nullptr);
            pf_end(lsg_ctx::PF_SMALL);
            CK(cudaGetLastError());
            if (S && S[side])
                CK(cudaMemcpyAsync(S[side] + lo, getenv("CADO_LAS_GPU_SIEVE_NORMS") ?
                            norms : c->d_S[side], npos, cudaMemcpyDeviceToHost,
                            c->stream));
        }

        if (want_out) {
            /* survivors of the slab, and their resieving */
            {
                pf_begin();
                CK(cudaMemsetAsync(c->d_bitmap, 0, nwords * sizeof(uint32_t), c->stream));
                CK(cudaMemsetAsync(c->d_summary, 0, SUMMARY_WORDS * sizeof(uint32_t), c->stream));
                CK(cudaMemcpyAsync(c->d_counts, done, 3 * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, c->stream));
                lsg_survivors<<<(unsigned) ((npos / 16 + 255) / 256), 256, 0, c->stream>>>(
                        c->d_S[0], c->d_S[1], lo, npos, logI, bound[0], bound[1],
                        c->d_surv, c->d_counts, (uint32_t) c->cap_surv, c->d_bitmap,
                        c->d_summary, glog, accept ? c->d_accept : nullptr);
                pf_end(lsg_ctx::PF_SURV);
                /* no wait for the survivor count here (it left the
                 * stream idle): the resieving kernels read it on the
                 * device, and every count is checked once, below */
                for (int side = 0; side < 2; side++) {
                    lsg_side const & sd = sides[side];
                    uint32_t * const xc = c->d_x[side][0];
                    uint32_t * const xn = xc;
                    lsg_cst * const cs = c->d_cst[side];
                    auto const rl_blocks = [&](size_t nn) {
                        return (unsigned) std::min<size_t>((nn + 255) / 256, 4 * (size_t) c->nsm);
                    };
                    size_t const sh_sum = (size_t) nsummary * sizeof(uint32_t);
                    if (fuse && hi < area) {
                        /* and the next slab's sieving, into its cleared sums */
                        pf_begin();
                        uint32_t * const SS2 = c->d_SS[side];
                        CK(cudaMemsetAsync(SS2, 0, (hi2 - hi) / 2 * sizeof(uint32_t), c->stream));
                        if (ndense[side])
                            lsg_resieve_sieve<<<rl_blocks(ndense[side]), 256, sh_sum, c->stream>>>(
                                    sd.table->d, (uint32_t) ndense[side], Q, xc, cs, xn,
                                    lo, hi, hi2, c->d_bitmap, c->d_summary, glog, nsummary,
                                    side, c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl, SS2);
                        if (nlat[side])
                            lsg_resieve_sieve<<<rl_blocks(nlat[side]), 256, sh_sum, c->stream>>>(
                                    c->d_lats[side], (uint32_t) nlat[side], Q,
                                    xc + ntab[side], cs + ntab[side], xn + ntab[side],
                                    lo, hi, hi2, c->d_bitmap, c->d_summary, glog, nsummary,
                                    side, c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl, SS2);
                        pf_end(lsg_ctx::PF_RES_SIEVE);
                    } else {
                    pf_begin();
                    if (ndense[side])
                        lsg_resieve_large<<<rl_blocks(ndense[side]), 256, sh_sum, c->stream>>>(
                                sd.table->d, (uint32_t) ndense[side], Q, xc, cs, xn, lo, hi,
                                c->d_bitmap, c->d_summary, glog, nsummary, side,
                                c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl);
                    if (nlat[side])
                        lsg_resieve_large<<<rl_blocks(nlat[side]), 256, sh_sum, c->stream>>>(
                                c->d_lats[side], (uint32_t) nlat[side], Q,
                                xc + ntab[side], cs + ntab[side], xn + ntab[side], lo, hi,
                                c->d_bitmap, c->d_summary, glog, nsummary, side,
                                c->d_hl, c->d_counts + 1, (uint32_t) c->cap_hl);
                    pf_end(lsg_ctx::PF_RES_LARGE);
                    }
                    if (bucket[side]) {
                        pf_begin();
                        uint32_t const nt_slab = (uint32_t) (npos >> TILE_LOG);
                        lsg_bucket_resieve<<<nt_slab, 256, 0, c->stream>>>(sd.table->d,
                                c->d_bk[side] + (size_t) tile_off * c->bkcap[side],
                                c->d_bkl[side] + (size_t) tile_off * c->bkcap[side],
                                c->bkcap[side], c->d_bkcnt[side] + tile_off,
                                nt_slab, lo, c->d_bitmap, c->d_summary,
                                glog, (uint32_t) side, c->d_hl, c->d_counts + 1,
                                (uint32_t) c->cap_hl);
                        pf_end(lsg_ctx::PF_BKRES);
                    }
                    if ((nrs_fast[side] || nrs_slow[side]) && c->cap_surv > done[0]) {
                        pf_begin();
                        lsg_resieve_small<<<(unsigned) std::min<size_t>((c->cap_surv - done[0] + 3) / 4,
                                    8 * (size_t) c->nsm), 128, 0, c->stream>>>(
                                c->d_surv + done[0], c->d_counts, done[0], (uint32_t) c->cap_surv,
                                c->d_rs_fast[side], nrs_fast[side],
                                c->d_rs_slow[side], nrs_slow[side],
                                logI, side, c->d_hs,
                                c->d_counts + 2, (uint32_t) c->cap_hs);
                        pf_end(lsg_ctx::PF_RES_SMALL);
                    }
                }
                CK(cudaGetLastError());
                CK(cudaMemcpyAsync(c->h_counts, c->d_counts, 3 * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, c->stream));
                lsg_wait(c);
                /* room for the whole special-q at this slab's rate */
                auto const need = [&](uint32_t n) {
                    return (size_t) ((double) n * (double) area / (double) hi) + 1;
                };
                if (c->h_counts[0] > c->cap_surv) {
                    grow_keep(c->d_surv, c->cap_surv, need(c->h_counts[0]), 0, c->stream);
                    restart = true;
                }
                if (c->h_counts[1] > c->cap_hl) {
                    grow_keep(c->d_hl, c->cap_hl, need(c->h_counts[1]), 0, c->stream);
                    restart = true;
                }
                if (c->h_counts[2] > c->cap_hs) {
                    grow_keep(c->d_hs, c->cap_hs, need(c->h_counts[2]), 0, c->stream);
                    restart = true;
                }
                for (int k = 0; k < 3; k++) done[k] = c->h_counts[k];
            }
            if (restart) {
                if (c->prof) { c->pf_restarts++; c->pf_list_ovf++; }
                break;
            }
        }
    }
    }
    /* the cofactor filter: marks (pad = 1) the survivors that
     * check_leftover_norm() rejects, so that the CPU skips them */
    if (want_out && cof && cof->bits && done[0]) {
        pf_begin();
        uint32_t const nkeys = done[1] + done[2];
        cudaStream_t const st = c->stream;
        uint64_t * keys = nullptr, * keys2 = nullptr;
        void * cub = nullptr;
        DSCRATCH(keys, (nkeys + 1) * sizeof(uint64_t), st);
        DSCRATCH(keys2, (nkeys + 1) * sizeof(uint64_t), st);
        if (nkeys)
            lsg_hit_keys<<<(nkeys + 255) / 256, 256, 0, st>>>(
                    c->d_hl, done[1], c->d_hs, done[2], keys);
        size_t need = 0;
        CK(cub::DeviceRadixSort::SortKeys(nullptr, need, keys, keys2,
                    (int) nkeys, 0, 64, st));
        DSCRATCH(cub, need, st);
        if (nkeys)
            CK(cub::DeviceRadixSort::SortKeys(cub, need, keys, keys2,
                        (int) nkeys, 0, 64, st));
        DSCRATCH_FREE(cub, st);
        DSCRATCH_FREE(keys, st);
        lsg_cofilter P = *cof;
        for (int side = 0; side < 2; side++) {
            if (cof->td_version != c->td_version) {
                grow(c->d_td[side], c->cap_td[side], cof->s[side].ntd + 1);
                if (cof->s[side].ntd)
                    CK(cudaMemcpyAsync(c->d_td[side], cof->s[side].td,
                                cof->s[side].ntd * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st));
            }
            P.s[side].td = c->d_td[side];
        }
        c->td_version = cof->td_version;
        lsg_cofilter_launch(st, P, c->d_surv, done[0], keys2,
                nkeys, logI);
        CK(cudaGetLastError());
        DSCRATCH_FREE(keys2, st);

        /* keep only the survivors not rejected, and their hits */
        uint32_t const ns = done[0];
        uint64_t * skeys = nullptr, * skeys2 = nullptr;
        lsg_hit_large * hl2 = nullptr;
        lsg_hit_small * hs2 = nullptr;
        DSCRATCH(skeys, (ns + 1) * sizeof(uint64_t), st);
        DSCRATCH(skeys2, (ns + 1) * sizeof(uint64_t), st);
        DSCRATCH(hl2, (done[1] + 1) * sizeof(lsg_hit_large), st);
        DSCRATCH(hs2, (done[2] + 1) * sizeof(lsg_hit_small), st);
        if (!c->d_kcounts) {
            DMALLOC(c->d_kcounts, 4 * sizeof(uint32_t));
            CK(cudaMallocHost(&c->h_kcounts, 4 * sizeof(uint32_t)));
        }
        CK(cudaMemsetAsync(c->d_kcounts, 0, 4 * sizeof(uint32_t), st));
        lsg_pack_kept<<<(ns + 255) / 256, 256, 0, st>>>(c->d_surv, ns,
                skeys, c->d_kcounts);
        need = 0;
        CK(cub::DeviceRadixSort::SortKeys(nullptr, need, skeys, skeys2,
                    (int) ns, 0, 64, st));
        DSCRATCH(cub, need, st);
        CK(cub::DeviceRadixSort::SortKeys(cub, need, skeys, skeys2,
                    (int) ns, 0, 64, st));
        DSCRATCH_FREE(cub, st);
        DSCRATCH_FREE(skeys, st);
        lsg_unpack_kept<<<(ns + 255) / 256, 256, 0, st>>>(skeys2,
                c->d_kcounts, c->d_surv);
        if (done[1])
            lsg_keep_hits<<<(done[1] + 255) / 256, 256, 0, st>>>(c->d_hl,
                    done[1], skeys2, c->d_kcounts, hl2, c->d_kcounts + 1);
        if (done[2])
            lsg_keep_hits<<<(done[2] + 255) / 256, 256, 0, st>>>(c->d_hs,
                    done[2], skeys2, c->d_kcounts, hs2, c->d_kcounts + 2);
        CK(cudaGetLastError());
        DSCRATCH_FREE(skeys2, st);
        CK(cudaMemcpyAsync(c->h_kcounts, c->d_kcounts, 3 * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, st));
        lsg_wait(c);
        c->last_rejected = done[0] - c->h_kcounts[0];
        done[0] = c->h_kcounts[0];
        done[1] = c->h_kcounts[1];
        done[2] = c->h_kcounts[2];
        /* the kept hits back in place (fewer than were there) */
        if (done[1])
            CK(cudaMemcpyAsync(c->d_hl, hl2, done[1] * sizeof(lsg_hit_large),
                        cudaMemcpyDeviceToDevice, st));
        if (done[2])
            CK(cudaMemcpyAsync(c->d_hs, hs2, done[2] * sizeof(lsg_hit_small),
                        cudaMemcpyDeviceToDevice, st));
        DSCRATCH_FREE(hl2, st);
        DSCRATCH_FREE(hs2, st);
        pf_end(lsg_ctx::PF_COFILT);
    }
    /* the copies below are ordered after the kernels on the stream */
    CK(cudaEventRecord(e1, c->stream));

    if (want_out) {
        pf_begin();
        uint32_t const nsurv = done[0], nl = done[1], ns = done[2];
        grow_host(c->h_surv, c->cap_h_surv, nsurv + 1);
        grow_host(c->h_hl, c->cap_h_hl, nl + 1);
        grow_host(c->h_hs, c->cap_h_hs, ns + 1);
        if (nsurv) CK(cudaMemcpyAsync(c->h_surv, c->d_surv, nsurv * sizeof(lsg_survivor),
                    cudaMemcpyDeviceToHost, c->stream));
        if (nl) CK(cudaMemcpyAsync(c->h_hl, c->d_hl, nl * sizeof(lsg_hit_large),
                    cudaMemcpyDeviceToHost, c->stream));
        if (ns) CK(cudaMemcpyAsync(c->h_hs, c->d_hs, ns * sizeof(lsg_hit_small),
                    cudaMemcpyDeviceToHost, c->stream));
        out->surv = c->h_surv; out->nsurv = nsurv;
        out->nrejected = c->last_rejected;
        out->large = c->h_hl; out->nlarge = nl;
        out->small = c->h_hs; out->nsmall = ns;
        pf_end(lsg_ctx::PF_D2H);
    }

    lsg_wait(c);
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (pe0) cudaEventDestroy(pe0);
    if (pe1) cudaEventDestroy(pe1);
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
