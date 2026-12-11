/* Device side of lingen's binary basecase (see lingen_gpu_basecase.hpp).
 *
 * Two execution paths depending on b = m + n:
 *   - b <= 512 (fast bit-packed 4-bit M4RI path):
 *     pi (DX x bb x b uint64_t, column-major by 64-bit column) and E (L x mb x b uint64_t)
 *     stay bit-packed (1 bit/entry, double-buffered) in L2 cache (~2.7 MB total at b=256).
 *     Each step t is just 3 tiny fused kernels with zero cuBLAS launches and zero byte
 *     pack/unpack:
 *       1. bc_k_build_M_bp: 1 block inverts L_top, computes L_bot * L_top^-1, and permutes
 *          columns by sigma^-1 into bit-packed M (b x bb uint64_t).
 *       2. bc_k_enext_bp: computes E_{t+1} after the step directly into bpack dEn via
 *          4-bit M4RI in shared memory, followed by async D2H + ev_next.
 *       3. bc_k_apply_shift_bp: applies M to all active pi_0..pi_{u-1} and E_{t+1}..E_{L-1}
 *          with fused row-shift into double-buffered pi_nxt / E_nxt.
 *   - b > 512 (INT8 tensor-core path for large m+n = 1024..4096):
 *     pi and E live as 0/1 int8_t bytes and use cublasGemmEx (INT8->INT32) for the large
 *     M * [pi | E] products. For m <= 512 (b <= 1024), L_top^-1 + L_bot*T_top + permute
 *     still uses the single-block bit-packed solver instead of 2*log2(m) tiny GEMMs.
 */

#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "lingen_gpu_basecase.hpp"

struct lingen_gpu_bc {
    unsigned int b, m, L, DX;
    bool bitpacked = false;     /* true when b <= 512 */
    /* Bit-packed double-buffered path (b <= 512) */
    uint64_t * pi_bp[2] = {nullptr, nullptr};  /* DX * bb * b uint64_t */
    uint64_t * E_bp[2]  = {nullptr, nullptr};  /* L * mb * b uint64_t */
    uint64_t * M_bp     = nullptr;             /* b * bb uint64_t */
    int pi_cur = 0, E_cur = 0;
    unsigned int last_u = 1;
    /* INT8 tensor-core path (b > 512) */
    int8_t * pi = nullptr;      /* b x DX*b */
    int8_t * E = nullptr;       /* b x L*m */
    int8_t * M = nullptr;       /* b x b */
    int32_t * Y = nullptr;      /* b x max(DX*b, L*m) */
    uint64_t * cells = nullptr; /* staging, b*b bits */
    int * flag = nullptr;
    cublasHandle_t h = nullptr;
    /* the pipelined step */
    cudaStream_t st = nullptr;
    cudaEvent_t ev_next = nullptr;
    uint64_t * hM = nullptr, * hEt = nullptr, * hEn = nullptr;   /* pinned host staging */
    uint64_t * dM = nullptr, * dEt = nullptr, * dEn = nullptr;   /* device staging (cells) */
    int8_t * En = nullptr;                                        /* E_{t+1} after the step, b x m bytes */
    int32_t * Yn = nullptr;                                       /* b x m */
    /* M built on the GPU (lingen_gpu_bc_step_L) */
    uint64_t * hL = nullptr; uint32_t * hSi = nullptr;           /* pinned: L (b x m bpack), sigma^-1 */
    uint64_t * dL = nullptr; uint32_t * dSi = nullptr;
    int8_t * Lb = nullptr;                                        /* b x m bytes */
    int8_t * Ta = nullptr, * Tb = nullptr, * Na = nullptr, * Nb = nullptr;   /* m x m bytes */
    int8_t * Tfull = nullptr;                                     /* b x b bytes */
    int32_t * Ym = nullptr;                                       /* b x m int32 */
    /* reuse across calls: capacities, and bulk staging for loading E and reading pi */
    unsigned int capL = 0, capDX = 0;
    uint64_t * dbulk = nullptr;
    size_t bulk_bytes = 0;
    /* single-DMA step staging buffer: [Lcells (b*m/8) | Et_post (b*m/8) | sigma_inv (b*4)] */
    uint8_t * hStep = nullptr;
    uint8_t * dStep = nullptr;
    size_t step_off_Et = 0, step_off_Si = 0, step_bytes = 0;
    /* GPU PLE state (allocated lazily on first lingen_gpu_bc_ple call) */
    cudaStream_t st_ple = nullptr;
    uint64_t * dPleE = nullptr;
    uint32_t * dPlePrio = nullptr, * dPleD2P = nullptr, * dPleW = nullptr;
    uint32_t * dPleSteps = nullptr, * dPlePivs = nullptr;
    void * dPleState = nullptr;
    void * hPleState = nullptr;
    uint32_t * hPlePivs = nullptr;
    uint64_t * hPleE = nullptr;
    uint32_t * hPleInit = nullptr; /* [prio(b) | d2p(b) | w(b)] */
    uint32_t * dPleInit = nullptr;
    bool ple_ready = false;
};

/* ================================================================== bit-packed 4-bit M4RI kernels (b <= 512) */

/* Convert bpack cells (nk coefficients of b x (nw*64) bits) -> column-major X[(k0+kk)*nw + bj][r] */
__global__ void bc_k_bpack_to_bp(uint64_t * X, unsigned int k0, unsigned int nk, unsigned int b, unsigned int nw,
                                 const uint64_t * cells)
{
    unsigned int bb = b >> 6;
    size_t tot = (size_t) nk * nw * b;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    unsigned int r = (unsigned int) (idx % b);
    size_t col = idx / b;
    unsigned int bj = (unsigned int) (col % nw);
    unsigned int kk = (unsigned int) (col / nw);
    unsigned int bi = r >> 6, ri = r & 63u;
    size_t cidx = ((size_t) kk * bb * nw + (size_t) bi * nw + bj) * 64u + ri;
    X[((size_t) (k0 + kk) * nw + bj) * b + r] = cells[cidx];
}

/* Convert column-major X[(k0+kk)*nw + bj][r] -> bpack cells */
__global__ void bc_k_bp_to_bpack(uint64_t * cells, const uint64_t * X, unsigned int k0, unsigned int nk,
                                 unsigned int b, unsigned int nw)
{
    unsigned int bb = b >> 6;
    size_t tot = (size_t) nk * nw * b;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    unsigned int r = (unsigned int) (idx % b);
    size_t col = idx / b;
    unsigned int bj = (unsigned int) (col % nw);
    unsigned int kk = (unsigned int) (col / nw);
    unsigned int bi = r >> 6, ri = r & 63u;
    size_t cidx = ((size_t) kk * bb * nw + (size_t) bi * nw + bj) * 64u + ri;
    cells[cidx] = X[((size_t) (k0 + kk) * nw + bj) * b + r];
}

/* Convert bpack Mcells (b x b) -> row-major bit-packed M_bp[r * bb + bj] */
__global__ void bc_k_Mcells_to_bp(uint64_t * M_bp, const uint64_t * Mcells, unsigned int b)
{
    unsigned int bb = b >> 6;
    size_t tot = (size_t) b * bb;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    unsigned int r = (unsigned int) (idx / bb);
    unsigned int bj = (unsigned int) (idx % bb);
    M_bp[idx] = Mcells[((size_t) (r >> 6) * bb + bj) * 64u + (r & 63u)];
}

/* Convert row-major bit-packed M_bp[r * bb + bj] -> bpack Mcells (for checks) */
__global__ void bc_k_Mbp_to_cells(uint64_t * Mcells, const uint64_t * M_bp, unsigned int b)
{
    unsigned int bb = b >> 6;
    size_t tot = (size_t) b * bb;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    unsigned int r = (unsigned int) (idx / bb);
    unsigned int bj = (unsigned int) (idx % bb);
    Mcells[((size_t) (r >> 6) * bb + bj) * 64u + (r & 63u)] = M_bp[idx];
}

/* Single-block fused solver for b <= 1024, m <= 512 (1 thread per row i = 0..b-1):
 *   1. Reads L (b x m bpack) into registers.
 *   2. Computes T_top = L_top^-1 AND T_bot = L_bot * T_top in ONE O(m) loop (L is read-only!).
 *   3. Permutes columns by sigma^-1: M[i][k] = Tfull[i][sinv[k]].
 *   4. Writes bit-packed M_bp[i * bb + bw] (and optionally byte-expanded M_bytes if non-null). */
__global__ void bc_k_build_M_bp(uint64_t * M_bp, int8_t * M_bytes, const uint64_t * dL, const uint32_t * sinv,
                                unsigned int b, unsigned int m)
{
    __shared__ uint64_t piv[8];
    __shared__ uint32_t s_sinv[1024];
    unsigned int i = threadIdx.x;
    if (i >= b) return;
    s_sinv[i] = sinv[i];

    unsigned int mb = m >> 6;
    unsigned int bb = b >> 6;
    unsigned int bi = i >> 6, ri = i & 63u;

    uint64_t lv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t tv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned int w = 0 ; w < mb ; w++) {
        uint64_t v = dL[((size_t) bi * mb + w) * 64u + ri];
        if (i < m) {
            unsigned int c0 = w << 6;
            if (c0 >= i) v = 0ULL;
            else if (c0 + 64u > i) v &= (1ULL << (i - c0)) - 1ULL;
        }
        lv[w] = v;
    }
    if (i < m) tv[i >> 6] = 1ULL << (i & 63u);

    __syncthreads();
    for (unsigned int j = 0 ; j < m ; j++) {
        if (i == j) {
            for (unsigned int w = 0 ; w < mb ; w++) piv[w] = tv[w];
        }
        __syncthreads();
        if (i > j && ((lv[j >> 6] >> (j & 63u)) & 1ULL)) {
            for (unsigned int w = 0 ; w < mb ; w++) tv[w] ^= piv[w];
        }
        __syncthreads();
    }

    /* Assemble row i of M[i][k] = Tfull[i][s_sinv[k]] */
    for (unsigned int bw = 0 ; bw < bb ; bw++) {
        uint64_t mw = 0ULL;
        unsigned int k0 = bw << 6;
        for (unsigned int bit = 0 ; bit < 64u ; bit++) {
            unsigned int c = s_sinv[k0 + bit];
            uint64_t v = (c < m) ? ((tv[c >> 6] >> (c & 63u)) & 1ULL) : (uint64_t) (c == i);
            mw |= v << bit;
            if (M_bytes) M_bytes[(size_t) i * b + k0 + bit] = (int8_t) v;
        }
        if (M_bp) M_bp[(size_t) i * bb + bw] = mw;
    }
}

/* Helper: load 1 uint64_t column (b rows) into 4-bit M4RI tables T[b/4][16] in shared memory,
 * and evaluate row r of (M_bp * col) over GF(2). Requires blockDim.x == b (b <= 512). */
__device__ __forceinline__ uint64_t m4ri_col_mul(const uint64_t * M_bp, const uint64_t * shX,
                                                 uint64_t * shT, unsigned int b, unsigned int r)
{
    /* Build 16-entry XOR table for each 4-row group in parallel across all b threads
     * (4 threads per group: sub = 0..3 fills entries 4*sub .. 4*sub+3) */
    unsigned int g = r >> 2;
    unsigned int sub = r & 3u;
    uint64_t a0 = shX[g * 4u + 0u];
    uint64_t a1 = shX[g * 4u + 1u];
    uint64_t a2 = shX[g * 4u + 2u];
    uint64_t a3 = shX[g * 4u + 3u];
    uint64_t base = ((sub & 1u) ? a2 : 0ULL) ^ ((sub & 2u) ? a3 : 0ULL);
    uint64_t * tg = shT + (size_t) g * 16u + (size_t) sub * 4u;
    tg[0] = base;
    tg[1] = base ^ a0;
    tg[2] = base ^ a1;
    tg[3] = base ^ a0 ^ a1;
    __syncthreads();

    unsigned int bb = b >> 6;
    const uint64_t * mrow = M_bp + (size_t) r * bb;
    uint64_t acc = 0ULL;
    for (unsigned int w = 0 ; w < bb ; w++) {
        uint64_t mw = mrow[w];
        unsigned int g0 = w << 4;
#pragma unroll
        for (unsigned int nib = 0 ; nib < 16u ; nib++) {
            acc ^= shT[((size_t) (g0 + nib) << 4) | ((mw >> (nib * 4u)) & 15u)];
        }
    }
    return acc;
}

/* Compute E_{t+1} after step t directly into bpack dEn:
 *   r < ps  -> row r of Et_post (dEt, bpack)
 *   r >= ps -> row r of M * E_cur[t + 1] (4-bit M4RI)
 * Grid: mb blocks of b threads. Shared mem: (b + (b/4)*16) * 8 = 5 * b * 8 bytes (10 KB at b=256). */
__global__ void bc_k_enext_bp(uint64_t * dEn, const uint64_t * M_bp, const uint64_t * E_cur,
                              const uint64_t * dEt, unsigned int b, unsigned int mb,
                              unsigned int t, unsigned int ps)
{
    extern __shared__ uint64_t shm[];
    uint64_t * shX = shm;
    uint64_t * shT = shm + b;
    unsigned int bj = blockIdx.x;
    unsigned int r = threadIdx.x;
    shX[r] = E_cur[((size_t) (t + 1u) * mb + bj) * b + r];
    __syncthreads();
    uint64_t val = m4ri_col_mul(M_bp, shX, shT, b, r);
    unsigned int bi = r >> 6, ri = r & 63u;
    size_t cidx = ((size_t) bi * mb + bj) * 64u + ri;
    if (r < ps) val = dEt[cidx];
    dEn[cidx] = val;
}

/* Fused M * [pi_0..pi_{u-1} | E_{t+1}..E_{L-1}] + row shift + shift_fix in ONE kernel launch!
 * Grid: (u * bb + nE * mb) blocks of b threads, where nE = (t + 1 < L) ? (L - t - 1) : 0. */
__global__ void bc_k_apply_shift_bp(uint64_t * pi_nxt, const uint64_t * pi_cur,
                                    uint64_t * E_nxt, const uint64_t * E_cur,
                                    const uint64_t * M_bp, const uint64_t * dEt,
                                    unsigned int b, unsigned int bb, unsigned int mb,
                                    unsigned int u, unsigned int DX, unsigned int t, unsigned int L,
                                    unsigned int ps)
{
    extern __shared__ uint64_t shm[];
    uint64_t * shX = shm;
    uint64_t * shT = shm + b;
    unsigned int r = threadIdx.x;
    unsigned int npi_blks = u * bb;
    unsigned int blk = blockIdx.x;

    if (blk < npi_blks) {
        unsigned int d = blk / bb;
        unsigned int bj = blk % bb;
        shX[r] = pi_cur[((size_t) d * bb + bj) * b + r];
        __syncthreads();
        uint64_t val = m4ri_col_mul(M_bp, shX, shT, b, r);
        if (r < ps) {
            if (d + 1u < DX) pi_nxt[((size_t) (d + 1u) * bb + bj) * b + r] = val;
            if (d == 0u)     pi_nxt[(size_t) bj * b + r] = 0ULL;
        } else {
            pi_nxt[((size_t) d * bb + bj) * b + r] = val;
            /* Clear newly exposed upper-row slice at coefficient u (double-buffer hygiene) */
            if (ps && d + 1u == u && u < DX) pi_nxt[((size_t) u * bb + bj) * b + r] = 0ULL;
        }
    } else {
        unsigned int eblk = blk - npi_blks;
        unsigned int d = t + 1u + eblk / mb;
        unsigned int bj = eblk % mb;
        shX[r] = E_cur[((size_t) d * mb + bj) * b + r];
        __syncthreads();
        uint64_t val = m4ri_col_mul(M_bp, shX, shT, b, r);
        if (r < ps) {
            if (d + 1u < L) E_nxt[((size_t) (d + 1u) * mb + bj) * b + r] = val;
            if (d == t + 1u) {
                unsigned int bi = r >> 6, ri = r & 63u;
                E_nxt[((size_t) (t + 1u) * mb + bj) * b + r] = dEt[((size_t) bi * mb + bj) * 64u + ri];
            }
        } else {
            E_nxt[((size_t) d * mb + bj) * b + r] = val;
        }
    }
}

/* Highest non-zero coefficient k < u_lim of bit-packed pi_cur */
__global__ void bc_k_highest_bp(int * hi, const uint64_t * pi_cur, unsigned int b, unsigned int bb, unsigned int u_lim)
{
    size_t per = (size_t) bb * b;
    size_t tot = (size_t) u_lim * per;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    if (pi_cur[idx]) atomicMax(hi, (int) (idx / per));
}

__global__ void bc_k_nonzero_bp(int * flag, const uint64_t * pi_cur, unsigned int k, unsigned int b, unsigned int bb)
{
    size_t per = (size_t) bb * b;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= per) return;
    if (pi_cur[(size_t) k * per + idx]) *flag = 1;
}

/* ================================================================== INT8 tensor-core kernels (b > 512) */

__global__ void bc_k_merge_rows(int8_t * dst, const int8_t * E, size_t ldE, size_t col_t, unsigned int m, unsigned int ps)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) ps * m;
    if (idx >= tot) return;
    size_t r = idx / m, c = idx % m;
    dst[r * m + c] = E[r * ldE + col_t + c];
}

__global__ void bc_k_N_init(int8_t * N, int8_t * T, const int8_t * L, unsigned int m)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) m * m) return;
    unsigned int i = idx / m, j = idx % m;
    int8_t v = j < i ? L[(size_t) i * m + j] : 0;
    N[idx] = v;
    T[idx] = v | (i == j);
}

__global__ void bc_k_par_add(int8_t * dst, const int32_t * Y, const int8_t * add, size_t n)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int8_t v = (int8_t) (Y[idx] & 1);
    if (add) v ^= add[idx];
    dst[idx] = v;
}

__global__ void bc_k_Tfull(int8_t * Tf, const int8_t * Ttop, const int32_t * Ybot, unsigned int b, unsigned int m)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) b * b) return;
    unsigned int i = idx / b, j = idx % b;
    int8_t v;
    if (j >= m) v = (i == j);
    else if (i < m) v = Ttop[(size_t) i * m + j];
    else v = (int8_t) (Ybot[(size_t) (i - m) * m + j] & 1);
    Tf[idx] = v;
}

__global__ void bc_k_perm_cols(int8_t * M, const int8_t * T, const uint32_t * sinv, unsigned int b)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) b * b) return;
    unsigned int i = idx / b, k = idx % b;
    M[idx] = T[(size_t) i * b + sinv[k]];
}

__global__ void bc_k_highest(int * hi, const int8_t * pi, size_t ld, unsigned int b, unsigned int DX)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) b * DX * b;
    if (idx >= tot) return;
    if (pi[(idx / ((size_t) DX * b)) * ld + idx % ((size_t) DX * b)]) atomicMax(hi, (int) ((idx % ((size_t) DX * b)) / b));
}

__global__ void bc_k_expand(int8_t * dst, size_t ld, size_t col0, unsigned int b, unsigned int w, unsigned int nk,
                            const uint64_t * cells)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) nk * b * w;
    if (idx >= tot) return;
    unsigned int c = idx % w; size_t rest = idx / w; unsigned int r = rest % b; unsigned int kk = rest / b;
    unsigned int nbw = w / 64;
    const uint64_t * cell = cells + (size_t) kk * (b / 64) * nbw * 64 + ((size_t) (r / 64) * nbw + c / 64) * 64;
    dst[(size_t) r * ld + col0 + (size_t) kk * w + c] = (cell[r % 64] >> (c % 64)) & 1;
}

__global__ void bc_k_pack(uint64_t * cells, const int8_t * src, size_t ld, size_t col0, unsigned int b, unsigned int w)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int nbw = w / 64;
    size_t tot = (size_t) b * nbw;
    if (idx >= tot) return;
    unsigned int r = idx / nbw, bj = idx % nbw;
    const int8_t * s = src + (size_t) r * ld + col0 + (size_t) bj * 64;
    uint64_t x = 0;
    for (int j = 0 ; j < 64 ; j++) x |= (uint64_t) (s[j] & 1) << j;
    cells[((size_t) (r / 64) * nbw + bj) * 64 + r % 64] = x;
}

__global__ void bc_k_pack_n(uint64_t * cells, const int8_t * src, size_t ld, size_t col0, unsigned int b, unsigned int w,
                            unsigned int nk)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int nbw = w / 64;
    size_t per = (size_t) b * nbw;
    size_t tot = per * nk;
    if (idx >= tot) return;
    unsigned int kk = idx / per; size_t rest = idx % per;
    unsigned int r = rest / nbw, bj = rest % nbw;
    const int8_t * s = src + (size_t) r * ld + col0 + (size_t) kk * w + (size_t) bj * 64;
    uint64_t x = 0;
    for (int j = 0 ; j < 64 ; j++) x |= (uint64_t) (s[j] & 1) << j;
    cells[(size_t) kk * (b / 64) * nbw * 64 + ((size_t) (r / 64) * nbw + bj) * 64 + r % 64] = x;
}

__global__ void bc_k_parity(int8_t * dst, size_t ld, size_t col0, const int32_t * Y, unsigned int b, size_t n)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) b * n;
    if (idx >= tot) return;
    size_t r = idx / n, c = idx % n;
    dst[r * ld + col0 + c] = (int8_t) (Y[idx] & 1);
}

__global__ void bc_k_parity_shift(int8_t * dst, size_t ld, size_t col0, const int32_t * Y, unsigned int b, size_t n,
                                  unsigned int w, unsigned int ps, size_t colmax)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n / 4;
    if (idx >= (size_t) b * n4) return;
    size_t r = idx / n4, c = (idx % n4) * 4;
    size_t col = col0 + c + (r < ps ? w : 0);
    if (col >= colmax) return;
    int4 y = reinterpret_cast<const int4 *>(Y)[idx];
    char4 v = make_char4((char) (y.x & 1), (char) (y.y & 1), (char) (y.z & 1), (char) (y.w & 1));
    *reinterpret_cast<char4 *>(dst + r * ld + col) = v;
}

__global__ void bc_k_shift_fix(int8_t * pi, size_t ldP, unsigned int b, int8_t * E, size_t ldE, unsigned int m,
                               unsigned int t, unsigned int ps, int have_next)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t wmax = b > m ? b : m;
    if (idx >= (size_t) ps * wmax) return;
    size_t r = idx / wmax, c = idx % wmax;
    if (c < b) pi[r * ldP + c] = 0;
    if (c < m) {
        int8_t * e = E + r * ldE + (size_t) t * m + c;
        if (have_next) e[m] = e[0];
        e[0] = 0;
    }
}

__global__ void bc_k_shift(int8_t * X, size_t ld, unsigned int w, unsigned int ps, unsigned int dlo, unsigned int dhi)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) ps * w;
    if (idx >= tot) return;
    size_t r = idx / w, c = idx % w;
    int8_t * row = X + r * ld + c;
    for (unsigned int d = dhi ; d-- > dlo ; )
        row[(size_t) (d + 1) * w] = row[(size_t) d * w];
    row[(size_t) dlo * w] = 0;
}

__global__ void bc_k_nonzero(int * flag, const int8_t * X, size_t ld, size_t col0, unsigned int b, unsigned int w)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) b * w;
    if (idx >= tot) return;
    if (X[(idx / w) * ld + col0 + idx % w]) *flag = 1;
}

/* ================================================================== lifecycle & interface */

static inline unsigned int nblk(size_t n) { return (unsigned int) ((n + 255) / 256); }

static void bc_free(lingen_gpu_bc * g);

static lingen_gpu_bc * bc_alloc(unsigned int b, unsigned int m, unsigned int L, unsigned int DX)
{
    const char * e = getenv("CADO_LINGEN_GPU");
    if (e && *e && atoi(e) == 0) return nullptr;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { cudaGetLastError(); return nullptr; }
    const char * d = getenv("CADO_LINGEN_GPU_DEVICE");
    if (cudaSetDevice((d && *d) ? atoi(d) % ndev : 0) != cudaSuccess) return nullptr;
    if (b % 64 || m % 64) return nullptr;
    auto * g = new lingen_gpu_bc;
    g->b = b; g->m = m; g->L = L; g->DX = DX;
    {
        const char * bp_env = getenv("CADO_LINGEN_GPU_BASECASE_BP");
        bool want_bp = !(bp_env && *bp_env && atoi(bp_env) == 0);
        g->bitpacked = want_bp && (b <= 512 && m <= 512);
    }
    g->capL = L; g->capDX = DX;
    g->bulk_bytes = std::max((size_t) L * b * m, (size_t) DX * b * b) / 8;
    size_t bm_bytes = (size_t) b * m / 8;
    g->step_off_Et = bm_bytes;
    g->step_off_Si = 2 * bm_bytes;
    g->step_bytes  = 2 * bm_bytes + (size_t) b * 4;

    bool ok = cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking) == cudaSuccess
           && cudaEventCreateWithFlags(&g->ev_next, cudaEventDisableTiming) == cudaSuccess
           && cudaMalloc(&g->cells, (size_t) b * b / 8) == cudaSuccess
           && cudaMalloc(&g->flag, sizeof(int)) == cudaSuccess
           && cudaMallocHost(&g->hM, (size_t) b * b / 8) == cudaSuccess
           && cudaMallocHost(&g->hEt, bm_bytes) == cudaSuccess
           && cudaMallocHost(&g->hEn, bm_bytes) == cudaSuccess
           && cudaMalloc(&g->dM, (size_t) b * b / 8) == cudaSuccess
           && cudaMalloc(&g->dEt, bm_bytes) == cudaSuccess
           && cudaMalloc(&g->dEn, bm_bytes) == cudaSuccess
           && cudaMallocHost(&g->hStep, g->step_bytes) == cudaSuccess
           && cudaMalloc(&g->dStep, g->step_bytes) == cudaSuccess
           && cudaMalloc(&g->dbulk, g->bulk_bytes) == cudaSuccess;

    if (g->bitpacked) {
        size_t pi_bytes = (size_t) DX * (b >> 6) * b * 8;
        size_t E_bytes  = (size_t) L * (m >> 6) * b * 8;
        size_t M_bytes  = (size_t) b * (b >> 6) * 8;
        ok = ok && cudaMalloc(&g->pi_bp[0], pi_bytes) == cudaSuccess
                && cudaMalloc(&g->pi_bp[1], pi_bytes) == cudaSuccess
                && cudaMalloc(&g->E_bp[0], E_bytes) == cudaSuccess
                && cudaMalloc(&g->E_bp[1], E_bytes) == cudaSuccess
                && cudaMalloc(&g->M_bp, M_bytes) == cudaSuccess;
    } else {
        size_t wmax = std::max((size_t) DX * b, (size_t) L * m);
        ok = ok && cudaMalloc(&g->pi, (size_t) b * DX * b) == cudaSuccess
                && cudaMalloc(&g->E, (size_t) b * L * m) == cudaSuccess
                && cudaMalloc(&g->M, (size_t) b * b) == cudaSuccess
                && cudaMalloc(&g->Y, (size_t) b * wmax * 4) == cudaSuccess
                && cublasCreate(&g->h) == CUBLAS_STATUS_SUCCESS
                && cublasSetStream(g->h, g->st) == CUBLAS_STATUS_SUCCESS
                && cudaMalloc(&g->En, (size_t) b * m) == cudaSuccess
                && cudaMalloc(&g->Yn, (size_t) b * m * 4) == cudaSuccess
                && cudaMalloc(&g->Lb, (size_t) b * m) == cudaSuccess
                && cudaMalloc(&g->Ta, (size_t) m * m) == cudaSuccess
                && cudaMalloc(&g->Tb, (size_t) m * m) == cudaSuccess
                && cudaMalloc(&g->Na, (size_t) m * m) == cudaSuccess
                && cudaMalloc(&g->Nb, (size_t) m * m) == cudaSuccess
                && cudaMalloc(&g->Tfull, (size_t) b * b) == cudaSuccess
                && cudaMalloc(&g->Ym, (size_t) b * m * 4) == cudaSuccess;
    }
    if (!ok) { cudaGetLastError(); bc_free(g); return nullptr; }
    return g;
}

static lingen_gpu_bc * g_cached = nullptr;
static void bc_release_cached() { bc_free(g_cached); g_cached = nullptr; }

lingen_gpu_bc * lingen_gpu_bc_create(unsigned int b, unsigned int m, unsigned int L, unsigned int DX)
{
    lingen_gpu_bc * g = g_cached;
    g_cached = nullptr;
    if (g && (g->b != b || g->m != m || L > g->capL || DX > g->capDX)) { bc_free(g); g = nullptr; }
    if (!g) {
        static bool registered = false;
        if (!registered) { atexit(bc_release_cached); registered = true; }
        g = bc_alloc(b, m, L + L / 8, DX + 64);
        if (!g) g = bc_alloc(b, m, L, DX);
        if (!g) return nullptr;
    }
    g->L = L; g->DX = DX;
    g->pi_cur = 0; g->E_cur = 0; g->last_u = 1;
    if (g->bitpacked) {
        cudaMemsetAsync(g->pi_bp[0], 0, (size_t) DX * (b >> 6) * b * 8, g->st);
    } else {
        cudaMemsetAsync(g->pi, 0, (size_t) b * DX * b, g->st);
    }
    return g;
}

void lingen_gpu_bc_destroy(lingen_gpu_bc * g)
{
    if (!g) return;
    cudaStreamSynchronize(g->st);
    if (g_cached) bc_free(g_cached);
    g_cached = g;
}

static void bc_free(lingen_gpu_bc * g)
{
    if (!g) return;
    if (g->st) cudaStreamSynchronize(g->st);
    cudaFree(g->pi_bp[0]); cudaFree(g->pi_bp[1]);
    cudaFree(g->E_bp[0]); cudaFree(g->E_bp[1]);
    cudaFree(g->M_bp);
    cudaFree(g->pi); cudaFree(g->E); cudaFree(g->M); cudaFree(g->Y); cudaFree(g->cells); cudaFree(g->flag);
    cudaFree(g->dM); cudaFree(g->dEt); cudaFree(g->dEn); cudaFree(g->En); cudaFree(g->Yn);
    cudaFreeHost(g->hM); cudaFreeHost(g->hEt); cudaFreeHost(g->hEn); cudaFree(g->dbulk);
    cudaFreeHost(g->hStep); cudaFree(g->dStep);
    cudaFree(g->dPleE); cudaFree(g->dPleSteps); cudaFree(g->dPlePivs);
    cudaFree(g->dPleState); cudaFreeHost(g->hPleState); cudaFreeHost(g->hPlePivs);
    cudaFreeHost(g->hPleE); cudaFreeHost(g->hPleInit); cudaFree(g->dPleInit);
    if (g->st_ple) cudaStreamDestroy(g->st_ple);
    cudaFreeHost(g->hL); cudaFreeHost(g->hSi); cudaFree(g->dL); cudaFree(g->dSi); cudaFree(g->Lb);
    cudaFree(g->Ta); cudaFree(g->Tb); cudaFree(g->Na); cudaFree(g->Nb); cudaFree(g->Tfull); cudaFree(g->Ym);
    if (g->ev_next) cudaEventDestroy(g->ev_next);
    if (g->st) cudaStreamDestroy(g->st);
    if (g->h) cublasDestroy(g->h);
    delete g;
}

bool lingen_gpu_bc_load(lingen_gpu_bc * g, int seg, unsigned int k0, unsigned int nk, const uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ncell_words = (size_t) g->b * w / 64;
    if (g->bitpacked) {
        unsigned int nw = w >> 6;
        uint64_t * X = seg ? g->E_bp[g->E_cur] : g->pi_bp[g->pi_cur];
        size_t bytes = (size_t) nk * ncell_words * 8;
        if (bytes <= g->bulk_bytes) {
            if (cudaMemcpyAsync(g->dbulk, cells, bytes, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
            bc_k_bpack_to_bp<<<nblk((size_t) nk * nw * g->b), 256, 0, g->st>>>(X, k0, nk, g->b, nw, g->dbulk);
            return cudaStreamSynchronize(g->st) == cudaSuccess;
        }
        unsigned int per = (unsigned int) std::max<size_t>(1, ((size_t) g->b * g->b / 64) / ncell_words);
        for (unsigned int k = 0 ; k < nk ; k += per) {
            unsigned int n = std::min(per, nk - k);
            if (cudaMemcpyAsync(g->cells, cells + (size_t) k * ncell_words, n * ncell_words * 8,
                                cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
            bc_k_bpack_to_bp<<<nblk((size_t) n * nw * g->b), 256, 0, g->st>>>(X, k0 + k, n, g->b, nw, g->cells);
            if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    int8_t * X = seg ? g->E : g->pi;
    if ((size_t) nk * ncell_words * 8 <= g->bulk_bytes) {
        if (cudaMemcpyAsync(g->dbulk, cells, (size_t) nk * ncell_words * 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess)
            return false;
        size_t tot = (size_t) nk * g->b * w;
        bc_k_expand<<<nblk(tot), 256, 0, g->st>>>(X, ld, (size_t) k0 * w, g->b, w, nk, g->dbulk);
        return cudaStreamSynchronize(g->st) == cudaSuccess;
    }
    unsigned int per = (unsigned int) std::max<size_t>(1, ((size_t) g->b * g->b / 64) / ncell_words);
    for (unsigned int k = 0 ; k < nk ; k += per) {
        unsigned int n = std::min(per, nk - k);
        if (cudaMemcpyAsync(g->cells, cells + (size_t) k * ncell_words, n * ncell_words * 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess)
            return false;
        size_t tot = (size_t) n * g->b * w;
        bc_k_expand<<<nblk(tot), 256, 0, g->st>>>(X, ld, (size_t) (k0 + k) * w, g->b, w, n, g->cells);
        if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_get(lingen_gpu_bc * g, int seg, unsigned int k, uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    if (g->bitpacked) {
        unsigned int nw = w >> 6;
        const uint64_t * X = seg ? g->E_bp[g->E_cur] : g->pi_bp[g->pi_cur];
        bc_k_bp_to_bpack<<<nblk((size_t) nw * g->b), 256, 0, g->st>>>(g->cells, X, k, 1, g->b, nw);
        if (cudaMemcpyAsync(cells, g->cells, (size_t) g->b * w / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
        return cudaStreamSynchronize(g->st) == cudaSuccess;
    }
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    const int8_t * X = seg ? g->E : g->pi;
    size_t tot = (size_t) g->b * (w / 64);
    bc_k_pack<<<nblk(tot), 256, 0, g->st>>>(g->cells, X, ld, (size_t) k * w, g->b, w);
    if (cudaMemcpyAsync(cells, g->cells, (size_t) g->b * w / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}

bool lingen_gpu_bc_apply(lingen_gpu_bc * g, const uint64_t * Mcells, unsigned int t, unsigned int pi_len)
{
    if (g->bitpacked) {
        unsigned int b = g->b, bb = b >> 6, mb = g->m >> 6;
        if (cudaMemcpyAsync(g->cells, Mcells, (size_t) b * b / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
        if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
        bc_k_Mcells_to_bp<<<nblk((size_t) b * bb), 256, 0, g->st>>>(g->M_bp, g->cells, b);
        unsigned int nE = t + 1 < g->L ? g->L - t - 1 : 0;
        unsigned int nblks = pi_len * bb + nE * mb;
        size_t shm = (size_t) (b + (b >> 2) * 16u) * sizeof(uint64_t);
        if (nblks) {
            bc_k_apply_shift_bp<<<nblks, b, shm, g->st>>>(
                    g->pi_bp[1 - g->pi_cur], g->pi_bp[g->pi_cur],
                    g->E_bp[1 - g->E_cur], g->E_bp[g->E_cur],
                    g->M_bp, g->dEt, b, bb, mb, pi_len, g->DX, t, g->L, 0);
            g->pi_cur = 1 - g->pi_cur;
            if (nE) g->E_cur = 1 - g->E_cur;
        }
        return cudaGetLastError() == cudaSuccess;
    }
    unsigned int b = g->b;
    if (cudaMemcpyAsync(g->cells, Mcells, (size_t) b * b / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    bc_k_expand<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->M, b, 0, b, b, 1, g->cells);
    int32_t one = 1, zero = 0;
    struct { int8_t * X; size_t ld; size_t col0; size_t n; } parts[2] = {
        { g->pi, (size_t) g->DX * b, 0, (size_t) pi_len * b },
        { g->E, (size_t) g->L * g->m, (size_t) (t + 1) * g->m, t + 1 < g->L ? (size_t) (g->L - t - 1) * g->m : 0 },
    };
    for (auto const & P : parts) {
        if (!P.n) continue;
        if (cublasGemmEx(g->h, CUBLAS_OP_N, CUBLAS_OP_N, (int) P.n, (int) b, (int) b, &one,
                    P.X + P.col0, CUDA_R_8I, (int) P.ld,
                    g->M, CUDA_R_8I, (int) b,
                    &zero, g->Y, CUDA_R_32I, (int) P.n,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        bc_k_parity<<<nblk((size_t) b * P.n), 256, 0, g->st>>>(P.X, P.ld, P.col0, g->Y, b, P.n);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_shift(lingen_gpu_bc * g, unsigned int ps, unsigned int t, unsigned int pi_len, int full)
{
    if (!ps) return true;
    if (g->bitpacked) return false; /* unused in pipelined path */
    unsigned int b = g->b;
    unsigned int dhi = pi_len - (full ? 1 : 0);
    bc_k_shift<<<nblk((size_t) ps * b), 256, 0, g->st>>>(g->pi, (size_t) g->DX * b, b, ps, 0, dhi);
    if (t + 1 < g->L)
        bc_k_shift<<<nblk((size_t) ps * g->m), 256, 0, g->st>>>(g->E, (size_t) g->L * g->m, g->m, ps, t, g->L - 1);
    else
        bc_k_shift<<<nblk((size_t) ps * g->m), 256, 0, g->st>>>(g->E, (size_t) g->L * g->m, g->m, ps, t, t);
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_pi_nonzero(lingen_gpu_bc * g, unsigned int k, bool & nz)
{
    unsigned int b = g->b;
    cudaMemsetAsync(g->flag, 0, sizeof(int), g->st);
    if (g->bitpacked) {
        bc_k_nonzero_bp<<<nblk((size_t) (b >> 6) * b), 256, 0, g->st>>>(g->flag, g->pi_bp[g->pi_cur], k, b, b >> 6);
    } else {
        bc_k_nonzero<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->flag, g->pi, (size_t) g->DX * b, (size_t) k * b, b, b);
    }
    int f = 0;
    if (cudaMemcpyAsync(&f, g->flag, sizeof(int), cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    nz = f != 0;
    return true;
}

static bool bc_step_rest(lingen_gpu_bc * g, unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext);

static bool bc_step_rest_bp(lingen_gpu_bc * g, unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext)
{
    (void) full;
    unsigned int b = g->b, bb = b >> 6, mb = g->m >> 6;
    bool have_next = t + 1 < g->L;
    size_t shm = (size_t) (b + (b >> 2) * 16u) * sizeof(uint64_t);

    if (have_next) {
        bc_k_enext_bp<<<mb, b, shm, g->st>>>(g->dEn, g->M_bp, g->E_bp[g->E_cur], g->dEt, b, mb, t, ps);
        if (cudaMemcpyAsync(g->hEn, g->dEn, (size_t) b * g->m / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess)
            return false;
        cudaEventRecord(g->ev_next, g->st);
    }

    unsigned int nE = have_next ? (g->L - t - 1u) : 0u;
    unsigned int nblks = u * bb + nE * mb;
    if (nblks) {
        bc_k_apply_shift_bp<<<nblks, b, shm, g->st>>>(
                g->pi_bp[1 - g->pi_cur], g->pi_bp[g->pi_cur],
                g->E_bp[1 - g->E_cur], g->E_bp[g->E_cur],
                g->M_bp, g->dEt, b, bb, mb, u, g->DX, t, g->L, ps);
        g->pi_cur = 1 - g->pi_cur;
        if (nE) g->E_cur = 1 - g->E_cur;
    }
    g->last_u = std::min(g->DX, u + (ps ? 1u : 0u));

    if (cudaGetLastError() != cudaSuccess) return false;
    if (have_next) {
        if (cudaEventSynchronize(g->ev_next) != cudaSuccess) return false;
        memcpy(Enext, g->hEn, (size_t) b * g->m / 8);
    }
    return true;
}

bool lingen_gpu_bc_step(lingen_gpu_bc * g, const uint64_t * Mcells, const uint64_t * Et_post,
                        unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext)
{
    unsigned int b = g->b, m = g->m;
    memcpy(g->hM, Mcells, (size_t) b * b / 8);
    memcpy(g->hEt, Et_post, (size_t) b * m / 8);
    if (cudaMemcpyAsync(g->dM, g->hM, (size_t) b * b / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    if (cudaMemcpyAsync(g->dEt, g->hEt, (size_t) b * m / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    if (g->bitpacked) {
        bc_k_Mcells_to_bp<<<nblk((size_t) b * (b >> 6)), 256, 0, g->st>>>(g->M_bp, g->dM, b);
        return bc_step_rest_bp(g, t, ps, u, full, Enext);
    }
    size_t ldE = (size_t) g->L * m;
    bc_k_expand<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->M, b, 0, b, b, 1, g->dM);
    bc_k_expand<<<nblk((size_t) b * m), 256, 0, g->st>>>(g->E, ldE, (size_t) t * m, b, m, 1, g->dEt);
    return bc_step_rest(g, t, ps, u, full, Enext);
}

static bool gemm8(lingen_gpu_bc * g, int32_t * C, int ldc, const int8_t * A, int lda, const int8_t * B, int ldb,
                  int r, int c, int k)
{
    int32_t one = 1, zero = 0;
    return cublasGemmEx(g->h, CUBLAS_OP_N, CUBLAS_OP_N, c, r, k, &one, B, CUDA_R_8I, ldb, A, CUDA_R_8I, lda,
                        &zero, C, CUDA_R_32I, ldc, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

bool lingen_gpu_bc_step_L(lingen_gpu_bc * g, const uint64_t * Lcells, const uint32_t * sigma_inv, const uint64_t * Et_post,
                          unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext)
{
    unsigned int b = g->b, m = g->m;
    size_t bm_bytes = (size_t) b * m / 8;
    /* Single contiguous pinned H2D DMA for (Lcells, Et_post, sigma_inv) */
    memcpy(g->hStep, Lcells, bm_bytes);
    memcpy(g->hStep + g->step_off_Et, Et_post, bm_bytes);
    memcpy(g->hStep + g->step_off_Si, sigma_inv, (size_t) b * 4);
    if (cudaMemcpyAsync(g->dStep, g->hStep, g->step_bytes, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    const uint64_t * dL  = reinterpret_cast<const uint64_t *>(g->dStep);
    const uint64_t * dEt = reinterpret_cast<const uint64_t *>(g->dStep + g->step_off_Et);
    const uint32_t * dSi = reinterpret_cast<const uint32_t *>(g->dStep + g->step_off_Si);

    if (g->bitpacked) {
        /* 1 block of b threads computes T_top = L_top^-1, T_bot = L_bot * T_top, and M = T P */
        bc_k_build_M_bp<<<1, b, 0, g->st>>>(g->M_bp, nullptr, dL, dSi, b, m);
        /* Point g->dEt temporarily? Pass dEt cleanly by copying pointer or using g->dEt = step view */
        uint64_t * saved_dEt = g->dEt;
        g->dEt = const_cast<uint64_t *>(dEt);
        bool ok = bc_step_rest_bp(g, t, ps, u, full, Enext);
        g->dEt = saved_dEt;
        return ok;
    }

    size_t ldE = (size_t) g->L * m;
    bc_k_expand<<<nblk((size_t) b * m), 256, 0, g->st>>>(g->E, ldE, (size_t) t * m, b, m, 1, dEt);
    if (b <= 1024 && m <= 512) {
        /* Single-block fused solver writing byte-expanded g->M directly (replaces 15+ GEMMs) */
        bc_k_build_M_bp<<<1, b, 0, g->st>>>(nullptr, g->M, dL, dSi, b, m);
        return bc_step_rest(g, t, ps, u, full, Enext);
    }

    /* Large m > 512: INT8 tensor-core (I+N)(I+N^2)... inversion */
    bc_k_expand<<<nblk((size_t) b * m), 256, 0, g->st>>>(g->Lb, m, 0, b, m, 1, dL);
    size_t mm = (size_t) m * m;
    bc_k_N_init<<<nblk(mm), 256, 0, g->st>>>(g->Na, g->Ta, g->Lb, m);
    int8_t * N = g->Na, * N2 = g->Nb, * T = g->Ta, * T2 = g->Tb;
    for (unsigned int e = 2 ; e < m ; e *= 2) {
        if (!gemm8(g, g->Ym, m, N, m, N, m, m, m, m)) return false;
        bc_k_par_add<<<nblk(mm), 256, 0, g->st>>>(N2, g->Ym, nullptr, mm);
        std::swap(N, N2);
        if (!gemm8(g, g->Ym, m, T, m, N, m, m, m, m)) return false;
        bc_k_par_add<<<nblk(mm), 256, 0, g->st>>>(T2, g->Ym, T, mm);
        std::swap(T, T2);
    }
    if (b > m && !gemm8(g, g->Ym, m, g->Lb + mm, m, T, m, b - m, m, m)) return false;
    bc_k_Tfull<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->Tfull, T, g->Ym, b, m);
    bc_k_perm_cols<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->M, g->Tfull, dSi, b);
    return bc_step_rest(g, t, ps, u, full, Enext);
}

bool lingen_gpu_bc_get_M(lingen_gpu_bc * g, uint64_t * Mcells)
{
    unsigned int b = g->b;
    if (g->bitpacked) {
        bc_k_Mbp_to_cells<<<nblk((size_t) b * (b >> 6)), 256, 0, g->st>>>(g->dM, g->M_bp, b);
    } else {
        bc_k_pack<<<nblk((size_t) b * (b / 64)), 256, 0, g->st>>>(g->dM, g->M, b, 0, b, b);
    }
    if (cudaMemcpyAsync(Mcells, g->dM, (size_t) b * b / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}

static bool bc_step_rest(lingen_gpu_bc * g, unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext)
{
    unsigned int b = g->b, m = g->m;
    size_t ldE = (size_t) g->L * m, ldP = (size_t) g->DX * b;
    int32_t one = 1, zero = 0;
    bool have_next = t + 1 < g->L;
    if (have_next) {
        if (cublasGemmEx(g->h, CUBLAS_OP_N, CUBLAS_OP_N, (int) m, (int) b, (int) b, &one,
                    g->E + (size_t) (t + 1) * m, CUDA_R_8I, (int) ldE, g->M, CUDA_R_8I, (int) b,
                    &zero, g->Yn, CUDA_R_32I, (int) m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        bc_k_parity<<<nblk((size_t) b * m), 256, 0, g->st>>>(g->En, m, 0, g->Yn, b, m);
        if (ps) bc_k_merge_rows<<<nblk((size_t) ps * m), 256, 0, g->st>>>(g->En, g->E, ldE, (size_t) t * m, m, ps);
        bc_k_pack<<<nblk((size_t) b * (m / 64)), 256, 0, g->st>>>(g->dEn, g->En, m, 0, b, m);
        if (cudaMemcpyAsync(g->hEn, g->dEn, (size_t) b * m / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
        cudaEventRecord(g->ev_next, g->st);
    }
    struct { int8_t * X; size_t ld; size_t col0; size_t n; } parts[2] = {
        { g->pi, ldP, 0, (size_t) u * b },
        { g->E, ldE, (size_t) (t + 1) * m, have_next ? (size_t) (g->L - t - 1) * m : 0 },
    };
    (void) full;
    unsigned int const wid[2] = { b, m };
    size_t const colmax[2] = { ldP, ldE };
    for (int i = 0 ; i < 2 ; i++) {
        auto const & P = parts[i];
        if (!P.n) continue;
        if (cublasGemmEx(g->h, CUBLAS_OP_N, CUBLAS_OP_N, (int) P.n, (int) b, (int) b, &one,
                    P.X + P.col0, CUDA_R_8I, (int) P.ld, g->M, CUDA_R_8I, (int) b,
                    &zero, g->Y, CUDA_R_32I, (int) P.n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        bc_k_parity_shift<<<nblk((size_t) b * P.n / 4), 256, 0, g->st>>>(P.X, P.ld, P.col0, g->Y, b, P.n,
                wid[i], ps, colmax[i]);
    }
    if (ps) {
        size_t wmax = std::max(b, m);
        bc_k_shift_fix<<<nblk((size_t) ps * wmax), 256, 0, g->st>>>(g->pi, ldP, b, g->E, ldE, m, t, ps, have_next);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (have_next) {
        if (cudaEventSynchronize(g->ev_next) != cudaSuccess) return false;
        memcpy(Enext, g->hEn, (size_t) b * m / 8);
    }
    return true;
}

bool lingen_gpu_bc_pi_length(lingen_gpu_bc * g, unsigned int & len)
{
    unsigned int b = g->b;
    int hi = -1;
    cudaMemcpyAsync(g->flag, &hi, sizeof(int), cudaMemcpyHostToDevice, g->st);
    if (g->bitpacked) {
        unsigned int bb = b >> 6;
        unsigned int u_lim = std::min(g->DX, std::max(1u, g->last_u));
        bc_k_highest_bp<<<nblk((size_t) u_lim * bb * b), 256, 0, g->st>>>(g->flag, g->pi_bp[g->pi_cur], b, bb, u_lim);
    } else {
        bc_k_highest<<<nblk((size_t) b * g->DX * b), 256, 0, g->st>>>(g->flag, g->pi, (size_t) g->DX * b, b, g->DX);
    }
    if (cudaMemcpyAsync(&hi, g->flag, sizeof(int), cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    len = (unsigned int) (hi + 1);
    return true;
}

bool lingen_gpu_bc_get_range(lingen_gpu_bc * g, int seg, unsigned int k0, unsigned int nk, uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t bytes = (size_t) nk * g->b * w / 8;
    if (!nk) return true;
    if (bytes > g->bulk_bytes) {
        for (unsigned int k = 0 ; k < nk ; k++)
            if (!lingen_gpu_bc_get(g, seg, k0 + k, cells + (size_t) k * g->b * w / 64)) return false;
        return true;
    }
    if (g->bitpacked) {
        unsigned int nw = w >> 6;
        const uint64_t * X = seg ? g->E_bp[g->E_cur] : g->pi_bp[g->pi_cur];
        bc_k_bp_to_bpack<<<nblk((size_t) nk * nw * g->b), 256, 0, g->st>>>(g->dbulk, X, k0, nk, g->b, nw);
        if (cudaMemcpyAsync(cells, g->dbulk, bytes, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
        return cudaStreamSynchronize(g->st) == cudaSuccess;
    }
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    const int8_t * X = seg ? g->E : g->pi;
    size_t tot = (size_t) nk * g->b * (w / 64);
    bc_k_pack_n<<<nblk(tot), 256, 0, g->st>>>(g->dbulk, X, ld, (size_t) k0 * w, g->b, w, nk);
    if (cudaMemcpyAsync(cells, g->dbulk, bytes, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}

/* ================================================================== GPU PLE (bit-exact to bpack_view::ple) */

struct ple_dev_state {
    uint32_t ii, jj, pos_q0, n_pend;
    uint32_t cur_bi, cur_bj, yii0, yii1;
    uint32_t active_step, finished_after;
    uint32_t Lcols[64];
};

__device__ __forceinline__ uint64_t * ple_cell(uint64_t * E, unsigned int mb, unsigned int bi, unsigned int bj)
{
    return E + ((size_t) bi * mb + bj) * 64u;
}

/* Panel factorization on the GPU (exact PLE(delta) pivot selection + parallel row elimination in column bj).
 * Caches the entire current column block E[:, bj] (b uint64_t = up to 32 KB at b=4096) in dynamic shared
 * memory so all 64 find_pivot + propagate_pivot steps run in shared memory instead of global DRAM! */
__global__ void ple_k_panel(uint64_t * E, unsigned int b, unsigned int m,
                            uint32_t * prio_to_data, uint32_t * data_to_prio, uint32_t * weights,
                            uint32_t * steps, uint32_t * pivs, ple_dev_state * st)
{
    extern __shared__ uint64_t sCol[];
    __shared__ int s_piv;
    __shared__ uint64_t s_c;
    __shared__ unsigned int s_ii, s_bj, s_j;
    __shared__ int s_stop;

    if (threadIdx.x == 0) {
        if (st->finished_after) {
            st->active_step = 0;
            s_stop = 1;
        } else {
            s_stop = 0;
            st->n_pend = 0;
            st->yii0 = st->pos_q0;
            s_bj = st->jj >> 6;
        }
    }
    __syncthreads();
    if (s_stop) return;

    unsigned int mb = m >> 6;
    unsigned int bj_loaded = s_bj;
    for (unsigned int r = threadIdx.x ; r < b ; r += blockDim.x)
        sCol[r] = ple_cell(E, mb, r >> 6, bj_loaded)[r & 63u];
    __syncthreads();

    for (;;) {
        if (threadIdx.x == 0) {
            unsigned int ii = st->ii, jj = st->jj;
            if (jj >= m || ii >= b) {
                st->active_step = (st->n_pend > 0) ? 1u : 0u;
                st->yii1 = ii;
                st->pos_q0 = ii;
                st->finished_after = 1u;
                s_stop = 1;
            } else {
                unsigned int bi = ii >> 6;
                unsigned int bj = jj >> 6, j = jj & 63u;
                unsigned int i = ii & 63u;
                uint64_t mask = 1ULL << j;

                /* Exact find_pivot matching bblas_level4_ple_internal_inl.hpp, reading sCol in shared memory */
                unsigned int ii0 = ii;
                unsigned int w = weights[prio_to_data[ii0]];
                unsigned int nsteps = 0;
                unsigned int k = ii0;
                for ( ; k < b ; k++) {
                    unsigned int zk = prio_to_data[k];
                    if (sCol[zk] & mask) break;
                    if (weights[zk] != w) {
                        steps[nsteps++] = k;
                        w = weights[zk];
                    }
                }
                int piv_ii = -1;
                if (k < b) {
                    unsigned int ii1 = data_to_prio[ii0];
                    unsigned int zii = prio_to_data[k];
                    prio_to_data[k] = ii0;
                    prio_to_data[ii1] = zii;
                    data_to_prio[ii0] = k;
                    data_to_prio[zii] = ii1;
                    uint32_t tw = weights[ii0]; weights[ii0] = weights[zii]; weights[zii] = tw;

                    unsigned int zii0 = prio_to_data[ii0];
                    prio_to_data[ii0] = ii0;
                    prio_to_data[k] = 0xffffffffu;
                    data_to_prio[ii0] = ii0;
                    data_to_prio[zii0] = 0xffffffffu;

                    unsigned int pos_hole = k;
                    for (int s = (int) nsteps - 1 ; s >= 0 ; s--) {
                        unsigned int ii2 = steps[s];
                        unsigned int p2 = prio_to_data[ii2];
                        data_to_prio[p2] = pos_hole;
                        prio_to_data[pos_hole] = p2;
                        pos_hole = ii2;
                    }
                    data_to_prio[zii0] = pos_hole;
                    prio_to_data[pos_hole] = zii0;
                    piv_ii = (int) zii;

                    st->Lcols[st->n_pend++] = jj;
                    pivs[ii0] = zii;
                    if (zii != ii0) {
                        uint64_t tmp = sCol[ii0]; sCol[ii0] = sCol[zii]; sCol[zii] = tmp;
                    }
                    s_c = (j < 63u) ? (sCol[ii0] & ((~0ULL) << (j + 1u))) : 0ULL;
                }
                s_piv = piv_ii;
                s_ii = ii0;
                s_j = j;
                st->cur_bi = bi;
                st->cur_bj = bj;
                unsigned int next_ii = ii0 + (piv_ii >= 0 ? 1u : 0u);
                unsigned int next_jj = jj + 1u;
                st->ii = next_ii;
                st->jj = next_jj;
                bool finishing = (i == 63u) || (j == 63u);
                if (finishing || next_jj >= m || next_ii >= b) {
                    st->yii1 = next_ii;
                    st->pos_q0 = next_ii;
                    st->active_step = (st->n_pend > 0) ? 1u : 0u;
                    if (next_jj >= m || next_ii >= b) st->finished_after = 1u;
                    s_stop = 2;
                }
            }
        }
        __syncthreads();
        if (s_stop == 1) break;
        if (s_piv >= 0 && s_j < 63u) {
            uint64_t mask = 1ULL << s_j;
            uint64_t c = s_c;
            for (unsigned int r = s_ii + 1u + threadIdx.x ; r < b ; r += blockDim.x) {
                uint64_t yr = sCol[r];
                if (yr & mask) sCol[r] = yr ^ c;
            }
        }
        __syncthreads();
        if (s_stop == 2) break;
    }

    for (unsigned int r = threadIdx.x ; r < b ; r += blockDim.x)
        ple_cell(E, mb, r >> 6, bj_loaded)[r & 63u] = sCol[r];
}

/* Propagate the pending row swaps pivs[yii0..yii1) to all column blocks s != cur_bj (1 thread per column block) */
__global__ void ple_k_perm(uint64_t * E, unsigned int mb, const uint32_t * pivs, const ple_dev_state * st)
{
    if (!st->active_step) return;
    unsigned int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= mb || s == st->cur_bj) return;
    unsigned int yii0 = st->yii0, yii1 = st->yii1;
    for (unsigned int r = yii0 ; r < yii1 ; r++) {
        unsigned int pr = pivs[r];
        if (pr == r) continue;
        uint64_t * a = ple_cell(E, mb, r >> 6, s) + (r & 63u);
        uint64_t * b = ple_cell(E, mb, pr >> 6, s) + (pr & 63u);
        uint64_t tmp = *a; *a = *b; *b = tmp;
    }
}

/* Move L multiplier fragments in a single register pass per row (exact match to PLE::move_L_fragments) */
__global__ void ple_k_move_L(uint64_t * E, unsigned int b, unsigned int mb, const ple_dev_state * st)
{
    if (!st->active_step) return;
    __shared__ uint32_t sLcols[64];
    unsigned int k = st->n_pend;
    if (threadIdx.x < k) sLcols[threadIdx.x] = st->Lcols[threadIdx.x];
    __syncthreads();
    unsigned int yii0 = st->yii0;
    unsigned int ybi = yii0 >> 6;
    unsigned int zbj = sLcols[0] >> 6;
    bool same_blk = (ybi == zbj);
    unsigned int r0 = yii0 + 1u + blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned int r = r0 ; r < b ; r += gridDim.x * blockDim.x) {
        unsigned int rbi = r >> 6, ri = r & 63u;
        uint64_t xz = ple_cell(E, mb, rbi, zbj)[ri];
        uint64_t xy = same_blk ? xz : ple_cell(E, mb, rbi, ybi)[ri];
        for (unsigned int dy = 0 ; dy < k ; dy++) {
            unsigned int yii = yii0 + dy;
            if (r <= yii) break;
            unsigned int zjj = sLcols[dy];
            if (yii == zjj) continue;
            unsigned int yi = yii & 63u;
            unsigned int zj = zjj & 63u;
            if (same_blk) {
                uint64_t bit = (xy >> zj) & 1ULL;
                if (bit) xy ^= (1ULL << yi) | (1ULL << zj);
            } else {
                uint64_t bit = (xz >> zj) & 1ULL;
                if (bit) {
                    xy ^= (1ULL << yi);
                    xz ^= (1ULL << zj);
                }
            }
        }
        if (same_blk) {
            ple_cell(E, mb, rbi, ybi)[ri] = xy;
        } else {
            ple_cell(E, mb, rbi, ybi)[ri] = xy;
            ple_cell(E, mb, rbi, zbj)[ri] = xz;
        }
    }
}

/* Solve L(bi, bi) on U(bi, s) rows [yi0, yi1) for all trailing column blocks s > cur_bj */
__global__ void ple_k_trsm(uint64_t * E, unsigned int mb, const ple_dev_state * st)
{
    if (!st->active_step) return;
    unsigned int bj = st->cur_bj;
    unsigned int s = bj + 1u + blockIdx.x;
    if (s >= mb) return;
    unsigned int bi = st->cur_bi;
    unsigned int yi0 = st->yii0 & 63u;
    unsigned int yi1 = yi0 + (st->yii1 - st->yii0);

    __shared__ uint64_t sL[64];
    __shared__ uint64_t sU[64];
    unsigned int r = threadIdx.x;
    sL[r] = ple_cell(E, mb, bi, bi)[r];
    sU[r] = ple_cell(E, mb, bi, s)[r];
    __syncthreads();

    for (unsigned int k = yi0 ; k < yi1 ; k++) {
        uint64_t uk = sU[k];
        if (r > k && r < yi1 && ((sL[r] >> k) & 1ULL)) sU[r] ^= uk;
        __syncthreads();
    }
    if (r >= yi0 && r < yi1) ple_cell(E, mb, bi, s)[r] = sU[r];
}

/* Trailing Schur complement update: for all sbi >= ii/64, sbj > cur_bj,
 * cell(sbi, sbj)[r] ^= (cell(sbi, bi)[r] & mask[yi0..yi1)) * cell(bi, sbj)[yi0..yi1)
 * using 16 four-bit M4RI lookup tables (2 KB shared memory) per 64x64 cell! */
__global__ void ple_k_sub(uint64_t * E, unsigned int bb, unsigned int mb, const ple_dev_state * st)
{
    if (!st->active_step) return;
    unsigned int bj = st->cur_bj;
    unsigned int nsbj = (bj + 1u < mb) ? (mb - bj - 1u) : 0u;
    if (!nsbj) return;
    unsigned int ii = st->yii1;
    unsigned int sbi0 = ii >> 6;
    unsigned int si0 = ii & 63u;
    if (sbi0 >= bb) return;
    unsigned int nsbi = bb - sbi0;
    unsigned int idx = blockIdx.x;
    if (idx >= nsbi * nsbj) return;

    unsigned int sbi = sbi0 + idx / nsbj;
    unsigned int sbj = bj + 1u + idx % nsbj;
    unsigned int bi = st->cur_bi;
    unsigned int yi0 = st->yii0 & 63u;
    unsigned int yi1 = yi0 + (st->yii1 - st->yii0);

    __shared__ uint64_t sU[64];
    __shared__ uint64_t sT[16][16];
    unsigned int r = threadIdx.x; /* 0..63 */
    sU[r] = (r >= yi0 && r < yi1) ? ple_cell(E, mb, bi, sbj)[r] : 0ULL;
    __syncthreads();

    /* Build 16 four-bit M4RI tables (4 threads per group g = 0..15) */
    unsigned int g = r >> 2;
    unsigned int sub = r & 3u;
    uint64_t a0 = sU[g * 4u + 0u];
    uint64_t a1 = sU[g * 4u + 1u];
    uint64_t a2 = sU[g * 4u + 2u];
    uint64_t a3 = sU[g * 4u + 3u];
    uint64_t base = ((sub & 1u) ? a2 : 0ULL) ^ ((sub & 2u) ? a3 : 0ULL);
    sT[g][sub * 4u + 0u] = base;
    sT[g][sub * 4u + 1u] = base ^ a0;
    sT[g][sub * 4u + 2u] = base ^ a1;
    sT[g][sub * 4u + 3u] = base ^ a0 ^ a1;
    __syncthreads();

    if (sbi == sbi0 && r < si0) return;
    uint64_t lm = ple_cell(E, mb, sbi, bi)[r];
    if (!lm) return;
    uint64_t acc = 0ULL;
#pragma unroll
    for (unsigned int gg = 0 ; gg < 16u ; gg++) {
        acc ^= sT[gg][(lm >> (gg * 4u)) & 15u];
    }
    ple_cell(E, mb, sbi, sbj)[r] ^= acc;
}

static bool ple_ensure_alloc(lingen_gpu_bc * g)
{
    if (g->ple_ready) return true;
    unsigned int b = g->b, m = g->m;
    size_t bm_bytes = (size_t) b * m / 8;
    bool ok = cudaStreamCreateWithFlags(&g->st_ple, cudaStreamNonBlocking) == cudaSuccess
           && cudaMalloc(&g->dPleE, bm_bytes) == cudaSuccess
           && cudaMalloc(&g->dPleInit, (size_t) 3 * b * sizeof(uint32_t)) == cudaSuccess
           && cudaMalloc(&g->dPleSteps, (size_t) b * sizeof(uint32_t)) == cudaSuccess
           && cudaMalloc(&g->dPlePivs, (size_t) b * sizeof(uint32_t)) == cudaSuccess
           && cudaMalloc(&g->dPleState, sizeof(ple_dev_state)) == cudaSuccess
           && cudaMallocHost(&g->hPleState, sizeof(ple_dev_state)) == cudaSuccess
           && cudaMallocHost(&g->hPlePivs, (size_t) b * sizeof(uint32_t)) == cudaSuccess
           && cudaMallocHost(&g->hPleE, bm_bytes) == cudaSuccess
           && cudaMallocHost(&g->hPleInit, (size_t) 3 * b * sizeof(uint32_t)) == cudaSuccess;
    if (!ok) { cudaGetLastError(); return false; }
    g->dPlePrio = g->dPleInit;
    g->dPleD2P  = g->dPleInit + b;
    g->dPleW    = g->dPleInit + 2 * b;
    g->ple_ready = true;
    return true;
}

bool lingen_gpu_bc_ple(lingen_gpu_bc * g, uint64_t * Et_cells, const unsigned int * delta,
                       unsigned int * pivs_out, unsigned int & npivs)
{
    if (!g || !ple_ensure_alloc(g)) return false;
    unsigned int b = g->b, m = g->m;
    unsigned int bb = b >> 6, mb = m >> 6;
    size_t bm_bytes = (size_t) b * m / 8;

    /* Build exact initial priority lists matching PLE::PLE(b, d) in bblas_level4_ple_internal_inl.hpp */
    uint32_t * p2d = g->hPleInit;
    uint32_t * d2p = g->hPleInit + b;
    uint32_t * wts = g->hPleInit + 2 * b;
    for (unsigned int i = 0 ; i < b ; i++) {
        wts[i] = delta[i];
        p2d[i] = i;
        d2p[i] = 0xffffffffu;
    }
    auto cmp = [wts](uint32_t a, uint32_t c) {
        if (wts[a] != wts[c]) return wts[a] < wts[c];
        return a < c;
    };
    std::sort(p2d, p2d + b, cmp);
    static thread_local std::vector<uint32_t> sort_again;
    sort_again.clear();
    for (unsigned int i = 0 ; i < b ; i++) {
        if (wts[p2d[i]] == wts[i]) {
            p2d[i] = i;
        } else {
            sort_again.push_back(i);
            p2d[i] = 0xffffffffu;
        }
    }
    std::sort(sort_again.begin(), sort_again.end(), cmp);
    size_t sa = 0;
    for (unsigned int i = 0 ; i < b ; i++) {
        if (p2d[i] == 0xffffffffu) p2d[i] = sort_again[sa++];
        d2p[p2d[i]] = i;
    }

    memcpy(g->hPleE, Et_cells, bm_bytes);
    auto * hst = reinterpret_cast<ple_dev_state *>(g->hPleState);
    auto * dst = reinterpret_cast<ple_dev_state *>(g->dPleState);
    memset(hst, 0, sizeof(ple_dev_state));

    cudaStream_t ps = g->st_ple;
    if (cudaMemcpyAsync(g->dPleE, g->hPleE, bm_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess) return false;
    if (cudaMemcpyAsync(g->dPleInit, g->hPleInit, (size_t) 3 * b * sizeof(uint32_t), cudaMemcpyHostToDevice, ps) != cudaSuccess) return false;
    if (cudaMemcpyAsync(dst, hst, sizeof(ple_dev_state), cudaMemcpyHostToDevice, ps) != cudaSuccess) return false;

    size_t panel_shm = (size_t) b * sizeof(uint64_t);
    if (panel_shm > 48 * 1024)
        cudaFuncSetAttribute(ple_k_panel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) panel_shm);

    /* Queue mb panel steps (finishes in 1 round for full-rank matrices; loops if rank-deficient) */
    auto queue_batch = [&](unsigned int nsteps) {
        for (unsigned int step = 0 ; step < nsteps ; step++) {
            ple_k_panel<<<1, 256, panel_shm, ps>>>(g->dPleE, b, m, g->dPlePrio, g->dPleD2P, g->dPleW,
                                                   g->dPleSteps, g->dPlePivs, dst);
            ple_k_perm<<<(mb + 63u) / 64u, 64, 0, ps>>>(g->dPleE, mb, g->dPlePivs, dst);
            ple_k_move_L<<<(b + 255u) / 256u, 256, 0, ps>>>(g->dPleE, b, mb, dst);
            if (mb > 1) {
                ple_k_trsm<<<mb - 1u, 64, 0, ps>>>(g->dPleE, mb, dst);
                ple_k_sub<<<bb * (mb - 1u), 64, 0, ps>>>(g->dPleE, bb, mb, dst);
            }
        }
    };

    queue_batch(mb);
    for (;;) {
        if (cudaMemcpyAsync(hst, dst, sizeof(ple_dev_state), cudaMemcpyDeviceToHost, ps) != cudaSuccess) return false;
        if (cudaStreamSynchronize(ps) != cudaSuccess) return false;
        if (hst->finished_after) break;
        queue_batch(std::max(4u, mb / 4u));
    }

    npivs = hst->ii;
    if (cudaMemcpyAsync(g->hPleE, g->dPleE, bm_bytes, cudaMemcpyDeviceToHost, ps) != cudaSuccess) return false;
    if (npivs && cudaMemcpyAsync(g->hPlePivs, g->dPlePivs, (size_t) npivs * sizeof(uint32_t), cudaMemcpyDeviceToHost, ps) != cudaSuccess) return false;
    if (cudaStreamSynchronize(ps) != cudaSuccess) return false;

    memcpy(Et_cells, g->hPleE, bm_bytes);
    if (npivs) memcpy(pivs_out, g->hPlePivs, (size_t) npivs * sizeof(uint32_t));
    return true;
}
