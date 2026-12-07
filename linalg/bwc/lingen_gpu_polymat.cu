/* Products of matrices of GF(2) polynomials on the GPU (see lingen_gpu_polymat.h).
 *
 * C = A B over GF(2)[x] is the integer product of the 0/1 polynomial matrices reduced mod 2; its integer
 * coefficients are counts of at most q * min(La, Lb).
 *
 * Short polynomials (min(La, Lb) <= SHORT_MAX): with A2 = [A_0 ... A_{La-1}] (p x La*q bytes, A_t the bit matrix of
 * the coefficients of degree t) and B stored reversed and zero-padded, every output coefficient C_u = sum_t A_t
 * B_{u-t} is one GEMM over K = La*q with a contiguous slice of B: all of them are one strided-batched INT8 GEMM
 * (INT32 accumulation, exact since the counts are below 2^31), then the low bits are packed.
 *
 * Long polynomials: a cyclic NTT of size N modulo a prime P above the counts (7*2^20+1, d = 3 balanced base-256
 * digits; else 15*2^27+1, d = 4), N >= max(u0 + nu, La + Lb - 1 - u0) so that no coefficient of the product wraps
 * onto the wanted ones (a middle product needs about La, half the full product's size). One polynomial per thread
 * block in shared memory (N <= 16384; longer, N = 2^s M with M = 16384 and s <= 3: the s outer stages in registers,
 * one thread per column t0 + j M, then the M-blocks in shared memory), forward by decimation in frequency and inverse by decimation in time, so
 * that neither needs a bit reversal (the frequency order does not matter to the frequency-wise products), the first
 * forward stage on the load, the last inverse one on the packing; Shoup's multiplication. The transforms are turned
 * frequency-major by tiled transposes into digit planes. At every frequency the product of the matrices mod P is
 * sum_{a,b} 256^{a+b} A_a B_b = sum_e 256^e sum_b Y_{b,e} B_b, Y_{b,e} the digits of 256^b A mod P: d INT8 GEMMs
 * with K = d q (A's digit planes laid out [Y_{0,e} | Y_{1,e} | ..], B's stacked [B_0; B_1; ..]), batched over the
 * frequencies; their d weights are combined mod P on the transposition back, the result transformed back and its
 * low bits packed. The output is computed in blocks; the block sizes and which operand stays resident (its blocks
 * transformed once, the other's once per block) minimize a rough time model within the GPU's memory.
 *
 * The host side passes matrices whose entries are evenly spaced in place; they are compacted into pinned buffers,
 * and the result comes back through one and is XORed into C by several threads.
 */

#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <mutex>
#include <chrono>
#include <thread>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "lingen_gpu_polymat.h"

typedef uint64_t u64;

__global__ void k_probe() {}

namespace {

__host__ __device__ inline size_t b2w(size_t L) { return (L + 63) / 64; }

constexpr size_t SHORT_MAX = 96;         /* batched-GEMM method up to this min(La, Lb) */
constexpr int NTT_LOG_SHM = 14;          /* one polynomial (or M-block of one) per thread block in shared memory */
constexpr int NTT_LOG_MAX = 17;          /* N = 2^s M, M = 2^14, s <= 3: the s outer stages in registers */
constexpr unsigned long MIN_PQR = 1UL << 21;   /* below p*q*r = 128^3 the CPU is as good */

struct prime_t { uint32_t P; uint32_t g; int nd; };
constexpr prime_t PRIMES[2] = { { 7340033u, 3, 3 }, { 2013265921u, 31, 4 } };

int g_state = -1;                       /* -1 not initialized, 0 off, 1 on */
int g_check = 0, g_verbose = 0, g_dev = 0;
cublasHandle_t g_h;
std::mutex g_mutex;
u64 * g_pin = nullptr;                   /* pinned staging for the results */
size_t g_pin_cap = 0;
u64 * g_pin_in = nullptr;                /* and for the operands */
size_t g_pin_in_cap = 0;

/* a pinned buffer of at least n words (grown, kept) */
bool pin_reserve(u64 *& buf, size_t & cap, size_t n)
{
    if (cap >= n) return true;
    if (buf) cudaFreeHost(buf);
    buf = nullptr; cap = 0;
    if (cudaMallocHost(&buf, n * 8) != cudaSuccess) { cudaGetLastError(); buf = nullptr; return false; }
    cap = n;
    return true;
}

/* f(begin, end) on [0, n) split over up to 16 threads (one when small) */
template<typename F> void parallel_for(size_t n, F f)
{
    unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    if (n < 4096) nth = 1;
    if (nth == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (unsigned t = 0 ; t < nth ; t++) th.emplace_back(f, n * t / nth, n * (t + 1) / nth);
    for (auto & x : th) x.join();
}

struct devbufs {
    void * p[12] = {nullptr};
    size_t cap[12] = {0};
    void * get(int slot, size_t bytes) {
        if (bytes > cap[slot]) {
            if (p[slot]) cudaFree(p[slot]);
            p[slot] = nullptr; cap[slot] = 0;
            if (cudaMalloc(&p[slot], bytes) != cudaSuccess) { p[slot] = nullptr; return nullptr; }
            cap[slot] = bytes;
        }
        return p[slot];
    }
    void release(int i) { if (p[i]) cudaFree(p[i]); p[i] = nullptr; cap[i] = 0; }
    void release_all() { for (int i = 0 ; i < 12 ; i++) { if (p[i]) cudaFree(p[i]); p[i] = nullptr; cap[i] = 0; } }
} g_buf;

bool init()
{
    if (g_state >= 0) return g_state == 1;
    g_state = 0;
    const char * e = getenv("CADO_LINGEN_GPU");
    if (e && *e && atoi(e) == 0) return false;
    g_check = (getenv("CADO_LINGEN_GPU_CHECK") && atoi(getenv("CADO_LINGEN_GPU_CHECK")));
    g_verbose = (getenv("CADO_LINGEN_GPU_VERBOSE") && atoi(getenv("CADO_LINGEN_GPU_VERBOSE")));
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return false;
    const char * d = getenv("CADO_LINGEN_GPU_DEVICE");
    g_dev = (d && *d) ? atoi(d) % ndev : 0;
    if (cudaSetDevice(g_dev) != cudaSuccess) return false;
    /* the kernels must be loadable on this device (a binary built for other architectures is not) */
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, k_probe) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cublasCreate(&g_h) != CUBLAS_STATUS_SUCCESS) return false;
    g_state = 1;
    fprintf(stderr, "# lingen: products of large matrices of polynomials on GPU %d%s\n", g_dev,
            g_check ? " (each checked against the CPU)" : "");
    return true;
}

inline uint32_t mulm(uint32_t a, uint32_t b, uint32_t P) { return (uint32_t) ((u64) a * b % P); }
uint32_t powm(uint32_t a, u64 e, uint32_t P) { uint32_t r = 1; while (e) { if (e & 1) r = mulm(r, a, P); a = mulm(a, a, P); e >>= 1; } return r; }

} /* namespace */

/* ------------------------------------------------------------------ short polynomials: one batched GEMM */

/* A2[i][t][k] (row-major nr x La*q, bytes) = bit t of A(i0 + i, k) */
__global__ void k_unpackA(int8_t * A2, const u64 * A, int i0, int nr, int q, size_t La, size_t wa)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) nr * La * q;
    if (idx >= tot) return;
    int k = idx % q; size_t rest = idx / q; size_t t = rest % La; int i = rest / La;
    u64 w = A[((size_t) (i0 + i) * q + k) * wa + t / 64];
    A2[idx] = (w >> (t % 64)) & 1;
}

/* Br[v][k][j] (rows v*q+k, r columns) = bit s of B(k, j), s = La+Lb-2-v, zero outside [0, Lb), v in [0, NB) */
__global__ void k_unpackBrev(int8_t * Br, const u64 * B, int q, int r, size_t La, size_t Lb, size_t wb, size_t NB)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = NB * q * r;
    if (idx >= tot) return;
    int j = idx % r; size_t rest = idx / r; int k = rest % q; size_t v = rest / q;
    long s = (long) (La + Lb - 2) - (long) v;
    int8_t bit = 0;
    if (s >= 0 && s < (long) Lb) bit = (B[((size_t) k * r + j) * wb + s / 64] >> (s % 64)) & 1;
    Br[idx] = bit;
}

/* C(i0 + i, j) word w ^= low bits of Ci[b][i][j], u = u0 + 64w + bit, b = Lc-1-u */
__global__ void k_pack(u64 * C, size_t wc, const int32_t * Ci, int i0, int nr, int r, size_t Lc, size_t u0, size_t nu)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t nw = b2w(nu);
    size_t tot = (size_t) nr * r * nw;
    if (idx >= tot) return;
    size_t w = idx % nw; size_t ij = idx / nw;
    u64 acc = 0;
    for (int bit = 0 ; bit < 64 ; bit++) {
        size_t uu = w * 64 + bit;
        if (uu >= nu) break;
        size_t b = Lc - 1 - (u0 + uu);
        acc |= (u64) (Ci[b * (size_t) nr * r + ij] & 1) << bit;
    }
    size_t i = ij / r, j = ij % r;
    C[((i0 + i) * (size_t) r + j) * wc + w] ^= acc;
}

static bool mul_short(u64 * dC, size_t wc, const u64 * dA, size_t wa, const u64 * dB, size_t wb,
                      int p, int q, int r, size_t La, size_t Lb, size_t u0, size_t nu)
{
    size_t Lc = La + Lb - 1, NB = Lb + 2 * (La - 1), K = La * q;
    /* rows of A in blocks, so that the INT32 outputs stay within about 2 GB */
    int RA = p;
    while (RA > 8 && Lc * (size_t) RA * r * 4 > ((size_t) 2 << 30)) RA = (RA + 1) / 2;
    auto * A2 = (int8_t *) g_buf.get(3, (size_t) RA * K);
    auto * Br = (int8_t *) g_buf.get(4, NB * q * r);
    auto * Ci = (int32_t *) g_buf.get(5, Lc * (size_t) RA * r * 4);
    if (!A2 || !Br || !Ci) return false;
    const int T = 256;
    size_t n2 = NB * q * r;
    k_unpackBrev<<<(n2 + T - 1) / T, T>>>(Br, dB, q, r, La, Lb, wb, NB);
    size_t b_lo = Lc - u0 - nu;
    for (int i0 = 0 ; i0 < p ; i0 += RA) {
        int nr = std::min(RA, p - i0);
        size_t n1 = (size_t) nr * K;
        k_unpackA<<<(n1 + T - 1) / T, T>>>(A2, dA, i0, nr, q, La, wa);
        int32_t one = 1, zero = 0;
        /* row-major C_b (nr x r) = A2 (nr x K) * Bslice_b (K x r); column-major: C_b^T = Bslice_b^T A2^T */
        if (cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, r, nr, (int) K, &one,
                Br + b_lo * q * r, CUDA_R_8I, r, (long long) q * r,
                A2, CUDA_R_8I, (int) K, 0,
                &zero, Ci + b_lo * (size_t) nr * r, CUDA_R_32I, r, (long long) nr * r,
                (int) nu, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        size_t n3 = (size_t) nr * r * b2w(nu);
        k_pack<<<(n3 + T - 1) / T, T>>>(dC, wc, Ci, i0, nr, r, Lc, u0, nu);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ------------------------------------------------------------------ long polynomials: NTT + digit GEMMs */

/* Shoup: x * w mod P, wq = floor(w 2^32 / P) */
__device__ __forceinline__ uint32_t mulsh(uint32_t x, uint32_t w, uint32_t wq, uint32_t P)
{
    uint32_t v = x * w - __umulhi(x, wq) * P;
    return v >= P ? v - P : v;
}

/* Forward transforms are decimation in frequency from natural order (the output is in bit-reversed order), inverse
 * ones decimation in time from bit-reversed order (the output is in natural order): the frequency order does not
 * matter to the frequency-wise products, so neither needs a bit reversal. tw[k] = w^k and tw[N/2+k] = floor(w^k
 * 2^32 / P), k < N/2. */

/* DIF stages len = N/2 .. 2 on s (the stage len = N done by the caller) */
__device__ static void dif_shared(uint32_t * s, int N, int logN, const uint32_t * tw, uint32_t P)
{
    int h = N >> 1;
    for (int lh = logN - 2 ; lh >= 0 ; lh--) {
        int half = 1 << lh, sh = logN - 1 - lh;        /* step = N / len = N / (2 half) = 2^sh */
        for (int b = threadIdx.x ; b < h ; b += blockDim.x) {
            int pos = b & (half - 1);
            int i0 = ((b >> lh) << (lh + 1)) + pos, i1 = i0 + half;
            int k = pos << sh;
            uint32_t u = s[i0], v = s[i1];
            uint32_t x = u + v; if (x >= P) x -= P;
            uint32_t y = u + P - v; if (y >= P) y -= P;
            s[i0] = x; s[i1] = mulsh(y, tw[k], tw[h + k], P);
        }
        __syncthreads();
    }
}

/* DIT stages len = 2 .. N/2 on s, bit-reversed input (the stage len = N done by the caller) */
__device__ static void dit_shared(uint32_t * s, int N, int logN, const uint32_t * tw, uint32_t P)
{
    int h = N >> 1;
    for (int lh = 0 ; lh <= logN - 2 ; lh++) {
        int half = 1 << lh, sh = logN - 1 - lh;
        for (int b = threadIdx.x ; b < h ; b += blockDim.x) {
            int pos = b & (half - 1);
            int i0 = ((b >> lh) << (lh + 1)) + pos, i1 = i0 + half;
            int k = pos << sh;
            uint32_t u = s[i0], v = mulsh(s[i1], tw[k], tw[h + k], P);
            uint32_t x = u + v; if (x >= P) x -= P;
            uint32_t y = u + P - v; if (y >= P) y -= P;
            s[i0] = x; s[i1] = y;
        }
        __syncthreads();
    }
}

/* forward transforms of entries e0 .. e0+ne of the nr x nc sub-matrix at (i0, j0): S[e - e0][f] (f bit-reversed).
 * The first stage (len = N) is done on the load: s[i] = a_i + a_{i+N/2}, s[i+N/2] = (a_i - a_{i+N/2}) w^i, the a
 * being bits. */
__global__ void k_ntt_fwd(uint32_t * S, const u64 * src, int srcw, size_t w, int i0, int j0, int nc, int e0,
                          size_t L, int N, int logN, const uint32_t * tw, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int e = e0 + blockIdx.x; int li = e / nc, lj = e % nc;
    const u64 * poly = src + ((size_t) (i0 + li) * srcw + (j0 + lj)) * w;
    int h = N >> 1;
    for (int t = threadIdx.x ; t < h ; t += blockDim.x) {
        uint32_t a = (t < (int) L) ? (uint32_t) ((poly[t / 64] >> (t % 64)) & 1) : 0;
        int t2 = t + h;
        uint32_t c = (t2 < (int) L) ? (uint32_t) ((poly[t2 / 64] >> (t2 % 64)) & 1) : 0;
        s[t] = a + c;
        uint32_t y = a + P - c; if (y >= P) y -= P;
        s[t2] = mulsh(y, tw[t], tw[h + t], P);
    }
    __syncthreads();
    dif_shared(s, N, logN, tw, P);
    uint32_t * out = S + (size_t) blockIdx.x * N;
    for (int f = threadIdx.x ; f < N ; f += blockDim.x) out[f] = s[f];
}

#define TT 32
/* S[e][f] (ne x N; entries e0 + e of a block of nent = nrow x q entries) -> digit planes, balanced base-256 digits of
 * values taken in (-P/2, P/2].
 * hat = 0 (the B side): D[f][d][e0 + e] (per frequency the nd planes stacked: the K = nd*q operand [B_0; B_1; ..]).
 * hat = 1 (the A side, rows of q entries): for every db < nd, the digits ed of y = 256^db x mod P go to
 * D[ed][f][i][db][k], e0 + e = i q + k (per frequency and ed the operand [Y_{0,ed} | Y_{1,ed} | ..], ld nd*q). */
__global__ void k_tr_digits(int8_t * D, const uint32_t * S, int ne, int N, size_t nent, int e0, uint32_t P, int nd,
                            int hat, int q, uint32_t w256, uint32_t w256q)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int f0 = blockIdx.x * TT, eb = blockIdx.y * TT;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        tile[y][threadIdx.x] = (e < ne && f < N) ? S[(size_t) e * N + f] : 0;
    }
    __syncthreads();
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        if (f < N && e < ne) {
            uint32_t xr = tile[threadIdx.x][y];
            size_t ee = (size_t) e0 + e;
            if (!hat) {
                int64_t x = xr; if (x > (int64_t) (P / 2)) x -= P;
                size_t o = (size_t) f * nd * nent + ee;
                for (int d = 0 ; d < nd ; d++) {
                    int64_t a = (d == nd - 1) ? x : ((x + 128) & 255) - 128;
                    D[o + (size_t) d * nent] = (int8_t) a;
                    x = (x - a) >> 8;
                }
            } else {
                size_t i = ee / q, k = ee % q;
                size_t plane = (size_t) N * nent * nd;
                size_t o = (size_t) f * nent * nd + i * nd * q + k;
                uint32_t yr = xr;
                for (int db = 0 ; db < nd ; db++) {
                    int64_t x = yr; if (x > (int64_t) (P / 2)) x -= P;
                    for (int ed = 0 ; ed < nd ; ed++) {
                        int64_t a = (ed == nd - 1) ? x : ((x + 128) & 255) - 128;
                        D[(size_t) ed * plane + o + (size_t) db * q] = (int8_t) a;
                        x = (x - a) >> 8;
                    }
                    yr = mulsh(yr, w256, w256q, P);
                }
            }
        }
    }
}

/* S[e][f] = sum_s 256^s G_s[f][e0 + e] mod P (G_s: N x nent int32), for e < ne: the weights combined on the way
 * through a tiled transposition. |G| < K P with K = koff, so G + K P is a non-negative 32-bit value. */
struct comb_t { uint32_t wgt[8], wq[8]; uint32_t koffP; uint32_t minv; };
__global__ void k_comb_tr(uint32_t * S, const int32_t * G, int nw, int ne, int N, size_t nent, int e0, uint32_t P,
                          comb_t cb)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int eb = blockIdx.x * TT, f0 = blockIdx.y * TT;
    size_t plane = (size_t) N * nent;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        uint32_t sum = 0;
        if (f < N && e < ne) {
            size_t o = (size_t) f * nent + e0 + e;
            for (int sw = 0 ; sw < nw ; sw++) {
                uint32_t g = (uint32_t) G[sw * plane + o] + cb.koffP;      /* in [0, 2 K P) */
                uint32_t qq = __umulhi(g, cb.minv);
                g -= qq * P; while (g >= P) g -= P;
                uint32_t t = mulsh(g, cb.wgt[sw], cb.wq[sw], P);
                sum += t; if (sum >= P) sum -= P;
            }
        }
        tile[y][threadIdx.x] = sum;
    }
    __syncthreads();
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        if (e < ne && f < N) S[(size_t) e * N + f] = tile[threadIdx.x][y];
    }
}

/* Acc = (first ? 0 : Acc) + w G mod P, |G| < koffP */
__global__ void k_acc(uint32_t * Acc, const int32_t * G, size_t n, uint32_t P, uint32_t koffP, uint32_t minv,
                      uint32_t w, uint32_t wq, int first)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t g = (uint32_t) G[idx] + koffP;
    g -= __umulhi(g, minv) * P; while (g >= P) g -= P;
    uint32_t t = mulsh(g, w, wq, P);
    if (!first) { t += Acc[idx]; if (t >= P) t -= P; }
    Acc[idx] = t;
}

/* inverse transform of entries e0 .. e0+ne of the RA x RB output block at (ci0, cj0) (bit-reversed input) and packing
 * of the low bits of coefficients [u0, u0+nu) into C (r columns, wc words per entry), XOR. The last stage (len = N)
 * and the scaling by 1/N are done on the read. */
__global__ void k_inv_pack(u64 * C, int r, size_t wc, const uint32_t * S, int e0, int RB, int ci0, int cj0,
                           int N, int logN, const uint32_t * itw, uint32_t ninv, size_t u0, size_t nu, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int e = e0 + blockIdx.x;
    for (int f = threadIdx.x ; f < N ; f += blockDim.x) s[f] = S[(size_t) blockIdx.x * N + f];
    __syncthreads();
    dit_shared(s, N, logN, itw, P);
    int h = N >> 1;
    uint32_t nq = (uint32_t) (((u64) ninv << 32) / P);
    u64 * dst = C + ((size_t) (ci0 + e / RB) * r + (cj0 + e % RB)) * wc;
    /* coefficient c: c < h: (s[c] + v) / N, else (s[c-h] - v) / N, v = s[c'+h] w^{c'}; one coefficient a thread,
     * 32 bits a warp (ballot), XORed into C as 32-bit halves of its words */
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(dst);
    size_t nu32 = (nu + 31) & ~(size_t) 31;
    for (size_t uu = threadIdx.x ; uu < nu32 ; uu += blockDim.x) {
        int bitv = 0;
        if (uu < nu) {
            int c = (int) (u0 + uu), c0 = c & (h - 1);
            uint32_t u = s[c0], v = mulsh(s[c0 + h], itw[c0], itw[h + c0], P);
            uint32_t x;
            if (c < h) { x = u + v; if (x >= P) x -= P; }
            else { x = u + P - v; if (x >= P) x -= P; }
            x = mulsh(x, ninv, nq, P);
            bitv = x & 1;
        }
        uint32_t mask = __ballot_sync(0xffffffffu, bitv);
        if ((threadIdx.x & 31) == 0 && mask) dst32[uu / 32] ^= mask;
    }
}

/* ---- transforms longer than the shared memory: N = 2^SS M. The SS outer stages (len N .. 2M) involve, for every
 * t0 < M, only the column t0 + j M (j < 2^SS): one thread does them in registers, reading/writing the column
 * coalesced across threads; the M-blocks are then independent transforms of size M with root w^(2^SS) = w_M, done
 * in shared memory. Forward: columns (DIF) then blocks (DIF); inverse: blocks (DIT) then columns (DIT), fused with
 * the packing. Same arithmetic as the size-N transform done in one piece. */

/* forward, outer stages: bits of the polynomials -> S[e - e0][.] */
template<int SS>
__global__ void k_fwd_cols(uint32_t * S, const u64 * src, int srcw, size_t w, int i0, int j0, int nc, int e0,
                           size_t L, int N, int M, const uint32_t * tw, uint32_t P)
{
    constexpr int J = 1 << SS;
    int e = e0 + blockIdx.x; int li = e / nc, lj = e % nc;
    const u64 * poly = src + ((size_t) (i0 + li) * srcw + (j0 + lj)) * w;
    uint32_t * out = S + (size_t) blockIdx.x * N;
    int h = N >> 1;
    for (int t0 = threadIdx.x ; t0 < M ; t0 += blockDim.x) {
        uint32_t x[J];
#pragma unroll
        for (int j = 0 ; j < J ; j++) {
            size_t t = (size_t) t0 + (size_t) j * M;
            x[j] = (t < L) ? (uint32_t) ((poly[t / 64] >> (t % 64)) & 1) : 0;
        }
#pragma unroll
        for (int hj = J >> 1 ; hj >= 1 ; hj >>= 1) {
            int step = J / (2 * hj);                          /* N / len */
#pragma unroll
            for (int j = 0 ; j < J ; j++) {
                if (j & hj) continue;
                int j1 = j + hj;
                int k = (t0 + (j & (hj - 1)) * M) * step;
                uint32_t u = x[j], v = x[j1];
                uint32_t a = u + v; if (a >= P) a -= P;
                uint32_t y = u + P - v; if (y >= P) y -= P;
                x[j] = a; x[j1] = mulsh(y, tw[k], tw[h + k], P);
            }
        }
#pragma unroll
        for (int j = 0 ; j < J ; j++) out[t0 + (size_t) j * M] = x[j];
    }
}

/* forward, the M-blocks of S (one per thread block, nb of them): full DIF of size M, twM the size-M table */
__global__ void k_fwd_blocks(uint32_t * S, int M, int logM, const uint32_t * twM, uint32_t P)
{
    extern __shared__ uint32_t s[];
    uint32_t * blk = S + (size_t) blockIdx.x * M;
    int h = M >> 1;
    for (int t = threadIdx.x ; t < h ; t += blockDim.x) {
        uint32_t u = blk[t], v = blk[t + h];
        uint32_t a = u + v; if (a >= P) a -= P;
        uint32_t y = u + P - v; if (y >= P) y -= P;
        s[t] = a; s[t + h] = mulsh(y, twM[t], twM[h + t], P);
    }
    __syncthreads();
    dif_shared(s, M, logM, twM, P);
    for (int t = threadIdx.x ; t < M ; t += blockDim.x) blk[t] = s[t];
}

/* inverse, the M-blocks: full DIT of size M (bit-reversed input within the block) */
__global__ void k_inv_blocks(uint32_t * S, int M, int logM, const uint32_t * itwM, uint32_t P)
{
    extern __shared__ uint32_t s[];
    uint32_t * blk = S + (size_t) blockIdx.x * M;
    for (int t = threadIdx.x ; t < M ; t += blockDim.x) s[t] = blk[t];
    __syncthreads();
    dit_shared(s, M, logM, itwM, P);
    int h = M >> 1;
    for (int t = threadIdx.x ; t < h ; t += blockDim.x) {
        uint32_t u = s[t], v = mulsh(s[t + h], itwM[t], itwM[h + t], P);
        uint32_t a = u + v; if (a >= P) a -= P;
        uint32_t y = u + P - v; if (y >= P) y -= P;
        blk[t] = a; blk[t + h] = y;
    }
}

/* inverse, outer stages (DIT, len 2M .. N) and packing of coefficients [u0, u0 + nu) into C, XOR; the bits are
 * gathered in shared memory (nu32 words) first */
template<int SS>
__global__ void k_inv_cols_pack(u64 * C, int r, size_t wc, const uint32_t * S, int e0, int RB, int ci0, int cj0,
                                int N, int M, const uint32_t * itw, uint32_t ninv, size_t u0, size_t nu, uint32_t P)
{
    constexpr int J = 1 << SS;
    extern __shared__ uint32_t bits[];
    int e = e0 + blockIdx.x;
    size_t nu32 = (nu + 31) / 32;
    for (size_t k = threadIdx.x ; k < nu32 ; k += blockDim.x) bits[k] = 0;
    __syncthreads();
    const uint32_t * in = S + (size_t) blockIdx.x * N;
    int h = N >> 1;
    uint32_t nq = (uint32_t) (((u64) ninv << 32) / P);
    for (int t0 = threadIdx.x ; t0 < M ; t0 += blockDim.x) {
        uint32_t x[J];
#pragma unroll
        for (int j = 0 ; j < J ; j++) x[j] = in[t0 + (size_t) j * M];
#pragma unroll
        for (int hj = 1 ; hj < J ; hj <<= 1) {
            int step = J / (2 * hj);
#pragma unroll
            for (int j = 0 ; j < J ; j++) {
                if (j & hj) continue;
                int j1 = j + hj;
                int k = (t0 + (j & (hj - 1)) * M) * step;
                uint32_t u = x[j], v = mulsh(x[j1], itw[k], itw[h + k], P);
                uint32_t a = u + v; if (a >= P) a -= P;
                uint32_t y = u + P - v; if (y >= P) y -= P;
                x[j] = a; x[j1] = y;
            }
        }
#pragma unroll
        for (int j = 0 ; j < J ; j++) {
            size_t c = (size_t) t0 + (size_t) j * M;
            if (c < u0 || c >= u0 + nu) continue;
            if (mulsh(x[j], ninv, nq, P) & 1) {
                size_t uu = c - u0;
                atomicOr(&bits[uu / 32], 1u << (uu % 32));
            }
        }
    }
    __syncthreads();
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(C + ((size_t) (ci0 + e / RB) * r + (cj0 + e % RB)) * wc);
    for (size_t k = threadIdx.x ; k < nu32 ; k += blockDim.x)
        if (bits[k]) dst32[k] ^= bits[k];
}

static bool mul_ntt(u64 * dC, size_t wc, const u64 * dA, size_t wa, const u64 * dB, size_t wb,
                    int p, int q, int r, size_t La, size_t Lb, size_t u0, size_t nu)
{
    /* a cyclic product of size N gives coefficients [u0, u0 + nu) exactly when N >= u0 + nu and no coefficient of
     * the full product (degree < La + Lb - 1) wraps onto them: N >= La + Lb - 1 - u0 (the middle product: N >= La,
     * half of the full product's size) */
    size_t Lc = std::max(u0 + nu, La + Lb - 1 - u0); int logN = 0; while (((size_t) 1 << logN) < Lc) logN++;
    if (logN < 6) logN = 6;
    if (logN > NTT_LOG_MAX) return false;
    int N = 1 << logN;
    u64 bound = (u64) q * std::min(La, Lb);
    const prime_t * pr = nullptr;
    for (auto const & c : PRIMES) if (bound < c.P && ((c.P - 1) % N) == 0) { pr = &c; break; }
    if (!pr) return false;
    uint32_t P = pr->P; int nd = pr->nd, nw = 2 * nd - 1;
    uint32_t w = powm(pr->g, (P - 1) / N, P), wi = powm(w, P - 2, P);
    std::vector<uint32_t> tw(N), itw(N);
    tw[0] = itw[0] = 1;
    for (int k = 1 ; k < N / 2 ; k++) { tw[k] = mulm(tw[k - 1], w, P); itw[k] = mulm(itw[k - 1], wi, P); }
    for (int k = 0 ; k < N / 2 ; k++) {
        tw[N / 2 + k] = (uint32_t) (((u64) tw[k] << 32) / P);
        itw[N / 2 + k] = (uint32_t) (((u64) itw[k] << 32) / P);
    }
    auto * dtw = (uint32_t *) g_buf.get(6, (size_t) N * 4);
    auto * ditw = (uint32_t *) g_buf.get(7, (size_t) N * 4);
    if (!dtw || !ditw) return false;
    cudaMemcpy(dtw, tw.data(), (size_t) N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ditw, itw.data(), (size_t) N * 4, cudaMemcpyHostToDevice);
    uint32_t ninv = powm(N, P - 2, P);
    /* N > 2^NTT_LOG_SHM: SS outer stages, blocks of M with their own tables (root w^(N/M)) */
    int logM = std::min(logN, NTT_LOG_SHM), M = 1 << logM, SS = logN - logM;
    uint32_t * dtwM = dtw, * ditwM = ditw;
    if (SS) {
        std::vector<uint32_t> twM(M), itwM(M);
        for (int k = 0 ; k < M / 2 ; k++) { twM[k] = tw[(size_t) k << SS]; itwM[k] = itw[(size_t) k << SS]; }
        for (int k = 0 ; k < M / 2 ; k++) {
            twM[M / 2 + k] = (uint32_t) (((u64) twM[k] << 32) / P);
            itwM[M / 2 + k] = (uint32_t) (((u64) itwM[k] << 32) / P);
        }
        dtwM = (uint32_t *) g_buf.get(10, (size_t) M * 4);
        ditwM = (uint32_t *) g_buf.get(11, (size_t) M * 4);
        if (!dtwM || !ditwM) return false;
        cudaMemcpy(dtwM, twM.data(), (size_t) M * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ditwM, itwM.data(), (size_t) M * 4, cudaMemcpyHostToDevice);
    }
    comb_t cb;
    {
        u64 gmax = (u64) q * 128 * 128 * nd;              /* |G_s| <= q * nd * 128^2 */
        uint32_t K = (uint32_t) (gmax / P + 1);
        if ((u64) 2 * K * P >= ((u64) 1 << 32)) return false;
        cb.koffP = K * P;
        cb.minv = (uint32_t) ((((u64) 1) << 32) / P);
        uint32_t wg = 1;
        for (int sw = 0 ; sw < nw ; sw++) {
            cb.wgt[sw] = wg; cb.wq[sw] = (uint32_t) (((u64) wg << 32) / P);
            wg = mulm(wg, 256, P);
        }
    }

    /* Blocking. The output is done in RA x RB blocks; the transforms of one A row block (RA x q) and one B column
     * block (q x RB) are resident as digit planes, with one int32 plane for the GEMMs and one for the residues the
     * weights are combined into. One of the operands is the outer loop: its blocks are transformed once, the other
     * operand's once per outer block. The sizes and the order are those that need the fewest transforms within the
     * memory (ties: the larger output blocks). */
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    /* what this call holds already counts as free */
    for (int sl : { 3, 4, 5, 8, 9 }) fr += g_buf.cap[sl];
    size_t budget = fr > ((size_t) 1 << 30) ? fr - ((size_t) 1 << 30) : 0;
    size_t sch = std::max<size_t>(1, ((size_t) 512 << 20) / ((size_t) N * 4));      /* staging: 512 MB */
    size_t needS = sch * N * 4;
    auto need = [&](size_t ra, size_t rb) {
        return (size_t) N * q * ((size_t) nd * nd * ra + (size_t) nd * rb) + (size_t) nd * N * ra * rb * 4 + needS;
    };
    int RA = 0, RB = 0; bool a_outer = true;
    double best = 1e300;
    auto cands = [](int n) { std::vector<int> v; v.push_back(n); for (int x = 1 ; x < n ; x *= 2) if (x >= 16) v.push_back(x); return v; };
    for (int ra : cands(p)) for (int rb : cands(r)) {
        if (need(ra, rb) > budget) continue;
        double nbA = (p + ra - 1) / ra, nbB = (r + rb - 1) / rb;
        /* rough seconds on the development card: a transform (and its digits) ~0.36 us at N = 8192; the
         * GEMMs ~180 TOPS at large blocks, worse at thin ones */
        double t_tr = 0.36e-6 * (N / 8192.0) * (logN / 13.0);
        double t_gemm = (double) nd * nd * 2 * N * p * q * r / 180e12 * (1 + 64.0 / std::min(ra, rb));
        for (int ao = 0 ; ao < 2 ; ao++) {
            double tr = ao ? (double) p * q + nbA * q * r : (double) q * r + nbB * p * q;
            double cost = tr * t_tr + t_gemm - 1e-12 * ra * rb;
            if (cost < best) { best = cost; RA = ra; RB = rb; a_outer = ao; }
        }
    }
    if (!RA) return false;
    size_t cmax = (size_t) RA * RB;
    {
        /* the budget counted the slots' current allocations as free: if one has to grow, free them all first
         * (a slot that does not grow would otherwise keep its old size while another grows) */
        size_t want3 = (size_t) nd * nd * N * RA * q, want4 = (size_t) nd * N * q * RB, want5 = (size_t) nd * N * cmax * 4;
        if (g_buf.cap[3] < want3 || g_buf.cap[4] < want4 || g_buf.cap[5] < want5 || g_buf.cap[9] < needS || g_buf.cap[8])
            for (int sl : { 3, 4, 5, 8, 9 }) g_buf.release(sl);
    }
    auto * DA = (int8_t *) g_buf.get(3, (size_t) nd * nd * N * RA * q);
    auto * DB = (int8_t *) g_buf.get(4, (size_t) nd * N * q * RB);
    auto * G = (int32_t *) g_buf.get(5, (size_t) nd * N * cmax * 4);
    auto * S = (uint32_t *) g_buf.get(9, needS);
    if (!DA || !DB || !G || !S) return false;
    uint32_t w256 = 256 % P, w256q = (uint32_t) (((u64) w256 << 32) / P);
    if (g_verbose)
        fprintf(stderr, "# lingen GPU NTT: N=%d P=%u blocks %d x %d, %s outer\n", N, P, RA, RB, a_outer ? "A" : "B");
    size_t shm = (size_t) M * 4;
    /* about 1536 threads an SM whatever the shared memory per block (M * 4 bytes) allows */
    const int NTHR = std::max(128, std::min(1024, M / 16));
    cudaFuncSetAttribute(k_ntt_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);
    cudaFuncSetAttribute(k_inv_pack, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);
    cudaFuncSetAttribute(k_fwd_blocks, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);
    cudaFuncSetAttribute(k_inv_blocks, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);
    size_t shm_bits = ((nu + 31) / 32) * 4;
    if (SS) {
        cudaFuncSetAttribute(k_inv_cols_pack<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_bits);
        cudaFuncSetAttribute(k_inv_cols_pack<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_bits);
        cudaFuncSetAttribute(k_inv_cols_pack<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_bits);
    }
    auto fwd = [&](int ne, const u64 * src, int srcw, size_t ww, int i0, int j0, int ncol, int e0, size_t L) {
        if (!SS) { k_ntt_fwd<<<ne, NTHR, shm>>>(S, src, srcw, ww, i0, j0, ncol, e0, L, N, logN, dtw, P); return; }
        if (SS == 1) k_fwd_cols<1><<<ne, 256>>>(S, src, srcw, ww, i0, j0, ncol, e0, L, N, M, dtw, P);
        if (SS == 2) k_fwd_cols<2><<<ne, 256>>>(S, src, srcw, ww, i0, j0, ncol, e0, L, N, M, dtw, P);
        if (SS == 3) k_fwd_cols<3><<<ne, 256>>>(S, src, srcw, ww, i0, j0, ncol, e0, L, N, M, dtw, P);
        k_fwd_blocks<<<(size_t) ne << SS, NTHR, shm>>>(S, M, logM, dtwM, P);
    };
    auto inv = [&](int ne, int e0, int rb, int i0, int j0) {
        if (!SS) { k_inv_pack<<<ne, NTHR, shm>>>(dC, r, wc, S, e0, rb, i0, j0, N, logN, ditw, ninv, u0, nu, P); return; }
        k_inv_blocks<<<(size_t) ne << SS, NTHR, shm>>>(S, M, logM, ditwM, P);
        if (SS == 1) k_inv_cols_pack<1><<<ne, 256, shm_bits>>>(dC, r, wc, S, e0, rb, i0, j0, N, M, ditw, ninv, u0, nu, P);
        if (SS == 2) k_inv_cols_pack<2><<<ne, 256, shm_bits>>>(dC, r, wc, S, e0, rb, i0, j0, N, M, ditw, ninv, u0, nu, P);
        if (SS == 3) k_inv_cols_pack<3><<<ne, 256, shm_bits>>>(dC, r, wc, S, e0, rb, i0, j0, N, M, ditw, ninv, u0, nu, P);
    };

    auto transform_into = [&](int8_t * D, const u64 * src, int srcw, size_t ww, int i0, int nr, int j0, int ncol, size_t L,
                              int hat) {
        size_t nent = (size_t) nr * ncol;
        for (size_t e0 = 0 ; e0 < nent ; e0 += sch) {
            int ne = (int) std::min(sch, nent - e0);
            fwd(ne, src, srcw, ww, i0, j0, ncol, (int) e0, L);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_digits<<<gr, tb>>>(D, S, ne, N, nent, (int) e0, P, nd, hat, q, w256, w256q);
        }
    };

    auto block = [&](int i0, int ra, int j0, int rb) -> bool {
        size_t aplane = (size_t) ra * q, bplane = (size_t) q * rb, cplane = (size_t) ra * rb;
        /* per frequency and weight 256^ed: C_f (ra x rb) = [Y_{0,ed} | .. ]_f (ra x nd q) [B_0; ..]_f (nd q x rb),
         * row-major; column-major C^T = B^T A^T */
        (void) aplane; (void) bplane;
        int K = nd * q;
        for (int ed = 0 ; ed < nd ; ed++) {
            int32_t one = 1, zero = 0;
            if (cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, rb, ra, K, &one,
                    DB, CUDA_R_8I, rb, (long long) K * rb,
                    DA + (size_t) ed * N * ra * K, CUDA_R_8I, K, (long long) ra * K,
                    &zero, G + (size_t) ed * N * cplane, CUDA_R_32I, rb, (long long) cplane,
                    N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        for (size_t e0 = 0 ; e0 < cplane ; e0 += sch) {
            int ne = (int) std::min(sch, cplane - e0);
            dim3 tb(TT, 8), gr((ne + TT - 1) / TT, (N + TT - 1) / TT);
            k_comb_tr<<<gr, tb>>>(S, G, nd, ne, N, cplane, (int) e0, P, cb);
            inv(ne, (int) e0, rb, i0, j0);
        }
        return true;
    };

    if (a_outer) {
        for (int i0 = 0 ; i0 < p ; i0 += RA) {
            int ra = std::min(RA, p - i0);
            transform_into(DA, dA, q, wa, i0, ra, 0, q, La, 1);
            for (int j0 = 0 ; j0 < r ; j0 += RB) {
                int rb = std::min(RB, r - j0);
                if (RB < r || i0 == 0) transform_into(DB, dB, r, wb, 0, q, j0, rb, Lb, 0);
                if (!block(i0, ra, j0, rb)) return false;
            }
        }
    } else {
        for (int j0 = 0 ; j0 < r ; j0 += RB) {
            int rb = std::min(RB, r - j0);
            transform_into(DB, dB, r, wb, 0, q, j0, rb, Lb, 0);
            for (int i0 = 0 ; i0 < p ; i0 += RA) {
                int ra = std::min(RA, p - i0);
                if (RA < p || j0 == 0) transform_into(DA, dA, q, wa, i0, ra, 0, q, La, 1);
                if (!block(i0, ra, j0, rb)) return false;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ------------------------------------------------------------------ interface */

extern "C" int lingen_gpu_usable(void)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return init() ? 1 : 0;
}

extern "C" int lingen_gpu_wants(unsigned int p, unsigned int q, unsigned int r, size_t La, size_t Lb)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!init()) return 0;
    if (La == 0 || Lb == 0) return 0;
    if ((unsigned long) p * q * r < MIN_PQR) return 0;
    if (std::min(La, Lb) <= SHORT_MAX) return 1;
    size_t Lc = La + Lb - 1;
    if (Lc > ((size_t) 1 << NTT_LOG_MAX)) return 0;
    if ((u64) q * std::min(La, Lb) >= PRIMES[1].P) return 0;
    return 1;
}

extern "C" int lingen_gpu_polymat_mul(uint64_t * C, size_t wc,
                                      const uint64_t * A, size_t wa,
                                      const uint64_t * B, size_t wb,
                                      unsigned int p, unsigned int q, unsigned int r,
                                      size_t La, size_t Lb, size_t u0, size_t nu)
{
    if (!lingen_gpu_wants(p, q, r, La, Lb)) return 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(g_dev);
    size_t nwc = b2w(nu);
    /* the host entries may be spaced wider than they need (wa, wb, wc words); the device copies are compact */
    size_t wa0 = b2w(La), wb0 = b2w(Lb);
    if (wc < nwc || wa < wa0 || wb < wb0) return 0;
    auto * dA = (u64 *) g_buf.get(0, (size_t) p * q * wa0 * 8);
    auto * dB = (u64 *) g_buf.get(1, (size_t) q * r * wb0 * 8);
    auto * dC = (u64 *) g_buf.get(2, (size_t) p * r * nwc * 8);
    if (!dA || !dB || !dC) { cudaGetLastError(); return 0; }
    auto t0 = std::chrono::steady_clock::now();
    /* compacted into a pinned buffer by several threads, then one copy each */
    auto upload = [&](u64 * dst, const u64 * src, size_t ne, size_t w, size_t w0) -> bool {
        size_t n = ne * w0;
        if (!pin_reserve(g_pin_in, g_pin_in_cap, n))
            return cudaMemcpy2D(dst, w0 * 8, src, w * 8, w0 * 8, ne, cudaMemcpyHostToDevice) == cudaSuccess;
        u64 * stage = g_pin_in;
        parallel_for(ne, [=](size_t e0, size_t e1) {
            if (w == w0) memcpy(stage + e0 * w0, src + e0 * w, (e1 - e0) * w0 * 8);
            else for (size_t e = e0 ; e < e1 ; e++) memcpy(stage + e * w0, src + e * w, w0 * 8);
        });
        return cudaMemcpy(dst, stage, n * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!upload(dA, A, (size_t) p * q, wa, wa0) || !upload(dB, B, (size_t) q * r, wb, wb0)) { cudaGetLastError(); return 0; }
    cudaMemset(dC, 0, (size_t) p * r * nwc * 8);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    bool ok = (std::min(La, Lb) <= SHORT_MAX)
        ? mul_short(dC, nwc, dA, wa0, dB, wb0, p, q, r, La, Lb, u0, nu)
        : mul_ntt(dC, nwc, dA, wa0, dB, wb0, p, q, r, La, Lb, u0, nu);
    if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) {
        fprintf(stderr, "# lingen GPU: %s on %ux%ux%u, lengths %zu x %zu failed (%s); computing it on the CPU\n",
                std::min(La, Lb) <= SHORT_MAX ? "batched GEMM" : "NTT", p, q, r, La, Lb,
                cudaGetErrorString(cudaGetLastError()));
        g_buf.release_all();
        return 0;
    }
    auto t2 = std::chrono::steady_clock::now();
    /* back through a pinned buffer (reused), then XORed into C by several threads */
    size_t nC = (size_t) p * r * nwc;
    std::vector<u64> R;
    u64 * src = pin_reserve(g_pin, g_pin_cap, nC) ? g_pin : nullptr;
    if (!src) { R.resize(nC); src = R.data(); }
    cudaMemcpy(src, dC, nC * 8, cudaMemcpyDeviceToHost);
    parallel_for((size_t) p * r, [=](size_t e0, size_t e1) {
        for (size_t e = e0 ; e < e1 ; e++)
            for (size_t w = 0 ; w < nwc ; w++)
                C[e * wc + w] ^= src[e * nwc + w];
    });
    auto t3 = std::chrono::steady_clock::now();
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    if (g_verbose)
        fprintf(stderr, "# lingen GPU: %ux%ux%u, lengths %zu x %zu -> [%zu, %zu) (%s): in %.3f, gpu %.3f, out %.3f s\n",
                p, q, r, La, Lb, u0, u0 + nu, std::min(La, Lb) <= SHORT_MAX ? "batched GEMM" : "NTT",
                sec(t0, t1), sec(t1, t2), sec(t2, t3));
    return 1;
}
