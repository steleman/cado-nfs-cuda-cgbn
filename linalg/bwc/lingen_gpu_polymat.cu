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
 * Long polynomials: an NTT of size N >= La + Lb - 1 modulo a prime P above the counts (7*2^20+1, 3 base-256
 * digits; else 15*2^27+1, 4 digits), in shared memory one polynomial per thread block (N <= 16384), written
 * contiguously and turned frequency-major by a tiled transpose; at every frequency the product of the matrices mod
 * P is d^2 INT8 GEMMs on balanced digits (those of equal weight 256^s accumulated in one INT32 output), batched over
 * the frequencies; the weights are combined mod P, the result transformed back, its low bits packed. A is
 * transformed once when it fits in GPU memory (the GEMMs then take row blocks inside A's planes), else per row
 * block. Butterflies use Shoup's multiplication (precomputed twiddle quotients).
 */

#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <mutex>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "lingen_gpu_polymat.h"

typedef uint64_t u64;

__global__ void k_probe() {}

namespace {

__host__ __device__ inline size_t b2w(size_t L) { return (L + 63) / 64; }

constexpr size_t SHORT_MAX = 96;         /* batched-GEMM method up to this min(La, Lb) */
constexpr int NTT_LOG_MAX = 14;          /* one polynomial per block in shared memory: N <= 16384 */
constexpr unsigned long MIN_PQR = 1UL << 21;   /* below p*q*r = 128^3 the CPU is as good */

struct prime_t { uint32_t P; uint32_t g; int nd; };
constexpr prime_t PRIMES[2] = { { 7340033u, 3, 3 }, { 2013265921u, 31, 4 } };

int g_state = -1;                       /* -1 not initialized, 0 off, 1 on */
int g_check = 0, g_verbose = 0, g_dev = 0;
cublasHandle_t g_h;
std::mutex g_mutex;

struct devbufs {
    void * p[10] = {nullptr};
    size_t cap[10] = {0};
    void * get(int slot, size_t bytes) {
        if (bytes > cap[slot]) {
            if (p[slot]) cudaFree(p[slot]);
            p[slot] = nullptr; cap[slot] = 0;
            if (cudaMalloc(&p[slot], bytes) != cudaSuccess) { p[slot] = nullptr; return nullptr; }
            cap[slot] = bytes;
        }
        return p[slot];
    }
    void release_all() { for (int i = 0 ; i < 10 ; i++) { if (p[i]) cudaFree(p[i]); p[i] = nullptr; cap[i] = 0; } }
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

/* in-place radix-2 NTT of s[0..N) mod P; tw[k] = w^k and tw[N/2+k] = floor(w^k 2^32 / P), k < N/2 */
__device__ static void ntt_shared(uint32_t * s, int N, int logN, const uint32_t * tw, uint32_t P)
{
    for (int i = threadIdx.x ; i < N ; i += blockDim.x) {
        int j = __brev(i) >> (32 - logN);
        if (i < j) { uint32_t t = s[i]; s[i] = s[j]; s[j] = t; }
    }
    __syncthreads();
    for (int len = 2 ; len <= N ; len <<= 1) {
        int half = len >> 1, step = N / len;
        for (int b = threadIdx.x ; b < N / 2 ; b += blockDim.x) {
            int grp = b / half, pos = b % half;
            int i0 = grp * len + pos, i1 = i0 + half;
            uint32_t w = tw[pos * step], wq = tw[(N >> 1) + pos * step];
            uint32_t x1 = s[i1];
            uint32_t v = x1 * w - __umulhi(x1, wq) * P; if (v >= P) v -= P;
            uint32_t u = s[i0];
            uint32_t x = u + v; if (x >= P) x -= P;
            uint32_t y = u + P - v; if (y >= P) y -= P;
            s[i0] = x; s[i1] = y;
        }
        __syncthreads();
    }
}

/* forward transforms of entries e0 .. e0+ne of the nr x nc sub-matrix at (i0, j0): S[e - e0][f] */
__global__ void k_ntt_fwd(uint32_t * S, const u64 * src, int srcw, size_t w, int i0, int j0, int nc, int e0,
                          size_t L, int N, int logN, const uint32_t * tw, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int e = e0 + blockIdx.x; int li = e / nc, lj = e % nc;
    const u64 * poly = src + ((size_t) (i0 + li) * srcw + (j0 + lj)) * w;
    for (int t = threadIdx.x ; t < N ; t += blockDim.x)
        s[t] = (t < (int) L) ? (uint32_t) ((poly[t / 64] >> (t % 64)) & 1) : 0;
    __syncthreads();
    ntt_shared(s, N, logN, tw, P);
    uint32_t * out = S + (size_t) blockIdx.x * N;
    for (int f = threadIdx.x ; f < N ; f += blockDim.x) out[f] = s[f];
}

#define TT 32
/* S[e][f] (ne x N) -> digit planes D[d][f][e0 + e] (plane N x nent bytes), balanced base-256 digits of values
 * taken in (-P/2, P/2] */
__global__ void k_tr_digits(int8_t * D, const uint32_t * S, int ne, int N, size_t nent, int e0, uint32_t P, int nd)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int f0 = blockIdx.x * TT, eb = blockIdx.y * TT;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        tile[y][threadIdx.x] = (e < ne && f < N) ? S[(size_t) e * N + f] : 0;
    }
    __syncthreads();
    size_t plane = (size_t) N * nent;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        if (f < N && e < ne) {
            int64_t x = tile[threadIdx.x][y]; if (x > (int64_t) (P / 2)) x -= P;
            size_t o = (size_t) f * nent + e0 + e;
            for (int d = 0 ; d < nd ; d++) {
                int64_t a = (d == nd - 1) ? x : ((x + 128) & 255) - 128;
                D[(size_t) d * plane + o] = (int8_t) a;
                x = (x - a) >> 8;
            }
        }
    }
}

/* Acc[f][e] = sum_s 256^s G_s[f][e] mod P */
__global__ void k_combine(uint32_t * Acc, const int32_t * G, size_t n, int nw, uint32_t P)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t sum = 0, wgt = 1;
    for (int s = 0 ; s < nw ; s++) {
        int64_t g = G[(size_t) s * n + idx] % (int64_t) P;
        sum = (sum + g * wgt) % (int64_t) P;
        wgt = wgt * 256 % P;
    }
    if (sum < 0) sum += P;
    Acc[idx] = (uint32_t) sum;
}

/* Acc[f][e0 + e] (N x nent) -> S[e][f] */
__global__ void k_tr_back(uint32_t * S, const uint32_t * Acc, int ne, int N, size_t nent, int e0)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int eb = blockIdx.x * TT, f0 = blockIdx.y * TT;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        tile[y][threadIdx.x] = (f < N && e < ne) ? Acc[(size_t) f * nent + e0 + e] : 0;
    }
    __syncthreads();
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        if (e < ne && f < N) S[(size_t) e * N + f] = tile[threadIdx.x][y];
    }
}

/* inverse transform of entries e0 .. e0+ne of the RA x RB output block at (ci0, cj0) and packing of the low bits of
 * coefficients [u0, u0+nu) into C (r columns, wc words per entry), XOR */
__global__ void k_inv_pack(u64 * C, int r, size_t wc, const uint32_t * S, int e0, int RB, int ci0, int cj0,
                           int N, int logN, const uint32_t * itw, uint32_t ninv, size_t u0, size_t nu, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int e = e0 + blockIdx.x;
    for (int f = threadIdx.x ; f < N ; f += blockDim.x) s[f] = S[(size_t) blockIdx.x * N + f];
    __syncthreads();
    ntt_shared(s, N, logN, itw, P);
    u64 * dst = C + ((size_t) (ci0 + e / RB) * r + (cj0 + e % RB)) * wc;
    for (size_t w = threadIdx.x ; w < b2w(nu) ; w += blockDim.x) {
        u64 acc = 0;
        for (int bit = 0 ; bit < 64 ; bit++) {
            size_t uu = w * 64 + bit; if (uu >= nu) break;
            uint32_t c = (uint32_t) ((u64) s[u0 + uu] * ninv % P);
            acc |= (u64) (c & 1) << bit;
        }
        dst[w] ^= acc;
    }
}

static bool mul_ntt(u64 * dC, size_t wc, const u64 * dA, size_t wa, const u64 * dB, size_t wb,
                    int p, int q, int r, size_t La, size_t Lb, size_t u0, size_t nu)
{
    size_t Lc = La + Lb - 1; int logN = 0; while (((size_t) 1 << logN) < Lc) logN++;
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

    /* block sizes: B in column blocks of RB, A in row blocks of RA; A transformed once if it fits */
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    size_t budget = fr > ((size_t) 1 << 30) ? fr - ((size_t) 1 << 30) : 0;
    size_t sch = std::max<size_t>(1, ((size_t) 512 << 20) / ((size_t) N * 4));      /* staging: 512 MB */
    size_t needS = sch * N * 4;
    int RA = std::min(p, 256), RB = std::min(r, 256);
    auto needG = [&](int ra, int rb) { return (size_t) (nw + 1) * N * ra * rb * 4; };
    auto needDB = [&](int rb) { return (size_t) nd * N * q * rb; };
    auto needDA = [&](int ra) { return (size_t) nd * N * ra * q; };
    while ((RA > 16 || RB > 16) && needG(RA, RB) + needDB(RB) + needDA(RA) + needS > budget) {
        if (RB >= RA) RB /= 2; else RA /= 2;
    }
    if (needG(RA, RB) + needDB(RB) + needDA(RA) + needS > budget) return false;
    bool a_full = needDA(p) + needDB(RB) + needG(RA, RB) + needS <= budget;
    size_t na_planes = a_full ? (size_t) p * q : (size_t) RA * q;
    size_t nb = (size_t) q * RB, nc = (size_t) RA * RB;
    auto * DA = (int8_t *) g_buf.get(3, (size_t) nd * N * na_planes);
    auto * DB = (int8_t *) g_buf.get(4, (size_t) nd * N * nb);
    auto * G = (int32_t *) g_buf.get(5, (size_t) nw * N * nc * 4);
    auto * Acc = (uint32_t *) g_buf.get(8, (size_t) N * nc * 4);
    auto * S = (uint32_t *) g_buf.get(9, needS);
    if (!DA || !DB || !G || !Acc || !S) return false;
    size_t shm = (size_t) N * 4;
    cudaFuncSetAttribute(k_ntt_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);
    cudaFuncSetAttribute(k_inv_pack, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm);

    auto transform_into = [&](int8_t * D, const u64 * src, int srcw, size_t ww, int i0, int nr, int j0, int ncol, size_t L) {
        size_t nent = (size_t) nr * ncol;
        for (size_t e0 = 0 ; e0 < nent ; e0 += sch) {
            int ne = (int) std::min(sch, nent - e0);
            k_ntt_fwd<<<ne, 256, shm>>>(S, src, srcw, ww, i0, j0, ncol, (int) e0, L, N, logN, dtw, P);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_digits<<<gr, tb>>>(D, S, ne, N, nent, (int) e0, P, nd);
        }
    };

    if (a_full) transform_into(DA, dA, q, wa, 0, p, 0, q, La);
    for (int j0 = 0 ; j0 < r ; j0 += RB) {
        int rb = std::min(RB, r - j0);
        transform_into(DB, dB, r, wb, 0, q, j0, rb, Lb);
        for (int i0 = 0 ; i0 < p ; i0 += RA) {
            int ra = std::min(RA, p - i0);
            if (!a_full) transform_into(DA, dA, q, wa, i0, ra, 0, q, La);
            const int8_t * Abase = DA + (a_full ? (size_t) i0 * q : 0);
            size_t aplane = a_full ? (size_t) p * q : (size_t) ra * q;
            size_t bplane = (size_t) q * rb, cplane = (size_t) ra * rb;
            for (int sw = 0 ; sw < nw ; sw++) {
                int first = 1;
                for (int da = 0 ; da < nd ; da++) {
                    int db = sw - da; if (db < 0 || db >= nd) continue;
                    int32_t one = 1, beta = first ? 0 : 1; first = 0;
                    /* per frequency: C_f (ra x rb) = A_f (ra x q) B_f (q x rb), row-major; column-major C^T = B^T A^T */
                    if (cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, rb, ra, q, &one,
                            DB + (size_t) db * N * bplane, CUDA_R_8I, rb, (long long) bplane,
                            Abase + (size_t) da * N * aplane, CUDA_R_8I, q, (long long) aplane,
                            &beta, G + (size_t) sw * N * cplane, CUDA_R_32I, rb, (long long) cplane,
                            N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                        return false;
                }
            }
            size_t n = (size_t) N * cplane;
            k_combine<<<(n + 255) / 256, 256>>>(Acc, G, n, nw, P);
            for (size_t e0 = 0 ; e0 < cplane ; e0 += sch) {
                int ne = (int) std::min(sch, cplane - e0);
                dim3 tb(TT, 8), gr((ne + TT - 1) / TT, (N + TT - 1) / TT);
                k_tr_back<<<gr, tb>>>(S, Acc, ne, N, cplane, (int) e0);
                k_inv_pack<<<ne, 256, shm>>>(dC, r, wc, S, (int) e0, rb, i0, j0, N, logN, ditw, ninv, u0, nu, P);
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ------------------------------------------------------------------ interface */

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
    if (wc < nwc) return 0;
    auto * dA = (u64 *) g_buf.get(0, (size_t) p * q * wa * 8);
    auto * dB = (u64 *) g_buf.get(1, (size_t) q * r * wb * 8);
    auto * dC = (u64 *) g_buf.get(2, (size_t) p * r * nwc * 8);
    if (!dA || !dB || !dC) { cudaGetLastError(); return 0; }
    cudaMemcpy(dA, A, (size_t) p * q * wa * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, (size_t) q * r * wb * 8, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t) p * r * nwc * 8);
    bool ok = (std::min(La, Lb) <= SHORT_MAX)
        ? mul_short(dC, nwc, dA, wa, dB, wb, p, q, r, La, Lb, u0, nu)
        : mul_ntt(dC, nwc, dA, wa, dB, wb, p, q, r, La, Lb, u0, nu);
    if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) {
        fprintf(stderr, "# lingen GPU: %s on %ux%ux%u, lengths %zu x %zu failed (%s); computing it on the CPU\n",
                std::min(La, Lb) <= SHORT_MAX ? "batched GEMM" : "NTT", p, q, r, La, Lb,
                cudaGetErrorString(cudaGetLastError()));
        g_buf.release_all();
        return 0;
    }
    std::vector<u64> R((size_t) p * r * nwc);
    cudaMemcpy(R.data(), dC, R.size() * 8, cudaMemcpyDeviceToHost);
    for (size_t e = 0 ; e < (size_t) p * r ; e++)
        for (size_t w = 0 ; w < nwc ; w++)
            C[e * wc + w] ^= R[e * nwc + w];
    if (g_verbose)
        fprintf(stderr, "# lingen GPU: %ux%ux%u, lengths %zu x %zu -> [%zu, %zu) (%s)\n", p, q, r, La, Lb, u0, u0 + nu,
                std::min(La, Lb) <= SHORT_MAX ? "batched GEMM" : "NTT");
    return 1;
}
