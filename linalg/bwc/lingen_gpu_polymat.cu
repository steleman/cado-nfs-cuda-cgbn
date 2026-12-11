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
 * onto the wanted ones (a middle product needs about La, half the full product's size).
 *   - For N <= 2^14: one polynomial per thread block in shared memory (DIF forward, DIT inverse, no bit reversal).
 *   - For 2^14 < N <= 2^24: 4-step 2D DIF/DIT NTT factoring N = N1 * N2 (N1 <= 2048, N2 <= 16384):
 *       Forward: column DIF of length N1 (8 columns/block, 1 warp/column in smem), then row DIF of length N2
 *                fusing the twiddle w^{bitrev(r)*j2} on load.
 *       Inverse: row DIT of length N2 fusing w^{-bitrev(r)*j2} on store, then column DIT of length N1 fused with
 *                1/N scaling and direct bit-packing into C (zero shared-memory bit buffer).
 *
 * Frequency-wise products: A's transforms are stored compactly as uint32_t residues A_hat[f][i][k] (4 B/entry, 4x
 * smaller than pre-expanding nd*nd balanced digits across all N frequencies), and B's as stacked balanced base-256
 * digits DB[f][db][k][j] (nd B/entry). The GEMMs and modular weight combination run in frequency chunks of fc
 * frequencies at a time: expanding A_hat -> DA_chunk (nd*nd*fc*ra*q bytes) and accumulating G_chunk (nd*fc*ra*rb*4
 * bytes) -> C_hat[e][f] keeps temporary VRAM tiny (~256-512 MB), allowing much larger (RA, RB) matrix blocks and
 * supporting N = 2^18..2^24 in 32 GB VRAM.
 *
 * Twiddle tables, kernel shared-memory attributes, pinned staging buffers, and a persistent host worker pool are
 * cached across calls so small/medium recursion levels pay minimal per-call overhead.
 */

#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <chrono>
#include <thread>
#include <unordered_map>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "lingen_gpu_polymat.h"

typedef uint64_t u64;

__global__ void k_probe() {}

namespace {

__host__ __device__ inline size_t b2w(size_t L) { return (L + 63) / 64; }

constexpr size_t SHORT_MAX = 96;               /* batched-GEMM method up to this min(La, Lb) */
constexpr int NTT_LOG_SHM = 14;                /* single-block shared-memory NTT up to 2^14 */
constexpr int NTT_LOG_MAX = 24;                /* 4-step 2D NTT up to 2^24 (16.7M coefficients) */
constexpr unsigned long MIN_PQR = 1UL << 21;   /* below p*q*r = 128^3 the CPU is as good */

struct prime_t { uint32_t P; uint32_t g; int nd; };
constexpr prime_t PRIMES[2] = { { 7340033u, 3, 3 }, { 2013265921u, 31, 4 } };

int g_state = -1;                       /* -1 not initialized, 0 off, 1 on */
int g_check = 0, g_verbose = 0, g_dev = 0;
int g_ntt_log_max = NTT_LOG_MAX;        /* 24 with 2D NTT (auto/1), 14 when CADO_LINGEN_GPU_NTT2D=0 */
cublasHandle_t g_h;
std::mutex g_mutex;
u64 * g_pin = nullptr;                   /* pinned staging for the results */
size_t g_pin_cap = 0;
u64 * g_pin_A = nullptr;                 /* and for operand A */
size_t g_pin_A_cap = 0;
u64 * g_pin_B = nullptr;                 /* and for operand B */
size_t g_pin_B_cap = 0;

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

/* Persistent worker pool so thousands of small GPU product calls do not pay
 * pthread_create/join overhead on every upload/XOR. */
struct HostPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(size_t, size_t)> fn;
    size_t total = 0;
    unsigned nactive = 0;
    unsigned gen = 0;
    unsigned pending = 0;
    bool stop = false;

    void ensure() {
        if (!workers.empty()) return;
        unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        if (nth <= 1) return;
        workers.reserve(nth - 1);
        for (unsigned tid = 1; tid < nth; tid++) {
            workers.emplace_back([this, tid]() {
                unsigned my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    unsigned na = nactive;
                    size_t tot = total;
                    auto f = fn;
                    lk.unlock();
                    if (tid < na) f(tot * tid / na, tot * (tid + 1) / na);
                    lk.lock();
                    if (--pending == 0) cv_done.notify_one();
                }
            });
        }
    }

    ~HostPool() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) if (t.joinable()) t.join();
    }

    template<typename F>
    void run(size_t n, size_t words_total, F && f) {
        /* For small copies (< 512 KB), single-threaded memcpy/XOR is faster than
         * waking worker threads. */
        if (n < 256 || words_total < 65536) {
            f(0, n);
            return;
        }
        ensure();
        unsigned nth = (unsigned) workers.size() + 1;
        if (nth <= 1) { f(0, n); return; }
        unsigned na = std::min<unsigned>(nth, (unsigned) std::max<size_t>(1, words_total / 32768));
        if (na <= 1) { f(0, n); return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = f;
            total = n;
            nactive = na;
            pending = (unsigned) workers.size();
            gen++;
        }
        cv_work.notify_all();
        f(0, n / na);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending == 0; });
    }
} g_pool;

struct devbufs {
    void * p[14] = {nullptr};
    size_t cap[14] = {0};
    void * get(int slot, size_t bytes) {
        if (bytes > cap[slot]) {
            if (p[slot]) cudaFree(p[slot]);
            p[slot] = nullptr; cap[slot] = 0;
            if (cudaMalloc(&p[slot], bytes) != cudaSuccess) { cudaGetLastError(); p[slot] = nullptr; return nullptr; }
            cap[slot] = bytes;
        }
        return p[slot];
    }
    void release(int i) { if (p[i]) cudaFree(p[i]); p[i] = nullptr; cap[i] = 0; }
    void release_all() { for (int i = 0 ; i < 14 ; i++) { if (p[i]) cudaFree(p[i]); p[i] = nullptr; cap[i] = 0; } }
} g_buf;

/* Cached twiddle tables on GPU keyed by (logN, prime_idx) */
struct tw_cache_entry {
    uint32_t * dtw = nullptr;
    uint32_t * ditw = nullptr;
    uint32_t * dtw1 = nullptr;
    uint32_t * ditw1 = nullptr;
    uint32_t * dtw2 = nullptr;
    uint32_t * ditw2 = nullptr;
    uint32_t ninv = 0;
    int logN1 = 0, logN2 = 0;
};
std::unordered_map<uint64_t, tw_cache_entry> g_tw_cache;

void free_tw_cache()
{
    for (auto & kv : g_tw_cache) {
        auto & e = kv.second;
        if (e.dtw) cudaFree(e.dtw);
        if (e.ditw) cudaFree(e.ditw);
        if (e.dtw1) cudaFree(e.dtw1);
        if (e.ditw1) cudaFree(e.ditw1);
        if (e.dtw2) cudaFree(e.dtw2);
        if (e.ditw2) cudaFree(e.ditw2);
    }
    g_tw_cache.clear();
}

size_t g_max_shm_configured = 0;
size_t g_cached_total_mem = 0;

bool init()
{
    if (g_state >= 0) return g_state == 1;
    g_state = 0;
    const char * e = getenv("CADO_LINGEN_GPU");
    if (e && *e && atoi(e) == 0) return false;
    g_check = (getenv("CADO_LINGEN_GPU_CHECK") && atoi(getenv("CADO_LINGEN_GPU_CHECK")));
    g_verbose = (getenv("CADO_LINGEN_GPU_VERBOSE") && atoi(getenv("CADO_LINGEN_GPU_VERBOSE")));
    {
        const char * n2 = getenv("CADO_LINGEN_GPU_NTT2D");
        g_ntt_log_max = (n2 && *n2 && atoi(n2) == 0) ? NTT_LOG_SHM : NTT_LOG_MAX;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return false;
    const char * d = getenv("CADO_LINGEN_GPU_DEVICE");
    g_dev = (d && *d) ? atoi(d) % ndev : 0;
    if (cudaSetDevice(g_dev) != cudaSuccess) return false;
    /* the kernels must be loadable on this device (a binary built for other architectures is not) */
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, k_probe) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cublasCreate(&g_h) != CUBLAS_STATUS_SUCCESS) return false;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) g_cached_total_mem = tot;
    g_state = 1;
    fprintf(stderr, "# lingen: products of large matrices of polynomials on GPU %d%s\n", g_dev,
            g_check ? " (each checked against the CPU)" : "");
    return true;
}

inline uint32_t mulm(uint32_t a, uint32_t b, uint32_t P) { return (uint32_t) ((u64) a * b % P); }
uint32_t powm(uint32_t a, u64 e, uint32_t P) { uint32_t r = 1; while (e) { if (e & 1) r = mulm(r, a, P); a = mulm(a, a, P); e >>= 1; } return r; }

void make_tw_vec(std::vector<uint32_t> & tw, std::vector<uint32_t> & itw, int N, uint32_t w, uint32_t wi, uint32_t P)
{
    tw.resize(N); itw.resize(N);
    tw[0] = itw[0] = 1;
    for (int k = 1 ; k < N / 2 ; k++) {
        tw[k] = mulm(tw[k - 1], w, P);
        itw[k] = mulm(itw[k - 1], wi, P);
    }
    for (int k = 0 ; k < N / 2 ; k++) {
        tw[N / 2 + k] = (uint32_t) (((u64) tw[k] << 32) / P);
        itw[N / 2 + k] = (uint32_t) (((u64) itw[k] << 32) / P);
    }
}

tw_cache_entry * get_tw(int logN, int pidx)
{
    uint64_t key = ((uint64_t) pidx << 8) | (uint64_t) logN;
    auto it = g_tw_cache.find(key);
    if (it != g_tw_cache.end()) return &it->second;

    prime_t const & pr = PRIMES[pidx];
    uint32_t P = pr.P;
    int N = 1 << logN;
    uint32_t w = powm(pr.g, (P - 1) / N, P);
    uint32_t wi = powm(w, P - 2, P);
    std::vector<uint32_t> tw, itw;
    make_tw_vec(tw, itw, N, w, wi, P);

    tw_cache_entry e;
    e.ninv = powm(N, P - 2, P);
    auto alloc_copy = [](uint32_t *& dst, std::vector<uint32_t> const & src) -> bool {
        if (cudaMalloc(&dst, src.size() * 4) != cudaSuccess) { cudaGetLastError(); dst = nullptr; return false; }
        if (cudaMemcpy(dst, src.data(), src.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError(); cudaFree(dst); dst = nullptr; return false;
        }
        return true;
    };
    if (!alloc_copy(e.dtw, tw) || !alloc_copy(e.ditw, itw)) {
        if (e.dtw) cudaFree(e.dtw);
        if (e.ditw) cudaFree(e.ditw);
        return nullptr;
    }
    if (logN > NTT_LOG_SHM) {
        /* Factor N = N1 * N2 with N1 <= 2048 (<= 64 KB for C_TILE=8), N2 <= 16384 (<= 64 KB) */
        int logN1 = std::min(11, logN / 2);
        int logN2 = logN - logN1;
        e.logN1 = logN1;
        e.logN2 = logN2;
        int N1 = 1 << logN1, N2 = 1 << logN2;
        std::vector<uint32_t> tw1, itw1, tw2, itw2;
        make_tw_vec(tw1, itw1, N1, powm(w, N2, P), powm(wi, N2, P), P);
        make_tw_vec(tw2, itw2, N2, powm(w, N1, P), powm(wi, N1, P), P);
        if (!alloc_copy(e.dtw1, tw1) || !alloc_copy(e.ditw1, itw1)
         || !alloc_copy(e.dtw2, tw2) || !alloc_copy(e.ditw2, itw2)) {
            if (e.dtw) cudaFree(e.dtw);
            if (e.ditw) cudaFree(e.ditw);
            if (e.dtw1) cudaFree(e.dtw1);
            if (e.ditw1) cudaFree(e.ditw1);
            if (e.dtw2) cudaFree(e.dtw2);
            if (e.ditw2) cudaFree(e.ditw2);
            return nullptr;
        }
    }
    auto res = g_tw_cache.emplace(key, e);
    return &res.first->second;
}

} /* namespace */

/* ------------------------------------------------------------------ short polynomials: one batched GEMM */

/* A2[i][t][k] (row-major nr x La*q, bytes) = bit t of A(i0 + i, k) */
__global__ void k_unpackA(int8_t * A2, const u64 * A, int i0, int nr, int q, uint32_t La, size_t wa)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) nr * La * q;
    if (idx >= tot) return;
    size_t k = idx % (size_t) q; size_t rest = idx / (size_t) q;
    size_t t = rest % (size_t) La; size_t i = rest / (size_t) La;
    u64 w = A[((size_t) (i0 + i) * q + k) * wa + (t >> 6)];
    A2[idx] = (int8_t) ((w >> (t & 63u)) & 1u);
}

/* Br[v][k][j] (rows v*q+k, r columns) = bit s of B(k, j), s = La+Lb-2-v, zero outside [0, Lb), v in [0, NB) */
__global__ void k_unpackBrev(int8_t * Br, const u64 * B, int q, int r, uint32_t La, uint32_t Lb, size_t wb, uint32_t NB)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) NB * q * r;
    if (idx >= tot) return;
    size_t j = idx % (size_t) r; size_t rest = idx / (size_t) r;
    size_t k = rest % (size_t) q; size_t v = rest / (size_t) q;
    int64_t s = (int64_t) La + (int64_t) Lb - 2 - (int64_t) v;
    int8_t bit = 0;
    if (s >= 0 && (size_t) s < Lb) bit = (int8_t) ((B[((size_t) k * r + j) * wb + ((size_t) s >> 6)] >> ((size_t) s & 63u)) & 1u);
    Br[idx] = bit;
}

/* C(i0 + i, j) word w ^= low bits of Ci[b][i][j], u = u0 + 64w + bit, b = Lc-1-u.
 * Thread order: ij varies fastest so Ci[b * nr * r + ij] loads are 100% coalesced across warps! */
__global__ void k_pack(u64 * C, size_t wc, const int32_t * Ci, int i0, int nr, int r, size_t Lc, size_t u0, size_t nu)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t nent = (size_t) nr * r;
    size_t nw = b2w(nu);
    size_t tot = nent * nw;
    if (idx >= tot) return;
    size_t w = idx / nent;
    size_t ij = idx % nent;
    u64 acc = 0;
    size_t uu0 = w * 64;
    size_t b0 = Lc - 1 - (u0 + uu0);
    int nbits = (int) min((size_t) 64, nu - uu0);
    for (int bit = 0 ; bit < nbits ; bit++) {
        acc |= (u64) (Ci[(b0 - bit) * nent + ij] & 1) << bit;
    }
    size_t i = ij / (size_t) r, j = ij % (size_t) r;
    C[((i0 + i) * (size_t) r + j) * wc + w] ^= acc;
}

static bool mul_short(u64 * dC, size_t wc, const u64 * dA, size_t wa, const u64 * dB, size_t wb,
                      int p, int q, int r, size_t La, size_t Lb, size_t u0, size_t nu)
{
    size_t Lc = La + Lb - 1, NB = Lb + 2 * (La - 1), K = La * q;
    /* rows of A in blocks, so that the INT32 outputs stay within about 2 GB */
    int RA = p;
    while (RA > 8 && Lc * (size_t) RA * r * 4 > ((size_t) 2 << 30)) RA = (RA + 1) / 2;
    size_t want_A2 = (size_t) RA * K;
    size_t want_Br = NB * q * r;
    size_t want_Ci = Lc * (size_t) RA * r * 4;
    auto * A2 = (int8_t *) g_buf.get(3, want_A2);
    auto * Br = (int8_t *) g_buf.get(4, want_Br);
    auto * Ci = (int32_t *) g_buf.get(5, want_Ci);
    if (!A2 || !Br || !Ci) {
        for (int sl : { 3, 4, 5, 8, 9, 12, 13 }) g_buf.release(sl);
        A2 = (int8_t *) g_buf.get(3, want_A2);
        Br = (int8_t *) g_buf.get(4, want_Br);
        Ci = (int32_t *) g_buf.get(5, want_Ci);
        if (!A2 || !Br || !Ci) return false;
    }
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

/* Multiply x by w^idx mod P where 0 <= idx < N, tw[k] = w^k for k < h = N/2 (and w^h = -1 mod P) */
__device__ __forceinline__ uint32_t mul_tw_pow(uint32_t x, size_t idx, int h, const uint32_t * tw, uint32_t P)
{
    if (!idx) return x;
    if (idx < (size_t) h) return mulsh(x, tw[idx], tw[h + idx], P);
    size_t idx2 = idx - (size_t) h;
    uint32_t v = idx2 ? mulsh(x, tw[idx2], tw[h + idx2], P) : x;
    return v ? P - v : 0u;
}

/* DIF stages len = N/2 .. 2 on s (the stage len = N done by the caller) */
__device__ static void dif_shared(uint32_t * s, int N, int logN, const uint32_t * tw, uint32_t P)
{
    int h = N >> 1;
    for (int lh = logN - 2 ; lh >= 0 ; lh--) {
        int half = 1 << lh, sh = logN - 1 - lh;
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

/* Single-warp full DIT (all stages len = 2 .. N) on s[0..N-1] */
__device__ static void dit_warp(uint32_t * s, int N, int logN, const uint32_t * tw, uint32_t P, int lane)
{
    int h = N >> 1;
    for (int lh = 0 ; lh <= logN - 1 ; lh++) {
        int half = 1 << lh, sh = logN - 1 - lh;
        for (int b = lane ; b < h ; b += 32) {
            int pos = b & (half - 1);
            int i0 = ((b >> lh) << (lh + 1)) + pos, i1 = i0 + half;
            int k = pos << sh;
            uint32_t u = s[i0], v = mulsh(s[i1], tw[k], tw[h + k], P);
            uint32_t x = u + v; if (x >= P) x -= P;
            uint32_t y = u + P - v; if (y >= P) y -= P;
            s[i0] = x; s[i1] = y;
        }
        __syncwarp();
    }
}

/* ---- Single-block shared-memory NTT (N <= 2^14) ---- */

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

/* ---- 4-step 2D NTT (2^14 < N <= 2^24, N = N1 * N2) ---- */

/* Step 1 forward: 8 consecutive columns j2 = j2_base + 0..7 per block (256 threads = 8 warps,
 * 1 warp per column, independent warp DIFs of length N1, coalesced 32-byte sector stores). */
__global__ void k_2d_fwd_cols(uint32_t * S, const u64 * src, int srcw, size_t w, int i0, int j0, int nc, int e0,
                              size_t L, int N, int N1, int logN1, int N2, const uint32_t * tw1, uint32_t P)
{
    extern __shared__ uint32_t shm[];
    int ntiles = N2 >> 3;
    int le = blockIdx.x / ntiles;
    int tile = blockIdx.x % ntiles;
    int j2_base = tile << 3;
    int e = e0 + le;
    int li = e / nc, lj = e % nc;
    const u64 * poly = src + ((size_t) (i0 + li) * srcw + (j0 + lj)) * w;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int stride1 = N1 + 1;
    uint32_t * col = shm + (size_t) warp * stride1;
    int j2 = j2_base + warp;
    int h1 = N1 >> 1;
    for (int j1 = lane ; j1 < h1 ; j1 += 32) {
        size_t t0 = (size_t) j1 * N2 + j2;
        size_t t1 = t0 + (size_t) h1 * N2;
        uint32_t a = (t0 < L) ? (uint32_t) ((poly[t0 >> 6] >> (t0 & 63)) & 1u) : 0u;
        uint32_t c = (t1 < L) ? (uint32_t) ((poly[t1 >> 6] >> (t1 & 63)) & 1u) : 0u;
        col[j1] = a + c;
        uint32_t y = a + P - c; if (y >= P) y -= P;
        col[j1 + h1] = mulsh(y, tw1[j1], tw1[h1 + j1], P);
    }
    __syncwarp();
    /* Remaining DIF stages lh = logN1 - 2 .. 0 */
    for (int lh = logN1 - 2 ; lh >= 0 ; lh--) {
        int half = 1 << lh, sh = logN1 - 1 - lh;
        for (int b = lane ; b < h1 ; b += 32) {
            int pos = b & (half - 1);
            int p0 = ((b >> lh) << (lh + 1)) + pos, p1 = p0 + half;
            int k = pos << sh;
            uint32_t u = col[p0], v = col[p1];
            uint32_t x = u + v; if (x >= P) x -= P;
            uint32_t y = u + P - v; if (y >= P) y -= P;
            col[p0] = x; col[p1] = mulsh(y, tw1[k], tw1[h1 + k], P);
        }
        __syncwarp();
    }
    __syncthreads();
    uint32_t * out = S + (size_t) le * N + j2_base;
    int tot = N1 << 3;
    for (int idx = threadIdx.x ; idx < tot ; idx += blockDim.x) {
        int r = idx >> 3, c = idx & 7;
        out[(size_t) r * N2 + c] = shm[(size_t) c * stride1 + r];
    }
}

/* Step 2 forward: one row r of length N2 per block, fusing twiddle w^{bitrev(r) * j2} on load */
__global__ void k_2d_fwd_rows(uint32_t * S, int N, int N1, int logN1, int N2, int logN2,
                              const uint32_t * tw, const uint32_t * tw2, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int le = blockIdx.x / N1;
    int r = blockIdx.x % N1;
    uint32_t k1 = __brev((uint32_t) r) >> (32 - logN1);
    uint32_t * row = S + (size_t) le * N + (size_t) r * N2;
    int h = N >> 1;
    int h2 = N2 >> 1;
    for (int t = threadIdx.x ; t < h2 ; t += blockDim.x) {
        uint32_t u = mul_tw_pow(row[t], (size_t) k1 * (size_t) t, h, tw, P);
        uint32_t v = mul_tw_pow(row[t + h2], (size_t) k1 * (size_t) (t + h2), h, tw, P);
        uint32_t a = u + v; if (a >= P) a -= P;
        uint32_t y = u + P - v; if (y >= P) y -= P;
        s[t] = a;
        s[t + h2] = mulsh(y, tw2[t], tw2[h2 + t], P);
    }
    __syncthreads();
    dif_shared(s, N2, logN2, tw2, P);
    for (int t = threadIdx.x ; t < N2 ; t += blockDim.x) row[t] = s[t];
}

/* Step 1 inverse: one row r of length N2 per block (DIT), fusing twiddle w^{-bitrev(r) * j2} on store */
__global__ void k_2d_inv_rows(uint32_t * S, int N, int N1, int logN1, int N2, int logN2,
                              const uint32_t * itw, const uint32_t * itw2, uint32_t P)
{
    extern __shared__ uint32_t s[];
    int le = blockIdx.x / N1;
    int r = blockIdx.x % N1;
    uint32_t k1 = __brev((uint32_t) r) >> (32 - logN1);
    uint32_t * row = S + (size_t) le * N + (size_t) r * N2;
    for (int t = threadIdx.x ; t < N2 ; t += blockDim.x) s[t] = row[t];
    __syncthreads();
    dit_shared(s, N2, logN2, itw2, P);
    int h = N >> 1;
    int h2 = N2 >> 1;
    for (int t = threadIdx.x ; t < h2 ; t += blockDim.x) {
        uint32_t u = s[t], v = mulsh(s[t + h2], itw2[t], itw2[h2 + t], P);
        uint32_t a = u + v; if (a >= P) a -= P;
        uint32_t y = u + P - v; if (y >= P) y -= P;
        row[t] = mul_tw_pow(a, (size_t) k1 * (size_t) t, h, itw, P);
        row[t + h2] = mul_tw_pow(y, (size_t) k1 * (size_t) (t + h2), h, itw, P);
    }
}

/* Step 2 inverse: 8 consecutive columns j2 = j2_base + 0..7 per block (DIT of length N1),
 * scaling by 1/N and packing low bits directly into C (XOR) with zero shared-memory bit buffer. */
__global__ void k_2d_inv_cols_pack(u64 * C, int r_cols, size_t wc, const uint32_t * S, int e0, int RB,
                                   int ci0, int cj0, int N, int N1, int logN1, int N2,
                                   const uint32_t * itw1, uint32_t ninv, size_t u0, size_t nu, uint32_t P)
{
    extern __shared__ uint32_t shm[];
    int ntiles = N2 >> 3;
    int le = blockIdx.x / ntiles;
    int tile = blockIdx.x % ntiles;
    int j2_base = tile << 3;
    const uint32_t * in = S + (size_t) le * N + j2_base;
    int stride1 = N1 + 1;
    int tot = N1 << 3;
    for (int idx = threadIdx.x ; idx < tot ; idx += blockDim.x) {
        int r = idx >> 3, c = idx & 7;
        shm[(size_t) c * stride1 + r] = in[(size_t) r * N2 + c];
    }
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    dit_warp(shm + (size_t) warp * stride1, N1, logN1, itw1, P, lane);
    __syncthreads();
    int e = e0 + le;
    u64 * dst = C + ((size_t) (ci0 + e / RB) * r_cols + (cj0 + e % RB)) * wc;
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(dst);
    uint32_t nq = (uint32_t) (((u64) ninv << 32) / P);
    for (int j1 = threadIdx.x ; j1 < N1 ; j1 += blockDim.x) {
        size_t c_base = (size_t) j1 * N2 + j2_base;
        if (c_base + 8 <= u0 || c_base >= u0 + nu) continue;
        uint32_t m8 = 0;
#pragma unroll
        for (int c = 0 ; c < 8 ; c++) {
            size_t pos = c_base + c;
            if (pos >= u0 && pos < u0 + nu) {
                uint32_t x = mulsh(shm[(size_t) c * stride1 + j1], ninv, nq, P);
                if (x & 1u) m8 |= (1u << c);
            }
        }
        if (!m8) continue;
        if (c_base >= u0) {
            size_t uu0 = c_base - u0;
            uint32_t sh = (uint32_t) (uu0 & 31u);
            size_t w0 = uu0 >> 5;
            uint32_t lo = m8 << sh;
            if (lo) atomicXor(&dst32[w0], lo);
            if (sh > 24u) {
                uint32_t hi = m8 >> (32u - sh);
                if (hi) atomicXor(&dst32[w0 + 1], hi);
            }
        } else {
            for (int c = 0 ; c < 8 ; c++) {
                if (m8 & (1u << c)) {
                    size_t uu = c_base + c - u0;
                    atomicXor(&dst32[uu >> 5], 1u << (uu & 31u));
                }
            }
        }
    }
}

/* ---- Frequency-major transposes & chunked digit expansion / combination ---- */

#define TT 32

/* Direct transpose S[e][f] (ne x N) -> DA[ed][f][i][db][k] (used when full DA fits without chunking) */
__global__ void k_tr_digits_A_direct(int8_t * DA, const uint32_t * S, int ne, int N, size_t nent, int e0,
                                     uint32_t P, int nd, int q, uint32_t w256, uint32_t w256q)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int f0 = blockIdx.x * TT, eb = blockIdx.y * TT;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        tile[y][threadIdx.x] = (e < ne && f < N) ? S[(size_t) e * N + f] : 0;
    }
    __syncthreads();
    uint32_t halfP = P >> 1;
    size_t plane = (size_t) N * nent * nd;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        if (f < N && e < ne) {
            uint32_t yr = tile[threadIdx.x][y];
            size_t ee = (size_t) e0 + e;
            size_t i = ee / (size_t) q, k = ee % (size_t) q;
            size_t o = (size_t) f * nent * nd + i * (size_t) nd * q + k;
            for (int db = 0 ; db < nd ; db++) {
                int32_t x = (yr > halfP) ? (int32_t) yr - (int32_t) P : (int32_t) yr;
                for (int ed = 0 ; ed < nd ; ed++) {
                    int32_t a = (ed == nd - 1) ? x : ((x + 128) & 255) - 128;
                    DA[(size_t) ed * plane + o + (size_t) db * q] = (int8_t) a;
                    x = (x - a) >> 8;
                }
                if (db + 1 < nd) yr = mulsh(yr, w256, w256q, P);
            }
        }
    }
}

/* Transpose S[e][f] (ne x N) -> A_hat[f][e0 + e] (N x nent uint32_t): 4 bytes/entry */
__global__ void k_tr_u32(uint32_t * Ahat, const uint32_t * S, int ne, int N, size_t nent, int e0)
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
        if (f < N && e < ne)
            Ahat[(size_t) f * nent + (size_t) (e0 + e)] = tile[threadIdx.x][y];
    }
}

/* Transpose S[e][f] (ne x N) -> DB[f][d][e0 + e] (balanced base-256 digits, nd bytes/entry) */
__global__ void k_tr_digits_B(int8_t * DB, const uint32_t * S, int ne, int N, size_t nent, int e0, uint32_t P, int nd)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int f0 = blockIdx.x * TT, eb = blockIdx.y * TT;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int e = eb + y, f = f0 + threadIdx.x;
        tile[y][threadIdx.x] = (e < ne && f < N) ? S[(size_t) e * N + f] : 0;
    }
    __syncthreads();
    int32_t halfP = (int32_t) (P >> 1);
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int f = f0 + y, e = eb + threadIdx.x;
        if (f < N && e < ne) {
            uint32_t xr = tile[threadIdx.x][y];
            int32_t x = (xr > (uint32_t) halfP) ? (int32_t) xr - (int32_t) P : (int32_t) xr;
            size_t o = (size_t) f * nd * nent + (size_t) (e0 + e);
            for (int d = 0 ; d < nd ; d++) {
                int32_t a = (d == nd - 1) ? x : ((x + 128) & 255) - 128;
                DB[o + (size_t) d * nent] = (int8_t) a;
                x = (x - a) >> 8;
            }
        }
    }
}

/* Expand A_hat[f0 + df][i * q + k] (fc x ra*q uint32_t) -> DA_chunk[ed][df][i][db][k] (nd*fc*ra*nd*q int8_t).
 * 100% coalesced reads of A_hat and coalesced writes along k. */
__global__ void k_expand_A_chunk(int8_t * DA, const uint32_t * Ahat, int f0, int fc, int ra, int q,
                                 uint32_t P, int nd, uint32_t w256, uint32_t w256q)
{
    size_t nent = (size_t) ra * q;
    size_t tot = (size_t) fc * nent;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    size_t df = idx / nent;
    size_t ee = idx % nent;
    size_t i = ee / (size_t) q;
    size_t k = ee % (size_t) q;
    uint32_t yr = Ahat[(size_t) (f0 + df) * nent + ee];
    size_t plane = (size_t) fc * nent * nd;
    size_t o = df * nent * nd + i * (size_t) nd * q + k;
    uint32_t halfP = P >> 1;
    for (int db = 0 ; db < nd ; db++) {
        int32_t x = (yr > halfP) ? (int32_t) yr - (int32_t) P : (int32_t) yr;
        for (int ed = 0 ; ed < nd ; ed++) {
            int32_t a = (ed == nd - 1) ? x : ((x + 128) & 255) - 128;
            DA[(size_t) ed * plane + o + (size_t) db * q] = (int8_t) a;
            x = (x - a) >> 8;
        }
        if (db + 1 < nd) yr = mulsh(yr, w256, w256q, P);
    }
}

/* Combine G_chunk[sw][df][e] (nd x fc x cplane int32_t) mod P and transpose into C_hat[e][f0 + df] (cplane x N uint32_t) */
struct comb_t { uint32_t wgt[8], wq[8]; uint32_t koffP; uint32_t minv; };
__global__ void k_comb_tr_chunk(uint32_t * Chat, const int32_t * G, int nw, int cplane, int f0, int fc, int N,
                                uint32_t P, comb_t cb)
{
    __shared__ uint32_t tile[TT][TT + 1];
    int eb = blockIdx.x * TT, df0 = blockIdx.y * TT;
    size_t plane = (size_t) fc * cplane;
    for (int y = threadIdx.y ; y < TT ; y += blockDim.y) {
        int df = df0 + y, e = eb + threadIdx.x;
        uint32_t sum = 0;
        if (df < fc && e < cplane) {
            size_t o = (size_t) df * cplane + e;
            for (int sw = 0 ; sw < nw ; sw++) {
                uint32_t g = (uint32_t) G[(size_t) sw * plane + o] + cb.koffP;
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
        int e = eb + y, df = df0 + threadIdx.x;
        if (e < cplane && df < fc)
            Chat[(size_t) e * N + (size_t) (f0 + df)] = tile[threadIdx.x][y];
    }
}

static void ensure_shm_attrs(size_t shm_need)
{
    if (shm_need <= g_max_shm_configured) return;
    cudaFuncSetAttribute(k_ntt_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    cudaFuncSetAttribute(k_inv_pack, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    cudaFuncSetAttribute(k_2d_fwd_cols, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    cudaFuncSetAttribute(k_2d_fwd_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    cudaFuncSetAttribute(k_2d_inv_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    cudaFuncSetAttribute(k_2d_inv_cols_pack, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm_need);
    g_max_shm_configured = shm_need;
}

static bool mul_ntt(u64 * dC, size_t wc, const u64 * dA, size_t wa, const u64 * dB, size_t wb,
                    int p, int q, int r, size_t La, size_t Lb, size_t u0, size_t nu)
{
    size_t Lc = std::max(u0 + nu, La + Lb - 1 - u0);
    int logN = 0; while (((size_t) 1 << logN) < Lc) logN++;
    if (logN < 6) logN = 6;
    if (logN > g_ntt_log_max) return false;
    int N = 1 << logN;
    u64 bound = (u64) q * std::min(La, Lb);
    int pidx = -1;
    for (int idx = 0 ; idx < 2 ; idx++) {
        if (bound < PRIMES[idx].P && ((PRIMES[idx].P - 1) % N) == 0) { pidx = idx; break; }
    }
    if (pidx < 0) return false;
    prime_t const & pr = PRIMES[pidx];
    uint32_t P = pr.P; int nd = pr.nd, nw = 2 * nd - 1;
    tw_cache_entry * twc = get_tw(logN, pidx);
    if (!twc) return false;

    comb_t cb;
    {
        u64 gmax = (u64) q * 128 * 128 * nd;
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

    /* Memory budget: avoid calling cudaMemGetInfo on every small call (use cached total minus
     * a safe margin when N <= 16384; query live free memory for large N >= 32768). */
    size_t budget = 0;
    if (logN <= NTT_LOG_SHM && g_cached_total_mem > ((size_t) 4 << 30)) {
        budget = g_cached_total_mem - ((size_t) 3 << 30);
    } else {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        for (int sl : { 3, 4, 5, 8, 9, 12, 13 }) fr += g_buf.cap[sl];
        budget = fr > ((size_t) 1 << 30) ? fr - ((size_t) 1 << 30) : 0;
    }

    /* Staging buffer S for forward NTT chunks (capped at 128 MB for N >= 131072 so large blocks fit) */
    size_t s_cap = (logN >= 17) ? ((size_t) 128 << 20) : ((size_t) 256 << 20);
    size_t sch = std::max<size_t>(1, s_cap / ((size_t) N * 4));
    size_t needS = sch * (size_t) N * 4;

    /* Fast direct path for small/medium N (<= 8192) when full DA + DB + G fits comfortably in <= 4 GB:
     * skips writing+re-reading A_hat and runs all N frequencies in a single batched GEMM per digit! */
    size_t full_direct_bytes = (size_t) nd * nd * N * p * q
                             + (size_t) nd * N * q * r
                             + (size_t) nd * N * p * r * 4
                             + (size_t) N * p * r * 4
                             + needS;
    bool const use_direct = (logN <= 13) && (full_direct_bytes <= std::min(budget, (size_t) 6 << 30));
    if (use_direct) {
        size_t want_DA   = (size_t) nd * nd * N * p * q;
        size_t want_DB   = (size_t) nd * N * q * r;
        size_t want_G    = (size_t) nd * N * p * r * 4;
        size_t want_Chat = (size_t) N * p * r * 4;
        auto * DA   = (int8_t *)   g_buf.get(3, want_DA);
        auto * DB   = (int8_t *)   g_buf.get(4, want_DB);
        auto * G    = (int32_t *)  g_buf.get(5, want_G);
        auto * Chat = (uint32_t *) g_buf.get(12, want_Chat);
        auto * S    = (uint32_t *) g_buf.get(9, needS);
        if (!DA || !DB || !G || !Chat || !S) {
            for (int sl : { 3, 4, 5, 8, 9, 12, 13 }) g_buf.release(sl);
            DA   = (int8_t *)   g_buf.get(3, want_DA);
            DB   = (int8_t *)   g_buf.get(4, want_DB);
            G    = (int32_t *)  g_buf.get(5, want_G);
            Chat = (uint32_t *) g_buf.get(12, want_Chat);
            S    = (uint32_t *) g_buf.get(9, needS);
            if (!DA || !DB || !G || !Chat || !S) return false;
        }
        uint32_t w256 = 256 % P, w256q = (uint32_t) (((u64) w256 << 32) / P);
        if (g_verbose)
            fprintf(stderr, "# lingen GPU NTT: N=%d P=%u blocks %d x %d (direct)\n", N, P, p, r);
        size_t const shm_1d = (size_t) N * 4;
        ensure_shm_attrs(shm_1d);
        const int NTHR_1D = std::max(128, std::min(1024, N / 16));
        size_t nentA = (size_t) p * q, nentB = (size_t) q * r, cplane = (size_t) p * r;
        for (size_t e0 = 0 ; e0 < nentA ; e0 += sch) {
            int ne = (int) std::min(sch, nentA - e0);
            k_ntt_fwd<<<ne, NTHR_1D, shm_1d>>>(S, dA, q, wa, 0, 0, q, (int) e0, La, N, logN, twc->dtw, P);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_digits_A_direct<<<gr, tb>>>(DA, S, ne, N, nentA, (int) e0, P, nd, q, w256, w256q);
        }
        for (size_t e0 = 0 ; e0 < nentB ; e0 += sch) {
            int ne = (int) std::min(sch, nentB - e0);
            k_ntt_fwd<<<ne, NTHR_1D, shm_1d>>>(S, dB, r, wb, 0, 0, r, (int) e0, Lb, N, logN, twc->dtw, P);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_digits_B<<<gr, tb>>>(DB, S, ne, N, nentB, (int) e0, P, nd);
        }
        int K = nd * q;
        for (int ed = 0 ; ed < nd ; ed++) {
            int32_t one = 1, zero = 0;
            if (cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, r, p, K, &one,
                    DB, CUDA_R_8I, r, (long long) K * r,
                    DA + (size_t) ed * N * p * K, CUDA_R_8I, K, (long long) p * K,
                    &zero, G + (size_t) ed * N * cplane, CUDA_R_32I, r, (long long) cplane,
                    N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        dim3 tb(TT, 8), gr((cplane + TT - 1) / TT, (N + TT - 1) / TT);
        k_comb_tr_chunk<<<gr, tb>>>(Chat, G, nd, (int) cplane, 0, N, N, P, cb);
        k_inv_pack<<<(int) cplane, NTHR_1D, shm_1d>>>(dC, r, wc, Chat, 0, r, 0, 0, N, logN, twc->ditw, twc->ninv, u0, nu, P);
        return cudaGetLastError() == cudaSuccess;
    }

    /* Frequency chunk size fc for DA_chunk + G_chunk:
     * use up to 2 GB when N <= 16384 (so small/medium N run in 1 single chunk!),
     * and ~256 MB when N >= 131072 so more VRAM stays available for larger (RA, RB) blocks. */
    auto calc_fc = [&](int ra, int rb) -> int {
        size_t per_f = (size_t) nd * nd * ra * q + (size_t) nd * ra * rb * 4;
        size_t target = (logN <= NTT_LOG_SHM) ? ((size_t) 2 << 30)
                      : (logN <= 16)          ? ((size_t) 1 << 30)
                                              : ((size_t) 256 << 20);
        size_t fc = std::max<size_t>(256, std::min<size_t>(N, target / std::max<size_t>(1, per_f)));
        if (fc < (size_t) N) fc = std::max<size_t>(TT, (fc / TT) * TT);
        return (int) fc;
    };

    auto need = [&](int ra, int rb) -> size_t {
        int fc = calc_fc(ra, rb);
        size_t a_bytes = (size_t) N * ra * q * 4;              /* A_hat uint32_t */
        size_t b_bytes = (size_t) N * nd * q * rb;             /* DB int8_t */
        size_t c_bytes = (size_t) N * ra * rb * 4;             /* C_hat uint32_t */
        size_t da_bytes = (size_t) nd * nd * fc * ra * q;      /* DA_chunk int8_t */
        size_t g_bytes = (size_t) nd * fc * ra * rb * 4;       /* G_chunk int32_t */
        return a_bytes + b_bytes + c_bytes + da_bytes + g_bytes + needS;
    };

    int RA = 0, RB = 0; bool a_outer = true;
    double best = 1e300;
    auto cands = [](int n) {
        std::vector<int> v;
        v.push_back(n);
        for (int x : { 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 1024, 2048 })
            if (x < n) v.push_back(x);
        return v;
    };
    for (int ra : cands(p)) for (int rb : cands(r)) {
        if (need(ra, rb) > budget) continue;
        double nbA = (p + ra - 1) / ra, nbB = (r + rb - 1) / rb;
        double t_tr = 0.36e-6 * (N / 8192.0) * (logN / 13.0);
        double t_gemm = (double) nd * nd * 2 * N * p * q * r / 180e12 * (1 + 64.0 / std::min(ra, rb));
        for (int ao = 0 ; ao < 2 ; ao++) {
            double tr = ao ? (double) p * q + nbA * q * r : (double) q * r + nbB * p * q;
            double cost = tr * t_tr + t_gemm - 1e-12 * ra * rb;
            if (cost < best) { best = cost; RA = ra; RB = rb; a_outer = ao; }
        }
    }
    if (!RA) return false;

    int FC = calc_fc(RA, RB);
    size_t want_Ahat = (size_t) N * RA * q * 4;
    size_t want_DB   = (size_t) N * nd * q * RB;
    size_t want_Chat = (size_t) N * RA * RB * 4;
    size_t want_DAc  = (size_t) nd * nd * FC * RA * q;
    size_t want_Gc   = (size_t) nd * FC * RA * RB * 4;
    auto * Ahat = (uint32_t *) g_buf.get(3, want_Ahat);
    auto * DB   = (int8_t *)   g_buf.get(4, want_DB);
    auto * Chat = (uint32_t *) g_buf.get(5, want_Chat);
    auto * S    = (uint32_t *) g_buf.get(9, needS);
    auto * DAc  = (int8_t *)   g_buf.get(12, want_DAc);
    auto * Gc   = (int32_t *)  g_buf.get(13, want_Gc);
    if (!Ahat || !DB || !Chat || !S || !DAc || !Gc) {
        for (int sl : { 3, 4, 5, 8, 9, 12, 13 }) g_buf.release(sl);
        Ahat = (uint32_t *) g_buf.get(3, want_Ahat);
        DB   = (int8_t *)   g_buf.get(4, want_DB);
        Chat = (uint32_t *) g_buf.get(5, want_Chat);
        S    = (uint32_t *) g_buf.get(9, needS);
        DAc  = (int8_t *)   g_buf.get(12, want_DAc);
        Gc   = (int32_t *)  g_buf.get(13, want_Gc);
        if (!Ahat || !DB || !Chat || !S || !DAc || !Gc) return false;
    }

    uint32_t w256 = 256 % P, w256q = (uint32_t) (((u64) w256 << 32) / P);
    if (g_verbose)
        fprintf(stderr, "# lingen GPU NTT: N=%d P=%u blocks %d x %d (fc=%d), %s outer%s\n",
                N, P, RA, RB, FC, a_outer ? "A" : "B", logN > NTT_LOG_SHM ? " [2D]" : "");

    bool const is_2d = logN > NTT_LOG_SHM;
    int const N1 = is_2d ? (1 << twc->logN1) : N;
    int const N2 = is_2d ? (1 << twc->logN2) : 1;
    size_t const shm_1d = (size_t) N * 4;
    size_t const shm_2d_cols = (size_t) (N1 + 1) * 8 * 4;
    size_t const shm_2d_rows = (size_t) N2 * 4;
    ensure_shm_attrs(is_2d ? std::max(shm_2d_cols, shm_2d_rows) : shm_1d);

    const int NTHR_1D = std::max(128, std::min(1024, N / 16));
    const int NTHR_2D_ROW = std::max(128, std::min(1024, N2 / 4));

    auto fwd = [&](int ne, const u64 * src, int srcw, size_t ww, int i0, int j0, int ncol, int e0, size_t L) {
        if (!is_2d) {
            k_ntt_fwd<<<ne, NTHR_1D, shm_1d>>>(S, src, srcw, ww, i0, j0, ncol, e0, L, N, logN, twc->dtw, P);
        } else {
            int ntiles = N2 >> 3;
            k_2d_fwd_cols<<<ne * ntiles, 256, shm_2d_cols>>>(
                    S, src, srcw, ww, i0, j0, ncol, e0, L, N, N1, twc->logN1, N2, twc->dtw1, P);
            k_2d_fwd_rows<<<ne * N1, NTHR_2D_ROW, shm_2d_rows>>>(
                    S, N, N1, twc->logN1, N2, twc->logN2, twc->dtw, twc->dtw2, P);
        }
    };

    auto inv_buf = [&](const uint32_t * buf, int ne, int e0, int rb, int i0, int j0) {
        if (!is_2d) {
            k_inv_pack<<<ne, NTHR_1D, shm_1d>>>(dC, r, wc, buf, e0, rb, i0, j0, N, logN, twc->ditw, twc->ninv, u0, nu, P);
        } else {
            /* buf is Chat (writable); run row DIT in place, then col DIT + pack into dC */
            uint32_t * wbuf = const_cast<uint32_t *>(buf);
            k_2d_inv_rows<<<ne * N1, NTHR_2D_ROW, shm_2d_rows>>>(
                    wbuf, N, N1, twc->logN1, N2, twc->logN2, twc->ditw, twc->ditw2, P);
            int ntiles = N2 >> 3;
            k_2d_inv_cols_pack<<<ne * ntiles, 256, shm_2d_cols>>>(
                    dC, r, wc, wbuf, e0, rb, i0, j0, N, N1, twc->logN1, N2, twc->ditw1, twc->ninv, u0, nu, P);
        }
    };

    auto transform_A = [&](int i0, int ra) {
        size_t nent = (size_t) ra * q;
        for (size_t e0 = 0 ; e0 < nent ; e0 += sch) {
            int ne = (int) std::min(sch, nent - e0);
            fwd(ne, dA, q, wa, i0, 0, q, (int) e0, La);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_u32<<<gr, tb>>>(Ahat, S, ne, N, nent, (int) e0);
        }
    };

    auto transform_B = [&](int j0, int rb) {
        size_t nent = (size_t) q * rb;
        for (size_t e0 = 0 ; e0 < nent ; e0 += sch) {
            int ne = (int) std::min(sch, nent - e0);
            fwd(ne, dB, r, wb, 0, j0, rb, (int) e0, Lb);
            dim3 tb(TT, 8), gr((N + TT - 1) / TT, (ne + TT - 1) / TT);
            k_tr_digits_B<<<gr, tb>>>(DB, S, ne, N, nent, (int) e0, P, nd);
        }
    };

    auto block = [&](int i0, int ra, int j0, int rb) -> bool {
        size_t cplane = (size_t) ra * rb;
        int K = nd * q;
        for (int f0 = 0 ; f0 < N ; f0 += FC) {
            int fc = std::min(FC, N - f0);
            size_t totA = (size_t) fc * ra * q;
            k_expand_A_chunk<<<(totA + 255) / 256, 256>>>(DAc, Ahat, f0, fc, ra, q, P, nd, w256, w256q);
            const int8_t * DBf = DB + (size_t) f0 * K * rb;
            for (int ed = 0 ; ed < nd ; ed++) {
                int32_t one = 1, zero = 0;
                if (cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, rb, ra, K, &one,
                        DBf, CUDA_R_8I, rb, (long long) K * rb,
                        DAc + (size_t) ed * fc * ra * K, CUDA_R_8I, K, (long long) ra * K,
                        &zero, Gc + (size_t) ed * fc * cplane, CUDA_R_32I, rb, (long long) cplane,
                        fc, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }
            dim3 tb(TT, 8), gr((cplane + TT - 1) / TT, (fc + TT - 1) / TT);
            k_comb_tr_chunk<<<gr, tb>>>(Chat, Gc, nd, (int) cplane, f0, fc, N, P, cb);
        }
        /* Inverse transform directly from Chat (entry-major cplane x N) into dC */
        inv_buf(Chat, (int) cplane, 0, rb, i0, j0);
        return true;
    };

    if (a_outer) {
        for (int i0 = 0 ; i0 < p ; i0 += RA) {
            int ra = std::min(RA, p - i0);
            transform_A(i0, ra);
            for (int j0 = 0 ; j0 < r ; j0 += RB) {
                int rb = std::min(RB, r - j0);
                if (RB < r || i0 == 0) transform_B(j0, rb);
                if (!block(i0, ra, j0, rb)) return false;
            }
        }
    } else {
        for (int j0 = 0 ; j0 < r ; j0 += RB) {
            int rb = std::min(RB, r - j0);
            transform_B(j0, rb);
            for (int i0 = 0 ; i0 < p ; i0 += RA) {
                int ra = std::min(RA, p - i0);
                if (RA < p || j0 == 0) transform_A(i0, ra);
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
    if (Lc > ((size_t) 1 << g_ntt_log_max)) return 0;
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
    /* compacted into a pinned buffer by the persistent host pool, then one copy each */
    auto upload = [&](u64 *& pbuf, size_t & pcap, u64 * dst, const u64 * src, size_t ne, size_t w, size_t w0) -> bool {
        size_t n = ne * w0;
        if (!pin_reserve(pbuf, pcap, n))
            return cudaMemcpy2D(dst, w0 * 8, src, w * 8, w0 * 8, ne, cudaMemcpyHostToDevice) == cudaSuccess;
        u64 * stage = pbuf;
        g_pool.run(ne, n, [=](size_t e0, size_t e1) {
            if (w == w0) memcpy(stage + e0 * w0, src + e0 * w, (e1 - e0) * w0 * 8);
            else for (size_t e = e0 ; e < e1 ; e++) memcpy(stage + e * w0, src + e * w, w0 * 8);
        });
        return cudaMemcpyAsync(dst, stage, n * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!upload(g_pin_A, g_pin_A_cap, dA, A, (size_t) p * q, wa, wa0)
     || !upload(g_pin_B, g_pin_B_cap, dB, B, (size_t) q * r, wb, wb0)) { cudaGetLastError(); return 0; }
    cudaMemsetAsync(dC, 0, (size_t) p * r * nwc * 8);
    if (g_verbose) cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    bool ok = (std::min(La, Lb) <= SHORT_MAX)
        ? mul_short(dC, nwc, dA, wa0, dB, wb0, p, q, r, La, Lb, u0, nu)
        : mul_ntt(dC, nwc, dA, wa0, dB, wb0, p, q, r, La, Lb, u0, nu);
    if (ok && g_verbose) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) {
        fprintf(stderr, "# lingen GPU: %s on %ux%ux%u, lengths %zu x %zu failed (%s); computing it on the CPU\n",
                std::min(La, Lb) <= SHORT_MAX ? "batched GEMM" : "NTT", p, q, r, La, Lb,
                cudaGetErrorString(cudaGetLastError()));
        g_buf.release_all();
        free_tw_cache();
        return 0;
    }
    auto t2 = std::chrono::steady_clock::now();
    /* back through a pinned buffer (reused), then XORed into C */
    size_t nC = (size_t) p * r * nwc;
    std::vector<u64> R;
    u64 * src = pin_reserve(g_pin, g_pin_cap, nC) ? g_pin : nullptr;
    if (!src) { R.resize(nC); src = R.data(); }
    if (cudaMemcpy(src, dC, nC * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        g_buf.release_all();
        free_tw_cache();
        return 0;
    }
    g_pool.run((size_t) p * r, nC, [=](size_t e0, size_t e1) {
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
