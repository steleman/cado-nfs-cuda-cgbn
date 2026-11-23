/* Large integer multiplication on the GPU; see sqrt_gpu_mul.h. */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <map>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>
#include <unistd.h>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "cado_cuda_check.cuh"
#include "gpu_claim.h"

#include "sqrt_gpu_mul.h"
#include "sqrt_gpu_mul_dev.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {           \
    fprintf(stderr, "sqrt GPU: %s failed at %s:%d: %s\n", #x,               \
            __FILE__, __LINE__, cudaGetErrorString(e_)); abort(); } } while (0)

#define NP 3            /* primes */
#define LOG2_MAX 40     /* the primes are c 2^40 + 1 */

struct prime_t {
    uint64_t p, minv, r2;       /* modulus, -p^-1 mod 2^64, 2^128 mod p */
    uint64_t w0;                /* a root of unity of order 2^40 */
};

/* ---- host arithmetic ---- */

static uint64_t mulmod_h(uint64_t a, uint64_t b, uint64_t m)
{
    return (uint64_t) ((unsigned __int128) a * b % m);
}

static uint64_t powmod_h(uint64_t a, uint64_t e, uint64_t m)
{
    uint64_t r = 1;
    for ( ; e ; e >>= 1, a = mulmod_h(a, a, m))
        if (e & 1) r = mulmod_h(r, a, m);
    return r;
}

/* deterministic for n < 3.3e24 */
static bool is_prime_h(uint64_t n)
{
    if (n < 2) return false;
    static const uint64_t B[] = { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (uint64_t b : B) if (n % b == 0) return n == b;
    uint64_t d = n - 1;
    int s = 0;
    while (!(d & 1)) { d >>= 1; s++; }
    for (uint64_t b : B) {
        uint64_t x = powmod_h(b, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int i = 1; i < s && comp; i++) {
            x = mulmod_h(x, x, n);
            if (x == n - 1) comp = false;
        }
        if (comp) return false;
    }
    return true;
}

/* ---- device arithmetic: Montgomery, m odd, m < 2^63 ---- */

__device__ __forceinline__ uint64_t redc(uint64_t hi, uint64_t lo, uint64_t m, uint64_t minv)
{
    const uint64_t q = lo * minv;
    const uint64_t r = hi + __umul64hi(q, m) + (lo != 0);
    return r >= m ? r - m : r;
}
__device__ __forceinline__ uint64_t mulredc(uint64_t a, uint64_t b, uint64_t m, uint64_t minv)
{
    return redc(__umul64hi(a, b), a * b, m, minv);
}
__device__ __forceinline__ uint64_t addm(uint64_t a, uint64_t b, uint64_t m)
{
    uint64_t r = a + b;
    return r >= m ? r - m : r;
}
__device__ __forceinline__ uint64_t subm(uint64_t a, uint64_t b, uint64_t m)
{
    return a >= b ? a - b : a + m - b;
}

__constant__ prime_t c_pr[NP];

/* Batches: m products at once, each transform of size N, M = m N; the
 * residues of prime j are A[j M + k N + i] for product k. */

/* the operands (n limbs each, every sa limbs), reduced mod each prime, in
 * Montgomery form, padded to N */
__global__ void load_kernel(uint64_t * A, const uint64_t * a, size_t n, size_t sa,
        size_t N, size_t M)
{
    const int j = blockIdx.y;
    const prime_t P = c_pr[j];
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < M;
            i += (size_t) gridDim.x * blockDim.x) {
        const size_t k = i / N, ii = i % N;
        const uint64_t x = ii < n ? a[k * sa + ii] % P.p : 0;
        A[j * M + i] = mulredc(x, P.r2, P.p, P.minv);
    }
}

/* T[k] = w^k (Montgomery), k < N/2, w of order N (or its inverse) */
__global__ void twiddle_kernel(uint64_t * T, size_t half, const uint64_t * wR)
{
    const int j = blockIdx.y;
    const prime_t P = c_pr[j];
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < half;
            k += (size_t) gridDim.x * blockDim.x) {
        uint64_t r = mulredc(1, P.r2, P.p, P.minv);     /* 1 */
        uint64_t b = wR[j];
        for (size_t e = k; e; e >>= 1, b = mulredc(b, b, P.p, P.minv))
            if (e & 1) r = mulredc(r, b, P.p, P.minv);
        T[j * half + k] = r;
    }
}

/* one stage of the forward transform (decimation in frequency): blocks of
 * len = 2 h, natural order in, bit-reversed order out after all stages */
__global__ void dif_stage(uint64_t * A, size_t N, size_t M, size_t h, const uint64_t * T)
{
    const int j = blockIdx.y;
    const prime_t P = c_pr[j];
    uint64_t * a = A + j * M;
    const uint64_t * t = T + j * (N / 2);
    const size_t stride = N / (2 * h);
    /* the blocks of 2h never straddle two products (2h divides N) */
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < M / 2;
            i += (size_t) gridDim.x * blockDim.x) {
        const size_t jj = i % h, blk = i / h;
        const size_t i0 = blk * 2 * h + jj, i1 = i0 + h;
        const uint64_t u = a[i0], v = a[i1];
        a[i0] = addm(u, v, P.p);
        a[i1] = mulredc(subm(u, v, P.p), t[jj * stride], P.p, P.minv);
    }
}

/* one stage of the inverse transform (decimation in time) */
__global__ void dit_stage(uint64_t * A, size_t N, size_t M, size_t h, const uint64_t * T)
{
    const int j = blockIdx.y;
    const prime_t P = c_pr[j];
    uint64_t * a = A + j * M;
    const uint64_t * t = T + j * (N / 2);
    const size_t stride = N / (2 * h);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < M / 2;
            i += (size_t) gridDim.x * blockDim.x) {
        const size_t jj = i % h, blk = i / h;
        const size_t i0 = blk * 2 * h + jj, i1 = i0 + h;
        const uint64_t u = a[i0];
        const uint64_t v = mulredc(a[i1], t[jj * stride], P.p, P.minv);
        a[i0] = addm(u, v, P.p);
        a[i1] = subm(u, v, P.p);
    }
}

__global__ void pointwise_kernel(uint64_t * A, const uint64_t * B, size_t N)
{
    const int j = blockIdx.y;
    const prime_t P = c_pr[j];
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < N;
            i += (size_t) gridDim.x * blockDim.x)
        A[j * N + i] = mulredc(A[j * N + i], B[j * N + i], P.p, P.minv);
}

struct ninv_t { uint64_t v[NP]; };   /* N^-1 mod p_j (plain) */

struct crt_t {
    uint64_t p1_inv_mod_p2R;    /* (p1^-1 mod p2) * R mod p2 */
    uint64_t p1p2_inv_mod_p3R;  /* ((p1 p2)^-1 mod p3) * R mod p3 */
    uint64_t p1_mod_p3R;        /* (p1 mod p3) * R mod p3 */
    uint64_t p1p2[2];           /* p1 p2, two limbs */
};
__constant__ crt_t c_crt;

/* coefficient ii of product k of the convolution, as 3 limbs, at
 * out[3 (k nr + ii)] */
__global__ void crt_kernel(uint64_t * out, const uint64_t * A, size_t N, size_t M,
        size_t nr, size_t m, ninv_t ninv)
{
    const prime_t P1 = c_pr[0], P2 = c_pr[1], P3 = c_pr[2];
    for (size_t ci = (size_t) blockIdx.x * blockDim.x + threadIdx.x; ci < m * nr;
            ci += (size_t) gridDim.x * blockDim.x) {
        const size_t i = (ci / nr) * N + ci % nr;
        /* residues: Montgomery form v R; times N^-1 and out of it */
        const uint64_t r1 = mulredc(A[i], ninv.v[0], P1.p, P1.minv);
        const uint64_t r2 = mulredc(A[M + i], ninv.v[1], P2.p, P2.minv);
        const uint64_t r3 = mulredc(A[2 * M + i], ninv.v[2], P3.p, P3.minv);
        /* Garner: x = x1 + p1 x2 + p1 p2 x3 */
        const uint64_t x1 = r1;
        const uint64_t x2 = mulredc(subm(r2, x1 % P2.p, P2.p), c_crt.p1_inv_mod_p2R,
                P2.p, P2.minv);
        /* t = (x1 + p1 x2) mod p3 */
        const uint64_t t = addm(x1 % P3.p, mulredc(x2 % P3.p, c_crt.p1_mod_p3R, P3.p, P3.minv), P3.p);
        const uint64_t x3 = mulredc(subm(r3, t, P3.p), c_crt.p1p2_inv_mod_p3R, P3.p, P3.minv);
        /* assemble: p1 x2 (2 limbs) + p1p2 x3 (3 limbs) + x1 */
        uint64_t l0 = P1.p * x2, l1 = __umul64hi(P1.p, x2), l2 = 0;
        uint64_t s;
        s = l0 + x1; l1 += s < l0; l0 = s;
        const uint64_t m0 = c_crt.p1p2[0] * x3;
        const uint64_t m1 = __umul64hi(c_crt.p1p2[0], x3) + c_crt.p1p2[1] * x3;
        const uint64_t c1 = m1 < c_crt.p1p2[1] * x3;
        const uint64_t m2 = __umul64hi(c_crt.p1p2[1], x3) + c1;
        s = l0 + m0; uint64_t c = s < l0; l0 = s;
        s = l1 + m1; uint64_t cc = s < l1; s += c; cc += s < c; l1 = s;
        l2 = m2 + cc;
        out[3 * ci] = l0;
        out[3 * ci + 1] = l1;
        out[3 * ci + 2] = l2;
    }
}

/* ---- carries on the GPU ----
 * The product is r = sum of out[i] (3 limbs) 2^(64 i). At limb k:
 * s_k = out[3k] + out[3(k-1)+1] + out[3(k-2)+2] < 3 2^64 (two limbs, the
 * high one <= 2); x_k = lo(s_k) + hi(s_{k-1}) gives y_k = x_k mod 2^64 and a
 * carry g_k; then the carries ripple through the limbs y_k = 2^64 - 1 (p_k):
 * a carry-lookahead scan over (g, p) gives each limb its incoming carry. */
__device__ __forceinline__ void sum_at(const uint64_t * out, size_t k,
        uint64_t & lo, uint64_t & hi)
{
    lo = out[3 * k];
    hi = 0;
    if (k >= 1) { const uint64_t v = out[3 * (k - 1) + 1]; lo += v; hi += lo < v; }
    if (k >= 2) { const uint64_t v = out[3 * (k - 2) + 2]; lo += v; hi += lo < v; }
}

/* m products of nr limbs, the result of product q at r + q sr; the flags
 * are contiguous (q nr + k). No carry crosses from one product to the next:
 * each product fits its nr limbs. */
__global__ void carry_local_kernel(uint64_t * r, size_t sr, uint8_t * gp,
        const uint64_t * out, size_t nr, size_t m)
{
    for (size_t c = (size_t) blockIdx.x * blockDim.x + threadIdx.x; c < m * nr;
            c += (size_t) gridDim.x * blockDim.x) {
        const size_t q = c / nr, k = c % nr;
        const uint64_t * o = out + 3 * q * nr;
        uint64_t lo, hi, plo, phi = 0;
        sum_at(o, k, lo, hi);
        if (k >= 1) sum_at(o, k - 1, plo, phi);
        const uint64_t y = lo + phi;
        const uint8_t g = y < lo;
        r[q * sr + k] = y;
        gp[c] = (uint8_t) (g | ((y == ~(uint64_t) 0) << 1));
    }
}

/* (g, p) of a then b (a earlier): g = g_b | (p_b & g_a), p = p_a & p_b */
struct carry_op {
    __device__ __forceinline__ uint8_t operator()(uint8_t a, uint8_t b) const
    {
        const uint8_t g = (b & 1) | ((b >> 1) & a & 1);
        const uint8_t pp = (a >> 1) & (b >> 1) & 1;
        return (uint8_t) (g | (pp << 1));
    }
};

__global__ void carry_apply_kernel(uint64_t * r, size_t sr, const uint8_t * cin,
        size_t nr, size_t m)
{
    for (size_t c = (size_t) blockIdx.x * blockDim.x + threadIdx.x; c < m * nr;
            c += (size_t) gridDim.x * blockDim.x)
        r[(c / nr) * sr + c % nr] += cin[c] & 1;
}

/* ---- host ---- */

namespace {
/* shared: the primes, the twiddle tables.
 * The GPUs: every visible one (sqrt runs alone, after the sieving), each
 * thread (one dependency) on one of them in turn; one if a device is
 * given (sgm_init_device, CADO_SQRT_GPU_DEVICE, MPI or Slurm local
 * rank).
 * CADO_GPU_SIMULATE_NDEV=n makes n logical GPUs on the physical ones
 * (testing). */
struct state_t {
    bool ok = false;
    std::vector<int> devs;      /* logical GPU -> physical device */
    prime_t pr[NP];
    /* (logical GPU, log2 N) -> fwd, inv */
    std::map<std::pair<int, int>, std::pair<uint64_t *, uint64_t *>> twiddles;
    std::atomic<unsigned> next_dev { 0 };
    std::mutex lock;            /* for twiddles and the counters */
    double seconds = 0;
    unsigned long calls = 0;
    unsigned long cpu_calls = 0;        /* products left to GMP */
    /* per physical device: the memory the large products may take
     * together (several threads multiply at once; their buffers alone
     * can exceed the device's memory) */
    struct gate_t {
        std::mutex m;
        std::condition_variable cv;
        size_t budget = 0, used = 0;
    };
    std::map<int, std::unique_ptr<gate_t>> gates;
    size_t twiddle_bytes = 0;
};
state_t S;

/* per thread: a stream and buffers, so that the products of several
 * threads run at the same time */
struct thread_ctx {
    bool init = false;
    int dev = 0;                /* logical GPU */
    int pdev = 0;               /* its device */
    cudaStream_t stream;
    uint64_t * d_a = nullptr; uint64_t * d_A = nullptr; uint64_t * d_B = nullptr;
    uint64_t * d_out = nullptr;
    size_t cap_N = 0, cap_in = 0;
    uint64_t * h_out = nullptr; size_t cap_hout = 0;
    uint64_t * d_w = nullptr;
    /* carries: (g, p) flags, incoming carries, CUB scratch */
    uint8_t * d_gp = nullptr, * d_cin = nullptr;
    void * d_cub = nullptr;
    size_t cap_carry = 0, cap_cub = 0;
    ~thread_ctx() {
        if (!init) return;
        cudaSetDevice(pdev);
        cudaFree(d_a); cudaFree(d_A); cudaFree(d_B); cudaFree(d_out);
        cudaFree(d_gp); cudaFree(d_cin); cudaFree(d_cub);
        cudaFree(d_w); cudaFreeHost(h_out);
        cudaStreamDestroy(stream);
    }
};
thread_ctx & ctx()
{
    static thread_local thread_ctx c;
    if (!c.init) {
        c.init = true;
        c.dev = (int) (S.next_dev++ % S.devs.size());
        c.pdev = S.devs[c.dev];
        CK(cudaSetDevice(c.pdev));
        CK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        CK(cudaMalloc(&c.d_w, NP * sizeof(uint64_t)));
    }
    return c;
}
}

static uint64_t to_mont_h(uint64_t x, uint64_t p)
{
    return (uint64_t) (((unsigned __int128) (x % p) << 64) % p);
}

static int sgm_forced_device = -1;

int sgm_init_device(int device)
{
    sgm_forced_device = device;
    return sgm_init();
}

int sgm_init(void)
{
    static std::once_flag once;
    std::call_once(once, [] {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return;
        const char * e = getenv("CADO_SQRT_GPU_DEVICE");
        if (!e) e = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
        if (!e) e = getenv("SLURM_LOCALID");
        std::vector<int> cand;
        if (sgm_forced_device >= 0) {
            cand.push_back(sgm_forced_device % ndev);
        } else if (e) {
            cand.push_back(atoi(e) % ndev);
        } else {
            int n = ndev;
            if (const char * sim = getenv("CADO_GPU_SIMULATE_NDEV"))
                if (atoi(sim) > 0) n = atoi(sim);
            for (int k = 0; k < n; k++) cand.push_back(k % ndev);
        }
        for (int d : cand) {
            CK(cudaSetDevice(d));
            if (cado_cuda_can_run("sqrt GPU multiplication"))
                S.devs.push_back(d);
        }
        if (S.devs.empty()) return;
        /* the three largest primes c 2^40 + 1 below 2^62 */
        int k = 0;
        for (uint64_t c = (((uint64_t) 1 << 62) - 1) >> LOG2_MAX; k < NP; c--) {
            const uint64_t p = (c << LOG2_MAX) + 1;
            if (p >> 61 == 0) abort();
            if (!is_prime_h(p)) continue;
            prime_t & P = S.pr[k++];
            P.p = p;
            uint64_t inv = p;
            for (int i = 0; i < 6; i++) inv *= 2 - p * inv;
            P.minv = -inv;
            const unsigned __int128 R = ((unsigned __int128) 1 << 64) % p;
            P.r2 = (uint64_t) (R * R % p);
            /* a non-residue g: g^c has order 2^40 */
            uint64_t g = 3;
            while (powmod_h(g, (p - 1) / 2, p) == 1) g++;
            P.w0 = powmod_h(g, c, p);
        }
        /* the constants on every device used */
        crt_t C;
        const uint64_t p1 = S.pr[0].p, p2 = S.pr[1].p, p3 = S.pr[2].p;
        C.p1_inv_mod_p2R = to_mont_h(powmod_h(p1 % p2, p2 - 2, p2), p2);
        const uint64_t p1p2_mod_p3 = mulmod_h(p1 % p3, p2 % p3, p3);
        C.p1p2_inv_mod_p3R = to_mont_h(powmod_h(p1p2_mod_p3, p3 - 2, p3), p3);
        C.p1_mod_p3R = to_mont_h(p1 % p3, p3);
        const unsigned __int128 pp = (unsigned __int128) p1 * p2;
        C.p1p2[0] = (uint64_t) pp;
        C.p1p2[1] = (uint64_t) (pp >> 64);
        std::vector<int> done;
        for (int d : S.devs) {
            if (std::find(done.begin(), done.end(), d) != done.end()) continue;
            done.push_back(d);
            CK(cudaSetDevice(d));
            CK(cudaMemcpyToSymbol(c_pr, S.pr, sizeof(S.pr)));
            CK(cudaMemcpyToSymbol(c_crt, &C, sizeof(C)));
        }
        for (int d : S.devs) {
            if (S.gates.count(d)) continue;
            CK(cudaSetDevice(d));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            auto g = std::unique_ptr<state_t::gate_t>(new state_t::gate_t);
            g->budget = fr / 10 * 9;
            S.gates[d] = std::move(g);
        }
        S.ok = true;
    });
    return S.ok;
}

/* cudaMalloc that returns false (and clears the error) instead of
 * aborting when the device has no memory left */
static bool try_alloc(uint64_t ** p, size_t bytes)
{
    *p = nullptr;
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) return true;
    if (e != cudaErrorMemoryAllocation) CK(e);
    cudaGetLastError();
    *p = nullptr;
    return false;
}

/* the tables for N = 2^lg (made once, under the lock); nullptrs if the
 * device has no memory for them */
static std::pair<const uint64_t *, const uint64_t *> twiddles(int lg)
{
    thread_ctx & c = ctx();     /* the calling thread's GPU */
    std::lock_guard<std::mutex> g(S.lock);
    auto const key = std::make_pair(c.dev, lg);
    auto it = S.twiddles.find(key);
    if (it != S.twiddles.end()) return it->second;
    const size_t N = (size_t) 1 << lg, half = N / 2;
    uint64_t * f, * iv;
    if (!try_alloc(&f, NP * half * sizeof(uint64_t) + 8))
        return { nullptr, nullptr };
    if (!try_alloc(&iv, NP * half * sizeof(uint64_t) + 8)) {
        cudaFree(f);
        return { nullptr, nullptr };
    }
    S.twiddle_bytes += 2 * (NP * half * sizeof(uint64_t) + 8);
    uint64_t w[NP], wi[NP];
    for (int j = 0; j < NP; j++) {
        const uint64_t p = S.pr[j].p;
        const uint64_t x = powmod_h(S.pr[j].w0, (uint64_t) 1 << (LOG2_MAX - lg), p);
        w[j] = to_mont_h(x, p);
        wi[j] = to_mont_h(powmod_h(x, p - 2, p), p);
    }
    const dim3 grid(256, NP);
    if (half) {
        CK(cudaMemcpyAsync(c.d_w, w, sizeof(w), cudaMemcpyHostToDevice, c.stream));
        twiddle_kernel<<<grid, 256, 0, c.stream>>>(f, half, c.d_w);
        CK(cudaStreamSynchronize(c.stream));
        CK(cudaMemcpyAsync(c.d_w, wi, sizeof(wi), cudaMemcpyHostToDevice, c.stream));
        twiddle_kernel<<<grid, 256, 0, c.stream>>>(iv, half, c.d_w);
        CK(cudaStreamSynchronize(c.stream));
    }
    return S.twiddles[key] = { f, iv };
}

static double now()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void transform(cudaStream_t st, uint64_t * A, const uint64_t * a, size_t n,
        size_t sa, int lg, size_t m, const uint64_t * T)
{
    const size_t N = (size_t) 1 << lg, M = m * N;
    const unsigned blocks = (unsigned) std::min<size_t>(4096, (M / 2 + 255) / 256);
    const dim3 grid(blocks ? blocks : 1, NP);
    load_kernel<<<grid, 256, 0, st>>>(A, a, n, sa, N, M);
    for (size_t h = N / 2; h >= 1; h /= 2)
        dif_stage<<<grid, 256, 0, st>>>(A, N, M, h, T);
}

/* products with N >= this have their buffers allocated for them only
 * (and counted against the device's gate); smaller ones use buffers kept
 * by the thread */
#define CACHE_MAX_N ((size_t) 1 << 21)

namespace {
/* the large buffers of one product, and its share of the gate */
struct big_bufs {
    state_t::gate_t * g = nullptr;
    size_t bytes = 0;
    uint64_t * d_A = nullptr, * d_B = nullptr, * d_out = nullptr, * d_a = nullptr;
    void release() {
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_out); cudaFree(d_a);
        d_A = d_B = d_out = d_a = nullptr;
        if (g) {
            std::lock_guard<std::mutex> l(g->m);
            g->used -= bytes;
            g->cv.notify_all();
            g = nullptr;
        }
    }
    ~big_bufs() { release(); }
};
}

/* the transform buffers (not d_a: sgm_mul's inputs and result, which a
 * large product of mul_dev may be working on) */
static void free_cache(thread_ctx & c)
{
    cudaFree(c.d_A); cudaFree(c.d_B); cudaFree(c.d_out);
    c.d_A = c.d_B = c.d_out = nullptr;
    c.cap_N = 0;
}

/* d_r[0 .. nr) = the carries of d_out (nr coefficients); false if no
 * memory for the scratch */
static bool carries(thread_ctx & c, uint64_t * d_r, size_t sr, const uint64_t * d_out,
        size_t nr, size_t m)
{
    const size_t tot = nr * m;
    if (tot > c.cap_carry) {
        cudaFree(c.d_gp); cudaFree(c.d_cin);
        c.d_gp = c.d_cin = nullptr;
        c.cap_carry = 0;
        if (cudaMalloc(&c.d_gp, tot) != cudaSuccess
                || cudaMalloc(&c.d_cin, tot) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(c.d_gp); cudaFree(c.d_cin);
            c.d_gp = c.d_cin = nullptr;
            return false;
        }
        c.cap_carry = tot;
    }
    size_t need = 0;
    CK(cub::DeviceScan::ExclusiveScan(nullptr, need, c.d_gp, c.d_cin,
                carry_op(), (uint8_t) 2, tot, c.stream));
    if (need > c.cap_cub) {
        cudaFree(c.d_cub);
        c.d_cub = nullptr;
        c.cap_cub = 0;
        if (cudaMalloc(&c.d_cub, need) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        c.cap_cub = need;
    }
    const unsigned blocks = (unsigned) std::min<size_t>(8192, (tot + 255) / 256);
    carry_local_kernel<<<blocks, 256, 0, c.stream>>>(d_r, sr, c.d_gp, d_out, nr, m);
    size_t have = c.cap_cub;
    CK(cub::DeviceScan::ExclusiveScan(c.d_cub, have, c.d_gp, c.d_cin,
                carry_op(), (uint8_t) 2, tot, c.stream));
    carry_apply_kernel<<<blocks, 256, 0, c.stream>>>(d_r, sr, c.d_cin, nr, m);
    return true;
}

/* m products: d_r + k sr [0 .. wa+wb) = (d_a + k sa)[0 .. wa) *
 * (d_b + k sb)[0 .. wb), everything on the calling thread's GPU, in its
 * stream. The results must not overlap the inputs. Returns false (results
 * not written) if the GPU has no memory for it. */
static bool mul_batch(thread_ctx & c, uint64_t * d_r, size_t sr,
        const uint64_t * d_a, size_t sa, size_t wa,
        const uint64_t * d_b, size_t sb, size_t wb, size_t m)
{
    const size_t nr = wa + wb;
    int lg = 1;
    while (((size_t) 1 << lg) < nr) lg++;
    const size_t N = (size_t) 1 << lg, M = m * N;
    const bool square = d_a == d_b && wa == wb && sa == sb;

    big_bufs big;
    uint64_t * d_A, * d_B, * d_out;
    if (M >= CACHE_MAX_N) {
        /* wait until the products in progress on this GPU leave room
         * (one alone may always try) */
        state_t::gate_t & g = *S.gates.at(c.pdev);
        const size_t bytes = (2 * NP * M + 3 * m * nr) * sizeof(uint64_t)
            + 2 * NP * (N / 2) * sizeof(uint64_t);  /* twiddles if new */
        {
            std::unique_lock<std::mutex> l(g.m);
            g.cv.wait(l, [&] { return g.used == 0 || g.used + bytes <= g.budget; });
            g.used += bytes;
        }
        big.g = &g;
        big.bytes = bytes;
        /* this thread's small buffers are not needed meanwhile */
        free_cache(c);
        if (!try_alloc(&big.d_A, NP * M * sizeof(uint64_t))
                || (!square && !try_alloc(&big.d_B, NP * M * sizeof(uint64_t)))
                || !try_alloc(&big.d_out, 3 * m * nr * sizeof(uint64_t)))
            return false;
        d_A = big.d_A; d_B = big.d_B; d_out = big.d_out;
    } else {
        if (M > c.cap_N) {
            cudaFree(c.d_A); cudaFree(c.d_B); cudaFree(c.d_out);
            c.d_A = c.d_B = c.d_out = nullptr;
            c.cap_N = 0;
            if (!try_alloc(&c.d_A, NP * M * sizeof(uint64_t))
                    || !try_alloc(&c.d_B, NP * M * sizeof(uint64_t))
                    || !try_alloc(&c.d_out, 3 * M * sizeof(uint64_t))) {
                free_cache(c);
                return false;
            }
            c.cap_N = M;
        }
        d_A = c.d_A; d_B = c.d_B; d_out = c.d_out;
    }
    const auto T = twiddles(lg);
    if (!T.first) return false;
    ninv_t ninv;
    for (int j = 0; j < NP; j++)
        ninv.v[j] = powmod_h(N % S.pr[j].p, S.pr[j].p - 2, S.pr[j].p);

    transform(c.stream, d_A, d_a, wa, sa, lg, m, T.first);
    const unsigned blocks = (unsigned) std::min<size_t>(4096, (M + 255) / 256);
    const dim3 grid(blocks, NP);
    if (square) {
        pointwise_kernel<<<grid, 256, 0, c.stream>>>(d_A, d_A, M);
    } else {
        transform(c.stream, d_B, d_b, wb, sb, lg, m, T.first);
        pointwise_kernel<<<grid, 256, 0, c.stream>>>(d_A, d_B, M);
    }
    for (size_t h = 1; h <= N / 2; h *= 2)
        dit_stage<<<dim3((unsigned) std::min<size_t>(4096, (M / 2 + 255) / 256), NP), 256, 0, c.stream>>>(d_A, N, M, h, T.second);
    crt_kernel<<<(unsigned) std::min<size_t>(8192, (m * nr + 255) / 256), 256, 0, c.stream>>>(d_out, d_A, N, M, nr, m, ninv);
    CK(cudaGetLastError());
    if (!carries(c, d_r, sr, d_out, nr, m))
        return false;
    CK(cudaGetLastError());
    if (big.g)
        CK(cudaStreamSynchronize(c.stream));    /* before its buffers go */
    return true;
}

static bool mul_dev(thread_ctx & c, uint64_t * d_r, const uint64_t * d_a, size_t na,
        const uint64_t * d_b, size_t nb)
{
    return mul_batch(c, d_r, na + nb, d_a, na, na, d_b, nb, nb, 1);
}

static int cpu_fallback()
{
    std::lock_guard<std::mutex> g(S.lock);
    S.cpu_calls++;
    return 0;
}

int sgm_mul(uint64_t * r, const uint64_t * a, size_t na,
        const uint64_t * b, size_t nb)
{
    const double t0 = now();
    thread_ctx & c = ctx();
    CK(cudaSetDevice(c.pdev));
    const size_t nr = na + nb;
    const bool square = a == b && na == nb;

    /* inputs and result on the device: kept by the thread, or for this
     * product only when large */
    uint64_t * d_io = nullptr;
    bool own = false;
    const size_t io = 2 * nr;
    if (io > c.cap_in) {
        if ((size_t) 1 << 21 <= nr) {
            if (!try_alloc(&d_io, io * sizeof(uint64_t))) return cpu_fallback();
            own = true;
        } else {
            cudaFree(c.d_a);
            c.d_a = nullptr;
            c.cap_in = 0;
            if (!try_alloc(&c.d_a, io * sizeof(uint64_t))) return cpu_fallback();
            c.cap_in = io;
        }
    }
    if (!own) d_io = c.d_a;
    struct freer { uint64_t * p; bool o; ~freer() { if (o) cudaFree(p); } } fr { d_io, own };

    if (nr > c.cap_hout) {
        cudaFreeHost(c.h_out);
        c.h_out = nullptr;
        c.cap_hout = 0;
        if (cudaMallocHost(&c.h_out, nr * sizeof(uint64_t)) != cudaSuccess) {
            cudaGetLastError();
            c.h_out = nullptr;
            return cpu_fallback();
        }
        c.cap_hout = nr;
    }
    uint64_t * d_ia = d_io, * d_ib = d_io + na, * d_r = d_io + nr;
    CK(cudaMemcpyAsync(d_ia, a, na * sizeof(uint64_t), cudaMemcpyHostToDevice, c.stream));
    if (!square)
        CK(cudaMemcpyAsync(d_ib, b, nb * sizeof(uint64_t), cudaMemcpyHostToDevice, c.stream));
    if (!mul_dev(c, d_r, d_ia, na, square ? d_ia : d_ib, nb)) {
        CK(cudaStreamSynchronize(c.stream));
        return cpu_fallback();
    }
    CK(cudaMemcpyAsync(c.h_out, d_r, nr * sizeof(uint64_t), cudaMemcpyDeviceToHost, c.stream));
    CK(cudaStreamSynchronize(c.stream));
    memcpy(r, c.h_out, nr * sizeof(uint64_t));
    std::lock_guard<std::mutex> g(S.lock);
    S.calls++;
    S.seconds += now() - t0;
    return 1;
}

/* device-resident interface (sqrt_gpu_mul_dev.h) */
int sgm_mul_dev(uint64_t * d_r, const uint64_t * d_a, size_t na,
        const uint64_t * d_b, size_t nb)
{
    thread_ctx & c = ctx();
    CK(cudaSetDevice(c.pdev));
    if (!mul_dev(c, d_r, d_a, na, d_b, nb)) {
        CK(cudaStreamSynchronize(c.stream));
        return 0;
    }
    return 1;
}

int sgm_mul_batch_dev(uint64_t * d_r, size_t sr,
        const uint64_t * d_a, size_t sa, size_t wa,
        const uint64_t * d_b, size_t sb, size_t wb, size_t m)
{
    if (m == 0) return 1;
    thread_ctx & c = ctx();
    CK(cudaSetDevice(c.pdev));
    if (!mul_batch(c, d_r, sr, d_a, sa, wa, d_b, sb, wb, m)) {
        CK(cudaStreamSynchronize(c.stream));
        return 0;
    }
    return 1;
}

cudaStream_t sgm_stream(void)
{
    thread_ctx & c = ctx();
    CK(cudaSetDevice(c.pdev));
    return c.stream;
}

int sgm_ngpu(void)
{
    return (int) S.devs.size();
}

void sgm_stats(double * seconds, unsigned long * calls,
        unsigned long * cpu_calls)
{
    *seconds = S.seconds;
    *calls = S.calls;
    *cpu_calls = S.cpu_calls;
}
