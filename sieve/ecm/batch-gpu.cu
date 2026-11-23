/* Batch cofactorization on the GPU; see batch-gpu.h. */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <gmp.h>
#include <ctime>

#include "batch-gpu.h"
#include "sqrt_gpu_mul_dev.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {           \
    fprintf(stderr, "batch GPU: %s failed at %s:%d: %s\n", #x,              \
            __FILE__, __LINE__, cudaGetErrorString(e_)); abort(); } } while (0)

/* ---- state ---- */

namespace {
struct buf {
    uint64_t * p = nullptr;
    size_t cap = 0;     /* limbs */
    buf() = default;
    buf(buf const &) = delete;
    ~buf() { cudaFree(p); }
    bool get(size_t n) {
        if (n <= cap) return true;
        cudaFree(p);
        p = nullptr;
        cap = 0;
        if (cudaMalloc(&p, n * sizeof(uint64_t)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cap = n;
        return true;
    }
};

struct mod_state {
    std::mutex lock;
    /* the resident P */
    buf P;
    size_t np = 0;
    mp_limb_t key[3] = { 0, 0, 0 };     /* size, lowest and highest limb */
    const void * key_ptr = nullptr;
    /* the modulus and its reciprocal */
    buf T, X;
};
mod_state M;

unsigned blocks_for(size_t n)
{
    return (unsigned) std::max<size_t>(1, std::min<size_t>(8192, (n + 255) / 256));
}

bool upload(buf & b, mpz_srcptr x, size_t n, cudaStream_t st)
{
    if (!b.get(n)) return false;
    const size_t k = mpz_size(x);
    CK(cudaMemsetAsync(b.p, 0, n * sizeof(uint64_t), st));
    if (k)
        CK(cudaMemcpyAsync(b.p, mpz_limbs_read(x), k * sizeof(uint64_t),
                    cudaMemcpyHostToDevice, st));
    return true;
}
}

/* ---- P mod T' in parallel ----
 * P = sum of chunks c_k B^k, B = 2^(64 blk), c_k < B <= 2^N. All chunks
 * are reduced at once, then pairs are combined level by level: a node of
 * level j holds (sum of its 2^j chunks c B^i) mod T', and
 * node = (hi W_j + lo) mod T' with W_j = B^(2^j) mod T' (W_{j+1} = W_j^2).
 * Every level: one batched product, one batched Barrett reduction (shifts,
 * two batched products, a segmented subtraction, conditional
 * subtractions). Values of a level are segments of n1 = nT + 1 limbs.
 *
 * Segmented carries: the flags carry a "segment head" bit, and an
 * inclusive scan with an operator that restarts at heads keeps each
 * segment's carries (and borrows) to itself. */

/* flags: bit 0 generate, bit 1 propagate, bit 2 head of a segment */
struct seg_op {
    __device__ __forceinline__ uint8_t operator()(uint8_t a, uint8_t b) const
    {
        if (b & 4) return b;
        const uint8_t g = (b & 1) | ((b >> 1) & a & 1);
        const uint8_t pp = (a >> 1) & (b >> 1) & 1;
        return (uint8_t) (g | (pp << 1) | (a & 4));
    }
};

/* out_k = a_k +- b_k on w limbs (a of wa, b of wb limbs, zero above), m
 * segments; out may be a */
__global__ void seg_local_kernel(uint64_t * out, size_t so, const uint64_t * a,
        size_t sa, size_t wa, const uint64_t * b, size_t sb, size_t wb,
        size_t w, size_t m, int sub, uint8_t * fl)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < m * w;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t k = idx / w, i = idx % w;
        const uint64_t x = i < wa ? a[k * sa + i] : 0;
        const uint64_t y = i < wb ? b[k * sb + i] : 0;
        uint64_t r;
        uint8_t f;
        if (sub) {
            r = x - y;
            f = (uint8_t) ((x < y) | ((r == 0) << 1));
        } else {
            r = x + y;
            f = (uint8_t) ((r < x) | ((r == ~(uint64_t) 0) << 1));
        }
        out[k * so + i] = r;
        fl[idx] = (uint8_t) (f | ((i == 0) << 2));
    }
}

__global__ void seg_apply_kernel(uint64_t * out, size_t so, const uint8_t * incl,
        size_t w, size_t m, int sub)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < m * w;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t k = idx / w, i = idx % w;
        const uint64_t cin = i ? incl[idx - 1] & 1 : 0;
        if (sub) out[k * so + i] -= cin;
        else out[k * so + i] += cin;
    }
}

/* r_k = d_k - borrow-in if the segment's subtraction did not borrow out */
__global__ void seg_select_kernel(uint64_t * r, size_t sr, const uint64_t * d,
        size_t sd, const uint8_t * incl, size_t w, size_t m)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < m * w;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t k = idx / w, i = idx % w;
        if (incl[k * w + w - 1] & 1) continue;      /* r < T: keep */
        const uint64_t cin = i ? incl[idx - 1] & 1 : 0;
        r[k * sr + i] = d[k * sd + i] - cin;
    }
}

__global__ void seg_shr_kernel(uint64_t * dst, size_t sd, size_t wd,
        const uint64_t * src, size_t ss, size_t ws, size_t sl, unsigned sb, size_t m)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < m * wd;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t k = idx / wd, i = idx % wd, j = i + sl;
        const uint64_t lo = j < ws ? src[k * ss + j] : 0;
        const uint64_t hi = j + 1 < ws ? src[k * ss + j + 1] : 0;
        dst[k * sd + i] = sb ? (lo >> sb) | (hi << (64 - sb)) : lo;
    }
}

__global__ void load_chunks_kernel(uint64_t * V, size_t n1, const uint64_t * P,
        size_t np, size_t blk, size_t C)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < C * n1;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t k = idx / n1, i = idx % n1, src = k * blk + i;
        V[idx] = (i < blk && src < np) ? P[src] : 0;
    }
}

/* a_g = r_g 2^(64 blk) + chunk (g q + step) of P (zero past the top),
 * segments of blk + n1 limbs */
__global__ void concat_kernel(uint64_t * A, size_t wa, const uint64_t * Rg, size_t n1,
        const uint64_t * P, size_t np, size_t blk, size_t q, size_t step, size_t g0,
        size_t G)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < G * wa;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t g = idx / wa, i = idx % wa;
        uint64_t v;
        if (i < blk) {
            const size_t src = ((g0 + g) * q + step) * blk + i;
            v = src < np ? P[src] : 0;
        } else {
            v = Rg[g * n1 + (i - blk)];
        }
        A[idx] = v;
    }
}

namespace {
/* scratch for one batched Barrett reduction of up to cap segments */
struct red_ctx {
    cudaStream_t st;
    size_t N, nT, n1, nX;
    const uint64_t * T;     /* n1 limbs, top zero */
    const uint64_t * X;
    size_t cap = 0;
    buf q1, q2, q3, t, d;
    uint8_t * fl = nullptr, * incl = nullptr;
    size_t cap_fl = 0;
    void * cub = nullptr;
    size_t cap_cub = 0;
    ~red_ctx() { cudaFree(fl); cudaFree(incl); cudaFree(cub); }

    bool flags(size_t n) {
        if (n > cap_fl) {
            cudaFree(fl); cudaFree(incl);
            fl = incl = nullptr;
            cap_fl = 0;
            if (cudaMalloc(&fl, n) != cudaSuccess || cudaMalloc(&incl, n) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cap_fl = n;
        }
        size_t need = 0;
        if (cub::DeviceScan::InclusiveScan(nullptr, need, fl, incl, seg_op(), n, st) != cudaSuccess)
            return false;
        if (need > cap_cub) {
            cudaFree(cub);
            cub = nullptr;
            cap_cub = 0;
            if (cudaMalloc(&cub, need) != cudaSuccess) { cudaGetLastError(); return false; }
            cap_cub = need;
        }
        return true;
    }
    bool scan(size_t n) {
        size_t have = cap_cub;
        return cub::DeviceScan::InclusiveScan(cub, have, fl, incl, seg_op(), n, st) == cudaSuccess;
    }
    /* out = a +- b on w limbs per segment */
    bool addsub(uint64_t * out, size_t so, const uint64_t * a, size_t sa, size_t wa,
            const uint64_t * b, size_t sb, size_t wb, size_t w, size_t m, int sub) {
        if (!flags(m * w)) return false;
        seg_local_kernel<<<blocks_for(m * w), 256, 0, st>>>(out, so, a, sa, wa, b, sb, wb, w, m, sub, fl);
        if (!scan(m * w)) return false;
        seg_apply_kernel<<<blocks_for(m * w), 256, 0, st>>>(out, so, incl, w, m, sub);
        return true;
    }
    /* r = r - T where r >= T (n1 limbs per segment) */
    bool condsub(uint64_t * r, size_t sr, size_t m) {
        if (!d.get(m * n1) || !flags(m * n1)) return false;
        seg_local_kernel<<<blocks_for(m * n1), 256, 0, st>>>(d.p, n1, r, sr, n1, T, 0, n1, n1, m, 1, fl);
        if (!scan(m * n1)) return false;
        seg_select_kernel<<<blocks_for(m * n1), 256, 0, st>>>(r, sr, d.p, n1, incl, n1, m);
        return true;
    }
    void shr(uint64_t * dst, size_t sd, size_t wd, const uint64_t * src, size_t ss,
            size_t ws, size_t bits, size_t m) {
        seg_shr_kernel<<<blocks_for(m * wd), 256, 0, st>>>(dst, sd, wd, src, ss, ws,
                bits / 64, (unsigned) (bits % 64), m);
    }
    /* R (n1 limbs per segment, stride n1) = A mod T, A < 2^(2N) of wa limbs
     * (stride sa), m segments */
    bool barrett(uint64_t * R, const uint64_t * A, size_t sa, size_t wa, size_t m) {
        const size_t s1 = (N - 1) / 64, s3 = (N + 1) / 64;
        const size_t wq1 = wa > s1 ? wa - s1 : 1;
        const size_t wq2 = wq1 + nX;
        const size_t wq3 = wq2 > s3 ? wq2 - s3 : 1;
        const size_t wt = wq3 + nT;
        if (!q1.get(m * wq1) || !q2.get(m * wq2) || !q3.get(m * wq3) || !t.get(m * wt))
            return false;
        shr(q1.p, wq1, wq1, A, sa, wa, N - 1, m);
        if (!sgm_mul_batch_dev(q2.p, wq2, q1.p, wq1, wq1, X, 0, nX, m)) return false;
        shr(q3.p, wq3, wq3, q2.p, wq2, wq2, N + 1, m);
        if (!sgm_mul_batch_dev(t.p, wt, q3.p, wq3, wq3, T, 0, nT, m)) return false;
        if (!addsub(R, n1, A, sa, std::min(wa, n1), t.p, wt, std::min(wt, n1), n1, m, 1))
            return false;
        for (int i = 0; i < 3; i++)
            if (!condsub(R, n1, m)) return false;
        return true;
    }
};
}

namespace {
size_t wp_of(size_t nT) { return 2 * nT + 1; }

/* Wn = a b mod T (one product), using prodW (wp_of(nT) limbs) */
bool mulmod1(red_ctx & R, uint64_t * Wn, const uint64_t * a, const uint64_t * b,
        uint64_t * prodW, size_t nT, cudaStream_t st)
{
    const size_t wp = wp_of(nT);
    if (!sgm_mul_batch_dev(prodW, wp, a, R.n1, nT, b, R.n1, nT, 1)) return false;
    CK(cudaMemsetAsync(prodW + 2 * nT, 0, sizeof(uint64_t), st));
    return R.barrett(Wn, prodW, wp, wp, 1);
}
}

bool batch_gpu_mod (mpz_ptr r, mpz_srcptr P, mpz_srcptr T, mpz_srcptr X,
        size_t N)
{
    static_assert(sizeof(mp_limb_t) == sizeof(uint64_t), "64-bit limbs");
    std::lock_guard<std::mutex> g(M.lock);
    cudaStream_t st = sgm_stream();
    const size_t np = mpz_size(P);
    const size_t nT = mpz_size(T);
    const size_t nX = mpz_size(X);
    const size_t blk = N / 64;
    if (np == 0 || blk == 0 || nT == 0 || nX == 0 || mpz_sizeinbase(T, 2) != N)
        return false;

    /* P on the GPU, once per product */
    const mp_limb_t * pp = mpz_limbs_read(P);
    if (M.key_ptr != (const void *) pp || M.key[0] != np || M.key[1] != pp[0]
            || M.key[2] != pp[np - 1]) {
        M.key_ptr = nullptr;
        if (!M.P.get(np)) return false;
        CK(cudaMemcpyAsync(M.P.p, pp, np * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
        M.np = np;
        M.key_ptr = pp;
        M.key[0] = np; M.key[1] = pp[0]; M.key[2] = pp[np - 1];
    }

    const size_t n1 = nT + 1;
    if (!upload(M.T, T, n1, st) || !upload(M.X, X, nX, st))
        return false;
    red_ctx R;
    R.st = st; R.N = N; R.nT = nT; R.n1 = n1; R.nX = nX;
    R.T = M.T.p; R.X = M.X.p;

    /* W_0 = B mod T, B = 2^(64 blk) <= 2^N < 2 T */
    buf W, Wn, prodW;
    {
        mpz_t B;
        mpz_init(B);
        mpz_setbit(B, 64 * blk);
        if (mpz_cmp(B, T) >= 0) mpz_sub(B, B, T);
        const bool ok = upload(W, B, n1, st);
        mpz_clear(B);
        if (!ok) return false;
    }

    /* pieces of a level: bounded by a share of the free memory (the
     * batched products need about 40 n1 words per pair, the reduction
     * scratch about 10) */
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t per = 60 * n1 * sizeof(uint64_t);
    const size_t piece = std::max<size_t>(1, (fr / 3) / per);

    /* G groups of q consecutive chunks: each group goes down its chunks
     * with the sequential Barrett loop (r = (r B + c) mod T: the product by
     * B is a concatenation), the G groups batched at every step; then the
     * groups are combined pairwise: (hi W + lo) mod T, W = B^(q 2^j).
     * G = 1: the plain sequential loop; G = C: the full tree.
     * CADO_BATCH_GPU_GROUPS sets G. */
    const size_t C = (np + blk - 1) / blk;
    /* default: about 64 sequential steps per group (measured best on
     * the dev box with the GPU shared: C = 88, 875, 5800 chunks -> G = 1,
     * 16, 64; to re-tune on a free GPU) */
    size_t G = std::max<size_t>(1, C / 64);
    if (const char * e = getenv("CADO_BATCH_GPU_GROUPS"))
        G = std::max<size_t>(1, strtoul(e, nullptr, 10));
    G = std::min(G, C);
    const size_t q = (C + G - 1) / G;
    G = (C + q - 1) / q;                /* no empty group */
    const size_t wa = blk + n1;
    buf V, Vn, prod, A;
    if (!V.get(G * n1) || !A.get(std::min(piece, G) * wa)) return false;
    CK(cudaMemsetAsync(V.p, 0, G * n1 * sizeof(uint64_t), st));
    for (size_t step = q; step-- > 0; ) {
        for (size_t g0 = 0; g0 < G; g0 += piece) {
            const size_t m = std::min(piece, G - g0);
            concat_kernel<<<blocks_for(m * wa), 256, 0, st>>>(A.p, wa, V.p + g0 * n1, n1,
                    M.P.p, np, blk, q, step, g0, m);
            if (!R.barrett(V.p + g0 * n1, A.p, wa, wa, m))
                return false;
        }
    }

    if (G > 1) {
        /* W = B^q mod T: square and multiply on W_0 = B mod T */
        buf B1;
        if (!B1.get(n1) || !prodW.get(wp_of(nT)) || !Wn.get(n1)) return false;
        CK(cudaMemcpyAsync(B1.p, W.p, n1 * sizeof(uint64_t), cudaMemcpyDeviceToDevice, st));
        int top = 63;
        while (!((q >> top) & 1)) top--;
        for (int bit = top - 1; bit >= 0; bit--) {
            if (!mulmod1(R, Wn.p, W.p, W.p, prodW.p, nT, st)) return false;
            std::swap(W.p, Wn.p); std::swap(W.cap, Wn.cap);
            if ((q >> bit) & 1) {
                if (!mulmod1(R, Wn.p, W.p, B1.p, prodW.p, nT, st)) return false;
                std::swap(W.p, Wn.p); std::swap(W.cap, Wn.cap);
            }
        }
    }

    const size_t wp = wp_of(nT);   /* hi W + lo < T^2 + T */
    for (size_t cnt = G; cnt > 1; ) {
        const size_t pairs = cnt / 2, next = (cnt + 1) / 2;
        if (!Vn.get(next * n1) || !prod.get(std::min(piece, pairs) * wp))
            return false;
        for (size_t k0 = 0; k0 < pairs; k0 += piece) {
            const size_t m = std::min(piece, pairs - k0);
            const uint64_t * lo = V.p + 2 * k0 * n1;
            const uint64_t * hi = lo + n1;
            if (!sgm_mul_batch_dev(prod.p, wp, hi, 2 * n1, nT, W.p, 0, nT, m))
                return false;
            if (!R.addsub(prod.p, wp, prod.p, wp, 2 * nT, lo, 2 * n1, n1, wp, m, 0))
                return false;
            if (!R.barrett(Vn.p + k0 * n1, prod.p, wp, wp, m))
                return false;
        }
        if (cnt & 1)
            CK(cudaMemcpyAsync(Vn.p + pairs * n1, V.p + (cnt - 1) * n1,
                        n1 * sizeof(uint64_t), cudaMemcpyDeviceToDevice, st));
        std::swap(V.p, Vn.p);
        std::swap(V.cap, Vn.cap);
        cnt = next;
        if (cnt > 1) {
            if (!prodW.get(wp) || !Wn.get(n1)) return false;
            if (!mulmod1(R, Wn.p, W.p, W.p, prodW.p, nT, st)) return false;
            std::swap(W.p, Wn.p);
            std::swap(W.cap, Wn.cap);
        }
    }
    CK(cudaGetLastError());
    mp_limb_t * w = mpz_limbs_write(r, (mp_size_t) nT);
    CK(cudaMemcpyAsync(w, V.p, nT * sizeof(uint64_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    mp_size_t k = (mp_size_t) nT;
    while (k > 0 && w[k - 1] == 0) k--;
    mpz_limbs_finish(r, k);
    return true;
}

/* ---- classification of the leaves: BPSW on the GPU ----
 * After the remainder tree, a cofactor c (smooth part divided out) is kept
 * if c = 1, c <= L, or BB <= c <= M and c is composite (batch.cpp,
 * find_smooth_groups). "Composite" is GMP's !mpz_probab_prime_p(c, 1):
 * a BPSW test (strong base-2 Miller-Rabin and a strong Lucas test with
 * Selfridge's parameters). Here, the same test for c < 2^128. */

namespace {
struct u128 { uint64_t lo, hi; };

__device__ __forceinline__ bool ge(u128 a, u128 b)
{
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}
__device__ __forceinline__ bool eq(u128 a, u128 b)
{
    return a.hi == b.hi && a.lo == b.lo;
}
__device__ __forceinline__ u128 sub128(u128 a, u128 b)
{
    u128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo);
    return r;
}
/* (a + b) mod n, a, b < n */
__device__ __forceinline__ u128 addmod(u128 a, u128 b, u128 n)
{
    u128 r;
    r.lo = a.lo + b.lo;
    uint64_t c = r.lo < a.lo;
    r.hi = a.hi + b.hi + c;
    const bool carry = r.hi < a.hi || (r.hi == a.hi && c);
    if (carry || ge(r, n)) r = sub128(r, n);
    return r;
}
__device__ __forceinline__ u128 submod(u128 a, u128 b, u128 n)
{
    if (ge(a, b)) return sub128(a, b);
    return sub128(n, sub128(b, a));
}
/* a / 2 mod n, n odd */
__device__ __forceinline__ u128 halfmod(u128 a, u128 n)
{
    uint64_t top = 0;
    if (a.lo & 1) {
        u128 r;
        r.lo = a.lo + n.lo;
        uint64_t c = r.lo < a.lo;
        r.hi = a.hi + n.hi + c;
        top = r.hi < a.hi || (r.hi == a.hi && c);
        a = r;
    }
    u128 r;
    r.lo = (a.lo >> 1) | (a.hi << 63);
    r.hi = (a.hi >> 1) | (top << 63);
    return r;
}

/* Montgomery product a b / 2^128 mod n, n odd, ninv = -n^-1 mod 2^64 */
__device__ u128 mulredc(u128 a, u128 b, u128 n, uint64_t ninv)
{
    uint64_t t[5];
    /* t = a b */
    unsigned __int128 p = (unsigned __int128) a.lo * b.lo;
    t[0] = (uint64_t) p;
    unsigned __int128 acc = p >> 64;
    p = (unsigned __int128) a.lo * b.hi;
    acc += (uint64_t) p;
    unsigned __int128 acc2 = p >> 64;
    p = (unsigned __int128) a.hi * b.lo;
    acc += (uint64_t) p;
    acc2 += p >> 64;
    t[1] = (uint64_t) acc;
    acc2 += acc >> 64;
    p = (unsigned __int128) a.hi * b.hi;
    acc2 += (uint64_t) p;
    t[2] = (uint64_t) acc2;
    t[3] = (uint64_t) ((p >> 64) + (acc2 >> 64));
    t[4] = 0;
    /* REDC, one limb at a time */
    for (int i = 0; i < 2; i++) {
        const uint64_t m = t[i] * ninv;
        unsigned __int128 c = (unsigned __int128) m * n.lo + t[i];
        c >>= 64;
        c += (unsigned __int128) m * n.hi + t[i + 1];
        t[i + 1] = (uint64_t) c;
        c >>= 64;
        for (int j = i + 2; j < 5 && c; j++) {
            c += t[j];
            t[j] = (uint64_t) c;
            c >>= 64;
        }
    }
    u128 r { t[2], t[3] };
    if (t[4] || ge(r, n)) r = sub128(r, n);
    return r;
}

/* x mod n by shift and subtract (x and n of 128 bits, n > 0) */
__device__ u128 mod128(u128 x, u128 n)
{
    if (!ge(x, n)) return x;
    /* align n under x */
    int sh = 0;
    u128 m = n;
    while (!(m.hi >> 63) && ge(x, u128 { m.lo << 1, (m.hi << 1) | (m.lo >> 63) })) {
        m = u128 { m.lo << 1, (m.hi << 1) | (m.lo >> 63) };
        sh++;
    }
    for ( ; sh >= 0; sh--) {
        if (ge(x, m)) x = sub128(x, m);
        m = u128 { (m.lo >> 1) | (m.hi << 63), m.hi >> 1 };
    }
    return x;
}

/* Jacobi symbol (a / n), n odd positive, a any signed small integer */
__device__ int jacobi_small(long a, u128 n)
{
    /* (a/n) = (a mod n ... ): reduce n mod |a| through reciprocity */
    int s = 1;
    if (a < 0) {
        a = -a;
        /* (-1/n) = (-1)^((n-1)/2) */
        if ((n.lo & 3) == 3) s = -s;
    }
    /* (2/n) factors */
    while ((a & 1) == 0) {
        a >>= 1;
        const unsigned r = n.lo & 7;
        if (r == 3 || r == 5) s = -s;
    }
    if (a == 1) return s;
    /* now a odd > 1: (a/n) = (n/a) (-1)^((a-1)/2 (n-1)/2) */
    if ((a & 3) == 3 && (n.lo & 3) == 3) s = -s;
    const unsigned __int128 nn = ((unsigned __int128) n.hi << 64) | n.lo;
    unsigned long x = (unsigned long) (nn % (unsigned __int128) a);
    unsigned long y = (unsigned long) a;
    /* binary Jacobi of (x / y), y odd */
    while (x) {
        while ((x & 1) == 0) {
            x >>= 1;
            const unsigned long r = y & 7;
            if (r == 3 || r == 5) s = -s;
        }
        const unsigned long tmp = x; x = y; y = tmp;
        if ((x & 3) == 3 && (y & 3) == 3) s = -s;
        x %= y;
    }
    return y == 1 ? s : 0;
}

/* floor(sqrt(n)) == sqrt(n) ? */
__device__ bool is_square(u128 n)
{
    const unsigned __int128 v = ((unsigned __int128) n.hi << 64) | n.lo;
    unsigned __int128 r = (unsigned __int128) sqrt((double) v);
    /* fix up the double's error */
    while (r * r > v) r--;
    while ((r + 1) * (r + 1) <= v) r++;
    return r * r == v;
}

/* the Montgomery form of a small signed integer x */
__device__ u128 mont_small(long x, u128 one, u128 n)
{
    u128 r { 0, 0 };
    const unsigned long ax = x < 0 ? (unsigned long) -x : (unsigned long) x;
    /* ax * one by doubling: ax is small */
    u128 b = one;
    for (unsigned long e = ax; e; e >>= 1) {
        if (e & 1) r = addmod(r, b, n);
        b = addmod(b, b, n);
    }
    return x < 0 ? submod(u128 { 0, 0 }, r, n) : r;
}

/* BPSW: true if n (odd, > 2^6) is a probable prime */
__device__ bool bpsw(u128 n)
{
    /* -n^-1 mod 2^64 */
    uint64_t inv = n.lo;
    for (int i = 0; i < 6; i++) inv *= 2 - n.lo * inv;
    const uint64_t ninv = -inv;
    /* one = 2^128 mod n = (2^128 - n) mod n */
    const u128 one = mod128(sub128(u128 { 0, 0 }, n), n);
    const u128 mone = sub128(n, one);         /* -1 */

    /* strong Miller-Rabin, base 2 */
    u128 d = sub128(n, u128 { 1, 0 });
    int s = 0;
    while (!(d.lo & 1)) {
        d = u128 { (d.lo >> 1) | (d.hi << 63), d.hi >> 1 };
        s++;
    }
    {
        const u128 two = addmod(one, one, n);
        u128 x = one, b = two;
        for (u128 e = d; e.lo | e.hi; e = u128 { (e.lo >> 1) | (e.hi << 63), e.hi >> 1 }) {
            if (e.lo & 1) x = mulredc(x, b, n, ninv);
            b = mulredc(b, b, n, ninv);
        }
        if (!eq(x, one) && !eq(x, mone)) {
            bool ok = false;
            for (int i = 1; i < s && !ok; i++) {
                x = mulredc(x, x, n, ninv);
                if (eq(x, mone)) ok = true;
            }
            if (!ok) return false;
        }
    }

    /* Selfridge: D in 5, -7, 9, -11, ... with (D / n) = -1 */
    long D = 5;
    for (int k = 0; ; k++) {
        const int j = jacobi_small(D, n);
        if (j == -1) break;
        if (j == 0) {
            /* gcd(D, n) > 1: composite unless n = |D| (n is large) */
            return false;
        }
        if (k == 20 && is_square(n)) return false;
        D = D > 0 ? -(D + 2) : -D + 2;
    }
    /* strong Lucas test, P = 1, Q = (1 - D) / 4 */
    const long Q = (1 - D) / 4;
    const u128 mD = mont_small(D, one, n), mQ = mont_small(Q, one, n);
    u128 dd = n;      /* n + 1 = dd 2^s */
    {
        dd.lo += 1;
        if (dd.lo == 0) dd.hi++;    /* n < 2^128 - 1 here */
    }
    s = 0;
    while (!(dd.lo & 1)) {
        dd = u128 { (dd.lo >> 1) | (dd.hi << 63), dd.hi >> 1 };
        s++;
    }
    /* binary method from the top bit of dd */
    int top = dd.hi ? 127 - __clzll(dd.hi) : 63 - __clzll(dd.lo);
    u128 U = one, V = one, Qk = mQ;     /* U_1 = 1, V_1 = P = 1 */
    for (int b = top - 1; b >= 0; b--) {
        /* double */
        U = mulredc(U, V, n, ninv);
        V = submod(mulredc(V, V, n, ninv), addmod(Qk, Qk, n), n);
        Qk = mulredc(Qk, Qk, n, ninv);
        const bool bit = b >= 64 ? (dd.hi >> (b - 64)) & 1 : (dd.lo >> b) & 1;
        if (bit) {
            const u128 U2 = halfmod(addmod(U, V, n), n);
            const u128 V2 = halfmod(addmod(mulredc(mD, U, n, ninv), V, n), n);
            U = U2;
            V = V2;
            Qk = mulredc(Qk, mQ, n, ninv);
        }
    }
    const u128 zero { 0, 0 };
    if (eq(U, zero) || eq(V, zero)) return true;
    for (int r = 1; r < s; r++) {
        V = submod(mulredc(V, V, n, ninv), addmod(Qk, Qk, n), n);
        Qk = mulredc(Qk, Qk, n, ninv);
        if (eq(V, zero)) return true;
    }
    return false;
}

__device__ bool is_probab_prime(u128 n)
{
    if (n.hi == 0 && n.lo < 64)
        return n.lo == 2 || n.lo == 3 || n.lo == 5 || n.lo == 7 || n.lo == 11
            || n.lo == 13 || n.lo == 17 || n.lo == 19 || n.lo == 23 || n.lo == 29
            || n.lo == 31 || n.lo == 37 || n.lo == 41 || n.lo == 43 || n.lo == 47
            || n.lo == 53 || n.lo == 59 || n.lo == 61;
    if (!(n.lo & 1)) return false;
    return bpsw(n);
}

/* find_smooth_groups's decision for the cofactor x left after the smooth
 * part is divided out; the bounds as (lo, hi) */
__device__ bool keep_decision(u128 x, u128 L, u128 BB, u128 M)
{
    bool k = (x.hi == 0 && x.lo == 1) || !ge(x, u128 { L.lo + 1, L.hi + (L.lo + 1 == 0) });
    if (!k && ge(x, BB) && !ge(x, u128 { M.lo + 1, M.hi + (M.lo + 1 == 0) }))
        k = !is_probab_prime(x);
    return k;
}

__global__ void classify_kernel(uint8_t * keep, const uint64_t * c, size_t n,
        u128 L, u128 BB, u128 M)
{
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
            i += (size_t) gridDim.x * blockDim.x)
        keep[i] = keep_decision(u128 { c[2 * i], c[2 * i + 1] }, L, BB, M);
}

/* ---- the product and remainder trees in GPU memory ----
 * Leaves of LW = 2 limbs (cofactors below 2^128), padded with 1 to n2 =
 * 2^h leaves; level i has n2 >> i nodes of w_i = LW 2^i limbs (a product
 * of 2^i leaves fits), contiguous. The remainder tree is the scaled one of
 * batch.cpp (Bernstein): node values t' ~ P 2^(nbits(t) + g) / t mod
 * 2^(nbits(t) + g), g = h + 2, kept in w_i + 1 limbs. */

/* bit length of each node (0 for 0) */
__global__ void nbits_kernel(uint32_t * nb, const uint64_t * T, size_t w, size_t m)
{
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < m;
            j += (size_t) gridDim.x * blockDim.x) {
        const uint64_t * t = T + j * w;
        size_t i = w;
        while (i > 0 && t[i - 1] == 0) i--;
        nb[j] = i ? (uint32_t) (64 * (i - 1) + 64 - __clzll(t[i - 1])) : 0;
    }
}

/* the children's values from the products (one per parent: X[j] = t'_j
 * times the other child, sr limbs): R[c] (wo limbs) = bits [s, s + 64 wo)
 * of X mod 2^kt, kt = nbits(parent) + g, s = nbits(parent) - nbits(c);
 * child c = 2j takes Xv (t' times the right child), 2j+1 takes Xu */
__global__ void descend_kernel(uint64_t * R, size_t wo, const uint64_t * Xv,
        const uint64_t * Xu, size_t sr, const uint32_t * nbp, const uint32_t * nbc,
        unsigned g, size_t mc)
{
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < mc * wo;
            idx += (size_t) gridDim.x * blockDim.x) {
        const size_t c = idx / wo, q = idx % wo, j = c / 2;
        const uint64_t * x = ((c & 1) ? Xu : Xv) + j * sr;
        const size_t kt = (size_t) nbp[j] + g;
        const size_t s = (size_t) nbp[j] - nbc[c];
        const size_t pos = s + 64 * q;
        uint64_t v = 0;
        if (pos < kt) {
            const size_t li = pos / 64;
            const unsigned sh = (unsigned) (pos % 64);
            const uint64_t lo = li < sr ? x[li] : 0;
            const uint64_t hi = li + 1 < sr ? x[li + 1] : 0;
            v = sh ? (lo >> sh) | (hi << (64 - sh)) : lo;
            if (pos + 64 > kt)
                v &= ((uint64_t) 1 << (kt - pos)) - 1;
        }
        R[c * wo + q] = v;
    }
}

__device__ u128 gcd128(u128 a, u128 b)
{
    unsigned __int128 x = ((unsigned __int128) a.hi << 64) | a.lo;
    unsigned __int128 y = ((unsigned __int128) b.hi << 64) | b.lo;
    if (x == 0) return b;
    if (y == 0) return a;
    int sh = 0;
    while (((x | y) & 1) == 0) { x >>= 1; y >>= 1; sh++; }
    while ((x & 1) == 0) x >>= 1;
    while (y) {
        while ((y & 1) == 0) y >>= 1;
        if (x > y) { const unsigned __int128 t = x; x = y; y = t; }
        y -= x;
    }
    x <<= sh;
    return u128 { (uint64_t) x, (uint64_t) (x >> 64) };
}

/* the leaves: P mod R from the scaled value t' (3 limbs) as batch.cpp
 * does (t' R / 2^nbits(R), + 2^g - 1, / 2^g), then R divided by its
 * P-smooth part (gcd loop), then the decision */
__global__ void leaves_kernel(uint8_t * keep, const uint64_t * Rl, const uint64_t * T0,
        const uint32_t * nb0, unsigned g, size_t n, u128 L, u128 BB, u128 M)
{
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < n;
            j += (size_t) gridDim.x * blockDim.x) {
        const uint64_t * t = Rl + 3 * j;
        u128 R { T0[2 * j], T0[2 * j + 1] };
        /* x = t' R, 5 limbs */
        uint64_t x[6] = { 0, 0, 0, 0, 0, 0 };
        const uint64_t r[2] = { R.lo, R.hi };
        for (int a = 0; a < 3; a++) {
            unsigned __int128 c = 0;
            for (int b = 0; b < 2; b++) {
                c += (unsigned __int128) t[a] * r[b] + x[a + b];
                x[a + b] = (uint64_t) c;
                c >>= 64;
            }
            x[a + 2] += (uint64_t) c;
        }
        /* x >>= nbits(R) */
        const unsigned s = nb0[j];
        uint64_t y[3];
        for (int i = 0; i < 3; i++) {
            const unsigned li = s / 64 + i, sh = s % 64;
            const uint64_t lo = li < 6 ? x[li] : 0, hi = li + 1 < 6 ? x[li + 1] : 0;
            y[i] = sh ? (lo >> sh) | (hi << (64 - sh)) : lo;
        }
        /* + 2^g - 1, >> g */
        const uint64_t add = ((uint64_t) 1 << g) - 1;
        y[0] += add;
        if (y[0] < add) { if (++y[1] == 0) y[2]++; }
        u128 rem { (y[0] >> g) | (y[1] << (64 - g)), (y[1] >> g) | (y[2] << (64 - g)) };
        /* divide R by gcd(P, R) as long as it is not 1 */
        for (;;) {
            rem = gcd128(rem, R);
            if (rem.hi == 0 && rem.lo == 1) break;
            const unsigned __int128 RR = ((unsigned __int128) R.hi << 64) | R.lo;
            const unsigned __int128 dd = ((unsigned __int128) rem.hi << 64) | rem.lo;
            const unsigned __int128 qq = RR / dd;
            R = u128 { (uint64_t) qq, (uint64_t) (qq >> 64) };
        }
        keep[j] = keep_decision(R, L, BB, M);
    }
}

u128 pow2(unsigned e)
{
    return e < 64 ? u128 { (uint64_t) 1 << e, 0 } : u128 { 0, (uint64_t) 1 << (e - 64) };
}
}

/* ---- host: the whole smoothness test ---- */
namespace {
struct dbuf {
    void * p = nullptr;
    ~dbuf() { cudaFree(p); }
    template<typename T> T * get(size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) { cudaGetLastError(); p = nullptr; }
        return (T *) p;
    }
};
}

bool batch_gpu_smooth (uint8_t * keep, const uint64_t * c, size_t n,
        void (*root)(mpz_ptr, size_t, size_t, void *), void * arg,
        unsigned lpb, unsigned batchlpb, unsigned batchmfb, double * times)
{
    if (n == 0) return true;
    if (lpb >= 128 || 2 * batchlpb >= 128 || batchmfb >= 128) return false;
    const size_t LW = 2;
    size_t n2 = 2;
    int h = 1;
    while (n2 < n) { n2 *= 2; h++; }
    const unsigned g = (unsigned) h + 2;
    if (g >= 60) return false;
    cudaStream_t st = sgm_stream();
    auto wct = [] { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; };
    double t0 = wct();

    /* levels: values and bit lengths */
    std::vector<dbuf> Tv(h + 1), nb(h + 1);
    std::vector<uint64_t *> T(h + 1);
    std::vector<uint32_t *> B(h + 1);
    for (int i = 0; i <= h; i++) {
        const size_t m = n2 >> i, w = LW << i;
        if (!(T[i] = Tv[i].get<uint64_t>(m * w)) || !(B[i] = nb[i].get<uint32_t>(m)))
            return false;
    }
    {
        std::vector<uint64_t> leaves(n2 * LW, 0);
        memcpy(leaves.data(), c, n * LW * sizeof(uint64_t));
        for (size_t j = n; j < n2; j++) leaves[j * LW] = 1;
        CK(cudaMemcpyAsync(T[0], leaves.data(), n2 * LW * sizeof(uint64_t),
                    cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    nbits_kernel<<<blocks_for(n2), 256, 0, st>>>(B[0], T[0], LW, n2);
    for (int i = 1; i <= h; i++) {
        const size_t m = n2 >> i, w = LW << i, wc = w / 2;
        if (!sgm_mul_batch_dev(T[i], w, T[i - 1], w, wc, T[i - 1] + wc, w, wc, m))
            return false;
        nbits_kernel<<<blocks_for(m), 256, 0, st>>>(B[i], T[i], w, m);
    }
    CK(cudaGetLastError());

    /* the root on the host: reduction of P (on the GPU, batch_gpu_mod) */
    const size_t wh = LW << h;
    mpz_t rootz;
    mpz_init(rootz);
    {
        mp_limb_t * w = mpz_limbs_write(rootz, (mp_size_t) wh);
        CK(cudaMemcpyAsync(w, T[h], wh * sizeof(uint64_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        mp_size_t k = (mp_size_t) wh;
        while (k > 0 && w[k - 1] == 0) k--;
        mpz_limbs_finish(rootz, k);
    }
    double t1 = wct();
    root(rootz, mpz_sizeinbase(rootz, 2), g, arg);
    double t2 = wct();

    /* descent */
    dbuf Rcur;
    uint64_t * Rp = Rcur.get<uint64_t>(wh + 1);
    if (!Rp) { mpz_clear(rootz); return false; }
    {
        std::vector<uint64_t> top(wh + 1, 0);
        const size_t k = mpz_size(rootz);
        if (k > wh + 1) { mpz_clear(rootz); return false; }
        memcpy(top.data(), mpz_limbs_read(rootz), k * sizeof(uint64_t));
        CK(cudaMemcpyAsync(Rp, top.data(), (wh + 1) * sizeof(uint64_t),
                    cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    mpz_clear(rootz);
    for (int i = h; i >= 1; i--) {
        const size_t m = n2 >> i, w = LW << i, wc = w / 2;
        const size_t sr = (w + 1) + wc;
        dbuf Xv, Xu, Rn;
        uint64_t * xv = Xv.get<uint64_t>(m * sr), * xu = Xu.get<uint64_t>(m * sr);
        uint64_t * rn = Rn.get<uint64_t>(2 * m * (wc + 1));
        if (!xv || !xu || !rn) return false;
        if (!sgm_mul_batch_dev(xv, sr, Rp, w + 1, w + 1, T[i - 1] + wc, w, wc, m)
                || !sgm_mul_batch_dev(xu, sr, Rp, w + 1, w + 1, T[i - 1], w, wc, m))
            return false;
        descend_kernel<<<blocks_for(2 * m * (wc + 1)), 256, 0, st>>>(rn, wc + 1,
                xv, xu, sr, B[i], B[i - 1], g, 2 * m);
        CK(cudaStreamSynchronize(st));  /* before Xv, Xu, the old R go */
        std::swap(Rcur.p, Rn.p);
        Rp = (uint64_t *) Rcur.p;
    }
    /* leaves (only the n real ones) */
    dbuf K;
    uint8_t * dk = K.get<uint8_t>(n);
    if (!dk) return false;
    leaves_kernel<<<blocks_for(n), 128, 0, st>>>(dk, Rp, T[0], B[0], g, n,
            pow2(lpb), pow2(2 * batchlpb), pow2(batchmfb));
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(keep, dk, n, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    double t3 = wct();
    if (times) {
        times[0] = t1 - t0;     /* product tree */
        times[1] = t2 - t1;     /* root */
        times[2] = t3 - t2;     /* descent, leaves, decisions */
    }
    return true;
}

/* ---- factor(): norms, exact divisions, trial division ----
 * One item = one candidate on one side. In fixed-width arithmetic of NW
 * limbs (two's complement for the norm, which the host sizes).
 *   norm = |F(a, b)| (homogeneous Horner, modulo 2^(64 NW))
 *   n = norm / cofac / (the special-q's primes on its side), exact
 *   trial division of n and cofac by the small primes SP
 * The rest (the cofactors left, the facul chains) is the host's: see
 * batch.cpp. Any item that does not fit (an even divisor, a division that
 * is not exact, too many small primes) is flagged for the CPU. */

#define BGF_MAXNW 16
#define BGF_MAXD 32     /* distinct small primes per item */
#define BGF_MAXSP 64    /* small primes with multiplicity */

__device__ __forceinline__ uint64_t inv64(uint64_t d)
{
    uint64_t x = d;
    for (int i = 0; i < 6; i++) x *= 2 - d * x;
    return x;
}

/* x = x * m mod 2^(64 nw), m unsigned */
__device__ void mul1_mod(uint64_t * x, int nw, uint64_t m)
{
    unsigned __int128 c = 0;
    for (int i = 0; i < nw; i++) {
        c += (unsigned __int128) x[i] * m;
        x[i] = (uint64_t) c;
        c >>= 64;
    }
}
__device__ void neg_mod(uint64_t * x, int nw)
{
    uint64_t c = 1;
    for (int i = 0; i < nw; i++) {
        const uint64_t v = ~x[i] + c;
        c = (c && v == 0) ? 1 : 0;
        x[i] = v;
    }
}
__device__ void add_mod(uint64_t * x, const uint64_t * y, int nw)
{
    uint64_t c = 0;
    for (int i = 0; i < nw; i++) {
        const uint64_t s1 = x[i] + y[i];
        const uint64_t c1 = s1 < x[i];
        const uint64_t s2 = s1 + c;
        c = c1 | (s2 < s1);
        x[i] = s2;
    }
}

/* q = n / d exactly for odd d of two limbs (d1 may be 0), n of nw limbs;
 * false (n unchanged) if d does not divide n. Limb by limb from the bottom
 * (Hensel): q_i = r_i d^-1 mod 2^64, r -= q_i d 2^(64 i); d divides n iff
 * r ends at 0 with no borrow out. */
__device__ bool divexact2(uint64_t * n, int nw, uint64_t d0, uint64_t d1)
{
    const uint64_t i0 = inv64(d0);
    uint64_t r[BGF_MAXNW], q[BGF_MAXNW];
    for (int i = 0; i < nw; i++) r[i] = n[i];
    uint64_t out_borrow = 0;
    for (int i = 0; i < nw; i++) {
        const uint64_t qi = r[i] * i0;
        q[i] = qi;
        /* r -= qi (d0 + d1 2^64) 2^(64 i): the product has 3 limbs */
        const unsigned __int128 p0 = (unsigned __int128) qi * d0;
        const unsigned __int128 p1 = (unsigned __int128) qi * d1 + (uint64_t) (p0 >> 64);
        const uint64_t pl[3] = { (uint64_t) p0, (uint64_t) p1, (uint64_t) (p1 >> 64) };
        uint64_t borrow = 0;
        for (int k = i; k < nw; k++) {
            const uint64_t sub = (k - i < 3) ? pl[k - i] : 0;
            const uint64_t x = r[k];
            const uint64_t y = x - sub;
            const uint64_t b1 = x < sub;
            const uint64_t z = y - borrow;
            const uint64_t b2 = y < borrow;
            r[k] = z;
            borrow = b1 | b2;
            if (k - i >= 2 && !borrow) break;
        }
        /* the part of the product above the nw limbs */
        for (int k = nw; k < i + 3; k++)
            if (pl[k - i]) out_borrow = 1;
        out_borrow |= borrow;
    }
    if (out_borrow) return false;
    for (int i = 0; i < nw; i++) if (r[i]) return false;
    for (int i = 0; i < nw; i++) n[i] = q[i];
    return true;
}

/* n mod p, p < 2^32, mu = floor((2^64 - 1) / p) */
__device__ __forceinline__ uint32_t mod32(const uint64_t * n, int nw, uint32_t p, uint64_t mu)
{
    uint64_t r = 0;
    for (int i = nw - 1; i >= 0; i--) {
        for (int h = 1; h >= 0; h--) {
            const uint64_t x = (r << 32) | (uint32_t) (n[i] >> (32 * h));
            uint64_t q = __umul64hi(x, mu);
            uint64_t t = x - q * p;
            while (t >= p) t -= p;
            r = t;
        }
    }
    return (uint32_t) r;
}

/* divide n (nw limbs) by p once, p odd, p | n */
__device__ void divexact1(uint64_t * n, int nw, uint64_t p)
{
    const uint64_t inv = inv64(p);
    uint64_t c = 0;
    for (int i = 0; i < nw; i++) {
        const uint64_t s = n[i];
        const uint64_t x = s - c;
        const uint64_t cc = s < c;
        const uint64_t q = x * inv;
        n[i] = q;
        c = __umul64hi(q, p) + cc;
    }
}

/* norms and exact divisions; thread per item */
__global__ void bgf_norm_kernel(uint64_t * N, uint64_t * C, uint8_t * flag,
        const uint64_t * coeffs, int deg, int nw, const int64_t * A,
        const uint64_t * Bv, const uint64_t * cof, const uint64_t * sq,
        const uint8_t * nsq, size_t n)
{
    for (size_t it = (size_t) blockIdx.x * blockDim.x + threadIdx.x; it < n;
            it += (size_t) gridDim.x * blockDim.x) {
        const int64_t a = A[it];
        const uint64_t b = Bv[it];
        const uint64_t aa = a < 0 ? (uint64_t) -(a + 1) + 1 : (uint64_t) a;
        uint64_t acc[BGF_MAXNW], t[BGF_MAXNW];
        for (int i = 0; i < nw; i++) acc[i] = coeffs[deg * nw + i];
        for (int k = deg - 1; k >= 0; k--) {
            /* acc = acc a + c_k b^(deg - k) */
            mul1_mod(acc, nw, aa);
            if (a < 0) neg_mod(acc, nw);
            for (int i = 0; i < nw; i++) t[i] = coeffs[k * nw + i];
            for (int e = 0; e < deg - k; e++) mul1_mod(t, nw, b);
            add_mod(acc, t, nw);
        }
        if (acc[nw - 1] >> 63) neg_mod(acc, nw);
        uint8_t f = 0;
        const uint64_t c0 = cof[2 * it], c1 = cof[2 * it + 1];
        if (c0 | c1) {
            if (!(c0 & 1) || !divexact2(acc, nw, c0, c1)) f = 1;
            C[2 * it] = c0;
            C[2 * it + 1] = c1;
        } else {
            C[2 * it] = 1;
            C[2 * it + 1] = 0;
        }
        for (int j = 0; j < nsq[it] && !f; j++) {
            const uint64_t qf = sq[4 * it + j];
            if (!(qf & 1) || !divexact2(acc, nw, qf, 0)) f = 1;
        }
        for (int i = 0; i < nw; i++) N[it * nw + i] = acc[i];
        flag[it] = f;
    }
}

/* which small primes divide n or cofac; block per item */
__global__ void bgf_detect_kernel(uint32_t * dl, uint32_t * dcnt, uint8_t * flag,
        const uint64_t * N, const uint64_t * C, int nw, const uint32_t * SP,
        const uint64_t * MU, size_t nsp, size_t n)
{
    for (size_t it = blockIdx.x; it < n; it += gridDim.x) {
        if (flag[it]) continue;
        const uint64_t * x = N + it * nw;
        const uint64_t * c = C + 2 * it;
        for (size_t k = threadIdx.x; k < nsp; k += blockDim.x) {
            const uint32_t p = SP[k];
            const uint64_t mu = MU[k];
            if (mod32(x, nw, p, mu) == 0 || mod32(c, 2, p, mu) == 0) {
                const uint32_t slot = atomicAdd(dcnt + it, 1u);
                if (slot < BGF_MAXD) dl[it * BGF_MAXD + slot] = p;
            }
        }
    }
}

/* divide them out, with multiplicity; thread per item */
__global__ void bgf_divide_kernel(uint32_t * sp, uint16_t * nsp, uint8_t * flag,
        uint64_t * N, uint64_t * C, int nw, const uint32_t * dl, const uint32_t * dcnt,
        size_t n)
{
    for (size_t it = (size_t) blockIdx.x * blockDim.x + threadIdx.x; it < n;
            it += (size_t) gridDim.x * blockDim.x) {
        if (flag[it]) continue;
        const uint32_t nd = dcnt[it];
        if (nd > BGF_MAXD) { flag[it] = 1; continue; }
        uint64_t * x = N + it * nw;
        uint64_t * c = C + 2 * it;
        int k = 0;
        bool over = false;
        for (uint32_t j = 0; j < nd && !over; j++) {
            const uint32_t p = dl[it * BGF_MAXD + j];
            const uint64_t mu = (~(uint64_t) 0) / p;
            for (int which = 0; which < 2 && !over; which++) {
                uint64_t * v = which ? c : x;
                const int w = which ? 2 : nw;
                while (mod32(v, w, p, mu) == 0) {
                    /* v = 0 cannot happen here: v >= 1 */
                    if (p == 2) {
                        for (int i = 0; i < w; i++)
                            v[i] = (v[i] >> 1) | (i + 1 < w ? v[i + 1] << 63 : 0);
                    } else {
                        divexact1(v, w, p);
                    }
                    if (k >= BGF_MAXSP) { over = true; break; }
                    sp[it * BGF_MAXSP + k++] = p;
                }
            }
        }
        if (over) flag[it] = 1;
        nsp[it] = (uint16_t) k;
    }
}

bool batch_gpu_factor_side (bgf_side const & in, bgf_out & out)
{
    const size_t n = in.n;
    if (n == 0) return true;
    if (in.nw < 1 || in.nw > BGF_MAXNW) return false;
    cudaStream_t st = sgm_stream();
    const int nw = in.nw;
    dbuf dco, da, db, dcof, dsq, dnsq, dSP, dMU, dN, dC, dflag, ddl, ddcnt, dsp, dnsp;
    uint64_t * co = dco.get<uint64_t>((in.deg + 1) * nw);
    int64_t * a = da.get<int64_t>(n);
    uint64_t * b = db.get<uint64_t>(n);
    uint64_t * cof = dcof.get<uint64_t>(2 * n);
    uint64_t * sq = dsq.get<uint64_t>(4 * n);
    uint8_t * nsq = dnsq.get<uint8_t>(n);
    uint32_t * SP = dSP.get<uint32_t>(std::max<size_t>(1, in.nSP));
    uint64_t * MU = dMU.get<uint64_t>(std::max<size_t>(1, in.nSP));
    uint64_t * N = dN.get<uint64_t>(n * nw);
    uint64_t * C = dC.get<uint64_t>(2 * n);
    uint8_t * flag = dflag.get<uint8_t>(n);
    uint32_t * dl = ddl.get<uint32_t>(n * BGF_MAXD);
    uint32_t * dcnt = ddcnt.get<uint32_t>(n);
    uint32_t * sp = dsp.get<uint32_t>(n * BGF_MAXSP);
    uint16_t * nsp = dnsp.get<uint16_t>(n);
    if (!co || !a || !b || !cof || !sq || !nsq || !SP || !MU || !N || !C || !flag
            || !dl || !dcnt || !sp || !nsp)
        return false;
    std::vector<uint64_t> mu(in.nSP);
    for (size_t k = 0; k < in.nSP; k++) mu[k] = (~(uint64_t) 0) / in.SP[k];
    CK(cudaMemcpyAsync(co, in.coeffs, (in.deg + 1) * nw * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(a, in.a, n * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(b, in.b, n * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(cof, in.cof, 2 * n * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(sq, in.sq, 4 * n * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(nsq, in.nsq, n, cudaMemcpyHostToDevice, st));
    if (in.nSP) {
        CK(cudaMemcpyAsync(SP, in.SP, in.nSP * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(MU, mu.data(), in.nSP * 8, cudaMemcpyHostToDevice, st));
    }
    CK(cudaMemsetAsync(dcnt, 0, n * 4, st));
    bgf_norm_kernel<<<blocks_for(n), 128, 0, st>>>(N, C, flag, co, in.deg, nw, a, b,
            cof, sq, nsq, n);
    bgf_detect_kernel<<<(unsigned) std::min<size_t>(n, 65535), 256, 0, st>>>(dl, dcnt,
            flag, N, C, nw, SP, MU, in.nSP, n);
    bgf_divide_kernel<<<blocks_for(n), 128, 0, st>>>(sp, nsp, flag, N, C, nw, dl, dcnt, n);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(out.N, N, n * nw * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out.C, C, 2 * n * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out.flag, flag, n, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out.sp, sp, n * BGF_MAXSP * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out.nsp, nsp, n * 2, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return true;
}

/* test entry point: GMP-compatible BPSW on 2-limb inputs */
__global__ void bpsw_test_kernel(uint8_t * out, const uint64_t * c, size_t n)
{
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
            i += (size_t) gridDim.x * blockDim.x)
        out[i] = is_probab_prime(u128 { c[2 * i], c[2 * i + 1] });
}

bool batch_gpu_bpsw (uint8_t * prime, const uint64_t * c, size_t n)
{
    if (n == 0) return true;
    cudaStream_t st = sgm_stream();
    uint64_t * d_c;
    uint8_t * d_o;
    if (cudaMalloc(&d_c, 2 * n * sizeof(uint64_t)) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMalloc(&d_o, n) != cudaSuccess) { cudaGetLastError(); cudaFree(d_c); return false; }
    CK(cudaMemcpyAsync(d_c, c, 2 * n * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    bpsw_test_kernel<<<blocks_for(n), 128, 0, st>>>(d_o, d_c, n);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(prime, d_o, n, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    cudaFree(d_c);
    cudaFree(d_o);
    return true;
}

bool batch_gpu_classify (uint8_t * keep, const uint64_t * c, size_t n,
        unsigned lpb, unsigned batchlpb, unsigned batchmfb)
{
    if (n == 0) return true;
    if (lpb >= 128 || 2 * batchlpb >= 128 || batchmfb >= 128) return false;
    cudaStream_t st = sgm_stream();
    uint64_t * d_c;
    uint8_t * d_k;
    if (cudaMalloc(&d_c, 2 * n * sizeof(uint64_t)) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMalloc(&d_k, n) != cudaSuccess) { cudaGetLastError(); cudaFree(d_c); return false; }
    CK(cudaMemcpyAsync(d_c, c, 2 * n * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    classify_kernel<<<blocks_for(n), 128, 0, st>>>(d_k, d_c, n, pow2(lpb),
            pow2(2 * batchlpb), pow2(batchmfb));
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(keep, d_k, n, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    cudaFree(d_c);
    cudaFree(d_k);
    return true;
}
