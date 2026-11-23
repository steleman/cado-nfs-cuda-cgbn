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

/* ---- limb kernels ---- */

/* dst[0 .. nd) = floor(src[0 .. ns) / 2^(64 sl + sb)), sb < 64 */
__global__ void shr_kernel(uint64_t * dst, size_t nd, const uint64_t * src,
        size_t ns, size_t sl, unsigned sb)
{
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < nd;
            i += (size_t) gridDim.x * blockDim.x) {
        const size_t j = i + sl;
        const uint64_t lo = j < ns ? src[j] : 0;
        const uint64_t hi = j + 1 < ns ? src[j + 1] : 0;
        dst[i] = sb ? (lo >> sb) | (hi << (64 - sb)) : lo;
    }
}

/* first pass of d = a - b on n limbs (b has nb <= n limbs, zero above):
 * d_k = a_k - b_k, generate = a_k < b_k, propagate = d_k == 0 */
__global__ void sub_local_kernel(uint64_t * d, uint8_t * gp, const uint64_t * a,
        const uint64_t * b, size_t nb, size_t n)
{
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < n;
            k += (size_t) gridDim.x * blockDim.x) {
        const uint64_t x = a[k], y = k < nb ? b[k] : 0;
        const uint64_t r = x - y;
        d[k] = r;
        gp[k] = (uint8_t) ((x < y) | ((r == 0) << 1));
    }
}

/* (g, p) of a then b (a earlier), as for the carries of the product */
struct borrow_op {
    __device__ __forceinline__ uint8_t operator()(uint8_t a, uint8_t b) const
    {
        const uint8_t g = (b & 1) | ((b >> 1) & a & 1);
        const uint8_t pp = (a >> 1) & (b >> 1) & 1;
        return (uint8_t) (g | (pp << 1));
    }
};

/* d_k -= incoming borrow; the result goes to `out` (may be d) */
__global__ void sub_apply_kernel(uint64_t * out, const uint64_t * d,
        const uint8_t * bin, size_t n)
{
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < n;
            k += (size_t) gridDim.x * blockDim.x)
        out[k] = d[k] - (bin[k] & 1);
}

/* r = d if the subtraction r - T did not borrow (r >= T) */
__global__ void select_kernel(uint64_t * r, const uint64_t * d,
        const uint8_t * gp, const uint8_t * bin, size_t n)
{
    const uint8_t last = gp[n - 1], lin = bin[n - 1];
    const bool borrow = (last & 1) | ((last >> 1) & lin & 1);
    if (borrow) return;
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < n;
            k += (size_t) gridDim.x * blockDim.x)
        r[k] = d[k] - (bin[k] & 1);
}

/* ---- state ---- */

namespace {
struct buf {
    uint64_t * p = nullptr;
    size_t cap = 0;     /* limbs */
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
    /* work buffers */
    buf T, X, a, q1, q2, q3, t, r, d;
    uint8_t * gp = nullptr, * bin = nullptr;
    size_t cap_flags = 0;
    void * cub = nullptr;
    size_t cap_cub = 0;
};
mod_state M;

unsigned blocks_for(size_t n)
{
    return (unsigned) std::max<size_t>(1, std::min<size_t>(8192, (n + 255) / 256));
}

/* d = a - b (n limbs, b of nb limbs); d may be a */
bool sub(cudaStream_t st, uint64_t * out, const uint64_t * a, const uint64_t * b,
        size_t nb, size_t n, uint64_t * tmp)
{
    sub_local_kernel<<<blocks_for(n), 256, 0, st>>>(tmp, M.gp, a, b, nb, n);
    size_t have = M.cap_cub;
    if (cub::DeviceScan::ExclusiveScan(M.cub, have, M.gp, M.bin, borrow_op(),
                (uint8_t) 2, n, st) != cudaSuccess)
        return false;
    sub_apply_kernel<<<blocks_for(n), 256, 0, st>>>(out, tmp, M.bin, n);
    return true;
}

/* r = r - T if r >= T (n limbs, T of nb limbs) */
bool cond_sub(cudaStream_t st, uint64_t * r, const uint64_t * T, size_t nb,
        size_t n, uint64_t * tmp)
{
    sub_local_kernel<<<blocks_for(n), 256, 0, st>>>(tmp, M.gp, r, T, nb, n);
    size_t have = M.cap_cub;
    if (cub::DeviceScan::ExclusiveScan(M.cub, have, M.gp, M.bin, borrow_op(),
                (uint8_t) 2, n, st) != cudaSuccess)
        return false;
    select_kernel<<<blocks_for(n), 256, 0, st>>>(r, tmp, M.gp, M.bin, n);
    return true;
}

void shr(cudaStream_t st, uint64_t * dst, size_t nd, const uint64_t * src,
        size_t ns, size_t bits)
{
    shr_kernel<<<blocks_for(nd), 256, 0, st>>>(dst, nd, src, ns, bits / 64,
            (unsigned) (bits % 64));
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
    if (np == 0 || blk == 0 || nT == 0 || nX == 0)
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

    const size_t n1 = nT + 1;           /* r and the subtractions */
    const size_t la_max = blk + nT;     /* a = r 2^(64 len) + chunk */
    const size_t s1 = (N - 1) / 64;
    const size_t nq1 = la_max - s1 + 1;
    const size_t nq2 = nq1 + nX;
    const size_t s3 = (N + 1) / 64;
    const size_t nq3 = nq2 > s3 ? nq2 - s3 : 1;
    const size_t nt = nq3 + nT;
    if (!upload(M.T, T, n1, st) || !upload(M.X, X, nX, st)
            || !M.a.get(la_max + 1) || !M.q1.get(nq1) || !M.q2.get(nq2)
            || !M.q3.get(nq3) || !M.t.get(nt) || !M.r.get(n1) || !M.d.get(n1))
        return false;
    if (n1 > M.cap_flags) {
        cudaFree(M.gp); cudaFree(M.bin);
        M.gp = M.bin = nullptr;
        M.cap_flags = 0;
        if (cudaMalloc(&M.gp, n1) != cudaSuccess || cudaMalloc(&M.bin, n1) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        M.cap_flags = n1;
    }
    size_t need = 0;
    CK(cub::DeviceScan::ExclusiveScan(nullptr, need, M.gp, M.bin, borrow_op(),
                (uint8_t) 2, n1, st));
    if (need > M.cap_cub) {
        cudaFree(M.cub);
        M.cub = nullptr;
        M.cap_cub = 0;
        if (cudaMalloc(&M.cub, need) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        M.cap_cub = need;
    }

    CK(cudaMemsetAsync(M.r.p, 0, n1 * sizeof(uint64_t), st));
    size_t top = np % blk;
    if (top == 0) top = blk;
    size_t pos = np - top;
    for (size_t len = top ; ; len = blk) {
        /* a = r 2^(64 len) + P[pos .. pos + len) */
        const size_t la = len + nT;
        CK(cudaMemcpyAsync(M.a.p, M.P.p + pos, len * sizeof(uint64_t),
                    cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(M.a.p + len, M.r.p, nT * sizeof(uint64_t),
                    cudaMemcpyDeviceToDevice, st));
        /* q3 = ((a >> (N-1)) X) >> (N+1) */
        const size_t q1n = la > s1 ? la - s1 : 1;
        shr(st, M.q1.p, q1n, M.a.p, la, N - 1);
        if (!sgm_mul_dev(M.q2.p, M.q1.p, q1n, M.X.p, nX)) return false;
        const size_t q2n = q1n + nX;
        const size_t q3n = q2n > s3 ? q2n - s3 : 1;
        shr(st, M.q3.p, q3n, M.q2.p, q2n, N + 1);
        /* r = a - q3 T on n1 limbs (the true value is below 3 T) */
        if (!sgm_mul_dev(M.t.p, M.q3.p, q3n, M.T.p, nT)) return false;
        if (!sub(st, M.r.p, M.a.p, M.t.p, std::min(n1, q3n + nT), n1, M.d.p))
            return false;
        for (int i = 0; i < 3; i++)
            if (!cond_sub(st, M.r.p, M.T.p, n1, n1, M.d.p))
                return false;
        if (pos == 0) break;
        pos -= blk;
    }
    CK(cudaGetLastError());
    mp_limb_t * w = mpz_limbs_write(r, (mp_size_t) nT);
    CK(cudaMemcpyAsync(w, M.r.p, nT * sizeof(uint64_t), cudaMemcpyDeviceToHost, st));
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
