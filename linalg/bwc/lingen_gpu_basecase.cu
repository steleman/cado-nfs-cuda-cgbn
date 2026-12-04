/* Device side of lingen's binary basecase (see lingen_gpu_basecase.hpp).
 *
 * pi (b rows x DX*b columns) and E (b rows x L*m columns) live on the GPU as 0/1 bytes, row-major, coefficient k of
 * a segment in columns [k*w, (k+1)*w). A step's M [X_0 | X_1 | ...] over GF(2) is the INT8 GEMM of the 0/1 bytes
 * (INT32 accumulation, at most b per sum) reduced mod 2. */

#include "cado.h" // IWYU pragma: keep

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <cstring>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "lingen_gpu_basecase.hpp"

struct lingen_gpu_bc {
    unsigned int b, m, L, DX;
    int8_t * pi = nullptr;      /* b x DX*b */
    int8_t * E = nullptr;       /* b x L*m */
    int8_t * M = nullptr;       /* b x b */
    int32_t * Y = nullptr;      /* b x max(DX*b, L*m) */
    uint64_t * cells = nullptr; /* staging, b*b bits */
    int * flag = nullptr;
    cublasHandle_t h;
    /* the pipelined step */
    cudaStream_t st = nullptr;
    cudaEvent_t ev_next = nullptr;
    uint64_t * hM = nullptr, * hEt = nullptr, * hEn = nullptr;   /* pinned host staging */
    uint64_t * dM = nullptr, * dEt = nullptr, * dEn = nullptr;   /* device staging (cells) */
    int8_t * En = nullptr;                                        /* E_{t+1} after the step, b x m bytes */
    int32_t * Yn = nullptr;                                       /* b x m */
    /* reuse across calls: capacities, and bulk staging for loading E and reading pi */
    unsigned int capL = 0, capDX = 0;
    uint64_t * dbulk = nullptr;
    size_t bulk_bytes = 0;
};

/* dst rows r < ps <- E coefficient t rows (bytes), the others stay (E_{t+1} after the shift) */
__global__ void bc_k_merge_rows(int8_t * dst, const int8_t * E, size_t ldE, size_t col_t, unsigned int m, unsigned int ps)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) ps * m;
    if (idx >= tot) return;
    size_t r = idx / m, c = idx % m;
    dst[r * m + c] = E[r * ldE + col_t + c];
}

/* highest coefficient k < DX of pi with a non-zero byte, into *hi (atomicMax), -1 if none */
__global__ void bc_k_highest(int * hi, const int8_t * pi, size_t ld, unsigned int b, unsigned int DX)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) b * DX * b;
    if (idx >= tot) return;
    if (pi[(idx / ((size_t) DX * b)) * ld + idx % ((size_t) DX * b)]) atomicMax(hi, (int) ((idx % ((size_t) DX * b)) / b));
}

/* expand nk coefficients of bpack cells (b rows x w columns each) into dst rows (row stride ld bytes), columns from
 * col0 + kk*w */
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

/* pack columns [col0, col0 + w) of the b rows into bpack cells */
__global__ void bc_k_pack(uint64_t * cells, const int8_t * src, size_t ld, size_t col0, unsigned int b, unsigned int w)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int nbw = w / 64;
    size_t tot = (size_t) b * nbw;            /* one thread per (row, 64-column word) */
    if (idx >= tot) return;
    unsigned int r = idx / nbw, bj = idx % nbw;
    const int8_t * s = src + (size_t) r * ld + col0 + (size_t) bj * 64;
    uint64_t x = 0;
    for (int j = 0 ; j < 64 ; j++) x |= (uint64_t) (s[j] & 1) << j;
    cells[((size_t) (r / 64) * nbw + bj) * 64 + r % 64] = x;
}

/* pack nk consecutive coefficients (width w, from column col0) into bpack cells, coefficient after coefficient */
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

/* dst[r][col0 + c] = Y[r][c] & 1, c < n */
__global__ void bc_k_parity(int8_t * dst, size_t ld, size_t col0, const int32_t * Y, unsigned int b, size_t n)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) b * n;
    if (idx >= tot) return;
    size_t r = idx / n, c = idx % n;
    dst[r * ld + col0 + c] = (int8_t) (Y[idx] & 1);
}

/* rows r < ps of a segment of width w: X_{d+1} <- X_d for d in [dlo, dhi) going down, X_{dlo} <- 0 */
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
    size_t wmax = std::max((size_t) DX * b, (size_t) L * m);
    bool ok = cudaMalloc(&g->pi, (size_t) b * DX * b) == cudaSuccess
           && cudaMalloc(&g->E, (size_t) b * L * m) == cudaSuccess
           && cudaMalloc(&g->M, (size_t) b * b) == cudaSuccess
           && cudaMalloc(&g->Y, (size_t) b * wmax * 4) == cudaSuccess
           && cudaMalloc(&g->cells, (size_t) b * b / 8) == cudaSuccess
           && cudaMalloc(&g->flag, sizeof(int)) == cudaSuccess
           && cublasCreate(&g->h) == CUBLAS_STATUS_SUCCESS
           && cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking) == cudaSuccess
           && cudaEventCreateWithFlags(&g->ev_next, cudaEventDisableTiming) == cudaSuccess
           && cudaMallocHost(&g->hM, (size_t) b * b / 8) == cudaSuccess
           && cudaMallocHost(&g->hEt, (size_t) b * m / 8) == cudaSuccess
           && cudaMallocHost(&g->hEn, (size_t) b * m / 8) == cudaSuccess
           && cudaMalloc(&g->dM, (size_t) b * b / 8) == cudaSuccess
           && cudaMalloc(&g->dEt, (size_t) b * m / 8) == cudaSuccess
           && cudaMalloc(&g->dEn, (size_t) b * m / 8) == cudaSuccess
           && cudaMalloc(&g->En, (size_t) b * m) == cudaSuccess
           && cudaMalloc(&g->Yn, (size_t) b * m * 4) == cudaSuccess
           && cublasSetStream(g->h, g->st) == CUBLAS_STATUS_SUCCESS;
    g->capL = L; g->capDX = DX;
    g->bulk_bytes = std::max((size_t) L * b * m, (size_t) DX * b * b) / 8;
    ok = ok && cudaMalloc(&g->dbulk, g->bulk_bytes) == cudaSuccess;
    if (!ok) { cudaGetLastError(); bc_free(g); return nullptr; }
    return g;
}

/* One context is kept between calls (the allocations of pi, E and the GEMM output take longer than a short
 * basecase); it is reused when the dimensions match and L, DX fit. */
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
        /* some room, so that the next calls of the same depth fit */
        g = bc_alloc(b, m, L + L / 8, DX + 64);
        if (!g) g = bc_alloc(b, m, L, DX);
        if (!g) return nullptr;
    }
    g->L = L; g->DX = DX;
    cudaMemsetAsync(g->pi, 0, (size_t) b * DX * b, g->st);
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
    cudaFree(g->pi); cudaFree(g->E); cudaFree(g->M); cudaFree(g->Y); cudaFree(g->cells); cudaFree(g->flag);
    cudaFree(g->dM); cudaFree(g->dEt); cudaFree(g->dEn); cudaFree(g->En); cudaFree(g->Yn);
    cudaFreeHost(g->hM); cudaFreeHost(g->hEt); cudaFreeHost(g->hEn); cudaFree(g->dbulk);
    if (g->ev_next) cudaEventDestroy(g->ev_next);
    if (g->st) cudaStreamDestroy(g->st);
    cublasDestroy(g->h);
    delete g;
}

bool lingen_gpu_bc_load(lingen_gpu_bc * g, int seg, unsigned int k0, unsigned int nk, const uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    int8_t * X = seg ? g->E : g->pi;
    size_t ncell_words = (size_t) g->b * w / 64;       /* uint64 words per coefficient */
    if ((size_t) nk * ncell_words * 8 <= g->bulk_bytes) {
        if (cudaMemcpyAsync(g->dbulk, cells, (size_t) nk * ncell_words * 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess)
            return false;
        size_t tot = (size_t) nk * g->b * w;
        bc_k_expand<<<nblk(tot), 256, 0, g->st>>>(X, ld, (size_t) k0 * w, g->b, w, nk, g->dbulk);
        return cudaStreamSynchronize(g->st) == cudaSuccess;
    }
    /* in pieces of at most b*b bits through the staging buffer */
    unsigned int per = (unsigned int) std::max<size_t>(1, ((size_t) g->b * g->b / 64) / ncell_words);
    for (unsigned int k = 0 ; k < nk ; k += per) {
        unsigned int n = std::min(per, nk - k);
        if (cudaMemcpyAsync(g->cells, cells + (size_t) k * ncell_words, n * ncell_words * 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess)
            return false;
        size_t tot = (size_t) n * g->b * w;
        bc_k_expand<<<nblk(tot), 256, 0, g->st>>>(X, ld, (size_t) (k0 + k) * w, g->b, w, n, g->cells);
        if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;   /* the host buffer may change */
    }
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_get(lingen_gpu_bc * g, int seg, unsigned int k, uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    const int8_t * X = seg ? g->E : g->pi;
    size_t tot = (size_t) g->b * (w / 64);
    bc_k_pack<<<nblk(tot), 256, 0, g->st>>>(g->cells, X, ld, (size_t) k * w, g->b, w);
    if (cudaMemcpyAsync(cells, g->cells, (size_t) g->b * w / 8, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}

bool lingen_gpu_bc_apply(lingen_gpu_bc * g, const uint64_t * Mcells, unsigned int t, unsigned int pi_len)
{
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
        /* row-major Y (b x n) = M (b x b) X (b x n); column-major: Y^T (n x b) = X^T M^T */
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
    unsigned int b = g->b;
    /* pi: d from pi_len - full - 1 down to 0 moves up by one; pi_0 <- 0 */
    unsigned int dhi = pi_len - (full ? 1 : 0);
    bc_k_shift<<<nblk((size_t) ps * b), 256, 0, g->st>>>(g->pi, (size_t) g->DX * b, b, ps, 0, dhi);
    /* E: d from L - 2 down to t moves up by one; E_t <- 0 */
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
    bc_k_nonzero<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->flag, g->pi, (size_t) g->DX * b, (size_t) k * b, b, b);
    int f = 0;
    if (cudaMemcpyAsync(&f, g->flag, sizeof(int), cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    nz = f != 0;
    return true;
}

bool lingen_gpu_bc_step(lingen_gpu_bc * g, const uint64_t * Mcells, const uint64_t * Et_post,
                        unsigned int t, unsigned int ps, unsigned int u, int full, uint64_t * Enext)
{
    unsigned int b = g->b, m = g->m;
    size_t ldE = (size_t) g->L * m, ldP = (size_t) g->DX * b;
    /* the host buffers are those of the previous step: their copies were queued before that step's event, which the
     * previous call waited for */
    memcpy(g->hM, Mcells, (size_t) b * b / 8);
    memcpy(g->hEt, Et_post, (size_t) b * m / 8);
    if (cudaMemcpyAsync(g->dM, g->hM, (size_t) b * b / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    if (cudaMemcpyAsync(g->dEt, g->hEt, (size_t) b * m / 8, cudaMemcpyHostToDevice, g->st) != cudaSuccess) return false;
    bc_k_expand<<<nblk((size_t) b * b), 256, 0, g->st>>>(g->M, b, 0, b, b, 1, g->dM);
    bc_k_expand<<<nblk((size_t) b * m), 256, 0, g->st>>>(g->E, ldE, (size_t) t * m, b, m, 1, g->dEt);
    int32_t one = 1, zero = 0;
    bool have_next = t + 1 < g->L;
    if (have_next) {
        /* E_{t+1} after the step: M E_{t+1} with rows < ps from E_t (the shift) */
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
    /* the step itself, as apply + shift */
    struct { int8_t * X; size_t ld; size_t col0; size_t n; } parts[2] = {
        { g->pi, ldP, 0, (size_t) u * b },
        { g->E, ldE, (size_t) (t + 1) * m, have_next ? (size_t) (g->L - t - 1) * m : 0 },
    };
    for (auto const & P : parts) {
        if (!P.n) continue;
        if (cublasGemmEx(g->h, CUBLAS_OP_N, CUBLAS_OP_N, (int) P.n, (int) b, (int) b, &one,
                    P.X + P.col0, CUDA_R_8I, (int) P.ld, g->M, CUDA_R_8I, (int) b,
                    &zero, g->Y, CUDA_R_32I, (int) P.n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        bc_k_parity<<<nblk((size_t) b * P.n), 256, 0, g->st>>>(P.X, P.ld, P.col0, g->Y, b, P.n);
    }
    if (ps) {
        unsigned int dhi = u - (full ? 1 : 0);
        bc_k_shift<<<nblk((size_t) ps * b), 256, 0, g->st>>>(g->pi, ldP, b, ps, 0, dhi);
        bc_k_shift<<<nblk((size_t) ps * m), 256, 0, g->st>>>(g->E, ldE, m, ps, t, have_next ? g->L - 1 : t);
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
    bc_k_highest<<<nblk((size_t) b * g->DX * b), 256, 0, g->st>>>(g->flag, g->pi, (size_t) g->DX * b, b, g->DX);
    if (cudaMemcpyAsync(&hi, g->flag, sizeof(int), cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(g->st) != cudaSuccess) return false;
    len = (unsigned int) (hi + 1);
    return true;
}

bool lingen_gpu_bc_get_range(lingen_gpu_bc * g, int seg, unsigned int k0, unsigned int nk, uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    const int8_t * X = seg ? g->E : g->pi;
    size_t bytes = (size_t) nk * g->b * w / 8;
    if (!nk) return true;
    if (bytes > g->bulk_bytes) {
        for (unsigned int k = 0 ; k < nk ; k++)
            if (!lingen_gpu_bc_get(g, seg, k0 + k, cells + (size_t) k * g->b * w / 64)) return false;
        return true;
    }
    size_t tot = (size_t) nk * g->b * (w / 64);
    bc_k_pack_n<<<nblk(tot), 256, 0, g->st>>>(g->dbulk, X, ld, (size_t) k0 * w, g->b, w, nk);
    if (cudaMemcpyAsync(cells, g->dbulk, bytes, cudaMemcpyDeviceToHost, g->st) != cudaSuccess) return false;
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}
