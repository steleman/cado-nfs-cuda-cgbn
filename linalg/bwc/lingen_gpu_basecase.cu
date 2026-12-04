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
};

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

lingen_gpu_bc * lingen_gpu_bc_create(unsigned int b, unsigned int m, unsigned int L, unsigned int DX)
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
           && cublasCreate(&g->h) == CUBLAS_STATUS_SUCCESS;
    if (!ok) { cudaGetLastError(); lingen_gpu_bc_destroy(g); return nullptr; }
    cudaMemset(g->pi, 0, (size_t) b * DX * b);
    return g;
}

void lingen_gpu_bc_destroy(lingen_gpu_bc * g)
{
    if (!g) return;
    cudaFree(g->pi); cudaFree(g->E); cudaFree(g->M); cudaFree(g->Y); cudaFree(g->cells); cudaFree(g->flag);
    cublasDestroy(g->h);
    delete g;
}

bool lingen_gpu_bc_load(lingen_gpu_bc * g, int seg, unsigned int k0, unsigned int nk, const uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    int8_t * X = seg ? g->E : g->pi;
    size_t ncell_words = (size_t) g->b * w / 64;       /* uint64 words per coefficient */
    /* in pieces of at most b*b bits through the staging buffer */
    unsigned int per = (unsigned int) std::max<size_t>(1, ((size_t) g->b * g->b / 64) / ncell_words);
    for (unsigned int k = 0 ; k < nk ; k += per) {
        unsigned int n = std::min(per, nk - k);
        if (cudaMemcpy(g->cells, cells + (size_t) k * ncell_words, n * ncell_words * 8, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        size_t tot = (size_t) n * g->b * w;
        bc_k_expand<<<nblk(tot), 256>>>(X, ld, (size_t) (k0 + k) * w, g->b, w, n, g->cells);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_get(lingen_gpu_bc * g, int seg, unsigned int k, uint64_t * cells)
{
    unsigned int w = seg ? g->m : g->b;
    size_t ld = seg ? (size_t) g->L * g->m : (size_t) g->DX * g->b;
    const int8_t * X = seg ? g->E : g->pi;
    size_t tot = (size_t) g->b * (w / 64);
    bc_k_pack<<<nblk(tot), 256>>>(g->cells, X, ld, (size_t) k * w, g->b, w);
    return cudaMemcpy(cells, g->cells, (size_t) g->b * w / 8, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool lingen_gpu_bc_apply(lingen_gpu_bc * g, const uint64_t * Mcells, unsigned int t, unsigned int pi_len)
{
    unsigned int b = g->b;
    if (cudaMemcpy(g->cells, Mcells, (size_t) b * b / 8, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    bc_k_expand<<<nblk((size_t) b * b), 256>>>(g->M, b, 0, b, b, 1, g->cells);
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
        bc_k_parity<<<nblk((size_t) b * P.n), 256>>>(P.X, P.ld, P.col0, g->Y, b, P.n);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_shift(lingen_gpu_bc * g, unsigned int ps, unsigned int t, unsigned int pi_len, int full)
{
    if (!ps) return true;
    unsigned int b = g->b;
    /* pi: d from pi_len - full - 1 down to 0 moves up by one; pi_0 <- 0 */
    unsigned int dhi = pi_len - (full ? 1 : 0);
    bc_k_shift<<<nblk((size_t) ps * b), 256>>>(g->pi, (size_t) g->DX * b, b, ps, 0, dhi);
    /* E: d from L - 2 down to t moves up by one; E_t <- 0 */
    if (t + 1 < g->L)
        bc_k_shift<<<nblk((size_t) ps * g->m), 256>>>(g->E, (size_t) g->L * g->m, g->m, ps, t, g->L - 1);
    else
        bc_k_shift<<<nblk((size_t) ps * g->m), 256>>>(g->E, (size_t) g->L * g->m, g->m, ps, t, t);
    return cudaGetLastError() == cudaSuccess;
}

bool lingen_gpu_bc_pi_nonzero(lingen_gpu_bc * g, unsigned int k, bool & nz)
{
    unsigned int b = g->b;
    cudaMemset(g->flag, 0, sizeof(int));
    bc_k_nonzero<<<nblk((size_t) b * b), 256>>>(g->flag, g->pi, (size_t) g->DX * b, (size_t) k * b, b, b);
    int f = 0;
    if (cudaMemcpy(&f, g->flag, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    nz = f != 0;
    return true;
}
