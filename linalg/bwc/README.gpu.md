# bwc on NVIDIA GPUs (GF(2), branch `cado-nfs-gpu`)

The block Wiedemann linear algebra for factoring (`bwc.pl`, GF(2)) runs its
sparse matrix products (`krylov`, `mksol`, `secure`, `gather`) and its large
polynomial-matrix products and quadratic basecase (`lingen_b64`) on the GPU.

## Build

CUDA is detected at configure time (`ENABLE_CUDA`, on by default when `nvcc`
is found; `CUDACXX=/usr/local/cuda/bin/nvcc` if it is not on the `PATH`).
`CMAKE_CUDA_ARCHITECTURES` defaults to `$CADO_CUDA_ARCHITECTURES`, else
the GPUs of the build host (`native`), else (no GPU on the build host)
`100-real;120-real;120-virtual`; see the top-level README.gpu.md. Set it
explicitly when building for other machines, for example `120` for
Blackwell RTX PRO cards or `100` for B200. NCCL is used when found
(`ENABLE_NCCL`, `NCCL_HOME`).

For several GPUs, build with MPI (`MPI=1` with `mpicc` on the `PATH`; with
CMake 3.31, `MPI=<path>` makes `find_package` look for a config package and
fail with Open MPI).

## Use

Nothing to change: in a CUDA build with a GPU present, `bwc.pl` (and so
`cado-nfs.py`) uses it (`gpu=auto`):

- `mm_impl=cuda`, one GPU per matrix block;
- one GPU: `thr=1`; several GPUs in an MPI build: one MPI job per GPU
  (`mpi=<ngpu>`, `thr=1`), vectors exchanged GPU to GPU through NCCL;
  several GPUs without MPI: one thread per GPU, vectors on the host;
- `lingen_thr=` the `thr=` that was asked for (lingen is OpenMP-parallel; it
  used to run on one thread by default);
- the default block size `m=n=64` becomes `m=n=simd=128` (`gpu_block`): a
  128-bit product costs the GPU about what a 64-bit one costs, so krylov and
  mksol need half as many.

`gpu=0` keeps the CPU code, `gpu=1` fails without a GPU, `gpu_block=64` keeps
`m=n=64`. `comm=mpi` or `comm=nccl` (`cado-nfs.py --mpi` / `--nccl`, as
`tasks.linalg.bwc.comm`) asks for MPI jobs with that transport, and
`bwc.pl` stops when the build cannot do it (no MPI; for `nccl`, no NCCL
or no GPU products); see README.gpu.md at the top of the tree. With `mpi=` given by hand, each job gets one GPU (by local rank,
`CADO_BWC_CUDA_DEVICE` forces one).

Environment switches:

| Variable | Effect |
| --- | --- |
| `CADO_BWC_CUDA_RESIDENT=0` | vectors on the host (copies around each product) |
| `CADO_BWC_GPU_COMM=nccl\|mpi` | multi-GPU transport (default NCCL if built in; set by `comm=`); a transport the build lacks stops the job |
| `CADO_BWC_CUDA_VERBOSE=1` | per-process product count and kernel/copy times; per layout, the time to make its items and to upload it |
| `CADO_BWC_CUDA_LAYOUT_SUM=1` | with `CADO_BWC_CUDA_VERBOSE`: two checksums of each layout (indices, items), to compare two builds |
| `CADO_BWC_CUDA_BANDS=<n>` | column bands of the gather product (default: from the L2 size, see below) |
| `CADO_BWC_CUDA_TRANSPOSE=0` | keep the atomic scatter for the other direction (default: a transposed copy, see below) |
| `CADO_BWC_SIMULATE_GPUS=<n>` | testing: pretend there are n GPUs (they share the real ones; pass it to the ranks with `mpi_extra_args="-x CADO_BWC_SIMULATE_GPUS"`) |

## How it works

- `matmul-cuda.cpp`, `matmul-cuda-kernels.cu`: the `cuda` matmul backend. The
  block is uploaded in the `matrix_u32` layout, cut into work items of at most
  4096 indices (rows are very uneven: median 33, longest 182,916 on the c120
  block), one warp per item, XOR of the gathered source elements, atomic XOR
  for the pieces of a split row. The other direction (secure) is an atomic
  scatter.
- `mmt_cuda` (`matmul_top`): krylov, mksol and secure keep their vectors on
  the GPU for a whole interval (x dot products, `addmul_tiny` and the product
  run there); the host sees them only at checkpoints. With several jobs, a
  product is followed by an XOR reduce-scatter (NCCL has no XOR reduction:
  grouped send/recv plus an XOR kernel) and an in-place all-gather, the same
  data movement as `mmt_vec_reduce` + `mmt_vec_broadcast`.
- NVSHMEM is not used: the only per-iteration traffic is the bulk vector
  exchange, which NCCL does at link speed, and the dot products are summed
  once per interval.

## Results (one RTX PRO 4500 Blackwell, i9 32 threads)

c120 matrix, 635,213 rows, 106.8 entries per row:

| | CPU (bucket, 32 threads) | GPU |
| --- | ---: | ---: |
| prep | 2.6 s | 2.7 s |
| secure | 20.2 s | 4.6 s |
| krylov | 152.2 s | 11.8 s |
| lingen | 24.5 s (1 thread) | 13.1 s (32 threads, m=n=128) |
| mksol | 76 s | 6.6 s |
| bwc total | 276 s | 40.3 s |

Per product: 1.02 ms at 64 bits, 1.04 ms at 128, 1.3 ms at 256 (bench). The
whole `cado-nfs.py` c120 went from 28.6 to 25.4 min; sieving is now most of
it.

Checks: V, A, S and C files byte-identical between the host loop and the GPU
loop, and between 1x1 and 2x2 / 3x1 / 1x3 MPI grids (both transports, 4
ranks on one GPU); full runs factor the c120. Multi-GPU speed is untested
(single-GPU host).

## lingen on the GPU: measured, not done (Nov 2026)

On the c120 (m = n = 128, 10000 iterations), lingen_b64 takes 12.3 s
wall (106 s CPU): 6.8 s in the basecase (128 sequential calls on length
79, which a GPU cannot run in parallel) and 5.4 s in the recursive
products, plain gf2x_mul per entry (all below the ternary/cantor FFT
thresholds of 6400). The GPU has no carry-less multiply; its 1-bit
tensor-core MMA (mma.sync m16n8k256 b1 and.popc, correct on sm_120)
peaks at ~122 T GF(2) multiply-adds/s on the RTX PRO 4500, against
~92 T achieved by gf2x with PCLMUL on 32 threads (~340 T peak). A GPU
lingen would at best match the CPU here, so it was not written.
recursive:64 instead of 128 gave the same F files in 10.8 s instead of
11.8 s with 35% more CPU; not changed.

## The product kernel: measured limits (c140, Nov 2026)

c140 matrix: 1,679,568 rows, 210.3 M entries (125 per row), m = n = 128
(one 128-bit vector, `W = 2`): 3.34-3.44 ms per product, so krylov 99.6 s
and mksol 48.3 s of the 221 s of linear algebra.

- The gathers set the speed: 210 M random 16-byte reads from a 27 MB
  vector (in L2) per product, ~2 TB/s of L2 sector traffic; the index
  stream is only ~250 GB/s of DRAM.
- Fewer lanes per row (16, 8 or 4 lanes per row, 2-8 rows per warp,
  more loads in flight per lane, fewer shuffle steps; split rows still a
  warp each): 3.36 / 3.44 / 3.60 ms against 3.36-3.44 ms for a warp per
  row; output identical. Not kept.
- No hot columns to keep in shared memory: after balancing, the source
  indices are uniform (each power-of-two range holds its share), and the
  heaviest 8192 columns hold 1.7% of the entries (65536: 10.5%).
- Wider vectors (`gpu_block=256`, m = n = simd = 256), measured on the
  c140 with cado-nfs.py's bwc.pl command otherwise unchanged:

  | | m = n = 128 (default) | m = n = 256 |
  | --- | ---: | ---: |
  | per product | 3.47 ms | 5.02 ms (1.45x) |
  | prep + secure | 29.8 s | 30.0 s |
  | krylov | 99.6 s | 83.1 s |
  | lingen_b64 (32 threads) | 41.1 s | 78.0 s |
  | mksol | 48.3 s | 38.3 s |
  | gather | 1.6 s | 2.5 s |
  | total | 220.4 s | 231.9 s |

  Both find left nullspace vectors. The products cost 1.45x per product
  on this matrix (1.25x on the c120's smaller one), so krylov and mksol
  gain only 0.79-0.83x, and lingen nearly doubles: 128 stays the
  default. 256 would pay only with a GPU lingen or a matrix whose
  products dominate more.
- Counters (Nsight Compute) need root here (`RmProfilingAdminOnly`);
  these are timings.

On a PRO 6000 (128 MB L2, more bandwidth: untested estimate) the vector
of matrices up to twice this size still fits in L2.

## Column bands: the source vector larger than L2 (c160, Nov 2026)

c160 matrix: 5,226,374 rows, 790.5 M entries (151 per row), m = n = 128:
the source vector is 84 MB, more than the 64 MB L2, and a product took
30.8 ms (39 ns per thousand entries, against 16 at c140, whose 27 MB
vector stays in L2). Linear algebra was 4357 s of the c160 run (krylov
2648 s, mksol 1296 s).

The indices are now regrouped by column band when the matrix is
uploaded (each band's part of each row, in the original order; a row
with nothing in a band has no item there), and the gather runs band
after band: the first stores, the others XOR into the result (cleared
first; pieces of split rows stay atomic). Each band reads only its slice
of the source vector. The scatter (secure) walks all the bands' items.
The default is the fewest bands whose slice takes at most 3/4 of the L2;
`CADO_BWC_CUDA_BANDS` sets it. krylov, 1000 iterations, A files
identical in every case:

| | 1 band | 2 | 3 | 4 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| c160, ms per product | 30.8 | **15.8** | 18.0 | 20.8 | 26.0 |
| c140, ms per product | **3.41** | 4.24 | | | |

(more bands rewrite the result vector more often). Defaults: c160 2
bands, c140 1. 70/70 bwc and matmul tests, also with
`CADO_BWC_CUDA_BANDS=3` forced on their small matrices.

Full bwc.pl on the c160 matrix (same command as cado-nfs.py's), before
-> after: krylov 2648 -> 1427 s, mksol 1296 -> 701 s, secure 234 -> 240
s, lingen 129 s, gather 6 -> 19 s; total 4360 -> 2524 s (prep 48 -> 5 s
only because the matrix cache existed). 2 x 64 kernel vectors found
(rank 64 each), as before.

## The other direction: a transposed copy instead of the scatter (Nov 2026)

secure (and the bwc gather program) multiply in the direction the matrix
is not stored for: an atomic XOR per entry. On the c160 matrix, at 64
bits, 45 ms per product; secure does interval + 16 of them (5016: 240 s
of the 2524 s above). After 8 such products the matrix is now
transposed on the GPU (entries counted per column with atomics, a CUB
prefix sum, each entry put at its column's next place with a 64-bit
atomic counter, so the order within a column varies from run to run but
the products do not), the items made on the host as for the stored
matrix (bands included), and the products are gathers. Only if the GPU
has room for the second copy (it keeps 256 MB free); otherwise, and with
`CADO_BWC_CUDA_TRANSPOSE=0`, the scatter.

secure on the c160 matrix with interval=500 (516 products): 27.1 s ->
11.4 s (transposition 2.2 s on the GPU, items and upload 0.7 s; then
about 10 ms per product); check vectors Cd0-64.500 and Cv0-64.516
identical. A host transposition was tried first: 35 s on one thread,
28 s on 32 threads by item range (each column's rows from all threads
side by side: false sharing), 15 s by column range (every thread reads
every entry). 70/70 bwc and matmul tests, also with 3 bands forced and
with the transposition off.

Full bwc.pl on the c160 matrix, with bands and the transposed copy:
krylov 1402 s, mksol 714 s, secure 240 -> 55 s, lingen 128 s, gather
21 s (its K files written at 48 MB/s against 446 MB/s in the original
run: the disk, not the products); total 2337 s, against 4360 s before
the bands. 2 x 64 kernel vectors found (rank 64 each).

## GPU `lingen_b64`: 4-step 2D NTT, bit-packed basecase, GPU PLE (Dec 2026)

On the real c180r4 Krylov sequence (`A0-128.0-335872`, `m = n = 128`, 335,872
coefficients, RTX PRO 4500 Blackwell + i9-13900K), optimizing GPU `lingen_b64`
brought total wall time from **229.3 s** (rebuilt with `-O3 -g0 -DNDEBUG`;
239.8 s original) down to **159.9 s** (**-30.3% / 1.43x**, CPU time
1,329 s -> 215.8 s = **6.16x less CPU**), with all four `F.sols*` files
byte-identical and `CADO_LINGEN_GPU_CHECK=1` clean:

| Stage | Elapsed | CPU | L0 (N=262k) | L1 (N=131k) | L12 basecase | Key change |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`-O3`) | 229.33 s | 1329.0 s | 44.2 s (CPU) | 41.1 s | 50.0 s | 1D NTT <= 2^17, INT8 basecase |
| Stage 1 | 187.75 s | 240.0 s | 30.2 s | 18.2 s | 50.0 s | 4-step 2D NTT up to 2^24, compact `A_hat`, cached twiddles, `HostPool` |
| Stage 2 | 163.89 s | 218.7 s | 23.9 s | 16.7 s | 34.2 s | Bit-packed 4-bit M4RI basecase (`b <= 512`), fused `bc_k_build_M_bp`, `N1+1` bank-free 2D NTT |
| Final | **159.90 s** | **215.8 s** | **25.2 s** | **16.9 s** | **31.2 s** | Direct `DA` short NTT (`N <= 8192`), coalesced `k_pack`, merged H2D DMA, O(b) `sigma_inv`, OOM-retry pool |

- **GPU PLE (`lingen_gpu_ple=auto|0|1` / `CADO_LINGEN_GPU_PLE`)**: bit-exact
  GPU PLE of `E_t` on its own non-blocking stream (`st_ple`), verified against
  CPU `E_t.ple(delta)` at `b = 256` and `b = 2048` (`lingen_gpu_check=1`).
  On the 5.8 GHz i9-13900K + 82-SM RTX PRO 4500, overlapping CPU AVX2 PLE with
  step `t-1`'s GPU GEMMs is slightly faster than sharing SMs with GPU PLE
  (`b = 2048, L = 80`: 0.83 s vs 0.99 s; `b = 4096, L = 30`: 2.23 s vs
  3.06 s), so `lingen_gpu_ple=auto` keeps CPU PLE overlapped by default while
  `lingen_gpu_ple=1` enables GPU PLE on slower-host / larger-GPU nodes (B200,
  RTX PRO 6000).
- **New CLI switches** (forwarded through `bwc.pl` and `cado-nfs.py` as
  `tasks.linalg.bwc.<name>`, environment variables take precedence):
  `lingen_gpu_ntt2d=auto|0|1`, `lingen_gpu_basecase_bp=auto|0|1`,
  `lingen_gpu_ple=auto|0|1`.
