# polyselect on NVIDIA GPUs (branch `cado-nfs-gpu`)

In a CUDA build (see `linalg/bwc/README.gpu.md`), `polyselect` (size
optimization, stage 1) runs the collision search of Kleinjung's
algorithm on the GPU. The output is the same as the CPU code's.

## What runs on the GPU

For each ad, `collision_on_sq_conductor` tries special-q roots (q, rq);
for each, every root r of (m0+x)^d = N (mod p^2) gives the values
u = (r - rq)/q^2 (mod p^2) in [-M, M), and a collision (two equal u) is
a candidate polynomial. On the CPU, a decisional pass (DCS) tests for a
collision with 32-bit keys, and the exhaustive pass (CCS) finds the
collisions of the rq the DCS flagged.

`collision_on_sq_gpu` (`polyselect_collisions.cpp`) enumerates the same
(q, rq) in the same order and hands them all to the GPU
(`polyselect_gpu_kernels.cu`):

- 1/q^2 mod p^2 for every (q, p), 64-bit Montgomery arithmetic;
- stage A: the values u of every root, partitioned by their high bits
  into bins in GPU memory;
- stage B: each bin bucketed by its low bits in shared memory, and the
  buckets searched for equal values: an exact test.

The rq the GPU flags go through the CPU code (`collision_on_each_sq_r`:
DCS, then CCS), in order, so the matches and the polynomials are the
CPU's. A bin overflow (or a q^2 not invertible mod some p^2) also sets
the flag, which only costs a CPU pass. Size optimization of the matches
stays on the CPU, as do the root computations per ad.

Used when p^2 < 2^62 (p < 2^31), M < 2^61 and the values fit 8192
slices (all parameter files). `CADO_POLYSELECT_GPU=0` turns it off;
`CADO_POLYSELECT_GPU_DEVICE` picks the GPU (else the MPI/SLURM local
rank, else the process id modulo the number of GPUs);
`CADO_POLYSELECT_GPU_VERBOSE=1` prints the counts at exit.

## Checks

`CADO_POLYSELECT_GPU_CHECK=1`: for every rq, the exact answer (all values
u sorted, two equal?) and the CPU's DCS are computed and compared with
the GPU flag; any rq with equal values that the GPU missed aborts. Slow
(one thread sorts every rq's values): use a small `-nq` for large P.

| Parameters (random N) | rq | equal values | GPU flags | CPU DCS |
| --- | ---: | ---: | ---: | ---: |
| c100 (P 7000) | 15,625 | 185 | 185 | 185 |
| c120 (P 32000), ad 240 / 300 | 78,125 each | 616 / 709 | 616 / 709 | 637 / 727 |
| c140 (P 125000) | 156,250 | 1,077 | 1,077 | 1,079 |
| c160 (P 580000), nq 3125 | 3,125 | 14 | 14 | 17 |
| c180 (P 5e6) | 1,000 | 5 | 5 | 5 |
| c220 (degree 6, P 1e7) | 1,296 | 6 | 6 | 6 |

The CPU's DCS flags a few more (32-bit key collisions); its CCS then
finds nothing there.

## Results (one RTX PRO 4500 Blackwell)

Output identical to `CADO_POLYSELECT_GPU=0` (apart from timings and the
virtual-memory figure) in every case:

| Work unit | CPU | GPU | GPU time of it |
| --- | ---: | ---: | ---: |
| c120: 2 ad, `-t 1` | 46.0 s | 19.3 s | 0.08 s |
| c140: 1 ad, `-t 4` | 75.3 s | 21.8 s | 0.26 s |
| c160: 1 ad, `-t 8` | 208.3 s | 26.5 s | 1.15 s |
| c180: 1 ad, `-t 8` | 9.8 s | 0.9 s | 0.14 s |
| c220 (degree 6): 1 ad, `-t 8` | 21.5 s | 1.8 s | 0.33 s |

What remains is the size optimization of the raw polynomials (77% of the
c120 work unit with the GPU), floating-point code whose results decide
which polynomials are kept; it stays on the CPU.

`cado-nfs.py`: root optimization (`polyselect_ropt`) now gets one
polynomial per client thread per workunit (`tasks.polyselect.batch`
defaults to the client's threads; it was 5 rounded up to a multiple of
them, so a c120's 48 polynomials went to 8 of 16 clients).
