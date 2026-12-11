# las on NVIDIA GPUs (branch `cado-nfs-gpu`)

In a CUDA build (see `linalg/bwc/README.gpu.md` for the build), las does
its sieving and its cofactorization on the GPU. Every piece gives the
same relations as the CPU code; each was checked against it.

## What runs where

| Step | GPU code | Used when | Switch |
| --- | --- | --- | --- |
| Sieving: lognorms, bucket and small sieve, survivors, resieving | `las-sieve-gpu*.cpp/.cu` | two sides with factor bases, no sublattices, I <= 2^16, resieving on (all default parameter files) | `CADO_LAS_GPU_SIEVE=0` |
| Top-level bucket fill only | `las-fill-gpu*.cpp/.cu` | when the siever does not apply but the top level is 1 | `CADO_LAS_GPU_FILL=0` |
| Cofactorization (P-1, P+1, ECM chains) | `ecm/facul-gpu*`, `las-cofac-gpu.cpp` | cofactors below 2^126 | `CADO_LAS_GPU_COFAC=0` |

What stays on the CPU: the small sieve set-up per special-q
(`small_sieve_init`), and per survivor the trial division with the primes
the GPU found, the norm checks and the relation output
(`cofactoring_sync`, unchanged).

### The siever

For a special-q, the GPU sieves the whole region, both sides, in slabs of
2^25 positions:

- lognorms: `lognorm_smart` row by row, the same double operations
  (built with `-fmad=false`: the CPU code has no FMA);
- bucket-sieved primes (all levels): the root transform, the
  Franke-Kleinjung reduction and walk of `las-plattice.hpp`, adding logp
  to 16-bit sums; the walks carry over from one slab to the next;
- small primes: the entries that `small_sieve_init` made, in shared
  memory tiles;
- `S = max(lognorm - (sum mod 256), 0)`, survivors as `search_survivors`
  (both sides at most the bound, gcd(i,j) = 1, only (1,0) on row 0);
- resieving: the bucket-sieved lattices are walked again over a bitmap of
  the survivors (a 16 KB summary of it in shared memory), and the small
  entries that `resieve_small_bucket_region` records are tested.

Each bucket region with survivors then goes through
`process_bucket_region_run::run_gpu`: the survivors, and the purged
updates and resieved primes as `purge_buckets` and `resieve` would have
made them, then `cofactoring_sync`.

### Cofactorization

`facul_gpu` runs the method chains of the strategy (the default strategy
or a strategy file) on the GPU, one thread per (candidate, side), with
64- or 128-bit Montgomery arithmetic: stage 1 interprets CADO's own PRAC
bytecode (ECM, P+1) or uses the P-1 exponent, stage 2 runs `stage2.cpp`'s
plan, found factors go through `facul_doit_onefm`'s tests and BPSW. The
curves are computed over Q on the host. Candidates of all threads are
batched (`CADO_LAS_GPU_BATCH`, 65536, or after `CADO_LAS_GPU_WAIT`, 1 s).

## Process layout

las is fastest as one process per GPU with several subjobs:
`-t Machine,16,2` is 16 subjobs of 2 threads, each with its own
special-q. A subjob sieves a special-q on the GPU while its threads
cofactor the previous one (below), and many subjobs keep the GPU busy.
Subjobs of one process share the GPU; separate processes take turns on
it (16 x `las -t 2` on the c120: 4.9 s, one `-t Machine,8,4`: 2.5 s).
NVIDIA MPS should let separate processes share it too (not tested here).

`cado-nfs.py` does this by itself when `linalg/bwc/cuda_devices` finds a
GPU and nothing else is asked: `tasks.sieve.las.threads=Machine,J,t`
with J x t = the threads per GPU, t = 2 threads a subjob up to I=13, 4
at I=14 and 15, 8 from I=16 (below), and the server hands out at most one
sieving workunit per GPU at a time (`CADO_SIEVE_WU_LIMIT`, in
`scripts/cadofactor/wudb.py`); polynomial selection and the other tasks
keep their clients. With several GPUs, each las claims a GPU at start
(utils/gpu_claim.cpp, lock files in `$TMPDIR/cado-gpu-<uid>`: the las of
a node take the GPUs in turn) and puts it in `CADO_LAS_GPU_DEVICE`, which
the siever, the bucket fill and the cofactorization all read;
`CADO_LAS_GPU_DEVICE` or an MPI/SLURM local rank override the claim.
(Until Nov 2026 las used its own lock, `/tmp/cado-las-gpu-<uid>-<dev>.lock`,
on multi-GPU hosts only, and its parts read the ranks differently.)
Setting `tasks.sieve.las.threads` yourself turns the layout off, except
`gpu-auto`: then each las chooses `Machine,J,t` itself from the CPUs it
may use (its affinity mask), the GPUs it sees and its -I or -A, J x t =
CPUs / GPUs (at least 4), or `auto` without a GPU, and the rest of the
layout stays.
For clusters whose nodes differ (see the top-level README.gpu.md).
`las -t gpu-auto` works outside cado-nfs.py too.

The GPU siever keeps the GPU busy but not the CPU (c160, I=14,
`Machine,8,4`: GPU 96% busy, las at 120% CPU, the machine 86% idle). So
`cado-nfs.py` also starts CPU sieving clients
(`cado-nfs-client.py --sieve_cpu_threads N`): they take sieving
workunits only, beside the one per GPU (theirs do not count against
`CADO_SIEVE_WU_LIMIT`), and run las with `-t N` and without the GPU
(`CUDA_VISIBLE_DEVICES=`, `CADO_LAS_GPU_SIEVE=0`, `CADO_LAS_GPU_COFAC=0`).
By default, clients of 8 threads (`slaves.cpu_sieve_threads`) on the
threads that the GPU sievers (2 each) and the server (2) leave:
`slaves.cpu_sieve_clients`, 0 to turn them off; on a cluster
(`gpu-auto`), set both. c160 on an i9-13900K (32 threads) with an RTX
PRO 4500: 3 clients of 8 threads sieve 9.9 special-q/s (0.30 s each per
las) beside the GPU's 93/s, which slows down by about 1%: about 9% more
special-q. Sieving stops when there are enough relations, without
waiting for the workunits of the CPU clients.

## Checks

- `CADO_LAS_GPU_SIEVE_CHECK=1`: las sieves on the CPU, and
  `process_bucket_region` compares every region's sieve array with the
  GPU's at the positions with gcd(i,j) = 1 (`CADO_LAS_GPU_SIEVE_NORMS=1`:
  the lognorms alone). c120 polynomial: 0 mismatches at I = 12, 13, 14,
  15, special-q 1000000-1000400 and 2000000-2000200. (Before the fix
  below, I = 14 and 15 had one mismatch every few dozen special-q, at
  (1,0) on side 0.)

## Optimizations (Nov 2026), from Nsight Compute

c120 work unit (10000 special-q range, I = 12, `-t Machine,8,4`), las
time 1.49 s -> 1.18 s, relations identical:

- `lsg_resieve_small`: a warp per survivor, its lanes over the small
  entries (it was a thread per survivor: 8% occupancy): 194 -> 25 us.
- `lsg_small_tiles`: tiles of 2^14 positions (32 KB of shared sums: 3
  blocks an SM instead of 1): 242 -> 128 us.
- `lsg_norms`: a thread per row instead of a warp per row (all 32 lanes
  computed the same row: FP64 pipe 72% busy), with 16-byte stores.
- Bug: every small sieve entry hits (0,0), whose 16-bit sum, past 65535
  (I >= 14), carried into (1,0) in the same 32-bit word; (0,0) (never a
  survivor) is no longer sieved.
- Tried and dropped: testing the survivors against each lattice instead
  of walking the lattices again (exact, but slower with the ~5000
  survivors per special-q the GPU keeps), batching the resieve walk,
  larger blocks for it, other subjob layouts, larger mfb/lambda.

cado-nfs.py also gives the GPU siever workunits 5 times longer (each las
pays ~0.3 s to start): c120 sieving 7.5 -> 5.4 min.
- `sieve/ecm/facul_gpu_test` compares the GPU cofactorization with
  `facul_all` on a `las -dump-cofactors` file (identical on 1,268,053
  three-large-prime candidates).
- Relations identical to the CPU in every run below.

## CPU time per special-q (Nov 2026)

With the GPU sieving, the CPU's share is what a faster GPU waits on when
a node has few threads per GPU (a B200 node: ~28 threads per GPU, with a
GPU several times this one). Profile of the c140 benchmark (25000 q,
`Machine,16,2`), CPU samples of las:

| Part | Share |
| --- | ---: |
| writing relations (`get_relation`, `compress`, `operator<<`) | ~23% before, ~6% after |
| norm set-up per special-q (`lognorm_smart`: real roots of polynomials, double) | ~13-17% |
| GPU sieve host side (`las_sieve_gpu_sieve`, launches) | ~11-14% |
| survivors: trial division, norms (`cofactoring_sync`) | ~15% |
| system time: futex (thread pool, GPU waits), per-thread CPU clocks | 4-5 s of ~20 s |

- **Relations are written directly** (`cofac_standalone::format_relation`):
  the primes as 64-bit integers, sorted, printed in hex, instead of a
  `relation` with two `mpz` per prime (the root is not printed),
  `compress()` copying them, and `mpz_get_str`. Taken when no duplicate
  check (`-dup`), no Galois and no descent, all values within 64 bits;
  otherwise the old code. Output byte-identical: the 227,192 relations of
  the benchmark, sorted, equal the old binary's. CPU (user) 16.1-16.4 s
  -> 15.1 s; wall unchanged (GPU-bound here).
- A different allocator (jemalloc, tcmalloc) changed nothing.
- The norm set-up iterates its root finding to the last bit; anything
  faster would change the norms, and so the relations. Left as is.

## Results (one RTX PRO 4500 Blackwell, i9 32 threads)

c120 polynomial and parameters (I = 12, two large primes), special-q
1000000-1008000:

| | wall |
| --- | ---: |
| CPU, `-t 32` | 8.32 s |
| GPU siever, `-t 32` | 3.65 s |
| GPU siever, `-t Machine,4,8` | 1.68 s |
| GPU siever, `-t Machine,8,4` | 1.39 s |

The GPU needs about 2.2 ms per special-q (both sides); with 8 subjobs it
is the limit, at about 7 CPU threads busy. Larger areas: I = 14, 1.77 s
-> 0.63 s; I = 15, 23.5 s -> 1.22 s (8 special-q).

Three large primes (mfb 81/84, lambda 3), one thread: 222 s -> 19 s with
the GPU cofactorization alone (the cofactorization was 92% of it).

### Tried for the large primes, and dropped (Nov 2026)

- Bucket records: lsg_large writing every point (position, lattice) to a
  per-block region, and resieving by a scan of the records instead of a
  second walk. Writing the records made lsg_large 150 -> 277 us and the
  scan took 362 us against 256 for the walk: these kernels are latency
  bound with little work per launch (Nsight Compute: 6% of the issue
  slots used), not bound by the number of points.
- One launch for both sides and both lattice sets (4 times wider):
  resieve kernel time halved, las 3% slower.
- Reusing lsg_large's start states in the resieve (no second
  setup_walk): no change.

### CPU/GPU overlap within a subjob

Without it, a subjob's main thread waits on the GPU while its pool
threads are idle, and then the pool cofactors while the GPU is idle
(each subjob's stream was busy 29% of the time, its threads about 35%).
Now the cofactoring tasks of a special-q sieved on the GPU are not
waited for: the subjob sieves the next special-q meanwhile, in a second
`nfs_work` (the tasks read theirs: configuration, lognorms, per-thread
scratch; they keep their own copy of Q), and a `nfs_work` is reused only
once its tasks are done. Relations are the same (sorted; the order in
the output changes). Off for the descent (each special-q's result is
needed before the next), batch cofactoring, `-sync` and `-exit-early`;
`CADO_LAS_GPU_OVERLAP=0` turns it off.

30000-q c120 range, 4-5 runs each, interleaved:

| Layout | Without | With overlap |
| --- | ---: | ---: |
| Machine,8,4 | 3.11 s | 2.71 s |
| Machine,16,4 | 2.95 s | 2.60 s |
| Machine,16,2 | 2.98 s | **2.45 s** |
| Machine,32,1 / 20,2 | | 2.46 s |

Full c120 (`cado-nfs.py -t 32`): 429 s -> 401 s, sieving 4:07 -> 3:40.

### Slabs sized for the L2 cache; sleeping waits (Nov 2026)

With the overlap above and 16 subjobs, the GPU is the limit: each
special-q's work spent ~11.7 ms on its stream for ~3 ms of kernel time,
queued behind the other subjobs'. A slab was 2^25 positions, so a
subjob's arrays (norms, 16-bit sums and S of both sides, 16 bytes a
position) were 64 MB at I=12 and 512 MB at I=14, against a 64 MB L2
cache shared by all subjobs. Slabs are now 2^22 positions (64 MB per
subjob at most); the walk states carry from one slab to the next as
before. Machine,16,2, relations identical, GPU sieve check 0 mismatches
at I=12, 14, 15 and 16:

| I | 2^25 | 2^23 | 2^22 | 2^21 |
| --- | ---: | ---: | ---: | ---: |
| 12 (30000 q) | 2.42 s | 2.40 s | **2.32 s** | 2.46 s |
| 14 (8000 q) | 13.09 s | 6.63 s | **6.13 s** | 6.62 s |
| 15 (2000 q) | 10.61 s | 5.71 s | **5.41 s** | 6.07 s |

The waits on the GPU now sleep (an event with cudaEventBlockingSync)
instead of spinning in cudaStreamSynchronize, and two of them per
special-q are gone (the copies of the results are ordered on the stream
anyway). The spinning was 3/4 of las's CPU time; las now uses ~1150%
CPU instead of ~1700% for the same wall time. `CADO_LAS_GPU_SPIN=1`
spins.

Full c120 (`cado-nfs.py -t 32`): 401 s -> 385 s, sieving 3:40 -> 3:29.

### Measured limits, and two more designs dropped (Nov 2026)

GPU metrics (nsys, 16 subjobs, I=14): SMs active 94%, warp slots 79%
full, instruction issue 23%, DRAM ~51% of its bandwidth. The GPU is full
of warps waiting on memory. lsg_large fills the memory request queue
(Nsight Compute: lg_throttle and long-scoreboard stalls). Each special-q
at I=14 makes ~59M large-prime hits per side; each costs a global atomic
and a step of the resieve walk. Alone, lsg_large handles ~39G hits/s.

- Norms per 2^26 positions (both sides, one launch) instead of per slab:
  relations identical; I=12 2% faster, I=14/15 6% slower. A per-row
  FP32 compute_y changed nothing, and without the stores the kernel
  takes 121 instead of 172 us: its cost is the sequential row algorithm
  (kept so that the bytes are the CPU's).
- Bucket primes below 2^MID sieved in the shared-memory tiles (one
  modular reduction per prime and row) and resieved along the rows:
  GPU sieve check 0 mismatches and relations identical, but slower at
  every bound, because the work is primes x rows instead of hits (I=14,
  one subjob, GPU time per run: base 0.82 s; MID=15 1.03 s, 16 1.14 s,
  17 1.36 s, 18 1.79 s). The FK walk visits only the hits and is the
  cheaper way.

### The survivors' cofactor checks on the GPU, with CGBN (Nov 2026)

Designed for the production GPUs (RTX PRO 6000 at least, B200): with a
GPU 2.3x or more faster than the RTX PRO 4500, las is CPU-bound, and the
CPU's main work was GMP code on every GPU survivor, 97% of which it then
rejected. That work is now done on the GPU (las-sieve-gpu-cofilter.cu):

- for each survivor and side, the cofactor of cofactoring_sync(): the
  norm |F(i,j)| (lognorm_base::norm, with the fij coefficients) in CGBN
  (256 or 512 bits, chosen from the coefficient sizes), all its 2s, the
  primes of its hits (resieved and bucket primes: the hit lists sorted by
  (position, side, prime) with CUB), the trial division primes (in groups
  whose product is below 2^32: one remainder per group) and, on the
  special-q side of a composite q, its prime factors, each removed fully;
- check_leftover_norm() on it: the mfb, lpb and B^k-gap tests (mpz_get_d
  as truncation), and the base-2 strong probable prime test of
  modredc*_sprp2 (with the one-word variant's shorter search when
  n = +-1 mod 8); above 126 bits, where las uses mpz_probab_prime_p, the
  survivor is left to the CPU, as is a zero norm.

Survivors rejected on a side are dropped before they go back; the CPU
redoes everything for the others. The estimate filter of strategy files
(filter_survivors_by_region) is also applied on the GPU (one 8 KB bit
table of (S0, S1)).

Checks, filter on against off: the survivors entering cofactoring are
the same number (I=12: 323,288; I=14: 387,801; I=15; composite
special-q: 23,432; forced 512-bit kernel: 62,584), relations identical;
175/175 las, sieve, F9, descent and cado-nfs.py tests.

On the RTX PRO 4500 (GPU-bound) it costs GPU time: the kernel takes
1.5 ms per special-q at I=14 alone. 30000-q c120 range, Machine,16,2:

| | CPU off | GPU filter |
| --- | ---: | ---: |
| I=12 wall / CPU | 2.33 s / 28.2 s | 2.76 s / 18.0 s |
| I=14 wall / CPU | 6.07 s / 30.2 s | 6.62 s / 18.6 s |

Full c120: 385 s -> 429 s wall here, total CPU 3739 s -> 2797 s.
CADO_LAS_GPU_COFILTER=0 turns it off (the previous behaviour, faster on
a GPU-bound card), CADO_LAS_GPU_FILTER=0 the estimate filter,
CADO_LAS_GPU_COFILTER_BITS=512 forces the wider kernel (testing).

### Slab size from the GPU's L2 (Nov 2026)

The slab size (2^22 positions, measured best on the RTX PRO 4500's 64 MB
L2, see above) now follows the GPU: one more power of 2 for each doubling
of the L2, rounded, between 2^17 and 2^26. The RTX PRO 6000 (128 MB) and
the B200 (126 MB) get 2^23. **That default is an estimate for those
GPUs, not a measurement**; `CADO_LAS_GPU_SLAB_LOG=<k>` sets 2^k, to tune
it there (relations do not depend on it: identical at 2^21, 2^22, 2^23).
On the RTX PRO 4500 nothing changes (I=14, 4000 q: 3.47 s, previous
build 3.42 s; 2^21 3.62 s, 2^23 3.59 s).

### c140, and the algebraic norms by segment (Nov 2026)

A c140 (two 70-digit primes, cado-nfs.py -t 32, RTX PRO 4500): 5725 s,
of which sieving 4674 s (81.6%; c120: 62.7%), polynomial selection 529 s,
filtering 239 s, linear algebra 223 s, sqrt 43 s. Sieving grows 17.7x
from the c120, the other stages 5-9x. Its las is GPU-bound: 133% CPU
(19.8 CPU-s in 14.9 s per workunit), 71 ms of GPU stream time per
special-q; the cofactor filter rejects 97.3% of the survivors (so the CPU
has little to do). Kernel time at I=13: norms 32%, lsg_large 23%,
lsg_resieve_large 20%, small tiles 13%, cofactor filter 6%.

- The "rejected by the GPU cofactor filter" count of the report was 0
  since the GPU drops the rejected survivors itself (cf21ab9ba); it now
  comes from the GPU (lsg_out.nrejected).
- The algebraic side's norms (degree > 1) now run a thread per (segment
  of the G approximation, row), lsg_norms_alg: fill_rat_row does each
  segment from scratch, so the bytes are the same (GPU sieve check 0
  mismatches at I=12, 13, 14; c140 relations identical). That launch
  went 551 -> 292 us (the rational one: 276 us), all norms 3321 -> 2317
  ms, but the GPU stream time only 36.33 -> 35.95 s and the wall time
  2.75 -> 2.73 s: the norms kernel has few threads, and the other
  subjobs' kernels already filled the GPU while it ran.
  CADO_LAS_GPU_NORMS_ROW=1 uses the row kernel.

### Slab size from the factor base too (Nov 2026)

Each slab reads and writes every lattice's walk state, so the slab that
balances that traffic against the L2 grows with the number of
bucket-sieved entries. c140 parameters (I=13, 1.63 million entries on the
two sides): 2^21 10.43 s, 2^22 7.62 s, **2^23 6.75 s**, 2^24 8.08 s, 2^25
11.38 s (25000 q, Machine,16,2, relations identical); c120 (426,000
entries): 2^22 best. The default adds half a power of 2 per doubling of
the entries over 426,000 (rounded) to the L2-based value: c120 2^22,
c140 2^23. `CADO_LAS_GPU_SLAB_LOG` still sets it outright.

### The walk state split: positions and steps (Nov 2026)

lsg_large and lsg_resieve_large read and wrote each lattice's whole
32-byte walk state for every slab (with the lattice: about 136 bytes per
lattice and slab over the two passes), although only the position
changes, and a lattice often has no point in a slab (c140: 1.6 million
lattices; the largest primes hit a 2^23-position slab about once). The
steps (24 bytes) are now written once per special-q, the positions in
two 8-byte arrays (this slab's, the next one's, swapped after each
slab): a lattice with no point in the slab costs reading its position
(sieving) and copying it (resieving), 24 bytes. The resieving pass
writes the next slab's positions (from this slab's, so that a redo after
an overflow starts from the same place); without it (check mode)
lsg_large does. GPU sieve check 0 mismatches at I=12..15; relations
identical. Machine,16,2: c140 (25000 q) 6.76 -> 5.84 s (-13.7%), c120
I=12 (30000 q) 2.75 -> 2.65 s. The slab default (2^23 at c140, 2^22 at
c120) is still the best or within 2%.

### Resieving a slab and sieving the next in one pass (Nov 2026)

At c140 a lattice has about three points a slab, and lsg_resieve_large
(210 us a call) cost nearly what lsg_large did (249 us): both were mostly
the work per lattice. lsg_resieve_sieve resieves slab s and goes on to
sieve slab s+1 into its cleared sums, so that per-lattice work is done
once a slab; it writes the position at the start of slab s+1, which the
next pass resieves from, and leaves its input alone, so an overflow redo
(the sums cleared again) is exact. The first slab is still sieved by
lsg_large, the last resieved by lsg_resieve_large; the check mode (no
resieving) is unchanged. Relations identical. Machine,16,2: c140 5.71 ->
5.63 s, c120 I=12 2.63 -> 2.59 s, I=14 (32 slabs) 6.04 -> 5.59 s.
CADO_LAS_GPU_FUSE=0 keeps the separate passes.

### The cofactor filter's prime test in 64-bit arithmetic (Nov 2026)

The base-2 strong probable prime test (CGBN modular_power at 256 bits)
was 80% of lsg_cofilter_kernel at c140 (752 us a call, 154 without it):
a few survivors reaching it set the kernel's length, and the cofactors
there have at most mfb bits (58 at c140). Up to 64 bits it now runs in
64-bit Montgomery arithmetic (sprp2_u64, the same test as
modredcul_sprp2, with its shorter search when n = +-1 mod 8); from 65 to
126 bits the CGBN version stays. Checked against a Python version of
mod_ul_common.c's mod_sprp2 on 302,019 values (all odd n < 200,002, the
small base-2 strong pseudoprimes and 3825123056546413051, n near 2^63
and 2^64, 200,000 random 64-bit values): 0 differences; survivors
entering cofactoring identical with the filter on and off (c140 65,312,
c120 108,151), relations identical. The kernel: 752 -> 155 us; las
(Machine,16,2): c140 5.54 -> 5.45 s, c120 2.62 -> 2.37 s. Removing a
prime now uses the remainder that cgbn_div_ui32 returns (one call a
factor and one more, instead of remainder, division, remainder).

### Survivor search and small-prime resieving: fewer threads (Nov 2026)

Weighted by threads launched times time, lsg_survivors (a thread per
position, two bytes read, for about a thousand survivors a slab) and
lsg_resieve_small (a warp per survivor slot of the list's capacity, since
the count is only on the device) were the top two at c140 (41%, 21%).
lsg_survivors now takes 16 positions a thread (16-byte loads, compared 4
bytes at a time with __vcmpleu4), lsg_resieve_small runs a fixed grid
(8 blocks an SM) whose warps go over the survivors, with a 32-bit
remainder when r j + I/2 fits. Relations and survivors entering
cofactoring identical. The weighting overstated them (most of those
threads ended at once): c120 2.35 -> 2.28 s, c140 5.46 -> 5.44 s.

### Slab size at c160: a quarter of a power of 2 per doubling (Nov 2026)

Profile of a c160 workunit (I=14, lim 38M/50M, Machine,16,2, nsys and
Nsight Compute): lsg_resieve_sieve 43% of the kernel time, the norms 33%,
the small tiles and small resieving 14%; the walk kernel DRAM-bound (43%
of the bandwidth, 7% of the SMs). The slab size rule (2^22, plus half a
power of 2 per doubling of the bucket-sieved entries over 426,000) was
fitted before the fused resieving pass and the split walk state, which
made the per-slab work per lattice cheap; it gave 2^24 at c160. Measured
again, with the current kernels (relations identical in every run):

| | entries | 2^21 | 2^22 | 2^23 | 2^24 | old default | new default |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c120, I=12, 30000 q | 426,000 | **2.16 s** | 2.30 | 2.51 | 2.54 | 2^22 | 2^21 |
| c140, I=13, 25000 q | 1.63 M | **4.63 s** | **4.64** | 5.45 | 7.5 | 2^23 | 2^21 |
| c160, I=14, 12000 q | ~5.3 M | 13.57 s | **10.92** | 11.46 | 17.15 | 2^24 | 2^22 |

The default is now 2^21 plus a quarter of a power of 2 per doubling
(and still one more per doubling of the L2 over 64 MB): c120 -6%, c140
-15%, c160 -36% wall. A 30000-q c160 range: 42.04 s -> 26.38 s,
222,968 relations, identical. The c160 run of the scaling measurements
(sieving 15 h 48 min) used 2^24. 160/160 las, sieve and F9 tests.

For much larger factor bases (RSA-1024: lim around 2^31 or more) this
rule is an extrapolation from three points; `CADO_LAS_GPU_SLAB_LOG`
sets the size to tune it there.

Tried at c160 and dropped (12000 q, Machine,16,2, 2^22 slabs, 10.9 s):
- The norms are not on the critical path: computed for the first slab
  only and reused for the others, the run took 11.0 s. They are 43% of
  the summed kernel time, but run on a few SMs next to the other
  subjobs' kernels.
- Walk positions updated in place, only for the lattices with a point in
  the slab (instead of copying all ~5.3 million positions per slab):
  10.5 s without the copy needed for an exact overflow redo, 13 s with
  it (the old value written, scattered, before each change). The copy
  is not the cost the slab size measurements suggested.
- Subjob layouts with 2^22 slabs: Machine,8,4 10.55 s, 12,2 10.72 s,
  16,2 10.9 s, 20,1 10.97 s, 24,1 11.08 s, 32,1 11.03 s: within 4%.

### The walk state: 4-byte positions in place, 16-byte steps (Nov 2026)

At c160 the GPU is bound by DRAM traffic, not by any one kernel: kernels
run 98% of the wall time (2 to 8 at once), and a special-q moved about
10 GB. The largest streaming part was the walk state of the ~5.3
million bucket-sieved lattices, read (and copied forward) in each of the
32 slabs. Three changes, relations identical:

- Positions in 32 bits (the area is at most 2^31; past it, saturated):
  c160 12000 q, Machine,16,2, 10.9 -> 9.66 s.
- Positions updated in place, written only when they move (instead of
  copied to a second array every slab): 9.66 -> 9.5 s. A slab can then
  not be redone from its start, so a survivor or hit list overflow now
  restarts the special-q with room for the whole of it (extrapolated
  from the slab reached; kept for the next special-q). Tested with
  16-entry initial lists: dozens of restarts, relations identical.
- The steps as the reduced basis (mi0, j0, j1, i1 and logp: 16 bytes,
  one aligned load) instead of the 64-bit increments (24 bytes, across
  two 32-byte sectors); load_walk derives the increments as setup_walk
  did: 9.5 -> 8.85 s.

c160 -19%, c140 (25000 q) 4.63 -> 4.06 s (-12%), c120 (30000 q) 2.13 ->
2.15 s (unchanged). GPU sieve check 0 mismatches at I=12..15 (c120
polynomial) and on the c160; 160/160 las, sieve and F9 tests. The slab
default (2^22 at c160) is still the best (2^21 9.81 s, 2^23 9.80 s).
`CADO_LAS_GPU_SIEVE_CHECK=1` printed its summary only with
`CADO_LAS_GPU_SIEVE=0`; it now prints it in any case.

Tried and dropped:
- Per-slab lists for the lattices of q >= the slab size (an entry
  (lattice, position) in the list of the slab of its next point, so
  that a slab only touches the lattices with a point in it): relations
  identical, but 10.9 -> 12.3 s at 2^22 slabs, slower at every
  threshold and slab size; the appends cost more than the visits saved.
  Without the sums' atomics (a timing experiment) the walks alone took
  8.55 s: the atomics are at most a fifth of the time.
- Software pipelining of lsg_resieve_sieve (the next lattices' position
  and steps loaded one and two iterations ahead): Nsight Compute had
  shown its warps waiting on loads 71% of the time, alone; with 16
  subjobs other warps hide that, and the time did not change (10.92 s).

### The small sieve's powers of 2 without atomics (Nov 2026)

At c160 the small sieve entries of q <= 256 (a warp per entry and row in
lsg_small_tiles) cost 1.44 s of the 8.8 s benchmark (skipped, as a
timing experiment), and those of q a power of 2 0.77 s of it, although
few: side 0 has 2, 4, ..., 256, side 1 about 35 (several roots each)
and 7 projective entries of q = 1, which hit every position of their
rows. Their hits fall in few shared memory banks (all in one for q >=
64). They are now summed instead: a thread's positions in a row
(threadIdx.x + 512 m) all have the same residue mod 256 when the rows
have 256 positions or more, so each thread adds, once per row, the logp
of the entries with i == r j + I/2 (mod q) (j / g on the rows j == 0 mod
g of the projective ones) to its sums; only the sum mod 256 is used, as
before. The host passes those entries in a second list. The kernel is
held to 40 registers (`__launch_bounds__(512, 3)`): with the new code it
took 48, two blocks per SM instead of three, which cancelled the gain.

c160 (12000 q, Machine,16,2) 8.9 -> 8.43 s, c140 4.07 -> 3.94 s, c120
unchanged; relations identical; GPU sieve check 0 mismatches at I=10..15
and on the c160; 160/160 las, sieve and F9 tests.
`CADO_LAS_GPU_PATTERN=0` sieves them with atomics as before.

### Bucket sieving of the largest primes (Nov 2026)

The walk kernels visit every bucket-sieved lattice in every slab. For the
RSA-1024 range (I=16, lim 2^30 or more) that is the dominating cost: per
special-q, ~54 million lattices a side times 256 slabs, most of them with
no point in the slab. Measured with the c160 polynomial at I=16 (lpb 34,
mfb 68, special-q near 3e8, 57 special-q after start-up, GPU
Machine,4,8 against the CPU siever with 32 threads, same relations):

| lim | GPU (dense walk) | CPU | GPU lead |
| --- | ---: | ---: | ---: |
| 2^26 | 0.207 s/q | 1.12 s/q | 5.4x |
| 2^28 | 0.279 s/q | 1.36 s/q | 4.9x |
| 2^30 | 0.50 s/q | 1.88 s/q | 3.6x |

The lattices of q >= 2^(slab log) are now bucket sieved, as the CPU
does: lsg_bucket_fill walks each once per superslab (a power of 2 of
slabs, the whole region when it fits) and appends each point that does
not have both coordinates even to the bucket of its 2^14-position tile
(position << 8 | logp, and the lattice in a second array);
lsg_small_tiles adds its tile's bucket in shared memory, so those points
never touch the global sums; lsg_bucket_resieve scans a slab's buckets
for the survivors (the lattice gives the prime, slice and hint, as
lsg_resieve_large's walk did). Buckets that overflow restart the
special-q with larger ones (their size is estimated from the factor
base, the sum of 1/q of the bucket-sieved entries, times 1.4), planned
anew with superslabs small enough that the larger buckets keep to the
budget; a side without the free GPU memory for them is walked as
before. The superslab
is the largest that fits the subjob's budget (40% of the GPU's memory
divided among the subjobs, 25% from sieve regions of 2^29 positions,
I=15; CADO_LAS_GPU_BUCKET_MB). The 25%: at I=15 the subjobs' other
buffers are larger, and the c180 (Machine,8,4, 32 GB) peaked at 30.4 GB
with 40%; in the full run 13 workunits out of about 330 ran out of GPU
memory (cudaMalloc in the sieve or the GPU cofactorization) and aborted.
With 25%: 24.6 GB, 10000 q in 54.9 s instead of 52.6 s, the same
relations. The c160 (I=14) peaks at 14.4 GB and keeps 40%; I=16
(Machine,4,8, lim 2^28 and 2^30) 16.4 -> 16.6 s and 34.3 -> 30.0 s.

The 25% was not the cause, though. An overflow grew the buckets to
whatever memory was free, for the rest of the process, outside the
budget: over a c180 workunit (25000 q) some subjobs' buckets doubled
(bkcap 20544 -> 41024), and the 8 subjobs took the GPU's 32 GB (31.0 GB
peak), so that the cofactor filter's sort buffers failed (13 + 2
failed runs in the full run, 5 q-ranges lost). With the re-plan the
buckets stay at the budget (0.99-1.11 GB a subjob for 1003 MB): the same
workunit peaks at 14.9 GB, the same relations, 127.3 -> 126.2 s, and the
range that had failed twice runs. The filter's scratch (sort keys,
CUB's storage, kept hits) now comes from the device's stream-ordered pool
for the call, shared by the subjobs, where each had kept buffers the size
of its largest special-q; and a cudaMalloc that finds no memory (siever,
GPU cofactorization) waits for it, up to CADO_GPU_OOM_WAIT seconds
(default 300), before aborting. CADO_LAS_GPU_MEMSTATS=1 prints each
subjob's memory at exit.

For the split, the GPU's copy of a large table (2^21 entries or more) is
grouped by the bit length of q (a stable counting sort): the factor
base's order has a few sorted runs, and a small q late in side 1's table
had kept 96% of that side out of the buckets. A full sort by q made the
c160 slower (the dense walk: 8.35 -> 9.1 s, though its kernels were
faster) and took 0.45 s a table under get_table's lock; the grouping
takes ~14 ms and is skipped for the smaller tables (c120, c140).

Measured (relations identical; GPU sieve check 0 mismatches at I=10..15
with buckets forced on, on the c160, and at I=16 lim 2^28; 160/160 las,
sieve and F9 tests by default and with CADO_LAS_GPU_BUCKETS=1):

| | dense walk | buckets |
| --- | ---: | ---: |
| c160, 12000 q, Machine,16,2 | 8.35 s | 8.1 s |
| I=16, lim 2^28, per special-q | 0.279 s | 0.239 s |
| I=16, lim 2^30, per special-q | 0.50 s | 0.45 s (0.42 with superslabs of 16 slabs) |
| c140, 25000 q (off by default) | 3.96 s | 4.22 s |

They are on from 32 slabs a special-q (c160 and up; CADO_LAS_GPU_BUCKETS
0/1 forces), with CADO_LAS_GPU_BUCKET_SHIFT and _SUPER_SHIFT for tuning.
At lim 2^30 the buckets of a whole region (~1.4 GB a side) do not fit 4
subjobs on this 32 GB GPU, and the gain is limited by the superslab
size: the RTX PRO 6000 (96 GB) and the B200 (180 GB) hold larger ones.
The medium primes (2^14 to the slab size), most of the points, are still
walked per slab with global atomics.

### The medium primes in buckets: measured, not the default (Nov 2026)

The primes from 2^14 to the slab size make most of the points and are
still walked per slab with global atomics into the sums. Putting them in
the buckets too (CADO_LAS_GPU_BUCKET_SHIFT=-8 or lower):

- with lsg_bucket_fill as it was (a global atomic per point, whose
  result gives the address, and two scattered writes) the fill alone
  took 9.2 s of kernel time at c160 (the dense walk, resieving included,
  ~10 s): c160 8.1 -> 9.6 s;
- lsg_bucket_fill now stages the points of the lattices of q below its
  window (32 tiles, 2^19 positions) per tile in shared memory and sends
  each tile's points with one atomic and contiguous writes; the larger q
  (few points a window: a block would visit nearly every window for a
  few points; 22 s at c160 when all went through it) keep the direct
  fill (lsg_bucket_fill_direct). c160 9.4 s, still slower than the
  atomics: writing and reading a 4-byte update (plus the lattice for the
  resieving) costs about what an L2 atomic does on this GPU.
- I=16 (Machine,4,8, 57 special-q): lim 2^28 17.6 -> 19.7 s, lim 2^30
  33.9 -> 32.2 s. On the 32 GB GPU the larger buckets force smaller
  superslabs (the large primes are then walked more often); the RTX PRO
  6000 and the B200 should be measured again.

Default unchanged (the slab size as the threshold). Relations identical
with all the primes in buckets (c160, I=16 lim 2^30), GPU sieve check 0
mismatches at I=11..15, 160/160 las, sieve and F9 tests with
CADO_LAS_GPU_BUCKETS=1 CADO_LAS_GPU_BUCKET_SHIFT=-12.

Also tried: the fused walk's next-slab sieving in windows of 2^17..2^20
positions, the block's lattices going through each window together, so
that the atomics of the running blocks fall in a part of the sums the L2
holds: no gain (c160 8.69 s without windows; 9.09, 9.79, 8.84 and 11.18 s
with windows of 2^19, 2^18, 2^20 and 2^17 positions).

### The small sieve's end: 4 positions a thread, and 3 and 5 summed (Nov 2026)

lsg_small_tiles' last pass (the tile's sums plus the slab's, minus the
norms) now takes 4 consecutive positions per thread: the 16-bit sums are
read 2 words at a time, added with __vadd2 and their low bytes packed
(the value is modulo 256, as before), the powers of 2 (pattern_word) and
the odd entries below added bytewise (__vadd4), and S = norm - sum
clamped at 0 is one __vsubus4 on 4 bytes read and written as a word.

The odd entries of q < 16 (3, 5, 7, 9, 11, 13) took 0.64 s of kernel
time at c160 (13% of lsg_small_tiles: skipping them, a wrong result,
gave 8.12 -> 7.75 s). They can be summed per thread too, per group of 4
positions: the offset of the first hit in the group, (r j + I/2 - i) mod
q, by a multiplication by 2^32/q rounded up (exact for the values below
2^24), then moved by 2048 mod q from one group of the row to the next.
That is cheaper than the atomics for q = 3 and 5 only (small tiles
kernel time at c160, 12000 q: 4.10 s with none, 3.83 s with q < 6, 3.88,
3.94 and 4.04 s with q < 8, 10, 16), and only when a tile is one row (I
>= 2^14): with several rows a tile, a row's start costs more than the
atomics it saves (+8% at c120, +4% at c140). The sums are bytewise
(__vadd4): (0,0) has every entry, and plain additions carried into
(1,0) (the GPU sieve check found it with all odd q < 256).

c160 (12000 q, Machine,16,2) 8.16 -> 7.72 s, c140 3.95 -> 3.74 s, c120
2.16 -> 2.08 s; I=16 lim 2^28 (57 special-q) 16.7 -> 16.0 s, lim 2^30
within its noise (31.8..37.9 s for both). Relations identical; GPU sieve
check, by default and with CADO_LAS_GPU_PATTERN_ODD=256, 0 mismatches at
I=10..13 and 1 at I=14 and I=15 on 400 special-q of the c140 (a position
with CPU 0 and GPU 25x, the same with the 0088 and older binaries, and
no relation there: GPU and CPU relations identical on that range);
160/160 las, sieve and F9 tests, also with CADO_LAS_GPU_PATTERN_ODD=256.
CADO_LAS_GPU_PATTERN_ODD=n sums the odd q < n (at most 256) for every
I; 0 turns it off.

### Subjobs of more threads for larger sieve regions (Nov 2026)

The layout was Machine,J,2 at every size. Measured with the current
code (32 threads, one GPU, the same q-ranges as above; I=15: the c160
with -I 15, 4000 q; I=16: lim 2^28, 57 special-q):

| | Machine,16,2 | Machine,8,4 | Machine,4,8 |
| --- | ---: | ---: | ---: |
| c120, I=12 | **2.12 s** | 2.33 s | 3.2 s |
| c140, I=13 | **3.75 s** | 4.19 s | 5.63 s |
| c160, I=14 | 7.72 s | **7.40 s** | 8.53 s |
| I=15 | 9.94 s | **9.32 s** | 10.86 s |
| I=16 | 20.7 s | 17.0 s | **16.6 s** (2,16: 18.9 s) |

A special-q takes longer on the GPU as I grows, so fewer of them in
flight keep it busy, and each subjob's cofactorization gets more threads.
cado-nfs.py (toplevel.py) and las -t gpu-auto (las-parallel.cpp) now
take 2 threads a subjob up to I=13, 4 at I=14 and 15, 8 from I=16 (at
most the threads per GPU): c160 Machine,8,4, c180 and c200 (I=15)
Machine,8,4. Same relations as with Machine,16,2 (c120, c140, c160).

## Batch cofactorization on the GPU (Nov 2026)

`las -batch` and `finishbatch` find the smooth cofactors with Bernstein's
product and remainder trees (`sieve/ecm/batch.cpp`) instead of P-1/P+1/ECM.
Their time was large integer products and, above all, the reduction of the
product P of all primes below the batch large prime bound (1.5 Gbit at
2^30, 12 Gbit at 2^33) modulo the root of the product tree, then a BPSW
test per remaining cofactor. On the GPU now:

- the products (trees, product of primes) go through `cado_mpz_mul` to the
  square root's NTT multiplication (`sqrt/sqrt_gpu_mul.cu`, mpz front end
  `sqrt/sqrt_gpu_mpz.cpp`), whose carries are now also on the GPU;
- the root reduction (`batch-gpu.cu`, `batch_gpu_mod`): P stays in GPU
  memory for the whole run and is cut in chunks of the root's size; G
  groups of consecutive chunks run the Barrett loop (r = (r B + c) mod T,
  the product by B a concatenation) side by side, batched at every step,
  then the G results are combined pairwise ((hi W + lo) mod T, W = B^q
  squared at each level). Shifts, batched products, segmented additions
  and subtractions (carry scans that restart at each value), conditional
  subtractions: nothing returns to the host. G defaults to C/64 (C
  chunks; measured best with the GPU shared: about 64 steps per group),
  `CADO_BATCH_GPU_GROUPS` sets it (1: one sequential loop; C: a full
  tree). The root goes to the GPU from 64 limbs (`CADO_BATCH_GPU_ROOT_MIN`):
  even small roots against a large P win there. The root's reciprocal
  (Newton, once per call) uses GPU products from the host;
- the product and remainder trees (`batch_gpu_smooth`): leaves of two
  limbs (cofactors below 2^128) padded to a power of two with 1, each level
  of the tree in GPU memory with a fixed width (a node of level i holds a
  product of 2^i leaves), every level's products in one batched NTT
  multiplication (`sgm_mul_batch_dev`, `sqrt_gpu_mul_dev.h`); the scaled
  remainder tree goes down the same way (batched products, then a kernel
  that truncates and shifts each node by its own bit lengths);
- the leaves: P mod R from the scaled values, the gcd loop that divides R
  by its P-smooth part, and the decision per leaf (c = 1, c <= L, or
  BB <= c <= M and composite, with the same BPSW test as GMP's
  `mpz_probab_prime_p(c, 1)`: strong base-2 Miller-Rabin, strong Lucas
  with Selfridge's D, squares excluded). Only the decisions come back.

In las, the GPU this las claimed; in finishbatch, every visible GPU. On the
host: packing the cofactors, the root's reciprocal (Newton, once per call,
GPU products) around the reduction of P. Cofactors of more than 128 bits
(or no GPU memory) go back to the GMP path, whose products still use the
GPU and whose decisions use `batch_gpu_classify` when they fit.

- `CADO_BATCH_GPU=0`: GMP only. `CADO_BATCH_GPU_MIN=<limbs>`: smallest
  operands sent to the GPU (default 32768). `CADO_BATCH_GPU_CHECK=1`:
  every GPU product, the root reduction and every classification compared
  with GMP.
- Checks: `make batch_gpu_bench`; `batch_gpu_bench -B <lim> -L <lpb> -n <n>`
  on synthetic candidates prints the smooth count and a checksum: the same
  with `CADO_BATCH_GPU=0`, with `CADO_BATCH_GPU_MIN=64
  CADO_BATCH_GPU_CHECK=1` and by default (L = 24 to 30, several seeds).
  `batch_gpu_bench -bpsw 400000`: GPU BPSW against GMP on 400 042 numbers
  (known strong and Lucas pseudoprimes, Carmichael numbers, squares,
  products of two primes, primes, random, up to 2^128): 0 wrong. The 55
  sqrt/batch/mpz_poly/las ctest tests pass; the sqrt and batch ones also
  with every product forced to the GPU and checked.

Measured on the dev box while the c180 used the same GPU (so approximate;
small GPU calls wait ~2 ms for the other process), L = 2^30, B = 2^24,
8 threads, whole smoothness test of one side:

| candidates | GMP | GPU | of which: product tree, root, rest |
| ---: | ---: | ---: | --- |
| 20 000 | 6.20 s | 0.74 s | 0.08, 0.58, 0.07 s |
| 200 000 | 11.37 s | 1.05 s | 0.23, 0.69, 0.12 s |
| 1 000 000 | 18.77 s | 3.73 s | 0.62, 1.91, 1.11 s |

Root reduction alone, groups G (same conditions; P 1.55 Gbit):

| candidates (chunks C) | GMP | G = 1 | G = 4 | G = 16 | G = 64 | G = C (tree) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 000 (5 800) | 4.77 s | 2.24 s | 0.81 s | 0.51 s | 0.44 s | 3.10 s |
| 20 000 (875) | 6.13 s | 0.58 s | 0.39 s | 0.35 s | 0.94 s | 2.11 s |
| 200 000 (88) | 10.25 s | 0.72 s | 1.88 s | 2.23 s | 3.05 s | 4.28 s |

In las (c140 parameters, CPU siever, 4000 special-q, 32 471 survivors,
`-batch`, lpb 30, products of 1.55 and 0.98 Gbit): batch smoothness test
side 1 3.42 s -> 0.40 s, side 0 5.55 s -> 0.37 s (it was below the product
threshold, so on GMP); the 20 894 relations are identical. `factor()`
(0.26 s wall, 2.4 s CPU on 16 threads) is next.

`factor()` on the GPU (on by default; `CADO_BATCH_GPU_FACTOR=0` keeps the
CPU): per candidate and side, the norm |F(a, b)| in fixed-width two's
complement (Horner), its exact division by the cofactor and the
special-q's primes (Hensel, limb by limb), the trial division by the small
primes (a block per item, Barrett per prime), then the cofactors left:
below B^2 a prime, else the facul chain of the same methods as
`factor_simple_minded` on the GPU cofactorization engine (below 2^126).
Candidates that end smooth on every side get their relation (assembled in
parallel); all others go to `factor_one` on the CPU, so the messages are
the CPU's. c140 run above: 20 851 of 20 896 candidates on the GPU, the same
20 894 relations, every GPU relation equal to the CPU's
(`CADO_BATCH_GPU_CHECK=1`); `factor()` CPU time 2.41 s -> 0.4 s.

## The GPU cofactorization engine follows the CPU exactly (Nov 2026)

A targeted test (every method of the 30-curve default strategy run alone,
CPU against GPU, on random semiprimes p q) found the GPU engine
(`facul-gpu-kernels.cu`) splitting differently from the CPU in rare
degenerate cases: 1548 differences in 465 704 CPU splits (primes of 8 to
40 bits). Three causes, all fixed:

- ECM on the twisted Edwards curves (MONTYTWED12): the GPU ran stage 1
  with a Montgomery PRAC chain for the same multiplier, the CPU runs the
  plan's MISHMASH bytecode (Edwards double-base chains, precomputations,
  PRAC blocks). The GPU now interprets the MISHMASH code (`mishmash`,
  `mm_dbchain`, `mm_precomp`, `mm_prac`; the formulas of
  `ec_arith_Edwards.hpp` in the same order) from the extended Edwards
  starting point.
- The curves and starting points: the GPU used rational formulas of its
  own, the CPU's parameterizations compute their own projective
  representatives mod n and invert along the way (MONTY12 adds affine
  points). The host now runs the CPU's own parameterization code over Q
  (`facul-gpu-zlayer.hpp`, a rational "layer" for `ec_parameterization.hpp`
  and `ECWeierstrass`), and records K, the product of the numerators of
  everything it inverts or tests: for n coprime to K the CPU's values mod
  n are these rationals mod n; an n sharing a prime with K (at most 4.8
  kbit per method) goes back to the CPU.
- ECM stage 2: `ecm_stage2` brings every point to a common Z
  (`common_z`, all the points at once) and then multiplies the pair terms.
  The GPU computes r = X_1P * (product of all the Z) * prod (X_v Z_u -
  X_u Z_v) instead: prime by prime it is 0 modulo the same primes as the
  CPU's at every backtracking check, and the CPU's r times a unit modulo
  each p^k || n (a job where a prime of a Z divides n twice goes back to
  the CPU). That needs the CPU's points, not only the same multiples: a
  Montgomery dadd whose difference is the 2-torsion point (0 :: Z) or the
  point at infinity mod p gives a wrong point mod p. `ecm_stage2` gets
  v*wP by doubling (v/2)*wP when v is even and v/2 >= vmin, and by a dadd
  with difference (v-2)*wP (odd) otherwise; the GPU used a dadd for every
  v, so where 16*wP was the 2-torsion point mod p its 18*wP was a spurious
  point at infinity mod p (the cause of the 6 differences in 869 256
  splits of a first try). The GPU now follows the CPU's chain: instead of
  storing up to 457 points per thread as the CPU does, (v/2)*wP comes from
  a second generator one level down, which takes its own halves from the
  next level (`giant_gen`: about log2(vmax/vmin) levels of two points
  each, FGPU_GDEPTH = 16, deeper goes back to the CPU).

After: 0 differences in 465 704 splits (primes of 8 to 40 bits) and in
869 256 (15 to 40 bits); `facul_gpu_test` on las cofactor dumps (c140:
14 999 jobs; small bounds: 813 652): 0 differences, none left to the CPU
(about 2% before the giant chain was the CPU's); c140 `las -batch`: 20 851
of 20 896 candidates factored on the GPU (19 612 before), relations
identical; the d20 one-sided batch test, which had one relation
more with the GPU `factor()`, now gives the CPU's relations; 1023 of the
1024 tests pass (the other, a bwc test, passes when run alone).

Checks: the batched products in `sqrt_gpu_mul_test` (113 333 products of
11 shapes, strides, all-ones and leading-zero operands: 0 wrong);
`batch_gpu_bench` from 1 to 200 000 candidates, L = 24 to 30, two seeds:
the same smooth sets as GMP with every decision compared
(`CADO_BATCH_GPU_CHECK=1`); in las, the F9_batch (2 and 3 levels,
strategies) and d20 one-sided batch tests use the GPU trees on both sides
and pass, also with every decision compared.

Product of the primes below 2^30 (once, then read from the batch file):
48 s -> 19 s. With GMP, the root reduction costs about the same whatever
the number of candidates, which is why batches had to be large. Still to
measure, with the GPU free: whether batch mode beats the GPU
cofactorization in las at c160-c180 (and with three large primes).

## Siever kernel optimizations at c180 (Dec 2026)

Steady-state persistent `las` benchmark at c180r6 (`I = 14`, `lim0 = 167874892`,
`lim1 = 91296860`, two large primes, `-t Machine,8,4`, two 25,000 special-q
ranges after warm-up, RTX PRO 4500 Blackwell): `r2 / r3` wall time dropped from
`15.93 / 16.64 s` (`32.57 s`, `-O3 -g0 -DNDEBUG` baseline; `14.93 / 15.65 s` on
the earlier Dec 8 build) to **`11.63 / 12.28 s` (`23.91 s`, -26.6% / 1.36x)**,
with identical sorted relation hashes on all three ranges (`f542857d`,
`4cfea6f4`, `c414d72c`) and 0 mismatches across 4.24 billion coprime positions
under `CADO_LAS_GPU_SIEVE_CHECK=1` (`I = 13, 14, 15`):

- **Auto-bucketing for skewed q-lattices (`auto_buckets`)**: `(area >> slab_log) >= 32`
  silently disabled bucket sieving on the ~24% of `I = 14` special-q where
  `J < 8192`, forcing all 14.7M primes through `lsg_resieve_sieve` across every
  slab. Buckets now stay enabled whenever `nslabs >= 32 || (nslabs >= 8 && nbk_primes >= 2000000)`.
- **Zero local stack spills across all siever kernels (`STACK: 0`)**: unrolling
  the `Q.qfac[0..7]` check in `setup_walk` / `setup_lattice` eliminated the
  120-byte local stack frame caused by dynamic indexing of the 112-byte `lfg_qinfo`
  kernel parameter in `lsg_bucket_fill_direct`, `lsg_bucket_fill`, and `lsg_large`
  (saving ~1.7 GB of local-memory traffic per special-q and -4.2% wall time alone).
  `inv_mod` and `xgcd_u32` use 32-bit unsigned arithmetic, and `lsg_bucket_fill_direct`
  skips dead `cst`/`X` writes on the final superslab.
- **`lsg_bucket_resieve`**: rewritten to one block per tile reading only its 8-word
  (32 B) summary slice, skipping empty tiles immediately, and scanning only
  `bkcnt[tile]` entries with `uint4` loads (no `u / bkcap` divisions; 2.13x faster).
- **`lsg_small_tiles`**: host strips pattern-summed entries and precomputes 32-bit
  Barrett reciprocals into 16-byte `lsg_tile_entry` structs, specializes
  `template<bool ONE_ROW>` for `logI == TILE_LOG`, and reads buckets via `uint4`
  loads (`bkcap` rounded to a multiple of 4).
- **`lsg_norms` / `lsg_norms_alg`**: warp-cooperative coalesced `uint4` fills with
  lane-0 FP64 row evaluation for the rational side (4.5x faster), and a stack-free
  1-thread-per-segment `direct_writer` for the algebraic side.
- **`lsg_resieve_small`**: compact 16-byte `lsg_rs_fast` table for odd affine
  primes using Granlund-Montgomery exact-divisibility `(uint32_t)(ad * inv) <= lim`
  with `uint4` `__ldg` loads (1.54x faster).
- **`lsg_resieve_sieve` / `lsg_resieve_large`**: dynamic shared memory sized to
  `nsummary` words (8 KB at `slab = 2^22` instead of 16 KB static) and `4 * nsm`
  blocks to reduce L2/SM contention across concurrent subjobs.
- **`CADO_LAS_GPU_PROF=1`**: lightweight per-phase CUDA-event profiler (disabled
  by default).
