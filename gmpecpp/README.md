# ECM before NFS, ECPP after it (gmp-ecpp)

`cado-nfs.py` can run two extra steps with the libraries of
[gmp-ecpp-cuda](https://github.com/steleman/gmp-ecpp-cuda):

1. **ECM on N before NFS**, on the GPUs (`ecm_gpu`, libgmpecmfft): every
   GPU of the node, and every node of an MPI job. The factors that ECM
   finds come out first; NFS then factors only what is left, with the
   parameters for *its* size, and does not run at all if what is left is
   prime.
2. **A proof that each factor is prime** (`ecpp_prove`, libgmpecpp): an
   ECPP certificate (Atkin-Morain), which `cado-nfs.py` checks itself
   (`verify_certificate` in `scripts/cadofactor/gmpecpp_stage.py`, Python
   integers only, no code in common with the prover). Without this,
   `cado-nfs.py` only knows its factors to be probable primes.

## What this does and does not change

It does **not** raise the size of the hardest numbers cado-nfs can
factor. For an RSA-type N (two primes of the same size) the cost is NFS's,
L_N[1/3, 1.923], and ECM's cost depends on the size of the factor it
finds (a 2048-bit N has 308-digit factors; ECM's record is a factor of
about 83 digits). gmpecmfft works mod any N (CGBN up to 16384 bits,
cuFFT above), so N's width is no limit; the factor's size is.

It does widen what `cado-nfs.py` can finish: a number of any size whose
factors are all small enough for ECM, or all but one, or all but a
composite part within NFS's reach (about 830 bits, RSA-250, for the
largest computations done; `parameters/factor` goes up to c320). Before,
`cado-nfs.py` ran NFS on all of N, and NFS's cost depends on N's size,
not on its factors'.

## Building

Built when the libraries are found, in `$GMPECPP_HOME/{include,lib64,lib}`
or `/usr/local`:

| Program | Needs | Built in |
| --- | --- | --- |
| `ecpp_prove` | libgmpecpp | any build |
| `ecm_gpu` | libgmpecmfft (and libgmpecpp), CUDA | CUDA builds; MPI-enabled in MPI builds (`MPI=1`) |

`-DENABLE_GMPECPP=OFF` (with the top-level Makefile:
`CMAKE_EXTRA_ARGS="-DENABLE_GMPECPP=OFF"`) leaves them out. The configure
output says what was found (`gmp-ecpp: ...`).

**Licence.** libgmpecpp and libgmpecmfft are GPL-3.0-or-later, so these
two programs are too. `cado-nfs.py` runs them as separate programs; no
other part of cado-nfs (LGPL-2.1-or-later) links them.

## How cado-nfs.py uses them

`scripts/cadofactor/gmpecpp_stage.py`:

- **Before NFS**, once N is known and before a parameter file is chosen
  (a hook in `toplevel.py`), for a factorization with N on the command
  line: trial division to 10^5, perfect powers, then ECM level by level
  (15, 20, ... 70 digits) up to a target level, `0.27 x` the digits of
  the composite left (to a multiple of 5). The usual rule, 0.31, assumes
  ECM and NFS on CPUs; with this tree's GPU NFS it cost 22% of a c120's
  NFS time (93 s, t35, against 429 s), so the default is lower (t30, 23
  s, about 5%). Each level runs the number of
  curves expected to find a factor of that size, from a model of ECM's
  success (Dickman's rho for the group order of a Suyama curve, as
  GMP-ECM computes it), with B2 = 100 B1 below B1 = 50000, 50 B1 above
  (libgmpecmfft's best ratios; B2 < 2^32). A factor found is taken out,
  and both parts go on from the same level: the cofactor with the curves
  that found nothing already counted (a batch that found a factor
  returns only one, though other curves of it may have found other
  primes), the factor, if composite, from the start of the level, and up
  to half its digits if need be (its smaller prime has no more). Then:
  - nothing composite left: no NFS; the factors are proven and printed;
  - a composite left: NFS on it (several are multiplied together first);
    `tasks.name` and the parameter file follow its size;
  - a composite left that is larger than any parameter file, or
    `gmpecpp.ecm_only=1`: the factors found and the composite are
    printed, the composite last, with a warning (exit status 1, or 0 with
    `ecm_only`).
- **After NFS**: the factors NFS found and those ECM found, with
  multiplicity, product checked against N; each prime proven, below
  3.3 10^24 by Miller-Rabin with the first 13 primes as bases (a proof
  there: Sorenson and Webster 2015), above by ECPP, the certificate then
  checked. A prime larger than `gmpecpp.ecpp_maxdigits` stays a probable
  prime (BPSW). The output line is unchanged in form: the prime factors
  of N, sorted.
- **Resuming.** The parameter snapshot keeps N and the factors ECM found
  (`gmpecpp.original_n`, `gmpecpp.prefactors`), so a run resumed from it
  prints the factorization of N. With `--workdir`, ECM's results are also
  kept in `<workdir>/gmpecpp-ecm.json` and a rerun with the same N does
  not run ECM again. An ECM run interrupted halfway starts over.
- Discrete logarithms, class groups and runs from a parameter file
  without N on the command line skip ECM.

## Parameters

On the command line (`key=value`) or in a parameter file given with
`-p`; all optional.

| Parameter | Default | |
| --- | --- | --- |
| `gmpecpp.ecm` | `auto` | `auto`: ECM for N of at least `gmpecpp.ecm_min_digits` digits when `ecm_gpu` was built; `1`: for any N; `0`: never |
| `gmpecpp.ecm_min_digits` | 100 | |
| `gmpecpp.ecm_digits` | 0 | target level; 0: `ecm_ratio` x the digits, 15..70 |
| `gmpecpp.ecm_ratio` | 0.27 | |
| `gmpecpp.ecm_curves_scale` | 1.0 | times the expected curves of each level |
| `gmpecpp.ecm_time` | 0 | seconds of ECM at most (0: no limit) |
| `gmpecpp.ecm_only` | 0 | stop after ECM |
| `gmpecpp.ecm_seed` | 1 | first seed; each level and each call goes on from where the last stopped |
| `gmpecpp.ecm_hosts` | | `h1,h2,...`: one MPI rank per node, which uses all its GPUs |
| `gmpecpp.ecm_hostfile` | | the nodes of an Open MPI hostfile |
| `gmpecpp.ecm_mpiexec` | the build's `MPIEXEC`, else `mpiexec` | |
| `gmpecpp.ecm_mpi_args` | | more `mpiexec` arguments (`--oversubscribe`, `-x VAR`, ...) |
| `gmpecpp.ecpp` | `auto` | `auto`/`1`: prove the factors; `0`: do not |
| `gmpecpp.ecpp_maxdigits` | 500 | larger primes are not proven |
| `gmpecpp.ecpp_certdir` | `<workdir>/<name>.ecpp` | where certificates go; without a work directory that is kept (a temporary one, or no NFS run), they are checked and then deleted unless this is set |
| `gmpecpp.ecpp_threads` | 4 | discriminant sweep threads of one proof; proofs run in parallel, CPUs / threads at a time |

## ecm_gpu

    ecm_gpu -b1 B1 [-b2 B2] [-c C] [-k K] [-s S] [-T SECONDS] [-fft] [-v] N|-
    mpiexec -n NODES --map-by ppr:1:node --bind-to none ecm_gpu ...   (MPI build)

- One OpenMP thread per GPU of the rank (with several ranks on a node,
  they share its GPUs in turn).
- Curves in batches of K, by default one wave of a GPU at N's width
  (11808 curves at 512 bits, 6560 at 1024 bits on an RTX PRO 4500); C
  is rounded up to a batch for every GPU, since on a GPU a smaller
  batch takes as long. The library has a kernel for every multiple of
  128 bits from 512 to 16384 and takes the narrowest one that holds N
  (N may fill it: its Montgomery products are fully reduced).
- Batch i uses seed S + i: `gmpecmfft -s S+i -c K` replays it on one
  GPU. Worker w of W (all the GPUs of all the ranks) runs batches w,
  w + W, ...; `next_seed` in the output is where a later run should start
  so that no curve is run twice.
- The first factor anywhere stops everything: the workers of the rank
  within a quarter of a second (the library's stop callback), the other
  ranks within about 50 ms more (a message, received by OpenMP thread 0,
  the only one that calls MPI). Every message sent is received before
  `MPI_Finalize`.
- N from stdin (`-`) is read by rank 0 and broadcast (mpiexec gives
  stdin to rank 0 only); `cado-nfs.py` always passes it that way, since a
  very large N would not fit in an argument.
- Output: `factor F` (if found), `curves C` (run to the end),
  `next_seed S'`, `seconds T`. Exit 0 factor, 1 none, 2 error.
  `ecm_gpu -info` says whether it is an MPI build.

## ecpp_prove

    ecpp_prove [-o FILE] [-t THREADS] [-gpu] [-s SEED] [-p BITS] N|-

Exit 0 proven, 1 composite, 3 the prover gave up (its Dmax or Bmax
ceiling), 2 error. The certificate lists, for each step, n, the curve
(a, b), its order m, the prime q | m, a point P and P2 = [m/q]P; step i
proves n_i prime if q_i is, n_(i+1) = q_i, and the last q is small.
The check (`verify_certificate`) recomputes, for every step: n coprime
to 6, the curve not singular mod n, P on it, [m/q]P = P2 != O and
[q]P2 = O with every denominator invertible mod n, q | m and
q > (t + 1)^2 with t = ceil(n^(1/4)) (which implies
q > (n^(1/4) + 1)^2); then the chain, and the last q by deterministic
Miller-Rabin.

## The ECM model, checked

`ecm_probability(digits, B1, B2)` against the GPU, on a 20-digit factor
(3.35 10^19) of a c120, B1 = 10^4, B2 = 5 10^5, four waves (47232 curves,
`GMPECPP_CUDA_ECM_STATS=1`): stage 1 found it on 0.00116 of the curves
(model 0.00123), stages 1 and 2 on 0.0087 (model 0.0097). Expected
curves per level (B2 from the rule above):

| Level | B1 | B2 | curves |
| --- | --- | --- | --- |
| 15 | 2000 | 2 10^5 | 21 |
| 20 | 11000 | 1.1 10^6 | 76 |
| 25 | 5 10^4 | 2.5 10^6 | 305 |
| 30 | 2.5 10^5 | 1.25 10^7 | 728 |
| 35 | 10^6 | 5 10^7 | 1822 |
| 40 | 3 10^6 | 1.5 10^8 | 5287 |
| 45 | 1.1 10^7 | 5.5 10^8 | 11199 |
| 50 | 4.3 10^7 | 2.15 10^9 | 20285 |
| 55 | 1.1 10^8 | 2^32 | 54863 |
| 60 | 2.6 10^8 | 2^32 | 181428 |
| 65 | 8.5 10^8 | 2^32 | 487164 |
| 70 | 2.9 10^9 | 2^32 | 1530771 |

These are 2 to 4 times GMP-ECM's counts at the same B1 (904 at 35
digits, 7553 at 50), whose stage 2 goes much further than B2 = 50 B1;
from 55 digits B2 is held at 2^32 by the library and the counts grow
faster. Up to 45 digits a level is at most one wave of the development
GPU.

Dickman's rho is computed from u rho(u) = the integral of rho over
[u-1, u], which only adds positive terms. The earlier form,
rho'(u) = -rho(u-1)/u, subtracted, and its rounding errors went over
rho itself from u = 9 on: the counts above were up to 7% too high (t70
1635465), and the chance of a curve came out negative for factors of 80
digits and more at B1 = 2^32. The model now holds to u = 60: at
B1 = B2 = 2^32 - 1 one curve finds an 80-digit prime with chance
2.2 10^-8, a 155-digit one (RSA-1024's) 1.7 10^-21, a 309-digit one
(RSA-2048's) 2.3 10^-54.

## Measured (RTX PRO 4500, i9-13900K)

Development machine, not a production configuration (README.gpu.md).

ECM, one wave (11808 curves) per level at 512 bits (N up to 512 bits),
B2 from the rule above; the time is proportional to B1:

| Level | 15 | 20 | 25 | 30 | 35 |
| --- | --- | --- | --- | --- | --- |
| seconds | 0.4 | 1.3 | 4.1 | 19.6 | 77.5 |

A c120 with no small factor (p60 x p60) and the old 0.31 ratio (t35):
103 s of ECM, against 429 s for its NFS here (doc-gpu, c120 table): 24%.
Hence 0.27 (t30, 25 s, about 6%). With 0.27, a c140 goes to t40 (about
340 s, estimated from the times above, not measured, against 4552 s).
(gmp-ecpp's fully reduced Montgomery products cost about 10% at a given
width: these were 0.4, 1.2, 3.7, 17.6 and 69.7 s before, with N up to
480 bits.)

RSA-1024 (309 digits), one wave at B1 = 10^6, B2 = 5 10^7: 6560 curves
in 112 s (58 curves/s, the 1024-bit kernel). Before gmp-ecpp's kernels
every 128 bits, N had to be 32 bits narrower than its kernel, so
RSA-1024 ran in the 2048-bit one: 2952 curves in 179 s (16.5 curves/s).

ECPP proofs (`ecpp_prove -t 4 -gpu`), one prime of each size:

| Digits | 100 | 150 | 200 | 250 | 300 |
| --- | --- | --- | --- | --- | --- |
| seconds | 1.2 | 2.2 | 9.6 | 89.6 | 40.9 |
| steps | 6 | 9 | 10 | 15 | 18 |

(The time depends on how soon the prover finds usable discriminants, so
it is not monotonic.) NFS's factors are up to about 160 digits.

Whole runs with `cado-nfs.py -t 32`:

- c120 = p20 x p100: ECM finds p20 in 0.3 s (t15), the p100 is prime:
  no NFS; p100 proven (11 steps, 2.3 s); 2.8 s in all.
- c103 = p22 x p40 x p42: ECM finds p22 (t15), goes on with the c82 to
  t25 (5.3 s of ECM); NFS on the c82 with the c80 parameters; p22
  proven by Miller-Rabin, p40 and p42 by ECPP; 34 s in all.
- 4952 digits (16448 bits; libgmpecmfft's cuFFT path) = p11 x p11 x p20
  x c4911, `gmpecpp.ecm_digits=20 gmpecpp.ecm_only=1`: all three primes
  found in 205 s (batches of 256 curves, 11 to 71 s each); once the
  cofactor was below 16352 bits (the CGBN limit then), the CGBN path (656 curves, 23 s). One
  batch had returned the two p11 together (a composite 22-digit factor);
  they are then split by more curves.


## Tests

`make check ARGS="-R gmpecpp"`: `test_python_gmpecpp_stage` (doctests),
`test_gmpecpp_ecpp` (a proof, its certificate checked, a tampered one
rejected, a composite), `test_gmpecpp_ecm` (GPU ECM finds a known
factor) and `test_gmpecpp_pipeline` (`cado-nfs.py` on a c120 that ECM
splits; no NFS). The GPU tests are skipped without a GPU.

## Not done, or not tested

- MPI over real nodes: tested with three ranks on one machine sharing
  its GPU (a factor found by one rank stops the others; the time limit;
  N through stdin), and the stage's ECM with `gmpecpp.ecm_hosts=localhost`.
- The FFT path of libgmpecmfft (N above 16384 bits) is used by `ecm_gpu`
  as is; it was not run here on such an N.
- ECM is not checkpointed inside a level.
