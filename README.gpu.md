# GPU support: hardware and builds

The GPU code of this tree (polynomial selection, the las siever and its
cofactorization, characters, bwc, sqrt) is meant for production GPUs:

- minimal expected configuration: **NVIDIA RTX PRO 6000 Blackwell**
  (sm_120, 96 GB, 188 SMs, 128 MB L2);
- optimal configuration: **NVIDIA B200** (sm_100).

Development and every measurement in the README.gpu.md files of the
subdirectories were done on an RTX PRO 4500 Blackwell (sm_120, 32 GB,
82 SMs, 64 MB L2) with an i9-13900K, which is not a production
configuration. Some changes are slower on that card by design: it is
GPU-bound, while the production GPUs are 2.3 times (or more) faster, so
that moving CPU work to the GPU pays off there (for example the GPU
cofactor filter of las, sieve/README.gpu.md). **Any figure given for the
RTX PRO 6000 or the B200 is an estimate; none has been measured yet.**

## Building for the production GPUs

`CMAKE_CUDA_ARCHITECTURES` decides which GPUs the binaries can run on.
If it is not given:

1. `$CADO_CUDA_ARCHITECTURES`, if set (for example
   `CADO_CUDA_ARCHITECTURES="100-real;120-real;120-virtual"`);
2. else the GPUs of the build host (`native`), when `nvidia-smi` finds
   one;
3. else (a build host without a GPU, such as a cluster's login node)
   `100-real;120-real;120-virtual`: B200, RTX PRO 6000, and PTX that
   later GPUs can compile at load time.

A binary built `native` on one GPU and run on another kind (built on an
RTX PRO 6000, run on a B200) has no code for it. Each GPU module then
says so once and uses its CPU path (las: siever, bucket fill,
cofactorization; polyselect: collisions, size and root optimization;
characters; sqrt), with the same results; bwc with `mm_impl=cuda` stops
with a message, since it has no CPU path at that point. For a cluster,
build with the list above.

All of the CUDA code builds for sm_100 (checked with CUDA 13.2,
`100-real;120-real;120-virtual`, no errors); the sm_120 code of that
build gives the same relations as the `native` one. It has not run on
an sm_100 GPU yet.

CGBN (header only) is looked up in `$CGBN_HOME/include`, then
`/usr/local/include` and `/usr/include`.

Run-time choices follow the device, not the development card: SM counts
are read from the device (las persistent kernels, bwc), the las slab size
follows the L2 size (an estimate for the production GPUs,
`CADO_LAS_GPU_SLAB_LOG` overrides it), and the GPU size
optimization of polyselect is used when the FP32/FP64 throughput ratio
is at most 4 (B200: yes; RTX PRO 6000 and 4500, ratio 64: the CPU path).

## Several GPUs on a node

A B200 node has 8 GPUs. cado-nfs.py runs up to one sieving workunit per
GPU at a time (sieve/README.gpu.md), and several polyselect clients. A
GPU program that is not told which GPU to use (`CADO_LAS_GPU_DEVICE`,
`CADO_POLYSELECT_GPU_DEVICE`, `CADO_SQRT_GPU_DEVICE`,
`CADO_CHARACTERS_GPU_DEVICE`, or an MPI / Slurm local rank) claims one
(utils/gpu_claim.cpp): the processes of a program take the GPUs in turn
through lock files in `$TMPDIR/cado-gpu-<uid>` (or `/tmp`), slot 0 of
each GPU first, then slot 1, and so on; a lock goes away with its
process. Before this, every las used GPU 0 and polyselect / sqrt spread
by pid. All the GPU contexts of one process use the GPU it claimed.
`CUDA_VISIBLE_DEVICES` still restricts the GPUs seen.

Tested on the single-GPU development box with `CADO_GPU_SIMULATE_NDEV=4`
(`CADO_GPU_CLAIM_VERBOSE=1` prints each claim): 8 las at once took
simulated GPUs 0, 1, 2, 3 twice each; a las started after they exited
took GPU 0 again, one started while another ran took the next GPU. A
real multi-GPU node has not been tested.
