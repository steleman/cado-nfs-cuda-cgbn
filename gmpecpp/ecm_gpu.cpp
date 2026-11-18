/* ecm_gpu: ECM curves on N with libgmpecmfft, on every GPU of the node
 * (one OpenMP thread per GPU) and, in an MPI build started by mpiexec,
 * on every node of the job. cado-nfs.py runs it before NFS to take out
 * the factors that ECM finds cheaply (scripts/cadofactor/gmpecpp_stage.py).
 *
 * This program links libgmpecmfft and libgmpecpp (gmp-ecpp-cuda), which
 * are GPL-3.0-or-later; so is this program.
 *
 * The C curves are cut into batches of K (by default one wave of a GPU
 * at N's width, as gmpecmfft_ecm_curves() says on rank 0's first GPU).
 * Batch i runs curves with seed S + i, so `gmpecmfft -s S+i -c K` on one
 * GPU replays it exactly. With W workers (all the GPUs of all the
 * ranks), worker w runs batches w, w + W, w + 2W, ... The first factor
 * found anywhere stops every worker: the others notice within a quarter
 * of a second (the library's stop callback), the other ranks within
 * about 50 ms more (rank-to-rank messages, polled by OpenMP thread 0,
 * which alone calls MPI).
 *
 * C is rounded up to whole batches, and the batches to a multiple of W
 * so that no GPU idles: on a GPU, a batch smaller than one wave takes
 * as long as a full one.
 *
 * Output on stdout (rank 0):
 *     factor F         (when a proper factor F of N was found)
 *     curves C         (curves run to the end, all workers)
 *     next_seed S'     (S + the batches started: a later run from S'
 *                       repeats none of these curves)
 *     seconds T
 * `ecm_gpu -info` prints "mpi 1" or "mpi 0" (an MPI build or not).
 * Exit status: 0 factor found, 1 none, 2 error.
 */

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <gmp.h>
#include <gmpecmfft.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef WITH_MPI
#include <mpi.h>
#endif

namespace {

struct options {
    unsigned long b1 = 0;
    unsigned long b2 = ~0UL; /* ~0: 100 B1 below B1 = 50000, 50 B1 above */
    unsigned long curves = 0;  /* 0: one batch per worker */
    unsigned long batch = 0;   /* 0: one wave of a GPU */
    unsigned long seed = 1;
    double seconds = 0;        /* 0: no limit */
    int fft = 0;
    int verbose = 0;
    bool from_stdin = false;
    std::string n;
};

void usage(char const * argv0)
{
    fprintf(stderr,
            "usage: %s -b1 B1 [options] N\n"
            "  -b1 B1      stage 1 bound, in [1000, 2^32)\n"
            "  -b2 B2      stage 2 bound (default 100 B1 below B1 = 50000,"
            " 50 B1 above;\n"
            "              B2 <= B1: stage 1 only)\n"
            "  -c C        at least C curves (default: one batch per"
            " worker),\n"
            "              rounded up to a batch for every worker\n"
            "  -k K        curves per batch (default: one wave of a GPU)\n"
            "  -s S        batch i uses seed S + i (default 1)\n"
            "  -T SECONDS  stop after this long (default: no limit)\n"
            "  -fft        FFT arithmetic even below %d bits\n"
            "  -v          one line per batch on stderr\n"
            "  -info       print \"mpi 1\" (MPI build) or \"mpi 0\", and exit\n"
            "N is decimal; \"-\" reads it from stdin. In an MPI build run\n"
            "with mpiexec, the curves are shared by the GPUs of all ranks.\n",
            argv0, GMPECMFFT_CGBN_MAX_BITS);
}

bool parse_ul(char const * s, unsigned long & out)
{
    char * end;
    errno = 0;
    double const d = strtod(s, &end); /* accepts 1e6 */
    if (errno || *end || d < 0 || d >= 18446744073709551615.0)
        return false;
    out = (unsigned long) d;
    return true;
}

bool parse_args(int argc, char ** argv, options & o)
{
    for (int i = 1; i < argc; i++) {
        std::string const a = argv[i];
        bool const has_value = i + 1 < argc;
        if (a == "-b1" && has_value) {
            if (!parse_ul(argv[++i], o.b1)) return false;
        } else if (a == "-b2" && has_value) {
            if (!parse_ul(argv[++i], o.b2)) return false;
        } else if (a == "-c" && has_value) {
            if (!parse_ul(argv[++i], o.curves)) return false;
        } else if (a == "-k" && has_value) {
            if (!parse_ul(argv[++i], o.batch)) return false;
        } else if (a == "-s" && has_value) {
            if (!parse_ul(argv[++i], o.seed)) return false;
        } else if (a == "-T" && has_value) {
            char * end;
            o.seconds = strtod(argv[++i], &end);
            if (*end || o.seconds < 0) return false;
        } else if (a == "-fft") {
            o.fft = 1;
        } else if (a == "-v") {
            o.verbose = 1;
        } else if (a == "-info") {
#ifdef WITH_MPI
            printf("mpi 1\n");
#else
            printf("mpi 0\n");
#endif
            exit(0);
        } else if (a == "-" && o.n.empty()) {
            o.from_stdin = true; /* read by rank 0, see main() */
        } else if (!a.empty() && a[0] != '-' && o.n.empty() &&
                   !o.from_stdin) {
            o.n = a;
        } else {
            return false;
        }
    }
    if ((o.n.empty() && !o.from_stdin) || o.b1 < 1000 ||
        o.b1 >= (1UL << 32))
        return false;
    if (o.b2 == ~0UL)
        o.b2 = o.b1 * (o.b1 < 50000 ? 100 : 50);
    if (o.b2 > 0xffffffffUL)
        o.b2 = 0xffffffffUL;
    if (o.b2 < o.b1)
        o.b2 = 0; /* stage 1 only */
    return true;
}

/* The state that the workers of a rank share */
struct shared_state {
    std::atomic<int> stop{0};       /* any reason to stop */
    std::atomic<int> found{0};      /* a worker of this rank found one */
    std::atomic<int> error{0};      /* a worker failed */
    std::atomic<int> running{0};    /* workers still running */
    std::atomic<unsigned long> done{0}; /* curves run to the end */
    std::mutex mutex;
    std::string factor;
    unsigned long factor_batch = ULONG_MAX;
    std::chrono::steady_clock::time_point deadline;
    bool has_deadline = false;
};

int stop_callback(void * arg)
{
    auto * s = static_cast<shared_state *>(arg);
    if (s->has_deadline && std::chrono::steady_clock::now() >= s->deadline)
        s->stop = 1;
    return s->stop.load();
}

/* Runs the batches of worker w (of W) on GPU dev. */
void worker(options const & o, shared_state & s, int dev,
            unsigned long w, unsigned long W,
            unsigned long K, unsigned long nbatches, int rank)
{
    cudaError_t const ce = cudaSetDevice(dev);
    if (ce != cudaSuccess) {
        fprintf(stderr, "ecm_gpu: rank %d: GPU %d: %s\n", rank, dev,
                cudaGetErrorString(ce));
        s.error = 1;
        s.stop = 1;
        return;
    }
    for (unsigned long i = w; i < nbatches && !stop_callback(&s); i += W) {
        unsigned long const c = std::min(K, o.curves - i * K);
        char * f = nullptr;
        auto const t0 = std::chrono::steady_clock::now();
        auto const run = o.fft ? gmpecmfft_ecm_fft : gmpecmfft_ecm;
        gmpecmfft_status_t const st =
            run(o.n.c_str(), o.b1, o.b2, (unsigned int) c, o.seed + i,
                stop_callback, &s, &f);
        double const dt = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
        if (o.verbose)
            fprintf(stderr, "ecm_gpu: rank %d GPU %d batch %lu (seed %lu,"
                    " %lu curves): %s, %.2f s\n", rank, dev, i, o.seed + i,
                    c, gmpecmfft_status_string(st), dt);
        if (st == GMPECMFFT_FACTOR_FOUND) {
            s.done += c;
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                /* of two finds at once, keep the lower batch: the one a
                 * single GPU would have found first */
                if (i < s.factor_batch) {
                    s.factor = f;
                    s.factor_batch = i;
                }
            }
            gmpecmfft_string_free(f);
            s.found = 1;
            s.stop = 1;
            break;
        } else if (st == GMPECMFFT_NO_FACTOR) {
            s.done += c;
        } else if (st == GMPECMFFT_STOPPED) {
            break;
        } else {
            fprintf(stderr, "ecm_gpu: rank %d GPU %d batch %lu: %s\n",
                    rank, dev, i, gmpecmfft_status_string(st));
            s.error = 1;
            s.stop = 1;
            break;
        }
    }
}

} // namespace

int main(int argc, char ** argv)
{
    int rank = 0, nranks = 1;
#ifdef WITH_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    auto finish = [](int code) { MPI_Finalize(); return code; };
#else
    auto finish = [](int code) { return code; };
#endif

    options o;
    bool ok = parse_args(argc, argv, o);
    /* N from stdin: mpiexec gives stdin to rank 0 only */
    if (ok && o.from_stdin) {
        if (rank == 0 && !(std::cin >> o.n))
            o.n.clear();
#ifdef WITH_MPI
        unsigned long len = o.n.size();
        MPI_Bcast(&len, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
        o.n.resize(len);
        MPI_Bcast(o.n.data(), (int) len, MPI_CHAR, 0, MPI_COMM_WORLD);
#endif
    }
    if (ok)
        ok = !o.n.empty() &&
             o.n.find_first_not_of("0123456789") == std::string::npos;
    if (!ok) {
        if (rank == 0)
            usage(argv[0]);
        return finish(2);
    }

    /* gmpecmfft needs N odd and >= 5 */
    {
        mpz_t n;
        mpz_init_set_str(n, o.n.c_str(), 10);
        bool const small = mpz_cmp_ui(n, 5) < 0;
        bool const even = mpz_even_p(n);
        mpz_clear(n);
        if (small || even) {
            if (rank == 0) {
                if (even && !small)
                    printf("factor 2\n");
                printf("curves 0\nnext_seed %lu\nseconds 0\n", o.seed);
            }
            return finish(even && !small ? 0 : 1);
        }
    }

    auto const start = std::chrono::steady_clock::now();

    /* This rank's GPUs: with several ranks on a node, they share the
     * node's GPUs in turn (local rank r gets r, r + R, ...). */
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess)
        ndev = 0;
    int local_rank = 0, local_size = 1;
#ifdef WITH_MPI
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_size);
    MPI_Comm_free(&node);
#endif
    std::vector<int> gpus;
    for (int d = local_rank; d < ndev; d += local_size)
        gpus.push_back(d);
    if (gpus.empty() && ndev > 0)
        gpus.push_back(local_rank % ndev);

    /* worker numbering over all the ranks */
    unsigned long mine = gpus.size(), first = 0, W = mine;
#ifdef WITH_MPI
    MPI_Exscan(&mine, &first, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0)
        first = 0;
    MPI_Allreduce(&mine, &W, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (W == 0) {
        if (rank == 0)
            fprintf(stderr, "ecm_gpu: no GPU\n");
        return finish(2);
    }

    /* batch size: rank 0's first GPU decides, for every worker */
    unsigned long K = o.batch;
    if (K == 0 && rank == 0 && !gpus.empty()) {
        cudaSetDevice(gpus[0]);
        K = gmpecmfft_ecm_curves(o.n.c_str(), o.fft);
    }
#ifdef WITH_MPI
    MPI_Bcast(&K, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
#endif
    if (K == 0) {
        if (rank == 0)
            fprintf(stderr, "ecm_gpu: no curve count for N"
                    " (no usable GPU on rank 0?)\n");
        return finish(2);
    }
    unsigned long nbatches = (o.curves + K - 1) / K;
    nbatches = std::max(1UL, (nbatches + W - 1) / W) * W;
    o.curves = nbatches * K;
    if (rank == 0 && o.verbose)
        fprintf(stderr, "ecm_gpu: N of %zu digits, B1 %lu, B2 %lu,"
                " %lu curves in %lu batches of %lu, %lu GPUs on %d"
                " rank(s), seeds %lu..%lu\n", o.n.size(), o.b1, o.b2,
                o.curves, nbatches, K, W, nranks, o.seed,
                o.seed + nbatches - 1);

    shared_state s;
    if (o.seconds > 0) {
        s.has_deadline = true;
        s.deadline = start + std::chrono::duration_cast<
            std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(o.seconds));
    }
    s.running = (int) gpus.size();

#ifdef WITH_MPI
    int const TAG_FOUND = 17;
    std::vector<char> received(nranks, 0);
    std::vector<MPI_Request> sends;
    int dummy = 0, sent = 0;
#endif

    /* Workers: one OpenMP thread per GPU. With MPI, one more thread
     * (thread 0, the master: MPI_THREAD_FUNNELED) carries the stop
     * messages between ranks. */
    int const extra = nranks > 1 ? 1 : 0;
    int const nthreads = (int) gpus.size() + extra;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
#ifdef _OPENMP
        int const t = omp_get_thread_num();
        int const nt = omp_get_num_threads();
#else
        int const t = 0, nt = 1;
#endif
        if (nt < nthreads) {
            /* no OpenMP, or fewer threads than asked: run the GPUs one
             * after another on thread 0 */
            if (t == 0) {
                for (size_t g = 0; g < gpus.size(); g++) {
                    worker(o, s, gpus[g], first + g, W, K, nbatches, rank);
                    s.running--;
                }
            }
        } else if (t >= extra) {
            size_t const g = t - extra;
            worker(o, s, gpus[g], first + g, W, K, nbatches, rank);
            s.running--;
        }
#ifdef WITH_MPI
        if (extra && t == 0 && nt >= nthreads) {
            while (s.running > 0) {
                if (s.found && !sent) {
                    sent = 1;
                    for (int r = 0; r < nranks; r++) {
                        if (r == rank) continue;
                        sends.emplace_back();
                        MPI_Isend(&dummy, 1, MPI_INT, r, TAG_FOUND,
                                  MPI_COMM_WORLD, &sends.back());
                    }
                }
                int flag;
                MPI_Status st;
                MPI_Iprobe(MPI_ANY_SOURCE, TAG_FOUND, MPI_COMM_WORLD, &flag,
                           &st);
                if (flag) {
                    int x;
                    MPI_Recv(&x, 1, MPI_INT, st.MPI_SOURCE, TAG_FOUND,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    received[st.MPI_SOURCE] = 1;
                    s.stop = 1;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
#endif
    }

    unsigned long done = s.done;
    int error = s.error, owner = s.found ? rank : nranks;
    std::string factor = s.factor;
#ifdef WITH_MPI
    /* every FOUND message sent is received, so none is left over */
    if (s.found && !sent) {
        sent = 1;
        for (int r = 0; r < nranks; r++) {
            if (r == rank) continue;
            sends.emplace_back();
            MPI_Isend(&dummy, 1, MPI_INT, r, TAG_FOUND, MPI_COMM_WORLD,
                      &sends.back());
        }
    }
    std::vector<int> senders(nranks);
    MPI_Allgather(&sent, 1, MPI_INT, senders.data(), 1, MPI_INT,
                  MPI_COMM_WORLD);
    for (int r = 0; r < nranks; r++) {
        if (r != rank && senders[r] && !received[r]) {
            int x;
            MPI_Recv(&x, 1, MPI_INT, r, TAG_FOUND, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        }
    }
    if (!sends.empty())
        MPI_Waitall((int) sends.size(), sends.data(), MPI_STATUSES_IGNORE);
    MPI_Allreduce(MPI_IN_PLACE, &done, 1, MPI_UNSIGNED_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &owner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (owner < nranks) {
        unsigned long len = factor.size();
        MPI_Bcast(&len, 1, MPI_UNSIGNED_LONG, owner, MPI_COMM_WORLD);
        factor.resize(len);
        MPI_Bcast(factor.data(), (int) len, MPI_CHAR, owner, MPI_COMM_WORLD);
    }
#endif

    double const dt = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
    int code = owner < nranks ? 0 : (error ? 2 : 1);
    if (rank == 0) {
        if (owner < nranks)
            printf("factor %s\n", factor.c_str());
        printf("curves %lu\nnext_seed %lu\nseconds %.2f\n", done,
               o.seed + nbatches, dt);
        fflush(stdout);
    }
    return finish(code);
}
