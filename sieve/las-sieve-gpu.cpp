#include "cado.h" // IWYU pragma: keep

/* GPU siever (las-sieve-gpu-kernels.cu): host side.
 *
 * las_sieve_gpu_run() gathers what the GPU needs for one special-q --
 * the lognorm data of both sides (wss.lognorms), the bucket-sieved
 * factor base entries (all parts above the small sieve) and the small
 * sieve entries that small_sieve_init made (wss.ssd) -- and sieves the
 * whole region on the GPU.
 *
 * With CADO_LAS_GPU_SIEVE_CHECK=1, las still sieves on the CPU, and
 * process_bucket_region compares its sieve arrays, after SminusS, with
 * the GPU's at every position where gcd(i,j) = 1 (the only ones that can
 * survive); las_sieve_gpu_report() prints the counts.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include <gmp.h>

#include "fb.hpp"
#include "cxx_mpz.hpp"
#include "mpz_poly.h"
#include "las-config.hpp"
#include "las-norms.hpp"
#include "las-qlattice.hpp"
#include "las-sieve-gpu.hpp"
#include "las-smallsieve.hpp"
#include "las-threads-work-data.hpp"
#include "macros.h"
#include "timing.h"
#include "verbose.hpp"

#if defined(HAVE_CUDA) && !defined(SIQS_SIEVE) && !defined(SUPPORT_LARGE_Q) && !defined(TRACE_K)
#include "las-sieve-gpu-kernels.h"

namespace {

bool check_mode()
{
    static int const e = []() {
        const char * s = getenv("CADO_LAS_GPU_SIEVE_CHECK");
        return s ? atoi(s) : 0;
    }();
    return e != 0;
}

lsg_ctx * context()
{
    static thread_local lsg_ctx * ctx = nullptr;
    static thread_local bool tried = false;
    if (!tried) {
        tried = true;
        ctx = lsg_ctx_create();
    }
    return ctx;
}

/* the bucket-sieved entries of a side, with their logp; odd q go to the
 * GPU as they are, powers of 2 are transformed on the host per q */
struct side_table {
    std::vector<lsg_lat> lats;
    struct pow2 { fb_entry_general const * e; uint16_t hint, slice; uint8_t logp; };
    std::vector<pow2> pow2s;
};

std::mutex tables_lock;
std::map<std::pair<void const *, int>, std::shared_ptr<side_table>> tables;

std::shared_ptr<side_table> get_table(nfs_work const & ws, int side)
{
    nfs_work::side_data const & wss(ws.sides[side]);
    std::lock_guard<std::mutex> const dummy(tables_lock);
    auto key = std::make_pair((void const *) wss.fbs, side);
    auto it = tables.find(key);
    if (it != tables.end()) return it->second;
    auto T = std::make_shared<side_table>();
    uint32_t ls = 0;
    for (int level = 1; level <= wss.fbs->get_toplevel(); level++) {
        fb_factorbase::slicing::part const & P = wss.fbs->get_part(level);
        P.foreach_slice([&](auto const & s) {
            using E = std::decay_t<decltype(s)>::entry_t;
            uint8_t const logp = s.get_logp();
            slice_offset_t i_entry = 0;
            for (auto const & e : s) {
                if constexpr (E::is_general_type) {
                    if (!(e.q & 1)) {
                        T->pow2s.push_back({ &e, i_entry, (uint16_t) ls, logp });
                        i_entry++;
                        continue;
                    }
#ifndef BUCKET_SIEVE_POWERS
                    if (e.k > 1) { i_entry++; continue; }
#endif
                }
                for (int i = 0; i < e.get_nr_roots(); i++) {
                    lsg_lat L {};
                    L.L.q = e.get_q();
                    L.L.p = e.p;
                    L.L.r = e.get_r(i);
                    L.L.hint = i_entry;
                    L.L.slice = (uint16_t) ls;
                    L.L.proj = e.get_proj(i);
                    L.logp = logp;
                    T->lats.push_back(L);
                }
                i_entry++;
            }
            ls++;
        });
    }
    tables[key] = T;
    return T;
}

/* check mode: the GPU's arrays of the special-q being sieved, per
 * nfs_work */
struct check_data {
    std::vector<uint8_t> S[2];
    std::vector<lsg_small> small[2];
    int logI = 0;
};
std::mutex check_lock;
std::map<nfs_work const *, std::shared_ptr<check_data>> checks;
std::atomic<unsigned long> n_compared(0), n_mismatch(0), n_regions(0);
std::mutex stats_lock;
double stats_wall = 0;
unsigned long stats_calls = 0;

} /* namespace */

bool las_sieve_gpu_run(nfs_work & ws, qlattice_basis const & Q)
{
    if (!check_mode()) return false;
    int const nsides = ws.sides.size();
    if (nsides != 2 || Q.sublat.m > 1 || ws.conf.logI > 16) return false;
    for (int side = 0; side < nsides; side++)
        if (ws.sides[side].no_fb()) return false;
    lsg_ctx * ctx = context();
    if (!ctx) return false;

    lsg_qinfo qi {};
    qi.a0 = Q.a0; qi.b0 = Q.b0; qi.a1 = Q.a1; qi.b1 = Q.b1;
    if (Q.doing.is_prime()) {
        qi.qfac[qi.nqfac++] = mpz_get_ui(Q.doing.p);
    } else {
        for (auto f : Q.doing.prime_factors) {
            if (qi.nqfac == 8) return false;
            qi.qfac[qi.nqfac++] = f;
        }
    }
    qi.logI = ws.conf.logI;
    qi.J = ws.J;

    lsg_side sd[2];
    std::vector<double> Gend[2], Geq[2];
    std::vector<lsg_lat> lats[2];
    std::vector<lsg_small> small[2];
    for (int side = 0; side < nsides; side++) {
        nfs_work::side_data & wss(ws.sides[side]);
        lognorm_smart const & L = wss.lognorms;
        lsg_norm & N = sd[side].norm;
        N.degree = L.fijd.degree();
        /* fijd[k] is a proxy: convert it to double explicitly (in a
         * conditional expression with an int it would become an int) */
        N.u0 = (double) L.fijd[0];
        N.u1 = N.degree >= 1 ? (double) L.fijd[1] : 0.0;
        double const modscale = L.scale / 0x100000;
        N.modscale = modscale;
        N.offset = 0x3FF00000 - LOGNORM_GUARD_BITS / modscale;
        {
            /* LOGNORM_COMMON_HANDLE_ORIGIN, with sl.m == 1 */
            double const norm = (log2(fabs(L.fijd.lc())) - L.fijd.degree() * log2(1)) * L.scale;
            N.origin = LOGNORM_GUARD_BITS + (unsigned char) (norm);
        }
        for (int k = 0; k < 257; k++) N.cexp2[k] = L.cexp2[k];
        if (N.degree > 1) {
            Gend[side].assign(L.G.endpoints.begin(), L.G.endpoints.end());
            for (auto const & e : L.G.equations) {
                Geq[side].push_back(e.first);
                Geq[side].push_back(e.second);
            }
            N.nseg = L.G.equations.size();
            ASSERT_ALWAYS(Gend[side].size() == N.nseg + 1);
        }
        sd[side].G_endpoints = Gend[side].data();
        sd[side].G_equations = Geq[side].data();

        auto T = get_table(ws, side);
        lats[side] = T->lats;
        for (auto const & pw : T->pow2s) {
            fb_entry_general const & e = *pw.e;
            if (!Q.is_coprime_to(e.p)) continue;
            fb_entry_general tr;
            e.transform_roots(tr, Q);
            for (unsigned char i = 0; i != tr.nr_roots; i++) {
                lsg_lat X {};
                X.L.q = tr.get_q();
                X.L.p = e.p;
                X.L.r = tr.get_r(i);
                X.L.hint = pw.hint;
                X.L.slice = pw.slice;
                X.L.proj = tr.get_proj(i);
                X.logp = pw.logp;
                X.transformed = 1;
                lats[side].push_back(X);
            }
        }
        sd[side].lats = lats[side].data();
        sd[side].nlats = lats[side].size();

        auto const * ssd = dynamic_cast<las_small_sieve_data const *>(wss.ssd.get());
        if (!ssd) return false;
        size_t const nres = ssd->get_resieve_end_offset();
        size_t k = 0;
        for (auto const & s : ssd->get_ssps()) {
            lsg_small x {};
            x.q = s.get_p();
            x.r = s.get_r();
            x.logp = s.logp;
            x.kind = 0;
            x.resieve = k++ < nres;
            small[side].push_back(x);
        }
        for (auto const & s : ssd->get_ssp()) {
            if (s.is_sublat_rowwise()) return false;
            lsg_small x {};
            x.logp = s.logp;
            if (s.is_proj()) {
                x.kind = 1;
                x.q = s.get_q();
                x.g = s.get_g();
                x.r = s.get_U();
            } else {
                x.kind = 0;
                x.q = s.raw_p();
                x.r = s.raw_r();
            }
            small[side].push_back(x);
        }
        if (getenv("CADO_LAS_GPU_SIEVE_DEBUG")) {
            static std::atomic<int> printed(0);
            if (printed++ < 2)
                for (auto const & s : ssd->get_ssp())
                    fprintf(stderr, "# side %d ssp p=%u r=%u off=%u logp=%u proj=%d pow2=%d pat=%d pow=%d\n",
                            side, s.raw_p(), s.raw_r(), s.raw_offset(), s.logp,
                            s.is_proj(), s.is_pow2(), s.is_pattern_sieved(), s.is_pow());
        }
        sd[side].small = small[side].data();
        sd[side].nsmall = small[side].size();
    }

    auto C = std::make_shared<check_data>();
    size_t const area = (size_t) ws.J << ws.conf.logI;
    uint8_t * S[2];
    for (int side = 0; side < 2; side++) {
        C->S[side].resize(area);
        S[side] = C->S[side].data();
    }
    C->logI = ws.conf.logI;
    C->small[0] = small[0];
    C->small[1] = small[1];
    double const t0 = wct_seconds();
    lsg_sieve(ctx, &qi, sd, nsides, S);
    {
        std::lock_guard<std::mutex> const dummy(stats_lock);
        stats_wall += wct_seconds() - t0;
        stats_calls++;
    }
    std::lock_guard<std::mutex> const dummy(check_lock);
    checks[&ws] = C;
    return true;
}

void las_sieve_gpu_check_region(nfs_work const & ws, int side, unsigned int N,
        unsigned char const * S)
{
    if (!check_mode() || !S) return;
    std::shared_ptr<check_data> C;
    {
        std::lock_guard<std::mutex> const dummy(check_lock);
        auto it = checks.find(&ws);
        if (it == checks.end()) return;
        C = it->second;
    }
    int const logI = C->logI;
    int const logB = LOG_BUCKET_REGION;
    if (logI > logB) return;    /* regions are whole rows here */
    size_t const base = (size_t) N << logB;
    if (base + ((size_t) 1 << logB) > C->S[side].size()) return;
    int const I = 1 << logI;
    unsigned long cmp = 0, bad = 0;
    for (size_t x = 0; x < ((size_t) 1 << logB); x++) {
        size_t const xg = base + x;
        long const i = (long) (xg & (I - 1)) - I / 2;
        unsigned long const j = xg >> logI;
        bool coprime;
        if (j == 0) coprime = (i == 1);
        else {
            unsigned long a = i < 0 ? -i : i, b = j;
            while (b) { unsigned long t = a % b; a = b; b = t; }
            coprime = a == 1;
        }
        if (!coprime) continue;
        cmp++;
        if (S[x] != C->S[side][xg]) {
            if (n_mismatch + bad < 10) {
                fprintf(stderr, "# GPU sieve mismatch: side %d (i,j)=(%ld,%lu)"
                        " CPU %u GPU %u\n", side, i, j, S[x], C->S[side][xg]);
                if (n_mismatch + bad < 2 && getenv("CADO_LAS_GPU_SIEVE_DEBUG")) {
                    unsigned sum = 0;
                    for (auto const & e : C->small[side]) {
                        unsigned long const ir = (unsigned long) (i + I / 2);
                        bool hit;
                        if (e.kind == 0) hit = (ir % e.q) == ((unsigned long) e.r * j + I / 2) % e.q;
                        else hit = (j % e.g == 0) && (ir % e.q) == ((unsigned long) e.r * (j / e.g) + I / 2) % e.q;
                        if (hit) {
                            sum += e.logp;
                            fprintf(stderr, "#   small hit: kind %d q=%u r=%u g=%u logp=%u\n",
                                    e.kind, e.q, e.r, e.g, e.logp);
                        }
                    }
                    fprintf(stderr, "#   small total %u\n", sum);
                }
            }
            bad++;
        }
    }
    n_compared += cmp;
    n_mismatch += bad;
    n_regions++;
}

void las_sieve_gpu_report()
{
    if (!check_mode()) return;
    verbose_fmt_print(0, 1, "# GPU sieve check: {} side-regions, {} coprime"
            " positions compared, {} mismatches; GPU {} calls, {:.2f} s\n",
            n_regions.load(), n_compared.load(), n_mismatch.load(),
            stats_calls, stats_wall);
}

#else

bool las_sieve_gpu_run(nfs_work &, qlattice_basis const &) { return false; }
void las_sieve_gpu_check_region(nfs_work const &, int, unsigned int,
        unsigned char const *) {}
void las_sieve_gpu_report() {}

#endif

/* vim: set sw=4: */
