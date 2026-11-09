#ifndef CADO_LAS_SIEVE_GPU_KERNELS_H
#define CADO_LAS_SIEVE_GPU_KERNELS_H

/* GPU siever (las-sieve-gpu.cpp): the sieve region of one special-q,
 * both sides, on the GPU. C interface.
 *
 * For each side: the lognorms (las-norms.cpp, lognorm_smart, same double
 * arithmetic), minus, saturating, the sum modulo 256 of the logs of the
 * factor base entries that hit each position (las-process-bucket-region
 * SminusS). The bucket-sieved entries are walked as p-lattices; the
 * small sieve entries are those that small_sieve_init made for this
 * special-q. Only positions with gcd(i,j) = 1 are meant to agree with
 * the CPU code: the others never survive.
 */

#include <stddef.h>
#include <stdint.h>

#include "las-fill-gpu-kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* a bucket-sieved entry: lfg_lat plus its slice's logp. With
 * transformed != 0, r and proj are already in the q-lattice (powers of
 * 2, transformed on the host). */
struct lsg_lat {
    struct lfg_lat L;
    uint8_t logp;
    uint8_t transformed;
    uint16_t pad;
};

/* a small sieve entry of this special-q.
 *   kind 0: positions with i == r*j (mod q)
 *   kind 1: rows j == 0 (mod g), positions with i == r*(j/g) (mod q)
 *           (projective, ssp_t's q, g, U) */
struct lsg_small {
    uint32_t q, r, g;
    uint8_t logp;
    uint8_t kind;
    uint8_t resieve;
    uint8_t pad;
};

/* lognorm_smart of one side */
struct lsg_norm {
    int degree;             /* 1: u0*j + u1*i; > 1: the G segments */
    double u0, u1;
    double offset, modscale;
    uint8_t origin;         /* the value at (1,0) */
    uint32_t nseg;          /* G: nseg equations, nseg+1 endpoints */
    double cexp2[257];
};

struct lsg_side {
    struct lsg_norm norm;
    const double * G_endpoints;     /* host, nseg + 1 */
    const double * G_equations;     /* host, 2 * nseg */
    const struct lsg_lat * lats;    /* host, nlats */
    size_t nlats;
    const struct lsg_small * small; /* host, nsmall */
    size_t nsmall;
};

struct lsg_qinfo {
    int64_t a0, b0, a1, b1;
    uint64_t qfac[8];
    int nqfac;
    int logI;
    uint32_t J;
};

struct lsg_ctx;

struct lsg_ctx * lsg_ctx_create(void);
void lsg_ctx_free(struct lsg_ctx *);

/* Sieves both sides; the final sieve arrays (I*J bytes each, row major,
 * i from -I/2) are copied to S[side] if S[side] != NULL. */
void lsg_sieve(struct lsg_ctx *, const struct lsg_qinfo *,
        const struct lsg_side * sides, int nsides, uint8_t ** S);

void lsg_ctx_stats(const struct lsg_ctx *, double * seconds, unsigned long * calls);

#ifdef __cplusplus
}
#endif

#endif /* CADO_LAS_SIEVE_GPU_KERNELS_H */
