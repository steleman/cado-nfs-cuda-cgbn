#ifndef CADO_FACUL_GPU_ZLAYER_HPP
#define CADO_FACUL_GPU_ZLAYER_HPP

/* An arithxx-like "layer" over Q, for running the CPU's curve
 * parameterizations (ec_parameterization.hpp, ec_arith_Weierstrass_new)
 * exactly, once, on the host (facul-gpu.cpp).
 *
 * The CPU runs them modulo n. Every operation is a field operation, so its
 * results are the rational results reduced mod n, unless along the way it
 * inverts something that is 0 modulo a prime of n, or takes a branch on a
 * test (equal, is0, is1) that holds modulo n but not over Q. Both need a
 * prime of n dividing the numerator of the quantity inverted or of the
 * difference tested: this layer multiplies those numerators into K. For n
 * coprime to K, the CPU's values mod n are exactly these rationals mod n;
 * the GPU sends any other n back to the CPU.
 */

#include <cstdint>
#include <gmp.h>
#include "cxx_mpz.hpp"

struct facul_gpu_zlayer {
    class Modulus;
    class Integer {
      public:
        cxx_mpz z;
        Integer() = default;
        Integer(uint64_t x) { mpz_set_uint64(z, x); }
    };
    class Residue {
      public:
        mpq_t q;
        explicit Residue(Modulus const &) { mpq_init(q); }
        Residue(Modulus const &, Residue const & o) { mpq_init(q); mpq_set(q, o.q); }
        Residue(Residue const & o) { mpq_init(q); mpq_set(q, o.q); }
        Residue & operator=(Residue const & o) { mpq_set(q, o.q); return *this; }
        ~Residue() { mpq_clear(q); }
    };
    class Modulus {
        mpz_ptr K;      /* product of the numerators that matter */
        void note(mpq_srcptr x) const {
            if (mpz_cmpabs_ui(mpq_numref(x), 1) > 0)
                mpz_mul(K, K, mpq_numref(x));
        }
      public:
        typedef facul_gpu_zlayer::Integer Integer;
        typedef facul_gpu_zlayer::Residue Residue;
        explicit Modulus(mpz_ptr K) : K(K) {}
        void set(Residue & r, Residue const & a) const { mpq_set(r.q, a.q); }
        void set(Residue & r, uint64_t a) const {
            cxx_mpz z;
            mpz_set_uint64(z, a);
            mpq_set_z(r.q, z);
        }
        void set(Residue & r, Integer const & a) const { mpq_set_z(r.q, a.z); }
        void set0(Residue & r) const { mpq_set_ui(r.q, 0, 1); }
        void set1(Residue & r) const { mpq_set_ui(r.q, 1, 1); }
        void add(Residue & r, Residue const & a, Residue const & b) const { mpq_add(r.q, a.q, b.q); }
        void sub(Residue & r, Residue const & a, Residue const & b) const { mpq_sub(r.q, a.q, b.q); }
        void mul(Residue & r, Residue const & a, Residue const & b) const { mpq_mul(r.q, a.q, b.q); }
        void sqr(Residue & r, Residue const & a) const { mpq_mul(r.q, a.q, a.q); }
        void neg(Residue & r, Residue const & a) const { mpq_neg(r.q, a.q); }
        void div2(Residue & r, Residue const & a) const { mpq_div_2exp(r.q, a.q, 1); }
        void div3(Residue & r, Residue const & a) const { div_ui(r, a, 3); }
        void div5(Residue & r, Residue const & a) const { div_ui(r, a, 5); }
        void pow2(Residue & r, uint64_t k) const {
            mpq_set_ui(r.q, 1, 1);
            mpq_mul_2exp(r.q, r.q, k);
        }
        bool inv(Residue & r, Residue const & a) const {
            if (mpq_sgn(a.q) == 0) return false;
            note(a.q);
            mpq_inv(r.q, a.q);
            return true;
        }
        bool equal(Residue const & a, Residue const & b) const {
            if (mpq_equal(a.q, b.q)) return true;
            mpq_t d;
            mpq_init(d);
            mpq_sub(d, a.q, b.q);
            note(d);
            mpq_clear(d);
            return false;
        }
        bool is0(Residue const & a) const {
            if (mpq_sgn(a.q) == 0) return true;
            note(a.q);
            return false;
        }
        bool is1(Residue const & a) const {
            if (mpq_cmp_ui(a.q, 1, 1) == 0) return true;
            mpq_t d;
            mpq_init(d);
            mpq_set_ui(d, 1, 1);
            mpq_sub(d, a.q, d);
            note(d);
            mpq_clear(d);
            return false;
        }
        /* only for printing */
        Integer get(Residue const & a) const { Integer z; mpz_set(z.z, mpq_numref(a.q)); return z; }
        Integer getmod() const { return Integer(0); }
      private:
        void div_ui(Residue & r, Residue const & a, unsigned long d) const {
            mpq_t t;
            mpq_init(t);
            mpq_set_ui(t, d, 1);
            mpq_div(r.q, a.q, t);
            mpq_clear(t);
        }
    };
};

#endif
