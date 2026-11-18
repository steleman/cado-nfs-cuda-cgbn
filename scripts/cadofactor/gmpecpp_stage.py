"""
The gmp-ecpp stage of cado-nfs.py: ECM on N before NFS, and ECPP
proofs of the prime factors after it.

Before NFS (GmpEcppStage.before_nfs, called by toplevel.py once N is
known and before a parameter file is chosen for it): trial division,
perfect powers, then ECM on the GPUs with gmpecpp/ecm_gpu (libgmpecmfft:
CGBN up to 16384 bits, cuFFT above, so N may be of any size; MPI over
several nodes in an MPI build). ECM runs the usual levels (B1 of
GMP-ECM's table for 15, 20, ... digit factors) up to a target level,
each with the number of curves that a model of ECM's success
(ecm_probability: Dickman's rho for the group order, as GMP-ECM does)
expects to find a factor of that size. What ECM leaves is what NFS
factors, with the parameters for *its* size. If ECM leaves a prime (or
1), NFS does not run at all.

After NFS (GmpEcppStage.complete): every prime factor is proven prime:
below 3.3e24 by a deterministic Miller-Rabin test, above by an ECPP
certificate from gmpecpp/ecpp_prove (libgmpecpp), which
verify_certificate() below then checks with Python integers alone (no
code shared with the prover).

ecm_gpu and ecpp_prove link gmp-ecpp-cuda's libraries, which are
GPL-3.0-or-later. Parameters (all optional; see gmpecpp/README.md):

  gmpecpp.ecm=auto|1|0      auto: on for N of >= gmpecpp.ecm_min_digits
                            (100) digits, when ecm_gpu was built
  gmpecpp.ecm_digits=D      target level (default: ecm_ratio x the digits
                            of the number, to a multiple of 5, 15..70)
  gmpecpp.ecm_ratio=0.27
  gmpecpp.ecm_curves_scale=1.0  times the expected curves of each level
  gmpecpp.ecm_time=T        seconds of ECM at most (default: no limit)
  gmpecpp.ecm_only=1        stop after ECM (numbers too large for NFS)
  gmpecpp.ecm_seed=S        first seed (default 1)
  gmpecpp.ecm_hosts=h1,h2   MPI: one ecm_gpu rank per node, all its GPUs
  gmpecpp.ecm_hostfile=F    ... or the nodes listed in F
  gmpecpp.ecm_mpiexec=PATH  (default: the build's MPIEXEC, else mpiexec)
  gmpecpp.ecm_mpi_args=...  more mpiexec arguments
  gmpecpp.ecpp=auto|1|0     auto: on when ecpp_prove was built
  gmpecpp.ecpp_maxdigits=N  larger primes stay probable primes (500)
  gmpecpp.ecpp_certdir=DIR  where certificates go (default:
                            <workdir>/<name>.ecpp, or none without NFS)
  gmpecpp.ecpp_threads=T    sweep threads of one proof (default 4)
"""

import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

# ----------------------------------------------------------------------
# Small number theory: everything here is plain Python integers.

_SMALL_PRIMES = None


def small_primes(bound=100000):
    global _SMALL_PRIMES
    if _SMALL_PRIMES is None or _SMALL_PRIMES[-1] < bound - 100:
        sieve = bytearray([1]) * (bound + 1)
        sieve[0:2] = b"\0\0"
        for i in range(2, int(bound ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = bytearray(len(range(i * i, bound + 1, i)))
        _SMALL_PRIMES = [i for i in range(bound + 1) if sieve[i]]
    return _SMALL_PRIMES


def trial_divide(n, bound=100000):
    """ Returns (primes below bound dividing n, with multiplicity, the
    rest of n).
    >>> trial_divide(2**3 * 3 * 1000003)
    ([2, 2, 2, 3], 1000003)
    """
    found = []
    for p in small_primes(bound):
        if p * p > n:
            break
        while n % p == 0:
            found.append(p)
            n //= p
    if 1 < n <= bound:
        found.append(n)
        n = 1
    return found, n


def _strong_probable_prime(n, a):
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def _jacobi(a, n):
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _strong_lucas_probable_prime(n):
    """ Strong Lucas test with Selfridge's parameters (method A). """
    if math.isqrt(n) ** 2 == n:
        return False
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0 and abs(D) != n:
            return False
        D = -D - 2 if D > 0 else -D + 2
    P, Q = 1, (1 - D) // 4
    d, s = n + 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # U_d, V_d, Q^d by the binary method, left to right
    U, V, Qk = 1, P, Q % n
    inv2 = (n + 1) // 2
    for bit in bin(d)[3:]:
        U, V = U * V % n, (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            U, V = (P * U + V) * inv2 % n, (D * U + P * V) * inv2 % n
            Qk = Qk * Q % n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def is_probable_prime(n):
    """ Baillie-PSW: no composite is known to pass it.
    >>> [n for n in range(90) if is_probable_prime(n)][-5:]
    [71, 73, 79, 83, 89]
    >>> is_probable_prime(3215031751), is_probable_prime(2**127 - 1)
    (False, True)
    """
    if n < 2:
        return False
    for p in small_primes(1000)[:30]:
        if n % p == 0:
            return n == p
    return _strong_probable_prime(n, 2) and _strong_lucas_probable_prime(n)


# Miller-Rabin with the first 13 primes as bases is a proof below this
# bound (Sorenson and Webster, 2015).
DETERMINISTIC_MR_BOUND = 3317044064679887385961981


def is_proven_prime_small(n):
    """ A proof of primality for n < DETERMINISTIC_MR_BOUND.
    >>> is_proven_prime_small(1000003), is_proven_prime_small(3215031751)
    (True, False)
    """
    assert n < DETERMINISTIC_MR_BOUND
    if n < 2:
        return False
    bases = small_primes(50)[:13]
    for p in bases:
        if n % p == 0:
            return n == p
    return all(_strong_probable_prime(n, a) for a in bases)


def iroot(n, k):
    """ floor(n^(1/k)).
    >>> iroot(10**30, 3), iroot(10**30 - 1, 3)
    (10000000000, 9999999999)
    """
    if n < 2:
        return n
    x = 1 << (n.bit_length() // k + 1)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def perfect_power(n, smallest_root=100000):
    """ (r, k) with n = r^k, k > 1 largest, or None. Every prime factor of
    n is assumed to be >= smallest_root (trial division was done).
    >>> perfect_power(1000003**6)
    (1000003, 6)
    >>> perfect_power(1000003**2 * 1000033) is None
    True
    """
    best = None
    kmax = max(2, n.bit_length() // max(1, smallest_root.bit_length() - 1))
    for k in small_primes(1000):
        if k > kmax:
            break
        r = iroot(n, k)
        if r ** k == n:
            best = (r, k)
            sub = perfect_power(r, smallest_root)
            if sub:
                best = (sub[0], sub[1] * k)
            break
    return best


# ----------------------------------------------------------------------
# ECM's chance of success, as GMP-ECM estimates it: the group order of a
# curve of Suyama's parametrization behaves like a random integer of the
# size of p / exp(3.134) (its known factors 12 and above); a curve finds
# p when that integer is B1-smooth but for at most one prime up to B2.
# Checked against the GPU on a 20-digit factor (10^19.53; B1 = 10^4,
# B2 = 5 10^5; 47232 curves): stage 1 0.00116 per curve measured, 0.00123
# here; with stage 2 0.0087 measured, 0.0097 here.

_RHO_STEP = 0.001
_RHO = None


_RHO_MAX_U = 60


def dickman_rho(u):
    """ Dickman's rho, from u rho(u) = the integral of rho over [u-1, u]
    (trapezoids of width 0.001). Only positive terms are added, so the
    relative error stays small where rho is tiny (the form
    rho'(u) = -rho(u-1)/u subtracts, and went negative from u = 9 on).
    Known values: rho(10) = 2.77001e-11, rho(20) = 2.46176e-29.
    >>> round(dickman_rho(2), 6), round(dickman_rho(3), 6)
    (0.306853, 0.048608)
    >>> abs(dickman_rho(10) / 2.77001e-11 - 1) < 1e-4
    True
    >>> abs(dickman_rho(20) / 2.46176e-29 - 1) < 1e-4
    True
    >>> 0 < dickman_rho(59) < dickman_rho(58)
    True
    """
    global _RHO
    if u <= 1:
        return 1.0
    if _RHO is None:
        h = _RHO_STEP
        k = int(round(1 / h))
        n = int(_RHO_MAX_U / h) + 2
        r = [1.0] * n
        # s: the sum of r[j] for i - k < j < i, kept up to date and
        # recomputed exactly every 50 steps (its update subtracts).
        s = math.fsum(r[2:k + 1])
        for i in range(k + 1, n):
            if i % 50 == 0:
                s = math.fsum(r[i - k + 1:i])
            r[i] = h * (0.5 * r[i - k] + s) / ((i - 0.5) * h)
            s += r[i] - r[i - k + 1]
        _RHO = r
    x = u / _RHO_STEP
    i = int(x)
    if i + 1 >= len(_RHO):
        return 0.0
    f = x - i
    return _RHO[i] * (1 - f) + _RHO[i + 1] * f


SUYAMA_EXTRA_SMOOTHNESS = 3.134


def ecm_probability(digits, b1, b2):
    """ The chance that one curve with bounds b1, b2 finds a prime factor
    of `digits` digits (of size 10^(digits - 1/2)).
    >>> round(ecm_probability(20.03, 10000, 500000), 4)
    0.0097
    >>> 0 < ecm_probability(155, 4294967295, 4294967295) < 1e-20
    True
    """
    lx = (digits - 0.5) * math.log(10) - SUYAMA_EXTRA_SMOOTHNESS
    lb1 = math.log(b1)
    u = lx / lb1
    p = dickman_rho(u)
    if b2 > b1:
        s2 = math.log(b2) / lb1
        n = 400
        h = (s2 - 1) / n
        acc = 0.0
        for i in range(n + 1):
            s = 1 + i * h
            w = 0.5 if i in (0, n) else 1.0
            acc += w * dickman_rho(u - s) / s
        p += acc * h
    return p


# The B1 of GMP-ECM's table for factors of 15, 20, ... 70 digits (B1 must
# stay below 2^32 for libgmpecmfft).
ECM_LEVELS = [(15, 2000), (20, 11000), (25, 50000), (30, 250000),
              (35, 1000000), (40, 3000000), (45, 11000000), (50, 43000000),
              (55, 110000000), (60, 260000000), (65, 850000000),
              (70, 2900000000)]


def default_b2(b1):
    """ libgmpecmfft's best ratios: 100 B1 below B1 = 50000, then 50 B1. """
    return min(b1 * (100 if b1 < 50000 else 50), 2 ** 32 - 1)


def expected_curves(digits, b1, b2):
    """
    >>> expected_curves(45, 11000000, 550000000)
    11199
    """
    p = ecm_probability(digits, b1, b2)
    if p <= 0:
        raise ValueError("ECM cannot be expected to find a %g-digit factor"
                         " with B1 = %d" % (digits, b1))
    return int(math.ceil(1 / p))


# ----------------------------------------------------------------------
# Checking an ECPP certificate (the format of gmpecpp/ecpp_prove).

class _NotInvertible(Exception):
    pass


def _inverse(x, n):
    x %= n
    if math.gcd(x, n) != 1:
        raise _NotInvertible()
    return pow(x, -1, n)


def _ec_add(P, Q, a, n):
    """ Affine addition on y^2 = x^3 + a x + b mod n; None is O. Every
    denominator must be invertible mod n, else n is not prime. """
    if P is None:
        return Q
    if Q is None:
        return P
    (x1, y1), (x2, y2) = P, Q
    if (x1 - x2) % n == 0:
        if (y1 + y2) % n == 0:
            return None
        if (y1 - y2) % n != 0:
            raise _NotInvertible()
        lam = (3 * x1 * x1 + a) * _inverse(2 * y1, n) % n
    else:
        lam = (y2 - y1) * _inverse(x2 - x1, n) % n
    x3 = (lam * lam - x1 - x2) % n
    return (x3, (lam * (x1 - x3) - y1) % n)


def _ec_mul(k, P, a, n):
    R = None
    for bit in bin(k)[2:]:
        R = _ec_add(R, R, a, n)
        if bit == "1":
            R = _ec_add(R, P, a, n)
    return R


def _iroot4_ceil(n):
    t = iroot(n, 4)
    return t if t ** 4 == n else t + 1


def parse_certificate(text):
    N = None
    steps = []
    cur = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        vals = rest.split()
        if key == "N":
            N = int(vals[0])
        elif key == "step":
            cur = {}
            steps.append(cur)
        elif key in ("n", "a", "b", "m", "q", "D"):
            cur[key] = int(vals[0])
        elif key in ("P", "P2"):
            cur[key] = (int(vals[0]), int(vals[1]))
    return N, steps


def verify_certificate(text, N):
    """ Checks an ECPP certificate of N. Returns (True, steps) or (False,
    reason). Each step: n coprime to 6, a curve that is not singular mod
    n, P on it, P2 = [m/q]P != O and [q]P2 = O with all the denominators
    invertible, q | m, q > (n^(1/4) + 1)^2 (checked as q > (t + 1)^2 with
    t = ceil(n^(1/4))): then n is prime if q is (Goldwasser-Kilian,
    Atkin-Morain). The next step's n is q; the last q, below 3.3e24, is
    proven by deterministic Miller-Rabin.
    """
    try:
        cN, steps = parse_certificate(text)
    except (ValueError, KeyError, IndexError, AttributeError) as e:
        return False, "unreadable certificate (%s)" % e
    if cN != N:
        return False, "the certificate is for another number"
    n = N
    for i, s in enumerate(steps):
        try:
            if s["n"] != n:
                return False, "step %d: n is not the previous q" % (i + 1)
            a, b, m, q = s["a"], s["b"], s["m"], s["q"]
            P, P2 = s["P"], s["P2"]
        except KeyError as e:
            return False, "step %d: no %s" % (i + 1, e)
        if math.gcd(n, 6) != 1:
            return False, "step %d: n not coprime to 6" % (i + 1)
        if math.gcd((4 * a ** 3 + 27 * b ** 2) % n, n) != 1:
            return False, "step %d: singular curve" % (i + 1)
        x, y = P
        if (y * y - (x ** 3 + a * x + b)) % n != 0:
            return False, "step %d: P is not on the curve" % (i + 1)
        if q <= 1 or m % q != 0:
            return False, "step %d: q does not divide m" % (i + 1)
        t = _iroot4_ceil(n)
        if q <= (t + 1) ** 2:
            return False, "step %d: q too small" % (i + 1)
        try:
            R = _ec_mul(m // q, (x % n, y % n), a, n)
            if R is None:
                return False, "step %d: [m/q]P is O" % (i + 1)
            if R != (P2[0] % n, P2[1] % n):
                return False, "step %d: [m/q]P is not P2" % (i + 1)
            if _ec_mul(q, R, a, n) is not None:
                return False, "step %d: [q]P2 is not O" % (i + 1)
        except _NotInvertible:
            return False, "step %d: a denominator not invertible" % (i + 1)
        n = q
    if n >= DETERMINISTIC_MR_BOUND:
        return False, "the last q is too large for Miller-Rabin"
    if not is_proven_prime_small(n):
        return False, "the last q is not prime"
    return True, len(steps)


# ----------------------------------------------------------------------

class NoNFSNeeded(Exception):
    """ ECM settled everything (or ecm_only, or a number too large for
    the parameter files): no NFS run. """

    def __init__(self, primes, composite, reason):
        super().__init__(reason)
        self.primes = primes
        self.composite = composite
        self.reason = reason


class EcmError(Exception):
    pass


def _digits(n):
    return len(str(n))


def _label(n):
    return "%s%d" % ("p" if is_probable_prime(n) else "c", _digits(n))


class GmpEcppStage:
    def __init__(self, bindir, datadir):
        self.logger = logging.getLogger("ECM")
        self.ecpp_logger = logging.getLogger("ECPP")
        self.datadir = datadir
        self.bindir = bindir
        self.ecm_bin = os.path.join(bindir, "gmpecpp", "ecm_gpu")
        self.ecpp_bin = os.path.join(bindir, "gmpecpp", "ecpp_prove")
        if not os.access(self.ecm_bin, os.X_OK):
            self.ecm_bin = None
        if not os.access(self.ecpp_bin, os.X_OK):
            self.ecpp_bin = None
        self.original_n = None
        self.prefactors = []
        self.ran = False

    # ------------------------------------------------------------------
    # before NFS

    @staticmethod
    def read_settings(toplevel):
        from cadofactor import cadoparams
        p = cadoparams.Parameters()
        if toplevel.args.parameters:
            p.readfile(toplevel.args.parameters)
        p.readparams(toplevel.args.options)
        return p

    def before_nfs(self, toplevel):
        """ Called by toplevel.get_cooked_parameters once N is known (an N
        given on the command line, for a factorization). May lower
        toplevel.args.N to what ECM leaves, or raise NoNFSNeeded. """
        from cadofactor.cadoutils import Computation
        if toplevel.args.N is None \
                or toplevel.args.computation != Computation.FACT:
            return
        N = int(toplevel.args.N)
        if N < 2:
            return
        p = self.read_settings(toplevel)
        mode = str(p.get_or_set_default("gmpecpp.ecm", "auto")).lower()
        min_digits = p.get_or_set_default("gmpecpp.ecm_min_digits", 100)
        if mode in ("0", "no", "off", "false"):
            return
        if mode == "auto" and _digits(N) < min_digits:
            return
        if self.ecm_bin is None:
            if mode != "auto":
                self.logger.warning("gmpecpp.ecm=%s but ecm_gpu was not"
                                    " built (gmpecpp/README.md)", mode)
            return

        workdir = toplevel.args.workdir
        for opt in toplevel.args.options:
            m = re.match(r"^tasks\.workdir=(.+)$", opt)
            if m:
                workdir = m.group(1)
        cache = os.path.join(workdir, "gmpecpp-ecm.json") if workdir \
            else None
        result = None
        if cache and os.path.exists(cache):
            try:
                with open(cache) as f:
                    saved = json.load(f)
                if int(saved["N"]) == N:
                    result = ([int(x) for x in saved["primes"]],
                              [int(x) for x in saved["composites"]])
                    self.logger.info("ECM results of an earlier run"
                                     " (%s): %s", cache,
                                     " ".join(_label(x) for x in
                                              result[0] + result[1]))
            except (OSError, ValueError, KeyError):
                result = None
        if result is None:
            result = self.run_ecm(N, p)
            if cache:
                os.makedirs(workdir, exist_ok=True)
                with open(cache, "w") as f:
                    json.dump({"N": str(N),
                               "primes": [str(x) for x in result[0]],
                               "composites": [str(x) for x in result[1]]},
                              f)
        primes, composites = result
        self.original_n = N
        self.prefactors = sorted(primes)
        self.ran = True

        composite = 1
        for c in composites:
            composite *= c
        if composite == 1:
            raise NoNFSNeeded(self.prefactors, None, "ECM found every"
                              " factor")
        ecm_only = p.get_or_set_default("gmpecpp.ecm_only", False)
        if ecm_only:
            raise NoNFSNeeded(self.prefactors, composite,
                              "gmpecpp.ecm_only is set")
        if not toplevel.args.parameters:
            largest = self._largest_parameter_file()
            slack = 3 if _digits(composite) < 200 else 5
            if largest and _digits(composite) > largest + slack:
                raise NoNFSNeeded(self.prefactors, composite,
                                  "the c%d cofactor is larger than any"
                                  " parameter file (c%d)"
                                  % (_digits(composite), largest))
        if composite != N:
            self.logger.info("NFS on the c%d cofactor (N had %d digits;"
                             " ECM found %s)", _digits(composite),
                             _digits(N), " ".join(str(x) for x in primes))
        toplevel.args.N = composite

    def _largest_parameter_file(self):
        try:
            sizes = [int(m.group(1)) for m in
                     (re.match(r"^params\.c(\d+)$", f) for f in
                      os.listdir(os.path.join(self.datadir, "factor")))
                     if m]
        except OSError:
            return None
        return max(sizes) if sizes else None

    def _ecm_command(self, p):
        hosts = str(p.get_or_set_default("gmpecpp.ecm_hosts", ""))
        hostfile = str(p.get_or_set_default("gmpecpp.ecm_hostfile", ""))
        if not hosts and not hostfile:
            return [self.ecm_bin]
        info = subprocess.run([self.ecm_bin, "-info"], capture_output=True,
                              text=True)
        if "mpi 1" not in info.stdout:
            raise EcmError("gmpecpp.ecm_hosts/ecm_hostfile need an MPI"
                           " build (MPI=1 make cmake; make)")
        mpiexec = str(p.get_or_set_default("gmpecpp.ecm_mpiexec", ""))
        if not mpiexec:
            mpiexec = self._build_mpiexec() or "mpiexec"
        if hosts:
            nodes = [h for h in hosts.split(",") if h]
            where = ["--host", ",".join(h + ":1" for h in nodes)]
        else:
            with open(hostfile) as f:
                nodes = sorted({line.split()[0] for line in f
                                if line.strip() and
                                not line.lstrip().startswith("#")})
            where = ["--hostfile", hostfile]
        extra = str(p.get_or_set_default("gmpecpp.ecm_mpi_args", "")).split()
        # one rank per node, which uses all the node's GPUs; no binding,
        # or the rank's OpenMP threads would share one core
        return [mpiexec, "-n", str(len(nodes))] + where + \
            ["--map-by", "ppr:1:node", "--bind-to", "none"] + extra + \
            [self.ecm_bin]

    def _build_mpiexec(self):
        try:
            with open(os.path.join(self.bindir, "cado_mpi_config.h")) as f:
                m = re.search(r'#define\s+MPIEXEC\s+"([^"]+)"', f.read())
            return m.group(1) if m else None
        except OSError:
            return None

    def _ecm_gpu(self, command, n, b1, b2, curves, seed, seconds):
        cmd = command + ["-b1", str(b1), "-b2", str(b2), "-c", str(curves),
                         "-s", str(seed)]
        if seconds is not None:
            cmd += ["-T", "%.1f" % max(1.0, seconds)]
        cmd += ["-"]
        self.logger.debug("Running %s", " ".join(cmd))
        r = subprocess.run(cmd, input=str(n) + "\n", capture_output=True,
                           text=True)
        out = {}
        for line in r.stdout.splitlines():
            key, _, val = line.partition(" ")
            out[key] = val.strip()
        if r.returncode not in (0, 1) or "curves" not in out:
            raise EcmError("ecm_gpu failed (exit %d): %s" %
                           (r.returncode, r.stderr.strip()[-500:]))
        factor = int(out["factor"]) if "factor" in out else None
        if factor is not None and not (1 < factor < n and n % factor == 0):
            raise EcmError("ecm_gpu returned %s, not a factor" % factor)
        return (factor, int(out["curves"]), int(out["next_seed"]),
                float(out.get("seconds", 0)))

    def run_ecm(self, N, p):
        """ Returns (primes, composites) whose product is N. """
        start = time.time()
        ratio = float(p.get_or_set_default("gmpecpp.ecm_ratio", 0.27))
        forced = int(p.get_or_set_default("gmpecpp.ecm_digits", 0))
        scale = float(p.get_or_set_default("gmpecpp.ecm_curves_scale", 1.0))
        limit = float(p.get_or_set_default("gmpecpp.ecm_time", 0.0))
        seed = int(p.get_or_set_default("gmpecpp.ecm_seed", 1))
        command = self._ecm_command(p)

        def target(n, split):
            t = forced or min(70, max(15,
                                     int(5 * round(ratio * _digits(n) / 5))))
            if split:
                # a composite that ECM itself found (two primes caught by
                # one curve): its smaller prime has at most half its
                # digits, so go that far to split it
                t = max(t, min(70, 5 * math.ceil(_digits(n) / 2 / 5)))
            return t

        primes, rest = trial_divide(N)
        if primes:
            self.logger.info("Trial division: %s",
                             " ".join(str(x) for x in primes))
        # (number, level index, curves done at that level, found by ECM)
        work = [(rest, 0, 0, False)] if rest > 1 else []
        left = []
        while work:
            n, level, done, split = work.pop()
            if is_probable_prime(n):
                primes.append(n)
                continue
            pp = perfect_power(n)
            if pp:
                r, k = pp
                self.logger.info("c%d is the %d-th power of a c%d",
                                 _digits(n), k, _digits(r))
                work.extend([(r, level, done, split)] * k)
                continue
            found = None
            while level < len(ECM_LEVELS) and \
                    ECM_LEVELS[level][0] <= target(n, split):
                digits, b1 = ECM_LEVELS[level]
                b2 = default_b2(b1)
                need = int(math.ceil(expected_curves(digits, b1, b2) * scale))
                t0 = time.time()
                curves_before = done
                # curves of this number that found nothing: a batch that
                # found a factor returns one, though other curves of it
                # may have found other primes, so it does not count for
                # the cofactor
                clean = done
                while done < need:
                    seconds = None
                    if limit > 0:
                        seconds = limit - (time.time() - start)
                        if seconds <= 0:
                            break
                    found, c, seed, _ = self._ecm_gpu(
                        command, n, b1, b2, need - done, seed, seconds)
                    done += c
                    if not found:
                        clean = done
                    if found or (limit > 0 and
                                 time.time() - start >= limit):
                        break
                if done > curves_before:
                    self.logger.info(
                        "c%d, t%d (B1=%d, B2=%d, %d expected curves): %d"
                        " curves in %.1f s%s", _digits(n), digits, b1, b2,
                        need, done - curves_before, time.time() - t0,
                        ", factor %s" % found if found else "")
                if found:
                    break
                if limit > 0 and time.time() - start >= limit:
                    self.logger.info("gmpecpp.ecm_time reached")
                    break
                level, done = level + 1, 0
            if found:
                self.logger.info("%s = %s x %s", _label(n),
                                 _label(found), _label(n // found))
                # the cofactor has had the curves that found nothing; the
                # factor found has not been split by them (they caught all
                # its primes), so it starts its level again
                work.append((n // found, level, clean, split))
                work.append((found, level, 0, True))
            else:
                left.append(n)
                if limit > 0 and time.time() - start >= limit:
                    # no time left for the others either
                    left.extend(w[0] for w in work)
                    work = []
        self.logger.info("ECM done in %.1f s: %s", time.time() - start,
                         " ".join(_label(x) for x in sorted(primes) + left)
                         or "1")
        return sorted(primes), left

    # ------------------------------------------------------------------
    # recording, for the parameter snapshot

    def record(self, parameters):
        """ After the parameters are cooked: mark our keys used, and keep
        what ECM found in the parameters (and so in the snapshot, for a
        resumed run). """
        for key, default in (("ecm", "auto"), ("ecm_min_digits", 100),
                             ("ecm_digits", 0), ("ecm_ratio", 0.27),
                             ("ecm_curves_scale", 1.0), ("ecm_time", 0.0),
                             ("ecm_only", False), ("ecm_seed", 1),
                             ("ecm_hosts", ""), ("ecm_hostfile", ""),
                             ("ecm_mpiexec", ""), ("ecm_mpi_args", ""),
                             ("ecpp", "auto"), ("ecpp_maxdigits", 500),
                             ("ecpp_certdir", ""), ("ecpp_threads", 4),
                             ("original_n", ""), ("prefactors", "")):
            parameters.get_or_set_default("gmpecpp." + key, default)
        if self.ran:
            parameters.set_simple("gmpecpp.original_n", str(self.original_n))
            parameters.set_simple("gmpecpp.prefactors",
                                  ",".join(str(x) for x in self.prefactors))
            parameters.get_or_set_default("gmpecpp.original_n")
            parameters.get_or_set_default("gmpecpp.prefactors")
        else:
            on = str(parameters.get_or_set_default("gmpecpp.original_n", ""))
            pf = str(parameters.get_or_set_default("gmpecpp.prefactors", ""))
            if on:
                # a resumed run: ECM ran before
                self.original_n = int(on)
                self.prefactors = [int(x) for x in pf.split(",") if x]
                self.ran = True

    # ------------------------------------------------------------------
    # after NFS

    def complete(self, nfs_factors, parameters=None, workdir=None,
                 name=None):
        """ The factorization of the original N: what ECM found and what
        NFS found, each prime proven (when possible). Returns the factors
        as strings, sorted, with multiplicity. """
        factors = [int(x) for x in nfs_factors] + list(self.prefactors)
        if self.ran:
            prod = 1
            for x in factors:
                prod *= x
            assert prod == self.original_n, "the factors do not multiply" \
                " to N"
        factors.sort()
        self.certify(sorted(set(factors)), parameters, workdir, name)
        return [str(x) for x in factors]

    def certify(self, primes, p, workdir=None, name=None):
        get = (lambda k, d: p.get_or_set_default("gmpecpp." + k, d)) \
            if p is not None else (lambda k, d: d)
        mode = str(get("ecpp", "auto")).lower()
        if mode in ("0", "no", "off", "false"):
            return
        maxdigits = int(get("ecpp_maxdigits", 500))
        threads = int(get("ecpp_threads", 4))
        certdir = str(get("ecpp_certdir", ""))
        if not certdir and workdir:
            certdir = os.path.join(workdir, (name or "N") + ".ecpp")
        keep = bool(certdir)
        tmp = None
        if not keep:
            tmp = tempfile.TemporaryDirectory(prefix="cado-ecpp-")
            certdir = tmp.name
        os.makedirs(certdir, exist_ok=True)

        todo = []
        for q in primes:
            if q < DETERMINISTIC_MR_BOUND:
                if is_proven_prime_small(q):
                    self.ecpp_logger.info("%s: prime (deterministic"
                                          " Miller-Rabin)", q)
                else:
                    self.ecpp_logger.error("%s is NOT prime", q)
            elif _digits(q) > maxdigits:
                self.ecpp_logger.info("p%d: probable prime (BPSW), larger"
                                      " than gmpecpp.ecpp_maxdigits=%d",
                                      _digits(q), maxdigits)
            elif self.ecpp_bin is None:
                if mode != "auto":
                    self.ecpp_logger.warning("ecpp_prove was not built")
                return
            else:
                todo.append(q)
        if not todo:
            if tmp:
                tmp.cleanup()
            return
        gpu = self.ecm_bin is not None
        jobs = max(1, min(len(todo), (os.cpu_count() or 1) // max(1,
                                                                  threads)))

        def prove(q):
            cert = os.path.join(certdir, "p%d-%s.cert" %
                                (_digits(q), str(q)[:24]))
            cmd = [self.ecpp_bin, "-t", str(threads), "-o", cert]
            if gpu:
                cmd.append("-gpu")
            cmd.append("-")
            t0 = time.time()
            r = subprocess.run(cmd, input=str(q) + "\n",
                               capture_output=True, text=True)
            return q, cert, r, time.time() - t0

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for q, cert, r, dt in pool.map(prove, todo):
                status = re.search(r"^status (\S+)", r.stdout, re.M)
                status = status.group(1) if status else "error"
                if r.returncode == 0 and status == "proven":
                    with open(cert) as f:
                        ok, info = verify_certificate(f.read(), q)
                    if ok:
                        self.ecpp_logger.info(
                            "p%d: prime, ECPP certificate of %d steps in"
                            " %.1f s, checked%s", _digits(q), info, dt,
                            (" (%s)" % cert) if keep else "")
                    else:
                        self.ecpp_logger.error(
                            "p%d: the ECPP certificate does NOT check: %s"
                            " (%s)", _digits(q), info, cert)
                elif status == "composite":
                    self.ecpp_logger.error("p%d is NOT prime (ECPP): %s",
                                           _digits(q), q)
                else:
                    self.ecpp_logger.warning(
                        "p%d: no ECPP proof (%s), probable prime (BPSW)",
                        _digits(q), status if status != "error"
                        else r.stderr.strip()[-300:])
        if tmp:
            tmp.cleanup()


if __name__ == "__main__":
    import doctest
    doctest.testmod()
