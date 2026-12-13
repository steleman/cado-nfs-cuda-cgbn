#!/usr/bin/env python3
"""Three-point (c140, c160, c180; the c180 point is the measured c180r6 run) extrapolation of GPU NFS to RSA-1024 and RSA-2048
on dual-Xeon servers with 8 TB RAM and 8x RTX PRO 6000 / B200 / H200.
All production figures are model estimates from measurements on one RTX PRO 4500."""
import math, json, sys

def L(bits, c=(64/9)**(1/3)):
    lnN = bits*math.log(2)
    return math.exp(c*lnN**(1/3)*math.log(lnN)**(2/3))

BITS = {'c140': 465, 'c160': 532, 'c180': 597, 'RSA-1024': 1024, 'RSA-2048': 2048}
Lr = {k: L(b) for k, b in BITS.items()}
YEAR = 365.25*86400

# --- measured sieving, dev box, in GPU-seconds (GPU siever alone) ---
# c140r6: tuned params.c140, no CPU clients; c160r6: tuned, CPU clients made 8.9% -> GPU-only = wall/(1-0.089)
# c180: measured, c180r6 (round-4 sweep winner: I=14, stock lim, 2LP mfb 62/64, qmin 15M, q up to 428M; 3 CPU clients
# of 8 threads). Sieving span 277,517 s in two parts (stopped and resumed), 315.27M raw relations, of which the CPU
# clients found 8.86%. GPU-only seconds = all relations / GPU rate.
#   upper value: as run, 84.6 h. 88.9% of it ran with one las per workunit (gap of 2.34 s per workunit).
#   lower value: today's code, 75.8 h: the 12,823 GPU workunits of the first part at the gap measured after the
#                resume with the persistent las (0.11 s), and without the 314 s the GPU waited for a filtering pass.
# The sweep estimate this replaces was 50.8-58.8 h: the 2LP run needed 315M raw relations, not 269M.
KERNELS_0164 = 0.780

C180R6 = dict(span=277517, gpu_rels=287324025, cpu_rels=27948355, gpu_wus_part1=12823, gap_old=2.34, gap_new=0.11,
              gpu_idle=314, rows=19760737, row_weight=170.2, krylov_s=36625.49, mksol_s=18310.81,
              products=309248+154624, lingen_s=217.24, filter_s=952, sqrt_s=919.7+74.6)
_r6 = C180R6
_rels = _r6['gpu_rels'] + _r6['cpu_rels']
_gpu_s_today = _r6['span'] - _r6['gpu_wus_part1']*(_r6['gap_old']-_r6['gap_new']) - _r6['gpu_idle']
SIEVE_R6 = {'c140': (1974, 1974), 'c160': (16961/(1-0.089),)*2,
            'c180': (_rels/(_r6['gpu_rels']/_gpu_s_today), _rels/(_r6['gpu_rels']/_r6['span']))}
SIEVE = {'c140': (1858, 1858), 'c160': (14801, 14801),
         'c180': (KERNELS_0164*_rels/(_r6['gpu_rels']/_gpu_s_today), KERNELS_0164*_rels/(_r6['gpu_rels']/_r6['span']))}
SIEVE_C180_SWEEP = (50.8*3600, 58.8*3600)           # the estimate used before c180r6
SIEVE_C180_MEAS_UNTUNED = 338298/(1-0.166)          # c180r4, stock params, GPU-only equivalent
def slope(a, b, va, vb): return math.log(vb/va)/math.log(Lr[b]/Lr[a])
E_140_160 = slope('c140', 'c160', SIEVE['c140'][0], SIEVE['c160'][0])
E_160_180 = (slope('c160', 'c180', SIEVE['c160'][0], SIEVE['c180'][0]), slope('c160', 'c180', SIEVE['c160'][0], SIEVE['c180'][1]))
# three-point least-squares slope (mid c180)
xs = [math.log(Lr[k]) for k in ('c140', 'c160', 'c180')]
ys = [math.log(SIEVE['c140'][0]), math.log(SIEVE['c160'][0]), math.log(math.sqrt(SIEVE['c180'][0]*SIEVE['c180'][1]))]
mx, my = sum(xs)/3, sum(ys)/3
E_FIT = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
# Anchored at c180. Lower exponent: theory 1. The three measured points agree with it: c140->c180 chord 0.947-0.969,
# least-squares fit 0.944-0.965 (standard error 0.10-0.11). Upper exponent 1.03: a small allowance above the fit.
# The two local slopes (c140->c160 0.788, c160->c180 1.123-1.170) scatter around the fit and are not used: the steeper
# one over the distance to RSA-1024 would be a factor 5 - 9. Cross-check: the sieving of RSA-260 (3,813 B200-days,
# another GPU cado-nfs) against this c180 anchor is an exponent of 0.91-0.92 by SM count, 1.12-1.13 if bandwidth-bound.
E_RANGE = (1.00, 1.03)

# --- code after c180r6 (measured on the dev box, not a new c180 run) ---
# Siever kernels of patch 0164: steady-state persistent las at the c180r6 parameters (Machine,8,4, two timed ranges
# of 25,000 special-q, identical relations), old/new seconds at q = 15M, 56.9M, 110.75M, 215.7M, 420M:
# 33.32/28.43, 30.42/24.88, 29.48/22.76, 28.28/22.03, 27.48/20.83 (ratios 0.853, 0.818, 0.772, 0.779, 0.758).
# Integrated over c180r6's special-q range 15M-428M (log-q interpolation): 65.9 h -> 51.4 h, a factor 0.780.
# (The -26.6% of the commit is the benchmark at q = 100M. The one-shot samples of sweep4.py, which include the
# las start-up, give 0.807 for this configuration: 48 samples, same unique relations.)

# lingen of patch 0166 on c180r6's own input (A0-128.0-309248, m = n = 128): 156.3 s (two runs: 156.25, 156.47),
# output identical; it took 217.24 s in the run.
LINGEN_0166_S = 156.36

def dev_gpu_seconds(target):
    r = Lr[target]/Lr['c180']
    # return (KERNELS_0164*SIEVE['c180'][0]*r**E_RANGE[0], KERNELS_0164*SIEVE['c180'][1]*r**E_RANGE[1])
    return (SIEVE['c180'][0]*r**E_RANGE[0], SIEVE['c180'][1]*r**E_RANGE[1])

# --- servers: sieving rate in dev-GPU units; GPU part and CPU-client part separately ---
# dev CPU clients (24 threads of the i9) at c180r6, in units of the dev GPU: 0.087 with the code of the run and the
# persistent las, 0.068 with the kernels of patch 0164 (the unit, the dev GPU, became faster; the CPU siever did not)
# (c180r4, stock parameters: 0.199; the GPU gained more from the tuned parameters than the CPU siever did).
CPU_UNIT = KERNELS_0164*(_r6['cpu_rels']/_r6['span'])/(_r6['gpu_rels']/_gpu_s_today)
# Xeon server: ~256 threads, GPU las ~2 threads per GPU -> ~240 threads for CPU clients, at ~0.8 of an i9 thread.
CPU_SERVER = 240*0.8/24*CPU_UNIT
GPU_SERVER = {'RTX PRO 6000': 8*188/82, 'B200': 8*148/82, 'H200': 8*132/82,
              'B200 (bw-bound)': 8*148/82*0 + 82.5, 'H200 (bw-bound)': 49.1}
SERVERS = {k: v + CPU_SERVER for k, v in GPU_SERVER.items()}

# --- linear algebra ---
# dev rate from c180r6: 463,872 products (krylov + mksol) of W = 19.76M x 170.2 = 3.363e9 entries in 54,936 s
# (c180r4: 503,808 products of 3.694e9 entries in 65,578 s, the same rate within 0.1%)
C180_ROWS, C180_ROW_WEIGHT = _r6['rows'], _r6['row_weight']
DEV_RATE = _r6['products']*C180_ROWS*C180_ROW_WEIGHT/(_r6['krylov_s']+_r6['mksol_s'])
LA_RATE = {'RTX PRO 6000': DEV_RATE*1.79/0.896, 'B200': DEV_RATE*8.0/0.896, 'H200': DEV_RATE*4.8/0.896}
NET_BW = 50e9          # 400 Gb/s per GPU between servers
RSA260_FACTOR = 6.0    # RSA-260's LA scaled by rows^2 is ~6x our compute model (99-446 vs 15-75 B200-years)
def matrix(target):
    s = math.sqrt(Lr[target]/Lr['c180'])
    rows = (6.56e8*math.sqrt(Lr[target]/L(862)), C180_ROWS*s)     # from RSA-260 / from c180r6
    W = (rows[0]*150, rows[1]*C180_ROW_WEIGHT)
    return rows, W

OS = [(0, 1.000, 1.000), (10, 1.098, 0.716), (22, 1.216, 0.541), (33, 1.332, 0.442), (45, 1.450, 0.379), (52, 1.519, 0.351)]
OS_ROWS = {0: 1.0, 10: 0.847, 22: 0.738, 33: 0.668, 45: 0.617, 52: 0.595}

S_MAX, G_SEQ_MAX = 16, 1024
SERIAL_SPEEDUP = 3     # production server vs the dev box, for filtering, lingen and the square root
def lingen_time(N, s, G):
    # c180r6's input: 156 s for 19.76M rows (GPU lingen of patch 0166, dev box; 217 s in the run). Quasi-linear in the sequence length, N (ln N)^2;
    # s times as many sequences make the matrix polynomial s times wider and s times shorter: s^3/s = s^2.
    # Distributed over an r x r MPI grid of up to s x s eight-GPU servers (P = min(G/8, s^2)); when the
    # cluster has at least s^2 servers, P cancels the s^2 growth (at 400 Gb/s per GPU, the grid allgather
    # volume across all recursion levels is minutes at RSA-1024 and is omitted).
    P = min(max(1.0, G/8), s*s)
    return LINGEN_0166_S*(N/C180_ROWS)*(math.log(N)/math.log(C180_ROWS))**2*s*s/(SERIAL_SPEEDUP*P)

def la_time(N, W, rate, G, s, k):
    P = 3*N/128
    return P*W*k/(G*rate) + P*16*N/(NET_BW*math.sqrt(G*s)) + lingen_time(N, s, G)   # compute (x k) + vector exchange + lingen

def la_best(N, W, rate, gpus, k):
    best = None
    for s in (1, 2, 4, 8, 16):
        G = min(gpus, s*G_SEQ_MAX)
        if G < s: continue
        t = la_time(N, W, rate, G, s, k)
        if best is None or t < best[0]: best = (t, G, s)
    return best

def serial_days(target, f_rel):
    # filtering ~ linear in relations: c180r6 accepted pass 952 s for 315M raw on 32 threads; production server ~3x
    # square root + characters: 994 s in c180r6 (646 s in c180r4; it depends on the number of dependencies tried)
    raw = _rels*math.sqrt(Lr[target]/Lr['c180'])*f_rel
    filt = C180R6['filter_s']*raw/_rels/SERIAL_SPEEDUP
    sqrt_ = C180R6['sqrt_s']*(math.sqrt(Lr[target]/Lr['c180']))**1.1/SERIAL_SPEEDUP
    return (filt+sqrt_)/86400, raw

if __name__ == '__main__':
    R = {}
    print('L ratios vs c180:', {k: f"{Lr[k]/Lr['c180']:.4g}" for k in Lr})
    print(f'sieving exponents: c140->c160 {E_140_160:.3f}, c160->c180 {E_160_180[0]:.3f}-{E_160_180[1]:.3f}, 3-pt fit {E_FIT:.3f}; untuned c180 slope {slope("c160","c180",SIEVE_R6["c160"][0],SIEVE_C180_MEAS_UNTUNED):.3f}')
    print(f'c180 anchor: {SIEVE_R6["c180"][0]:.0f}-{SIEVE_R6["c180"][1]:.0f} dev GPU-s ({SIEVE_R6["c180"][0]/3600:.1f}-{SIEVE_R6["c180"][1]/3600:.1f} h; sweep estimate was {SIEVE_C180_SWEEP[0]/3600:.1f}-{SIEVE_C180_SWEEP[1]/3600:.1f} h); c140->c180 chord {slope("c140","c180",SIEVE["c140"][0],SIEVE["c180"][0]):.3f}-{slope("c140","c180",SIEVE["c140"][0],SIEVE["c180"][1]):.3f}; exponent range {E_RANGE[0]:.3f}-{E_RANGE[1]:.3f}')
    print(f'c180 anchor with the kernels of patch 0164 (x{KERNELS_0164}): {SIEVE["c180"][0]:.0f}-{SIEVE["c180"][1]:.0f} dev GPU-s ({SIEVE["c180"][0]/3600:.1f}-{SIEVE["c180"][1]/3600:.1f} h); CPU unit {CPU_UNIT:.3f}; lingen anchor {LINGEN_0166_S} s (run: {C180R6["lingen_s"]} s)')
    print(f'CPU per server {CPU_SERVER:.2f} dev-GPU; servers', {k: round(v, 1) for k, v in SERVERS.items()})
    print(f'dev LA rate {DEV_RATE:.3g}; LA rates', {k: f'{v:.3g}' for k, v in LA_RATE.items()})
    for tgt in ('RSA-1024', 'RSA-2048'):
        A = dev_gpu_seconds(tgt)
        print(f'\n== {tgt}: dev GPU-years {A[0]/YEAR:.4g}-{A[1]/YEAR:.4g}')
        for g, v in SERVERS.items():
            print(f'  {g:18s} sieving server-years {A[0]/YEAR/v:.4g}-{A[1]/YEAR/v:.4g}  (GPU {GPU_SERVER[g]:.1f} + CPU {CPU_SERVER:.2f} dev-GPU/server; CPU share {CPU_SERVER/v*100:.1f}%)')
        rows, Ws = matrix(tgt)
        print(f'  matrix rows {rows[0]:.3g}-{rows[1]:.3g}, entries {Ws[0]:.3g}-{Ws[1]:.3g}, bytes {4*Ws[0]/1e12:.3g}-{4*Ws[1]/1e12:.3g} TB')
        for g in ('RTX PRO 6000', 'B200', 'H200'):
            ops = (3*rows[0]*Ws[0]/128, 3*rows[1]*Ws[1]/128)
            print(f'  LA compute {g}: {ops[0]/LA_RATE[g]/YEAR:.4g}-{ops[1]/LA_RATE[g]/YEAR:.4g} GPU-years (x{RSA260_FACTOR} RSA-260-calibrated: {RSA260_FACTOR*ops[0]/LA_RATE[g]/YEAR:.4g}-{RSA260_FACTOR*ops[1]/LA_RATE[g]/YEAR:.4g})')
        for g in ('RTX PRO 6000', 'B200', 'H200'):
            for k, kn in ((1, 'model'), (RSA260_FACTOR, 'RSA-260')):
                for rc in (0, 1):
                    f0 = la_best(rows[rc], Ws[rc], LA_RATE[g], S_MAX*G_SEQ_MAX, k)
                    sd = serial_days(tgt, 1.0)[0]
                    print(f'  LA floor {g:12s} {kn:7s} rows {rows[rc]:.2g}: {f0[0]/86400:.4g} d incl. lingen {lingen_time(rows[rc], f0[2], f0[1])/86400:.3g} d (G={f0[1]}, s={f0[2]}), +filter/sqrt {sd:.3g} d')
