#!/usr/bin/env python3
"""Three-point (c140, c160, c180) extrapolation of GPU NFS to RSA-1024 and RSA-2048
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
# c180: GPU-sweep winner (I=14, lim 250M/140M, 2LP, qmin 15-45M), GPU-only model 50.8-58.8 h (validated on base: q_end 131M)
SIEVE = {'c140': (1974, 1974), 'c160': (16961/(1-0.089),)*2, 'c180': (50.8*3600, 58.8*3600)}
SIEVE_C180_MEAS_UNTUNED = 338298/(1-0.166)          # c180r4, stock params, GPU-only equivalent
def slope(a, b, va, vb): return math.log(vb/va)/math.log(Lr[b]/Lr[a])
E_140_160 = slope('c140', 'c160', SIEVE['c140'][0], SIEVE['c160'][0])
E_160_180 = (slope('c160', 'c180', SIEVE['c160'][0], SIEVE['c180'][0]), slope('c160', 'c180', SIEVE['c160'][0], SIEVE['c180'][1]))
# three-point least-squares slope (mid c180)
xs = [math.log(Lr[k]) for k in ('c140', 'c160', 'c180')]
ys = [math.log(SIEVE['c140'][0]), math.log(SIEVE['c160'][0]), math.log(math.sqrt(SIEVE['c180'][0]*SIEVE['c180'][1]))]
mx, my = sum(xs)/3, sum(ys)/3
E_FIT = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
E_RANGE = (1.00, 1.03)     # anchored at c180; theory 1, local c160->c180 slope 0.97-1.03

def dev_gpu_seconds(target):
    r = Lr[target]/Lr['c180']
    return (SIEVE['c180'][0]*r**E_RANGE[0], SIEVE['c180'][1]*r**E_RANGE[1])

# --- servers: sieving rate in dev-GPU units; GPU part and CPU-client part separately ---
# dev CPU clients (24 threads of the i9) = 0.166/(1-0.166) = 0.199 dev-GPU at c180.
CPU_UNIT = 0.166/(1-0.166)
# Xeon server: ~256 threads, GPU las ~2 threads per GPU -> ~240 threads for CPU clients, at ~0.8 of an i9 thread.
CPU_SERVER = 240*0.8/24*CPU_UNIT
GPU_SERVER = {'RTX PRO 6000': 8*188/82, 'B200': 8*148/82, 'H200': 8*132/82,
              'B200 (bw-bound)': 8*148/82*0 + 82.5, 'H200 (bw-bound)': 49.1}
SERVERS = {k: v + CPU_SERVER for k, v in GPU_SERVER.items()}

# --- linear algebra ---
# dev rate from c180r4: 503,808 products of W = 3.694e9 entries in 65,578 s
DEV_RATE = 503808*3.694e9/65578
LA_RATE = {'RTX PRO 6000': DEV_RATE*1.79/0.896, 'B200': DEV_RATE*8.0/0.896, 'H200': DEV_RATE*4.8/0.896}
NET_BW = 50e9          # 400 Gb/s per GPU between servers
RSA260_FACTOR = 6.0    # RSA-260's LA scaled by rows^2 is ~6x our compute model (99-446 vs 15-75 B200-years)
def matrix(target):
    s = math.sqrt(Lr[target]/Lr['c180'])
    rows = (6.56e8*math.sqrt(Lr[target]/L(862)), 21.49e6*s)     # from RSA-260 / from c180r4
    W = (rows[0]*150, rows[1]*172)
    return rows, W

OS = [(0, 1.000, 1.000), (10, 1.098, 0.716), (22, 1.216, 0.541), (33, 1.332, 0.442), (45, 1.450, 0.379), (52, 1.519, 0.351)]
OS_ROWS = {0: 1.0, 10: 0.847, 22: 0.738, 33: 0.668, 45: 0.617, 52: 0.595}

S_MAX, G_SEQ_MAX = 16, 1024
def la_time(N, W, rate, G, s, k):
    P = 3*N/128
    return P*W*k/(G*rate) + P*16*N/(NET_BW*math.sqrt(G*s))   # compute (x k) + vector exchange

def la_best(N, W, rate, gpus, k):
    best = None
    for s in (1, 2, 4, 8, 16):
        G = min(gpus, s*G_SEQ_MAX)
        if G < s: continue
        t = la_time(N, W, rate, G, s, k)
        if best is None or t < best[0]: best = (t, G, s)
    return best

def serial_days(target, f_rel):
    # filtering ~ linear in relations: c180 accepted pass 1041 s for 283M raw on 32 threads; production server ~3x
    raw = 2.83e8*math.sqrt(Lr[target]/Lr['c180'])*f_rel
    filt = 1041*raw/2.83e8/3
    sqrt_ = 646*(math.sqrt(Lr[target]/Lr['c180']))**1.1/3
    return (filt+sqrt_)/86400, raw

if __name__ == '__main__':
    R = {}
    print('L ratios vs c180:', {k: f"{Lr[k]/Lr['c180']:.4g}" for k in Lr})
    print(f'sieving exponents: c140->c160 {E_140_160:.3f}, c160->c180 {E_160_180[0]:.3f}-{E_160_180[1]:.3f}, 3-pt fit {E_FIT:.3f}; untuned c180 slope {slope("c160","c180",SIEVE["c160"][0],SIEVE_C180_MEAS_UNTUNED):.3f}')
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
                    print(f'  LA floor {g:12s} {kn:7s} rows {rows[rc]:.2g}: {f0[0]/86400:.4g} d (G={f0[1]}, s={f0[2]}), +filter/sqrt {sd:.3g} d')
