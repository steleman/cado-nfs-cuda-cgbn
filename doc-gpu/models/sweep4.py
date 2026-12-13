#!/usr/bin/env python3
"""c180 GPU parameter sweep, round 4: scored on UNIQUE relations.

Lesson of c180r5 (stopped 2026-12-02): the earlier sweep counted raw relations; c180r5 (I=14, 2 large primes,
lim 250M/140M, qmin 15M) had a unique ratio of 0.670 and its first filtering at 255M raw (170.8M unique) collapsed.
Here every sample runs las with -dup over the special-q window [qmin, qmax] the full run would sieve, so it reports
unique relations (validated: 5 such samples over c180r5's window integrate to 0.670, exactly c180r5's measured ratio).

For each configuration and qmin: sample 6 special-q points in the window, integrate unique yield and time until the
unique target g_u*S is reached, and if the end of the window moved by more than 10% re-sample with the new window
(at most 3 passes). Targets in unique relations, S = sum 2^lpb/ln 2^lpb = 293.58M for lpb 31/32:
  three large primes on side 1: g_u = 0.79 (c180r4 accepted at 232.76M unique; refused at 218.45M -> 0.744-0.793)
  two large primes on side 1:   g_u = 0.66 (c160r6 accepted at 187.1M unique = 0.637 with lim 76M/100M; c180r5
                                 collapsed at 170.8M = 0.582; larger lim needs more) -- reported for 0.63-0.70.

Outcome (c180r6, the winner I14-2lp-lim91 at qmin 15M, run in full): filtering was refused at 195.6M unique
(0.666 S) and accepted at 216.3M unique (0.737 S), 315.3M raw, q up to 428M. So g_u for two large primes at I=14
with qmin 15M is about 0.74, above the 0.63-0.70 assumed here, and the sieving took 75.8-84.6 GPU-hours instead of
the 57.0 predicted for 0.66. The ranking of the configurations is not known to change; the hours are too low.

The run that chose the winner (4 December 2026) interpolated the samples linearly in q; integrate() now does it in
log q (see there), which moves the windows, so a new run samples some points again.

Run again on 12 December 2026 with the siever kernels of patch 0164 (CADO_SWEEP_DIR=runs/c180sweep5, 378 samples,
unique relations identical to the first run in all 204 samples whose window is the same): sample times 0.70-0.74 of
the first run's for the four I=15 configurations, 0.79-0.81 for the four I=14 ones. To the same targets:
I14-2lp-lim91 at qmin 15M (c180r6's) 58.3 -> 48.2 GPU-h, the stock parameters at qmin 45M 109.0 -> 80.6, the best line
I14-2lp-lim140 at qmin 45M, 45.1 GPU-h (it was 58.6). The four I14-2lp lines of each lim are within the uncertainty
of g_u (c180r5, lim 140M, collapsed at 0.582 S), so params.c180 keeps c180r6's set. The samples are one-shot las
runs, start-up included; the steady-state ratio of the persistent las is in extrap3.py (0.780 over c180r6's range).

Inputs, not in the repository: the c180 polynomial and one side-1 factor base per (lim1, I), made with makefb.
Set CADO_SWEEP_ROOT (the directory that holds cado-nfs-src and runs/), or edit the paths below. Samples are kept
in samples.csv and reused, so the script can be stopped and started again.
"""
import csv, math, os, subprocess, sys, time

R = os.environ.get('CADO_SWEEP_ROOT', '/src/steleman/programming/cado-nfs')
B = f'{R}/cado-nfs-src/build/{os.uname().nodename}'
LAS = os.environ.get('LAS', f'{B}/sieve/las')
D = os.environ.get('CADO_SWEEP_DIR', f'{R}/runs/c180sweep2')   # samples.csv, logs/, out/
FB = f'{R}/runs/c180sweep/fb'
POLY = f'{R}/runs/c180sweep/c180.poly'
S = 2**31/math.log(2**31) + 2**32/math.log(2**32)
GU = {2: (0.63, 0.66, 0.70), 3: (0.75, 0.79, 0.80)}
QMINS = [15e6, 30e6, 45e6, 70e6]
WIDTH = 25000

# name: (I, lim0, lim1, large primes on side 1, factor base)
CONFIGS = {
    'I15-3lp-lim91 (stock)': (15, 167874892, 91296860, 3, 'roots1.91M.I15.gz'),
    'I15-3lp-lim140':        (15, 250000000, 140000000, 3, 'roots1.140M.I15.gz'),
    'I15-2lp-lim91':         (15, 167874892, 91296860, 2, 'roots1.91M.I15.gz'),
    'I15-2lp-lim140':        (15, 250000000, 140000000, 2, 'roots1.140M.I15.gz'),
    'I14-3lp-lim91':         (14, 167874892, 91296860, 3, 'roots1.91M.I14.gz'),
    'I14-3lp-lim140':        (14, 250000000, 140000000, 3, 'roots1.140M.I14.gz'),
    'I14-2lp-lim91':         (14, 167874892, 91296860, 2, 'roots1.91M.I14.gz'),
    'I14-2lp-lim140 (c180r5)': (14, 250000000, 140000000, 2, 'roots1.140M.I14.gz'),
}

def las_args(cfg):
    I, l0, l1, nlp, fb = cfg
    mfb1, nc1 = (99, 11) if nlp == 3 else (64, 17)
    return ['-I', str(I), '-lim0', str(l0), '-lim1', str(l1), '-lpb0', '31', '-lpb1', '32', '-mfb0', '62',
            '-mfb1', str(mfb1), '-ncurves0', '15', '-ncurves1', str(nc1), '-fb1', f'{FB}/{fb}']

CSV = f'{D}/samples.csv'
def load():
    out = {}
    if os.path.exists(CSV):
        for r in csv.DictReader(open(CSV)):
            out[(r['config'], int(r['qmin']), int(r['qmax']), int(r['q0']))] = r
    return out

def sample(name, cfg, qmin, qmax, q0, cache):
    key = (name, int(qmin), int(qmax), int(q0))
    if key in cache:
        r = cache[key]; return int(r['raw']), int(r['unique']), float(r['elapsed'])
    tag = f'{name.split()[0]}.{int(qmin)}.{int(qmax)}.{int(q0)}'
    err = f'{D}/logs/{tag}.err'
    cmd = [LAS, '-poly', POLY, '-q0', str(int(q0)), '-q1', str(int(q0) + WIDTH)] + las_args(cfg) + \
          ['-dup', '-dup-qmin', f'0,{int(qmin)}', '-dup-qmax', f'0,{int(qmax)}',
           '-out', f'{D}/out/{tag}.gz', '-t', 'Machine,8,4', '-stats-stderr']
    with open(err, 'w') as fe:
        subprocess.run(cmd, stderr=fe, stdout=subprocess.DEVNULL, check=True)
    txt = open(err).read()
    import re
    uniq = int(re.search(r'# Total (\d+) reports', txt).group(1))
    dup = int(re.search(r'# Total number of eliminated duplicates: (\d+)', txt).group(1))
    el = float(re.search(r'# Total elapsed time ([0-9.]+)s', txt).group(1))
    os.remove(f'{D}/out/{tag}.gz')
    new = not os.path.exists(CSV)
    with open(CSV, 'a') as f:
        w = csv.writer(f)
        if new: w.writerow(['config', 'qmin', 'qmax', 'q0', 'raw', 'unique', 'elapsed'])
        w.writerow([name, int(qmin), int(qmax), int(q0), uniq + dup, uniq, el])
    cache[key] = {'raw': uniq + dup, 'unique': uniq, 'elapsed': el}
    return uniq + dup, uniq, el

def integrate(pts, qmin, target):
    """pts: sorted (q, raw, unique, elapsed) per WIDTH; returns q_end, hours, raw total."""
    # interpolation in log q: yield is convex in q, so chords in q overestimate it (c180r6 measured 0.984 of the
    # linear-in-q model, 0.997 of the log-q one over its first 187M of q)
    lg = math.log
    def at(q, k):
        if q <= pts[0][0]: return pts[0][k]
        for a, b in zip(pts, pts[1:]):
            if q <= b[0]:
                t = (lg(q) - lg(a[0])) / (lg(b[0]) - lg(a[0])); return a[k] + t * (b[k] - a[k])
        a, b = pts[-2], pts[-1]; t = (lg(q) - lg(b[0])) / (lg(b[0]) - lg(a[0]))
        return max(b[k] + t * (b[k] - a[k]), 0.5 * b[k])
    q, u, raw, t, dq = qmin, 0.0, 0.0, 0.0, 1e5
    while u < target and q < 5e9:
        u += at(q, 2) * dq / WIDTH; raw += at(q, 1) * dq / WIDTH; t += at(q, 3) * dq / WIDTH; q += dq
    return q, t / 3600, raw

def points(qmin, qmax):
    return [qmin * (qmax / qmin) ** (i / 5) for i in range(6)]

def main():
    os.makedirs(f'{D}/logs', exist_ok=True); os.makedirs(f'{D}/out', exist_ok=True)
    cache = load()
    res = []
    for name, cfg in CONFIGS.items():
        nlp = cfg[3]
        target = GU[nlp][1] * S
        for qmin in QMINS:
            # first window guess from the raw sweeps (rounds 1-3) at a unique ratio of about 0.7
            qmax = {(15, 3): 170e6, (15, 2): 230e6, (14, 3): 330e6, (14, 2): 420e6}[(cfg[0], nlp)] + (qmin - 15e6)
            for p in range(3):
                pts = []
                for q0 in points(qmin, qmax):
                    q0 = round(q0 / WIDTH) * WIDTH
                    raw, uniq, el = sample(name, cfg, qmin, qmax, q0, cache)
                    pts.append((q0, raw, uniq, el))
                pts.sort()
                q_end, hours, raw = integrate(pts, qmin, target)
                if abs(q_end - qmax) / qmax <= 0.10: break
                qmax = round(q_end / 1e6) * 1e6
            rng = [integrate(pts, qmin, g * S)[1] for g in GU[nlp]]
            res.append((name, qmin, q_end, hours, raw, rng, p + 1))
            print(f'{name:26s} qmin {qmin/1e6:4.0f}M  q_end {q_end/1e6:5.0f}M  GPU {hours:6.1f} h '
                  f'(g_u {GU[nlp][0]}-{GU[nlp][2]}: {rng[0]:.1f}-{rng[2]:.1f} h)  raw {raw/1e6:5.1f}M  '
                  f'unique/raw {target/raw:.3f}  passes {p+1}', flush=True)
    best = min(res, key=lambda r: r[3])
    print(f'\nBEST: {best[0]} qmin {best[1]/1e6:.0f}M: {best[3]:.1f} GPU-h to {GU[CONFIGS[best[0]][3]][1]}*S unique, '
          f'q_end {best[2]/1e6:.0f}M, rels_wanted ~{best[4]/1e6:.0f}M raw')
    open(f'{D}/sweep4.done', 'w').write(time.ctime() + '\n')

if __name__ == '__main__':
    main()
