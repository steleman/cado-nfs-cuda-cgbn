#!/usr/bin/env python3
"""Server counts for RSA-1024/2048 in 3, 6 and 12 months (sieving + linear algebra with lingen + serial stages),
choosing the over-sieving level measured on the c160. Uses extrap3.py."""
import math, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrap3 import *

GT = ['RTX PRO 6000', 'B200', 'H200', 'B200 (bw-bound)', 'H200 (bw-bound)']
def la_gpu(g): return g.replace(' (bw-bound)', '')
CASES = {'opt': (0, 0, 1.0), 'cons': (1, 1, RSA260_FACTOR)}   # (A index, rows index, LA factor)

def solve(target, g, months, case):
    ai, ri, k = CASES[case]
    A = dev_gpu_seconds(target)[ai]
    rows, Ws = matrix(target)
    T = months/12*YEAR
    best = None; floor_best = math.inf
    for pct, r, m in OS:
        N = rows[ri]*OS_ROWS[pct]; W = Ws[ri]*m/OS_ROWS[pct]
        sd = serial_days(target, r)[0]*86400
        floor = la_best(N, W, LA_RATE[la_gpu(g)], S_MAX*G_SEQ_MAX, k)[0] + sd
        floor_best = min(floor_best, floor)
        if floor >= T: continue
        def total(n): return A*r/(SERVERS[g]*n) + la_best(N, W, LA_RATE[la_gpu(g)], 8*n, k)[0] + sd
        lo, hi = 1.0, 1e20
        if total(hi) > T: continue
        while hi/lo > 1.0005:
            mid = math.sqrt(lo*hi)
            if total(mid) <= T: hi = mid
            else: lo = mid
        n = math.ceil(hi)
        la = la_best(N, W, LA_RATE[la_gpu(g)], 8*n, k)
        cand = (n, pct, A*r/(SERVERS[g]*n)/86400, la[0]/86400, sd/86400, la[1])
        if best is None or cand[0] < best[0]: best = cand
    return best, floor_best/86400

if __name__ == '__main__':
    for tgt in ('RSA-1024', 'RSA-2048'):
        print(f'\n===== {tgt}')
        for g in GT:
            for case in ('opt', 'cons'):
                line = []
                for mo in (3, 6, 12):
                    b, fl = solve(tgt, g, mo, case)
                    if b is None: line.append(f'{mo}mo: UNREACHABLE (floor {fl:.3g} d)')
                    else: line.append(f'{mo}mo: {b[0]:,} srv (+{b[1]}%; sieve {b[2]:.0f}d LA {b[3]:.1f}d on {b[5]} GPUs, ser {b[4]:.1f}d)')
                print(f'{g:16s} {case:4s} | ' + ' | '.join(line))
    for tgt in ('RSA-2048',):
        for g in GT:
            A = dev_gpu_seconds(tgt)
            print(f'{tgt} {g:16s} sieving-only servers for 3/6/12 months: ' + ', '.join(f'{A[0]/YEAR/SERVERS[g]/(mo/12):.2g}-{A[1]/YEAR/SERVERS[g]/(mo/12):.2g}' for mo in (3, 6, 12)))
