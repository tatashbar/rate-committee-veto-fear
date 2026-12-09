"""Coverage scans for the classification of cutoff equilibria (Proposition CE), with the solver of solver2.py.
Usage: python scan_cover.py 1   (or 2, or 3); writes scan_cover_part1.out (2, 3).
For a cutoff pair (a,b), b<a, the four ways the boundaries can bind are
  hike at a: dove binds (y alpha(a) = gamma(a), alpha(a) >= 0)  or  hawk binds (x alpha(a) = gamma(a), alpha(a) <= 0, so gamma(a) <= 0);
  cut at b:  hawk binds (x alpha(b) = gamma(b), alpha(b) >= 0)  or  dove binds (y alpha(b) = gamma(b), alpha(b) <= 0, so gamma(b) <= 0).
Part 1: b > b_d up to 150: sign of g_D(a;a,b) for a in (b,151]  (no hike boundary a > b), and gamma(a), alpha(a).
Part 2: b < b_inf down to -54: roots a of g_D(a;a,b), and gamma(b), alpha(b) there (the dove cannot bind the cut if gamma(b) > 0).
Part 3: selected b in [b_inf, b_d]: number of roots a of g_D(a;a,b) on (b,151] (uniqueness of the hike boundary)."""
import sys, time, numpy as np
from solver2 import Policy, INF, Y
def pol(a, b):
    lo = min(b-12.0, -45.0); hi = max(a+12.0, 60.0); return Policy([(a, INF)], [(-INF, b)], lo, hi, w=1.0, n=8)
def ev(a, b):
    P = pol(a, b); al, ga = P.ag([a, b]); return Y*al[0]-ga[0], al[0], ga[0], al[1], ga[1]
part = sys.argv[1]; out = open(f'scan_cover_part{part}.out', 'w')
def pr(*a):
    s = ' '.join(str(v) for v in a); print(s, flush=True); out.write(s+'\n'); out.flush()
t0 = time.time()
if part == '1':
    pr('# b | min over a of g_D(a;a,b), at a | min alpha(a) | min gamma(a) | n_a')
    for b in [2.31, 2.35, 2.5, 2.7, 2.85, 3.0, 3.25, 3.5, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 40.0, 55.0, 75.0, 100.0, 125.0, 149.0]:
        A = b+np.array([1e-6, 0.01, 0.05, 0.2, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]); A = A[A <= 151.0]
        R = np.array([ev(a, b) for a in A]); i = np.argmin(R[:, 0])
        pr(f'{b:8.3f} | {R[i,0]:.5f} at a={A[i]:.4f} | {R[:,1].min():.4f} | {R[:,2].min():.5f} | {len(A)}  [{time.time()-t0:.0f}s]')
elif part == '2':
    pr('# b | roots a of g_D on (b,151] | alpha(b), gamma(b) at the root | min gamma(a) on the scan, min alpha(a)')
    for b in [-54.0, -45.0, -35.0, -25.0, -18.0, -13.0, -10.0, -9.0, -8.5, -8.0, -7.8, -7.6]:
        A = np.concatenate([b+np.array([0.01, 0.1, 0.5, 1, 2, 3, 4, 6]), np.arange(np.ceil(b)+8, 30, 2.0), [30, 34, 40, 50, 70, 100, 151]]); A = np.unique(A[(A > b) & (A <= 151)])
        R = np.array([ev(a, b) for a in A]); roots = []
        from scipy.optimize import brentq
        for i in range(len(A)-1):
            if R[i, 0]*R[i+1, 0] < 0:
                a = brentq(lambda a: ev(a, b)[0], A[i], A[i+1], xtol=1e-9); r = ev(a, b); roots.append((round(a, 6), round(r[3], 4), round(r[4], 4)))
        pr(f'{b:8.3f} | {roots} | min gamma(a) {R[:,2].min():.4f}, min alpha(a) {R[:,1].min():.3f}, min gamma(b) over the scan {R[:,4].min():.4f} | n_a {len(A)} [{time.time()-t0:.0f}s]')
elif part == '3':
    pr('# b | sign changes of g_D(a;a,b) over the a-scan (step 0.25 to b+12, then 1 to 40, then 4 to 151) | min gamma(a) | min alpha(a)')
    for b in [-7.4, -6.0, -4.5, -3.3, -3.0, -2.6, -2.2, -1.5, -0.5, 0.5, 1.5, 2.2]:
        A = np.concatenate([b+np.array([1e-6, 0.01, 0.05, 0.1]), np.arange(b+0.25, b+12, 0.25), np.arange(np.ceil(b+12), 40, 1.0), np.arange(40, 152, 4.0)]); A = np.unique(A[A <= 151])
        R = np.array([ev(a, b) for a in A]); sc = np.nonzero(np.diff(np.sign(R[:, 0])) != 0)[0]
        pr(f'{b:8.3f} | {len(sc)} at a in {[(round(A[i],3), round(A[i+1],3)) for i in sc]} | {R[:,2].min():.4f} | {R[:,1].min():.3f} | n_a {len(A)} [{time.time()-t0:.0f}s]')
