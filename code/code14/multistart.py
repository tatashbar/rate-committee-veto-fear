"""Search for multi-interval equilibria by iterating the equilibrium map from random multi-interval policies.
Policy: E0 (hike set from status quo 0) and E1 (cut set from status quo 1), each a finite union of closed intervals.
Map: (E0,E1) -> ({min(gH,gD) >= 0}, {max(gH,gD) <= 0}), gains from the continuous Nystrom solve with panels broken at every
interval endpoint (box [-95,195], width 1, 8-point Gauss; closure outside as before). Sets are read off on a 0.05 grid of
[-60,160] and their endpoints refined by bisection to 1e-9; beyond [-60,160] Lemma T fixes them (hike above 150.95, cut below
-54.875). This is a search, not a proof: a fixed point it finds is an equilibrium (checked), but not finding one proves nothing.
Usage: python3 multistart.py x nstarts seed out"""
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from scipy.stats import norm
from scipy.linalg import lu_factor, lu_solve
from cutcont import d, rho, AR, y
from cut2 import tail_parts
GL = np.polynomial.legendre.leggauss(8); L0, U0 = -95.0, 195.0
def inset(z, I):
    out = np.zeros(len(z), bool)
    for lo, hi in I: out |= (z >= lo) & (z <= hi)
    return out
class Gen:
    def __init__(s, E0, E1):
        s.E0, s.E1 = E0, E1
        brk = sorted(set([q for I in E0+E1 for q in I if L0 < q < U0]))
        k = int(U0-L0); e = sorted(set(list(np.linspace(L0, U0, k+1)) + brk)); e = np.array(e)
        u, v = e[:-1], e[1:]; h = (v-u)/2; c = (v+u)/2
        s.Z = (h[:, None]*GL[0][None, :]+c[:, None]).ravel(); s.W = (h[:, None]*GL[1][None, :]).ravel(); n = len(s.Z); s.n = n
        r0 = inset(s.Z, E0).astype(int); r1 = 1-inset(s.Z, E1).astype(int)
        T = np.zeros((2*n, 2*n)); fX = np.zeros(2*n); fZ = np.zeros(2*n)
        for q, rq in ((0, r0), (1, r1)):
            fX[q*n:(q+1)*n] = s.Z**2; fZ[q*n:(q+1)*n] = rq
            for r in (0, 1):
                m = rq == r
                if not m.any(): continue
                mean = rho*s.Z[m]+AR[r]; rows = np.nonzero(m)[0]+q*n
                T[rows, r*n:(r+1)*n] = norm.pdf(s.Z[None, :]-mean[:, None])*s.W[None, :]
                tx, tz = tail_parts(mean, L0, U0, r); fX[rows] += d*tx; fZ[rows] += d*tz
        lu = lu_factor(np.eye(2*n)-d*T); s.X = lu_solve(lu, fX); s.Zr = lu_solve(lu, fZ)
    def PV(s, vec, r, p, isX):
        mean = rho*p+AR[r]; V = vec[r*s.n:(r+1)*s.n]; tx, tz = tail_parts(mean, L0, U0, r)
        return (norm.pdf(s.Z[None, :]-mean[:, None])*s.W[None, :])@V + (tx if isX else tz)
    def ag(s, p):
        p = np.atleast_1d(np.asarray(p, float))
        al = d*(s.PV(s.X, 0, p, True)-s.PV(s.X, 1, p, True)); ga = 1-d*(s.PV(s.Zr, 0, p, False)-s.PV(s.Zr, 1, p, False))
        return al, ga
GRID = np.linspace(-60, 160, 4401)
def sets_from(G, x):
    al, ga = G.ag(GRID); gH = x*al-ga; gD = y*al-ga
    hk = np.minimum(gH, gD) >= 0; ct = np.maximum(gH, gD) <= 0
    def ivals(mask, fn, want, lo_ext, hi_ext):
        out = []; i = 0; N = len(mask)
        while i < N:
            if mask[i]:
                j = i
                while j+1 < N and mask[j+1]: j += 1
                lo = GRID[i] if i > 0 else lo_ext; hi = GRID[j] if j < N-1 else hi_ext
                if i > 0: lo = refine(fn, GRID[i-1], GRID[i], want)
                if j < N-1: hi = refine(fn, GRID[j], GRID[j+1], want, upper=True)
                out.append((lo, hi)); i = j+1
            else: i += 1
        return out
    fh = lambda p: (lambda al, ga: min(x*al[0]-ga[0], y*al[0]-ga[0]))(*G.ag([p]))
    fc = lambda p: (lambda al, ga: -max(x*al[0]-ga[0], y*al[0]-ga[0]))(*G.ag([p]))
    E0 = ivals(hk, fh, True, -60.0, 1e9); E1 = ivals(ct, fc, True, -1e9, 160.0)
    return E0, E1, (gH, gD)
def refine(f, lo, hi, want, upper=False):
    # f>=0 marks membership; find the switch between lo and hi by bisection
    flo = f(lo) >= 0
    for _ in range(36):
        mid = (lo+hi)/2
        if (f(mid) >= 0) == flo: lo = mid
        else: hi = mid
    return hi if not upper else lo
def close(A, B, tol=1e-7):
    return len(A) == len(B) and all(abs(a0-b0) < tol*(1+abs(a0)) and abs(a1-b1) < tol*(1+abs(a1)) for (a0, a1), (b0, b1) in zip(A, B))
def rand_policy(rng):
    def ivs(k, lo, hi):
        pts = np.sort(rng.uniform(lo, hi, 2*k)); return [(pts[2*i], pts[2*i+1]) for i in range(k)]
    k0 = rng.integers(1, 4); k1 = rng.integers(1, 4)
    E0 = ivs(k0-1, -50, 140) + [(rng.uniform(0, 150), 1e9)]
    E1 = [(-1e9, rng.uniform(-54, 10))] + ivs(k1-1, -50, 60)
    E0 = merge(E0); E1 = merge(E1)
    return E0, E1
def merge(I):
    I = sorted(I); out = []
    for lo, hi in I:
        if out and lo <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], hi))
        else: out.append((lo, hi))
    return out
if __name__ == '__main__':
    x = float(sys.argv[1]); ns = int(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3])); out = open(sys.argv[4], 'w')
    for sidx in range(ns):
        E0, E1 = rand_policy(rng); start = (E0, E1); hist = []
        status = 'no convergence in 60 steps'
        for it in range(60):
            G = Gen(E0, E1); N0, N1, _ = sets_from(G, x)
            if close(N0, E0) and close(N1, E1): status = f'fixed point after {it} steps'; break
            if any(close(N0, h0) and close(N1, h1) for h0, h1 in hist): status = f'cycle after {it} steps'; break
            hist.append((E0, E1)); E0, E1 = N0, N1
        fmt = lambda I: ' '.join(f'[{lo:.6g},{hi:.6g}]' for lo, hi in I)
        out.write(f'start {sidx}: E0={fmt(start[0])} E1={fmt(start[1])}\n  -> {status}: E0={fmt(E0)} E1={fmt(E1)}\n'); out.flush()
