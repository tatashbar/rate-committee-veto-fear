"""Enumeration of the three-level example after Theorem G (rates 0, 1/2, 1; the core's transitions, affine in the rate;
delta=0.95, kappa=(0.3,0.15), mu=(0.9,0.3), c=1; cost C(r)=r or r^2). Two voting protocols with more
than two rates are used: 'notch' (only q-1 and q+1 can be proposed) and 'any' (every other level can be proposed).
A proposal passes iff both members weakly prefer it to the status quo; if several pass, a designated member picks.
The thresholds of Theorem G(a) and the bound of Theorem G(d) are printed for this example."""
import numpy as np, itertools
d = 0.95; k = (0.3, 0.15); m = (0.9, 0.3)
S = [(p, q) for p in (0, 1) for q in (0, 1, 2)]; idx = {s: i for i, s in enumerate(S)}
def Ph(p, q): r = q/2; return (k[0]+(k[1]-k[0])*r) if p == 0 else (m[0]+(m[1]-m[0])*r)
def cost(q, conv): return (q/2)**conv
def XZ(O, conv):
    A = np.eye(6); bx = np.zeros(6); bz = np.zeros(6)
    for s, (p, q) in enumerate(S):
        i = O[s]; A[s, idx[(1, i)]] -= d*Ph(p, i); A[s, idx[(0, i)]] -= d*(1-Ph(p, i)); bx[s] = p; bz[s] = cost(i, conv)
    return np.linalg.solve(A, bx), np.linalg.solve(A, bz)
def all_maps(protocol):
    ch = [[j for j in ((q-1, q, q+1) if protocol == 'notch' else (0, 1, 2)) if 0 <= j <= 2] for (p, q) in S]
    return list(itertools.product(*ch))
def equilibria(thH, thD, protocol, picker, conv, cache):
    eqs = []
    for O in cache['maps']:
        X, Z = cache[O]; V = [th*X+Z for th in (thH, thD)]
        def W(j, p, i): return (thH, thD)[j]*p+cost(i, conv)+d*(Ph(p, i)*V[j][idx[(1, i)]]+(1-Ph(p, i))*V[j][idx[(0, i)]])
        ok = True
        for s, (p, q) in enumerate(S):
            cand = [i for i in ((q-1, q+1) if protocol == 'notch' else (0, 1, 2)) if 0 <= i <= 2 and i != q]
            passing = [i for i in cand if all(W(j, p, i) <= W(j, p, q)+1e-12 for j in (0, 1))]
            out = q if not passing else min(passing, key=lambda i: W(picker, p, i))
            if out != O[s]: ok = False; break
        if ok: eqs.append(O)
    return eqs
P0 = np.array([[1-k[0], k[0]], [1-m[0], m[0]]]); P1 = np.array([[1-k[1], k[1]], [1-m[1], m[1]]]); h = np.array([0.0, 1.0])
X1 = np.linalg.solve(np.eye(2)-d*P1, h); D1 = (P0-P1)@X1
print('1/(delta min D1) =', 1/(d*D1.min()))
for conv in (1, 2):
    bd = max((cost(2, conv)-cost(q, conv))/(d*(1-q/2)*D1.min()) for q in (0, 1))
    print(f'cost r^{conv}: bound of Theorem G(d) = {bd:.4f}')
    for protocol in ('notch', 'any'):
        cache = {'maps': all_maps(protocol)}
        for O in cache['maps']: cache[O] = XZ(O, conv)
        for picker, pn in ((0, 'hawk picks'), (1, 'dove picks')):
            for thD in (1.0,):
                last_cut = None; first_frozen_unique = None; summary = {}
                grid = np.round(np.concatenate([np.arange(1.05, 12.0, 0.05), [15, 20, 40, 100]]), 4)
                for thH in grid:
                    eqs = equilibria(thH, thD, protocol, picker, conv, cache)
                    cuts_top = [O for O in eqs if O[idx[(0, 2)]] < 2 or O[idx[(1, 2)]] < 2]
                    if cuts_top: last_cut = thH
                    summary[thH] = eqs
                # exact threshold by bisection on "some equilibrium cuts from the top"
                thr = None
                if last_cut is not None and last_cut < 100:
                    lo, hi = last_cut, last_cut+0.05
                    for it in range(40):
                        mid = 0.5*(lo+hi); e = equilibria(mid, thD, protocol, picker, conv, cache)
                        if any(O[idx[(0, 2)]] < 2 or O[idx[(1, 2)]] < 2 for O in e): lo = mid
                        else: hi = mid
                    thr = lo
                print(f'  {protocol:5s} {pn:10s} theta_D={thD}: largest theta_H with an equilibrium that cuts from the top rate: {thr}')
                for thH in (2.0, 4.0, 6.0, 8.0, 20.0, 100.0):
                    print(f'     theta_H={thH}: equilibria (rate chosen at (l,0),(l,1),(l,2),(h,0),(h,1),(h,2)): {summary[thH]}')
# Theorem G(a) for the three-level grid: F iff y < y_G and x > x_G
for conv in (1, 2):
    xr = [np.linalg.solve(np.eye(2)-d*((1-r)*P0+r*P1), h) for r in (0, 0.5, 1)]
    for adj in (False, True):
        R = [((r2/2)**conv-(r1/2)**conv)/((1-d)*(xr[r1]-xr[r2])) for r1 in range(3) for r2 in range(r1+1, 3) if (not adj or r2 == r1+1)]
        R = np.concatenate(R); print(f'cost r^{conv}, {"adjacent" if adj else "all"} pairs: y_G = {R.min():.4f}, x_G = {R.max():.4f}')
