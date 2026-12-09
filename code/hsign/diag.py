"""Diagnostics for single crossing of h_w at cutoff equilibria (read-only use of code14).
For each equilibrium (x, a, b): h_D = y*hX + hZ and h_H = x*hX + hZ on a 0.005 mesh of [-40, 60];
jumps (|step| > 0.2) with the sizes predicted by Lemma J of the paper; zeros with the slope there;
the smallest slope of h on {h >= 0} away from jumps; and the dove's and hawk's gains alpha, gamma at a and b."""
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code14'))
from multistart import Gen
from cutcont import d, y
Zg = np.linspace(-40, 60, 20001); dz = Zg[1]-Zg[0]
def PVc(G, vec, r, p, isX):
    return np.concatenate([G.PV(vec, r, p[i:i+2000], isX) for i in range(0, len(p), 2000)])
def parts(G, q, z, a, b):
    r = (z >= a).astype(int) if q == 0 else (z > b).astype(int)
    PX = np.where(r == 0, PVc(G, G.X, 0, z, True), PVc(G, G.X, 1, z, True))
    PZ = np.where(r == 0, PVc(G, G.Zr, 0, z, False), PVc(G, G.Zr, 1, z, False))
    return z**2+d*PX, r+d*PZ
EQ = [('theta_H=10', 10/3, 19.5232, -7.00292), ('theta_H=1.2', 0.4, 11.1959, -4.27928),
      ('dovish b=-2', 2.96416844e-01, 4.92036999, -2.0), ('b=0', 1.55328099e-01, 3.16382344, 0.0),
      ('b=1', 1.09571166e-01, 2.56162171, 1.0)]
if __name__ == '__main__':
    for name, x, a, b in EQ:
        G = Gen([(a, 1e9)], [(-1e9, b)])
        x0, z0 = parts(G, 0, Zg, a, b); x1, z1 = parts(G, 1, Zg-1, a, b)
        hX, hZ = d*(x0-x1), d*(z0-z1)-1
        (ala, aga), (alb, agb) = [tuple(v[0] for v in G.ag([p])) for p in (a, b)]
        print(f'== {name}: x={x:.6g} a={a} b={b} | alpha(a)={ala:.4f} gamma(a)={aga:.4f} alpha(b)={alb:.4f} gamma(b)={agb:.4f}')
        print(f'   check: y*alpha(a)-gamma(a)={y*ala-aga:.2e}  x*alpha(b)-gamma(b)={x*alb-agb:.2e}')
        print(f'   predicted jumps: h_H at z=a: {-d*(x-y)*ala:.4f};  h_D at z=b+1: {-d*(x-y)*alb:.4f}')
        for lab, w in (('h_D', y), ('h_H', x)):
            h = w*hX+hZ; st = np.diff(h); dd = np.abs(np.diff(st)); J = np.array([j for j in range(1, len(st)-1) if dd[j-1] > 0.2 and dd[j] > 0.2], int)
            print(f'   {lab}: jumps ' + ', '.join(f'z={Zg[j]:.3f}..{Zg[j+1]:.3f} size {st[j]:+.4f} (h {h[j]:+.3f} -> {h[j+1]:+.3f})' for j in J))
            ok = np.ones(len(st), bool)
            for j in J: ok[max(0, j-2):j+3] = False
            sl = st/dz
            sgn = np.sign(h); zc = np.nonzero((sgn[:-1] != sgn[1:]) & ok)[0]
            print(f'   {lab}: sign changes (smooth) at ' + ', '.join(f'z={Zg[j]:.3f} slope {sl[j]:.4f}' for j in zc)
                  + f' | jump sign changes {sum(np.sign(h[j]) != np.sign(h[j+1]) for j in J)}')
            pos = ok & (h[:-1] >= 0); neg = ok & (h[:-1] < 0)
            print(f'   {lab}: min slope on h>=0: {sl[pos].min():.4f} at z={Zg[:-1][pos][np.argmin(sl[pos])]:.3f};'
                  f' min slope on h<0: {sl[neg].min():.4f} at z={Zg[:-1][neg][np.argmin(sl[neg])]:.3f};'
                  f' max h on z<zero-1: {h[:zc[0]-200].max() if len(zc) and zc[0] > 200 else float("nan"):.3f}')
        sys.stdout.flush()
