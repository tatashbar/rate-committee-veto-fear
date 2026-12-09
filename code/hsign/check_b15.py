"""Second computation of the three sign changes of h_D at the cutoff equilibrium b = 1.5, with code14's
cut2.Pol (a different node layout from multistart.Gen), at two quadrature settings."""
import sys, os, numpy as np
sys.path.insert(0, '../code14')
from cut2 import Pol, d, y
b, a = 1.5, 2.37553882
def hD(P, z):
    z = np.asarray(z, float)
    def V(q, p):
        r = (p >= a).astype(int) if q == 0 else (p > b).astype(int)
        X = p**2 + d*np.where(r == 0, P.P(P.X, 0, p), P.P(P.X, 1, p))
        Zr = r + d*np.where(r == 0, P.P(P.Zr, 0, p), P.P(P.Zr, 1, p))
        return y*X + Zr
    return d*(V(0, z)-V(1, z-1))-1
zs = np.array([2.0, 2.17, 2.3, 2.45, 2.499, 2.501, 2.6, 2.75, 2.8, 3.0])
for kw in ({}, {'pad': 45}):
    P = Pol(a, b, **kw); print(kw, ' '.join(f'{z}:{v:+.5f}' for z, v in zip(zs, hD(P, zs))))
