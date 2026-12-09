"""Lemma T (tails): the thresholds 150.95 and -54.875, the bound between mesh points and the linear bounds in the far tails.
For every adapted policy, E pi_t lies in [l_t,u_t] with l_t = rho^t z - 2(1-rho^t),
u_t = rho^t z + 3(1-rho^t), and Var pi_t >= 1 for t >= 1, so X(z) >= Xmin(z) = z^2 + sum_{t>=1} delta^t (dist(0,[l_t,u_t])^2 + 1).
In an equilibrium the veto bound gives V_w(q,.) <= w X_q + q/(1-delta). Hence
   g_w(p) >= delta*( w*[F(m0) - G1(m1)] - 1/(1-delta) ) - 1,      -g_w(p) >= 1 + delta*w*[F(m1) - G0(m0)],
with m0 = rho p + 0.6, m1 = rho p - 0.4, F(m) = E Xmin(m+eps), G_r(m) = E X_r(m+eps).
F is convex in m and G_r is a convex quadratic; on a mesh cell [p_k,p_k+1] we use the tangent of F at p_k and the chord of G,
which gives a lower bound that is linear in p, so it is enough to look at its two end values."""
import numpy as np
from scipy.stats import norm
d = 0.97; rho = 0.8; y = 0.2/3
T = np.arange(1, 801); rt = rho**T; dt = d**T
Kv = (1/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2)); MU = (3.0, -2.0)
def Xc(z, r): mu = MU[r]; return mu*mu/(1-d)+2*mu*(z-mu)/(1-d*rho)+(z-mu)**2/(1-d*rho**2)+Kv
def G(m, r): return Xc(m, r)+1/(1-d*rho**2)
def Epos2(a, b, m):     # E (a + b(m+eps))_+^2 , b>0
    k = (a+b*m)/b; return b*b*((k*k+1)*norm.cdf(k)+k*norm.pdf(k))
def dEpos2(a, b, m):    # derivative in m
    k = (a+b*m)/b; return 2*b*b*(k*norm.cdf(k)+norm.pdf(k))
def F(m):
    return m*m+1+dt.sum()+np.sum(dt*Epos2(-2*(1-rt), rt, m))+np.sum(dt*Epos2(-3*(1-rt), rt, -m))
def dF(m):
    return 2*m+np.sum(dt*dEpos2(-2*(1-rt), rt, m))-np.sum(dt*dEpos2(-3*(1-rt), rt, -m))
m0 = lambda p: rho*p+0.6; m1 = lambda p: rho*p-0.4
need = (1/(1-d)+1/d)/y                 # hike side: F(m0)-G1(m1) >= need for the dove; larger weights need less
Dh = lambda p: F(m0(p))-G(m1(p), 1)-need
Dc = lambda p: F(m1(p))-G(m0(p), 0)   # cut side: >= 0 gives a sure cut for every weight
# consistency of Xmin with the two constant policies and with a Monte Carlo of a random adapted policy
print('Xmin(0), X_0(0), X_1(0):', (0+dt.sum()+np.sum(dt*np.maximum(-2*(1-rt), 0)**2)), Xc(0.0, 0), Xc(0.0, 1))
for z in (-60.0, -20.0, 0.0, 30.0, 150.0):
    xm = z*z+dt.sum()+np.sum(dt*(np.maximum(rt*z-2*(1-rt), 0)**2+np.maximum(-(rt*z+3*(1-rt)), 0)**2))
    print(f'  z={z}: Xmin={xm:.3f} <= min(X_0,X_1)={min(Xc(z,0),Xc(z,1)):.3f}:', xm <= min(Xc(z, 0), Xc(z, 1)))
# thresholds on the meshes of width 0.05 (hike side) and 0.025 (cut side)
ps = np.round(np.arange(140, 170.0001, 0.05), 6); v = np.array([Dh(p) for p in ps]); k = np.max(np.nonzero(v < 0)[0])+1
print(f'hike side: first mesh point (0.05) from which the dove bound is >= 0: {ps[k]}  value there {v[k]:.4f}, at the point before {v[k-1]:.4f}')
ok = True; worst = np.inf
for i in range(k, len(ps)-1):
    lo, hi = ps[i], ps[i+1]
    end = F(m0(lo))+dF(m0(lo))*rho*(hi-lo)-G(m1(hi), 1)-need       # tangent of F at lo minus chord of G, at the right end
    worst = min(worst, v[i], end); ok &= (v[i] >= 0 and end >= 0)
print(f'  cell-wise lower bound on [{ps[k]},170]: holds {ok}, smallest value {worst:.4f}')
# linear tail: Xmin(z) >= X_1(z) - c1 for z >= 0 (and Xmin(z) >= X_0(z) - c0 for z <= 0 below), c1 = (Kv - d/(1-d)) + 4 d/(1-d); the part of the expectation on the other half-line is below 1e-1000 for p >= 167 and p <= -85
c1 = (Kv-d/(1-d))+4*d/(1-d); slope = 2*rho/(1-d*rho**2); const = Xc(0.6, 1)-Xc(-0.4, 1)
print(f'  linear bound: F(m0)-G1(m1) >= {slope:.4f} p + {const:.4f} - {c1:.4f}; >= need={need:.3f} for p >= {(need+c1-const)/slope:.3f}')
ps = np.round(np.arange(-90, -50+1e-9, 0.025), 6); v = np.array([Dc(p) for p in ps]); k = np.min(np.nonzero(v < 0)[0])-1
print(f'cut side: last mesh point (0.025) up to which the bound is >= 0: {ps[k]}  value there {v[k]:.4f}, at the next point {v[k+1]:.4f}')
ok = True; worst = np.inf
for i in range(k, 0, -1):
    hi, lo = ps[i], ps[i-1]
    end = F(m1(hi))+dF(m1(hi))*rho*(lo-hi)-G(m0(lo), 0)
    worst = min(worst, v[i], end); ok &= (v[i] >= 0 and end >= 0)
print(f'  cell-wise lower bound on [-90,{ps[k]}]: holds {ok}, smallest value {worst:.4f}')
c0 = (Kv-d/(1-d))+9*d/(1-d); const0 = Xc(-0.4, 0)-Xc(0.6, 0)
print(f'  linear bound: F(m1)-G0(m0) >= {-slope:.4f} p + {const0:.4f} - {c0:.4f}; >= 0 for p <= {(const0-c0)/slope:.3f}')
print('  values of the cut bound at -54.875 for weights y, 10/3, 1e6 (1 + d w Dc):', [1+d*w*Dc(-54.875) for w in (y, 10/3, 1e6)])
