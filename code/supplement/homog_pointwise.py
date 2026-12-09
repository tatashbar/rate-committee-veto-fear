"""Theorem H (nearly homogeneous committee), pointwise: constants of Lemma H1, the one-member gain g* and its slope on the
box [-54.9, 151.0] with the solver of solver2.py, the functions C0 and C1, and the largest eta for which inequality (star) of Theorem H holds at
every mesh point (pointwise, without the cell bounds of ../code16/homog_check.py)."""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from solver2 import Policy, INF, DELTA as d, RHO as rho, Y as y
cb = 0.6; s2p = np.sqrt(2/np.pi)
A2 = 1/(1-d*rho**2); C1c = 2*d*A2*rho*cb/(1-d*rho)
Bp = d*(A2*(cb**2+1)+C1c*(cb+s2p))/(1-d); Bm = d*(A2*(0.16+1)-C1c*(cb+s2p))/(1-d)
print(f'A2={A2:.6f} C1={C1c:.6f} B+={Bp:.4f} B-={Bm:.4f}')
# check super/sub-solution inequalities numerically on a grid, both rates
Qp = lambda u: A2*u*u+C1c*np.abs(u)+Bp; Qm = lambda u: A2*u*u-C1c*np.abs(u)+Bm
Eabs = lambda v: v*(2*norm.cdf(v)-1)+2*norm.pdf(v)
u = np.linspace(-300, 300, 60001); worst_p = np.inf; worst_m = np.inf
for c in (0.6, -0.4):
    v = rho*u+c
    EQp = A2*(v*v+1)+C1c*Eabs(v)+Bp; EQm = A2*(v*v+1)-C1c*Eabs(v)+Bm
    worst_p = min(worst_p, np.min(Qp(u)-(u*u+d*EQp))); worst_m = min(worst_m, np.min((u*u+d*EQm)-Qm(u)))
print(f'min of Q+ - (u^2 + d E Q+) = {worst_p:.4f} (>=0 needed);  min of (u^2 + d E Q-) - Q- = {worst_m:.4f} (>=0 needed)')
# K(u) >= |X(0,u) - X(1,u-1)| for any policy
K = lambda u: A2*np.abs(2*u-1)+C1c*(np.abs(u)+np.abs(u-1))+Bp-Bm
k1 = 2*A2+2*C1c; k0 = A2+C1c+Bp-Bm
a1 = d*k1*rho; a0 = d*(k1*(cb+s2p)+k0)
a0_tight = d*(A2*0.2+C1c*(1.0+2*s2p)+Bp-Bm)
y1 = a1/(1-d*rho); y0 = (a0+d*y1*(cb+s2p))/(1-d)
print(f'a1={a1:.4f} a0={a0:.2f} (a direct bound gives a0={a0_tight:.2f}); Y slope={y1:.4f} Y const={y0:.1f}; with the rounded a1=21.11 the slope would have to be {21.11/(1-d*rho):.4f}')
print(f'sup of Q+/w, w=1e4+u^2+e^-60 cosh(u/2): {np.max(Qp(u)/(1e4+u*u+np.exp(-60)*np.cosh(u/2))):.4f};  1/((1-d) 1e4) = {1/((1-d)*1e4):.4e}')
Ymax = lambda v: y1*(np.abs(v-0.5)+0.5)+y0
def Ee(f, m, k):
    br = sorted({-m, 0.5-m, 1-m, 0.0}); g = lambda e: (abs(e)**k)*f(m+e)*norm.pdf(e)
    return sum(quad(g, lo, hi, epsabs=1e-10, epsrel=1e-11, limit=200)[0] for lo, hi in zip([-40]+br, br+[40]))
def C01(p):
    m = rho*p+0.6
    return d*Ee(Ymax, m, 0)+d*Ee(K, m, 0), rho*d*Ee(Ymax, m, 1)+rho*d*Ee(K, m, 1)
bd = 2.3056177054
c0, c1 = C01(bd); print(f'at b_d: C0={c0:.1f} C1={c1:.1f}; envelope bound on |alpha(b_d)| = {d*Ee(K, rho*bd+0.6, 0):.1f}')
# one-member gain on the box
P = Policy([(bd, INF)], [(-INF, bd)], -80.0, 172.0, w=1.0, n=8)
grid = np.unique(np.concatenate([np.arange(-54.9, 151.0001, 0.05), np.arange(bd-3, bd+3, 0.002)]))
al, ga = P.ag(grid); dal, dga = P.dag(grid); g = y*al-ga; dg = y*dal-dga
i = np.argmin(np.abs(grid-bd)); print(f'g*(b_d)={g[i]:.2e} (grid point {grid[i]:.6f}), g*\'={dg[i]:.8f}; alpha(b_d)={al[i]:.4f}')
print(f'sign changes of g* on the box: {int(np.sum(np.diff(np.sign(g)) != 0))}; min g*\' = {dg.min():.5f} at pi = {grid[np.argmin(dg)]:.3f}; g* at the ends: {g[0]:.3f}, {g[-1]:.3f}')
Pc = np.arange(-55.0, 151.5, 0.5); T = np.array([C01(p) for p in Pc])
C0g = np.interp(grid, Pc, T[:, 0]); C1g = np.interp(grid, Pc, T[:, 1])
eta = np.maximum(np.abs(g)/C0g, np.maximum(dg, 0)/C1g); j = np.argmin(eta)
print(f'pointwise eta* = {eta[j]:.4e} at pi = {grid[j]:.3f} (|g*|/C0 = {abs(g[j])/C0g[j]:.3e}, g*\'/C1 = {dg[j]/C1g[j]:.3e})')
print(f'min over the box of g*\'/C1 = {np.min(dg/C1g):.4e} at pi = {grid[np.argmin(dg/C1g)]:.2f};  g*\'(b_d)/C1(b_d) = {dg[i]/c1:.4e}')
# where are the zeros confined: |g*| <= eta C0
eta0 = 4.8e-6; m = np.abs(g) <= eta0*C0g; print(f'set where |g*| <= eta C0 with eta=4.8e-6: [{grid[m].min():.3f}, {grid[m].max():.3f}]  (distance from b_d: {bd-grid[m].min():.3f}, {grid[m].max()-bd:.3f})')
# modulus of the policy operator in the weighted norm of Appendix A: sup_p delta E w(rho p + c + eps)/w(p), exact expectation
lam_, kap_, eta_ = 0.5, 1e4, np.exp(-60.0)
pp = np.linspace(-600, 600, 2400001); wv = kap_+pp*pp+eta_*np.cosh(lam_*pp); best = 0
for c in (0.6, -0.4):
    mm = rho*pp+c; best = max(best, np.max((kap_+mm*mm+1+eta_*np.exp(lam_*lam_/2)*np.cosh(lam_*mm))/wv))
print(f'sup of delta E w(p\')/w(p) on [-600,600] (exact expectation, mesh 5e-4): {d*best:.7f}  (Appendix A: beta <= 0.9768566; 1/(1-0.9768566) = {1/(1-0.9768566):.2f})')
