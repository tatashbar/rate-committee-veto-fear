"""The reference policy of Theorem H (one member with the dove's weight, cutoff a = b = b_d), outside the box
[-54.875, 150.95], with the solver of solver2.py on the interval [-140, 230].
(1) Its loss V(q,z) = y X(q,z) + Z(q,z) against the loss of keeping the rate q forever, y X_q(z) + q/(1-delta):
    the largest difference over the nodes in [-100, 190] (negative: the reference policy is better at every node).
(2) The sign of its gain g* on [-100, -54.875] and on [150.95, 190] (mesh 0.05).
Run from this folder:  python refpolicy_check.py"""
import numpy as np
from solver2 import Policy, INF, DELTA as d, RHO as rho, Y as y
bd = 2.3056177054
Kv = (1/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2)); MU = (3.0, -2.0)


def Xc(z, r):
    mu = MU[r]
    return mu*mu/(1-d)+2*mu*(z-mu)/(1-d*rho)+(z-mu)**2/(1-d*rho**2)+Kv


P = Policy([(bd, INF)], [(-INF, bd)], -140.0, 230.0, w=1.0, n=8)
N = P.N; Z = P.Z; k = (Z >= -100) & (Z <= 190)
for q in (0, 1):
    V = y*P.X[q*N:(q+1)*N]+P.Zc[q*N:(q+1)*N]
    keep = y*Xc(Z, q)+q/(1-d)
    diff = (V-keep)[k]
    i = np.argmax(diff)
    print(f'status quo {q}: nodes in [-100,190]: {k.sum()}; max of V - (loss of keeping the rate forever) = {diff[i]:.6f} at z = {Z[k][i]:.3f}; min = {diff.min():.3f}')
for lo, hi in ((-100.0, -54.875), (150.95, 190.0)):
    g_ = np.arange(lo, hi+1e-9, 0.05); al, ga = P.ag(g_); g = y*al-ga
    print(f'g* on [{lo}, {hi}]: min {g.min():.4f}, max {g.max():.4f}, sign changes {int(np.sum(np.diff(np.sign(g)) != 0))}')
