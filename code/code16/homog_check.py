"""Theorem H: cell-wise check in floating point (given the solver error bounds) and the admissible eta.
C0, C1, G1, G2 are convex in pi (expectations of convex functions of an affine shift, with nonnegative weights), so on each
fine cell they are bounded by their values at the ends of the enclosing 0.5-cell."""
import numpy as np
from homog import consts
grid=np.load('grid.npy'); g=np.load('g.npy'); dg=np.load('dg.npy')
P=np.arange(-55.0,151.5,0.5); T=np.array([consts(p) for p in P])     # columns C0 C1 G1 G2
def env(lo,hi):
    j0=np.searchsorted(P,lo,side='right')-1; j1=np.searchsorted(P,hi,side='left')
    return T[j0:j1+1].max(axis=0)
NUM=1e-6        # allowance for the solver error (a-posteriori bound ~1e-9) plus rounding (~5e-7 at pi=151) in g* and g*'
lo,hi=grid[:-1],grid[1:]; De=hi-lo
J0=np.searchsorted(P,lo,side='right')-1; J1=np.searchsorted(P,hi,side='left')
Tmax=np.maximum(T[J0],T[np.minimum(J1,len(P)-1)])
C0,C1,G1,G2=Tmax.T
lowG=(np.abs(g[:-1])+np.abs(g[1:])-G1*De)/2-NUM
lowS=(dg[:-1]+dg[1:]-G2*De)/2-NUM
eta=np.maximum(lowG/C0,lowS/C1)
k=np.argmin(eta)
print('cells',len(De),' min cell eta =',eta[k],' at',lo[k],hi[k],' (g,g\')=',g[k],dg[k],' C0,C1=',C0[k],C1[k])
# pointwise (no cell loss) for comparison
Cp=np.array([np.interp(grid,P,T[:,i]) for i in range(4)])
ep=np.maximum(np.abs(g)/Cp[0],np.maximum(dg,0)/Cp[1]); kp=np.argmin(ep)
print('pointwise eta* =',ep[kp],' at',grid[kp])
i=np.argmin(np.abs(grid-2.3056177054)); print('g*\'(b_d)=',dg[i],' C1(b_d)=',Cp[1][i],' ratio',dg[i]/Cp[1][i])
print('sign changes of g*:',int(np.sum(np.diff(np.sign(g))!=0)),' min g*\':',dg.min(),'at',grid[np.argmin(dg)],' g* there',g[np.argmin(dg)])
for a,b in ((-54.9,-10),(-10,0),(0,2.3),(2.31,10),(10,151)):
    m=(lo>=a)&(hi<=b); print(f'[{a},{b}] min eta {eta[m].min():.3e}')
np.save('eta_cell.npy',eta)
