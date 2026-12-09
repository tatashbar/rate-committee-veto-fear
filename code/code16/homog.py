"""Theorem H (nearly homogeneous committee).
Policy-uniform constants (analytic) and the one-member gain g* (weight y, cutoff a=b=b_d, wide solver of validate2.py).
For x in (y, y+eta], every equilibrium has both gains transversal at each zero in the Lemma T box, if for every pi in the box
   |g*(pi)| > eta*C0(pi)   or   g*'(pi) > eta*C1(pi).
Output: constants, eta* = inf_pi max(|g*|/C0, g*'_+/C1) on the grid, and the cell-wise check with derivative bounds."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from validate2 import Wide
from cutcont import d, rho, AR, y
cbar=0.6; s2p=np.sqrt(2/np.pi)
# ---- quadratic super/sub-solutions for X under ANY policy (flow z^2, next pi = rho z + c_r + eps, c in {0.6,-0.4}) ----
A=1/(1-d*rho**2); C=2*d*A*rho*cbar/(1-d*rho); B=d*(A*(cbar**2+1)+C*(cbar+s2p))/(1-d)
Bm=d*(A*(0.4**2+1)-C*(cbar+s2p))/(1-d)
Qp=lambda u: A*u*u+C*abs(u)+B; Qm=lambda u: A*u*u-C*abs(u)+Bm
def K(u): return A*np.abs(2*u-1)+C*(np.abs(u)+np.abs(u-1))+B-Bm      # >= |X(0,u)-X(1,u-1)| for any policy
k1=2*A+2*C; k0=A+C+B-Bm                                               # K(u) <= k1|u| + k0
a1=d*k1*rho; a0=d*(k1*(cbar+s2p)+k0)                                  # |alpha(z)| <= a1|z| + a0, any policy
y1=a1/(1-d*rho); y0=(a0+d*y1*(cbar+s2p))/(1-d)                        # Y(z)=y1|z|+y0 >= sup-policy discounted sum of a1|z|+a0
EabsV=lambda v: v*(2*norm.cdf(v)-1)+2*norm.pdf(v)                     # E|v+eps|
def Eeps(f,m):   # E[|eps| f(m+eps)] and E[f(m+eps)] by quadrature on explicit piecewise-smooth integrands
    br=sorted({-m,0.5-m,1-m,0.0})
    g=lambda e,k: (abs(e)**k)*f(m+e)*norm.pdf(e)
    I=[sum(quad(g,lo,hi,args=(k,),epsabs=1e-11,epsrel=1e-11,limit=200)[0] for lo,hi in zip([-40]+br,br+[40])) for k in (0,1)]
    return I
Ymax=lambda u: y1*(np.abs(u-0.5)+0.5)+y0           # >= max(Y(u),Y(u-1))
H=lambda u: d*(y*K(u)+1/(1-d))+1                     # >= |h*(u)|
def consts(p):
    m=rho*p+AR[0]
    EY,EeY=Eeps(Ymax,m); EK,EeK=Eeps(K,m); EH,EeH=Eeps(H,m)
    E2H=sum(quad(lambda e: abs(e*e-1)*H(m+e)*norm.pdf(e),lo,hi,epsabs=1e-11,limit=200)[0] for lo,hi in zip([-40,-1,1],[-1,1,40]))
    C0=d*EY+d*EK; C1=rho*d*EeY+d*rho*EeK; G1=rho*EeH; G2=rho**2*E2H
    return C0,C1,G1,G2
if __name__=='__main__':
    print(f'A={A:.6f} C={C:.6f} B={B:.4f} B-={Bm:.4f} k1={k1:.4f} k0={k0:.4f} a1={a1:.4f} a0={a0:.4f} y1={y1:.4f} y0={y0:.4f}',flush=True)
    for p in (-54.9,0,2.3056,151): print('consts',p,consts(p),flush=True)
    bd=2.3056177054; S=Wide(bd,bd)
    def gstar(ps):
        al,ga=S.gains(ps); return y*al-ga
    def dgstar(ps):   # derivative of the discrete gain: kernel derivative (z-m)phi(z-m) (closure tail derivative < 1e-300 here)
        out=np.zeros(len(ps))
        for k,wt in (('X',y),('Z',1.0)):   # g = y*alpha - gam, gam = 1 - d(P0Z0-P1Z1)
            for r,sg in ((0,1),(1,-1)):
                V=S.V[k][r*S.n:(r+1)*S.n]; m=rho*ps+AR[r]
                for i0 in range(0,len(m),1000):
                    mm=m[i0:i0+1000]; D=S.Z[None,:]-mm[:,None]
                    out[i0:i0+1000]+=wt*sg*d*rho*((D*norm.pdf(D)*S.W[None,:])@V)
        return out
    lo,hi=-54.9,151.0
    grid=np.unique(np.concatenate([np.arange(lo,hi,0.01),[hi],np.arange(bd-3,bd+3,1e-4)]))
    np.save('grid.npy',grid)
    g=np.load('g.npy') if os.path.exists('g.npy') and len(np.load('g.npy'))==len(grid) else gstar(grid); np.save('g.npy',g); print('g done',flush=True)
    dg=dgstar(grid); np.save('dg.npy',dg); print('dg done',flush=True)
    i=np.argmin(np.abs(grid-bd)); print('g*(b_d)=',g[i],' g*\'(b_d)=',dg[i],' check FD:',(gstar(np.array([bd+1e-5]))-gstar(np.array([bd-1e-5])))/2e-5)
    print('sign changes of g* on grid:',int(np.sum(np.diff(np.sign(g))!=0)),' min g*\' :',dg.min(),' at',grid[np.argmin(dg)])
