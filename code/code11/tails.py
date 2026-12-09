"""Lemma T: explicit tail constants on R, from closed forms only (no grid).
Xmin(z) >= z^2 + sum_{t>=1} d^t ( dist(0,[l_t,u_t])^2 + 1 ),  l_t = rho^t z - 2(1-rho^t),  u_t = rho^t z + 3(1-rho^t)
(any adapted binary policy keeps E pi_t in [l_t,u_t], and Var pi_t >= 1 for t>=1).
X_r closed form (constant rate r). Expectations over pi' ~ N(m,1) are exact (Gaussian moments of (a+bW)_+^2)."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
d=0.97; rho=0.8; y=0.2/3
Kv=(1/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2))
def X(z,mu): return mu**2/(1-d)+2*mu*(z-mu)/(1-d*rho)+(z-mu)**2/(1-d*rho**2)+Kv
def EX(m,mu):   # E X(pi') with pi'~N(m,1)
    return X(m,mu)+1/(1-d*rho**2)
def Epos2(a,b,m):   # E[(a+b W)_+^2], W~N(m,1), b>0 (vectorised over a,b)
    M=a+b*m; k=M/b
    return b*b*((k*k+1)*norm.cdf(k)+k*norm.pdf(k))
T=np.arange(1,401); rt=rho**T; dt=d**T     # terms dropped beyond t=400 are >=0, so the bound stays a lower bound
def EXmin(m):
    # E over pi'~N(m,1) of lower bound: z^2 + sum d^t ( (l_t)_+^2 + (-u_t)_+^2 + 1 )   (l_t<=u_t so at most one is nonzero)
    s=m*m+1+np.sum(dt)
    a_l=-2*(1-rt); a_u=3*(1-rt)
    s+=np.sum(dt*Epos2(a_l,rt,m))
    s+=np.sum(dt*Epos2(-a_u,rt,-m))   # (-u)_+^2 = (-(a_u + rt z))_+^2 ; -z ~ N(-m,1)
    return s
m0=lambda p: rho*p+0.6; m1=lambda p: rho*p-0.4
def sure_hike(w,p): return d*(w*EXmin(m0(p))-w*EX(m1(p),-2)-1/(1-d))-1          # >=0 : member provably votes hike (sq 0)
def sure_cut(w,p):  return 1+d*w*(EXmin(m1(p))-EX(m0(p),3))                      # >=0 : member provably votes cut (sq 1)
def poss_hike(w,p): return d*w*(EX(m0(p),3)-EXmin(m1(p)))-1                       # <0  : member provably refuses hike
def poss_cut(w,p):  return 1+d*(w*EX(m1(p),-2)+1/(1-d)-w*EXmin(m0(p)))           # <0  : member provably refuses cut
def lastsign(f,lo,hi,want_pos_above):
    ps=np.linspace(lo,hi,4001); v=np.array([f(p) for p in ps])
    ok=(v>=0) if want_pos_above else (v<0)
    # threshold: smallest p such that ok holds on [p,hi]
    bad=np.nonzero(~ok)[0]
    return ps[bad.max()+1] if len(bad) else lo, v
if __name__=='__main__':
    print('Xmin lower bound at 0 (minus z^2):', EXmin(0)-1, '  X0(0)=',X(0,3),' X1(0)=',X(0,-2))
    ps=np.linspace(-400,400,16001)
    for name,w in [('dove',y),('hawk x=10/3',10/3),('hawk x=100/3',100/3),('hawk x=1e6',1e6)]:
        sh=np.array([sure_hike(w,p)>=0 for p in ps]); sc=np.array([sure_cut(w,p)>=0 for p in ps])
        rh=np.array([poss_hike(w,p)<0 for p in ps]); rc=np.array([poss_cut(w,p)<0 for p in ps])
        def up(S):   # smallest p with S true on [p,400]
            bad=np.nonzero(~S)[0]; return ps[bad.max()+1] if len(bad) and bad.max()+1<len(ps) else (ps[0] if not len(bad) else None)
        def down(S): # largest p with S true on [-400,p]
            bad=np.nonzero(~S)[0]; return ps[bad.min()-1] if len(bad) and bad.min()>0 else (ps[-1] if not len(bad) else None)
        print(f'{name:13s}: provably hikes on [{up(sh)}, 400]; provably cuts on [-400, {down(sc)}]; provably refuses hikes on [-400, {down(rh)}]; provably refuses cuts on [{up(rc)}, 400]',flush=True)
