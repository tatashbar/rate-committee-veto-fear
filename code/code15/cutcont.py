"""Continuous-state (Nystrom) evaluation of a cutoff policy (hike from sq0 iff pi>=a, cut from sq1 iff pi<=b)
and of both members' gains g_j (= -k_j). Panels break at a and b, so every indicator is constant on a panel.
Box [L,U] = [min(b,-8)-30, max(a,25)+30]; mass leaving the box (< 1e-150 from any state within 20 of the window) is closed
with the constant-rate closed form."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.stats import norm
from scipy.linalg import lu_factor, lu_solve
d=0.97; rho=0.8; y=0.2/3; AR=(0.6,-0.4); MU=(3.0,-2.0)
Kv=(1/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2))
def Xc(z,mu): return mu**2/(1-d)+2*mu*(z-mu)/(1-d*rho)+(z-mu)**2/(1-d*rho**2)+Kv
GL=np.polynomial.legendre.leggauss(8)
def nodes(brk,L,U,w=0.5):
    pts=sorted(set([L,U]+[p for p in brk if L<p<U])); Z=[];Wt=[]
    for lo,hi in zip(pts[:-1],pts[1:]):
        k=max(1,int(np.ceil((hi-lo)/w))); e=np.linspace(lo,hi,k+1)
        for u,v in zip(e[:-1],e[1:]): Z.append((v-u)/2*GL[0]+(v+u)/2); Wt.append((v-u)/2*GL[1])
    return np.concatenate(Z),np.concatenate(Wt)
def tailclose(m,L,U,wj,r):
    # E[ closed-form value of V_r(z) ; z outside [L,U] ], z~N(m,1); below L use rate r forever, above U likewise (negligible mass)
    # E[Xc(z,mu) 1{z<L}] etc computed with Gaussian partial moments
    out=0.0
    mu=MU[r]
    for side in (0,1):
        if side==0: t=L-m; P=norm.cdf(t); M1=-norm.pdf(t); M2=P-t*norm.pdf(t)
        else:       t=U-m; P=norm.sf(t);  M1=norm.pdf(t);  M2=P+t*norm.pdf(t)
        # z = m + e;  Xc quadratic in z:  c0 + c1 (z-mu) + c2 (z-mu)^2
        c0=mu**2/(1-d)+Kv+(r/(1-d) if True else 0)/wj if wj>0 else 0
        c1=2*mu/(1-d*rho); c2=1/(1-d*rho**2); s=m-mu
        out+=wj*(c0*P+c1*(s*P+M1)+c2*(s*s*P+2*s*M1+M2))
    return out
class Pair:
    def __init__(s,a,b,ws=(10/3,y),w=0.5):
        s.a,s.b=a,b; L=min(b,-8)-30; U=max(a,25)+30; s.L,s.U=L,U
        s.Z,s.W=nodes([a,b],L,U,w); n=len(s.Z); s.n=n
        r0=(s.Z>=a).astype(int); r1=1-(s.Z<=b).astype(int); s.r=(r0,r1)
        T=np.zeros((2*n,2*n))
        for q in (0,1):
            for r in (0,1):
                m=s.r[q]==r
                if not m.any(): continue
                mean=rho*s.Z[m]+AR[r]
                T[np.nonzero(m)[0]+q*n, r*n:(r+1)*n]=norm.pdf(s.Z[None,:]-mean[:,None])*s.W[None,:]
        s.lu=lu_factor(np.eye(2*n)-d*T); s.V={}
        for wj in ws:
            f=np.zeros(2*n)
            for q in (0,1):
                r=s.r[q]; f[q*n:(q+1)*n]=wj*s.Z**2+r
                for rr in (0,1):
                    m=r==rr
                    if m.any(): f[np.nonzero(m)[0]+q*n]+=d*np.array([tailclose(mm,L,U,wj,rr) for mm in rho*s.Z[m]+AR[rr]])
            s.V[wj]=lu_solve(s.lu,f)
    def PV(s,wj,r,p):
        p=np.atleast_1d(p); mean=rho*p+AR[r]; V=s.V[wj][r*s.n:(r+1)*s.n]
        return (norm.pdf(s.Z[None,:]-mean[:,None])*s.W[None,:])@V + np.array([tailclose(mm,s.L,s.U,wj,r) for mm in mean])
    def gain(s,wj,p):
        return d*(s.PV(wj,0,p)-s.PV(wj,1,p))-1
if __name__=='__main__':
    import sys, time
    x=10/3
    for (a,b) in [(19.57,-7.19),(19.7,-7.5)]:
        for w in (1.0,0.5,0.25):
            t=time.time(); P=Pair(a,b,(x,y),w); 
            print(f'a={a} b={b} panel={w} nodes={P.n}: gD(a)={P.gain(y,a)[0]:+.6f} gH(a)={P.gain(x,a)[0]:+.6f} gH(b)={P.gain(x,b)[0]:+.6f} gD(b)={P.gain(y,b)[0]:+.6f}  [{time.time()-t:.1f}s]',flush=True)
