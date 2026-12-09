"""Cutoff-policy evaluation separating the inflation part X and the rate part Z, so that every member's gain is
 g_w(pi) = w*alpha(pi) - gam(pi),  alpha = d(P0 X0 - P1 X1),  gam = 1 - d(P0 Z0 - P1 Z1),
for ALL weights w at once (dove w=y, hawk w=x).  Same Nystrom scheme as cutcont.py."""
import numpy as np
from scipy.stats import norm
from scipy.linalg import lu_factor, lu_solve
from cutcont import nodes, d, rho, y, AR, MU, Kv
def tail_parts(m,L,U,r):
    """E[X_r(z) 1{z outside [L,U]}], E[(r/(1-d)) 1{outside}] for z~N(m,1) (constant-rate closure)."""
    mu=MU[r]; c0=mu**2/(1-d)+Kv; c1=2*mu/(1-d*rho); c2=1/(1-d*rho**2); s=m-mu; X=0.0; P=0.0
    for side in (0,1):
        if side==0: t=L-m; Pp=norm.cdf(t); M1=-norm.pdf(t); M2=Pp-t*norm.pdf(t)
        else:       t=U-m; Pp=norm.sf(t);  M1=norm.pdf(t);  M2=Pp+t*norm.pdf(t)
        X=X+c0*Pp+c1*(s*Pp+M1)+c2*(s*s*Pp+2*s*M1+M2); P=P+Pp
    return X, P*r/(1-d)
class Pol:
    def __init__(s,a,b,w=1.0,pad=30):
        s.a,s.b=a,b; L=min(b,-8)-pad; U=max(a,25)+pad; s.L,s.U=L,U
        s.Z,s.W=nodes([a,b],L,U,w); n=len(s.Z); s.n=n
        r0=(s.Z>=a).astype(int); r1=1-(s.Z<=b).astype(int); s.r=(r0,r1)
        T=np.zeros((2*n,2*n)); fX=np.zeros(2*n); fZ=np.zeros(2*n)
        for q in (0,1):
            rq=s.r[q]; fX[q*n:(q+1)*n]=s.Z**2; fZ[q*n:(q+1)*n]=rq
            for r in (0,1):
                m=rq==r
                if not m.any(): continue
                mean=rho*s.Z[m]+AR[r]; rows=np.nonzero(m)[0]+q*n
                T[rows, r*n:(r+1)*n]=norm.pdf(s.Z[None,:]-mean[:,None])*s.W[None,:]
                tx,tz=tail_parts(mean,L,U,r); fX[rows]+=d*tx; fZ[rows]+=d*tz
        lu=lu_factor(np.eye(2*n)-d*T); s.X=lu_solve(lu,fX); s.Zr=lu_solve(lu,fZ)
    def P(s,vec,r,p):
        p=np.atleast_1d(np.asarray(p,float)); mean=rho*p+AR[r]; V=vec[r*s.n:(r+1)*s.n]
        tx,tz=tail_parts(mean,s.L,s.U,r)
        return (norm.pdf(s.Z[None,:]-mean[:,None])*s.W[None,:])@V + (tx if vec is s.X else tz)
    def ag(s,p):
        """alpha(p), gam(p)"""
        al=d*(s.P(s.X,0,p)-s.P(s.X,1,p)); ga=1-d*(s.P(s.Zr,0,p)-s.P(s.Zr,1,p)); return al,ga
if __name__=='__main__':
    x=10/3
    P=Pol(19.523166,-7.002922)
    al,ga=P.ag([19.523166,-7.002922]); print('gD(a)=',y*al[0]-ga[0],' gH(b)=',x*al[1]-ga[1], ' gH(a)=',x*al[0]-ga[0],' gD(b)=',y*al[1]-ga[1])
