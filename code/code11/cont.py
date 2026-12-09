"""Continuous-state (Nystrom, composite Gauss-Legendre) solver for the limit objects, no grid placement of boundaries.
P1 kernel: z ~ N(0.8 pi - 0.4, 1).  V = stopping value of Dx, c* = root of Phi = Dx - W.
For chat = c* + t: q, m (first t>=1 hit of (-inf,chat]), G = y Dx - (1-q)/(1-d) - y m, K = E d^tau (1/(1-d) - y V(pi_tau)).
p_K = smallest root of G."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
d=0.97; rho=0.8; y=0.2/3; mu1=-2.0; HI=30.0
A=135.20949; B=18.271487  # replaced below by exact closed form
def Xq(pi,mu):
    K=(1/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2)); return mu**2/(1-d)+2*mu*(pi-mu)/(1-d*rho)+(pi-mu)**2/(1-d*rho**2)+K
A=Xq(0,3)-Xq(0,-2); B=Xq(1,3)-Xq(1,-2)-A
Dx=lambda z: A+B*z
pinf=(1/(y*(1-d))-A)/B
def mean1(pi): return rho*pi+(1-rho)*mu1
def int_lin_below(pi,c):        # int_{-inf}^{c} (A+Bz) phi(z-m) dz
    m=mean1(pi); a=c-m
    return A*norm.cdf(a)+B*(m*norm.cdf(a)-norm.pdf(a))
def nodes(a,b,w=0.5,k=12):
    xs,ws=np.polynomial.legendre.leggauss(k); N=max(1,int(np.ceil((b-a)/w))); e=np.linspace(a,b,N+1)
    X=np.concatenate([(e[i+1]-e[i])/2*xs+(e[i+1]+e[i])/2 for i in range(N)]); W=np.concatenate([(e[i+1]-e[i])/2*ws for i in range(N)])
    return X,W
def kern(P,Z): return norm.pdf(Z[None,:]-mean1(P)[:,None])
def solveV(c,w=0.5,k=12):
    X,Wt=nodes(c,HI,w,k); Kz=kern(X,X)*Wt[None,:]
    rhs=d*int_lin_below(X,c)
    Vn=np.linalg.solve(np.eye(len(X))-d*Kz,rhs)
    def V(p):
        p=np.atleast_1d(p).astype(float); out=np.where(p<=c,Dx(p),0.0)
        hi=p>c
        if hi.any(): out[hi]=d*(int_lin_below(p[hi],c)+kern(p[hi],X)@(Wt*Vn))
        return out
    def Wf(p):
        p=np.atleast_1d(p).astype(float); return d*(int_lin_below(p,c)+kern(p,X)@(Wt*Vn))
    return V,Wf
def cstar(w=0.5,k=12):
    f=lambda c: Dx(c)-solveV(c,w,k)[1](c)[0]
    return brentq(f,-7.9,-7.2,xtol=1e-10)
def qm(c,ch,V,w=0.5,k=12):
    X,Wt=nodes(ch,HI,w,k); Kz=kern(X,X)*Wt[None,:]; M=np.eye(len(X))-d*Kz
    if ch>c+1e-12: Y,Wy=nodes(c,ch,0.05,k)
    else: Y,Wy=np.zeros(0),np.zeros(0)
    def below(P):    # int_{-inf}^{ch} [1, V] phi
        m=mean1(P); i1=norm.cdf(ch-m); iv=int_lin_below(P,c)
        if len(Y): iv=iv+kern(P,Y)@(Wy*V(Y))
        return i1,iv
    b1,bv=below(X); qn=np.linalg.solve(M,d*b1); mn=np.linalg.solve(M,d*bv)
    def q(p):
        p=np.atleast_1d(p).astype(float); a1,av=below(p); kz=kern(p,X)*Wt[None,:]
        return d*(a1+kz@qn), d*(av+kz@mn)
    return q
if __name__=='__main__':
    for (w,k) in [(1.0,10),(0.5,12),(0.25,12)]:
        cs=cstar(w,k); print(f'panel {w},{k}: c* = {cs:.6f}',flush=True)
    V,Wf=solveV(cs)
    print(f'A={A:.6f} B={B:.6f} p_inf={pinf:.6f}; margin B(1-d rho)={B*(1-d*rho):.6f}')
    for t in [0,0.024,0.08,0.244,0.8]:
        qf=qm(cs,cs+t,V)
        def G(p):
            q,m=qf(p); return (y*Dx(p)-(1-q)/(1-d)-y*m)[0]
        pk=brentq(G,18.0,pinf,xtol=1e-9)
        q,m=qf(pk)
        # check sign of G on a fine mesh below pk
        mesh=np.linspace(cs+t-30,pk-0.01,3000); Gm=np.array([G(p) for p in mesh[::10]])
        print(f't={t:5.3f}: p_K = {pk:.5f}; q={q[0]:.5f}, (1-d)m={(1-d)*m[0]:+.6f}; max G below p_K-0.01 (coarse mesh) = {Gm.max():+.4f}',flush=True)
