"""Finite core model: inflation in {l=0,h=1}, status quo q in {0,1}.
P(h'|pi,i) = lam*pi + (1-lam)*mu[i], mu[1] < mu[0].
u_j = -theta_j*pi - c*i.  Members: list of thetas; rule: number of yes votes needed to change."""
import numpy as np, itertools
S=[(p,q) for p in (0,1) for q in (0,1)]
def trans(kap,mu,beta=1.0):
    # P(h'|l,i)=kap[i], P(h'|h,i)=mu[i]; kap[1]<=kap[0], mu[1]<mu[0].
    # beta in [0,1] scales the effect of the rate (beta=0: state exogenous, rate irrelevant for transitions)
    T=np.zeros((2,2,2))
    for i in (0,1):
        T[0,i,1]=kap[0]+beta*(kap[i]-kap[0])
        T[1,i,1]=mu[0]+beta*(mu[i]-mu[0])
    T[:,:,0]=1-T[:,:,1]
    return T
def values(O,theta,c,delta,T,phi=0.0):
    # V(s) for outcome map O (tuple of 0/1 over S); phi = contemporaneous offset of hike on harm
    n=4; A=np.zeros((n,n)); u=np.zeros(n)
    for k,(p,q) in enumerate(S):
        i=q^O[k]
        u[k]=-theta*p*(1-phi*i)-c*i
        for pn in (0,1):
            A[k,S.index((pn,i))]+=T[p,i,pn]
    return np.linalg.solve(np.eye(n)-delta*A,u)
def W(V,theta,c,delta,T,p,i,phi=0.0):
    return -theta*p*(1-phi*i)-c*i+delta*sum(T[p,i,pn]*V[S.index((pn,i))] for pn in (0,1))
def equilibria(thetas,c,delta,lam,mu,need=None,beta=1.0,phi=0.0):
    if need is None: need=len(thetas)
    T=trans(lam,mu,beta); eqs=[]
    for O in itertools.product((0,1),repeat=4):
        Vs=[values(O,th,c,delta,T,phi) for th in thetas]
        ok=True
        for k,(p,q) in enumerate(S):
            yes=sum(W(V,th,c,delta,T,p,1-q,phi)>=W(V,th,c,delta,T,p,q,phi)-1e-12 for V,th in zip(Vs,thetas))
            if (yes>=need)!=bool(O[k]): ok=False;break
        if ok: eqs.append(O)
    return eqs
def longrun(O,lam,mu,start=(1,0),beta=1.0,horizon=4000):
    T=trans(lam,mu,beta); M=np.zeros((4,4))
    for k,(p,q) in enumerate(S):
        i=q^O[k]
        for pn in (0,1): M[k,S.index((pn,i))]+=T[p,i,pn]
    x=np.zeros(4); x[S.index(start)]=1; acc=np.zeros(4)
    for t in range(horizon): x=x@M; acc+=x
    acc/=horizon
    return acc[2]+acc[3], acc[1]+acc[3]   # share high inflation, share high rate
def name(O):
    # O over S=[(l,L),(l,H),(h,L),(h,H)]
    d={(0,1,1,0):'MOD (hike at h, cut at l)',(0,0,1,0):'hike at h, never cut',(0,1,0,0):'GRID (cut at l, never hike)',(0,0,0,0):'FROZEN'}
    return d.get(O,str(O))
if __name__=='__main__':
    lam,mu,delta,c=0.6,(0.6,0.1),0.95,1.0
    for thD in [0.5,1.0,2.0]:
        print('thD',thD)
        for thH in [1,2,3,4,5,6,8,10,15,20,40]:
            eqs=equilibria([thH,thD],c,delta,lam,mu)
            print(f"  thH={thH}: "+"; ".join(f"{name(O)} hi={longrun(O,lam,mu)[0]:.3f}" for O in eqs))
