"""Theorem G check. Rate grid r_0=0<...<r_n=1, transitions affine in r, cost C(r). Frozen map F (never change).
Formula: F eq (any-level unanimity) iff y < yG=min_{r<r',pi} (C(r')-C(r))/((1-d)(x_r-x_r')(pi)), x > xG=max(same).
Step protocol: same with adjacent pairs. Compare with direct one-shot check of F; then limits as grid refines."""
import numpy as np, sys
sys.path.insert(0,'../code2')
def xr(P0,P1,h,d,r): return np.linalg.solve(np.eye(len(h))-d*((1-r)*P0+r*P1),h)
def bounds(P0,P1,h,d,grid,C,adj=False):
    X=[xr(P0,P1,h,d,r) for r in grid]; ratios=[]
    for a in range(len(grid)):
        for b in range(a+1,len(grid)):
            if adj and b!=a+1: continue
            ratios.append((C(grid[b])-C(grid[a]))/((1-d)*(X[a]-X[b])))
    R=np.concatenate(ratios); return R.min(),R.max()
def F_direct(P0,P1,h,d,grid,C,thH,thD,adj=False):
    X=[xr(P0,P1,h,d,r) for r in grid]
    for a in range(len(grid)):
        for b in range(len(grid)):
            if a==b or (adj and abs(a-b)!=1): continue
            # permanent move a->b at each pi; value to j: -th X_b - C(b)/(1-d) vs -th X_a - C(a)/(1-d) (flow cost under F is C of current rate)
            gains=[-th*X[b]-C(grid[b])/(1-d)-(-th*X[a]-C(grid[a])/(1-d)) for th in (thH,thD)]
            if np.any((gains[0]>=0)&(gains[1]>=0)): return False
    return True
if __name__=='__main__':
    rng=np.random.default_rng(1); mism=0; tot=0
    for t in range(3000):
        K=int(rng.integers(2,5)); d=rng.uniform(0.5,0.98)
        F0=np.sort(rng.random((K,K-1)),axis=1); F0=-np.sort(-F0,axis=0); F1=np.maximum(F0,np.sort(np.minimum(1,F0+0.5*rng.random((K,K-1))),axis=1)); F1=-np.sort(-F1,axis=0); F1=np.maximum(F1,F0)
        P0,P1=[np.diff(np.hstack([np.zeros((K,1)),F,np.ones((K,1))]),axis=1) for F in (F0,F1)]
        h=np.cumsum(rng.uniform(0.05,1,K)); n=int(rng.integers(1,5)); grid=np.sort(np.concatenate([[0,1],rng.random(n-1)])) if n>1 else np.array([0.,1.])
        p=rng.choice([1.0,2.0,0.5]); C=lambda r,p=p: r**p
        adj=bool(rng.integers(0,2)); y0,x0=bounds(P0,P1,h,d,grid,C,adj)
        thD=np.exp(rng.uniform(np.log(y0)-1,np.log(y0)+1)); thH=thD*np.exp(rng.uniform(0,3))
        pred=(thD<y0) and (thH>x0); tot+=1; mism+= pred!=F_direct(P0,P1,h,d,grid,C,thH,thD,adj)
    print('formula vs direct check of F:',tot,'draws,',mism,'mismatches')
    # core example
    d,k,m=0.95,(0.3,0.15),(0.9,0.3)
    P0=np.array([[1-k[0],k[0]],[1-m[0],m[0]]]); P1=np.array([[1-k[1],k[1]],[1-m[1],m[1]]]); h=np.array([0.,1.])
    for p in (1.0,2.0):
        C=lambda r,p=p: r**p
        for nm,grid in [('binary',np.array([0,1.])),('3-level',np.array([0,.5,1])),('11-level',np.linspace(0,1,11)),('101-level',np.linspace(0,1,101))]:
            for adj in (False,True):
                y0,x0=bounds(P0,P1,h,d,grid,C,adj); print(f"core, cost r^{p:.0f}, {nm}, {'one notch' if adj else 'any level'}: F iff theta_D < {y0:.3f} and theta_H > {x0:.3f}")
