"""Check Lemma L: under (M),(D),(H), every map with an L state has max_{L} alpha >= delta(1-delta) max_{l in L} D(l),
D=(P0-P1)X*, X*=(I-dP1)^{-1}h. Also ratio (tightness)."""
import numpy as np, sys, collections
sys.path.insert(0,'../code2')
from kstate import chain, maps, build
def alpha(Om,P,h,d,K):
    A,rate=build(Om,P,K); n=2*K
    X=np.linalg.solve(np.eye(n)-d*A,np.concatenate([h,h]))
    return np.array([d*(P[0,p]@X[0:K]-P[1,p]@X[K:2*K]) for p in range(K)])
def rand_chain(K,rng):
    F0=np.sort(rng.random((K,K-1)),axis=1); F0=-np.sort(-F0,axis=0)
    F1=np.maximum(F0, np.sort(np.minimum(1,F0+rng.random((K,K-1))*rng.random()),axis=1)); F1=-np.sort(-F1,axis=0); F1=np.maximum(F1,F0)
    P=np.zeros((2,K,K))
    for i,F in enumerate((F0,F1)):
        Cm=np.hstack([F,np.ones((K,1))]); P[i]=np.diff(np.hstack([np.zeros((K,1)),Cm]),axis=1)
    return np.clip(P,0,None)
rng=np.random.default_rng(7); st=collections.Counter(); worst=9e9
for t in range(500):
    K=int(rng.integers(3,6)); d=float(rng.choice([0.5,0.8,0.9,0.95,0.99]))
    if t%2: P=chain(K,rng.uniform(0.2,0.95),rng.uniform(0,2),rng.uniform(0.1,1.5),rng.uniform(0.3,1.2))
    else: P=rand_chain(K,rng)
    h=np.cumsum(rng.uniform(0.01,1,K))
    Xs=np.linalg.solve(np.eye(K)-d*P[1],h); D=(P[0]-P[1])@Xs
    for Om in maps(K):
        Ls=[p for p in range(K) if Om[p]=='L']
        if not Ls: continue
        al=alpha(Om,P,h,d,K); lhs=al[Ls].max(); rhs=d*(1-d)*D[Ls].max(); st['maps']+=1
        if lhs<rhs-1e-12: st['viol']+=1
        if rhs>1e-12: worst=min(worst,lhs/rhs)
print(dict(st),'min ratio lhs/rhs',worst)
