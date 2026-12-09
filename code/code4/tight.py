"""Performance-difference bound. For every map O with an L state, hawk ceiling
xbar^O (min tau over L states with alpha>0; inf if none... hawk consents at all L) satisfies
xbar^O <= 1/(delta * min_pi D1(pi)), D1=(P0-P1)X1, X1=(I-dP1)^{-1}h.  The loop runs 400 chains: 200 random monotone chains (rand_chain) and 200 discretized AR(1) chains (chain).
A ceiling is counted under 'viol' if it exceeds the bound by more than the relative tolerance 1e-9;
tight_detail.py lists these cases."""
import numpy as np, sys, collections
sys.path.insert(0,'../code2'); sys.path.insert(0,'../code3')
from kstate import chain, maps, build
from lemmaL import rand_chain
def ag(Om,P,h,d,K):
    A,rate=build(Om,P,K); n=2*K
    X=np.linalg.solve(np.eye(n)-d*A,np.concatenate([h,h])); Z=np.linalg.solve(np.eye(n)-d*A,rate.astype(float))
    al=np.array([d*(P[0,p]@X[0:K]-P[1,p]@X[K:2*K]) for p in range(K)]); ga=np.array([1+d*(P[1,p]@Z[K:2*K]-P[0,p]@Z[0:K]) for p in range(K)])
    return al,ga
rng=np.random.default_rng(21); st=collections.Counter(); tight=[]
for t in range(400):
    K=int(rng.integers(3,6)); d=float(rng.choice([0.5,0.8,0.9,0.95,0.99]))
    P=chain(K,rng.uniform(0.2,0.95),rng.uniform(0,2),rng.uniform(0.1,1.5),rng.uniform(0.3,1.2)) if t%2 else rand_chain(K,rng)
    h=np.cumsum(rng.uniform(0.01,1,K))
    X1=np.linalg.solve(np.eye(K)-d*P[1],h); D=(P[0]-P[1])@X1; B=1/(d*D.min())
    best=0
    for Om in maps(K):
        Ls=[p for p in range(K) if Om[p]=='L']
        if not Ls: continue
        al,ga=ag(Om,P,h,d,K)
        cs=[ga[p]/al[p] for p in Ls if al[p]>0]
        if not cs: st['no_pos_alpha']+=1; continue
        xb=min(cs); st['maps']+=1
        if xb>B*(1+1e-9): st['viol']+=1
        best=max(best,xb)
    tight.append(best/B)
print(dict(st),'max over maps ceiling / bound: min %.3f median %.3f max %.3f'%(min(tight),np.median(tight),max(tight)))
