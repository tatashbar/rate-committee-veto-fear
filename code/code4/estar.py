"""Theorem E*: for ANY chain and harm with D1=(P0-P1)(I-dP1)^{-1}h > 0 everywhere, every map's hawk ceiling
(hawk consents at all L states) is <= X_D = 1/(d min D1), with equality for the single-L map at argmin D1.
Test on arbitrary (non-monotone) random chains and harms. Ceiling computed exactly: max x with x*alpha<=gamma at all L states."""
import numpy as np, sys, collections
sys.path.insert(0,'../code2')
from kstate import maps
from tight import ag
rng=np.random.default_rng(99); st=collections.Counter(); ratios=[]
while st['chains']<300:
    K=int(rng.integers(2,6)); d=float(rng.choice([0.5,0.8,0.9,0.95,0.99]))
    P=rng.dirichlet(np.ones(K)*0.7,size=(2,K)); h=rng.normal(size=K)*2
    X1=np.linalg.solve(np.eye(K)-d*P[1],h); D1=(P[0]-P[1])@X1
    if D1.min()<=0: continue
    st['chains']+=1; XD=1/(d*D1.min()); best=-np.inf
    for Om in maps(K):
        Ls=[p for p in range(K) if Om[p]=='L']
        if not Ls: continue
        al,ga=ag(Om,P,h,d,K)
        # hawk consents at all L states for x in a set; find sup x>0 with x*al<=ga at all L
        ub=np.inf; ok=True
        for p in Ls:
            if al[p]>0: ub=min(ub,ga[p]/al[p])
            elif al[p]<0 and ga[p]<0: ub=min(ub, -np.inf if True else 0)  # x*al<=ga with al<0 needs x>=ga/al>0: lower bound only
        st['maps']+=1
        if ub==np.inf: st['unbounded']+=1; continue
        if ub>XD*(1+1e-9): st['viol']+=1
        best=max(best,ub)
    ratios.append(best/XD)
print(dict(st),'max ceiling/X_D: min %.6f max %.6f'%(min(ratios),max(ratios)))
