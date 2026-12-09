import numpy as np, sys
sys.path.insert(0,'../code2')
from kstate import build
def ag(Om,P,h,d,K):
    A,rate=build(Om,P,K); n=2*K
    X=np.linalg.solve(np.eye(n)-d*A,np.concatenate([h,h])); Z=np.linalg.solve(np.eye(n)-d*A,rate.astype(float))
    return np.array([d*(P[0,p]@X[0:K]-P[1,p]@X[K:2*K]) for p in range(K)]), np.array([1+d*(P[1,p]@Z[K:2*K]-P[0,p]@Z[0:K]) for p in range(K)])
