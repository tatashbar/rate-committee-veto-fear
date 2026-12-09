"""(1) X_D = 1/(d min D1) falls with delta under (M),(D),(H). (2) For responsive maps A with monotone kernel P_A,
every tau_A(pi) (pi not in A) falls with delta. Gaussian-type and random monotone chains."""
import numpy as np, sys, collections, itertools
sys.path.insert(0,'../code2'); sys.path.insert(0,'../code3')
from kstate import chain
from lemmaL import rand_chain
def XD(P,h,d,K):
    X1=np.linalg.solve(np.eye(K)-d*P[1],h); return 1/(d*((P[0]-P[1])@X1).min())
def tauA(A,P,h,d,K):
    PA=np.array([P[1,p] if A[p] else P[0,p] for p in range(K)])
    X=np.linalg.solve(np.eye(K)-d*PA,h); Z=np.linalg.solve(np.eye(K)-d*PA,np.array(A,float))
    return (1-d*(P[0]-P[1])@Z)/(d*(P[0]-P[1])@X)
def monotone(M):
    C=np.cumsum(M,axis=1); return np.all(np.diff(C,axis=0)<=1e-12)
rng=np.random.default_rng(4); st=collections.Counter()
for t in range(600):
    K=int(rng.integers(3,6))
    P=chain(K,rng.uniform(0.2,0.95),rng.uniform(0,2),rng.uniform(0.1,2.5),rng.uniform(0.3,1.2)) if t%2 else rand_chain(K,rng)
    h=np.cumsum(rng.uniform(0.01,1,K))
    ds=np.linspace(0.3,0.99,25)
    xs=[XD(P,h,d,K) for d in ds]; st['chains']+=1; st['XD_mono']+=np.all(np.diff(xs)<0)
    for A in itertools.product([0,1],repeat=K):
        if all(A) or not any(A): continue
        PA=np.array([P[1,p] if A[p] else P[0,p] for p in range(K)])
        mono=monotone(PA)
        T=np.array([tauA(A,P,h,d,K) for d in ds]); off=[p for p in range(K) if not A[p]]
        dec=np.all((np.diff(T[:,off],axis=0)<1e-12)|(T[1:,off]<=0))
        up=all(A[p]<=A[p+1] for p in range(K-1)); st["fail_upper"]+= mono and up and not dec; st["fail_nonupper"]+= mono and (not up) and not dec
        st["maps"]+=1; st["maps_mono"]+=mono; st['mono_dec']+= mono and dec; st['nonmono_dec']+= (not mono) and dec
print(dict(st))
