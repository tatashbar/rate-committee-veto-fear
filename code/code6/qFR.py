"""Q' under (F)+(R) on random monotone chains (not Gaussian-type): equilibria with x>X_R, y<y_F, any L state in R?"""
import numpy as np, sys, collections
sys.path.insert(0,'../code2'); sys.path.insert(0,'../code3')
from kstate import maps, is_eq
def rand_chain_R(K,rng):
    while True:
        F0=np.sort(rng.random((K,K-1)),axis=1); F0=-np.sort(-F0,axis=0)
        F1=np.maximum(F0,np.sort(np.minimum(1,F0+rng.random((K,K-1))*rng.uniform(0.3,1)),axis=1)); F1=-np.sort(-F1,axis=0); F1=np.maximum(F1,F0)
        F1[1:]=np.maximum(F1[1:],F0[:-1]); F1=np.sort(F1,axis=1); F1=-np.sort(-F1,axis=0)
        if not (np.all(F1[1:]>=F0[:-1]-1e-12) and np.all(F1>=F0-1e-12)): continue
        P=np.zeros((2,K,K))
        for i,F in enumerate((F0,F1)): P[i]=np.diff(np.hstack([np.zeros((K,1)),F,np.ones((K,1))]),axis=1)
        if np.all(P>=-1e-12): return np.clip(P,0,None)
if __name__=='__main__':
  rng=np.random.default_rng(int(sys.argv[1])); st=collections.Counter(); bad=[]
  while st['chains']<int(sys.argv[2]):
      K=int(rng.integers(3,6)); d=float(rng.uniform(0.6,0.98)); P=rand_chain_R(K,rng); tg=rng.uniform(0.5,K-1.5); h=(np.arange(K)-tg)**2
      X1=np.linalg.solve(np.eye(K)-d*P[1],h); X0=np.linalg.solve(np.eye(K)-d*P[0],h); D1=(P[0]-P[1])@X1; Dx=X0-X1; R=D1>0
      if R.all() or not R.any() or Dx.min()<=0: continue
      st['chains']+=1; XR=1/(d*D1[R].min()); yF=1/((1-d)*Dx.max())
      for _ in range(4):
          x=XR*np.exp(rng.uniform(0.01,1.5)); y=min(yF,x)*np.exp(-rng.uniform(0.01,4))
          for Om in maps(K):
              if is_eq(Om,[x,y],1.0,d,P,h,K):
                  st['eq']+=1
                  if any(R[p] for p in range(K) if Om[p]=='L'): st['bad']+=1
                  if any(p>tg for p in range(K) if Om[p]=='L'): st['above']+=1; bad.append((''.join(Om),round(x/XR,2),round(tg,2)))
  print(dict(st),bad[:5])
