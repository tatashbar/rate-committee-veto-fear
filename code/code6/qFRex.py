import numpy as np, sys
sys.path.insert(0,'../code2'); sys.path.insert(0,'.')
from kstate import maps, is_eq
from agl import ag
from qFR import rand_chain_R
rng=np.random.default_rng(1); n=0
while True:
    K=int(rng.integers(3,6)); d=float(rng.uniform(0.6,0.98)); P=rand_chain_R(K,rng); tg=rng.uniform(0.5,K-1.5); h=(np.arange(K)-tg)**2
    X1=np.linalg.solve(np.eye(K)-d*P[1],h); X0=np.linalg.solve(np.eye(K)-d*P[0],h); D1=(P[0]-P[1])@X1; Dx=X0-X1; R=D1>0
    if R.all() or not R.any() or Dx.min()<=0: continue
    XR=1/(d*D1[R].min()); yF=1/((1-d)*Dx.max())
    for _ in range(4):
        x=XR*np.exp(rng.uniform(0.01,1.5)); y=min(yF,x)*np.exp(-rng.uniform(0.01,4))
        for Om in maps(K):
            if is_eq(Om,[x,y],1.0,d,P,h,K) and any(R[p] for p in range(K) if Om[p]=='L'):
                al,ga=ag(Om,P,h,d,K); g=np.concatenate([x*al-ga,y*al-ga])
                np.set_printoptions(precision=4,suppress=True)
                print('K',K,'d',round(d,4),'target',round(tg,4),'map',''.join(Om),'x',round(x,3),'y',round(y,3),'XR',round(XR,3),'yF',round(yF,3))
                print('P0',P[0],'\nP1',P[1],'\nD1',D1,'Dx',Dx,'alpha',al,'gamma',ga,'min|g|',np.abs(g).min()); sys.exit()
