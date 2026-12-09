import sys, numpy as np, itertools
sys.path.insert(0,'../code2'); sys.path.insert(0,'../code3')
from kstate import chain
from tight import ag
# (1) the (P) example
P=chain(5,0.51,0.41,1.37,0.49); h=np.arange(5,dtype=float); d=0.9
for tail in itertools.product('HLS',repeat=2):
    Om=('S','L','H')+tail; al,ga=ag(Om,P,h,d,5)
    if np.any(al<=0): print('(P) example',''.join(Om),'alpha',al.round(4))
# (2) margins of non-hysteresis examples: min over states/members of |g|
for (K,dd,rho,a,b,s,hp,x,y,m) in [(3,0.97,0.5949,0.7345,0.5538,0.7007,1,1.3713,0.4279,'SSL'),(3,0.95,0.8625,0.152,0.3373,0.7432,2,0.8639,0.3702,'LSL')]:
    P=chain(K,rho,a,b,s); hh=np.arange(K,dtype=float)**hp; al,ga=ag(m,P,hh,dd,K)
    g=np.concatenate([x*al-ga,y*al-ga]); print('margin',m,'min |g| =',round(np.abs(g).min(),4))
# (4) top-rate bound, core three-level: the performance-difference (PD) bound against a cruder bound
dd=0.95; k=(0.3,0.15); mu=(0.9,0.3)
P0=np.array([[1-k[0],k[0]],[1-mu[0],mu[0]]]); P1=np.array([[1-k[1],k[1]],[1-mu[1],mu[1]]]); h=np.array([0.,1.])
X1=np.linalg.solve(np.eye(2)-dd*P1,h); D1=(P0-P1)@X1
for p in (1,2):
    C=lambda r: r**p
    old=(C(1)-C(0))/(dd*(1-dd)**2*min(((1-r)*D1).min() for r in (0,0.5)))
    new=max(((C(1)-C(r))/(dd*(1-r)*D1)).max() for r in (0,0.5))
    print('top-rate bound cost r^%d: cruder bound %.1f, PD %.3f'%(p,old,new))
