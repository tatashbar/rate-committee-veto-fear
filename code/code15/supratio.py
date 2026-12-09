"""Sup over p of V(p)/w(p) for V = X, Z (both status quos), at 26 points spread along the curve.
Used for the rounding-error budget: every sum in the residual and the gains has nonnegative terms, so its float error is at
most gamma_N times its value (Higham, Accuracy and Stability, Lemma 3.1 / eq. 3.4)."""
import numpy as np
from cut2 import Pol
from cutcont import d, rho, AR
lam,kap,eta=0.5,1e4,np.exp(-60.0); wgt=lambda p: kap+p*p+eta*np.cosh(lam*p)
rows=[]
for fn in ('../code13/curve_fine.txt','../code14/curve_dov.txt'):
    for l in open(fn):
        f=l.split()
        if l.startswith('#') or len(f)<10 or f[3]!='|': continue
        rows.append((float(f[0]),float(f[4])))
rows=sorted(rows); pick=rows[::20]+[rows[-1]]
ps=np.linspace(-450,450,9001); worst={'X':0,'Z':0}
for b,a in pick:
    P=Pol(a,b)
    r0=(ps>=a).astype(int); r1=1-(ps<=b).astype(int)
    for q,rq in ((0,r0),(1,r1)):
        PX=np.where(rq==0,P.P(P.X,0,ps),P.P(P.X,1,ps)); PZ=np.where(rq==0,P.P(P.Zr,0,ps),P.P(P.Zr,1,ps))
        X=ps**2+d*PX; Z=rq+d*PZ
        worst['X']=max(worst['X'],np.max(X/wgt(ps))); worst['Z']=max(worst['Z'],np.max(Z/wgt(ps)))
    print(f'{b:.3f} {a:.4f} supX/w={worst["X"]:.5f} supZ/w={worst["Z"]:.3e}',flush=True)
print('FINAL',worst)
