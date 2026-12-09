"""Direct solve of the cutoff equilibrium for a given hawk weight x on the decreasing branch: b with gam(b)/alpha(b)=x."""
import sys
from scipy.optimize import brentq
from cut2 import Pol, y
def a_of_b(b):
    f=lambda a: (lambda al,ga: y*al[0]-ga[0])(*Pol(a,b).ag([a]))
    lo=1.0 if b>-6 else 15.0
    return brentq(f,max(lo,b+0.05),25.0,xtol=1e-12)
def F(b,x):
    a=a_of_b(b); al,ga=Pol(a,b).ag([b]); return x*al[0]-ga[0]
for x in map(float,sys.argv[1:]):
    b=brentq(F,-7.5081,-3.13,args=(x,),xtol=1e-11); a=a_of_b(b); P=Pol(a,b); al,ga=P.ag([a,b])
    print(f'x={x:.6g} theta_H={3*x:.6g}: a={a:.8f} b={b:.8f}  gD(a)={y*al[0]-ga[0]:.2e} gH(b)={x*al[1]-ga[1]:.2e} gH(a)={x*al[0]-ga[0]:.4g} gD(b)={y*al[1]-ga[1]:.4g}')
