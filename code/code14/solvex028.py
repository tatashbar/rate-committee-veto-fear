"""Direct solve of the dovish-branch cutoff equilibrium at x=0.28 (theta_H=0.84), b in [-2.0,-1.3]."""
import sys; sys.path.insert(0,'../code13')
from scipy.optimize import brentq
from cut2 import Pol, y
def a_of_b(b):
    f=lambda a: (lambda al,ga: y*al[0]-ga[0])(*Pol(a,b).ag([a]))
    return brentq(f,b+0.05,25.0,xtol=1e-12)
def F(b,x):
    a=a_of_b(b); al,ga=Pol(a,b).ag([b]); return x*al[0]-ga[0]
x=0.28; b=brentq(F,-2.0,-1.3,args=(x,),xtol=1e-11); a=a_of_b(b)
print(f'x={x} a={a:.8f} b={b:.8f}')
