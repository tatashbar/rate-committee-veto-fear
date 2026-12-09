"""b_inf: the point on the dove's curve where alpha(b)=0 (hawk weight -> infinity); compare c* = -7.508118 (../code11/cont.py)."""
from scipy.optimize import brentq
from cut2 import Pol, y
def a_of_b(b, lo=19.6, hi=19.9):
    f=lambda a: (lambda P: (lambda al,ga: y*al[0]-ga[0])(*P.ag([a])))(Pol(a,b))
    return brentq(f,lo,hi,xtol=1e-12)
def alb(b):
    a=a_of_b(b); al,ga=Pol(a,b).ag([b]); return al[0]
bi=brentq(alb,-7.6,-7.45,xtol=1e-10); a=a_of_b(bi)
print('b_inf=%.8f  a(b_inf)=%.8f'%(bi,a))
