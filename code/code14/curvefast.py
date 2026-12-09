"""Dovish branch at step 0.02 by continuation (a bracketed around the previous root, widened until a sign change).
Uniqueness of the hike root per b is from the full a-scans of curve.py (0.5 mesh, ../code13/curve_coarse.txt) and of the first 48 rows here (full scan,
curve_dov_partial.txt). Same output format as curve.py."""
import sys, numpy as np
from scipy.optimize import brentq
from cut2 import Pol, y
def gD(a,b):
    al,ga=Pol(a,b).ag([a]); return y*al[0]-ga[0]
if __name__=='__main__':
    b0,b1,st,a0,fn=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
    f=open(fn,'w'); f.write('# b  gD(b+0.02)  nroots | a alpha(a) gam(a) alpha(b) gam(b) x(b)=gam(b)/alpha(b)\n')
    a=a0
    for b in np.round(np.arange(b0,b1+1e-9,st),6):
        w=0.3
        ok=True
        while True:
            lo=max(b+0.005,a-w); hi=a+w
            if gD(lo,b)*gD(hi,b)<0: break
            w*=2
            if w>40: ok=False; break
        if not ok:
            f.write(f'{b:.4f} {gD(b+0.02,b):.4e} 0\n'); f.flush(); continue
        a=brentq(gD,lo,hi,args=(b,),xtol=1e-11); P=Pol(a,b); al,ga=P.ag([a,b])
        f.write(f'{b:.4f} {gD(b+0.02,b):.4e} 1 | {a:.8f} {al[0]:.6e} {ga[0]:.6e} {al[1]:.6e} {ga[1]:.6e} {ga[1]/al[1]:.8e}\n'); f.flush()
