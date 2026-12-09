"""The dove's hike-boundary curve a(b) does not depend on the hawk's weight, because a cutoff pair (a,b)
fixes the policy and hence alpha, gam.  For each b: all roots a in (b, 151] of gD(a;a,b)=y*alpha(a)-gam(a)=0 (coarse
a-scan, step 1, then brentq).  Then x(b)=gam(b)/alpha(b) is the unique hawk weight for which the hawk binds at b."""
import sys, numpy as np
from multiprocessing import Pool as MP
from scipy.optimize import brentq
from cut2 import Pol, y
def gD(a,b):
    P=Pol(a,b); al,ga=P.ag([a]); return y*al[0]-ga[0]
def job(b):
    grid=np.concatenate([[b+0.02],np.arange(np.ceil(b)+1,40,1.0),np.arange(40,152,4.0)])
    v=[gD(a,b) for a in grid]; roots=[]
    for i in range(len(grid)-1):
        if v[i]==0 or v[i]*v[i+1]<0: roots.append(brentq(gD,grid[i],grid[i+1],args=(b,),xtol=1e-10))
    out=[]
    for a in roots:
        P=Pol(a,b); al,ga=P.ag([a,b]); out.append((a,al[0],ga[0],al[1],ga[1]))
    return b,v[0],out
if __name__=='__main__':
    b0,b1,st,fn=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
    bs=np.round(np.arange(b0,b1+1e-9,st),6)
    with MP(4) as p, open(fn,'w') as f:
        f.write('# b  gD(b+0.02)  nroots | a alpha(a) gam(a) alpha(b) gam(b) x(b)=gam(b)/alpha(b)\n')
        for b,v0,out in p.imap(job,bs):
            s=f'{b:.4f} {v0:.4e} {len(out)}'
            for a,aa,ga,ab,gb in out: s+=f' | {a:.8f} {aa:.6e} {ga:.6e} {ab:.6e} {gb:.6e} {gb/ab:.8e}'
            f.write(s+'\n'); f.flush()
