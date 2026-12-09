"""From a curve file (b, a(b), alpha, gam), the hawk weight x(b)=gam(b)/alpha(b) at which (a(b),b) is a
cutoff equilibrium, and the global vote check for that x on 22,001 points of [-60,160]:
 status quo 0: hike iff min(gH,gD)>=0 must hold exactly for p>=a;  status quo 1: cut iff max(gH,gD)<=0 exactly for p<=b."""
import sys, numpy as np
from multiprocessing import Pool as MP
from cut2 import Pol, y
ps=np.linspace(-60,160,22001)
def job(row):
    b,a=row; P=Pol(a,b); al,ga=P.ag(ps); alb,gab=P.ag([a,b])
    x=gab[1]/alb[1]
    if not (alb[1]>0 and x>y): return b,a,x,alb[0],alb[1],None
    gH=x*al-ga; gD=y*al-ga
    hike=np.minimum(gH,gD)>=0; cut=np.maximum(gH,gD)<=0
    nb0=np.abs(ps-a)>1e-6; nb1=np.abs(ps-b)>1e-6
    bad0=np.sum((hike!=(ps>=a))[nb0]); bad1=np.sum((cut!=(ps<=b))[nb1])
    # margins away from the boundaries (|p-a|,|p-b|>0.05)
    far0=np.abs(ps-a)>0.05; far1=np.abs(ps-b)>0.05
    m0=np.min(np.abs(np.minimum(gH,gD))[far0]); m1=np.min(np.abs(np.maximum(gH,gD))[far1])
    return b,a,x,alb[0],alb[1],(bad0,bad1,m0,m1,x*alb[0]-gab[0],y*alb[1]-gab[1])
if __name__=='__main__':
    rows=[]
    for l in open(sys.argv[1]):
        if l.startswith('#'): continue
        f=l.split()
        if int(f[2])>=1: rows.append((float(f[0]),float(f[4])))
    with MP(4) as p, open(sys.argv[2],'w') as o:
        o.write('# b a x(b) alpha(a) alpha(b) | mismatches0 mismatches1 margin0 margin1 gH(a) gD(b)\n')
        for b,a,x,aa,ab,r in p.imap(job,rows):
            s=f'{b:.4f} {a:.8f} {x:.8e} {aa:.4e} {ab:.4e}'
            if r: s+=' | %d %d %.3e %.3e %.4e %.4e'%r
            o.write(s+'\n'); o.flush()
