"""Fine check that the hawk can never bind the hike boundary (needs gam(a)<=0 with alpha(a)<=0).
b on a 0.25 mesh of [-10,3] and a 1.0 mesh of [-55,-10]; a at b+{0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.35,0.5,0.75,1.0},
then a 0.25 mesh up to b+10, then 1.0 up to 40, then 4.0 up to 151. Reports min gam(a) overall and over points with alpha(a)<=0."""
import sys, numpy as np
from multiprocessing import Pool as MP
from cut2 import Pol
def job(b):
    near=b+np.array([0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.35,0.5,0.75,1.0])
    grid=np.concatenate([near,np.arange(b+1.25,b+10,0.25),np.arange(np.ceil(b+10),40,1.0),np.arange(40,152,4.0)])
    grid=grid[grid<=151.5]; out=[]
    for a in grid:
        al,ga=Pol(a,b).ag([a]); out.append((a,al[0],ga[0]))
    o=np.array(out); i=np.argmin(o[:,2]); neg=o[:,1]<=0
    j=np.argmin(np.where(neg,o[:,2],np.inf)) if neg.any() else None
    return b,o[i,0],o[i,2], (round(o[j,0],4),round(o[j,1],4),round(o[j,2],6)) if j is not None else None, len(grid)
if __name__=='__main__':
    bs=np.concatenate([np.arange(-55,-10,1.0),np.arange(-10,3.001,0.25)])
    with MP(int(sys.argv[1]) if len(sys.argv)>1 else 2) as p, open('hawkhike2.txt','w') as f:
        f.write('# b | a at min gam, min gam | (a, alpha, gam) at min gam among alpha(a)<=0 | n_a\n')
        for b,a,g,neg,n in p.imap(job,bs):
            f.write(f'{b:.3f} | {a:.4f} {g:.6e} | {neg} | {n}\n'); f.flush()
