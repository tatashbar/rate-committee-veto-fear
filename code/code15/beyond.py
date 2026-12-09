"""For b in (b_d, 2.7] on a 0.005 mesh, min over a in (b, b+12] of the dove's hike gain g_D(a; a, b).
Positive means no hike boundary a > b, so no cutoff equilibrium with that b."""
import numpy as np
from cut2 import Pol, y
bd=2.305617705352
ag=lambda b: np.concatenate([b+np.array([1e-9,1e-6,1e-4,1e-3,0.005,0.01,0.02,0.05,0.1,0.2,0.35,0.5,0.75]),np.arange(b+1,b+12.01,0.5)])
o=open('beyond.txt','w'); o.write('# b  min_a gD(a;a,b)  argmin a-b\n'); worst=(9,0,0)
for b in np.arange(bd+0.005,2.7001,0.005):
    v=[]
    for a in ag(b):
        al,ga=Pol(a,b).ag([a]); v.append((y*al[0]-ga[0],a-b))
    m=min(v); o.write(f'{b:.4f} {m[0]:.6e} {m[1]:.3g}\n'); worst=min(worst,(m[0],b,m[1]))
print('worst',worst)
