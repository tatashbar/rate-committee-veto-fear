"""The low end of the dovish branch. b_d solves y*alpha(c)=gam(c) for the policy a=b=c (one decision
maker with the dove's weight). Then a fine b-mesh on [2.29, b_d]: a(b) from the dove's indifference with a in (b, b+0.05],
x(b)=gam(b)/alpha(b). Also checks that for b in (b_d, 2.33] the dove's gain at a=b+eps is already positive (no root a>b)."""
import numpy as np
from scipy.optimize import brentq
from cut2 import Pol, y
def gD(a,b): al,ga=Pol(a,b).ag([a]); return y*al[0]-ga[0]
def Fd(c): return gD(c,c)
bd=brentq(Fd,2.29,2.32,xtol=1e-13)
P=Pol(bd,bd); al,ga=P.ag([bd]); print(f'b_d={bd:.10f}  alpha={al[0]:.8f} gam={ga[0]:.8f} x=gam/alpha={ga[0]/al[0]:.10f} y={y:.10f}')
out=open('lowend.txt','w'); out.write(f'# b_d={bd:.12f}\n# b a a-b alpha(b) gam(b) x(b) x-y gD(b+1e-9,b)\n')
for b in np.concatenate([np.arange(2.29,bd-1e-3,1e-3),bd-np.array([1e-3,5e-4,2e-4,1e-4,5e-5,2e-5,1e-5,5e-6,2e-6,1e-6,5e-7,2e-7,1e-7])]):
    g0=gD(b+1e-9,b)
    try: a=brentq(lambda a: gD(a,b), b+1e-9, b+0.05, xtol=1e-14)
    except ValueError: out.write(f'{b:.9f} noroot gD(b+)={g0:.3e}\n'); continue
    al,ga=Pol(a,b).ag([b]); x=ga[0]/al[0]
    out.write(f'{b:.9f} {a:.12f} {a-b:.3e} {al[0]:.9f} {ga[0]:.9f} {x:.12f} {x-y:.4e} {g0:.4e}\n'); out.flush()
for b in np.arange(bd+1e-6, 2.3301, 5e-4):
    out.write(f'beyond {b:.6f} gD(b+1e-9,b)={gD(b+1e-9,b):.4e} gD(b+0.05,b)={gD(b+0.05,b):.4e}\n')
