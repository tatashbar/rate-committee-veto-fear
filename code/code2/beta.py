import numpy as np
from core import equilibria
d,k,m,c,phi=0.95,(0.3,0.15),(0.9,0.3),1.0,0.3
M=(0,1,1,0)
def AM(beta):
    if beta==0: return np.inf
    m1b=m[0]+beta*(m[1]-m[0])
    return ((1-d*(m1b-k[0]))/(d*beta*(k[0]-k[1]))-1)/(1-phi)
thD=4.0
for beta in [0,0.1,0.25,0.5,1.0]:
    ths=np.exp(np.linspace(np.log(4.01),np.log(400),300))
    Mset=[t for t in ths if M in equilibria([t,thD],c,d,k,m,beta=beta,phi=phi)]
    sup=max(Mset) if Mset else None
    nxt=min([t for t in ths if t>sup],default=None) if sup else None
    print(f"beta={beta}: formula thbar={AM(beta):.3f}; numerics: M exists up to {sup:.3f}" + (f", not at {nxt:.3f}" if nxt else " (whole grid)"))
