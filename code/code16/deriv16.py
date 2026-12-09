"""At the 15 mesh points where the panel count changes inside the stencil, recompute s', s'', s''' with the
panel counts FROZEN at their left value and at their right value. Each frozen-count discrete s is smooth in b (panels move
with a and b, count fixed), so the Taylor argument applies to it on each side of the change point c in (b0-2h, b0+2h):
the left function on [b_prev, b0+2h] and the right function on [b0-2h, b_next]. Output deriv16.txt."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from multiprocessing import Pool as MP
import cut2
from cutcont import GL
FROZEN=None
def segs(a,b):
    L=min(b,-8)-30; U=max(a,25)+30; return [L,b,a,U]
def counts(a,b):
    p=segs(a,b); return tuple(max(1,int(np.ceil(hi-lo))) for lo,hi in zip(p[:-1],p[1:]))
def nodes_frozen(brk,L,U,w=1.0):
    a,b=max(brk),min(brk); p=[L,b,a,U]; Z=[];W=[]
    for (lo,hi),k in zip(zip(p[:-1],p[1:]),FROZEN):
        e=np.linspace(lo,hi,k+1)
        for u,v in zip(e[:-1],e[1:]): Z.append((v-u)/2*GL[0]+(v+u)/2); W.append((v-u)/2*GL[1])
    return np.concatenate(Z),np.concatenate(W)
cut2.nodes=nodes_frozen
from cut2 import Pol, y
def F(a,b): al,ga=Pol(a,b).ag([a]); return y*al[0]-ga[0]
def a_of(b,a0):
    a=a0
    for it in range(10):
        f=F(a,b); fa=(F(a+1e-6,b)-F(a-1e-6,b))/2e-6; st=f/fa; a-=st
        if abs(st)<1e-14*max(1,abs(a)): break
    assert abs(F(a,b))<1e-11, (b,F(a,b)); return a
def s_at(b,a): al,ga=Pol(a,b).ag([b]); return al[0]/ga[0]
def job(args):
    global FROZEN
    b0,a0,K=args; FROZEN=K; h=1e-3; S=[]; ap=a0
    for k in (-2,-1,0,1,2):
        b=b0+k*h; a=a_of(b,ap); ap=a; S.append(s_at(b,a))
    sm2,sm1,s0,sp1,sp2=S
    return b0,K,s0,(sm2-8*sm1+8*sp1-sp2)/(12*h),(-sm2+16*sm1-30*s0+16*sp1-sp2)/(12*h*h),(sp2-2*sp1+2*sm1-sm2)/(2*h**3)
if __name__=='__main__':
    D=np.loadtxt('deriv.txt'); D=D[np.argsort(D[:,0])]
    pts=D[D[:,6]>0]; jobs=[]
    for b0,a0 in pts[:,:2]:
        i=int(np.argmin(np.abs(D[:,0]-b0))); ap=(D[i+1,1]-D[i-1,1])/(D[i+1,0]-D[i-1,0])
        Kl=counts(a0-2e-3*ap,b0-2e-3); Kr=counts(a0+2e-3*ap,b0+2e-3)
        print(b0,ap,Kl,Kr,flush=True)
        # counts must use a at b0+-2h; a moves slowly (|da/db|<5), recompute with the a of the neighbour row if needed
        jobs+= [(b0,a0,Kl),(b0,a0,Kr)]
    with MP(2) as p, open('deriv16.txt','w') as o:
        o.write('# b0 counts s ds d2s d3s\n')
        for r in p.imap(job,jobs):
            o.write(f'{r[0]:.6f} {"/".join(map(str,r[1]))} {r[2]:.12e} {r[3]:.12e} {r[4]:.12e} {r[5]:.12e}\n'); o.flush()
