"""s(b) = alpha(b)/gam(b) along the curve, where a(b) solves the dove's indifference y*alpha(a)=gam(a).
At every unique mesh point b of the fine meshes (curve_fine.txt, curve_dov.txt), s is recomputed at b + k h, k = -2..2, h = 1e-3, each with a(b+kh)
re-solved to xtol 1e-14. Five-point stencils give s', s'' and s'''. These are derivatives of the discrete solution, which is
smooth in (a, b) because the panels are broken at a and b and move with them (checked: the panel count does not change
inside any stencil). Output deriv.txt: b a s s' s'' s''' panelcount_changes"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from multiprocessing import Pool as MP
from scipy.optimize import brentq
from cut2 import Pol, y
from cutcont import nodes
def F(a,b): al,ga=Pol(a,b).ag([a]); return y*al[0]-ga[0]
def a_of(b,a0):
    """Newton on the dove's indifference, slope by central difference; |F| at the root is reported by the caller's check."""
    a=a0
    for it in range(8):
        f=F(a,b); fa=(F(a+1e-6,b)-F(a-1e-6,b))/2e-6; st=f/fa; a-=st
        if abs(st)<1e-14*max(1,abs(a)): break
    if abs(F(a,b))>1e-11: raise RuntimeError(b)
    return a
def s_at(b,a): al,ga=Pol(a,b).ag([b]); return al[0]/ga[0]
def npan(a,b):
    L=min(b,-8)-30; U=max(a,25)+30; return len(nodes([a,b],L,U,1.0)[0])
def job(ba):
  try:
    return job1(ba)
  except Exception as e:
    return (ba[0],ba[1],np.nan,np.nan,np.nan,np.nan,-1)
def job1(ba):
    b0,a0=ba; h=1e-3; S=[]; A=[]; P=[]
    ap=a0
    for k in (-2,-1,0,1,2):
        b=b0+k*h; a=a_of(b,ap); ap=a; A.append(a); S.append(s_at(b,a)); P.append(npan(a,b))
    sm2,sm1,s0,sp1,sp2=S
    d1=(sm2-8*sm1+8*sp1-sp2)/(12*h); d2=(-sm2+16*sm1-30*s0+16*sp1-sp2)/(12*h*h); d3=(sp2-2*sp1+2*sm1-sm2)/(2*h**3)
    return b0,A[2],s0,d1,d2,d3,len(set(P))-1
if __name__=='__main__':
    rows={}
    for fn in ('../code13/curve_fine.txt','../code14/curve_dov.txt'):
        for l in open(fn):
            f=l.split()
            if l.startswith('#') or len(f)<10 or f[3]!='|': continue
            rows[round(float(f[0]),6)]=float(f[4])
    pairs=[(b,a) for b,a in sorted(rows.items()) if b>-7.5045]   # b_inf=-7.50812; stencil needs b-2h > b_inf
    with MP(4) as p, open('deriv.txt','w') as o:
        o.write('# b a s ds d2s d3s panel_changes\n')
        for r in p.imap(job,pairs):
            o.write(' '.join(f'{v:.12e}' for v in r[:-1])+f' {r[-1]}\n'); o.flush()
