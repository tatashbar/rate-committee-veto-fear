"""Transversality of the gains at every 5th mesh point of the curve (deriv.txt): g_D'(a), g_H'(b) by central
differences (step 1e-5), and the number of sign changes of g_D and g_H on a 0.01 grid of [-60,160]."""
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from multiprocessing import Pool as MP
from cut2 import Pol, y
def job(ba):
    b,a=ba; P=Pol(a,b); al,ga=P.ag([a,b]); x=ga[1]/al[1]; e=1e-5
    A,G=P.ag([a-e,a+e,b-e,b+e]); gDp=(y*(A[1]-A[0])-(G[1]-G[0]))/(2*e); gHp=(x*(A[3]-A[2])-(G[3]-G[2]))/(2*e)
    ps=np.linspace(-60,160,22001); A2,G2=P.ag(ps); sc=lambda v: int(np.sum(np.sign(v[1:])!=np.sign(v[:-1])))
    return b,a,3*x,gDp,gHp,sc(y*A2-G2),sc(x*A2-G2)
if __name__=='__main__':
    D=np.loadtxt('deriv.txt'); D=D[np.argsort(D[:,0])][::5]
    with MP(4) as p: R=p.map(job,[(r[0],r[1]) for r in D])
    R=np.array(R); np.savetxt('gslope15.txt',R,fmt='%.6g',header='b a thetaH gD\'(a) gH\'(b) S-(gD) S-(gH)')
    i=np.argmin(R[:,3]); j=np.argmin(R[:,4])
    print('N',len(R),'min gD\'(a)',R[i,3],'at b',R[i,0],' min gH\'(b)',R[j,4],'at b',R[j,0],' sign-change counts',set(R[:,5]),set(R[:,6]))
