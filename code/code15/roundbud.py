"""A stated rounding-error budget, added to the discretisation bounds of validate2.py at all 510 rows of val_all.txt
(494 distinct values of b, of which 491 are mesh points of the curve; see ../supplement/mesh_summary.py).
Every sum involved (the Nystrom sums, the fine-rule integral, P_r X_r, P_r Z_r) has nonnegative terms, so its float64 error is
at most gamma_N = N u/(1 - N u) times its value (Higham 2002, eq. 3.4), u = 2^-53.
  residual Q at p: fine rule (2,560 terms) of V~ (4,057 terms each), minus T_h V_h (4,057 terms), plus pdf ulps:
      |fl(Q) - Q| <= 11,000 u (T V)(p) <= 11,000 u V(p)/d,   so  ||Q_round||_w <= 11,000 u sup(V/w)/d
  sup X/w = 1.637, sup Z/w = 3.31e-3 at 26 curve points (supratio.py); we use 1.1 times these.
  gains: alpha = d(P0X0 - P1X1) is two 4,060-term sums, so |fl - exact| <= 4,060 u d (P0X0+P1X1) <= 4,060 u d sX (Ew0+Ew1)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from cutcont import d, rho, AR, y
u=2.0**-53; sX,sZ=1.1*1.6369633,1.1*3.3091025e-3; beta=0.9768565534
lam,kap,eta=0.5,1e4,np.exp(-60.0)
wgt=lambda p: kap+p*p+eta*np.cosh(lam*p)
Ew=lambda m: kap+m*m+1+eta*np.exp(lam*lam/2)*np.cosh(lam*m)
A=np.loadtxt('../code14/val_all.txt')
b,a,QX,QZ,eX,eZ,da_a,dg_a,da_b,dg_b,nwa,nwg,fa,fg,mnX,mnZ,alb,gab=A.T
QXr=11000*u*sX/d; QZr=11000*u*sZ/d
eXr=d*QXr/(1-beta); eZr=d*QZr/(1-beta); eXt=eX+eXr; eZt=eZ+eZr
def rerr(p):
    """rounding part only: propagated solve error + pointwise residual rounding (11,000 u T_rV_r <= 11,000 u s Ew) + gain sums"""
    S=Ew(rho*p+AR[0])+Ew(rho*p+AR[1])
    return d*(eXr*S+11000*u*sX*S)+4060*u*d*sX*S, d*(eZr*S+11000*u*sZ*S)+4060*u*d*sZ*S
# the columns of val_all.txt already hold the discretisation part (computed residual, propagated error, narrow-vs-wide)
dAa=da_a+nwa+rerr(a)[0]; dGa=dg_a+nwg+rerr(a)[1]; dAb=da_b+nwa+rerr(b)[0]; dGb=dg_b+nwg+rerr(b)[1]
pf=np.linspace(-60,160,2201); rA=max(rerr(p)[0] for p in pf); rG=max(rerr(p)[1] for p in pf)
x=gab/alb; s=alb/gab
ds=(dAb+s*dGb)/(gab-dGb)
dAf=fa+rA; dGf=fg+rG
print(f'||Q_X round||_w <= {QXr:.3e} (computed residual max {QX.max():.2e});  ||Q_Z round||_w <= {QZr:.3e}')
print(f'rounding-only: e_X {eXr:.3e}, e_Z {eZr:.3e}; max over [-60,160] rounding dα {rA:.3e} dγ {rG:.3e}')
print(f'||e_X||_w <= {eXt.max():.3e}, ||e_Z||_w <= {eZt.max():.3e}')
print(f'|Δα| at a,b <= {max(dAa.max(),dAb.max()):.3e}; |Δγ| at a,b <= {max(dGa.max(),dGb.max()):.3e}')
print(f'max over [-60,160]: |Δα| <= {dAf.max():.3e}, |Δγ| <= {dGf.max():.3e}')
print(f'dove gain at a: {(y*dAa+dGa).max():.3e}; hawk gain at b, own weight: {(x*dAb+dGb).max():.3e} (max x on mesh {x.max():.1f})')
print(f'|Δs| at b <= {ds.max():.3e}  (min gamma(b) {gab.min():.4f})')
print(f'w=100/3 over [-60,160]: {(100/3*dAf+dGf).max():.3e}  (margin 0.025 -> factor {0.025/(100/3*dAf+dGf).max():.0f})')
# compare with s differences along each mesh file
for lo,hi,nm in ((-7.57,-1.99,'hawkish fine'),(-2.31,2.31,'dovish fine')):
    m=(b>lo)&(b<hi); bb,k=np.unique(np.round(b[m],6),return_index=True); ss=s[m][k]; dd=ds[m][k]
    dif=np.abs(np.diff(ss)); print(f'{nm}: min |s(b_i+1)-s(b_i)| = {dif.min():.3e} at b={bb[np.argmin(dif)]:.2f}; max 2|Δs| = {2*dd.max():.3e}')
np.savetxt('roundbud.txt',np.c_[b,a,dAa,dGa,dAb,dGb,dAf,dGf,ds,s],fmt='%.6e',header='b a dal(a) dga(a) dal(b) dga(b) max_dal[-60,160] max_dga s_err s')
