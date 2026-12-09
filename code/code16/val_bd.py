"""A-posteriori validation (with validate2.py) of the one-member cutoff a = b = b_d."""
import numpy as np
from validate2 import validate, beta_bound, Ew, wgt
from cutcont import d, rho, AR
bd=2.3056177054
beta=beta_bound(); S,supw,Qn,qerr,_=validate(bd,bd)
QX=max(supw[('X',0)],supw[('X',1)]); QZ=max(supw[('Z',0)],supw[('Z',1)])
eX=d*QX/(1-beta); eZ=d*QZ/(1-beta)
print(f'beta={beta:.10f} QX={QX:.3e} QZ={QZ:.3e} eX={eX:.3e} eZ={eZ:.3e}')
