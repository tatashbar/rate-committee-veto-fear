"""Closed-form constants for Lemma H and Theorem C (on the real line, no grid).
 B(1-d rho): the linear margin of the stopping advantage Dx - W above c*.
 E_P(pi) = sum_{u>=0} (u+2) d^u E^{P0}_pi[ X0(pi_u) 1{pi_u >= P} ]  -- a single bound for every re-hike term in Thm C/Lemma A."""
import numpy as np
from scipy.stats import norm
d=0.97; rho=0.8; s=1.0; mu0=3.0; mu1=-2.0
B=2*(mu0-mu1)*(1/(1-d*rho)-1/(1-d*rho**2)); A=(mu0**2-mu1**2)/(1-d)-2*(mu0-mu1)*(mu0+mu1)/(1-d*rho)  # placeholder, check below
# exact: X_q(pi)=mu_q^2/(1-d)+2 mu_q (pi-mu_q)/(1-d rho)+(pi-mu_q)^2/(1-d rho^2)+K
K=(s**2/(1-rho**2))*(1/(1-d)-1/(1-d*rho**2))
def Xq(pi,mu): return mu**2/(1-d)+2*mu*(pi-mu)/(1-d*rho)+(pi-mu)**2/(1-d*rho**2)+K
pts=np.array([-7.4,0.0,10.0]); Dx=Xq(pts,mu0)-Xq(pts,mu1)
Bnum=(Dx[2]-Dx[1])/10; Anum=Dx[1]
print(f'Dx(pi)=A+B pi with A={Anum:.4f}, B={Bnum:.4f}; zero at {-Anum/Bnum:.4f}; B(1-d rho)={Bnum*(1-d*rho):.4f}; (1-d)A={(1-d)*Anum:.4f}, (1-d)B={(1-d)*Bnum:.4f}')
y=0.2/3; pinf=(1/(y*(1-d))-Anum)/Bnum; print(f'p_inf={pinf:.4f}')
def tailmom(m,v,Pc):
    sd=np.sqrt(v); a=(Pc-m)/sd; Q=norm.sf(a); ph=norm.pdf(a)
    return Q, m*Q+sd*ph, (m*m+v)*Q+sd*(m+Pc)*ph
def EP(pi,P,T=6000):
    tot=0.0
    for u in range(T):
        m=mu0+rho**u*(pi-mu0); v=s**2*(1-rho**(2*u))/(1-rho**2)
        if v==0: val=Xq(pi,mu0)*(pi>=P)
        else:
            Q,M1,M2=tailmom(m-mu0,v,P-mu0)   # moments of U=pi_u-mu0 on {U>=P-mu0}
            val=(mu0**2/(1-d)+K)*Q+2*mu0/(1-d*rho)*M1+M2/(1-d*rho**2)
        tot+=(u+2)*d**u*val
    return tot
for P in [6.0,10.0,15.0,19.0,19.7]:
    print(f'P={P:5.1f}: E_P(c*=-7.508)={EP(-7.508,P):.3e}  E_P(0)={EP(0.0,P):.3e}  E_P(5)={EP(5.0,P):.3e}')
