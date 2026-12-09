"""Taylor requirement on the intervals next to the 15 panel-count changes, with the counts frozen."""
import numpy as np
D=np.loadtxt('deriv.txt'); D=D[np.argsort(D[:,0])]; b=D[:,0]
R=[l.split() for l in open('deriv16.txt') if not l.startswith('#')]
out=[]; h2=2e-3
for i in range(0,len(R),2):
    L,Rr=R[i],R[i+1]; b0=float(L[0]); k=int(np.argmin(abs(b-b0)))
    for side,row,j in (('left',L,k-1),('right',Rr,k+1)):
        s1,s2,s3=map(float,row[3:6]); H=abs(b[j]-b0)+h2
        req=max(2*(abs(s1)-abs(s2)*H)/H**2, 2*(abs(D[j,3])-abs(D[j,4])*H)/H**2) if np.sign(s1)==np.sign(D[j,3]) else np.nan
        loc=max(abs(s3),abs(D[j,5])); dif=max(abs(s1-D[k,3]),abs(s2-D[k,4]))
        out.append((b0,side,row[1],req,loc,req/loc,dif))
        print(f'{b0:7.2f} {side:5s} counts {row[1]:9s} M3_req {req:9.1f}  local|s3| {loc:6.3f}  ratio {req/loc:8.1f}  |frozen-straddling| in s\',s\'\' {dif:.1e}')
r=[o[5] for o in out]; print('min ratio',min(r),' min req',min(o[3] for o in out))
