"""Summarise deriv.txt: Taylor requirement on |s'''| per interval, fold handling."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
D=np.loadtxt('deriv.txt'); D=D[np.argsort(D[:,0])]
b,a,s,d1,d2,d3,pc=D.T
print('N',len(b),'nan',np.isnan(d1).sum(),'panel changes',int((pc>0).sum()))
print('max|s3|',np.nanmax(np.abs(d3)),'at',b[np.nanargmax(np.abs(d3))],' max|s2|',np.nanmax(np.abs(d2)))
sc=np.nonzero(np.sign(d1[1:])!=np.sign(d1[:-1]))[0]; print('sign changes of s\' between',[(b[i],b[i+1]) for i in sc])
req=[]; foldreq=[]
for i in range(len(b)-1):
    h=b[i+1]-b[i]
    if h>0.0201 or h<1e-9: print('gap',b[i],b[i+1]); continue
    if np.sign(d1[i])==np.sign(d1[i+1]):
        r=max(2*(abs(d1[e])-abs(d2[e])*h)/h**2 for e in (i,i+1)); req.append((r,b[i]))
    else:
        if np.sign(d2[i])==np.sign(d2[i+1]): foldreq.append((max(abs(d2[i]),abs(d2[i+1]))/h,b[i],d2[i],d2[i+1]))
        else: foldreq.append((-1,b[i]))
req=sorted(req); print('min M3 required (monotone intervals)',req[:3]); print('fold intervals',foldreq)
# compare with local max |s3| on each interval (both ends)
worst=min(r/max(abs(d3[np.searchsorted(b,bi)]),abs(d3[np.searchsorted(b,bi)+1])) for r,bi in req); print('min ratio req/local|s3|',worst)
# s differences away from folds
ds=np.abs(np.diff(s)); print('min |Δs| overall',ds.min(),'at',b[np.argmin(ds)])
