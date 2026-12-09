"""Summary of val_all.txt. Usage: python3 valsum.py val_all.txt"""
import sys, numpy as np
A = np.loadtxt(sys.argv[1])
b, a, QX, QZ, eX, eZ, da_a, dg_a, da_b, dg_b, nwa, nwg, fa, fg, mnX, mnZ, alb, gab = A.T
da = np.maximum(da_a, da_b)+nwa; dg = np.maximum(dg_a, dg_b)+nwg   # cutoff errors, narrow-vs-wide added
x = gab/alb
print('N', len(b), 'b range', b.min(), b.max())
print('QX QZ', QX.max(), QZ.max()); print('eX eZ', eX.max(), eZ.max())
print('dal dga at cutoffs (incl nw)', da.max(), dg.max()); print('nw al ga', nwa.max(), nwg.max())
print('far dal dga', fa.max(), fg.max()); print('min node X Z', mnX.min(), mnZ.min())
g1e6 = 1e6*da+dg; print('gain err at cutoffs, w=1e6', g1e6.max())
gx = x*da+dg; print('gain err at cutoffs, w=x(b)', gx.max(), ' w=y', (da/15+dg).max())
gfar = 100/3*fa+fg; print('far gain err w=100/3', gfar.max())
xrel = (np.maximum(dg_b, 0)+nwg)/gab+(np.maximum(da_b, 0)+nwa)/alb; print('x rel err', xrel.max())
print('factor to 0.025', 0.025/max(gfar.max(), g1e6.max()))
i = np.argmax(g1e6); print('worst row', b[i], a[i], x[i])
