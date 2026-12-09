"""Along the cutoff curve (code14 curve files), count sign changes of h_D and h_H on [b-3, a+3] (mesh 0.001)
and record h_D just left of z = b+1, the jump there, and the dove's crossing. Usage: python3 scan.py out"""
import sys, glob, numpy as np, diag
from diag import Gen, parts, d, y
rows = {}
for f in glob.glob('../code14/cd*.txt')+['../code14/curve_dov.txt']:
    for l in open(f):
        if l.startswith('#'): continue
        p = l.split()
        if int(p[2]) >= 1: rows[float(p[0])] = (float(p[4]), float(p[-1]))
out = open(sys.argv[1], 'w'); out.write('# b a x | S-(h_D) S-(h_D)@z<b+1 | h_D(b+1-) jump h_D(b+1+) | S-(h_H) h_H(a-) jump\n')
for b in sorted(rows):
    if b < 0.5: continue
    a, x = rows[b]
    G = Gen([(a, 1e9)], [(-1e9, b)])
    Z = np.arange(b-3, a+3, 0.001); Z = np.union1d(Z, [b+1-1e-7, b+1+1e-7, a-1e-7, a+1e-7])
    x0, z0 = parts(G, 0, Z, a, b); x1, z1 = parts(G, 1, Z-1, a, b)
    hX, hZ = d*(x0-x1), d*(z0-z1)-1
    def nsc(h): s = np.sign(h[np.abs(h) > 1e-12]); return int(np.sum(s[1:] != s[:-1]))
    hD = y*hX+hZ; hH = x*hX+hZ
    i1 = np.searchsorted(Z, b+1-1e-7); iA = np.searchsorted(Z, a-1e-7)
    out.write(f'{b:.4f} {a:.6f} {x:.6f} | {nsc(hD)} {nsc(hD[:i1+1])} | {hD[i1]:+.5f} {hD[i1+1]-hD[i1]:+.5f} {hD[i1+1]:+.5f}'
              f' | {nsc(hH)} {hH[iA]:+.5f} {hH[iA+1]-hH[iA]:+.5f}\n'); out.flush()
