"""Run validate2 on every curve mesh point, in parallel. Usage: python3 valrun.py out curvefile [curvefile ...]"""
import sys, numpy as np
from multiprocessing import Pool as MP
import validate2 as V
from cut2 import Pol
from cutcont import d, rho, AR
beta = V.beta_bound()
def job(ab):
    a, b = ab
    S, supw, Qn, qerr, (Smax, mx, mn) = V.validate(a, b)
    QX = max(supw[('X', 0)], supw[('X', 1)]); QZ = max(supw[('Z', 0)], supw[('Z', 1)])
    eX = d*QX/(1-beta); eZ = d*QZ/(1-beta)
    def gerr(p):
        p = np.atleast_1d(p); s = sum(V.Ew(rho*p+AR[r]) for r in (0, 1))
        return d*(eX*s + 2*QX*V.wgt(p)), d*(eZ*s + 2*QZ*V.wgt(p))
    ea, ga_ = gerr(a); eb, gb = gerr(b)
    al, ga = S.gains(np.array([a, b])); aln, gan = Pol(a, b).ag([a, b])
    gx, gz = gerr(np.linspace(-60, 160, 2201))
    return (b, a, QX, QZ, eX, eZ, ea[0], ga_[0], eb[0], gb[0], np.max(np.abs([aln[0]-al[0], aln[1]-al[1]])),
            np.max(np.abs([gan[0]-ga[0], gan[1]-ga[1]])), gx.max(), gz.max(), mn['X'], mn['Z'], al[1], ga[1])
if __name__ == '__main__':
    pairs = []
    for fn in sys.argv[2:]:
        for l in open(fn):
            if l.startswith('#'): continue
            f = l.split()
            if len(f) > 4 and f[3] == '|': pairs.append((float(f[4]), float(f[0])))
    with MP(4) as p, open(sys.argv[1], 'w') as o:
        o.write(f'# beta={beta:.10f}\n# b a QX QZ eX eZ dal(a) dga(a) dal(b) dga(b) |narrow-wide al| |narrow-wide ga| max_dal[-60,160] max_dga[-60,160] minVX minVZ al(b)wide ga(b)wide\n')
        for r in p.imap(job, pairs):
            o.write(' '.join(f'{v:.6e}' if i > 1 else f'{v:.8f}' for i, v in enumerate(r))+'\n'); o.flush()
