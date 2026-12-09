"""A-posteriori error bound for the Nystrom solve, with every step bounded (floating point, no interval arithmetic).

Main features:
 * The residual includes the closure error: R is computed with the EXACT operator T applied to the interpolant V~ on all
   of R (V~ is defined everywhere by the Nystrom formula), not on the solver's box.
 * Weight w(p) = kap + p^2 + eta*cosh(lam p) (kap=1e4, lam=0.5, eta=e^-60): quadratic where the gains are used
   (|p| <~ 140), exponential beyond, so the closure region is discounted.
 * Wide box [-260, 330] (panel width 1 on [-190,230], 2 outside), so the closure only acts where w is astronomically large.
 * Quadrature error of the fine rule: Gauss-Legendre error bound for integrands analytic in a Bernstein ellipse
   (|I-I_n| <= h (64/15) M rho^(-2n)/(rho^2-1), Trefethen ATAP Thm 19.3), with M from explicit envelopes.
 * Sup over p: Chebyshev interpolation on unit intervals; sup_I|Q| <= Lambda_n max_k |Q(t_k)| + 4 M rho^-n/(rho-1)
   (ATAP Thm 8.2 and the Lebesgue-constant bound Lambda_n <= (2/pi) log(n+1) + 1). Q_r(p) is entire in p for fixed r.
 * |p| > 250: explicit quadratic envelope over eta*cosh(lam p).
 * beta: sup of the explicit ratio E w(p')/w(p) with convex-endpoint cell bounds (rigorous on [-450,450]) plus the asymptotic
   bound beyond.
Usage: python3 validate2.py curvefile out [stride]     (curve file rows: b ... | a ...)"""
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1')
from scipy.stats import norm
from scipy.linalg import lu_factor, lu_solve
from cutcont import d, rho, AR, MU, y, Kv
from cut2 import tail_parts, Pol
lam, kap, eta, epsq = 0.5, 1e4, np.exp(-60.0), 0.5
phi0 = 1/np.sqrt(2*np.pi); c2 = 1/(1-d*rho**2)
GL8 = np.polynomial.legendre.leggauss(8); GL16 = np.polynomial.legendre.leggauss(16)
def wgt(p): return kap + p*p + eta*np.cosh(lam*p)
def Ew(m): return kap + m*m + 1 + eta*np.exp(lam*lam/2)*np.cosh(lam*m)     # E w(p') exactly, p'~N(m,1)
# ---------- beta ----------
def beta_bound():
    a2 = max(abs(a) for a in AR)
    p = np.linspace(-450, 450, 900001); best = 0.0
    for c in AR:
        N = kap + 1 + c*c*(1+1/epsq) + rho**2*(1+epsq)*p*p + eta*np.exp(lam*lam/2)*np.cosh(lam*(rho*p+c))  # convex in p
        D = kap + p*p + eta*np.cosh(lam*p)                                                              # convex, min at 0
        Nmax = np.maximum(N[:-1], N[1:]); Dmin = np.minimum(D[:-1], D[1:]); Dmin[(p[:-1] < 0) & (p[1:] > 0)] = kap + eta
        best = max(best, np.max(Nmax/Dmin))
    # |p|>450: quad part ratio <= rho^2(1+eps) + (kap+1+a2^2(1+1/eps))/(kap+450^2); cosh part ratio <= e^{lam^2/2} cosh(lam(rho p+a2))/cosh(lam p) <= 2 e^{lam^2/2+lam a2 - lam(1-rho)450}
    far = rho**2*(1+epsq) + (kap+1+a2*a2*(1+1/epsq))/(kap+450**2) + 2*np.exp(lam*lam/2+lam*a2-lam*(1-rho)*450)
    return d*max(best, far)
# ---------- wide-box solver ----------
def panels(brk, segs):
    """segs: list of (lo,hi,width); returns panel endpoints with breakpoints inserted"""
    E = []
    for lo, hi, w in segs:
        k = int(np.ceil((hi-lo)/w)); E.extend(np.linspace(lo, hi, k+1)[:-1])
    E.append(segs[-1][1]); E = sorted(set(E + [q for q in brk if segs[0][0] < q < segs[-1][1]]))
    return np.array(E)
def gl_nodes(E, GL):
    u, v = E[:-1], E[1:]; h = (v-u)/2; c = (v+u)/2
    Z = (h[:, None]*GL[0][None, :] + c[:, None]).ravel(); W = (h[:, None]*GL[1][None, :]).ravel()
    return Z, W
class Wide:
    L, U = -260.0, 330.0
    def __init__(s, a, b):
        s.a, s.b = a, b
        E = panels([a, b], [(s.L, -190.0, 2.0), (-190.0, 230.0, 1.0), (230.0, s.U, 2.0)])
        s.Z, s.W = gl_nodes(E, GL8); n = len(s.Z); s.n = n
        r0 = (s.Z >= a).astype(int); r1 = 1-(s.Z <= b).astype(int); s.r = (r0, r1)
        T = np.zeros((2*n, 2*n)); fX = np.zeros(2*n); fZ = np.zeros(2*n)
        for q in (0, 1):
            rq = s.r[q]; fX[q*n:(q+1)*n] = s.Z**2; fZ[q*n:(q+1)*n] = rq
            for r in (0, 1):
                m = rq == r
                if not m.any(): continue
                mean = rho*s.Z[m]+AR[r]; rows = np.nonzero(m)[0]+q*n
                T[rows, r*n:(r+1)*n] = norm.pdf(s.Z[None, :]-mean[:, None])*s.W[None, :]
                tx, tz = tail_parts(mean, s.L, s.U, r); fX[rows] += d*tx; fZ[rows] += d*tz
        lu = lu_factor(np.eye(2*n)-d*T); s.V = {'X': lu_solve(lu, fX), 'Z': lu_solve(lu, fZ)}
    def ThVh(s, k, r, m):
        """discrete operator at next-period mean m (array), block r: sum_j W_j phi(z_j-m) V_{r,j} + closure tail"""
        V = s.V[k][r*s.n:(r+1)*s.n]; out = np.empty(len(m))
        for i0 in range(0, len(m), 2000):
            mm = m[i0:i0+2000]; out[i0:i0+2000] = (norm.pdf(s.Z[None, :]-mm[:, None])*s.W[None, :])@V
        tx, tz = tail_parts(m, s.L, s.U, r)
        return out + (tx if k == 'X' else tz)
    def Vt(s, k, q, z):
        """interpolant V~_q(z) for status quo q at real points z"""
        rq = (z >= s.a).astype(int) if q == 0 else 1-(z <= s.b).astype(int); out = np.empty(len(z))
        for r in (0, 1):
            m = rq == r
            if m.any(): out[m] = (z[m]**2 if k == 'X' else float(r)) + d*s.ThVh(k, r, rho*z[m]+AR[r])
        return out
    def gains(s, ps):
        al = d*(s.ThVh('X', 0, rho*ps+AR[0]) - s.ThVh('X', 1, rho*ps+AR[1]))
        ga = 1 - d*(s.ThVh('Z', 0, rho*ps+AR[0]) - s.ThVh('Z', 1, rho*ps+AR[1]))
        return al, ga
# ---------- envelopes ----------
def Xc_all(mu, r):   # E[Xc_r(u)], u~N(mu,1), whole line (>=0); convex quadratic in mu
    m = MU[r]; return m*m/(1-d) + 2*m*(mu-m)/(1-d*rho) + ((mu-m)**2+1)/(1-d*rho**2) + Kv
def envelopes(S):
    """real-line envelope |V~_r(z)| <= F(z) + d*(Smax*maxV + max_r Xc_all(rho z + c)) for k=X; constants for k=Z"""
    Smax = (S.U-S.L)*phi0              # sum_j W_j phi(.) <= sum_j W_j * phi0
    mx = {k: np.max(np.abs(S.V[k])) for k in 'XZ'}; mn = {k: np.min(S.V[k]) for k in 'XZ'}
    return Smax, mx, mn
def envX(z, Smax, mxX):  # quadratic upper envelope for |V~(z)|, X part, real z
    t = max(Xc_all(rho*np.abs(z)+0.6, 0), Xc_all(-rho*np.abs(z)-0.6, 0), Xc_all(rho*np.abs(z)+0.6, 1), Xc_all(-rho*np.abs(z)-0.6, 1)) if np.ndim(z) == 0 else \
        np.maximum.reduce([Xc_all(rho*np.abs(z)+0.6, 0), Xc_all(-rho*np.abs(z)-0.6, 0), Xc_all(rho*np.abs(z)+0.6, 1), Xc_all(-rho*np.abs(z)-0.6, 1)])
    return z*z + d*(Smax*mxX + t)
def envZ(Smax, mxZ): return 1 + d*(Smax*mxZ + 1/(1-d))
# ---------- fine quadrature of T V~ with a bound ----------
FL, FU, FH, FN = -420.0, 470.0, 0.5, 16
def fine_setup(S):
    E = panels([S.a, S.b], [(FL, FU, FH)]); Zf, Wf = gl_nodes(E, GL16)
    Vt = {(k, r): S.Vt(k, r, Zf) for k in 'XZ' for r in (0, 1)}
    return Zf, Wf, Vt
def quad_err_const(S, Smax, mx):
    """crude uniform bound on the fine-rule error of int phi(z-m) V~_r(z) dz over all panels, any real m (|m|<=201)."""
    h = FH/2; ell = 3.0; A = h*np.cosh(ell); B = h*np.sinh(ell); rr = np.exp(ell)
    zmax = max(abs(FL), abs(FU)) + A
    gx = np.exp(rho**2*B*B/2)
    Fx = zmax**2 + B*B; tail_x = max(Xc_all(rho*zmax+0.6+ rho*B, r) for r in (0, 1)) + max(Xc_all(-rho*zmax-0.6-rho*B, r) for r in (0, 1))
    Mx = phi0*np.exp(B*B/2)*(Fx + d*gx*(Smax*mx['X'] + tail_x))
    Mz = phi0*np.exp(B*B/2)*(1 + d*gx*(Smax*mx['Z'] + 1/(1-d)))
    npan = int((FU-FL)/FH) + 2
    fac = h*(64/15)*rr**(-2*(FN-1))/(rr*rr-1)*npan    # FN nodes: n = FN-1 in the bound rho^(-2n)
    return {'X': fac*Mx, 'Z': fac*Mz}
def trunc_err(m, Smax, mx, k):
    """int over |z-m|>40 or outside [FL,FU] of phi(z-m)|V~(z)| dz <= 2*Phi(-40)*env(|m|+40+...) -- bounded by 1e-300 scale"""
    Phi = max(norm.sf(40.0), 1e-300)
    if k == 'X': return 2*Phi*(envX(np.abs(m)+500.0, Smax, mx['X']))*10
    return 2*Phi*envZ(Smax, mx['Z'])
def Qvals(S, Zf, Wf, Vt, k, r, ps):
    """Q_r(p) = int phi(z-m) V~_r(z) dz - (T_h V_h)_r(p), m = rho p + AR[r]; fine rule restricted to |z-m|<=40"""
    m = rho*ps + AR[r]; fine = np.empty(len(ps)); V = Vt[(k, r)]
    lo = np.searchsorted(Zf, m-40); hi = np.searchsorted(Zf, m+40)
    for i in range(len(ps)):
        sl = slice(lo[i], hi[i]); fine[i] = np.sum(Wf[sl]*norm.pdf(Zf[sl]-m[i])*V[sl])
    return fine - S.ThVh(k, r, m)
def cheb_nodes(c, h, n=24):
    j = np.arange(n+1); return c + h*np.cos(np.pi*j/n)
def validate(a, b, verbose=False):
    S = Wide(a, b); Smax, mx, mn = envelopes(S)
    Zf, Wf, Vt = fine_setup(S); qerr = quad_err_const(S, Smax, mx)
    n = 24; Lam = 2/np.pi*np.log(n+1) + 1; ellc = 2.5; hI = 0.5; Ac = hI*np.cosh(ellc); Bc = hI*np.sinh(ellc); rc = np.exp(ellc)
    centers = np.arange(-250+hI, 250, 2*hI)
    pts = np.concatenate([cheb_nodes(c, hI, n) for c in centers])
    Qn = {}; supw = {}
    for k in 'XZ':
        for r in (0, 1):
            Q = np.abs(Qvals(S, Zf, Wf, Vt, k, r, pts)).reshape(len(centers), n+1)
            Qmax = Q.max(axis=1) + qerr[k] + trunc_err(np.array(250.0), Smax, mx, k)
            # Chebyshev remainder: M_R on ellipse around interval (complex p): |Q| <= e^{rho^2 Bc^2/2} * envelope at |Re p|+Ac
            g = np.exp(rho**2*Bc*Bc/2); xr = np.abs(centers) + Ac
            if k == 'X': MR = g*(envX(rho*xr+0.6, Smax, mx['X'])+1 + Smax*mx['X'] + max(Xc_all(rho*250+5, 0), Xc_all(rho*250+5, 1), Xc_all(-rho*250-5, 0), Xc_all(-rho*250-5, 1)))
            else: MR = g*(envZ(Smax, mx['Z']) + Smax*mx['Z'] + 1/(1-d))
            chebR = 4*MR*rc**(-n)/(rc-1)
            supI = Lam*Qmax + chebR
            wmin = wgt(np.maximum(np.abs(centers)-hI, 0))
            sw = np.max(supI/wmin)
            # |p|>250: |Q| <= envelope(p); envelope/w decreasing beyond 250
            if k == 'X': far = (envX(rho*250+0.6, Smax, mx['X'])+1 + Smax*mx['X'] + Xc_all(rho*250+0.6, 0) + Xc_all(-rho*250-0.6, 1))/wgt(250.0)
            else: far = (envZ(Smax, mx['Z']) + Smax*mx['Z'] + 1/(1-d))/wgt(250.0)
            supw[(k, r)] = max(sw, far); Qn[(k, r)] = (Q.max(), chebR, far)
    return S, supw, Qn, qerr, (Smax, mx, mn)
if __name__ == '__main__':
    beta = beta_bound(); print('beta =', beta, flush=True)
    if len(sys.argv) < 3:
        pairs = [(19.523166163, -7.002922232)]; out = None
    else:
        pairs = []
        for l in open(sys.argv[1]):
            if l.startswith('#'): continue
            f = l.split()
            if len(f) > 4 and f[3] == '|': pairs.append((float(f[4]), float(f[0])))
        st = int(sys.argv[3]) if len(sys.argv) > 3 else 1; pairs = pairs[::st]; out = open(sys.argv[2], 'w')
        out.write(f'# beta={beta:.8f}  b a | ||Q_X||_w ||Q_Z||_w | ||e_X||_w ||e_Z||_w | at a: |dal| |dga| ; at b: |dal| |dga| | narrow-wide diffs al(a) ga(a) al(b) ga(b) | max over [-60,160] of |dal|,|dga| | minV\n')
    for a, b in pairs:
        S, supw, Qn, qerr, (Smax, mx, mn) = validate(a, b)
        QX = max(supw[('X', 0)], supw[('X', 1)]); QZ = max(supw[('Z', 0)], supw[('Z', 1)])
        eX = d*QX/(1-beta); eZ = d*QZ/(1-beta)
        def gerr(p):
            p = np.atleast_1d(p); s = sum(Ew(rho*p+AR[r]) for r in (0, 1))
            return d*(eX*s + 2*QX*wgt(p)), d*(eZ*s + 2*QZ*wgt(p))
        ea, ga_ = gerr(a); eb, gb = gerr(b)
        al, ga = S.gains(np.array([a, b])); P = Pol(a, b); aln, gan = P.ag([a, b])
        grid = np.linspace(-60, 160, 2201); gx, gz = gerr(grid)
        line = (f'{b:.4f} {a:.8f} | {QX:.3e} {QZ:.3e} | {eX:.3e} {eZ:.3e} | {ea[0]:.3e} {ga_[0]:.3e} ; {eb[0]:.3e} {gb[0]:.3e} | '
                f'{aln[0]-al[0]:.2e} {gan[0]-ga[0]:.2e} {aln[1]-al[1]:.2e} {gan[1]-ga[1]:.2e} | {gx.max():.3e} {gz.max():.3e} | {mn["X"]:.2e} {mn["Z"]:.2e}')
        print(line, flush=True)
        if out: out.write(line+'\n'); out.flush()
