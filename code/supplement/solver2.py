"""Second solver for the Gaussian model of Section 8. It shares no code with cut2.py and uses no tail closure.
pi' = rho*pi + c_r + eps, c_0 = 0.6, c_1 = -0.4, eps ~ N(0,1); flow loss w*pi^2 + r (units of c); delta = 0.97.
A stationary policy is a pair of sets: E0 (hike from status quo 0) and E1 (cut from status quo 1), each a list of intervals.
For the policy we solve V(q,z) = f + r_q(z) + delta * int phi(u - rho z - c_r) V(r,u) du, r = r_q(z), by Nystrom with
Gauss-Legendre panels broken at every end point of E0 and E1, on a truncated interval [lo,hi] chosen so wide that the
mass leaving it from any point of it is below 1e-15 (no tail closure). X: f = z^2, no rate term. Z: f = 0, rate term."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from scipy.linalg import lu_factor, lu_solve
DELTA = 0.97; RHO = 0.8; CR = (0.6, -0.4); Y = 0.2/3.0
INF = float('inf')
SQ2PI = np.sqrt(2*np.pi)
def phi(t): return np.exp(-0.5*t*t)/SQ2PI
def inset(z, S):
    m = np.zeros(z.shape, bool)
    for lo, hi in S: m |= (z >= lo) & (z <= hi)
    return m
class Policy:
    def __init__(self, E0, E1, lo=-45.0, hi=60.0, w=0.5, n=8):
        self.E0, self.E1 = E0, E1
        gx, gw = np.polynomial.legendre.leggauss(n)
        brk = {lo, hi}
        for S in (E0, E1):
            for u, v in S:
                for t in (u, v):
                    if lo < t < hi: brk.add(t)
        brk = sorted(brk); Z = []; W = []
        for u, v in zip(brk[:-1], brk[1:]):
            k = max(1, int(np.ceil((v-u)/w - 1e-12))); e = np.linspace(u, v, k+1)
            for p, q in zip(e[:-1], e[1:]):
                Z.append(0.5*(q-p)*gx + 0.5*(q+p)); W.append(0.5*(q-p)*gw)
        self.Z = Z = np.concatenate(Z); self.W = W = np.concatenate(W); N = self.N = len(Z)
        self.r = [inset(Z, E0).astype(int), 1 - inset(Z, E1).astype(int)]     # rate chosen from status quo 0, 1
        A = np.eye(2*N); fX = np.zeros(2*N); fZ = np.zeros(2*N)
        for q in (0, 1):
            fX[q*N:(q+1)*N] = Z*Z; fZ[q*N:(q+1)*N] = self.r[q]
            for r in (0, 1):
                rows = np.nonzero(self.r[q] == r)[0]
                if len(rows) == 0: continue
                m = RHO*Z[rows] + CR[r]
                A[np.ix_(rows + q*N, np.arange(r*N, (r+1)*N))] -= DELTA*phi(Z[None, :] - m[:, None])*W[None, :]
        lu = lu_factor(A); self.X = lu_solve(lu, fX); self.Zc = lu_solve(lu, fZ)
    def PV(self, vec, r, p):
        """int phi(u - rho p - c_r) V(r,u) du at points p"""
        p = np.atleast_1d(np.asarray(p, float)); m = RHO*p + CR[r]; V = vec[r*self.N:(r+1)*self.N]; out = np.empty(len(p))
        for i in range(0, len(p), 2000):
            out[i:i+2000] = (phi(self.Z[None, :] - m[i:i+2000, None])*self.W[None, :]) @ V
        return out
    def dPV(self, vec, r, p):
        """derivative in p of PV"""
        p = np.atleast_1d(np.asarray(p, float)); m = RHO*p + CR[r]; V = vec[r*self.N:(r+1)*self.N]; out = np.empty(len(p))
        for i in range(0, len(p), 2000):
            D = self.Z[None, :] - m[i:i+2000, None]
            out[i:i+2000] = RHO*((D*phi(D)*self.W[None, :]) @ V)
        return out
    def ag(self, p):
        al = DELTA*(self.PV(self.X, 0, p) - self.PV(self.X, 1, p))
        ga = 1 - DELTA*(self.PV(self.Zc, 0, p) - self.PV(self.Zc, 1, p))
        return al, ga
    def dag(self, p):
        dal = DELTA*(self.dPV(self.X, 0, p) - self.dPV(self.X, 1, p))
        dga = -DELTA*(self.dPV(self.Zc, 0, p) - self.dPV(self.Zc, 1, p))
        return dal, dga
    def values(self, k, q, z):
        """V(q,z) of the X part (k='X') or Z part (k='Z') at real points z, from the Nystrom formula"""
        z = np.atleast_1d(np.asarray(z, float)); vec = self.X if k == 'X' else self.Zc
        rq = inset(z, self.E0).astype(int) if q == 0 else 1 - inset(z, self.E1).astype(int)
        out = np.empty(len(z))
        for r in (0, 1):
            m = rq == r
            if m.any(): out[m] = (z[m]**2 if k == 'X' else float(r)) + DELTA*self.PV(vec, r, z[m])
        return out
def cutoff(a, b, lo=None, hi=None, w=0.5, n=8):
    if lo is None: lo = min(b, -8.0) - 37.0
    if hi is None: hi = max(a, 25.0) + 35.0
    return Policy([(a, INF)], [(-INF, b)], lo, hi, w, n)
def gD(a, b, **kw):
    P = cutoff(a, b, **kw); al, ga = P.ag([a]); return Y*al[0] - ga[0]
# closed forms under a constant rate
MU = (3.0, -2.0)
KV = (1/(1-RHO**2))*(1/(1-DELTA) - 1/(1-DELTA*RHO**2))
def Xconst(z, r):
    mu = MU[r]; return mu*mu/(1-DELTA) + 2*mu*(z-mu)/(1-DELTA*RHO) + (z-mu)**2/(1-DELTA*RHO**2) + KV
B_DX = 10*(1/(1-DELTA*RHO) - 1/(1-DELTA*RHO**2)); A_DX = 5*(1/(1-DELTA) - 2/(1-DELTA*RHO) + 1/(1-DELTA*RHO**2))
if __name__ == '__main__':
    import time
    print('Lemma Delta: A =', A_DX, ' B =', B_DX, ' zero at', -A_DX/B_DX, ' check Xconst diff at 0 and 1:', Xconst(0.0, 0)-Xconst(0.0, 1), Xconst(1.0, 0)-Xconst(1.0, 1)-(Xconst(0.0, 0)-Xconst(0.0, 1)))
    print('p_inf =', (1/((1-DELTA)*Y) - A_DX)/B_DX, '  B(1-delta rho) =', B_DX*(1-DELTA*RHO))
    # self tests: constant policies against closed forms
    P = Policy([], [], -60, 70)            # never change: X(q,.) = X_q
    for z in (-10.0, 0.0, 5.0, 20.0):
        print('never change  z=%g: X(0)-closed %.2e  X(1)-closed %.2e  Z(1)-1/(1-d) %.2e' % (z, P.values('X', 0, [z])[0]-Xconst(z, 0), P.values('X', 1, [z])[0]-Xconst(z, 1), P.values('Z', 1, [z])[0]-1/(1-DELTA)))
    # convergence at one cutoff pair
    a, b = 19.523166, -7.002922
    for (w, n, lo, hi) in ((1.0, 8, -45, 60), (0.5, 8, -45, 60), (0.5, 12, -45, 60), (0.25, 12, -55, 75), (0.5, 8, -70, 100)):
        t = time.time(); P = cutoff(a, b, lo, hi, w, n); al, ga = P.ag([a, b])
        print(f'w={w} n={n} box=[{lo},{hi}] N={P.N}: alpha(a)={al[0]:.10f} gamma(a)={ga[0]:.10f} alpha(b)={al[1]:.10f} gamma(b)={ga[1]:.10f} gD(a)={Y*al[0]-ga[0]:+.3e} x={ga[1]/al[1]:.8f} [{time.time()-t:.1f}s]', flush=True)
