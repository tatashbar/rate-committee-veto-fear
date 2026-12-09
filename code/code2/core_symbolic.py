"""The two-state core, symbolically (Lemma "Structure": the thresholds of the nine maps without a switch; the welfare
ratio; the frozen map; Propositions "Feedback" and "Persistence and patience") and by exact enumeration with fractions
(Theorem "Classification", also at ties and with kappa_1 = 0).
Voting rule as in the paper: from q=0 the rate becomes 1 iff g_H>=0 and g_D>=0; from q=1 it becomes 0 iff g_H<=0 and g_D<=0,
with g_j = W_j(pi,0)-W_j(pi,1) in loss terms."""
import sympy as sp, random, itertools
from fractions import Fraction as Fr

# ---------------- symbolic ----------------
d, k0, k1, m0, m1 = sp.symbols('delta kappa0 kappa1 mu0 mu1', positive=True)
Dl = (m0-m1)-(k0-k1)
E0 = 1-d*(m0-k0); E1 = 1-d*(m1-k1); F0 = 1-d*m0; F1 = 1-d*m1; Q = k0*F1-k1*F0
AM = E1/(d*(k0-k1)); AL = E0/(d*(k0-k1)); AF = E0*E1/(d*Q)
BM = E0/(d*(m0-m1)); BH = E1/(d*(m0-m1)); BF = E0*E1/(d*Q+d*(1-d)*Dl)
print('identity 1:', sp.simplify(Q-E1*(k0-k1)-d*k1*Dl))
print('identity 2:', sp.simplify(E0*(m0-m1)-E1*(k0-k1)-Dl*(1-d*(m0-k1))))
print('identity 3:', sp.simplify(E0*(m0-m1)-Q-Dl*(1-d*m0)))
print('E1-E0 - delta*Delta:', sp.simplify(E1-E0-d*Dl))

kap = (k0, k1); mu = (m0, m1)
def P(i, pi):   # prob of high next
    return kap[i] if pi == 0 else mu[i]
states = [(q, pi) for q in (0, 1) for pi in (0, 1)]   # pi: 0=l, 1=h
def rate(act, q):
    return {'L': 0, 'H': 1, 'S': q, 'X': 1-q}[act]
def solveXZ(O, Pfun, dd, ring=sp):
    """X(q,pi), Z(q,pi) for map O=(act at l, act at h)"""
    n = 4; A = sp.zeros(n, n); bx = sp.zeros(n, 1); bz = sp.zeros(n, 1)
    for s, (q, pi) in enumerate(states):
        i = rate(O[pi], q); A[s, s] += 1
        A[s, states.index((i, 1))] -= dd*Pfun(i, pi); A[s, states.index((i, 0))] -= dd*(1-Pfun(i, pi))
        bx[s] = pi; bz[s] = i
    X = A.LUsolve(bx); Z = A.LUsolve(bz)
    return X, Z
def alga(O, Pfun, dd):
    X, Z = solveXZ(O, Pfun, dd)
    Xv = lambda q, pi: X[states.index((q, pi))]; Zv = lambda q, pi: Z[states.index((q, pi))]
    al = []; ga = []
    for pi in (0, 1):
        PX = lambda i: Pfun(i, pi)*Xv(i, 1)+(1-Pfun(i, pi))*Xv(i, 0)
        PZ = lambda i: Pfun(i, pi)*Zv(i, 1)+(1-Pfun(i, pi))*Zv(i, 0)
        al.append(sp.simplify(dd*(PX(0)-PX(1)))); ga.append(sp.simplify(1+dd*(PZ(1)-PZ(0))))
    return al, ga
pred_l = {'L': AL, 'H': AM, 'S': AF}; pred_h = {'L': BM, 'H': BH, 'S': BF}
print('Lemma struct, tau(l) and tau(h) for the nine generic maps (difference from the closed forms must be 0):')
alpha_forms = {}
for O in itertools.product('LHS', repeat=2):
    al, ga = alga(O, P, d)
    tl = sp.simplify(ga[0]/al[0]-pred_l[O[1]]); th = sp.simplify(ga[1]/al[1]-pred_h[O[0]])
    alpha_forms[O] = (sp.factor(al[0]), sp.factor(al[1]), sp.factor(ga[0]), sp.factor(ga[1]))
    print(' ', O, tl, th)
print('alpha(l), alpha(h), gamma(l), gamma(h) factored, per map:')
for O, v in alpha_forms.items(): print(' ', O, v)

# welfare: X_M/(X_0-X_M) = B_M at both states (status quo 0); Z_M = X_M
XM, ZM = solveXZ(('L', 'H'), P, d); X0, Z0 = solveXZ(('L', 'L'), P, d)
for pi in (0, 1):
    s = states.index((0, pi))
    print('welfare ratio - B_M at pi=%d:' % pi, sp.simplify(ZM[s]/(X0[s]-XM[s])-BM), '  Z_M-X_M:', sp.simplify(ZM[s]-XM[s]))
# frozen map: alpha = Delta x, gamma = 1/(1-delta); y_F, x_F against B_F, A_F
XH, _ = solveXZ(('H', 'H'), P, d)
dx = [sp.simplify(X0[states.index((0, pi))]-XH[states.index((1, pi))]) for pi in (0, 1)]
print('1/((1-d) dx(l)) - A_F:', sp.simplify(1/((1-d)*dx[0])-AF), '  1/((1-d) dx(h)) - B_F:', sp.simplify(1/((1-d)*dx[1])-BF))
# D_1(l) = (k0-k1)/E1
X1 = [XH[states.index((1, pi))] for pi in (0, 1)]
D1l = sp.simplify((k0-k1)*(X1[1]-X1[0])); D1h = sp.simplify((m0-m1)*(X1[1]-X1[0]))
print('D_1(l)-(k0-k1)/E1:', sp.simplify(D1l-(k0-k1)/E1), '  D_1(h)-(m0-m1)/E1:', sp.simplify(D1h-(m0-m1)/E1))
# Proposition CS forms
rho_, sl, sh = sp.symbols('rho s_l s_h', positive=True)
sub = {m1: rho_+k1, k0: k1+sl, m0: rho_+k1+sh}
Dls = sh-sl
print('CS A_M:', sp.simplify(AM.subs(sub)-(1/d-rho_)/sl), ' A_L:', sp.simplify(AL.subs(sub)-(1/d-rho_-Dls)/sl),
      ' A_F:', sp.simplify(AF.subs(sub)-(1/d-rho_-Dls)/(sl+d*k1*Dls/(1-d*rho_))))
# feedback: ceiling of M with beta and phi; check against direct value computation
be, ph, c, th = sp.symbols('beta varphi c theta', positive=True)
k1b = k0+be*(k1-k0); mb = m0+be*(m1-m0)
Vl, Vh = sp.symbols('Vl Vh')
sol = sp.solve([sp.Eq(Vl, d*(Vl+k0*(Vh-Vl))), sp.Eq(Vh, th*(1-ph)+c+d*(Vl+mb*(Vh-Vl)))], [Vl, Vh])
dV = sp.simplify(sol[Vh]-sol[Vl])
gain_cut = sp.simplify(c-d*(k0-k1b)*dV)       # >=0 iff hawk votes to cut at (l,1) under M
ceil = c/(1-ph)*((1-d*(mb-k0))/(d*be*(k0-k1))-1)
print('feedback: gain from cutting at theta = ceiling:', sp.simplify(gain_cut.subs(th, ceil)))
print('feedback: ceiling at beta=1, phi=0 minus c*A_M:', sp.simplify(ceil.subs({be: 1, ph: 0})-c*AM))

# figure numbers
vals = {d: sp.Rational(95, 100), k0: sp.Rational(3, 10), k1: sp.Rational(15, 100), m0: sp.Rational(9, 10), m1: sp.Rational(3, 10)}
print('figure: A_F, A_M, B_M, B_F, A_L, B_H =', [float(v.subs(vals)) for v in (AF, AM, BM, BF, AL, BH)])

# ---------------- exact enumeration ----------------
def solve_lin(A, b):
    n = len(A); M = [row[:]+[b[i]] for i, row in enumerate(A)]
    for i in range(n):
        p = next(r for r in range(i, n) if M[r][i] != 0); M[i], M[p] = M[p], M[i]
        piv = M[i][i]; M[i] = [v/piv for v in M[i]]
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i]; M[r] = [a-f*b_ for a, b_ in zip(M[r], M[i])]
    return [M[i][n] for i in range(n)]
def gains(O, par, w):
    dd, kk, mm = par
    Pf = lambda i, pi: kk[i] if pi == 0 else mm[i]
    A = [[Fr(0)]*4 for _ in range(4)]; b = [Fr(0)]*4
    for s, (q, pi) in enumerate(states):
        i = rate(O[pi], q); A[s][s] += 1
        A[s][states.index((i, 1))] -= dd*Pf(i, pi); A[s][states.index((i, 0))] -= dd*(1-Pf(i, pi)); b[s] = w*pi+i
    V = solve_lin(A, b); g = []
    for pi in (0, 1):
        W = [w*pi+i+dd*(Pf(i, pi)*V[states.index((i, 1))]+(1-Pf(i, pi))*V[states.index((i, 0))]) for i in (0, 1)]
        g.append(W[0]-W[1])
    return g, V
def is_eq(O, par, x, y):
    gH, _ = gains(O, par, x); gD, _ = gains(O, par, y)
    for pi in (0, 1):
        hike = gH[pi] >= 0 and gD[pi] >= 0; cut = gH[pi] <= 0 and gD[pi] <= 0
        out = (1 if hike else 0, 0 if cut else 1)       # rate from q=0, from q=1
        want = (rate(O[pi], 0), rate(O[pi], 1))
        if out != want: return False
    return True
def thresholds(par):
    dd, kk, mm = par
    Dl = (mm[0]-mm[1])-(kk[0]-kk[1]); E0 = 1-dd*(mm[0]-kk[0]); E1 = 1-dd*(mm[1]-kk[1])
    Q = kk[0]*(1-dd*mm[1])-kk[1]*(1-dd*mm[0])
    return dict(AM=E1/(dd*(kk[0]-kk[1])), AL=E0/(dd*(kk[0]-kk[1])), AF=E0*E1/(dd*Q), BM=E0/(dd*(mm[0]-mm[1])),
                BH=E1/(dd*(mm[0]-mm[1])), BF=E0*E1/(dd*Q+dd*(1-dd)*Dl))
def predicted(T, x, y):
    S = set()
    if x <= T['BM']: S.add(('L', 'L'))
    if y >= T['AM']: S.add(('H', 'H'))
    if T['BM'] <= y and x <= T['AM']: S.add(('L', 'H'))
    if y < T['BF'] and x > T['AF']: S.add(('S', 'S'))
    if T['BF'] <= y < T['AM'] < x: S.add(('S', 'H'))
    if y < T['BM'] < x <= T['AF']: S.add(('L', 'S'))
    return S
def draw(rng, ordered, k1zero=False):
    while True:
        dd = Fr(rng.randint(50, 99), 100)
        a = sorted(Fr(rng.randint(0 if k1zero else 1, 99), 100) for _ in range(2)); b = sorted(Fr(rng.randint(1, 99), 100) for _ in range(2))
        kk = (a[1], Fr(0) if k1zero else a[0]); mm = (b[1], b[0])
        if kk[0] <= kk[1] or mm[0] <= mm[1]: continue
        if (mm[0]-mm[1])-(kk[0]-kk[1]) <= 0: continue
        if ordered and not (kk[0] <= mm[0] and kk[1] <= mm[1]): continue
        return dd, kk, mm
rng = random.Random(7)
allmaps = list(itertools.product('LHSX', repeat=2))
for label, ordered, k1zero, N in (('(M) holds: kappa_i<=mu_i', True, False, 1500), ('no order between kappa and mu', False, False, 1500), ('kappa_1 = 0', True, True, 400)):
    mism = 0; noeq = 0; nx = 0; orderfail = 0; alphaneg = 0; tot = 0
    for t in range(N):
        par = draw(rng, ordered, k1zero); T = thresholds(par)
        if not (T['BF'] < T['AF'] < T['AL'] < T['AM'] and T['BM'] < T['BH'] < T['AM'] and T['BM'] < T['AL'] and T['BH'] < T['AL'] and T['BH'] < T['AF']): orderfail += 1
        lo = min(T.values())/2; hi = max(T.values())*2
        for rep in range(4):
            vals_ = sorted(lo+(hi-lo)*Fr(rng.randint(1, 10**6), 10**6) for _ in range(2)); y, x = vals_
            if x == y: continue
            eq = {O for O in allmaps if is_eq(O, par, x, y)}; tot += 1
            if any('X' in O for O in eq): nx += 1
            if eq != predicted(T, x, y): mism += 1
            if not eq: noeq += 1
    print(f'{label}: {N} parameter draws, {tot} (x,y) cases: mismatches {mism}, no equilibrium {noeq}, equilibria with a switch state {nx}, Lemma O strict order fails {orderfail}')
# tie cases: x or y exactly at a threshold
rng = random.Random(11); tie_mism = []; cnt = 0
for t in range(300):
    par = draw(rng, True); T = thresholds(par); names = list(T)
    for nm in names:
        for who in 'xy':
            other = T[nm]*Fr(rng.randint(5, 195), 100)
            x, y = (T[nm], other) if who == 'x' else (other, T[nm])
            if not x > y: continue
            eq = {O for O in allmaps if is_eq(O, par, x, y)}; cnt += 1
            if eq != predicted(T, x, y): tie_mism.append((nm, who, sorted(eq), sorted(predicted(T, x, y))))
from collections import Counter
print('tie cases', cnt, 'mismatches', len(tie_mism)); print(Counter((a, b, str(c), str(e)) for a, b, c, e in tie_mism).most_common(12))
# welfare at equality theta_j = c*B_M: M vs F from status quo 0
par = (Fr(95, 100), (Fr(3, 10), Fr(15, 100)), (Fr(9, 10), Fr(3, 10))); T = thresholds(par)
for w in (T['BM'], T['BM']*Fr(101, 100), T['AM']*2):
    _, VM = gains(('L', 'H'), par, w); _, VF = gains(('S', 'S'), par, w)
    print('weight', float(w), ' loss M - loss F at (q=0,l),(q=0,h):', float(VM[0]-VF[0]), float(VM[1]-VF[1]), '  at (q=1,l),(q=1,h):', float(VM[2]-VF[2]), float(VM[3]-VF[3]))
