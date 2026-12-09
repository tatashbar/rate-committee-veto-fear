"""Detail of the check in tight.py. tight.py prints {'maps': 38632, 'viol': 4}: this program repeats its loop
(same seed, same chains, same functions) and prints the two kinds of chains and each case in which the hawk ceiling
of a map exceeds X_D = 1/(delta min D_1) by more than the relative tolerance 1e-9 of tight.py.
Run from this folder:  python tight_detail.py
Importing lemmaL and tight runs their own loops first, so their result lines are printed before the lines of this file."""
import sys, os, collections
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../code2'); sys.path.insert(0, '../code3')
import numpy as np
from kstate import chain, maps
from lemmaL import rand_chain
from tight import ag
rng = np.random.default_rng(21); st = collections.Counter(); fam = collections.Counter()
for t in range(400):
    K = int(rng.integers(3, 6)); d = float(rng.choice([0.5, 0.8, 0.9, 0.95, 0.99]))
    P = chain(K, rng.uniform(0.2, 0.95), rng.uniform(0, 2), rng.uniform(0.1, 1.5), rng.uniform(0.3, 1.2)) if t % 2 else rand_chain(K, rng)
    kind = 'discretized AR(1) chain, chain()' if t % 2 else 'random monotone chain, rand_chain()'
    fam[kind] += 1
    h = np.cumsum(rng.uniform(0.01, 1, K))
    X1 = np.linalg.solve(np.eye(K) - d * P[1], h); D = (P[0] - P[1]) @ X1; B = 1 / (d * D.min())
    st['chains with min D_1 > 0'] += int(D.min() > 0)
    C = np.cumsum(P, axis=2)
    okM = all(np.all(C[i, p + 1] <= C[i, p] + 1e-12) for i in (0, 1) for p in range(K - 1))   # (M): rows stochastically increasing
    okD = bool(np.all(C[1] >= C[0] - 1e-12))                                                  # (D): P_1 below P_0
    st['chains with (M) and (D)'] += int(okM and okD)
    for Om in maps(K):
        Ls = [p for p in range(K) if Om[p] == 'L']
        if not Ls: continue
        al, ga = ag(Om, P, h, d, K)
        cs = [ga[p] / al[p] for p in Ls if al[p] > 0]
        if not cs: continue
        xb = min(cs); st['maps'] += 1
        if xb > B * (1 + 1e-9):
            st['viol'] += 1
            print(f'ceiling above X_D: chain {t} ({kind}), K={K}, delta={d}, map {"".join(Om)}: '
                  f'ceiling {xb:.12g} against X_D {B:.12g}, relative excess {xb/B-1:.3e}, min D_1 = {D.min():.3e}')
print(dict(st), dict(fam))
