"""Counts and summary numbers read from the saved outputs of the curve programs (no solver is run).
Run from this folder:  python mesh_summary.py
Reads ../code13/curve_fine.txt, ../code13/final_fine.txt, ../code14/curve_dov.txt, ../code14/final_dov.txt,
../code14/val_all.txt, ../code15/roundbud.txt, ../code15/deriv.txt and ../code15/lowend.txt.
Prints: the number of mesh points of the curve of cutoff pairs; the a-posteriori error bounds at these points;
the margins of the global vote check on each branch; and the size of a(b) - b_d near the one-member problem."""
import numpy as np

Y = 0.2 / 3.0
B_INF = -7.50811771      # binf.py
B_D = 2.3056177054       # lowend.py


def table(fn):
    return np.array([[float(v) for v in l.split()] for l in open(fn) if l.strip() and not l.startswith('#')])


# ---- mesh points
V = table('../code14/val_all.txt')
R = table('../code15/roundbud.txt')
D = table('../code15/deriv.txt')
bv = np.round(V[:, 0], 6)
print('val_all.txt: rows %d, distinct values of b %d (values that occur twice: %d, from %.2f to %.2f)'
      % (len(bv), len(set(bv)), len(bv) - len(set(bv)),
         min(b for b in set(bv) if list(bv).count(b) > 1), max(b for b in set(bv) if list(bv).count(b) > 1)))
below = sorted(float(b) for b in set(bv) if b < B_INF)
on = sorted(float(b) for b in set(bv) if b >= B_INF)
print('  below b_inf = %.8f (no cutoff equilibrium there): %d values %s' % (B_INF, len(below), below))
print('  mesh points of the curve: %d, from %.2f to %.2f, step %.2f'
      % (len(on), on[0], on[-1], np.round(np.diff(on), 6).max()))
bd = np.round(D[:, 0], 6)
print('deriv.txt: rows %d; same set of b as the mesh points of the curve: %s' % (len(bd), sorted(float(v) for v in bd) == on))
assert np.array_equal(np.round(R[:, 0], 6), bv)

# ---- error bounds at the mesh points of the curve (roundbud.txt: discretisation plus rounding budget)
m = R[:, 0] >= B_INF
b, a, dAa, dGa, dAb, dGb, dAf, dGf, ds, s = R[m].T
x = 1.0 / s
th = 3.0 * x
print('error bounds over the %d mesh points of the curve (rows of roundbud.txt with b >= b_inf, the 16 double rows included: %d)' % (len(on), m.sum()))
print('  alpha at the cutoffs <= %.3e;  gamma at the cutoffs <= %.3e' % (max(dAa.max(), dAb.max()), max(dGa.max(), dGb.max())))
print('  dove gain y*alpha(a) - gamma(a) <= %.3e' % (Y * dAa + dGa).max())
print('  s = alpha(b)/gamma(b) <= %.3e' % ds.max())
hg = x * dAb + dGb
for cap in (3.0, 100.0, 1e9):
    k = th <= cap
    print('  hawk gain x*alpha(b) - gamma(b), own weight, theta_H <= %g: <= %.3e (%d points)' % (cap, hg[k].max(), k.sum()))
i = np.argmin(b)
print('  first mesh point b = %.2f: theta_H = 3 gamma(b)/alpha(b) = %.2f' % (b[i], th[i]))

# ---- global vote check: margins by branch
F1 = 0.806354   # fold values of theta_H are at b between -3.14 and -3.12 and between -2.16 and -2.14 (dersum.py)


def final(fn):
    rows = []
    for l in open(fn):
        if l.startswith('#') or '|' not in l:
            continue
        left, right = l.split('|')
        f = left.split(); r = right.split()
        rows.append((float(f[0]), int(r[0]), int(r[1]), float(r[2]), float(r[3])))
    return np.array(rows)


for fn in ('../code13/final_fine.txt', '../code14/final_dov.txt'):
    T = final(fn)
    print('%s: rows with a check %d, b from %.2f to %.2f, wrong votes %d and %d'
          % (fn, len(T), T[:, 0].min(), T[:, 0].max(), int(T[:, 1].sum()), int(T[:, 2].sum())))
    for name, lo, hi in (('hawkish branch, b <= -3.14', -99, -3.13), ('middle branch, -3.12 <= b <= -2.16', -3.13, -2.15),
                         ('dovish branch, b >= -2.14', -2.15, 99)):
        k = (T[:, 0] > lo) & (T[:, 0] < hi)
        if k.any():
            j0 = np.argmin(np.where(k, T[:, 3], np.inf)); j1 = np.argmin(np.where(k, T[:, 4], np.inf))
            print('   %-36s %3d rows: min margin from status quo 0 %.6f (b = %.2f), from status quo 1 %.6f (b = %.2f); rows with a margin below 0.025: %d'
                  % (name, k.sum(), T[j0, 3], T[j0, 0], T[j1, 4], T[j1, 0], int(np.sum(k & (np.minimum(T[:, 3], T[:, 4]) < 0.025)))))

# ---- near the one-member problem: a(b) - b_d against (theta_H - theta_D)^2  (lowend.txt)
L = []
for l in open('../code15/lowend.txt'):
    f = l.split()
    if l.startswith('#') or l.startswith('beyond') or len(f) < 7:
        continue
    L.append((float(f[0]), float(f[1]), float(f[6])))
L = np.array(L)
k = 3.0 * L[:, 2] >= 1e-4      # closer to b_d the difference a(b) - b_d is below the accuracy of the root
dth = 3.0 * L[k, 2]
ratio = (L[k, 1] - B_D) / dth ** 2
print('lowend.txt: %d rows with theta_H - 0.2 >= 1e-4, theta_H - 0.2 from %.3e to %.3e' % (k.sum(), dth.min(), dth.max()))
print('  a(b) - b_d from %.3e to %.3e;  (a(b) - b_d)/(theta_H - 0.2)^2 between %.3f and %.3f'
      % ((L[k, 1] - B_D).min(), (L[k, 1] - B_D).max(), ratio.min(), ratio.max()))
print('  at theta_H - 0.2 = 1.44e-5 this ratio gives a(b) - b_d of about %.1e' % (np.median(ratio) * 1.44e-5 ** 2))
