"""Figures 1 and 2. Run from this folder; reads the curve data from ../code13/curve_fine.txt and ../code14/curve_dov.txt."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "cm"})

# ---------- Figure 1: two-state core ----------
d, k0, k1, m0, m1, c, thD = 0.95, 0.3, 0.15, 0.9, 0.3, 1.0, 1.0
E0, E1 = 1 - d*(m0 - k0), 1 - d*(m1 - k1)
F0, F1 = 1 - d*m0, 1 - d*m1
Q = k0*F1 - k1*F0; Dl = (m0 - m1) - (k0 - k1)
AM = E1/(d*(k0 - k1)); BM = E0/(d*(m0 - m1)); AF = E0*E1/(d*Q); BF = E0*E1/(d*Q + d*(1-d)*Dl)
assert BM <= thD <= BF
fM = k0/(1 - m1 + k0); fF = k0/(1 - m0 + k0); fHH = k1/(1 - m1 + k1)
th = np.linspace(1.0, 10.0, 2000)
fig, ax = plt.subplots(figsize=(5.6, 3.1))
ax.axvspan(AF*c, AM*c, color="#efefef", lw=0)
ax.text((AF+AM)/2*c, 0.81, "two equilibria", ha="center", va="bottom", color=INK2, fontsize=8)
# committee: M branch up to A_M, F branch from A_F
ax.plot(th[th <= AM*c], np.full((th <= AM*c).sum(), fM), color=BLUE, lw=2, solid_capstyle="round")
ax.plot(th[th >= AF*c], np.full((th >= AF*c).sum(), fF), color=BLUE, lw=2, solid_capstyle="round")
ax.text(9.9, fF + 0.02, "committee, frozen F", color=INK, ha="right", va="bottom")
ax.text(1.05, fM + 0.02, "committee, responsive M = dove alone", color=INK, ha="left", va="bottom")
# hawk alone
hk = np.where(th <= AM*c, fM, fHH)
ax.plot(th, hk, color=ORANGE, lw=2, ls=(0, (4, 2)))
ax.text(9.9, fHH - 0.02, "hawk alone", color=INK, ha="right", va="top")
ax.axvline(AM*c, color=GREY, lw=0.8, ls=":")
ax.text(AM*c + 0.08, 0.05, r"$cA_M$", color=INK2)
ax.text(AF*c - 0.08, 0.05, r"$cA_F$", color=INK2, ha="right")
ax.axvline(AF*c, color=GREY, lw=0.8, ls=":")
ax.set_xlim(1, 10); ax.set_ylim(0, 0.9)
ax.set_xlabel(r"hawk weight $\theta_H$ (dove fixed at $\theta_D=1$)")
ax.set_ylabel("long-run share of high inflation")
fig.tight_layout(); fig.savefig("fig_core.pdf"); fig.savefig("fig_core.png", dpi=200)
print("core thresholds", AM, AF, BM, BF, fM, fF, fHH)

# ---------- Figure 2: Gaussian model, cutoffs against hawk weight ----------
def load(fn, cols):
    rows = []
    for line in open(fn):
        if line.startswith("#") or "|" not in line: continue
        left, right = line.split("|")
        b = float(left.split()[0]); r = right.split()
        rows.append((b, float(r[0]), float(r[cols])))
    return rows
r13 = load("../code13/curve_fine.txt", 5)
r14 = load("../code14/curve_dov.txt", 5)
pts = {}
for b, a, x in r13 + r14:
    pts[round(b, 4)] = (a, x)
B = np.array(sorted(pts)); A = np.array([pts[b][0] for b in B]); X = np.array([pts[b][1] for b in B])
keep = X > 0
B, A, X = B[keep], A[keep], X[keep]
TH = 3*X
# end point of the curve: theta_H = 0.2 at a = b = b_d
bd = 2.3056177054
B = np.append(B, bd); A = np.append(A, bd); TH = np.append(TH, 0.2)
np.savetxt("curve_points.csv", np.c_[B, A, TH], delimiter=",", header="b,a,theta_H", comments="")
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.axvspan(0.8064, 0.8942, color="#efefef", lw=0)
ax.text(0.85, 23.0, "three\nequilibria", ha="center", va="top", color=INK2, fontsize=8)
ax.plot(TH, A, color=BLUE, lw=2)
ax.plot(TH, B, color=ORANGE, lw=2)
ax.axhline(19.792855, color=BLUE, lw=0.8, ls=":")
ax.axhline(-7.508118, color=ORANGE, lw=0.8, ls=":")
ax.axhline(3.0, color=GREY, lw=0.8, ls="--")
ax.text(110, 20.4, r"hike threshold $a$  $\to 19.79$", color=INK, ha="right", va="bottom")
ax.text(110, -8.2, r"cut threshold $b$  $\to c^{*}=-7.51$", color=INK, ha="right", va="top")
ax.text(110, 3.5, r"mean inflation at the low rate, $\bar\pi_0=3$", color=INK2, ha="right", va="bottom", fontsize=8)
ax.set_xscale("log"); ax.set_xlim(0.2, 120); ax.set_ylim(-10, 24)
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"])
ax.set_xlabel(r"hawk weight $\theta_H$ (dove fixed at $\theta_D=0.2$, log scale)")
ax.set_ylabel(r"inflation threshold $\pi$")
fig.tight_layout(); fig.savefig("fig_cutoffs.pdf"); fig.savefig("fig_cutoffs.png", dpi=200)
print("curve points", len(B), "theta range", TH.min(), TH.max())
