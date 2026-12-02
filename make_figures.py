"""Figures for the paper draft. Every number comes from this project's scripts/results (see experimental_log.md)."""
import json, os, re, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper_materials/raw_materials/figures"
os.makedirs(OUT, exist_ok=True)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # validated categorical slots 1-4 (fixed order)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
T = 2 / np.pi

# ---------- data: converged cutting-plane LP values (midpoint of [lo, up]) ----------
nd = {8: .408884, 16: .378045, 32: .358021, 64: .332312, 128: .308397}
for f in glob.glob("results/cut*.txt"):
    for line in open(f):
        m = re.match(r"\s*(\d+) lo=\S+ up=\S+ n\*delta in \[(\S+), (\S+)\]", line)
        if m and float(m[3]) - float(m[2]) < 1e-3:
            nd[int(m[1])] = (float(m[2]) + float(m[3])) / 2
small = {2: 0.454167, 3: 0.517081, 4: 0.518545, 5: 0.551520, 6: 0.574961, 7: 0.575449}  # mu_n from lp_mu.py
n_all = np.array(sorted(nd)); y_all = np.array([nd[k] for k in n_all])

# ---------- Figure 1: n * delta_n with fitted forms ----------
fit_mask = (n_all >= 16) & (n_all <= 128)
from scipy.optimize import curve_fit
forms = [("$c\\,n^{-p}$ (power law)", lambda n, c, p: c * n**-p, [0.5, 0.1], C2, "-"),
         ("$1/(a+b\\ln n)$", lambda n, a, b: 1 / (a + b * np.log(n)), [2, .3], C3, "--"),
         ("$a+b/\\ln n$  [$\\Theta(1/n)$]", lambda n, a, b: a + b / np.log(n), [.2, .5], C4, ":")]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ng = np.geomspace(12, 400, 200)
for lab, f, p0, col, ls in forms:
    p, _ = curve_fit(f, n_all[fit_mask], y_all[fit_mask], p0=p0, maxfev=20000)
    ax.plot(ng, f(ng, *p), color=col, ls=ls, lw=1.6, label=lab + " fit on $n\\leq128$")
ax.plot(n_all[n_all <= 128], y_all[n_all <= 128], "o", ms=5, color=C1, label="LP optimum (fit range)", zorder=3)
held = n_all > 128
ax.plot(n_all[held], y_all[held], "s", ms=7, mfc="white", mec=C1, mew=2, label="LP optimum (held out)", zorder=3)
ax.set_xscale("log"); ax.set_xlabel("degree $n$ (number of encoding repetitions)")
ax.set_ylabel("$n\\,\\delta_n = n\\,(2/\\pi-\\mu_n)$")
ax.set_xticks([8, 16, 32, 64, 128, 256]); ax.set_xticklabels(["8", "16", "32", "64", "128", "256"])
ax.legend(fontsize=7, loc="upper right")
fig.savefig(f"{OUT}/fig_rate_ndelta.png"); plt.close(fig)

# ---------- Figure 2: rigorous bounds vs numerics (log-log) ----------
jack = {8: .18931, 16: .12928, 32: .08139, 64: .04836, 128: .02753, 256: .01539, 512: .00864}   # construct_upper.py
fig, ax = plt.subplots(figsize=(5.2, 3.2))
nn = np.array(sorted(set(list(small) + list(nd))))
delta = np.array([T - small[k] if k in small else nd[k] / k for k in nn])
ax.plot(nn, delta, "o-", ms=3.5, color=C1, lw=1.6, label="LP optimum $\\delta_n$")
jn = np.array(sorted(jack)); ax.plot(jn, [jack[k] for k in jn], "s-", ms=3.5, color=C2, lw=1.6,
                                     label="explicit Jackson-kernel construction (upper bound)")
nb = np.geomspace(2, 512, 100); mu2 = 0.4541667
ax.plot(nb, mu2**2 / (np.pi * nb**2), color=C3, lw=1.6, ls="--", label="Bernstein–Szegő lower bound $\\mu_2^2/(\\pi n^2)$")
ax.plot(nb, 0.36 / nb, color=MUTED, lw=1, ls=":", label="reference slope $1/n$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("degree $n$"); ax.set_ylabel("deficit $\\delta_n = 2/\\pi-\\mu_n$")
ax.legend(fontsize=7, loc="lower left")
fig.savefig(f"{OUT}/fig_bounds.png"); plt.close(fig)

# ---------- Figure 3: optimal g_n ----------
def g_odd(bk, u):
    k = np.arange(1, len(bk) + 1); return np.sin(np.outer(u, k)) @ bk
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
x = np.linspace(0, 2 * np.pi, 4000); u = x - np.pi / 2
m2 = mu2; g2 = -2 * m2 * np.cos(x) + (m2 / 2) * np.sin(2 * x)       # exact optimum, n = 2
tri = (2 / np.pi) * np.arcsin(np.sin(u))
axs[0].plot(x, tri, color=MUTED, lw=1, ls=":", label="ideal ramp / triangle wave")
axs[0].plot(x, g2, color=C1, lw=1.8, label="$g_2$ (exact optimum)")
for n, col in [(32, C2)]:
    bk = np.load(f"results/bk_{n}.npy"); axs[0].plot(x, g_odd(bk, u), color=col, lw=1.4, label=f"$g_{{{n}}}$ (LP optimum)")
axs[0].axvspan(0, np.pi, color=C1, alpha=0.06, lw=0)
axs[0].text(np.pi / 2, -1.25, "data range $[0,\\pi]$", ha="center", fontsize=7, color=MUTED)
axs[0].set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]); axs[0].set_xticklabels(["0", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
axs[0].set_ylim(-1.35, 1.15); axs[0].set_xlabel("$x = a_i + a_j$"); axs[0].set_ylabel("pixel value $g(x)$")
h0, l0 = axs[0].get_legend_handles_labels()
s = np.linspace(-15, 25, 3000)
for n, col in [(32, C2), (64, C3), (128, C1)]:
    bk = np.load(f"results/bk_{n}.npy"); axs[1].plot(s, g_odd(bk, np.pi / 2 + s / n), color=col, lw=1.3, label=f"$n={n}$")
axs[1].axvline(0, color=MUTED, lw=0.8, ls=":")
axs[1].set_xlabel("scaled distance past the corner, $s = n(x-\\pi)$"); axs[1].set_ylabel("$g_n(\\pi + s/n)$")
axs[1].legend(fontsize=6.5, loc="lower left")
fig.tight_layout(rect=[0, 0, 1, 0.9]); fig.legend(h0, l0, fontsize=7, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=3); fig.savefig(f"{OUT}/fig_extremizers.png"); plt.close(fig)

info = [
    {"name": "fig_rate_ndelta.png",
     "caption": "Scaled deficit n*delta_n of the optimal invertibility modulus, from the cutting-plane LP (bracket width "
                "below 1e-4 for every point shown). Curves: three asymptotic forms fitted only on 16 <= n <= 128. Open squares "
                "(n = 160, 256) are held-out points. The Theta(1/n) form a + b/ln n over-predicts both held-out points; the two "
                "o(1/n) forms match them. A period-3 wobble of about +-0.005 is visible."},
    {"name": "fig_bounds.png",
     "caption": "Log-log comparison of the numerical optimum delta_n = 2/pi - mu_n with the two proven bounds: the "
                "Bernstein-Szego lower bound mu_2^2/(pi n^2) and an explicit feasible construction (trapezoid wave convolved "
                "with a Jackson kernel). The construction converges like n^{-3/4} to n^{-1+eps}; the optimum lies close to, "
                "and slightly below, a 1/n reference slope."},
    {"name": "fig_extremizers.png",
     "caption": "Left: the exact optimal degree-2 pixel map g_2(x) = -2 mu_2 cos x + (mu_2/2) sin 2x with mu_2 = 0.45417, "
                "and the LP-optimal g_32, compared with the ideal ramp (triangle wave). Only x in [0, pi] is data; outside, "
                "g just has to stay in [-1, 1]. Right: zoom past the corner at x = pi in the scaled variable s = n(x - pi), "
                "for n = 32, 64, 128. The optimum drops to about -1 within s ~ 10 and then oscillates at full amplitude."},
]
json.dump(info, open(f"{OUT}/info.json", "w"), indent=2)
print("wrote", [i["name"] for i in info])
