"""W4/W5 figures: (1) rate with pre-registered held-out n=384, 512; (2) bounds incl. compensated Jackson O(1/n)."""
import json, re, glob, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
OUTS = ["paper_materials/raw_materials/figures", "paper_draft/acmtqc/figures"]
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
T = 2 / np.pi
nd = {8: .408884, 16: .378045, 32: .358021, 64: .332312, 128: .308397}
for f in glob.glob("results/cut*.txt"):
    for line in open(f):
        m = re.match(r"\s*(\d+) lo=\S+ up=\S+ n\*delta in \[(\S+), (\S+)\]", line)
        if m and float(m[3]) - float(m[2]) < 1e-3:
            nd[int(m[1])] = (float(m[2]) + float(m[3])) / 2
n_all = np.array(sorted(nd)); y_all = np.array([nd[k] for k in n_all])
fit = (n_all >= 16) & (n_all <= 256); held = n_all > 256
forms = [("B: $1/(a+b\\ln n)$", lambda n, a, b: 1 / (a + b * np.log(n)), [2, .3], C3, "--"),
         ("C: $c\\,n^{-p}$", lambda n, c, p: c * n**-p, [0.5, 0.1], C2, "-"),
         ("A: $a+b/\\ln n$  [$\\Theta(1/n)$]", lambda n, a, b: a + b / np.log(n), [.2, .5], C4, ":"),
         ("D: $a+b/\\sqrt{n}$  [$\\Theta(1/n)$]", lambda n, a, b: a + b / np.sqrt(n), [.27, .5], MUTED, "-.")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
ng = np.geomspace(12, 800, 200)
for lab, f, p0, col, ls in forms:
    p, _ = curve_fit(f, n_all[fit], y_all[fit], p0=p0, maxfev=20000)
    axs[0].plot(ng, f(ng, *p), color=col, ls=ls, lw=1.4, label=lab)
    axs[1].plot(ng, 1 / f(ng, *p), color=col, ls=ls, lw=1.4)
for ax, tr in ((axs[0], lambda y: y), (axs[1], lambda y: 1 / y)):
    ax.plot(n_all[fit], tr(y_all[fit]), "o", ms=4, color=C1, label="LP optimum (fit, $16\\leq n\\leq 256$)", zorder=3)
    if held.any():
        ax.plot(n_all[held], tr(y_all[held]), "s", ms=7, mfc="white", mec=C1, mew=2,
                label="pre-registered held-out", zorder=3)
    ax.set_xscale("log"); ax.set_xticks([16, 32, 64, 128, 256, 512]); ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
    ax.set_xlabel("degree $n$")
axs[0].set_ylabel("$n\\,\\delta_n$"); axs[1].set_ylabel("$1/(n\\,\\delta_n)$")
axs[0].legend(fontsize=6.5, loc="upper right")
fig.tight_layout()
for o in OUTS: fig.savefig(f"{o}/fig_rate_ndelta.png")
plt.close(fig)

# bounds figure
cj = {r["n"]: r["ndelta_analytic"] / r["n"] for r in json.load(open("results/compensated_jackson.json"))}
small = {2: 0.454167, 3: 0.517081, 4: 0.518545, 5: 0.551520, 6: 0.574961, 7: 0.575449}
fig, ax = plt.subplots(figsize=(5.2, 3.2))
nn = np.array(sorted(set(list(small) + list(nd))))
delta = np.array([T - small[k] if k in small else nd[k] / k for k in nn])
ax.plot(nn, delta, "o-", ms=3.5, color=C1, lw=1.6, label="LP optimum $\\delta_n$")
jn = np.array(sorted(cj)); ax.plot(jn, [cj[k] for k in jn], "s-", ms=3.5, color=C2, lw=1.6,
                                   label="compensated Jackson construction")
nb = np.geomspace(2, 4096, 100); mu2 = 0.4541667
ax.plot(nb[nb >= 26], 16 / nb[nb >= 26], color=C2, lw=1.2, ls=":", label="proved upper bound $16/n$")
ax.plot(nb, mu2**2 / (np.pi * nb**2), color=C3, lw=1.6, ls="--", label="proved lower bound $\\mu_2^2/(\\pi n^2)$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("degree $n$"); ax.set_ylabel("deficit $\\delta_n = 2/\\pi-\\mu_n$")
ax.legend(fontsize=7, loc="lower left")
for o in OUTS: fig.savefig(f"{o}/fig_bounds.png")
plt.close(fig)
print("ok", dict(zip(n_all.tolist(), y_all.round(4).tolist())))
