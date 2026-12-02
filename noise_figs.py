"""Figures for the noise study (reviewer W2/W3)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = "paper_materials/raw_materials/figures"
C = {"cos (n=1, GAF)": "#2a78d6", "g2": "#eb6834", "g8": "#1baf7a", "g32": "#eda100", "ramp (classical ref.)": "#6b6a64"}
LAB = {"cos (n=1, GAF)": r"$\cos x$ ($n=1$, GAF)", "g2": r"$g_2$", "g8": r"$g_8$", "g32": r"$g_{32}$",
       "ramp (classical ref.)": "ramp (not realisable)"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#6b6a64", "axes.grid": True, "grid.color": "#e4e3de",
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
A = json.load(open("results/noise/part_a.json")); x = np.array(A["x"])
panels = [("S=1000", "shot noise only, $S=10^3$")]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for ax, (key, title) in zip(axs[:2], panels):
    for name, r in A["maps"].items():
        ls = ":" if name.startswith("ramp") else "-"
        ax.semilogy(x, r["rmse"][key]["curve"], ls, color=C[name], lw=1.4, label=LAB[name])
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("$x=a_i+a_j$")
    ax.set_xticks([0, np.pi / 2, np.pi]); ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
axs[0].set_ylabel(r"RMSE of $\hat x$ (per pixel)")
import noise_study as N
xf = np.linspace(0, np.pi, 90000); nb = 90; ax = axs[1]
for m in N.maps():
    e = np.abs(m.inv(N.noisy(m.g(xf), None, True)) - xf)
    env = e.reshape(nb, -1).max(1); xc = xf.reshape(nb, -1).mean(1)
    ax.semilogy(xc, env, ":" if m.name.startswith("ramp") else "-", color=C[m.name], lw=1.4, label=LAB[m.name])
ax.set_title("exact pixels, 8-bit image (worst error per bin)", fontsize=9.5); ax.set_xlabel("$x=a_i+a_j$")
ax.set_xticks([0, np.pi / 2, np.pi]); ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8)
ax = axs[2]; S = [100, 1000, 10000, 100000]
for name, r in A["maps"].items():
    ls = ":" if name.startswith("ramp") else "-"
    ax.loglog(S, [r["rmse"][f"S={s}"]["worst"] for s in S], ls + "o", color=C[name], ms=3.5, lw=1.2)
    ax.loglog(S, [r["rmse"][f"S={s}, 8-bit"]["worst"] for s in S], ls + "s", color=C[name], ms=3.5, lw=1.2, mfc="none")
ax.set_xlabel("shots per pixel $S$"); ax.set_ylabel("worst-case RMSE over $x\\in[0,\\pi]$")
ax.set_title("filled: shots only; open: shots + 8-bit", fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{FIG}/fig_noise_regimes.png", dpi=200)
print("ok")
