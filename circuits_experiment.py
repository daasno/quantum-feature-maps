"""Circuit experiment: build circuits for the paper's targets, simulate them, and save data + figures.
Extends circuits.py with (i) a scaling run to n = 256, (ii) a rebuild of every circuit from its printed ZYZ angles."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import circuits as C
import lp_cutting

OUT = "results/circuits"; FIG = "paper_materials/raw_materials/figures"
os.makedirs(OUT, exist_ok=True)

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def RZ(a): return np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)])
def RY(b): return np.array([[np.cos(b / 2), -np.sin(b / 2)], [np.sin(b / 2), np.cos(b / 2)]])


def from_angles(Ws, digits=None):
    """Rebuild each gate as R_Z(alpha) R_Y(beta) R_Z(gamma) from its angles (optionally rounded)."""
    out = []
    for W in Ws:
        a, b, c = C.zyz_angles(W)
        if digits is not None:
            a, b, c = (round(v, digits) for v in (a, b, c))
        out.append(RZ(a) @ RY(b) @ RZ(c))
    return out


def targets():
    g2, mu2 = C.g2_exact()
    yield "g2", 2, g2, mu2
    bk3, _, lo3 = lp_cutting.solve(3)
    np.save("results/bk_3.npy", bk3)
    g3 = C.g_from_bk(bk3); s3 = C.true_sup(g3, 3)
    yield "g3", 3, (lambda x: g3(x) / s3), lo3
    for n in (8, 16, 32, 64, 128, 256):
        gn = C.g_from_bk(np.load(f"results/bk_{n}.npy")); sn = C.true_sup(gn, n)
        yield f"g{n}", n, (lambda x, gn=gn, sn=sn: gn(x) / sn), None


x = np.linspace(0, 2 * np.pi, 4001)
rows, curves = [], {}
for name, n, g, mu_ref in targets():
    t = time.time()
    try:
        Ws = C.build_circuit(g, n)
    except AssertionError as e:
        print(f"{name}: construction FAILED: {e}", flush=True)
        rows.append(dict(name=name, n=n, failed=str(e))); continue
    zs = C.simulate(Ws, x); err = np.abs(zs - g(x)).max()
    err_ang = np.abs(C.simulate(from_angles(Ws), x) - g(x)).max()
    err_ang6 = np.abs(C.simulate(from_angles(Ws, 6), x) - g(x)).max()
    cs = C.trig_coeffs(lambda tt: C.simulate(Ws, tt), n)
    ks = np.arange(-n, n + 1); xd = np.linspace(0, np.pi, 40001)
    dg = (np.exp(1j * np.outer(xd, ks)) @ (1j * ks * cs)).real
    mu_sim = float(np.abs(dg).min()) if dg.min() * dg.max() > 0 else 0.0
    sup_sim = float(np.abs(zs).max())
    r = dict(name=name, n=n, max_err=float(err), err_from_angles=float(err_ang), err_angles_6dp=float(err_ang6),
             mu_sim=mu_sim, mu_ref=mu_ref, sup_sim=sup_sim, secs=round(time.time() - t, 1),
             angles=[list(map(float, C.zyz_angles(W))) for W in Ws])
    rows.append(r)
    print(f"{name:>5s} n={n:3d} err={err:.2e} err(angles)={err_ang:.2e} err(6dp)={err_ang6:.2e} "
          f"mu_sim={mu_sim:.7f} sup={sup_sim:.12f} ({r['secs']}s)", flush=True)
    if n in (2, 3, 32):
        curves[name] = dict(g=g(x), z=zs, dg=dg, xd=xd)

json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)

# random-target scaling (round trip) for the error-vs-n figure
rng = np.random.default_rng(1); rand_err = {}
for n in (1, 2, 4, 8, 16, 32, 64, 128):
    e = []
    for _ in range(3):
        R = [np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0] for _ in range(n + 1)]
        R = [W / np.sqrt(np.linalg.det(W)) for W in R]
        gr = lambda tt, R=R: C.simulate(R, np.atleast_1d(tt))
        try:
            Wb = C.build_circuit(gr, n); e.append(float(np.abs(C.simulate(Wb, x) - gr(x)).max()))
        except AssertionError:
            e.append(np.nan)
    rand_err[n] = e; print(f"random n={n}: {e}", flush=True)
json.dump({str(k): v for k, v in rand_err.items()}, open(f"{OUT}/random_roundtrip.json", "w"), indent=1)

# ---------------- Figure A: target vs simulated circuit output
fig, axs = plt.subplots(2, 3, figsize=(10, 4.6), sharex="col", gridspec_kw=dict(height_ratios=[2.2, 1]))
for j, (name, lab) in enumerate([("g2", "$n=2$ (exact $g_2$)"), ("g3", "$n=3$ (LP $g_3$)"), ("g32", "$n=32$ (LP $g_{32}$)")]):
    if name not in curves: continue
    d = curves[name]; ax = axs[0, j]
    ax.axvspan(0, np.pi, color=C1, alpha=0.06, lw=0)
    ax.plot(x, d["g"], color=MUTED, lw=3.2, alpha=0.45, label="target $g$ (LP / theorem)")
    ax.plot(x, d["z"], color=C1, lw=1.1, label=r"simulated circuit $\langle Z\rangle$")
    ax.set_title(lab, fontsize=9.5, color=INK); ax.set_ylim(-1.15, 1.15)
    ax.text(0.08, -1.05, "data range $[0,\\pi]$", fontsize=7.5, color=MUTED)
    if j == 0: ax.set_ylabel("pixel value"); ax.legend(fontsize=7.5, loc="upper left")
    ax = axs[1, j]
    ax.semilogy(x, np.abs(d["z"] - d["g"]) + 1e-18, color=C2, lw=0.7)
    ax.set_ylim(1e-18, 1e-9); ax.set_xticks([0, np.pi, 2 * np.pi]); ax.set_xticklabels(["0", "$\\pi$", "$2\\pi$"])
    ax.set_xlabel("$x=a_i+a_j$")
    if j == 0: ax.set_ylabel(r"$|\langle Z\rangle-g|$")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_circuits_match.png", dpi=200); plt.close(fig)

# ---------------- Figure B: reconstruction error vs n
fig, ax = plt.subplots(figsize=(5, 3.2))
ok = [r for r in rows if "failed" not in r]
ax.semilogy([r["n"] for r in ok], [r["max_err"] for r in ok], "o-", color=C1, ms=5, lw=1.5, label="paper targets (LP optima)")
ax.semilogy([r["n"] for r in ok], [r["err_from_angles"] for r in ok], "s", mfc="none", color=C3, ms=7, label="rebuilt from ZYZ angles")
rn = [k for k in sorted(rand_err) if np.all(np.isfinite(rand_err[k]))]
ax.semilogy(rn, [max(rand_err[k]) for k in rn], "^--", color=C2, ms=5, lw=1.2, label="random circuits (round trip, worst of 3)")
rf = [k for k in sorted(rand_err) if not np.all(np.isfinite(rand_err[k]))]
if rf:
    ax.plot(rf, [3e-4] * len(rf), "x", color=C2, ms=7, mew=1.6, label="random circuit: construction failed")
for r in rows:
    if "failed" in r: ax.axvline(r["n"], color=C4, ls=":", lw=1.2); ax.text(r["n"], 1e-4, " target failed", color=C4, fontsize=8)
ax.set_xscale("log", base=2); ax.set_xlabel("repetitions $n$"); ax.set_ylabel(r"$\max_x|\langle Z\rangle-g|$")
ax.axhline(1e-12, color=MUTED, lw=0.8, ls=":")
ax.legend(fontsize=7.5); fig.tight_layout(); fig.savefig(f"{FIG}/fig_circuits_error.png", dpi=200); plt.close(fig)
print("figures written", flush=True)
