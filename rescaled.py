"""Rescaled-encoding baseline: pixel g(x) = h(c x), x in [0,pi], h a degree-n trig polynomial with |h| <= 1.
mu_n(c) = c * min_{|y - centre| <= c pi/2} |h'(y)|.  A constant phase shift is free (absorbed into W), so the data
window is centred and, by convexity + symmetrisation, h is odd about the centre: h(u) = sum_k b_k sin(k u).
LP: max t  s.t.  h'(u) >= t on u in [0, c pi/2],  |h(u)| <= 1 on u in [0, pi].   mu_n(c) = c t.
c = 1 recovers lp_cutting.solve.  Same cutting-plane scheme; returns certified [lo, up] brackets."""
import sys, json, time
import numpy as np
from scipy.optimize import linprog, minimize_scalar
from lp_cutting import evals, local_min_pts


def solve_c(n, c, tol=1e-10, max_it=80):
    k = np.arange(1, n + 1).astype(float)
    L = c * np.pi / 2                      # half-width of the data window in the h variable
    xs = np.linspace(0, L, 4 * n + 1); ys = np.linspace(0, np.pi, 8 * n + 1)
    xf = np.linspace(0, L, 60 * n + 1); yf = np.linspace(0, np.pi, 120 * n + 1)
    up_prev = None
    for it in range(max_it):
        D = k * np.cos(np.outer(xs, k)); G = np.sin(np.outer(ys, k))
        cost = np.zeros(n + 1); cost[-1] = -1
        A = np.vstack([np.hstack([-D, np.ones((len(xs), 1))]),
                       np.hstack([G, np.zeros((len(ys), 1))]), np.hstack([-G, np.zeros((len(ys), 1))])])
        b = np.concatenate([np.zeros(len(xs)), np.ones(2 * len(ys))])
        if up_prev is not None and up_prev <= 1e-12:
            break
        r = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 1), method="highs")
        assert r.status == 0, r.message
        bk, up = r.x[:n], r.x[-1]; up_prev = up
        if up <= 1e-12:                       # no monotone h on this window: mu = 0
            return bk, 0.0, 0.0
        _, d1f, _, _ = evals(bk, k, xf)
        cx = np.concatenate([local_min_pts(d1f, xf), [0.0, L]])
        for _ in range(8):
            _, _, d2, d3 = evals(bk, k, cx)
            cx = np.clip(cx - np.where(np.abs(d3) > 1e-12, d2 / d3, 0.0), 0, L)
        gf, _, _, _ = evals(bk, k, yf)
        cy = local_min_pts(-np.abs(gf), yf)
        for _ in range(8):
            _, d1, d2, _ = evals(bk, k, cy)
            cy = np.clip(cy - np.where(np.abs(d2) > 1e-12, d1 / d2, 0.0), 0, np.pi)
        mt = min(evals(bk, k, cx)[1].min(), d1f.min())
        sup = max(np.abs(evals(bk, k, cy)[0]).max(), np.abs(gf).max())
        lo = mt / sup if sup > 1e-12 else 0.0
        if up - lo < tol:
            break
        xs = np.concatenate([xs, cx]); ys = np.concatenate([ys, cy])
    return bk, c * up, c * lo


def best_c(n, cmax=1.98):
    """Maximise mu_n(c) over c: coarse scan, then bounded Brent on the best bracket."""
    cs = np.linspace(0.05, cmax, 80)
    vals = [solve_c(n, c, tol=1e-7)[2] for c in cs]
    vals = [v if np.isfinite(v) else -1.0 for v in vals]
    i = int(np.argmax(vals)); a, b = cs[max(i - 1, 0)], cs[min(i + 1, len(cs) - 1)]
    res = minimize_scalar(lambda c: -solve_c(n, c, tol=1e-9)[2], bounds=(a, b), method="bounded",
                          options=dict(xatol=1e-6))
    bk, up, lo = solve_c(n, res.x)
    return float(res.x), bk, up, lo, (cs.tolist(), [float(v) for v in vals])


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    out = {}
    for n in ns:
        t = time.time()
        c, bk, up, lo, scan = best_c(n)
        _, up1, lo1 = solve_c(n, 1.0)
        out[n] = dict(c_star=c, lo=lo, up=up, lo_c1=lo1, up_c1=up1, bk=bk.tolist(), scan=scan)
        print(f"n={n:3d} c*={c:.5f} mu(c*) in [{lo:.9f},{up:.9f}]  mu(1)={lo1:.9f}  "
              f"gap(c*)={2/np.pi-lo:.3e} gap(1)={2/np.pi-lo1:.3e} ({time.time()-t:.0f}s)", flush=True)
        json.dump(out, open("results/rescaled.json", "w"), indent=1)
