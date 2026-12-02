"""Accurate mu_n by cutting planes on the symmetry-reduced LP (g odd in u = x - pi/2).
Iterate: solve the LP on the active point set; locate the true minima of g' on [0,pi/2] and the true extrema
of g on [0,pi] (fine grid + Newton polish); add them; stop when upper - lower < tol.
'up' = LP value on a finite point set (a valid upper bound on mu_n).
'lo' = (true min slope)/(true sup) of the LP solution (a feasible value, hence a lower bound)."""
import sys, time
import numpy as np
from scipy.optimize import linprog


def evals(bk, k, x):
    kx = np.outer(x, k)
    s, c = np.sin(kx), np.cos(kx)
    return s @ bk, (k * c) @ bk, (-k * k * s) @ bk, (-k**3 * c) @ bk


def local_min_pts(f, x):
    i = np.where((f[1:-1] <= f[:-2]) & (f[1:-1] <= f[2:]))[0] + 1
    return x[i]




def solve(n, tol=1e-9, verbose=False, max_it=60):
    k = np.arange(1, n + 1).astype(float)
    xs = np.linspace(0, np.pi / 2, 4 * n + 1)
    ys = np.linspace(0, np.pi, 8 * n + 1)
    xf = np.linspace(0, np.pi / 2, 60 * n + 1)
    yf = np.linspace(0, np.pi, 120 * n + 1)
    for it in range(max_it):
        D = k * np.cos(np.outer(xs, k)); G = np.sin(np.outer(ys, k))
        c = np.zeros(n + 1); c[-1] = -1
        A = np.vstack([np.hstack([-D, np.ones((len(xs), 1))]),
                       np.hstack([G, np.zeros((len(ys), 1))]),
                       np.hstack([-G, np.zeros((len(ys), 1))])])
        b = np.concatenate([np.zeros(len(xs)), np.ones(2 * len(ys))])
        r = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 1), method="highs")
        assert r.status == 0, r.message
        bk, up = r.x[:n], r.x[-1]
        # slope minima: Newton on g'' = 0
        _, d1f, _, _ = evals(bk, k, xf)
        cx = np.concatenate([local_min_pts(d1f, xf), [0.0, np.pi / 2]])
        for _ in range(8):
            _, _, d2, d3 = evals(bk, k, cx)
            step = np.where(np.abs(d3) > 1e-12, d2 / d3, 0.0)
            cx = np.clip(cx - step, 0, np.pi / 2)
        # |g| maxima: Newton on g' = 0
        gf, _, _, _ = evals(bk, k, yf)
        cy = local_min_pts(-np.abs(gf), yf)
        for _ in range(8):
            _, d1, d2, _ = evals(bk, k, cy)
            step = np.where(np.abs(d2) > 1e-12, d1 / d2, 0.0)
            cy = np.clip(cy - step, 0, np.pi)
        mt = min(evals(bk, k, cx)[1].min(), d1f.min())
        sup = max(np.abs(evals(bk, k, cy)[0]).max(), np.abs(gf).max())
        lo = mt / sup
        if verbose:
            print(f"  it{it} pts={len(xs)+len(ys)} up={up:.10f} lo={lo:.10f}", flush=True)
        if up - lo < tol:
            break
        xs = np.concatenate([xs, cx]); ys = np.concatenate([ys, cy])
    return bk, up, lo


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]]:
        t = time.time(); bk, up, lo = solve(n)
        np.save(f"results/bk_{n}.npy", bk)
        print(f"{n:5d} lo={lo:.10f} up={up:.10f} n*delta in [{n*(2/np.pi-up):.6f}, {n*(2/np.pi-lo):.6f}] ({time.time()-t:.0f}s)", flush=True)
