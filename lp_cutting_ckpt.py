"""Checkpointed, crash-tolerant version of lp_cutting.solve (same algorithm, same tolerances).
Differences from lp_cutting.py (used for n <= 256):
  * the active point sets xs, ys and the best iterate are saved to results/ckpt_{n}.npz after every iteration,
    and a rerun resumes from that checkpoint;
  * if HiGHS returns a non-optimal status (e.g. status 15 'model_status Unknown'), the same LP is re-solved with
    dual simplex, then interior point (with crossover), before giving up. 'up' is only recorded from an LP that
    was solved to optimality (otherwise it is not a valid upper bound);
  * if those fail, dual simplex and interior point are retried with presolve off;
  * cut points closer than 1e-11 to an existing point are not re-added (avoids near-duplicate rows).
Usage: python lp_cutting_ckpt.py N [N ...]
"""
import os, sys, time
import numpy as np
from scipy.optimize import linprog
from lp_cutting import evals, local_min_pts

METHODS = [("highs", {}), ("highs-ds", {}), ("highs-ipm", {}),
           ("highs-ds", {"presolve": False}), ("highs-ipm", {"presolve": False})]


def lp(c, A, b, n):
    for m, opt in METHODS:
        r = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 1), method=m, options=opt)
        if r.status == 0:
            return r, m + ("-nopre" if opt else "")
        print(f"    {m}: status {r.status} ({r.message[:80]}); retrying", flush=True)
    raise RuntimeError("all HiGHS methods failed")


def new_pts(old, cand, eps=1e-11):
    old = np.sort(old)
    i = np.clip(np.searchsorted(old, cand), 1, len(old) - 1)
    d = np.minimum(np.abs(cand - old[i - 1]), np.abs(cand - old[i]))
    return cand[d > eps]


def solve(n, tol=1e-9, max_it=60):
    ck = f"results/ckpt_{n}.npz"
    k = np.arange(1, n + 1).astype(float)
    xf = np.linspace(0, np.pi / 2, 60 * n + 1)
    yf = np.linspace(0, np.pi, 120 * n + 1)
    if os.path.exists(ck):
        z = np.load(ck)
        xs, ys, it0 = z["xs"], z["ys"], int(z["it"]) + 1
        print(f"  resuming n={n} at it{it0} ({len(xs)+len(ys)} pts)", flush=True)
    else:
        xs = np.linspace(0, np.pi / 2, 4 * n + 1)
        ys = np.linspace(0, np.pi, 8 * n + 1)
        it0 = 0
    bk = up = lo = None
    for it in range(it0, max_it):
        t = time.time()
        D = k * np.cos(np.outer(xs, k)); G = np.sin(np.outer(ys, k))
        c = np.zeros(n + 1); c[-1] = -1
        A = np.vstack([np.hstack([-D, np.ones((len(xs), 1))]),
                       np.hstack([G, np.zeros((len(ys), 1))]),
                       np.hstack([-G, np.zeros((len(ys), 1))])])
        b = np.concatenate([np.zeros(len(xs)), np.ones(2 * len(ys))])
        r, meth = lp(c, A, b, n)
        bk, up = r.x[:n], r.x[-1]
        _, d1f, _, _ = evals(bk, k, xf)
        cx = np.concatenate([local_min_pts(d1f, xf), [0.0, np.pi / 2]])
        for _ in range(8):
            _, _, d2, d3 = evals(bk, k, cx)
            cx = np.clip(cx - np.where(np.abs(d3) > 1e-12, d2 / d3, 0.0), 0, np.pi / 2)
        gf, _, _, _ = evals(bk, k, yf)
        cy = local_min_pts(-np.abs(gf), yf)
        for _ in range(8):
            _, d1, d2, _ = evals(bk, k, cy)
            cy = np.clip(cy - np.where(np.abs(d2) > 1e-12, d1 / d2, 0.0), 0, np.pi)
        mt = min(evals(bk, k, cx)[1].min(), d1f.min())
        sup = max(np.abs(evals(bk, k, cy)[0]).max(), np.abs(gf).max())
        lo = mt / sup
        print(f"  n={n} it{it} [{meth}] pts={len(xs)+len(ys)} up={up:.10f} lo={lo:.10f} gap={up-lo:.2e} "
              f"n*delta in [{n*(2/np.pi-up):.6f}, {n*(2/np.pi-lo):.6f}] ({time.time()-t:.0f}s)", flush=True)
        np.save(f"results/bk_{n}_partial.npy", bk)
        if up - lo < tol:
            break
        xs = np.concatenate([xs, new_pts(xs, cx)]); ys = np.concatenate([ys, new_pts(ys, cy)])
        np.savez(ck, xs=xs, ys=ys, it=it, up=up, lo=lo)
    return bk, up, lo


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]]:
        t = time.time(); bk, up, lo = solve(n)
        np.save(f"results/bk_{n}.npy", bk)
        print(f"{n:5d} lo={lo:.10f} up={up:.10f} n*delta in [{n*(2/np.pi-up):.6f}, {n*(2/np.pi-lo):.6f}] ({time.time()-t:.0f}s)", flush=True)
