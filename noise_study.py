"""Reviewer W2 + W3: which pixel map is best under which noise, per pixel and with joint decoding.

Maps (all realisable, |g| <= 1):  cos x (n=1, = GAF), mu-optimal g_n for n = 2, 8, 32, and the classical ramp
2x/pi - 1 as a non-realisable reference.
Noise on a pixel estimate:  g_hat = 2 Bin(S, (1+g)/2)/S - 1  (shot noise, S shots), then optional 8-bit
quantisation of [-1, 1] (step 2/255), i.e. the image is stored as a standard 8-bit image.

Part A  per-pixel inversion  x_hat = g^{-1}(clip(g_hat)):  RMSE(x) over a grid of x in [0, pi], worst case + mean.
        Also the pointwise Fisher information per shot F = g'^2 / (1 - g^2) (theorem: min_[0,pi] F <= 1 = cos).
Part B  joint decoding of a in [0, pi/2]^d from all d(d+1)/2 distinct pixels G_ij = g(a_i + a_j):
        bounded nonlinear least squares (init: per-pixel inversion of the diagonal), Monte Carlo RMSE of a,
        plus the Gaussian Cramer-Rao bound from the Fisher matrix of the pixel model.
"""
import json, time, sys
import numpy as np
from scipy.optimize import least_squares
import circuits as C

rng = np.random.default_rng(0)
OUT = "results/noise"
import os; os.makedirs(OUT, exist_ok=True)
Q8 = 2 / 255


# ---------------------------------------------------------------- maps
class TrigMap:
    def __init__(self, name, bk, n):
        self.name, self.n = name, n
        self.k = np.arange(1, len(bk) + 1).astype(float)
        sup = C.true_sup(C.g_from_bk(bk), len(bk)) if n > 2 else 1.0
        self.b = np.asarray(bk) / sup
        xs = np.linspace(0, np.pi, 200001); self._xs, self._gs = xs, self.g(xs)
        assert np.all(np.diff(self._gs) > 0)

    def g(self, x):
        return np.sin(np.multiply.outer(np.asarray(x) - np.pi / 2, self.k)) @ self.b

    def dg(self, x):
        return np.cos(np.multiply.outer(np.asarray(x) - np.pi / 2, self.k)) @ (self.k * self.b)

    def inv(self, y):
        return np.interp(y, self._gs, self._xs)          # clips to [0, pi] automatically


class CosMap:
    name, n = "cos (n=1, GAF)", 1
    def g(self, x): return np.cos(x)
    def dg(self, x): return -np.sin(x)
    def inv(self, y): return np.arccos(np.clip(y, -1, 1))


class RampMap:
    name, n = "ramp (classical ref.)", None
    def g(self, x): return 2 * np.asarray(x) / np.pi - 1
    def dg(self, x): return np.full_like(np.asarray(x, float), 2 / np.pi)
    def inv(self, y): return np.clip((y + 1) * np.pi / 2, 0, np.pi)


def maps():
    _, mu2 = C.g2_exact()
    out = [CosMap(), TrigMap("g2", [2 * mu2, -mu2 / 2], 2)]
    for n in (8, 32):
        out.append(TrigMap(f"g{n}", np.load(f"results/bk_{n}.npy"), n))
    out.append(RampMap())
    return out


def noisy(g, S, quant, size=None):
    """g: array of true pixel values. S = None means exact expectation values (infinite shots)."""
    g = np.asarray(g, float)
    if S is None:
        y = np.broadcast_to(g, size if size is not None else g.shape).copy()
    else:
        p = np.clip((1 + g) / 2, 0, 1)
        y = 2 * rng.binomial(S, np.broadcast_to(p, size if size is not None else g.shape)) / S - 1
    if quant:
        y = np.round((y + 1) / Q8) * Q8 - 1
    return y


SETTINGS = [(100, False), (1000, False), (10000, False), (100000, False),
            (100, True), (1000, True), (10000, True), (100000, True), (None, True)]
def tag(S, q): return f"S={'inf' if S is None else S}" + (", 8-bit" if q else "")


# ---------------------------------------------------------------- Part A
def part_a(M, reps=4000):
    xg = np.linspace(0, np.pi, 181)
    res = {}
    for m in M:
        F = m.dg(xg) ** 2 / np.maximum(1 - m.g(xg) ** 2, 1e-300)
        r = dict(fisher_min=float(F[(xg > 1e-9) & (xg < np.pi - 1e-9)].min()) if m.n != 1 else 1.0,
                 fisher_at_centre=float(m.dg(np.pi / 2) ** 2 / (1 - m.g(np.pi / 2) ** 2)), rmse={})
        for S, q in SETTINGS:
            Y = noisy(m.g(xg), S, q, size=(reps, len(xg)))
            err = np.sqrt(((m.inv(Y) - xg) ** 2).mean(0))
            r["rmse"][tag(S, q)] = dict(worst=float(err.max()), mean=float(err.mean()),
                                         argworst=float(xg[err.argmax()]), curve=err.tolist())
        res[m.name] = r
        print(f"A {m.name:22s} minF={r['fisher_min']:.3f}  " +
              "  ".join(f"{k}:{v['worst']:.4f}" for k, v in r["rmse"].items()), flush=True)
    return dict(x=xg.tolist(), maps=res)


# ---------------------------------------------------------------- Part B
def iu(d): return np.triu_indices(d)


def joint_decode(m, Ghat, d):
    I, J = iu(d)
    a0 = np.clip(m.inv(Ghat[I == J]) / 2, 0, np.pi / 2)
    def res(a): return m.g(a[I] + a[J]) - Ghat
    def jac(a):
        D = m.dg(a[I] + a[J]); Jm = np.zeros((len(I), d))
        Jm[np.arange(len(I)), I] += D; Jm[np.arange(len(I)), J] += D
        return Jm
    sol = least_squares(res, np.clip(a0, 1e-9, np.pi / 2 - 1e-9), jac=jac, bounds=(0, np.pi / 2), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return sol.x, a0


def crb(m, a, S, q):
    """Gaussian CRB with per-pixel variance (1-g^2)/S + Q8^2/12 (shot + quantisation)."""
    d = len(a); I, J = iu(d); x = a[I] + a[J]
    var = np.broadcast_to((0 if S is None else (1 - m.g(x) ** 2) / S) + (Q8 ** 2 / 12 if q else 0), x.shape)
    D = m.dg(x); Jm = np.zeros((len(I), d))
    Jm[np.arange(len(I)), I] += D; Jm[np.arange(len(I)), J] += D
    Fm = Jm.T @ (Jm / var[:, None])
    try:
        return np.sqrt(np.diag(np.linalg.inv(Fm)))
    except np.linalg.LinAlgError:
        return np.full(d, np.inf)


def draw_a(kind, d):
    if kind == "uniform":     return rng.uniform(0, np.pi / 2, d)
    if kind == "low cluster": return rng.uniform(0, 0.15, d)        # all features near the lower edge
    if kind == "two-sided":   return np.where(rng.random(d) < 0.5, rng.uniform(0, 0.15, d),
                                              rng.uniform(np.pi / 2 - 0.15, np.pi / 2, d))
    raise ValueError(kind)


def part_b(M, d=16, trials=60, reps=10):
    kinds = ["uniform", "low cluster", "two-sided"]
    settings = [(1000, False), (100000, False), (1000, True), (100000, True), (None, True)]
    res = {}
    for kind in kinds:
        A = [draw_a(kind, d) for _ in range(trials)]                 # same feature vectors for every map
        for m in M:
            for S, q in settings:
                se_j, se_p, crbs = [], [], []
                for a in A:
                    I, J = iu(d); gt = m.g(a[I] + a[J])
                    for _ in range(reps):
                        ah, a0 = joint_decode(m, noisy(gt, S, q), d)
                        se_j.append((ah - a) ** 2); se_p.append((a0 - a) ** 2)
                    crbs.append(crb(m, a, S, q))
                se_j, se_p, crbs = np.array(se_j), np.array(se_p), np.array(crbs)
                key = f"{kind} | {m.name} | {tag(S, q)}"
                res[key] = dict(kind=kind, map=m.name, setting=tag(S, q),
                                rmse_joint=float(np.sqrt(se_j.mean())), rmse_diag=float(np.sqrt(se_p.mean())),
                                worst_coord_joint=float(np.sqrt(se_j.mean(0).max())),
                                p95_joint=float(np.quantile(np.sqrt(se_j), 0.95)),
                                crb_rms=float(np.sqrt(np.mean(crbs ** 2))) if np.all(np.isfinite(crbs)) else None)
                r = res[key]
                print(f"B {kind:11s} {m.name:22s} {tag(S, q):16s} joint={r['rmse_joint']:.2e} "
                      f"diag-only={r['rmse_diag']:.2e} crb={r['crb_rms']}", flush=True)
    return res


if __name__ == "__main__":
    M = maps()
    t = time.time()
    if "--skip-a" not in sys.argv:
        A = part_a(M); json.dump(A, open(f"{OUT}/part_a.json", "w"))
    print(f"part A done ({time.time()-t:.0f}s)", flush=True)
    B = part_b(M); json.dump(B, open(f"{OUT}/part_b.json", "w"), indent=1)
    print(f"part B done ({time.time()-t:.0f}s)", flush=True)
