"""Reviewer M1 + N2: hardware-like noise (depolarising + readout error) and the rescaled degree-1 baseline.

Noise model for an n-repetition circuit (2n+1 gates: n data gates, n+1 trainable gates):
  * single-qubit depolarising channel of strength p after every gate; it commutes with unitaries and shrinks the
    Bloch vector by (1-p), so <Z> -> eta g with eta = (1-p)^(2n+1);
  * asymmetric readout error e0 = P(read 1 | 0) = 0.01, e1 = P(read 0 | 1) = 0.03, so the measured
    <Z>_m = (1-e0-e1) eta g + (e1-e0) =: alpha g + beta;
  * S binomial shots on <Z>_m; the decoder knows (alpha, beta) (calibrated readout and depolarising strength)
    and inverts y -> (y - beta)/alpha before applying g^{-1}.
Fisher information per shot: F(x) = alpha^2 g'(x)^2 / (1 - (alpha g(x) + beta)^2).
Maps: cos (GAF), rescaled degree-1 h(x) = sin(c*(x - pi/2)) with c* = 0.548 (same gate count as cos),
g2, g8, g32 (and, for the depth trade-off, every mu-optimal g_n we have).
"""
import json, sys, time
import numpy as np
import noise_study as N

OUT = "results/noise"
E0, E1 = 0.01, 0.03
CSTAR = 0.5480   # argmax_c c cos(c pi/2); mu = 0.357205 (Table 5)
rng = np.random.default_rng(7)


class RescaledCos:
    """g(x) = sin(c (x - pi/2)): one data gate e^{-i c x Z/2}; mu = c cos(c pi / 2)."""
    n = 1
    def __init__(self, c=CSTAR):
        self.c = c; self.name = f"rescaled cos (c={c:.3f})"
    def g(self, x): return np.sin(self.c * (np.asarray(x) - np.pi / 2))
    def dg(self, x): return self.c * np.cos(self.c * (np.asarray(x) - np.pi / 2))
    def inv(self, y):
        s = np.sin(self.c * np.pi / 2)
        return np.pi / 2 + np.arcsin(np.clip(y, -s, s)) / self.c


def maps():
    M = N.maps()[:4]                     # cos, g2, g8, g32 (drop the non-realisable ramp)
    return [M[0], RescaledCos()] + M[1:]


def ab(m, p, ro):
    eta = (1 - p) ** (2 * m.n + 1)
    return ((1 - E0 - E1) * eta, E1 - E0) if ro else (eta, 0.0)


def fisher(m, x, p, ro):
    a, b = ab(m, p, ro)
    return a**2 * m.dg(x) ** 2 / np.maximum(1 - (a * m.g(x) + b) ** 2, 1e-300)


def measure(m, gt, S, p, ro, quant=False, size=None):
    """Noisy, calibrated estimate of g from S shots (S=None: exact expectation)."""
    a, b = ab(m, p, ro)
    ym = a * np.asarray(gt) + b
    if S is not None:
        ym = 2 * rng.binomial(S, np.broadcast_to(np.clip((1 + ym) / 2, 0, 1), size if size else np.shape(ym))) / S - 1
    if quant:
        ym = np.round((ym + 1) / N.Q8) * N.Q8 - 1
    return (ym - b) / a


P_LIST = [0.0, 1e-4, 1e-3, 1e-2]
S_LIST = [1000, 10000, 100000]


def part_fisher(M):
    """Worst-case Fisher information over [0, pi] (open interval; endpoints included when |alpha g + beta| < 1)."""
    x = np.linspace(0, np.pi, 20001)
    out = {}
    for m in M:
        for p in P_LIST:
            for ro in (False, True):
                if p == 0 and ro: pass
                F = fisher(m, x, p, ro)
                inner = (np.abs(ab(m, p, ro)[0] * m.g(x) + ab(m, p, ro)[1]) < 1 - 1e-12)
                out[f"{m.name}|p={p}|ro={ro}"] = dict(map=m.name, p=p, ro=ro, Fmin=float(F[inner].min()),
                                                     alpha=ab(m, p, ro)[0])
        print("F", m.name, {p: round(out[f'{m.name}|p={p}|ro=True']['Fmin'], 4) for p in P_LIST}, flush=True)
    return out


def part_depth():
    """Depth trade-off: worst-case Fisher info of the mu-optimal g_n vs n, under depolarising p + readout."""
    import glob, re, circuits as C
    ns = sorted(int(re.findall(r"bk_(\d+)\.npy", f)[0]) for f in glob.glob("results/bk_*.npy") if "partial" not in f)
    ns = [n for n in ns if n != 192]
    x = np.linspace(0, np.pi, 40001)
    res = {}
    _, mu2 = C.g2_exact()
    cands = [("cos", None), ("rescaled", None), (2, [2 * mu2, -mu2 / 2])] + [(n, np.load(f"results/bk_{n}.npy")) for n in ns]
    for key, bk in cands:
        m = N.CosMap() if key == "cos" else RescaledCos() if key == "rescaled" else N.TrigMap(f"g{key}", bk, key)
        res[str(key)] = {str(p): float(fisher(m, x, p, True)[1:-1].min()) for p in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]}
        res[str(key)]["mu"] = float(np.abs(m.dg(x)).min())
        print("D", key, res[str(key)], flush=True)
    return res


def part_a(M, reps=3000):
    xg = np.linspace(0, np.pi, 181)
    res = {}
    for m in M:
        for p in P_LIST:
            for S in S_LIST:
                Y = measure(m, m.g(xg), S, p, p > 0, size=(reps, len(xg)))
                err = np.sqrt(((m.inv(Y) - xg) ** 2).mean(0))
                res[f"{m.name}|p={p}|S={S}"] = dict(map=m.name, p=p, S=S, worst=float(err.max()),
                                                     mean=float(err.mean()), curve=err.tolist())
        print("A", m.name, {f"p={p},S={S}": round(res[f'{m.name}|p={p}|S={S}']['worst'], 4)
                            for p in P_LIST for S in S_LIST}, flush=True)
    return dict(x=xg.tolist(), res=res)


def part_b(M, d=16, trials=60, reps=10):
    """Joint decoding (as in noise_study.part_b) with the rescaled baseline and hardware-like settings."""
    settings = [("S=1e3", 1000, 0.0, False), ("8-bit", None, 0.0, True),
                ("hw p=1e-3, S=1e4", 10000, 1e-3, False), ("hw p=1e-2, S=1e4", 10000, 1e-2, False)]
    res = {}
    for kind in ["uniform", "low cluster", "two-sided"]:
        N.rng = np.random.default_rng(11)
        A = [N.draw_a(kind, d) for _ in range(trials)]
        for m in M:
            for lab, S, p, q in settings:
                se = []
                for a in A:
                    I, J = N.iu(d); gt = m.g(a[I] + a[J])
                    for _ in range(reps):
                        ah, _ = N.joint_decode(m, measure(m, gt, S, p, p > 0, quant=q), d)
                        se.append((ah - a) ** 2)
                se = np.array(se)
                res[f"{kind}|{m.name}|{lab}"] = dict(kind=kind, map=m.name, setting=lab, rmse=float(np.sqrt(se.mean())))
                print(f"B {kind:11s} {m.name:22s} {lab:18s} rmse={np.sqrt(se.mean()):.2e}", flush=True)
    return res


if __name__ == "__main__":
    M = maps(); t = time.time()
    out = dict(fisher=part_fisher(M), depth=part_depth())
    json.dump(out, open(f"{OUT}/hw.json", "w"))
    out["a"] = part_a(M); json.dump(out, open(f"{OUT}/hw.json", "w"))
    print(f"A done {time.time()-t:.0f}s", flush=True)
    out["b"] = part_b(M); json.dump(out, open(f"{OUT}/hw.json", "w"))
    print(f"B done {time.time()-t:.0f}s", flush=True)
