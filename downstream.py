"""Downstream test (reviewer W1/W3): does encoder-level collapse (mu = 0) hurt a CNN trained on Gram images?

Task: binary classification of length-32 series: smooth random curve (class 0) vs the same kind of curve plus a
small localised bump (class 1). Series live in a fixed band of [0,1] (known sensor range, no per-series min-max):
  edge band [0.00, 0.10]  (bottom of the range; GAF angles a = arccos(x) in [1.47, pi/2], sums near pi where
                           cos is flat. Note: at the TOP of the range arccos' infinite slope cancels the flatness
                           of cos, so standard GASF collapses only at the bottom.)
  mid  band [0.45, 0.55]  (control; sums near 2.1 where cos has slope ~0.85)
Encoding (standard GASF preprocessing): a = arccos(x) in [0, pi/2], image G_ij = g(a_i + a_j), g in {cos, g2, g8, g32}.
Pixel noise: exact float | exact pixels stored as 8-bit | shots S = 1000 (binomial, float).
Model: identical small CNN for every map, per-pixel standardisation from the training set, 3 seeds.
Ceiling: 1-D CNN on the raw float series.
"""
import json, sys, time
import numpy as np
import torch, torch.nn as nn
import noise_study as N

torch.set_num_threads(12)
L, NTR, NTE, EPOCHS = 32, 4000, 2000, 25
BANDS = {"edge": (0.00, 0.10), "mid": (0.45, 0.55)}
NOISES = ["float", "8-bit", "S=1000"]
BUMP = 0.30            # bump height in units of the band half-width (series s in [-1, 1] before scaling)


def make_series(n, rng):
    t = np.linspace(0, 1, L)
    s = np.zeros((n, L))
    for k in range(1, 4):
        s += rng.normal(size=(n, 1)) / k * np.sin(2 * np.pi * k * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    y = rng.integers(0, 2, n)
    c = rng.uniform(0.15, 0.85, n)
    s += (y * BUMP)[:, None] * np.exp(-0.5 * ((t[None] - c[:, None]) / 0.03) ** 2) * np.sign(rng.normal(size=(n, 1)))
    s = s / np.abs(s).max(1, keepdims=True)                         # max-abs scaling to [-1, 1] (no clipping)
    return s, y


def encode(xs, m, noise, rng):
    a = np.arccos(xs)                                             # [0, pi/2]
    G = m.g(a[:, :, None] + a[:, None, :])
    if noise == "8-bit":
        G = np.round((G + 1) / N.Q8) * N.Q8 - 1
    elif noise.startswith("S="):
        S = int(noise[2:]); G = 2 * rng.binomial(S, np.clip((1 + G) / 2, 0, 1)) / S - 1
    return G.astype(np.float32)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                               nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))
    def forward(self, x): return self.f(x)


class CNN1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                               nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                               nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(64, 2))
    def forward(self, x): return self.f(x)


def train_eval(Xtr, ytr, Xte, yte, net, seed):
    """Adam + one-cycle LR; 15% of the training set held out to pick the best epoch; returns test accuracy."""
    torch.manual_seed(seed)
    nv = int(0.15 * len(Xtr)); Xva, yva, Xtr, ytr = Xtr[:nv], ytr[:nv], Xtr[nv:], ytr[nv:]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8      # per-pixel standardisation
    T = lambda X: torch.tensor((X - mu) / sd).unsqueeze(1)
    Xtr, Xva, Xte = T(Xtr), T(Xva), T(Xte)
    ytr, yva, yte = torch.tensor(ytr), torch.tensor(yva), torch.tensor(yte)
    steps = EPOCHS * ((len(Xtr) + 127) // 128)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss(); best, state = -1, None
    acc = lambda X, y: float((net(X).argmax(1) == y).float().mean())
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i + 128]; opt.zero_grad(); lossf(net(Xtr[b]), ytr[b]).backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            v = acc(Xva, yva)
        if v > best: best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return acc(Xte, yte)


def job(args):
    band, seed, mi, noise = args
    torch.set_num_threads(3)
    lo, hi = BANDS[band]; rng = np.random.default_rng(100 + seed)
    str_, ytr = make_series(NTR, rng); ste, yte = make_series(NTE, rng)
    xtr, xte = lo + (hi - lo) * (str_ + 1) / 2, lo + (hi - lo) * (ste + 1) / 2
    if mi is None:
        return dict(band=band, map="raw series", noise="float", seed=seed,
                    acc=train_eval(xtr.astype(np.float32), ytr, xte.astype(np.float32), yte, CNN1d(), seed))
    m = N.maps()[mi]; nrng = np.random.default_rng(1000 + 17 * seed + mi)
    return dict(band=band, map=m.name, noise=noise, seed=seed,
                acc=train_eval(encode(xtr, m, noise, nrng), ytr, encode(xte, m, noise, nrng), yte, CNN(), seed))


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(b, s, None, "float") for b in BANDS for s in range(3)]
    jobs += [(b, s, mi, nz) for b in BANDS for s in range(3) for mi in range(4) for nz in NOISES]
    res = []; t0 = time.time()
    with mp.get_context("spawn").Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); json.dump(res, open("results/noise/downstream.json", "w"), indent=1)
            print(f"{r['band']:4s} seed{r['seed']} {r['map']:15s} {r['noise']:6s} acc={r['acc']:.3f} "
                  f"[{len(res)}/{len(jobs)}, {time.time()-t0:.0f}s]", flush=True)
