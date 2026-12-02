"""Reviewer M2: downstream CNN with fair baselines and more seeds.
Same task, network and training as downstream.py (imported), with:
  * 5 seeds (0-4);
  * the rescaled degree-1 map h(x) = sin(c*(x - pi/2)), c* = 0.548 (same gate count as cos; best mu at n = 1);
  * standard GASF with per-series min-max to [0, 1] (band-independent, so run once, as band 'minmax');
  * noise: 8-bit storage of exact pixels, and hardware-like estimates (depolarising p = 1e-3 per gate,
    readout e0 = 0.01, e1 = 0.03, S = 1e5 shots, calibrated), replacing the near-chance S = 1e3 setting;
  * float pixels for the two new baselines.
"""
import json, time
import numpy as np
import downstream as D
import noise_study as N
import noise_hw as H

SEEDS = range(5)
HW = dict(S=100000, p=1e-3)


def all_maps():
    M = N.maps()
    return {"cos": M[0], "rescaled": H.RescaledCos(), "g2": M[1], "g8": M[2], "g32": M[3]}


def encode(xs, m, noise, rng):
    a = np.arccos(np.clip(xs, 0, 1))
    G = m.g(a[:, :, None] + a[:, None, :])
    if noise == "8-bit":
        G = np.round((G + 1) / N.Q8) * N.Q8 - 1
    elif noise == "hw":
        H.rng = rng
        G = H.measure(m, G, HW["S"], HW["p"], True)
    return G.astype(np.float32)


def job(args):
    band, seed, key, noise = args
    import torch; torch.set_num_threads(3)
    rng = np.random.default_rng(100 + seed)
    str_, ytr = D.make_series(D.NTR, rng); ste, yte = D.make_series(D.NTE, rng)
    if band == "minmax":
        mm = lambda s: (s - s.min(1, keepdims=True)) / (s.max(1, keepdims=True) - s.min(1, keepdims=True))
        xtr, xte = mm(str_), mm(ste)
    else:
        lo, hi = D.BANDS[band]
        xtr, xte = lo + (hi - lo) * (str_ + 1) / 2, lo + (hi - lo) * (ste + 1) / 2
    m = all_maps()[key]; nrng = np.random.default_rng(1000 + 17 * seed + list(all_maps()).index(key))
    acc = D.train_eval(encode(xtr, m, noise, nrng), ytr, encode(xte, m, noise, nrng), yte, D.CNN(), seed)
    return dict(band=band, map=key, noise=noise, seed=seed, acc=acc)


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(b, s, k, nz) for b in ("edge", "mid") for nz in ("8-bit", "hw") for k in all_maps() for s in SEEDS]
    jobs += [(b, s, "rescaled", "float") for b in ("edge", "mid") for s in SEEDS]
    jobs += [("minmax", s, "cos", nz) for nz in ("float", "8-bit", "hw") for s in SEEDS]
    res, t0 = [], time.time()
    with mp.get_context("spawn").Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); json.dump(res, open("results/noise/downstream_v2.json", "w"), indent=1)
            print(f"{r['band']:6s} seed{r['seed']} {r['map']:9s} {r['noise']:6s} acc={r['acc']:.4f} "
                  f"[{len(res)}/{len(jobs)}, {time.time()-t0:.0f}s]", flush=True)
