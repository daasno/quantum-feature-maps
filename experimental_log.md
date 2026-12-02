
## 16. Downstream CNN on Gram images (reviewer W1/W3) — 2026-12-01
Script `downstream.py`, results `results/noise/downstream.json`, log `downstream_run.txt` (78 trainings, ~95 min, 4 procs x 3 threads).
Task: length-32 series, bump vs no bump; GASF preprocessing a = arccos(x~), G = g(a_i + a_j); same small CNN for all maps; 3 seeds.
Accuracy (mean ± std):
| band | pixels | cos | g2 | g8 | g32 |
|---|---|---|---|---|---|
| edge [0,0.1] | 8-bit | 0.635±0.005 | 0.883±0.008 | 0.925±0.008 | 0.919±0.005 |
| edge | S=1e3 | 0.518 | 0.519 | 0.579 | 0.591 |
| mid [0.45,0.55] | 8-bit | 0.960±0.000 | 0.907 | 0.920 | 0.929 |
| mid | S=1e3 | 0.553 | 0.501 | 0.522 | 0.527 |
Float pixels: all ≥ 0.998; raw-series 1-D CNN 0.998.
Reading: GASF collapses at the bottom of the range (arccos cancels cos flatness at the top); mu-optimal maps recover +29 points there and lose 3–5 points mid-range. Shots S=1e3 near chance for all maps (task too hard).

## 17. Hardware-like noise + rescaled degree-1 baseline (reviewer round 3, M1/N2) — 2026-12-02
Script `noise_hw.py`, results `results/noise/hw.json`, log `results/noise/hw_run.txt` (~10 min).
Model: depolarising p after each of 2n+1 gates (eta=(1-p)^(2n+1)), readout e0=0.01, e1=0.03 -> <Z>_m = alpha g + beta,
alpha = 0.96 eta, beta = 0.02; calibrated decoding. Rescaled degree-1 map sin(c*(x-pi/2)), c*=0.548 (mu=0.357).
- Proposition (proved): alpha^2 mu^2 <= min F <= alpha^2 mu^2/(1-(alpha+|beta|)^2). cos: min F = 0 under any contraction.
- min F (p=1e-3, readout): cos 0, resc 0.233, g2 0.188, g8 0.305, g32 0.317.  p=1e-2: g8 0.225 best, g32 0.098.
- Depth trade-off (min F of mu-optimal g_n): best n = 48 (p=1e-4), 28-32 (3e-4), 16-20 (1e-3), 8 (>=3e-3). n* ~ 0.5/sqrt(p).
- Per-pixel worst RMSE (p=1e-3,S=1e3): cos 0.095 (ideal 0.044) vs g32 0.057; S=1e5: cos 0.031 vs g32 0.0057. cos error ~ S^-1/4 at ends.
- Joint decoding d=16 (new consistent draws): spread -> cos best under all noises incl. hw; low cluster hw p=1e-3: g8 2.1x better than cos;
  8-bit low cluster g8 5.1x; p=1e-2: g32 worst everywhere. Rescaled map weak in joint decoding (slope <= 0.548).
Also: `lp_cutting_ckpt.py` (checkpointed, retries HiGHS methods) used for n=384/512 after the first runs crashed with HiGHS status 15.

## 18. Downstream CNN v2 (reviewer M2), 2026-12-02
downstream_v2.py, 5 seeds, results/noise/downstream_v2.json. hw = S=1e5, p=1e-3, readout (0.01,0.03), calibrated.
- edge 8-bit: cos 0.631±0.020, resc 0.853, g2 0.887, g8 0.921, g32 0.918
- edge hw: cos 0.679±0.029, resc 0.841, g2 0.940, g8 0.965, g32 0.953
- mid 8-bit: cos 0.962±0.006 (old "±0.000" was rounding), resc 0.908, g2 0.914, g8 0.923, g32 0.933
- mid hw: cos 0.953, resc 0.869, g2 0.885, g8 0.890, g32 0.889
- rescaled float: 0.999 both bands
- per-series min-max GASF (cos): float 0.992, 8-bit 0.993, hw 0.990 -> fixed-range scaling is what causes the edge failure; reported honestly in paper.

## 19. Pre-registered held-out n=384 (W4), 2026-12-02
lp_cutting_ckpt.py 384: gap 2.26e-7 at it17, 2.78e-7 at it18 (plateau); stopped manually, bk_384.npy = it18 iterate (dense recheck n*delta=0.27770).
n*delta_384 in [0.277598, 0.277704]. Predictions A 0.2908, B 0.2803, C 0.2762, D 0.2918 -> Theta(1/n) forms miss by 0.013-0.014 (~9x wobble), o(1/n) forms bracket it.
n=512 run 1 crashed at it4 (all three HiGHS methods status 15); added presolve-off fallbacks, resumed from ckpt (results/cut_512.txt; old log cut_512_run1.txt).

## 20. Pre-registered held-out n=512 (W4), 2026-12-02
Resumed run (presolve-off fallbacks) reached gap 1.58e-7 at it13: n*delta_512 in [0.270691, 0.270772]; then at it15 all five LP methods failed (status 15) and the run ended. it13 coefficients were overwritten by it14 (no bk_512.npy saved); the bracket is from the log.
Predictions A 0.2869, B 0.2737, C 0.2683, D 0.2885 -> A/D miss by 0.016-0.018, B/C bracket it. 1/(n delta) increments 256->384->512: 0.224, 0.222 per doubling. Paper updated (tab:heldout, tab:mu, fig_rate, abstract n<=512).
