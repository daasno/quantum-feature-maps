"""Reviewer W4/W5: explicit O(1/n) upper bound on delta_n = 2/pi - mu_n.

Construction (proof in the paper, Theorem 'O(1/n) upper bound'):
  J  = normalised Jackson kernel  c (sin(Nt/2)/sin(t/2))^4, degree D = 2(N-1) <= n, even, J >= 0, mass 1.
  Lam(x) = int_x^pi J  (one-sided tail),  M = int_0^pi Lam = int_0^pi t J(t) dt.
  f  : 2pi-periodic, f(-B) = -1, f' = s0 + e on [-B,B], f = 1 on [B, pi-w], linear fall of half-width w at pi.
       e(s) = kappa s0 (Lam(B-s) + Lam(B+s)),  kappa = 4,  B = pi/2 + tau,  Lam(tau) <= 1/4.
       s0 is fixed by f(B) = 1.
  g = f * J is a real trig polynomial of degree <= n with |g| <= 1, and on I = [-pi/2, pi/2]
       g' >= s0 - (2/w) Lam(pi/2 - w).
Here we build g numerically, check |g| <= 1 and min_I g', and compare with the analytic bound.
"""
import json, sys
import numpy as np

P = 2 ** 18                                   # grid on the circle
t = (np.arange(P) - P // 2) * (2 * np.pi / P)  # [-pi, pi)
dt = 2 * np.pi / P


def jackson(N):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sin(N * t / 2) / np.sin(t / 2)
    r[P // 2] = N
    J = r ** 4
    return J / (J.sum() * dt)


def build(n, w=0.5, kappa=4.0, tau=None):
    N = n // 2 + 1; D = 2 * (N - 1); assert D <= n
    J = jackson(N)
    pos = t >= 0
    tp, Jp = t[pos], J[pos]
    Lam_grid = np.cumsum(Jp[::-1])[::-1] * dt           # Lam(tp) = int_tp^pi J
    Lam = lambda x: np.interp(np.clip(x, 0, np.pi), tp, Lam_grid, right=0.0) * (x < np.pi)
    M = float((tp * Jp).sum() * dt)
    if tau is None:                                      # smallest tau with Lam(tau) <= 1/4
        tau = float(tp[np.argmax(Lam_grid <= 0.25)])
    B = np.pi / 2 + tau
    assert B + w < np.pi
    # f' on the circle
    inrise = np.abs(t) <= B
    shape = 1 + kappa * (Lam(B - t) + Lam(B + t))
    raw = np.where(inrise, shape, 0.0)
    s0 = 2 / (raw.sum() * dt)                            # f(B) - f(-B) = 2
    fp = s0 * raw
    fall = np.abs(np.abs(t) - np.pi) <= w
    fp = fp - np.where(fall, 1 / w, 0.0)
    # g' = f' * J  (circular convolution, exact in Fourier for the trig-poly kernel)
    Fk = np.fft.fft(np.fft.ifftshift(fp)); Jk = np.fft.fft(np.fft.ifftshift(J)) * dt
    gp = np.fft.fftshift(np.real(np.fft.ifft(Fk * Jk)))
    f = np.cumsum(fp) * dt; f = f - f[np.argmin(np.abs(t + B))] - 1   # f(-B) = -1
    Fk2 = np.fft.fft(np.fft.ifftshift(f)); g = np.fft.fftshift(np.real(np.fft.ifft(Fk2 * Jk)))
    I = np.abs(t) <= np.pi / 2
    mu_num = float(gp[I].min()); supg = float(np.abs(g).max())
    bound_mu = s0 - (2 / w) * float(Lam(np.array(np.pi / 2 - w)))
    return dict(n=n, N=N, tau=tau, M=M, s0=float(s0), Lam_tau=float(Lam(np.array(tau))),
                min_gprime=mu_num, sup_g=supg, mu_lower_analytic=float(bound_mu),
                ndelta_construction=n * (2 / np.pi - mu_num / max(supg, 1.0)),
                ndelta_analytic=n * (2 / np.pi - bound_mu),
                ndelta_simple=n * ((4 / np.pi ** 2) * (tau + kappa * M) + (2 / w) * float(Lam(np.array(np.pi / 2 - w)))))


if __name__ == "__main__":
    out = []
    for n in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        r = build(n); out.append(r)
        print(f"n={n:5d} N={r['N']:5d} N*tau={r['N']*r['tau']:.3f} N*M={r['N']*r['M']:.3f} "
              f"sup|g|={r['sup_g']:.6f} min g'={r['min_gprime']:.6f} analytic mu>={r['mu_lower_analytic']:.6f} "
              f"n*delta: constr={r['ndelta_construction']:.3f} analytic={r['ndelta_analytic']:.3f} simple={r['ndelta_simple']:.3f}",
              flush=True)
    json.dump(out, open("results/compensated_jackson.json", "w"), indent=1)
