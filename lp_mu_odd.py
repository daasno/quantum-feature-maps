"""Symmetry-reduced LP for mu_n (large n).  u = x - pi/2, WLOG g odd: g(u) = sum_k b_k sin(k u).
maximise m  s.t.  g'(u) = sum k b_k cos(k u) >= m on [0, pi/2],  |g(u)| <= 1 on [0, pi].
Upper bound = discretised LP value; lower bound = (true min slope)/(true sup) of the LP solution."""
import sys
import numpy as np
from scipy.optimize import linprog


def solve_odd(n, dens=40):
    k = np.arange(1, n + 1)
    xs = np.linspace(0, np.pi / 2, dens * n + 1)
    ys = np.linspace(0, np.pi, 2 * dens * n + 1)
    D = k * np.cos(np.outer(xs, k))
    G = np.sin(np.outer(ys, k))
    c = np.zeros(n + 1); c[-1] = -1
    A = np.vstack([np.hstack([-D, np.ones((len(xs), 1))]),
                   np.hstack([G, np.zeros((len(ys), 1))]),
                   np.hstack([-G, np.zeros((len(ys), 1))])])
    b = np.concatenate([np.zeros(len(xs)), np.ones(2 * len(ys))])
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 1), method="highs")
    assert r.status == 0, r.message
    bk = r.x[:n]
    xf = np.linspace(0, np.pi / 2, 400 * n + 1); yf = np.linspace(0, np.pi, 800 * n + 1)
    mt = min(((k * np.cos(np.outer(xf[i:i+20000], k))) @ bk).min() for i in range(0, len(xf), 20000))
    sup = max(np.abs(np.sin(np.outer(yf[i:i+20000], k)) @ bk).max() for i in range(0, len(yf), 20000))
    return bk, r.x[-1], mt / sup


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [8, 16, 32, 64, 96, 128, 192, 256]
    for n in ns:
        bk, up, lo = solve_odd(n)
        print(f"{n:4d} up={up:.7f} lo={lo:.7f} n*delta={n*(2/np.pi-lo):.4f}", flush=True)
