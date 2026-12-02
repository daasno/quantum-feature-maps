"""Optimal invertibility modulus for degree-n trig polynomials.

Problem P_n:  maximise  m
              s.t.      g'(x) >= m        for x in [0, pi]
                        |g(x)| <= 1       for all x   (g is an expectation value)
              g(x) = c0 + sum_k a_k cos(kx) + b_k sin(kx),  k = 1..n.

(By the g -> -g symmetry, "increasing" is WLOG; |g'| >= m > 0 on [0,pi] forces
injectivity, so the injectivity clause in mu is redundant.)

Discretising both constraint sets relaxes P_n, so the LP value is an UPPER bound.
Rescaling the LP solution by its true sup-norm and taking its true min slope
gives a feasible g, hence a LOWER bound. We report both.
"""
import numpy as np
from scipy.optimize import linprog

TWO_OVER_PI = 2 / np.pi


def basis(x, n):
    k = np.arange(1, n + 1)
    kx = np.outer(x, k)
    G = np.hstack([np.ones((len(x), 1)), np.cos(kx), np.sin(kx)])          # g
    D = np.hstack([np.zeros((len(x), 1)), -k * np.sin(kx), k * np.cos(kx)])  # g'
    return G, D


def solve(n, N_slope=4000, N_bound=8000):
    xs = np.linspace(0, np.pi, N_slope)
    ys = np.linspace(0, 2 * np.pi, N_bound, endpoint=False)
    Gs, Ds = basis(xs, n)
    Gb, _ = basis(ys, n)
    nv = 2 * n + 1
    # variables z = (coef[nv], m); minimise -m
    c = np.zeros(nv + 1); c[-1] = -1
    A = np.vstack([
        np.hstack([-Ds, np.ones((len(xs), 1))]),   # m - g'(x) <= 0
        np.hstack([Gb, np.zeros((len(ys), 1))]),   # g <= 1
        np.hstack([-Gb, np.zeros((len(ys), 1))]),  # -g <= 1
    ])
    b = np.concatenate([np.zeros(len(xs)), np.ones(2 * len(ys))])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (nv + 1), method="highs")
    assert res.status == 0, res.message
    coef, m_lp = res.x[:nv], res.x[-1]
    # certified-ish lower bound: dense re-evaluation
    xf = np.linspace(0, np.pi, 200001)
    yf = np.linspace(0, 2 * np.pi, 400001)
    m_true = (basis(xf, n)[1] @ coef).min()
    sup = np.abs(basis(yf, n)[0] @ coef).max()
    return coef, m_lp, max(m_true, 0) / sup


def describe(coef, n):
    c0, a, b = coef[0], coef[1:n + 1], coef[n + 1:]
    # rewrite in u = x - pi/2:  cos(k(u+pi/2)), sin(k(u+pi/2))
    return c0, a, b


if __name__ == "__main__":
    print(f"classical optimum 2/pi = {TWO_OVER_PI:.6f}")
    print(f"{'n':>3} {'LP upper':>10} {'lower':>10} {'ratio':>7} {'deficit':>10} {'n^2*def':>9} {'n*def':>8}")
    rows = []
    for n in list(range(1, 9)) + [10, 12, 16, 24, 32]:
        coef, up, lo = solve(n)
        d = TWO_OVER_PI - lo
        rows.append((n, up, lo, d))
        print(f"{n:>3} {up:10.6f} {lo:10.6f} {lo/TWO_OVER_PI:7.4f} {d:10.6f} {n*n*d:9.4f} {n*d:8.4f}")
        if n <= 4:
            print("     coef (c0 | a_k | b_k):", np.round(coef, 4))
    ns = np.array([r[0] for r in rows if r[0] >= 4]); ds = np.array([r[3] for r in rows if r[0] >= 4])
    p = np.polyfit(np.log(ns), np.log(ds), 1)[0]
    print(f"fitted deficit ~ n^{p:.3f}  (n >= 4)")
