"""Mechanism test: same LP as lp_mu_odd but forbid the full-amplitude return swing: g >= 0 on [pi/2, pi] (u-coords).
If n*delta then converges to a positive constant, the slow decay of n*delta_n in the true problem
comes from the swing on the return arc."""
import numpy as np, sys
from scipy.optimize import linprog
def solve(n, noswing, dens=40):
    k = np.arange(1, n+1)
    xs = np.linspace(0, np.pi/2, dens*n+1); ys = np.linspace(0, np.pi, 2*dens*n+1)
    D = k*np.cos(np.outer(xs, k)); G = np.sin(np.outer(ys, k))
    rows = [np.hstack([-D, np.ones((len(xs),1))]), np.hstack([G, np.zeros((len(ys),1))]), np.hstack([-G, np.zeros((len(ys),1))])]
    rhs = [np.zeros(len(xs)), np.ones(len(ys)), np.ones(len(ys))]
    if noswing:
        yr = ys[ys >= np.pi/2]; rows.append(np.hstack([-np.sin(np.outer(yr, k)), np.zeros((len(yr),1))])); rhs.append(np.zeros(len(yr)))
    c = np.zeros(n+1); c[-1] = -1
    r = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), bounds=[(None,None)]*(n+1), method='highs')
    return r.x[-1]
for n in [int(a) for a in sys.argv[1:]]:
    a, b = solve(n, False), solve(n, True)
    print(f"{n:4d}  free: n*delta={n*(2/np.pi-a):.4f}   no-swing: n*delta={n*(2/np.pi-b):.4f}", flush=True)
