import numpy as np, sys
sys.path.insert(0, '.')
from scipy.optimize import linprog
from lp_mu import basis
def solve_dual(n, N_s=3000, N_b=6000):
    xs = np.linspace(0, np.pi, N_s); ys = np.linspace(0, 2*np.pi, N_b, endpoint=False)
    Gs, Ds = basis(xs, n); Gb, _ = basis(ys, n); nv = 2*n+1
    c = np.zeros(nv+1); c[-1] = -1
    A = np.vstack([np.hstack([-Ds, np.ones((N_s,1))]), np.hstack([Gb, np.zeros((N_b,1))]), np.hstack([-Gb, np.zeros((N_b,1))])])
    b = np.concatenate([np.zeros(N_s), np.ones(2*N_b)])
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(None,None)]*(nv+1), method='highs')
    y = -r.ineqlin.marginals
    lam, nup, num = y[:N_s], y[N_s:N_s+N_b], y[N_s+N_b:]
    return xs, lam, ys, nup-num, r.x[-1]
for n in [4, 8, 16]:
    xs, lam, ys, nu, m = solve_dual(n)
    print(f"n={n} mu={m:.6f} sum lam={lam.sum():.4f} |nu|={abs(nu).sum():.6f}")
    print("  lam atoms (u=x-pi/2):", [(round(x-np.pi/2,3), round(l,4)) for x,l in zip(xs,lam) if l>1e-7])
    print("  nu atoms  (u=y-pi/2):", [(round(((y-np.pi/2+np.pi)%(2*np.pi))-np.pi,3), round(v,4)) for y,v in zip(ys,nu) if abs(v)>1e-7])
