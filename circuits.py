"""Explicit single-qubit data re-uploading circuits for a target pixel map g in G_n.

Conventions (match the paper)
-----------------------------
  data gate      S(x) = exp(-i x Z / 2) = diag(e^{-ix/2}, e^{+ix/2})
  circuit        U(x) = W_n S(x) W_{n-1} S(x) ... W_1 S(x) W_0,   W_k in SU(2)
  output         g(x) = <0| U(x)^dagger Z U(x) |0>
  LP convention  g(x) = sum_k b_k sin(k u),  u = x - pi/2  (results/bk_n.npy stores b_1..b_n)

Construction (Claim 1 of the paper, made explicit)
--------------------------------------------------
  1. Fourier coefficients of g in x:  g(x) = sum_{k=-n..n} c_k e^{ikx}.
  2. Fejer-Riesz:  (1+g)/2 = |p(e^{ix})|^2,  (1-g)/2 = |q(e^{ix})|^2,  p, q ordinary polynomials of degree <= n.
  3. Laurent polynomials in w = e^{ix/2}:  P(x) = e^{-inx/2} p(e^{ix}),  Q(x) = e^{-inx/2} q(e^{ix}).
     These have degree <= n and parity n mod 2, and |P|^2 + |Q|^2 = 1.
  4. U(x) = [[P, -conj(Q)], [Q, conj(P)]] in SU(2) for every x, and U|0> = (P, Q), so <Z> = |P|^2 - |Q|^2 = g.
  5. Layer peeling: write U = sum_m C_m w^m. Pick W_L so that S(x)^dagger W_L^dagger U has degree L-1.
     This needs a^dagger C_L = 0 and b^dagger C_{-L} = 0 for the two rows a^dagger, b^dagger of W_L^dagger.
     Repeat down to degree 0; the constant matrix left over is W_0.

Validation (run_checks) is independent of the construction: the circuit is simulated gate by gate from the
2x2 matrices W_k alone, and its <Z> is compared with the target g on a fine grid.

Nothing here is run on import.  Usage:  .venv/bin/python circuits.py
"""
import numpy as np
import mpmath as mp

MP_DPS = 50          # working precision (digits) for root polishing and polynomial expansion
mp.mp.dps = MP_DPS
TOL_UNIT = 1e-6      # roots within this of |z| = 1 are paired and put on the circle (error O(TOL^2) if they were a reflection pair)
TOL_ZERO = 1e-13     # relative threshold for "this coefficient is zero"


# ---------------------------------------------------------------- targets
def g_from_bk(bk):
    """LP solution -> callable g(x). Uses g(x) = sum_k b_k sin(k (x - pi/2))."""
    bk = np.asarray(bk, float)
    k = np.arange(1, len(bk) + 1)
    return lambda x: np.sin(np.outer(np.atleast_1d(x) - np.pi / 2, k)) @ bk


def true_sup(gfun, n):
    """sup_R |g| on a grid of 200n+2000 points of [0, 2pi], then Newton-polished (g is 2pi-periodic)."""
    c = trig_coeffs(gfun, n)
    k = np.arange(-n, n + 1)
    ev = lambda xx, p: (np.exp(1j * np.outer(xx, k)) @ ((1j * k)**p * c)).real   # p-th derivative, exact
    x = np.linspace(0, 2 * np.pi, 200 * n + 2000)
    a = np.abs(ev(x, 0))
    i = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    xc = x[i]
    for _ in range(30):  # Newton on g'(x) = 0 with exact derivatives
        d1, d2 = ev(xc, 1), ev(xc, 2)
        xc = xc - np.where(np.abs(d2) > 1e-12, d1 / d2, 0.0)
    return max(a.max(), np.abs(ev(xc, 0)).max())


def g2_exact():
    """Theorem 2: g_2(x) = -2 mu_2 cos x + (mu_2/2) sin 2x."""
    mu2 = 2 * np.sqrt(2) / (3**0.25 * (3 + np.sqrt(3)))
    return (lambda x: -2 * mu2 * np.cos(x) + 0.5 * mu2 * np.sin(2 * x)), mu2


# ---------------------------------------------------------------- step 1: Fourier coefficients
def trig_coeffs(gfun, n):
    """c_k for k = -n..n (array index k+n), with g(x) = sum c_k e^{ikx}. Exact up to rounding for deg g <= n."""
    M = 8 * (n + 1)
    x = 2 * np.pi * np.arange(M) / M
    F = np.fft.fft(gfun(x)) / M
    c = np.array([F[k % M] for k in range(-n, n + 1)])
    # sanity: g must really have degree <= n
    rest = np.abs(np.delete(F, [k % M for k in range(-n, n + 1)])).max()
    assert rest < 1e-10 * max(1.0, np.abs(c).max()), f"target has degree > n (residual {rest:.2e})"
    return c


# ---------------------------------------------------------------- step 2: Fejer-Riesz
def _pair_unit_roots(r):
    """Roots on the unit circle come with even multiplicity but split numerically into ~ +-sqrt(eps) clusters.
    Pair them by nearest neighbour and return one representative per pair (mean, projected to |z| = 1)."""
    r = list(r)
    out = []
    while r:
        z = r.pop(0)
        j = int(np.argmin([abs(z - y) for y in r]))
        y = r.pop(j)
        m = (z + y) / 2
        out.append(m / abs(m))
    return np.array(out)


def _pair_unit_roots_mp(r):
    """Same as _pair_unit_roots, for mpmath numbers."""
    r = list(r)
    out = []
    while r:
        z = r.pop(0)
        j = min(range(len(r)), key=lambda i: abs(z - r[i]))
        y = r.pop(j)
        m = (z + y) / 2
        out.append(m / abs(m))
    return out


def fejer_riesz(t):
    """t: coefficients t_k, k = -n..n, of a real trig polynomial t(x) >= 0.
    Returns h_0..h_n (ascending powers of z) with |h(e^{ix})|^2 = t(x)."""
    n = (len(t) - 1) // 2
    scale = np.abs(t).max()
    # effective degree d (drop vanishing top coefficients)
    d = n
    while d > 0 and abs(t[n + d]) < TOL_ZERO * scale:
        d -= 1
    if d == 0:
        h = np.zeros(n + 1, complex)
        h[0] = np.sqrt(t[n].real)
        return h
    td = t[n - d:n + d + 1]                     # t_{-d..d}
    roots = np.roots(td[::-1])                  # roots of z^d t(z) = sum_k t_k z^{k+d}, 2d roots
    # polish every root by Newton's method in MP_DPS-digit arithmetic (np.roots is only ~1e-8 accurate)
    coef = [mp.mpc(complex(v)) for v in td[::-1]]
    pr = []
    for z0 in roots:
        z = mp.mpc(complex(z0))
        for _ in range(80):
            f, df = mp.polyval(coef, z, derivative=True)
            if df == 0 or abs(f) < mp.mpf(10)**(-MP_DPS + 5):
                break
            z -= f / df
        pr.append(z)
    mod = np.array([float(abs(z)) for z in pr])
    # genuine roots ON the circle (where g touches +-1) have even multiplicity: pair them.
    # every other root is one of a pair r, 1/conj(r): keep the one inside the disc.
    on = [z for z, m in zip(pr, mod) if abs(m - 1) <= TOL_UNIT]
    inside = [z for z, m in zip(pr, mod) if m < 1 - TOL_UNIT]
    assert len(on) % 2 == 0, "odd number of unit-circle roots: t is not >= 0 (or TOL_UNIT too small)"
    chosen = inside + _pair_unit_roots_mp(on)
    assert len(chosen) == d, f"root selection failed: got {len(chosen)} roots, need {d}"
    # leading coefficient: |c|^2 prod_j (-conj r_j) = t_d   (compare z^{2d} coefficients)
    prod = mp.mpc(1)
    for r in chosen:
        prod *= -mp.conj(r)
    cabs = float(mp.sqrt(abs(mp.mpc(complex(td[-1])) / prod)))
    # coefficients of h(z) = c prod (z - r_j): evaluate the product at N roots of unity, then FFT.
    # (Multiplying out the product directly is unstable: intermediate monic coefficients reach ~2^d and cancel.)
    N = 2 * (d + 1)
    zj = np.exp(2j * np.pi * np.arange(N) / N)
    rc = np.array([complex(r) for r in chosen])
    vals = cabs * np.prod(zj[:, None] - rc[None, :], axis=1)
    hd = np.fft.fft(vals) / N                   # h_k = (1/N) sum_j h(z_j) z_j^{-k}
    assert np.abs(hd[d + 1:]).max() < 1e-10 * np.abs(hd).max(), "FFT coefficient leak"
    h = np.zeros(n + 1, complex)
    h[:d + 1] = hd[:d + 1]
    return h


# ---------------------------------------------------------------- steps 3-4: SU(2)-valued Laurent polynomial
def laurent_U(c, n):
    """Return C of shape (2n+1, 2, 2): U(x) = sum_{m=-n..n} C[m+n] w^m, w = e^{ix/2}, with <Z> = g."""
    one = np.zeros(2 * n + 1, complex); one[n] = 1.0
    p = fejer_riesz((one + c) / 2)              # |p|^2 = (1+g)/2
    q = fejer_riesz((one - c) / 2)              # |q|^2 = (1-g)/2
    P = np.zeros(2 * n + 1, complex)            # P(x) = e^{-inx/2} p(e^{ix}) = sum_j p_j w^{2j-n}
    Q = np.zeros(2 * n + 1, complex)
    for j in range(n + 1):
        P[2 * j] = p[j]                         # index (2j - n) + n
        Q[2 * j] = q[j]
    Pc = np.conj(P[::-1])                       # conj(P(x)) as a Laurent polynomial in w
    Qc = np.conj(Q[::-1])
    C = np.zeros((2 * n + 1, 2, 2), complex)
    C[:, 0, 0], C[:, 0, 1] = P, -Qc
    C[:, 1, 0], C[:, 1, 1] = Q, Pc
    return C


# ---------------------------------------------------------------- step 5: layer peeling
def _unit_perp_of_range(M):
    """Unit vector a with a^dagger M = 0, for a 2x2 matrix M of rank <= 1."""
    U_, s, _ = np.linalg.svd(M)
    return U_[:, 1]                             # left singular vector of the zero singular value


def peel(C, n, tol=1e-9):
    """Return [W_0, W_1, ..., W_n] (each SU(2)) with U(x) = W_n S W_{n-1} S ... W_1 S W_0."""
    C = C.copy()
    Ws = []
    for L in range(n, 0, -1):
        Cp, Cm = C[n + L], C[n - L]
        if np.linalg.norm(Cp) > tol:
            a = _unit_perp_of_range(Cp)         # a^dagger C_L = 0
        elif np.linalg.norm(Cm) > tol:
            U_, _, _ = np.linalg.svd(Cm)
            a = U_[:, 0]                        # a spans range(C_{-L}); then b^dagger C_{-L} = 0
        else:
            a = np.array([1, 0], complex)       # degree already < L: any W works
        Wd = np.array([[np.conj(a[0]), np.conj(a[1])],
                       [-a[1], a[0]]])          # rows a^dagger, b^dagger with b = (-conj a1, conj a0); det = 1
        V = np.einsum('ij,mjk->mik', Wd, C)
        Cn = np.zeros_like(C)
        # S(x)^dagger = diag(w, w^{-1}): row 0 shifts power +1, row 1 shifts power -1
        Cn[1:, 0, :] = V[:-1, 0, :]
        Cn[:-1, 1, :] = V[1:, 1, :]
        assert np.abs(V[-1, 0, :]).max() < 1e-8 and np.abs(V[0, 1, :]).max() < 1e-8, "peeling overflow"
        leak = max(np.abs(Cn[n + L]).max(), np.abs(Cn[n - L]).max())
        assert leak < 1e-7, f"layer {L}: degree did not drop (leak {leak:.2e})"
        Cn[n + L] = 0; Cn[n - L] = 0
        C = Cn
        Ws.append(Wd.conj().T)                  # W_L
    rest = np.abs(np.delete(C, n, axis=0)).max()
    assert rest < 1e-7, f"non-constant remainder after peeling ({rest:.2e})"
    Ws.append(C[n])                             # W_0
    return Ws[::-1]


# ---------------------------------------------------------------- independent simulation
def S(x):
    return np.array([[np.exp(-0.5j * x), 0], [0, np.exp(0.5j * x)]])


def simulate(Ws, x):
    """<Z> of U(x)|0>, computed gate by gate from the 2x2 matrices only."""
    out = np.empty(len(x))
    for i, xi in enumerate(x):
        psi = Ws[0] @ np.array([1, 0], complex)
        for W in Ws[1:]:
            psi = W @ (S(xi) @ psi)
        out[i] = abs(psi[0])**2 - abs(psi[1])**2
    return out


def zyz_angles(W):
    """W = e^{i phase} R_Z(alpha) R_Y(beta) R_Z(gamma), with R_Y(b) = exp(-i b Y/2), R_Z(a) = exp(-i a Z/2)."""
    W = W / np.sqrt(np.linalg.det(W))           # force det = 1
    beta = 2 * np.arctan2(abs(W[1, 0]), abs(W[0, 0]))
    s = -np.angle(W[0, 0]) * 2                  # alpha + gamma
    d = np.angle(W[1, 0]) * 2                   # alpha - gamma
    return (s + d) / 2, beta, (s - d) / 2


# ---------------------------------------------------------------- end-to-end
def build_circuit(gfun, n):
    c = trig_coeffs(gfun, n)
    C = laurent_U(c, n)
    return peel(C, n)


def report(name, gfun, n, mu_expected=None):
    Ws = build_circuit(gfun, n)
    x = np.linspace(0, 2 * np.pi, 4001)
    gs = simulate(Ws, x)
    err = np.abs(gs - gfun(x)).max()
    unit_err = max(np.abs(W.conj().T @ W - np.eye(2)).max() for W in Ws)
    # mu of the SIMULATED output: Fourier coefficients of the simulated <Z>, then the exact derivative
    cs = trig_coeffs(lambda t: simulate(Ws, t), n)
    xd = np.linspace(0, np.pi, 20001)                         # data range only
    ks = np.arange(-n, n + 1)
    dg = (np.exp(1j * np.outer(xd, ks)) @ (1j * ks * cs)).real
    mu_sim = 0.0 if (dg.max() > 0 and dg.min() < 0) else np.abs(dg).min()
    line = f"{name:>14s}  n={n:3d}  max|<Z>-g|={err:.2e}  unitarity={unit_err:.1e}  mu(sim)={mu_sim:.6f}"
    if mu_expected is not None:
        line += f"  (expected {mu_expected:.6f})"
    print(line, flush=True)
    return Ws, err


def run_checks():
    rng = np.random.default_rng(0)
    print("A. round trip: random circuit -> g -> rebuilt circuit -> g")
    for n in (1, 3, 8):
        rand = [np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0] for _ in range(n + 1)]
        rand = [W / np.sqrt(np.linalg.det(W)) for W in rand]
        g_rand = lambda x, R=rand: simulate(R, np.atleast_1d(x))
        report("random", g_rand, n)
    print("B. edge case with double unit-circle roots: g = cos x (GAF), n = 1")
    report("cos", np.cos, 1, mu_expected=0.0)
    print("C. paper targets")
    g2, mu2 = g2_exact()
    Ws2, _ = report("g_2 (exact)", g2, 2, mu_expected=mu2)
    import os
    import lp_cutting
    bk3, _, lo3 = lp_cutting.solve(3)
    g3 = g_from_bk(bk3); s3 = true_sup(g3, 3)
    Ws3, _ = report("g_3 (LP)", lambda x: g3(x) / s3, 3, mu_expected=lo3)
    for n in (8, 16, 32):
        f = f"results/bk_{n}.npy"
        if os.path.exists(f):
            gn = g_from_bk(np.load(f)); sn = true_sup(gn, n)
            report(f"g_{n} (LP)", lambda x, gn=gn, sn=sn: gn(x) / sn, n)
    print("\nGate angles (ZYZ, radians):")
    for name, Ws in (("g_2", Ws2), ("g_3", Ws3)):
        for k, W in enumerate(Ws):
            a, b, c = zyz_angles(W)
            print(f"  {name} W_{k}: alpha={a:+.6f} beta={b:+.6f} gamma={c:+.6f}")


if __name__ == "__main__":
    run_checks()
