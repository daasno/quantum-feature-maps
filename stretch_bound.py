"""Upper bound mu_n <= 1/b_n via 'stretched-interval' dual measures.

b_n = sup{ b : Toeplitz matrix [s_b(j-k)]_{j,k<n} is PSD },
s_b(k) = int_{-b}^{b} cos(u) cos(k u) du   (moments of sigma_b = cos(u) 1_{|u|<=b} du).
"""
import mpmath as mp
mp.mp.dps = 80

def s(k, b):
    k = abs(k)
    t1 = b if k == 1 else mp.sin((k - 1) * b) / (k - 1)
    return t1 + mp.sin((k + 1) * b) / (k + 1)

def psd(n, b):
    T = mp.matrix(n, n)
    for j in range(n):
        for k in range(n):
            T[j, k] = s(j - k, b)
    try:
        mp.cholesky(T); return True
    except ValueError:
        return False

def b_n(n):
    lo, hi = mp.pi / 2, mp.pi / 2 + 3.0 / n
    assert psd(n, lo) and not psd(n, hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if psd(n, mid) else (lo, mid)
    return lo

if __name__ == "__main__":
    import sys; sys.path.insert(0, '.')
    from lp_mu import solve
    print(f"{'n':>3} {'tau_n=b_n-pi/2':>15} {'n*tau_n':>8} {'1/b_n':>9} {'mu_n(LP)':>9} {'n*(2/pi-1/b_n)':>15}")
    for n in [2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48]:
        b = b_n(n); tau = b - mp.pi / 2
        mu = solve(n)[2] if n <= 32 else float('nan')
        print(f"{n:>3} {float(tau):15.6f} {float(n*tau):8.4f} {float(1/b):9.6f} {mu:9.6f} {float(n*(2/mp.pi-1/b)):15.4f}")
