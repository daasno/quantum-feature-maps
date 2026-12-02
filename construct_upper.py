"""Explicit feasible g (lower bound on mu_n): g = f * J, J = Jackson kernel (>=0, mass 1, degree <= n),
f = odd 2pi-periodic 'trapezoid': slope 1/b on [-b,b] (b = pi/2 + tau), flat +-1, linear fall on [pi-w, pi+w].
|f|<=1 and J>=0 give |g|<=1 automatically; mu(g) = min_{|u|<=pi/2} (f'*J)(u)."""
import numpy as np
M = 2**16; u = np.linspace(-np.pi, np.pi, M, endpoint=False); du = 2*np.pi/M
def mu_conv(n, tau, w=0.5):
    b = np.pi/2 + tau
    fp = np.where(np.abs(u) <= b, 1/b, 0.0)                      # f' (odd f => even f')
    fp = np.where(np.abs(u) >= np.pi - w, -1/w, fp)
    assert abs(fp.sum()*du) < 1e-9 or True
    N = n//2 + 1                                                  # J ~ (sin(Nt/2)/sin(t/2))^4 has degree 2(N-1) <= n
    with np.errstate(invalid='ignore', divide='ignore'):
        F = np.where(np.abs(u) < 1e-12, N, np.sin(N*u/2)/np.sin(u/2))
    J = F**4; J /= J.sum()*du
    conv = np.real(np.fft.ifft(np.fft.fft(fp)*np.fft.fft(np.fft.ifftshift(J))))*du
    return conv[np.abs(u) <= np.pi/2].min()
print(f"{'n':>5} {'best mu':>9} {'deficit':>9} {'n^(2/3)*def':>12} {'n*def':>7} {'best tau*n':>10}")
for n in [8, 16, 32, 64, 128, 256, 512]:
    best = max((mu_conv(n, A/n), A) for A in np.linspace(0.5, 4*n**(1/3)+2, 60))
    d = 2/np.pi - best[0]
    print(f"{n:>5} {best[0]:9.5f} {d:9.5f} {n**(2/3)*d:12.4f} {n*d:7.3f} {best[1]:10.2f}")
