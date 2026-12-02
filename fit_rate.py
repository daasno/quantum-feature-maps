"""Fit candidate asymptotic forms to n*delta_n (cutting-plane LP values, midpoint of [lo,up] bracket)."""
import numpy as np, re, glob
from scipy.optimize import curve_fit
d = {}
for f in glob.glob('results/cut*.txt'):
    for line in open(f):
        m = re.match(r'\s*(\d+) lo=\S+ up=\S+ n\*delta in \[(\S+), (\S+)\]', line)
        if m and float(m[3]) - float(m[2]) < 1e-3: d[int(m[1])] = (float(m[2]) + float(m[3])) / 2  # skip unconverged runs
d.update({8: .408884, 16: .378045, 32: .358021, 64: .332312, 128: .308397})
n = np.array(sorted(d)); y = np.array([d[k] for k in n]); ln = np.log(n)
models = {
  "A: n*delta = a + b/ln n        (Theta(1/n), slow corr.)": (lambda n, a, b: a + b/np.log(n), [0.2, 0.5]),
  "B: n*delta = 1/(a + b ln n)    (Theta(1/(n log n)))":     (lambda n, a, b: 1/(a + b*np.log(n)), [2, 0.3]),
  "C: n*delta = c n^-p            (n^-(1+p))":               (lambda n, c, p: c*n**-p, [0.5, 0.1]),
  "D: n*delta = a + b n^-1/2      (Theta(1/n))":             (lambda n, a, b: a + b/np.sqrt(n), [0.2, 0.5]),
}
mask = n >= 16
print("data:", dict(zip(n.tolist(), np.round(y, 5).tolist())))
for name, (f, p0) in models.items():
    p, _ = curve_fit(f, n[mask], y[mask], p0=p0, maxfev=20000)
    res = y[mask] - f(n[mask], *p)
    print(f"{name}: params={np.round(p,4)}  rms={np.sqrt(np.mean(res**2)):.5f}  pred n=256:{f(256,*p):.4f} n=10^4:{f(1e4,*p):.4f} n=10^6:{f(1e6,*p):.4f}")
