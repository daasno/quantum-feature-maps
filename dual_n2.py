"""Exact optimum for n=2 via an LP-dual certificate (u = x - pi/2 coordinates).
Claim: for EVERY real trig poly g of degree <= 2,
   l0*g'(0) + lp*(g'(pi/2)+g'(-pi/2)) = nu*(g(u*) - g(-u*)),  l0 + 2 lp = 1, l0,lp >= 0,
so g' >= m on [-pi/2,pi/2] and |g|<=1 imply m <= 2*nu =: mu_2."""
import numpy as np
c = (1 - np.sqrt(3)) / 2; s = np.sqrt(1 - c**2); us = np.arccos(c)
nu = 1 / (2 * s * (2 - c)); l0 = 1 / (2 - c); lp = (1 - l0) / 2
mu2 = 2 * np.sqrt(2) / (3**0.25 * (3 + np.sqrt(3)))
print("u* =", us, " l0 =", l0, " lp =", lp, " 2nu =", 2 * nu, " closed form =", mu2)
rng = np.random.default_rng(0); worst = 0
for _ in range(1000):
    a, b = rng.normal(size=3), rng.normal(size=3)
    g = lambda u: a[0] + a[1]*np.cos(u) + a[2]*np.cos(2*u) + b[1]*np.sin(u) + b[2]*np.sin(2*u)
    dg = lambda u: -a[1]*np.sin(u) - 2*a[2]*np.sin(2*u) + b[1]*np.cos(u) + 2*b[2]*np.cos(2*u)
    worst = max(worst, abs(l0*dg(0) + lp*(dg(np.pi/2) + dg(-np.pi/2)) - nu*(g(us) - g(-us))))
print("max identity violation over 1000 random degree-2 g:", worst)
# primal: g = 2m sin u - (m/2) sin 2u attains it
m = mu2; u = np.linspace(-np.pi, np.pi, 2000001)
g = 2*m*np.sin(u) - m/2*np.sin(2*u); dg = 2*m*np.cos(u) - m*np.cos(2*u)
print("primal: sup|g| =", abs(g).max(), " min g' on [-pi/2,pi/2] =", dg[abs(u) <= np.pi/2].min())
