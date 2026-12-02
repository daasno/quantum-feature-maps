# Invertibility modulus of Gram encodings — working notes (2026-11-30)

## 0. Literature check: Schuld, Sweke, Meyer, PRA 103, 032430 (arXiv:2008.08605v2)
Checked against the arXiv HTML of v2.
- Eqs. (3)–(4): f(x) = <0|U†MU|0>, U = W^(L+1) S(x) W^(L) … S(x) W^(1), S(x) = e^{-ixH}.
- Eq. (10): Omega = {Lambda_k − Lambda_j}, where the Lambda are sums of eigenvalues of H. Eq. (25): with r Pauli encodings
  e^{-i(x/2)σ}, Omega = {−r..r}. Serial repetition gives the same spectrum ("Omega_seq = Omega_par").
  So g is a real trig polynomial of degree ≤ n with period 2π, and c_{−ω} = conj(c_ω) as stated after Eq. (12).
- **The paper proves the spectrum, not that every coefficient vector is reachable.** Sec. II.3 says the coefficients
  "are not arbitrary". It only counts degrees of freedom as a *necessary* condition. Its only universality
  result is asymptotic and assumes arbitrary global unitaries (Sec. III).
- So we need a separate lemma, **Lemma R** (not from this paper): for one qubit, n serial encodings e^{-ixZ/2},
  arbitrary SU(2) blocks and M = Z, the reachable set is exactly {real trig poly g of degree ≤ n with sup_R |g| ≤ 1}.
  Proof sketch: (1+g)/2 ≥ 0 and (1−g)/2 ≥ 0. Fejér–Riesz gives P, Q of degree n in e^{ix/2} with matching parity
  such that |P|² = (1+g)/2 and |Q|² = 1−|P|². Then U = [[P, −Q*],[Q, P*]] gives <Z> = 2|P|²−1 = g. QSP layer-stripping
  (Haah 2019 style) factorises U into n encoding gates. This is believed to be in the QSP / single-qubit QNN
  literature (e.g. Pérez-Salinas et al. 2021; Yu et al. 2022), but **the citation is not yet checked**. Item (3) will
  verify it constructively.
- Consequence: the constraint is |g| ≤ 1 on **all of R**, not just on [0, π].

## 1. Proposition (degree 1)
Let g(x) = c + a cos x + b sin x. Then min_{[0,π]} |g'| = 0, so mu(g) = 0.

*Proof.* If a = b = 0, g is constant and not injective. Otherwise g'(x) = −R sin(x − φ) with R > 0. Its zeros are
φ + πZ, so they are π apart, and every closed interval of length π contains one. g' is continuous, so
ess inf_{[0,π]} |g'| = min |g'| = 0. ∎

Remarks:
- (i) The injectivity clause in mu is redundant for C¹ g: min|g'| > 0 on an interval forces g' to keep one sign.
  So mu(g) = min_{[0,π]} |g'|.
- (ii) **This is a boundary effect.** If the data are scaled so that the sums a_i+a_j fill [0, L] with L < π, then
  g = sin(x − L/2) gives mu = cos(L/2) > 0. Equivalently, the encoding e^{-ixZ/4} with one repetition gives
  mu = 1/(2√2) ≈ 0.354 on [0, π] (56% of 2/π). Sec. IV.2 of the paper makes the same point about rescaling.

## 2. Optimisation P_n
maximise m subject to g'(x) ≥ m on [0,π], |g(x)| ≤ 1 on [0,2π], with deg g ≤ n. The variables are
(c0, a_k, b_k, m), so this is a semi-infinite LP.
- WLOG g is odd about π/2. Replacing g(u) by (g(u)−g(−u))/2 with u = x − π/2 keeps both constraints.
- Code: `lp_mu.py`. Discretising the constraints gives an upper bound. Renormalising the solution by its true sup
  and taking its true min slope gives a feasible lower bound. The two bounds agree to about 1e-6 for n ≤ 12.

| n | mu_n | mu_n/(2/π) | n·(2/π − mu_n) |
|---|------|-----------|----------------|
| 2 | 0.454167 | 0.713 | 0.365 |
| 3 | 0.517081 | 0.812 | 0.359 |
| 4 | 0.518545 | 0.815 | 0.472 |
| 5 | 0.551520 | 0.866 | 0.426 |
| 6 | 0.574961 | 0.903 | 0.370 |
| 7 | 0.575449 | 0.904 | 0.428 |
| 8 | 0.585509 | 0.920 | 0.409 |
| 16 | 0.612987 | 0.963 | 0.378 |
| 32 | 0.625407 | 0.982 | 0.359 |

**Theorem (n = 2, proved).** mu_2 = 2√2 / (3^{1/4}(3+√3)) ≈ 0.4541667. The optimiser is
g_2(u) = 2m sin u − (m/2) sin 2u, i.e. g_2(x) = −2m cos x + (m/2) sin 2x.
*Certificate:* let c* = (1−√3)/2, u* = arccos c*, s* = sin u*, ν = 1/(2s*(2−c*)), λ0 = 1/(2−c*), λ± = (1−λ0)/2 ≥ 0.
Then λ0 g'(0) + λ±(g'(π/2)+g'(−π/2)) = ν(g(u*) − g(−u*)) for every g of degree ≤ 2. Checking this on a basis is
enough, and `dual_n2.py` does that. Hence m ≤ 2ν = mu_2.

Observations (not proved):
- The deficit 2/π − mu_n looks like Θ(1/n), with n·deficit ≈ 0.36–0.47. It does **not** look like 1/n².
- Gains nearly stall at n = 4, 7, 10 (n ≡ 1 mod 3). The pattern drifts later (stalls at 15, 18).
- Easy lower bound: the Bernstein–Szegő inequality g'² + n²g² ≤ n² at the endpoints gives deficit ≥ ~4/(π³n²).
  That is a factor of n away from the numerics.

## 3. The rate: what is proved, what is not (2026-11-30)
Notation: δ_n = 2/π − μ_n, u = x − π/2, I = [−π/2, π/2].

**Theorem A (proved; lower bound δ_n ≳ 1/n²).** δ_n ≥ μ_n²/(π n²) ≥ 0.0656/n² for n ≥ 2.
*Proof.* Bernstein–Szegő (sharp Bernstein inequality for real trig polynomials with ‖g‖∞ ≤ 1): g'² + n²g² ≤ n².
At u = ±π/2 we have g' ≥ m, so |g(±π/2)| ≤ √(1 − m²/n²) ≤ 1 − m²/(2n²). Then
mπ ≤ ∫_I g' = g(π/2) − g(−π/2) ≤ 2 − m²/n². Use μ_n ≥ μ_2 (the degrees are nested). ∎

**Theorem B (proved; upper bound δ_n = O(n^{−1+ε})).** For each r ≥ 2, δ_n ≤ C_r n^{−(2r−1)/(2r)}.
Taking r = 2 gives O(n^{−3/4}).
*Construction.* Let f be the odd, 2π-periodic trapezoid. It has slope 1/b on [−b, b], where b = π/2 + τ, is flat at
±1, and falls linearly on [π−w, π+w]. Let J be the generalized Jackson kernel ∝ (sin(Nt/2)/sin(t/2))^{2r}, of degree
r(N−1) ≤ n, with J ≥ 0 and mass 1. Its tail mass beyond τ is T(τ) ≤ C(Nτ)^{1−2r}. Set g = f∗J.
- |g| ≤ 1, because |f| ≤ 1 and J ≥ 0.
- On I: g' = f'∗J ≥ (1/b)(1 − T(τ)) − (1/w)T(π/2 − w).
- Hence δ ≤ (4/π²)τ + (2/π)T(τ) + O(N^{1−2r}). Take τ = A/N with A = N^{1/(2r)}. ∎

`construct_upper.py` checks r = 2 numerically. It gives n·δ = 1.5, 2.1, 2.6, 3.1, 3.5, 3.9, 4.4 for
n = 8, …, 512. These are feasible but not optimal; the LP gives n·δ ≈ 0.36–0.47.

**Conjecture (rate).** δ_n = Θ(1/n). Numerically n·δ_n is between 0.36 and 0.47 for n ≤ 32 and shows no drift.

**Why local proofs give only 1/n²** (checked numerically):
- Bernstein–Szegő at the two corners gives Theorem A.
- A "stretched interval" dual (`stretch_bound.py`) also gives only 1/n². It asks for a positive measure on I with the
  same moments up to degree n as the uniform measure on [−b, b]. Via the Lukács representation of polynomials ≥ 0 on
  an arc (citation to check: Dumitrescu, *Positive trigonometric polynomials*), this holds iff an n×n Toeplitz matrix
  of cos(u)·1_{|u|≤b} is PSD. Result: μ_n ≤ 1/b_n, but b_n − π/2 ~ 1/n².
- The true LP dual (`lp_dual_structure.py`) has the same main structure: slope weights spread over I, and two bound
  atoms at ±(π/2 + ~1.1/n). It **also** has small weights at the points of the return arc where the optimal g touches
  ±1 repeatedly. So a 1/n proof has to couple each corner to the return region; a corner-only argument can't work.

**Scaling-limit formulation (conjectural).** Blow up at the corner: Φ(s) = n(1 − g(π/2 + s/n)). The limit problem is:
κ = inf lim_{s→−∞} (Φ(s) − |s|) over real entire Φ of exponential type ≤ 1 with Φ ≥ 0 on ℝ and Φ' ≤ −1 on (−∞, 0].
Conjecture: n·δ_n → (4/π²)κ. The n = 32 LP suggests κ ≈ 0.89.
Each feasible Φ has a positive value (Φ ≥ 0 and Φ'(0) ≤ −1 force Φ(0) > 0). The missing step is uniformity, i.e.
compactness: on the return side (s > 0) only Φ ≥ 0 is known. This is the precise gap in a proof of δ_n ≳ 1/n.
This kind of limit problem is close to Beurling–Selberg one-sided extremal problems (Carneiro–Vaaler-type methods).

## 4. Literature check and large-n experiments (2026-11-30)
### Literature
- **Lemma R is now established.** Yu, Yao, Li, Wang, NeurIPS 2022 (arXiv:2205.07848), Lemma 3 ("WZW" ansatz;
  numbering differs between versions, so check the PDF before citing). For U = R_Z(φ)W(θ0,ϕ0)∏_{j=1}^{L} R_Z(x)W(θj,ϕj)
  with W = R_Y R_Z and R_Z(x) = e^{-ixZ/2}, the parameters exist **iff** U = [[P, −Q],[Q*, P*]] with
  P, Q ∈ ℂ[e^{±ix/2}], deg ≤ L, parity L mod 2, and |P|²+|Q|² = 1. They also state (citing Haah 2019 among others)
  that the only constraint on P is |P| ≤ 1. Combining with Fejér–Riesz — (1+g)/2 = |h(e^{ix})|² with deg h ≤ n, and
  P = e^{−inx/2}h, which has the right degree and parity — gives <Z> = 2|P|²−1 = g **exactly**. This last combination
  is my derivation; the paper itself states only approximate "for every f" theorems. Their proof peels layers by
  induction, which is the constructive route for item (3).
- **No source found for the extremal problem itself.** The closest areas are: Beurling–Selberg one-sided
  approximation of truncated functions (Littmann, truncated powers x_+^n; Carneiro–Littmann arXiv:1309.1527,
  Carneiro–Gonçalves arXiv:1412.1050), which use L¹ objectives; monotone trigonometric approximation (Leviatan–Sidon,
  Mediterr. J. Math. 2014; Shadrin 1983); Videnskii's Bernstein inequality on arcs; and Chirre–Dimitrov–Quesada-Herrera–Sousa
  arXiv:2304.05337, a "monotone one-delta" problem that is a different problem. Erdős 1939 ("An extremum-problem
  concerning trigonometric polynomials") was only available as a scanned PDF and was **not checked**.

### Accurate μ_n for large n (`lp_cutting.py`, upper and lower bounds within about 1e-7)
| n | 8 | 16 | 20 | 24 | 28 | 32 | 40 | 48 | 56 | 64 | 72 | 80 | 96 | 112 | 128 | 160 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n·δ_n | .4089 | .3780 | .3809 | .3597 | .3548 | .3580 | .3470 | .3376 | .3379 | .3323 | .3248 | .3223 | .3194 | .3116 | .3084 | .3020 | .2881 |

(n = 192 hit the iteration cap: its bracket is n·δ ∈ [0.296, 0.317], so it is excluded.)

- **n·δ_n keeps decreasing** (by about 0.025 per doubling), with a period-3 wobble of about ±0.005. The section-3
  conjecture "δ_n = Θ(1/n) with n·δ → (4/π²)κ ≈ 0.36" is **contradicted on this range**.
- Fits, using `fit_rate.py` on n ≥ 16:
  - n·δ = 0.503 n^{−0.101}: rms 0.0034.
  - 1/(1.80 + 0.296 ln n): rms 0.0035.
  - a + b/ln n (Θ(1/n)): rms 0.0045.
  - a + b/√n (Θ(1/n)): rms 0.0044.

  Fitted on n ≤ 128, the Θ(1/n) forms predicted 0.309 at n = 160 and the o(1/n) forms predicted 0.302–0.304.
  The observed value is **0.3020**. This was the first out-of-sample point, and it **favours o(1/n)**. A second test: fitted on n ≤ 160, the predictions
  at n = 256 were 0.2876 (power law), 0.2907 (1/(n log n)), and 0.2993 / 0.2997 (the two Θ(1/n) forms). The observed
  value is **0.2881**, about 3× the fit rms away from both Θ(1/n) forms. Both tests point to
  δ_n ≈ 1/(n log n) or n^{−1.1}. The data cannot tell these two apart, and could not until n ≈ 10⁴.
- **Revised conjecture:** δ_n = o(1/n), most likely δ_n ≍ 1/(n log n). Proven bounds stay at
  1/n² ≲ δ_n ≲ n^{−1+ε}.

### Shape of the extremizer (results/bk_n.npy)
- n(1 − g(π/2)) = 0.385, 0.376, 0.368, 0.324 for n = 16…128. The corner gap is also below 1/n and falling.
- Within distance ≈ 10/n past the corner, g drops to about −1 (min g′ ≈ −0.95n, close to the Bernstein limit). It then
  oscillates at full amplitude ±1 across the return arc.
- **Mechanism test** (`lp_noswing.py`): adding the constraint g ≥ 0 on the return arc leaves n·δ_n still decreasing
  (0.422 → 0.343 for n = 8…96). The swing accounts for only about 0.025, so it is **not** what drives the o(1/n)
  behaviour. The cause is still open.
- Consequence for section 3: the scaling-limit constant κ is probably 0, i.e. the infimum is not attained at scale 1/n.
  The real question is how the corner can sharpen when the polynomial is allowed amplitude O(1) beyond it.
