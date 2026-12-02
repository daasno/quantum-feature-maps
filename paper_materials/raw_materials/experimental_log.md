# Experimental log — invertibility modulus of re-uploading Gram encodings

IMPORTANT FOR WRITERS: every statement below is labelled PROVED, DERIVED, NUMERICAL or CONJECTURE. Do not upgrade the
label. In particular, the asymptotic rate is NOT proved and the earlier Θ(1/n) guess is contradicted by the data. All
experiments are classical simulations (Python 3.12, NumPy 2.5, SciPy 1.18 HiGHS LP solver, mpmath). There is no quantum
hardware and no advantage claim.

## 1. Setting and notation
- Pixel map g(x) with x = a_i + a_j ∈ [0, π]. Invertibility modulus μ(g) = min_{[0,π]} |g'| for C¹ g. (The injectivity
  clause is redundant, because min|g'| > 0 forces g' to keep one sign.)
- Classical optimum: μ ≤ 2/π ≈ 0.636620 for any g with |g| ≤ 1, attained by g(x) = −1 + 2x/π.
- μ_n = sup μ(g) over real trig polynomials of degree ≤ n with sup_ℝ |g| ≤ 1. Deficit δ_n = 2/π − μ_n.
- Centred variable u = x − π/2, so the data interval is I = [−π/2, π/2]. WLOG g is odd in u, g(u) = Σ_k b_k sin(ku):
  replacing g(u) by (g(u) − g(−u))/2 preserves both constraints.

## 2. Realisable class (DERIVED from the literature)
- Schuld, Sweke, Meyer, PRA 103, 032430 (2021). Eq. (25) and the serial-equals-parallel remark: n Pauli encodings
  e^{−ixσ/2} give frequency spectrum {−n, …, n}, and c_{−ω} = conj(c_ω). The paper does NOT claim every coefficient vector
  is reachable (Sec. II.3: the coefficients "are not arbitrary").
- Yu, Yao, Li, Wang, NeurIPS 2022 (arXiv:2205.07848), Lemma 3 ("WZW" ansatz with R_Z(x) = e^{−ixZ/2} and trainable
  R_Y R_Z blocks; lemma numbering differs between versions). Parameters exist iff U = [[P, −Q],[Q*, P*]] with
  P, Q ∈ ℂ[e^{±ix/2}], deg ≤ L, parity L mod 2, and |P|² + |Q|² = 1. They also state that the only constraint on P is |P| ≤ 1.
- Combination (our derivation): (1+g)/2 ≥ 0 has degree n. Fejér–Riesz gives (1+g)/2 = |h(e^{ix})|² with deg h ≤ n.
  P = e^{−inx/2} h has the required degree and parity, and ⟨Z⟩ = |P|² − |Q|² = 2|P|² − 1 = g EXACTLY. So the realisable
  class is exactly {deg ≤ n, sup_ℝ |g| ≤ 1}. Layer peeling (Yu et al.'s inductive proof) gives the circuit. The bound
  |g| ≤ 1 must hold on all of ℝ, not just on [0, π].

## 3. Proposition: degree 1 (PROVED)
g = c + a cos x + b sin x. If a = b = 0, g is constant. Otherwise g' = −R sin(x − φ) with R > 0, whose zeros are π apart,
so every closed interval of length π contains one. Hence μ_1 = 0.
Remark (PROVED): this is a boundary effect. If the sums fill [0, L] with L < π, then g = sin(x − L/2) gives μ = cos(L/2) > 0.
Likewise one gate e^{−ixZ/4} gives μ = 1/(2√2) ≈ 0.354 on [0, π] (56% of 2/π).

## 4. Theorem: exact optimum for n = 2 (PROVED)
μ_2 = 2√2 / (3^{1/4}(3 + √3)) ≈ 0.4541667 (71.3% of 2/π). Optimiser: g_2(x) = −2μ_2 cos x + (μ_2/2) sin 2x
(in u: 2μ_2 sin u − (μ_2/2) sin 2u). Its slope is minimal at x = 0, π/2, π; |g_2| touches 1 at u = ±u*, where
cos u* = (1−√3)/2 and u* ≈ 1.94553.
Dual certificate: s* = sin u*, ν = 1/(2s*(2 − c*)), λ_0 = 1/(2 − c*) ≈ 0.42265, λ_± = (1 − λ_0)/2 ≈ 0.28868 ≥ 0. Then
λ_0 g'(0) + λ_±(g'(π/2) + g'(−π/2)) = ν(g(u*) − g(−u*)) for every g of degree ≤ 2 (checked on a basis; random-test
violation 6.7e-16). So any feasible g satisfies m ≤ 2ν = μ_2. The primal check gives sup|g_2| = 1.000000 and
min slope = 0.4541667.

## 5. LP results, small n (NUMERICAL; discretised LP, upper/lower bounds agree to about 1e-6)
| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| μ_n | 0 | 0.454167 | 0.517081 | 0.518545 | 0.551520 | 0.574961 | 0.575449 | 0.585509 |
| μ_n/(2/π) | 0 | 0.713 | 0.812 | 0.815 | 0.866 | 0.903 | 0.904 | 0.920 |
Period-3 effect (NUMERICAL): the gain from n−1 to n nearly stalls at n = 4, 7, 10 (gains 0.0015, 0.0005, 0.00001), i.e.
n ≡ 1 mod 3. The pattern drifts for larger n (stalls at 15 and 18 instead).

## 6. High-precision LP, large n (NUMERICAL; cutting-plane solver lp_cutting.py)
Method: symmetry-reduced LP in b_1..b_n. At each iteration, solve on the active point set, locate the true minima of g'
on [0, π/2] and the extrema of g on [0, π] by fine grid plus Newton polishing, add them, and repeat until
upper − lower < 1e-9. "Upper" is the LP value on the finite point set, a valid upper bound. "Lower" is
(true min slope)/(true sup) of the LP solution, which is feasible.
| n | μ_n (lower) | μ_n (upper) | n·δ_n | runtime |
|---|---|---|---|---|
| 8 | 0.5855093073 | 0.5855094105 | 0.408884 | 0 s |
| 16 | 0.6129919385 | 0.6129920449 | 0.378045 | 1 s |
| 20 | 0.6175744719 | 0.6175745844 | 0.380905 | 7 s |
| 24 | 0.6216331578 | 0.6216333003 | 0.359677 | 11 s |
| 28 | 0.6239494605 | 0.6239496049 | 0.354767 | 17 s |
| 32 | 0.6254315624 | 0.6254316836 | 0.358021 | 3 s |
| 40 | 0.6279453815 | 0.6279455250 | 0.346973 | 28 s |
| 48 | 0.6295869581 | 0.6295870808 | 0.337572 | 38 s |
| 56 | 0.6305862576 | 0.6305863684 | 0.337874 | 67 s |
| 64 | 0.6314273255 | 0.6314274750 | 0.332312 | 22 s |
| 72 | 0.6321087745 | 0.6321089044 | 0.324787 | 195 s |
| 80 | 0.6325909474 | 0.6325911026 | 0.322300 | 180 s |
| 96 | 0.6332926509 | 0.6332927545 | 0.319399 | 226 s |
| 112 | 0.6338374962 | 0.6338376350 | 0.311607 | 281 s |
| 128 | 0.6342103390 | 0.6342105008 | 0.308397 | 390 s |
| 160 | 0.6347319434 | 0.6347321031 | 0.302040 | 1111 s |
| 256 | 0.6354942519 | 0.6354944137 | 0.288112 | 4161 s |
(n = 192 stopped at the iteration cap, with bracket n·δ ∈ [0.2964, 0.3167]; it is excluded.)
At n = 256, μ_n/(2/π) = 0.99824.

## 7. Asymptotic fits and held-out tests (NUMERICAL)
Four forms were fitted by least squares to n·δ_n on 16 ≤ n ≤ 128:
- (A) a + b/ln n [Θ(1/n)]
- (B) 1/(a + b ln n) [Θ(1/(n log n))]
- (C) c n^{−p} [n^{−1−p}]
- (D) a + b/√n [Θ(1/n)]

All have rms ≈ 0.0035–0.0045, limited by the period-3 wobble of about ±0.005.

Held-out test 1 (fit on n ≤ 128, predict n = 160):
- A: 0.3095
- B: 0.3036
- C: 0.3016
- D: 0.3093
- Observed: 0.3020

Held-out test 2 (fit on n ≤ 160, predict n = 256):
- A: 0.2993
- B: 0.2907
- C: 0.2876
- D: 0.2997
- Observed: 0.2881

Both Θ(1/n) forms miss by about 0.011, roughly 3× rms. Fitted on all converged data, C gives p = 0.1006 and B gives
a = 1.79, b = 0.299. B and C cannot be distinguished below n ≈ 10⁴.
CONJECTURE: δ_n = o(1/n), most plausibly δ_n ≍ 1/(n log n). This replaces an earlier Θ(1/n) conjecture, now contradicted.

## 8. Rigorous bounds on the rate (PROVED)
- Lower bound: δ_n ≥ μ_n²/(πn²) ≥ 0.0656/n² for n ≥ 2. Proof: by the Bernstein–Szegő inequality g'² + n²g² ≤ n²‖g‖²,
  slope ≥ m at u = ±π/2 forces |g(±π/2)| ≤ √(1 − m²/n²). So mπ ≤ ∫_I g' = g(π/2) − g(−π/2) ≤ 2 − m²/n². Also μ_n ≥ μ_2
  because the degree classes are nested.
- Upper bound: for each r ≥ 2, δ_n ≤ C_r n^{−(2r−1)/(2r)}.
  Construction: f is the odd 2π-periodic trapezoid, with slope 1/b on [−b, b] (b = π/2 + τ), flat at ±1, and a linear fall
  on [π − w, π + w]. J is the generalised Jackson kernel ∝ (sin(Nt/2)/sin(t/2))^{2r}, nonnegative with mass 1, degree
  r(N−1) ≤ n, and tail mass T(τ) ≤ C(Nτ)^{1−2r}. Set g = f ∗ J. Then |g| ≤ 1, and
  g' ≥ (1/b)(1 − T(τ)) − (1/w)T(π/2 − w) on I. Choosing τ = A/N with A = N^{1/(2r)} gives the bound.
  Numerically (r = 2, w = 0.5, τ optimised), deficit = 0.18931, 0.12928, 0.08139, 0.04836, 0.02753, 0.01539, 0.00864 for
  n = 8, 16, …, 512. This is feasible but far from optimal.
- Summary: 1/n² ≲ δ_n ≲ n^{−1+ε}.

## 9. Why corner-local proofs fail (NUMERICAL + PROVED reduction)
- Stretched-interval dual. Find a positive measure on I with the same moments up to degree n as the uniform measure on
  [−b, b]. Via the Lukács representation of polynomials ≥ 0 on an arc (citation to be checked), this is equivalent to the
  n×n Toeplitz matrix of cos(u)·1_{|u|≤b} being PSD. That gives μ_n ≤ 1/b_n. Computed with 80-digit arithmetic:
  b_n − π/2 = 0.568, 0.311, 0.200, 0.140, 0.104, 0.0639, 0.0314, 0.0187, 0.0088, 0.0051, 0.0023 for
  n = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48. This scales like 1/n², so the dual only gives a 1/n² rate.
- Structure of the true LP dual (n = 4, 8, 16). Slope weights λ are spread almost uniformly over I (atoms spaced about
  5/n). The bound weights ν are two dominant atoms at u ≈ ±(π/2 + 1.1/n), plus small weights (about 1e-4) at the points
  of the return arc where the optimal g touches ±1. A proof of any rate better than 1/n² must therefore couple the
  corners to the return region.

## 10. Structure of the extremizers (NUMERICAL)
- Corner value: n(1 − g_n(π/2)) = 0.385, 0.376, 0.368, 0.324 for n = 16, 32, 64, 128, also falling.
- Past the corner, g_n drops from about 1 to about −1 within distance ≈ 9/n (min g' ≈ −0.95n, near the Bernstein limit),
  then oscillates at full amplitude ±1 across the return arc.
- Mechanism test: adding the constraint g ≥ 0 on the return arc (no negative swing) gives
  n·δ = 0.4217, 0.4038, 0.3811, 0.3709, 0.3608, 0.3430 for n = 8, 16, 32, 48, 64, 96. Without it:
  0.4088, 0.3779, 0.3579, 0.3374, 0.3323, 0.3192. The swing explains only about 0.025, and n·δ still decreases without
  it, so the swing is NOT the cause of the o(1/n) behaviour. The cause is open.

## 11. Open problems (to state explicitly in the paper)
1. Determine the rate of δ_n. Is it 1/(n log n)? Prove any lower bound better than 1/n².
2. Find closed forms or dual certificates for n = 3…8, and explain the period-3 effect.
3. Give explicit circuits (Fejér–Riesz plus layer peeling) for g_2 and g_3, and verify them in simulation (not yet done).
4. Operational consequence: shot cost relative to classical is (2/π / μ_n)², about 1 + πδ_n for large n. Compare against
   rescaled encodings at equal gate count.
5. Use the Gram structure: joint recovery of all a_i from the d² pixels may be better conditioned than per-pixel inversion.

## 12. Figures provided (all generated from the numbers above by make_figures.py)
- fig_rate_ndelta.png: n·δ_n against n with the fitted forms and the held-out points.
- fig_bounds.png: log-log plot of δ_n with the proven upper and lower bounds.
- fig_extremizers.png: g_2, g_32 and the corner zoom for n = 32, 64, 128.

## 13. Attribution note (literature check, verified from the 1939 text)
- The inequality |g'(x)| ≤ n·sqrt(‖g‖² − g(x)²) used in Section 8 (lower bound) is due to J. G. van der Corput and
  G. Schaake (1935); it sharpens S. Bernstein's inequality and is often called the Bernstein–Szegő inequality. Erdős,
  "An extremum-problem concerning trigonometric polynomials" (Acta Sci. Math. Szeged, 1939), gives a short
  zero-counting proof (if S(x1) = cos(n x2) then |S'(x1)| ≤ |n sin(n x2)|, otherwise S − cos(n·+a) has > 2n zeros).
- Erdős 1939 itself solves a DIFFERENT problem (maximal arc length of |S| ≤ 1 trig polynomials, extremal cos(nx+a));
  it does not address our derivative-lower-bound problem. Its comparison/zero-counting technique is a candidate tool
  for improving the 1/n² lower bound (compare against the right extremal function instead of cos nx).

## 14. Explicit circuits (open problem 3) — NUMERICAL, 2026-12-01
Script: `circuits.py` (construction + simulator), `circuits_experiment.py` (runs, figures). Data: `results/circuits/`.
Construction: Fourier coeffs -> Fejér–Riesz for (1±g)/2 (np.roots, Newton-polished at 50 digits; roots within 1e-6
of |z|=1 paired and projected; coefficients via FFT of the root product) -> P,Q -> U=[[P,-Q̄],[Q,P̄]] -> layer peeling.
Validation is independent: gate-by-gate 2x2 simulation of U(x)|0>, compared to g on 4001 points of [0,2π].

| target | n | max\|<Z>-g\| | from ZYZ angles | angles rounded to 6 dp | μ of simulated output |
|---|---|---|---|---|---|
| g_2 (exact) | 2 | 1.6e-15 | 1.0e-15 | 6.2e-7 | 0.4541667 |
| g_3 (LP) | 3 | 3.2e-15 | 1.6e-15 | 9.0e-7 | 0.5170815 |
| g_8 | 8 | 1.8e-13 | 1.7e-13 | 1.6e-6 | 0.5855093 |
| g_16 | 16 | 1.1e-13 | 1.1e-13 | 1.9e-6 | 0.6129919 |
| g_32 | 32 | 2.3e-13 | 2.3e-13 | 4.0e-6 | 0.6254316 |
| g_64 | 64 | 1.6e-13 | 1.6e-13 | 4.6e-6 | 0.6314273 |
| g_128 | 128 | 4.3e-13 | 4.7e-13 | 7.7e-6 | 0.6342103 |
| g_256 | 256 | 2.9e-8 | 3.0e-8 | 1.0e-5 | 0.6354942 |
Simulated μ matches the certified lower bounds of Table 2 to all printed digits => Claim 1 (realisable class) is
confirmed constructively for every target used in the paper.
Random-circuit round trip (target = output of a Haar-random circuit): ≤1e-14 for n ≤ 16; n = 32: 2 of 3 succeed
(~1e-5), n ≥ 64 fail. Cause: high-frequency coefficients of random deep circuits are ~1e-14..1e-16, so root-based
factorisation is ill-conditioned (known limitation; optimisation-based QSP angle finding is the standard remedy).
Bugs found and fixed while building: (i) expanding ∏(z−r_j) directly loses ~2^d digits -> replaced by FFT evaluation;
(ii) a too-loose unit-circle tolerance (1e-5) or too-tight one (1e-9) both hurt; 1e-6 is correct since projecting
a reflection pair at distance ε costs O(ε²); (iii) sup normalisation now uses exact derivatives.
Figures: fig_circuits_match.png, fig_circuits_error.png.

## 15. Noise regimes + joint decoding (reviewer W2/W3) — PROVED + NUMERICAL, 2026-12-01
- Proposition (proved): injective C^1 g on [0,pi], |g|<=1 => inf F <= 1 where F = g'^2/(1-g^2) (Fisher info per shot); equality iff g = ±cos x. Proof: theta = arccos g monotone into [0,pi], int|theta'| <= pi. => under shot noise + per-pixel inversion cos x (n=1, GAF) is worst-case optimal. Reviewer W2 is correct; the old "1/(mu sqrt S)" shot-cost factors were wrong and are removed.
- Script: noise_study.py (+ noise_figs.py). Results: results/noise/part_a.json, part_b.json, run.txt, run_b.txt. Figure: fig_noise_regimes.png.
- Per pixel (worst-case RMSE of x over [0,pi], 4000 draws): shots only S=1e3: cos 0.043, g32 0.052, g2 0.071. Exact + 8-bit: cos 0.087, g32 0.0063 (14x), g2 0.0086. Shots + 8-bit: crossover between S=1e3 and 1e4; g32 wins 4x at 1e4, 11x at 1e5.
- Joint decoding (d=16, 136 pixels, bounded NLS, 60 vectors x 10 draws): ~2x better than diag-only for all maps (10x for cos + 8-bit). Spread a: cos best (S=1e3: 8.1e-3 vs g32 1.0e-2; 8-bit: 6.7e-4 vs 8.0e-4). Low cluster a in [0,0.15]: g8/g32 beat cos 4.9x (8-bit) and 1.6x (shots). Two-sided: g32 1.4-1.5x better. MC within 20% of Gaussian CRB except two-sided (1.1-1.6x above).
- Bugs: initial guess on bound (clip), scalar var in CRB at S=inf, tee masking exit codes (use pipefail).
