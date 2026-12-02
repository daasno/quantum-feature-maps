# How well can a data re-uploading circuit encode a sum invertibly? An extremal problem for bounded trigonometric polynomials

## Problem statement
Quantum-inspired "Gram encodings" turn a feature vector a = (a_1, …, a_d), with a_i ∈ [0, π/2], into an image whose
pixels are G_ij = g(a_i + a_j). Here g is the expectation value of a single-qubit data re-uploading circuit, so
x = a_i + a_j ranges over [0, π]. For a downstream model, or a human, to recover the data from the image, the pixel map
must be **stably invertible** on [0, π]. We measure this with the invertibility modulus

  μ(g) = ess inf_{x∈[0,π]} |g'(x)| if g is injective on [0, π], and μ(g) = 0 otherwise.

1/μ is the Lipschitz constant of g⁻¹. With S measurement shots per pixel, the error in the recovered x scales like
1/(μ√S).

Classically, any map with |g| ≤ 1 satisfies μ ≤ 2/π, attained by the affine ramp. A circuit with n serial repetitions
of the Pauli encoding gate e^{−ixZ/2} realises exactly the real trigonometric polynomials of degree ≤ n with |g| ≤ 1 on
all of ℝ. The question is: **how much invertibility does a circuit lose relative to the classical ramp, as a function of
the number n of encoding repetitions?** Define μ_n = sup μ(g) over circuit-realisable g, and the deficit
δ_n = 2/π − μ_n.

This is a simulation-only, no-quantum-advantage study. The point is to characterise a design constraint of re-uploading
encoders exactly, not to claim a speed-up.

## Core idea
1. **Reduction to approximation theory.** Combine the spectrum characterisation of Schuld, Sweke and Meyer (2021) with
   the exact single-qubit expressivity lemma of Yu et al. (2022) and Fejér–Riesz factorisation. The circuit-realisable
   class is exactly {real trig polynomials of degree ≤ n, sup_ℝ |g| ≤ 1}. Computing μ_n becomes a semi-infinite linear
   program: maximise m subject to g' ≥ m on [0, π] and |g| ≤ 1 on [0, 2π]. By symmetry, g can be taken odd about π/2.
2. **Exact small cases.** One repetition is useless (μ_1 = 0, a boundary effect of the data range). The exact optimum
   for n = 2 has a closed form, certified by an explicit LP-dual measure.
3. **The asymptotic rate is the real question.** It is **not** "approximate a ramp by a Fourier series": the slope
   constraint holds only on half the period, the sup bound holds everywhere, and the return half-period is free. The
   extremizers exploit that freedom by oscillating at full amplitude ±1 on the return arc.
4. **Rigorous bounds plus high-precision numerics.**
   - Proven bounds: 1/n² ≲ δ_n ≲ n^{−1+ε}.
   - A cutting-plane LP computes μ_n to about 1e-7 for n ≤ 256.
   - Held-out tests of fitted asymptotic forms suggest δ_n = o(1/n), likely about 1/(n log n). This contradicts the
     natural Θ(1/n) guess.

## Contributions (with honest status)
- (Proved) Proposition: every degree-1 circuit has μ = 0. This holds only because the sums fill exactly half a period;
  rescaled data would give a positive μ.
- (Proved, by derivation from the cited lemmas) Characterisation of the realisable class, constructive via layer peeling.
- (Proved) Theorem: μ_2 = 2√2/(3^{1/4}(3+√3)) ≈ 0.45417 (71.3% of 2/π), with explicit optimiser and dual certificate.
- (Proved) Lower bound δ_n ≥ μ_2²/(πn²), from the Bernstein–Szegő inequality.
- (Proved) Upper bound δ_n = O(n^{−(2r−1)/(2r)}) for every r ≥ 2, via a Jackson-kernel construction.
- (Numerical) μ_n for n ≤ 256 with certified brackets; the extremizer structure; the period-3 effect at small n.
- (Conjecture) δ_n = o(1/n). Open problem: the precise rate, and a proof that goes beyond corner-local arguments.

## Positioning
- Quantum ML: Fourier view of data re-uploading (Schuld–Sweke–Meyer 2021; Pérez-Salinas et al. 2020, 2021); single-qubit
  QNN expressivity via quantum signal processing (Yu et al. 2022; Haah 2019; Gilyén et al. 2019).
- Approximation theory: Bernstein–Szegő and Videnskii inequalities; Beurling–Selberg one-sided extremal problems
  (Vaaler; Carneiro–Vaaler; Littmann; Carneiro–Littmann); monotone trigonometric approximation (Leviatan–Sidon).
- What is new: an operational invertibility criterion for encoders, recast as an extremal problem. To our knowledge, the
  problem "maximise min_I g' subject to ‖g‖_∞ ≤ 1 for trig polynomials, with I a half-period" has not been studied.
