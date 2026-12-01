ADVERSARIAL REVIEW of runner_subsets.py (resample, groups, main) — reviewer v5

RESULT: I could not refute the claim for any subset. All 15 are CONFIRMED: resample() draws from the exact conditional distribution of the population given q. I found no bug that changes a number. The conclusions drawn from the table hold; caveats are at the end.

Note on versions: runner_subsets.py was replaced at 13:17 while I was reviewing it (I started on the 12:50 version). By reading, resample() and groups() (lines 35–127) are unchanged; only main() changed (paired s.e. of the rise, a per-case breakdown, a linear-fit column, and a bound for M_t). Line numbers below refer to the 13:17 version. My tests before 13:17 ran on the old file, those after on the new one; all pass.

Notation: M' = M_(t−1), S' = S_(t−1), M = M_t, S = S_t, x = x_t, F = cdf of one input, f = its density. Cases: 0 = below (x < S'), 1 = new runner-up (S' < x < M'), 2 = new maximum (x > M'). "Stratum" = set of cases that q cannot tell apart.

--------------------------------------------------------------------
1. DERIVATION, compared with the code line by line
--------------------------------------------------------------------
Joint density of (t, M', S', x): (1/8) · t(t−1) f(M') f(S') F(S')^(t−2) · f(x), with M', S' at uniformly random different places of the prefix and the other t−2 prefix inputs iid below S'.

Verdicts (line of resample in brackets):

1. {M', S', M, S} — CONFIRMED (l. 70–71). All three cases are identified. P(t) ∝ t(t−1) F(S')^(t−2). x is fixed in cases 1 and 2 and is drawn below S' in case 0.
2. {M', S', M} — CONFIRMED (l. 74–75). M > M' identifies case 2 (x = M). M = M' leaves cases 0 and 1 merged: x is anything below M', which gives the right odds F(S') : F(M') − F(S') by itself.
3. {M', S', S} — CONFIRMED (l. 72–73). S = S' identifies case 0, S = M' identifies case 2 (x free above M'), otherwise case 1 (x = S).
4. {M', M, S} — CONFIRMED (l. 78–79). Case 2 (S = M'): prefix piece with M' only, P(t) ∝ t F(M')^(t−1), x = M. Otherwise M = M' sits in the prefix and S anywhere else in x_0..x_t: density t · t · f(M) f(S) F(S)^(t−1). I checked this as the sum of case 0, t(t−1) F(S)^(t−1), and case 1, t F(S)^(t−1). The code uses coefficient (TT+1−lo)·TT = t² and power t−1 (l. 63).
5. {S', M, S} — CONFIRMED (l. 76–77). S = S' identifies case 0 (then M' = M). For S > S' the densities of case 1 (M' = M, x = S) and case 2 (M' = S, x = M) are both t(t−1) f(M) f(S) f(S') F(S')^(t−2), so the 1 : 1 coin is right.
6. {M', S'} — CONFIRMED (l. 80–81). x is a free input; P(t) ∝ t(t−1) F(S')^(t−2).
7. {M', M} — CONFIRMED (l. 84–85). M > M' is case 2 (x = M); M = M' means x anything below M'. Prefix piece with one value, P(t) ∝ t F(M')^(t−1).
8. {M', S} — CONFIRMED (l. 86–87). S = M' is case 2 (x free above M'). Otherwise M = M' is determined, and the piece is the same as in 4.
9. {S', M} — CONFIRMED (l. 88–90). No equality is possible. "M was in the prefix": t(t−1) f(M) f(S') F(S')^(t−2) · F(M). "x = M": the same times ∫ f(m) dm over S' < m < M = F(M) − F(S'). So the odds F(M) : F(M) − F(S') are right and do not depend on t; in the second case M' is drawn between S' and M.
10. {S', S} — CONFIRMED (l. 91–93). S = S' is case 0 (M' free above S', x below S'). For S > S', case 1 (x = S, M' above S) and case 2 (M' = S, x above S) both have density t(t−1) f(S') F(S')^(t−2) f(S) (1 − F(S)), so 1 : 1 is right.
11. {M, S} — CONFIRMED (l. 82–83). Window piece, P(t) ∝ (t+1) t F(S)^(t−1).
12. {M'} — CONFIRMED (l. 98–99). P(t) ∝ t F(M')^(t−1), x free.
13. {S'} — CONFIRMED (l. 100–101). M' free above S', x free, P(t) ∝ t(t−1) F(S')^(t−2).
14. {M} — CONFIRMED (l. 94–95). P(t) ∝ (t+1) F(M)^t.
15. {S} — CONFIRMED (l. 96–97). M free above S, P(t) ∝ (t+1) t F(S)^(t−1).

Shared pieces also checked by reading:
- draw_t (runner_given_four.py l. 80–84) and draw_ages (l. 87–92): uniform ages without collisions, including the "uniform on the others" shift.
- t = 2: prefix ages {1, 2}, no filler inputs, F^0 = 1.
- below / above / between (l. 41–43); above uses the symmetry of both input distributions.
- fill (l. 46–51): zeros before x_0, pins after the iid fill.

--------------------------------------------------------------------
2. BRUTE FORCE, not using the derivation
--------------------------------------------------------------------
Script v5_brute.py: 200,000,000 natural states (N(0,1) inputs) from my own generator, 30 targets covering all 15 subsets and every stratum type. A natural state is kept if every value of q is within the tolerance of its target and it shows the same exact equalities.
- (a) = resample() on a one-row dictionary holding only the target values (everything else NaN), K = 400,000.
- (b) = resample() once on every kept state; this comparison is exact at any tolerance.
- z = (natural − resampled) / s.e.; p = chi-square two-sample test.

Rows below are at the smallest tolerance. The last column shows the (a) z values at the largest tolerance (4 times wider), to show that the differences there are a tolerance effect that disappears on shrinking, while (b) never shows them.

target | cases kept | tol | kept | natural mean y | (a) mean | natural sd y | (a) sd | (a) z mean | (a) z sd | (a) p for t | (a) p for case | (b) z mean | (b) z sd | (b) p for t | largest tol: (a) z mean, z sd
M'=1.0 S'=0.3 M=1.8 S=1.0 | 2 | 0.025 | 635 | 5.526 ± 0.080 | 5.487 | 2.007 ± 0.065 | 2.039 | +0.5 | −0.5 | 0.895 | – | −0.6 | −0.7 | 0.497 | +0.5, +0.3
M'=1.4 S'=0.2 M=1.4 S=0.8 | 1 | 0.025 | 1,306 | 5.401 ± 0.029 | 5.406 | 1.034 ± 0.018 | 1.056 | −0.2 | −1.3 | 0.585 | – | +1.2 | −0.4 | 0.750 | −0.6, +9.6
M'=1.0 S'=0.3 S=1.0 | 2 | 0.015 | 4,754 | 5.497 ± 0.029 | 5.506 | 1.985 ± 0.024 | 1.991 | −0.3 | −0.3 | 0.401 | – | +0.7 | +0.3 | 0.813 | −1.7, +0.8
M'=1.4 S'=0.2 S=0.8 | 1 | 0.025 | 1,306 | 5.401 ± 0.029 | 5.405 | 1.034 ± 0.018 | 1.056 | −0.1 | −1.3 | 0.621 | – | −0.1 | −1.1 | 0.601 | −0.4, +9.5
M'=1.2 S'=0.5 S=0.5 | 0 | 0.015 | 23,357 | 4.814 ± 0.005 | 4.823 | 0.801 ± 0.007 | 0.781 | −1.7 | +2.7 | 0.700 | – | +0.7 | +1.0 | 0.911 | +6.0, +14.7
M'=1.3 S'=0.4 M=1.3 | 0 1 | 0.015 | 22,674 | 4.757 ± 0.008 | 4.754 | 1.147 ± 0.008 | 1.140 | +0.5 | +0.8 | 0.473 | 0.271 | −0.0 | −0.6 | 0.463 | +4.5, +4.4
M'=0.9 S'=0.3 M=1.6 | 2 | 0.025 | 1,017 | 5.051 ± 0.054 | 5.001 | 1.708 ± 0.046 | 1.791 | +0.9 | −1.8 | 0.135 | – | −0.7 | −1.5 | 0.224 | +0.3, +2.9
M'=0.6 S'=−0.4 M=0.6 | 0 1 | 0.015 | 7,136 | 1.191 ± 0.009 | 1.200 | 0.776 ± 0.009 | 0.781 | −1.0 | −0.6 | 0.104 | 0.595 | +1.5 | −1.2 | 0.419 | +1.1, +2.9
S'=0.2 M=1.5 S=0.8 | 1 2 | 0.025 | 2,187 | 4.968 ± 0.031 | 4.950 | 1.461 ± 0.034 | 1.502 | +0.6 | −1.2 | 0.039 | 0.656 | −0.4 | +0.0 | 0.023 | −1.6, +5.1
S'=−0.3 M=0.9 S=0.5 | 1 2 | 0.025 | 1,862 | 2.999 ± 0.020 | 3.005 | 0.846 ± 0.028 | 0.815 | −0.3 | +1.1 | 0.229 | 1.000 | +0.8 | +1.5 | 0.097 | −4.8, +16.6
S'=0.6 M=1.4 S=0.6 | 0 | 0.015 | 21,675 | 5.783 ± 0.006 | 5.779 | 0.913 ± 0.008 | 0.908 | +0.5 | +0.6 | 0.952 | – | +0.2 | +0.2 | 0.077 | +4.3, +9.8
M'=1.4 M=1.4 S=0.6 | 0 1 | 0.015 | 27,079 | 5.593 ± 0.006 | 5.593 | 0.992 ± 0.006 | 0.984 | +0.1 | +1.2 | 0.380 | 0.443 | +0.6 | +0.2 | 0.119 | +3.7, +12.0
M'=0.8 M=0.8 S=0.1 | 0 1 | 0.015 | 17,890 | 1.763 ± 0.003 | 1.756 | 0.435 ± 0.002 | 0.432 | +2.0 | +1.3 | 0.851 | 0.084 | −1.3 | −0.0 | 0.794 | +14.2, +55.5
M'=0.8 M=1.5 S=0.8 | 2 | 0.015 | 5,659 | 4.952 ± 0.019 | 4.937 | 1.393 ± 0.023 | 1.406 | +0.8 | −0.6 | 0.033 | – | +0.3 | −1.0 | 0.280 | +0.9, +4.3
M'=1.2 S'=0.5 | 0 1 2 | 0.015 | 33,698 | 5.238 ± 0.007 | 5.253 | 1.338 ± 0.007 | 1.334 | −1.9 | +0.6 | 0.979 | 0.502 | +1.3 | +0.8 | 0.454 | +1.8, +4.9
M=1.3 S=0.6 | 0 1 2 | 0.015 | 37,079 | 5.116 ± 0.006 | 5.118 | 1.188 ± 0.007 | 1.181 | −0.3 | +1.0 | 0.390 | 0.203 | +0.6 | +0.4 | 0.793 | +4.0, +8.0
M'=1.2 M=1.2 | 0 1 | 0.005 | 201,166 | 5.919 ± 0.005 | 5.923 | 2.327 ± 0.003 | 2.324 | −0.6 | +0.8 | 0.100 | 0.591 | +0.5 | +1.5 | 0.039 | −0.4, +0.5
M'=0.6 M=1.4 | 2 | 0.015 | 5,393 | 3.662 ± 0.014 | 3.637 | 1.054 ± 0.019 | 1.064 | +1.7 | −0.5 | 0.838 | – | −0.9 | −0.6 | 0.630 | +3.6, +4.8
M'=1.3 S=0.5 | 0 1 | 0.015 | 26,037 | 4.824 ± 0.005 | 4.825 | 0.886 ± 0.005 | 0.882 | −0.1 | +0.8 | 0.066 | 0.185 | −0.6 | +0.3 | 0.141 | +6.6, +14.4
M'=0.7 S=0.7 | 2 | 0.005 | 43,818 | 4.292 ± 0.006 | 4.291 | 1.217 ± 0.007 | 1.222 | +0.1 | −0.6 | 0.822 | – | +1.1 | +0.8 | 0.735 | −0.6, +2.1
S'=0.3 M=1.2 | 0 1 2 | 0.015 | 27,768 | 4.057 ± 0.008 | 4.052 | 1.335 ± 0.007 | 1.328 | +0.7 | +1.0 | 0.803 | 0.565 | −0.3 | −1.0 | 0.746 | +4.5, +5.2
S'=0.8 M=1.0 | 0 1 2 | 0.015 | 53,395 | 6.320 ± 0.004 | 6.314 | 0.961 ± 0.007 | 0.974 | +1.2 | −1.8 | 0.385 | 0.744 | −1.6 | −1.8 | 0.426 | +2.5, +6.3
S'=−0.5 M=1.5 | 0 1 2 | 0.015 | 4,895 | 3.099 ± 0.034 | 3.058 | 2.376 ± 0.024 | 2.339 | +1.2 | +1.5 | 0.960 | 0.847 | +0.6 | +0.6 | 0.433 | −0.7, +0.3
S'=0.2 S=0.9 | 1 2 | 0.015 | 10,087 | 5.315 ± 0.018 | 5.358 | 1.767 ± 0.017 | 1.748 | −2.4 | +1.2 | 0.029 | 0.336 | +1.6 | +0.0 | 0.213 | −3.1, +1.2
S'=0.5 S=0.5 | 0 | 0.005 | 163,646 | 4.741 ± 0.003 | 4.740 | 1.232 ± 0.003 | 1.238 | +0.4 | −1.9 | 0.135 | – | +0.0 | −1.3 | 0.486 | −0.0, −0.3
S'=−0.2 S=0.3 | 1 2 | 0.015 | 13,025 | 2.077 ± 0.009 | 2.064 | 0.983 ± 0.010 | 0.985 | +1.5 | −0.2 | 0.145 | 0.476 | −0.9 | −0.3 | 0.195 | −2.1, +5.8
M'=1.0 | 0 1 2 | 0.005 | 222,425 | 5.029 ± 0.004 | 5.021 | 2.043 ± 0.002 | 2.041 | +1.4 | +0.4 | 0.834 | 0.793 | +0.0 | +0.3 | 0.775 | +1.5, +0.3
S'=0.4 | 0 1 2 | 0.005 | 225,887 | 4.429 ± 0.004 | 4.423 | 1.716 ± 0.004 | 1.711 | +1.5 | +0.9 | 0.567 | 0.240 | −0.7 | +1.5 | 0.606 | +1.6, +1.6
M=1.2 | 0 1 2 | 0.005 | 242,319 | 5.576 ± 0.005 | 5.575 | 2.523 ± 0.003 | 2.522 | +0.2 | +0.2 | 0.276 | 0.693 | +0.6 | +1.2 | 0.343 | +0.7, −0.0
S=0.6 | 0 1 2 | 0.005 | 263,989 | 5.017 ± 0.003 | 5.020 | 1.415 ± 0.003 | 1.406 | −0.9 | +2.5 | 0.375 | 0.306 | +0.1 | +2.2 | 0.495 | −0.5, +1.9

Case shares where q leaves the case open (natural / resample on the target):
- {S', M, S} at S' = 0.2, M = 1.5, S = 0.8: 0.505 : 0.495 / 0.501 : 0.499.
- {S', S} at 0.2, 0.9: 0.501 : 0.499 / 0.500 : 0.500.
- {S', M} at 0.3, 1.2: 0.537 : 0.230 : 0.233 / 0.538 : 0.230 : 0.232.
- {S', M} at 0.8, 1.0: 0.882 : 0.059 : 0.059 / 0.881 : 0.059 : 0.060.
- {S', M} at −0.5, 1.5: 0.197 : 0.402 : 0.401 / 0.199 : 0.400 : 0.402.
The distributions of t agree to 0.001–0.005 in every target (full lists at the end of v5_brute.txt).

Three deviations followed up with fresh seeds; none survived:
- {S' = 0.2, S = 0.9}, mean of y: z = −2.4, and −2.2 in a first replicate. With 1,000,000,000 natural states (v5_brute_big.py; 100,262 kept at tol 0.015): natural 5.357 ± 0.006 against 5.357 ± 0.001, z = +0.1; sd z = +1.1.
- {M' = M = 0.8, S = 0.1}, comparison (b): z = −2.4, −2.9, −1.3. With 400,000,000 states (v5_brute_rep2.py; 1,139,784 pairs): z = +0.1.
- {S = 0.6} and {M' = 1.2, S' = 0.5, S = 0.5}, sd: z = +2.5 and +2.7. Replicate (v5_brute_rep.py): 0.0 and +1.5.

The brute force by stratum was run for N(0,1) inputs only. Uniform inputs are covered by the tests below.

--------------------------------------------------------------------
Further tests (all 15 subsets, both input distributions)
--------------------------------------------------------------------
The argument: a sampler that (1) keeps q exactly, (2) uses nothing of a state but q, and (3) turns natural states into natural states, is the conditional distribution given q.

- (1) Largest change of a fixed value: 0.0 in every run.
- (2) v5_pooled.py part A. Everything q does not determine is replaced by NaN, the case is relabelled within its stratum, t is set to 2. With the same seed the output is bit-identical for all 15 subsets, normal and uniform: 0 of 200,000 rows differ.
- (3a) v5_pooled.py part B. 2,000,000 fresh states against independent natural states, chi-square on four sets of joint cells: (t, case, both ages); (t, case, y); (t, M', S', x); (case, M, S, y).
  - First run (all rows share one natural sample and one reference, so rows are correlated): normal smallest p = 0.0006 of 60, for {M, S}; uniform 9 of 60 below 0.05.
  - Replicates with separate natural states per subset and an 8,000,000 reference: normal smallest p = 0.029, 2 of 60 below 0.05; uniform smallest 0.034, 3 of 60 below 0.05 (3 expected). {M, S} gives 0.113, 0.725, 0.823, 0.220.
- (3b) v5_ages.py. 4,000,000 fresh states per subset against exact probabilities: P(t, case) = (1/8)·((t−1)/(t+1), 1/(t+1), 1/(t+1)), and ages uniform on the t(t−1) ordered pairs given t and case.
  - Normal: smallest p = 0.036 of 30.
  - Uniform: smallest p = 0.0012 ({S', S}, ages) and 0.007 ({M}, t and case). With 16,000,000 states and two new seeds (v5_ages_rep.py): 0.764, 0.645 and 0.522, 0.036. The chi-square excess did not grow with the sample, so both were chance.
  - No fresh state had an impossible pair of ages.
- Power (part C). Seven deliberately wrong samplers: coin 0.53 : 0.47; t+1 instead of t places in the window piece with M in the prefix; odds 1 : 1 for {S', M}; (t+1)t instead of t(t−1) in the prefix piece; t+1 instead of t places with M' only; x below S' instead of below M' for {M', S', M}; S never at age 0. All are rejected by test B with p ≤ 1e−225. The lead's own z-check also flags all of them (|z| = 10 to 240 at 100,000 groups).
- The powers of F matter only together with the counting factors: replacing F(S')^(t−2) by F(S')^(t−1) changes nothing (a factor that is the same for every t), and the tests correctly do not reject it.

--------------------------------------------------------------------
3. ESTIMATOR in groups() and main()
--------------------------------------------------------------------
- l. 114: y.var(1, ddof=1) is the unbiased within-group variance; its mean over groups made from natural q is unbiased for E[Var(y | q)]. The s.e. v.std()/√n is right, because groups are independent.
- Self-check "largest change of a fixed value": fine.
- Self-check z: valid, and effective (see Power). Its summary sentence (l. 147–149) assumes independent z values, but values in one column share the natural states. In the normal run all 18 values above 2 are "aMp" and are one fluctuation of the 200,000 natural states: their own age of M' is +2.0 s.e. above 3.25, and age − (t+1)/2 is +2.55 s.e.; over all 4,000,000 states it is +0.07. I recomputed this from the lead's seed. It is not a sampler bias; the lead's check_exactness.txt (2,000,000 fresh-seed states) shows aMp z between −1.74 and +0.41.
- Neither self-check could detect a sampler that holds more than q fixed (for example t); my test A and the reading cover that.
- Self-check "between + V" (l. 145): algebra right, but printed without an s.e. I estimate about ±0.02 (four values) to ±0.05 (single values), so the deviations seen (up to −0.043) are noise. It is insensitive: the coin and window-places errors move it by 0.03–0.04.
- Rise of V: the 12:50 version used hypot of the two s.e., an overestimate by about 1.8 times (the per-group variances correlate 0.63–0.76). The 13:17 version (l. 157) uses the paired difference, which is right. My independent paired run (v5_pooled.py part D, 100,000 groups, other seed) against the lead's:
  - M' removed: +0.1585 ± 0.0048 against +0.1615 ± 0.0034
  - S' removed: +0.2571 ± 0.0049 against +0.2578 ± 0.0035
  - M removed: −0.0044 ± 0.0042 against +0.0025 ± 0.0030
  - S removed: +0.3399 ± 0.0053 against +0.3399 ± 0.0037
- Bound for M_t (l. 161–167): the logic is right. x_t and the prefix are independent given x_t > M', so Var over x_t of E[y | four] ≤ E[Var(y | everything but x_t)]. My measurement (part E): that variance is 0.00489 at new maxima (17.8% of states), giving a bound of 0.0009; the lead prints 0.00523 and 0.00094. So the true rise for M_t lies in [0, 0.001] for normal inputs. For uniform inputs I did not measure it myself; the lead's bound is 0.00022.
- The per-case table in the new output is consistent with the strata: where the removed value is determined by the other three, V equals V(all four) within noise (for example M_t removed: 1.366 / 1.065 / 1.580 against 1.360 / 1.072 / 1.582).
- Monotonicity (fixing more can only lower V) holds for all 28 subset pairs I checked, in both tables, within noise. The tightest: {M', M, S} 1.6061 against {M', S} 1.6067.

--------------------------------------------------------------------
BUGS AND DOUBTFUL POINTS (none changes a result)
--------------------------------------------------------------------
- runner_subsets.py l. 55 and l. 62: the cut is taken from s["Mp"] / s["Sp"] / s["M"] / s["S"], not from the argument. prefix(Mp_, two=False) and window(M_, two=False) are right only because every call passes the state's own value. Latent trap.
- l. 63: (TT + 1 − lo) · (TT if two else 1) would be wrong for two=False with lo=1; never called.
- l. 47 (and runner_given_four.py l. 125): rng.random() can return exactly 0, giving −inf for normal inputs; probability 2^−53 per draw, never seen.
- l. 68: coin and free are drawn for every subset; l. 79 and 87: both pieces are computed for all rows. Wasteful, harmless.
- l. 144: V / Var(y) divides by the variance of all 4,000,000 natural states (16.4750), while the groups come from the first 200,000 (16.5375). Shares would be 0.4% (relative) smaller with the latter.
- l. 145: "between + V" has no s.e. (see above).
- l. 147–149: "expected about 6 above 2" assumes independence (see above).
- l. 142: the new column "R2 of the best linear combination" — NOT CHECKED.
- Uniform table: rise for M_t = −0.0011 ± 0.0009. The true value cannot be negative; this is noise.

--------------------------------------------------------------------
COULD THE CONCLUSIONS BE WRONG?
--------------------------------------------------------------------
Not through the sampler or the estimator. What a reader could get wrong:
- "M_t is unnecessary" is true given the other three (rise ≤ 0.001 of 16.5), and also given {M', S}: 1.6067 against 1.6061. It is not true in general: adding M_t to {S', S} lowers V from 2.096 to 1.510, because M_t then stands in for M'.
- The ranking S_t (+0.340) > S' (+0.258) > M' (+0.162) > M_t (0) is separated by more than 15 paired s.e. Uniform inputs give the same order: +0.138, +0.098, +0.035, 0.
- Each rise is what the value adds given the other three. The rises are not additive, and they are small in units of Var(y) (1–2%) though 12–25% of V(all four).
- "Only M', S'": V = 1.9993 (12.1% of Var(y) left) for normal and 0.7012 (13.7%) for uniform, against 8.2% and 8.8% with all four. The best pair is {M', S}: 1.6067 and 0.5499.
- All numbers are for the stated population (t uniform on 2..9, one state per sequence in the code) and mix the three cases. "Largest R2" is for arbitrary functions of q, which may use exact equalities such as S_t = S' to read off the case.

FILES (all in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v5_subsets_review\)
- v5_lib.py — own generator, strata, NaN poisoning, source mutation
- v5_brute.py / v5_brute.txt — brute force, 30 targets, 3 tolerances each, t distributions and case shares
- v5_brute_rep.py, v5_brute_rep2.py, v5_brute_big.py with their .txt — replicates
- v5_pooled.py / v5_pooled.txt — parts A–E, normal. This .txt was produced before two cosmetic edits to print statements; a rerun gives the same numbers plus one header line.
- v5_pooled_uniform.txt, v5_pooled_rep.txt, v5_pooled_uniform_rep.txt
- v5_ages.py with v5_ages_normal.txt, v5_ages_uniform.txt; v5_ages_rep.py / v5_ages_rep.txt
- lead_small_normal.txt — the lead's script on 20,000 groups, 12:50 version

Reviewed: c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\runner_subsets.py and runner_given_four.py; the lead's outputs runner_subsets_normal.txt and runner_subsets_uniform.txt (regenerated 13:27–13:28; same V values as the 13:01 files) and check_exactness.txt.