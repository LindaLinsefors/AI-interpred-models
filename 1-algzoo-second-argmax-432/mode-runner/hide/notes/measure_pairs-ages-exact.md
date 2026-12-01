RESULT: E[Var(y | q)] FOR THE FOUR PAIRS, WITH AGES FIXED (ii) AND AGES + STEP FIXED (iii), BY EXACT CONDITIONAL RESAMPLING

Fixing the ages leaves 3.3–3.5% of Var(y) for the pairs with S_t, and 7.1–8.5% for the pairs with S_(t−1). Fixing the step t as well changes little (at most 0.05 in V). All self-checks pass; one |z| of 3.45 in check 2 traced to an unlucky reference sample and vanished in a replicate.

Files (all in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v6_pairs_ages_exact\):
- pairs_exact.py — the whole computation; `python -B pairs_exact.py <A|B|C|D> [sets] [groups] [tag] [seed offset] [reference size]`
- out_A.txt, out_B.txt, out_C.txt, out_D.txt — full outputs (1.2M groups per set); out_D_rep.txt — replicate of pair D
- log_A..D.txt — one line per set
- check_vector.py, check_vector.txt — my runner vector against modes.py
No other file under mode-runner/ was opened. Nothing was written under reverse-engineered-networks/.

1. SETUP
- y = l·h_t[o] / w[4], with l the row of inv(V) for the eigenvalue 0.973486 of A = W[o,o], scaled to l·W[o,4] = 1. It equals real(LEFT["runner"]) of modes.py to 9e−16.
- A state is stored by age: x_(t−a) at age a, a = 0..t. It is run as a length-10 sequence with 9 − t zeros in front.
- Var(y) = 16.46 (five natural reference samples: 16.454, 16.453, 16.466, 16.483 from 4M states each, 16.462 from 16M).
- Per set: 1,200,000 groups. Each group takes q from one natural state and draws K = 16 fresh states from the conditional distribution; V is the mean of the unbiased within-group variances, and its standard error is sd/√groups.

2. DERIVATIONS
Notation: φ, Φ = density and CDF of N(0,1). The joint density of a state is P(t)·∏ φ(x_j) with P(t) = 1/8 on t = 2..9. "Others" = all inputs of ages 0..t that are not named. Ties have probability 0. In every case the conditional law is: draw t from the stated weights, put the fixed values at the fixed ages, and draw each remaining input independently from N(0,1) restricted to the stated interval (inverse CDF). For (iii), t is kept and only the inputs are redrawn. For (ii), t is restricted to t ≥ max(2, a_M, a_S), where a_M, a_S are the two fixed ages.

Pair A, q = (M_t = m at age a_M, S_t = s at age a_S), a_M ≠ a_S in 0..t.
- Density: (1/8)·φ(m)·φ(s)·Φ(s)^(t−1).
- P(t | q) ∝ Φ(s)^(t−1).
- The t − 1 others are < s.
- The ages determine the case: a_M = 0 is a new maximum, a_S = 0 a new runner-up, otherwise x_t is below S_(t−1).

Pair B, q = (M_t = m at age a_M ≥ 0, S_(t−1) = s at age a_S ≥ 1).
- a_M = 0 (x_t = m is a new maximum):
  - M_(t−1) lies in (s, m) at one of the t − 1 old ages other than a_S; the t − 2 others are < s.
  - Density: (1/8)·φ(m)·φ(s)·(t−1)·(Φ(m) − Φ(s))·Φ(s)^(t−2).
  - P(t | q) ∝ (t−1)·Φ(s)^(t−2).
  - Given t: the age of M_(t−1) is uniform on {1..t} without a_S, its value is N(0,1) restricted to (s, m), and the others are < s.
- a_M ≥ 1 (M_t = M_(t−1), same input):
  - x_t is anything below m (the case below / new runner-up is left open and is drawn); the t − 2 others are < s.
  - Density: (1/8)·φ(m)·φ(s)·Φ(m)·Φ(s)^(t−2).
  - P(t | q) ∝ Φ(s)^(t−2).

Pair C, q = (M_(t−1) = m at age a_M ≥ 1, S_t = s at age a_S ≥ 0).
- a_S = a_M, hence s = m (x_t is a new maximum and S_t = M_(t−1)):
  - x_t > m; the t − 1 others are < m.
  - Density in m: (1/8)·φ(m)·(1 − Φ(m))·Φ(m)^(t−1).
  - P(t | q) ∝ Φ(m)^(t−1).
- a_S = 0 (x_t = s is a new runner-up):
  - The t − 1 others are < s.
  - Density: (1/8)·φ(m)·φ(s)·Φ(s)^(t−1).
- a_S ≥ 1, a_S ≠ a_M (x_t below S_(t−1) = s):
  - x_t < s and the t − 2 others are < s.
  - Density: (1/8)·φ(m)·φ(s)·Φ(s)^(t−1).
- In all three: P(t | q) ∝ Φ(s)^(t−1). The ages determine the case.

Pair D, q = (M_(t−1) = m at age a_M ≥ 1, S_(t−1) = s at age a_S ≥ 1).
- x_t is unrestricted N(0,1) (all three cases open); the t − 2 others are < s.
- Density: (1/8)·φ(m)·φ(s)·Φ(s)^(t−2).
- P(t | q) ∝ Φ(s)^(t−2).

Set (i), values only (not asked for; run as an anchor for the machinery). The ages are drawn too:
- A: P(t) ∝ (t+1)·t·Φ(s)^(t−1); the two ages uniform distinct on 0..t.
- D: P(t) ∝ t·(t−1)·Φ(s)^(t−2); the two ages uniform distinct on 1..t.
- B: P(t) ∝ t·(t−1)·Φ(s)^(t−2); new maximum with probability (Φ(m) − Φ(s)) / (2Φ(m) − Φ(s)), independent of t; then ages as above.
- C: if s = m, P(t) ∝ t·Φ(m)^(t−1) and a_M uniform on 1..t. Otherwise P(t) ∝ t²·Φ(s)^(t−1), a_M uniform on 1..t, a_S uniform on the t other ages of 0..t (a_S = 0 is the new runner-up).

3. TABLE OF V (± standard error; ratio = V / Var(y), each with the Var(y) of its own run)

| Pair | (i) values | (ii) values + ages | (iii) values + ages + t |
|---|---|---|---|
| (M_t, S_t) | 2.1748 ± 0.0025 (0.1322) | 0.5692 ± 0.0014 (0.0346) | 0.5476 ± 0.0014 (0.0333) |
| (M_t, S_(t−1)) | 2.1950 ± 0.0023 (0.1334) | 1.4056 ± 0.0022 (0.0854) | 1.3557 ± 0.0022 (0.0824) |
| (M_(t−1), S_t) | 1.6076 ± 0.0021 (0.0976) | 0.5703 ± 0.0014 (0.0346) | 0.5466 ± 0.0014 (0.0332) |
| (M_(t−1), S_(t−1)) | 2.0034 ± 0.0020 (0.1215) | 1.1818 ± 0.0016 (0.0717) | 1.1679 ± 0.0015 (0.0709) |

- Column (i) reproduces the known 2.17, 2.20, 1.61, 2.00.
- Replicate of (M_(t−1), S_(t−1)) with other seeds: (ii) 1.1828 ± 0.0016, (iii) 1.1713 ± 0.0016.

4. SPLIT BY THE CASE OF THE NATURAL STATE
Shares of groups: below 0.643, new runner-up 0.179, new maximum 0.179 (exact: 0.6428, 0.1786, 0.1786). Each cell is the mean group variance over groups whose natural state has that case. Standard errors: 0.0013–0.0019 (below), 0.0034–0.0045 (new runner-up), 0.0024–0.0085 (new maximum).

| Set | x_t below S_(t−1) | new runner-up | new maximum |
|---|---|---|---|
| (M_t, S_t) (ii) | 0.3892 | 0.8161 | 0.9689 |
| (M_t, S_t) (iii) | 0.3760 | 0.7850 | 0.9279 |
| (M_t, S_(t−1)) (ii) | 0.7552 | 1.1725 | 3.9822 |
| (M_t, S_(t−1)) (iii) | 0.7457 | 1.1731 | 3.7437 |
| (M_(t−1), S_t) (ii) | 0.3898 | 0.8219 | 0.9680 |
| (M_(t−1), S_t) (iii) | 0.3792 | 0.7786 | 0.9172 |
| (M_(t−1), S_(t−1)) (ii) | 1.1138 | 1.9534 | 0.6558 |
| (M_(t−1), S_(t−1)) (iii) | 1.0946 | 1.9513 | 0.6501 |

Contributions to V (share × V) in set (ii):
- (M_t, S_t): 0.250 + 0.146 + 0.173
- (M_t, S_(t−1)): 0.486 + 0.209 + 0.711
- (M_(t−1), S_t): 0.251 + 0.147 + 0.173
- (M_(t−1), S_(t−1)): 0.717 + 0.348 + 0.117

What the split shows:
- (M_t, S_t) and (M_(t−1), S_t) agree in every case within errors. They fix the same things except at a new maximum, where the first also fixes x_t = M_t. There V is 0.969 against 0.968, so the value of a new maximum at its own step removes no variance of y.
- (M_t, S_(t−1)) is worst at a new maximum (3.98): M_(t−1) is then only known to lie in (S_(t−1), M_t).
- (M_(t−1), S_(t−1)) is worst at a new runner-up (1.95), where x_t = S_t is not fixed, and best at a new maximum (0.66).
- For the pairs with S_(t−1), groups mix cases (x_t is redrawn), so a cell is not "the variance within that case".

5. SELF-CHECKS (all 12 sets, 19.2M fresh states each)
- Check 1, fixed quantities recomputed from each fresh state (values, ages for (ii) and (iii), t for (iii), by exact floating-point equality): 0 mismatches in every set.
- Check 2, fresh states pooled against natural states, 51 statistics per set (mean of y and y², P(t = k), shares of the three cases, means of M_t, S_t, T_t, M_(t−1), S_(t−1), x_t, mean x², distributions of the ages of M_t and S_t, E[y·1(t = k)], E[y·1(case)]); z-scores use group-level standard errors:
  - Max |z| per set is 1.8–2.9, with none above 3, in 11 of the 12 sets.
  - The exception is (M_(t−1), S_(t−1)) (ii): max |z| = 3.45 on P(new max), two statistics above 3. The cause is the 4M reference sample of that run, whose P(new max) = 0.17913 is 2.7 standard errors above the exact 0.17862; the fresh states gave 0.17824.
  - The replicate with a 16M reference has max |z| 2.31 for (ii) and 2.67 for (iii), none above 3.
  - Var(y) of the pooled fresh states is 16.44–16.51 against 16.45–16.48 natural.
- Check 3, Var(group means) − V/K + V against Var(y): differences of −0.03 to +0.04 with standard error 0.018–0.020; z between −1.1 and +2.1 (the +2.1 is set (i) of pair A).
- Check 4 (added by me): K/(K+1)·E[(y_natural − group mean)²] has expectation V if the natural state is a typical member of its group. It agrees with V in all sets, z between −1.1 and +1.3 (for example 0.5677 ± 0.0021 against 0.5692).

6. DOUBTS
- No second method was run for sets (ii) and (iii); the support is the four internal checks and the anchor (i) matching the known values.
- Truncated draws are clipped to the open interval by one floating-point step so that the ordering is strict; this changes nothing measurable.
- Standard errors treat groups as independent, which they are (one natural state per group, fresh random numbers).