V(q) FOR THE FOUR PAIRS WITH ONE AGE FIXED: EXACT CONDITIONAL RESAMPLING (blind, independent implementation)

Files (all mine, nothing else under mode-runner/ was opened; the read-only folder is untouched):
  c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v8_pairs_one_age_exact\v8_exact.py
  c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v8_pairs_one_age_exact\v8_exact.txt                   (main run: 400,000 groups x K = 16 per set, 32 sets, 499 s)
  c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v8_pairs_one_age_exact\v8_exact_replicate_seed7.txt   (replicate with other seeds: the 16 one-age sets, 400,000 groups x 16, 237 s)
Run: python -B v8_exact.py 400000 16 [seed offset]. Local, 6 worker processes, float64.

Setup checks: eigenvalue 0.973486; my l equals real(LEFT["runner"]) of modes.py to 8.9e-16; w[4] = 10.1570. Natural reference (8,000,000 states): mean y = 5.6026, Var(y) = 16.472 ± 0.008 (replicate reference: 16.470 ± 0.008). Natural shares of the cases: x_t below S_(t−1) 0.6430, new runner-up 0.1784, new maximum 0.1786.

----------------------------------------------------------------
1. DEFINITIONS OF THE AGES (what "age of the maximum" and "age of the runner-up" mean in each pair)

A state is x_0..x_t. The age of an input is counted back from the current step t: x_(t−a) has age a, so x_t has age 0.
  M_t      = largest of x_0..x_t;        its age a(M_t) = t − (position of that input), in 0..t.
  S_t      = second largest of x_0..x_t;  its age a(S_t) in 0..t.
  M_(t−1)  = largest of x_0..x_(t−1);     its age a(M_(t−1)) is still counted from step t, so it is in 1..t.
  S_(t−1)  = second largest of x_0..x_(t−1); age a(S_(t−1)) in 1..t.
For each pair, "age of the maximum" is the age of the input that holds the pair's maximum value, and "age of the runner-up" the age of the input that holds the pair's runner-up value:
  pair (M_t, S_t):          a(M_t) and a(S_t)
  pair (M_t, S_(t−1)):      a(M_t) and a(S_(t−1))
  pair (M_(t−1), S_t):      a(M_(t−1)) and a(S_t)
  pair (M_(t−1), S_(t−1)):  a(M_(t−1)) and a(S_(t−1))
Cases of a state: "new maximum" = a(M_t) = 0; "new runner-up" = a(S_t) = 0; otherwise "x_t below S_(t−1)".
In the pair (M_(t−1), S_t), when x_t is a new maximum the two values are the same input (S_t = M_(t−1)), so the two ages are equal and sets (a) and (b) coincide for those states.

----------------------------------------------------------------
2. DERIVATIONS

Joint density of the population: p(t, x_0..x_t) = (1/8) Π φ(x_i), t ∈ {2..9}; φ, Φ = density and distribution function of N(0,1). Given q, I list every configuration (t, case, places of the named inputs) compatible with q, integrate out all inputs q does not fix, and get a weight per configuration; factors that depend only on the fixed values cancel. "<b" below means N(0,1) conditioned on x < b (drawn as Φ⁻¹(u·Φ(b))). When t is fixed, the same formulas apply with t not drawn. An age a fixed in q requires t ≥ a (and t ≥ 2).

Pair 1, (M_t, S_t) = (m, s). Two distinct ages in 0..t hold m and s; the other t−1 inputs are < s. Weight per placement: Φ(s)^(t−1).
  (a) a(M_t) fixed: a(S_t) has t possible places, so P(t | q) ∝ t·Φ(s)^(t−1)·1[t ≥ a(M_t)]; a(S_t) uniform on {0..t} without a(M_t); other inputs iid <s.
  (b) a(S_t) fixed: the same with the roles swapped: P(t | q) ∝ t·Φ(s)^(t−1)·1[t ≥ a(S_t)]; a(M_t) uniform on the other t ages.
  The case is a function of the two ages (age 0 of M_t: new maximum; age 0 of S_t: new runner-up), so it is drawn with the free age.

Pair 4, (M_(t−1), S_(t−1)) = (m′, r). Two distinct ages in 1..t; the other t−2 inputs of x_0..x_(t−1) are < r; x_t is unrestricted. Weight per placement: Φ(r)^(t−2).
  (a)/(b) one age fixed: P(t | q) ∝ (t−1)·Φ(r)^(t−2)·1[t ≥ fixed age]; the free age uniform on the other t−1 ages of 1..t; x_t ~ N(0,1); the rest iid <r. The case comes out of the free x_t.

Pair 2, (M_t, S_(t−1)) = (m, r), m > r.
  Case N (x_t = m is a new maximum): a(M_t) = 0; S_(t−1) at an age in 1..t; the old maximum M_(t−1) is hidden, at one of the t−1 other ages of 1..t, with value in (r, m); the remaining t−2 inputs < r. Weight per age of S_(t−1): (t−1)·Φ(r)^(t−2)·(Φ(m) − Φ(r)).
  Case not N (m is in x_0..x_(t−1)): a(M_t) and a(S_(t−1)) distinct in 1..t; x_t < m free (below r: "below"; between r and m: new runner-up); the remaining t−2 inputs < r. Weight per placement: Φ(r)^(t−2)·Φ(m).
  (a) a(M_t) fixed.  If a(M_t) = 0 (case N known): P(t | q) ∝ t(t−1)·Φ(r)^(t−2); a(S_(t−1)) uniform on 1..t; hidden M_(t−1) uniform on the other t−1 ages, value ~ N(0,1) on (r, m).
                     If a(M_t) ≥ 1: P(t | q) ∝ (t−1)·Φ(r)^(t−2)·1[t ≥ a(M_t)]; a(S_(t−1)) uniform on the other t−1 ages of 1..t; x_t ~ <m.
  (b) a(S_(t−1)) fixed. The case is open. Both cases have t−1 places for the other input, so P(t | q) ∝ (t−1)·Φ(r)^(t−2)·1[t ≥ a(S_(t−1))] and, independently of t, P(N | q) = (Φ(m) − Φ(r)) / (2Φ(m) − Φ(r)). In N: x_t = m, hidden M_(t−1) as above. Not N: a(M_t) uniform on the other t−1 ages of 1..t, x_t ~ <m.

Pair 3, (M_(t−1), S_t) = (m′, s).
  Case N (x_t > m′): S_t = M_(t−1), so q has s = m′ exactly (an atom, which reveals the case); common age in 1..t; x_t ~ N(0,1) above m′; the other t−1 inputs < m′. Weight per age: Φ(m′)^(t−1)·(1 − Φ(m′)).
  s < m′: a(M_(t−1)) in 1..t, a(S_t) in 0..t, distinct; every other input (x_t included, if it is not S_t) < s. Weight Φ(s)^(t−1) per placement, the same whether a(S_t) = 0 (new runner-up) or not (below).
  (a) a(M_(t−1)) fixed. s = m′: P(t | q) ∝ Φ(m′)^(t−1)·1[t ≥ age], nothing else to place. s < m′: P(t | q) ∝ t·Φ(s)^(t−1)·1[t ≥ age]; a(S_t) uniform on {0..t} without a(M_(t−1)) (so the new-runner-up case has probability 1/t given t).
  (b) a(S_t) fixed. s = m′: as in (a). s < m′ and a(S_t) = 0: P(t | q) ∝ t·Φ(s)^(t−1), a(M_(t−1)) uniform on 1..t. s < m′ and a(S_t) ≥ 1: P(t | q) ∝ (t−1)·Φ(s)^(t−1)·1[t ≥ a(S_t)], a(M_(t−1)) uniform on the other t−1 ages of 1..t.

Estimator: q from a natural state (N(0,1) inputs, t uniform on 2..9); K = 16 fresh states iid from the conditional law above (the natural state itself is not in the group); unbiased variance of y within the group; mean over 400,000 groups; standard error = sd of the group variances / √groups. Each fresh state is run as a length-10 sequence with 9 − t zeros in front.

----------------------------------------------------------------
3. RESULT: V FOR THE SIXTEEN SETS

V/Var(y) uses Var(y) = 16.47. Each run has 400,000 groups; the standard error (SE) is per run; the mean of the two runs has SE/√2.

pair                 set                              V run 1   V run 2   SE      mean     V/Var(y)
M_t, S_t             (a) values + a(M_t)              1.3066    1.3112    0.0036  1.309    7.9%
M_t, S_t             (b) values + a(S_t)              1.8792    1.8746    0.0043  1.877    11.4%
M_t, S_t             (c) as (a), t fixed              1.2443    1.2398    0.0038  1.242    7.5%
M_t, S_t             (d) as (b), t fixed              1.8182    1.8144    0.0044  1.816    11.0%
M_t, S_(t−1)         (a) values + a(M_t)              1.8279    1.8256    0.0041  1.827    11.1%
M_t, S_(t−1)         (b) values + a(S_(t−1))          2.0096    2.0131    0.0039  2.011    12.2%
M_t, S_(t−1)         (c) as (a), t fixed              1.7413    1.7421    0.0040  1.742    10.6%
M_t, S_(t−1)         (d) as (b), t fixed              1.9443    1.9424    0.0039  1.943    11.8%
M_(t−1), S_t         (a) values + a(M_(t−1))          1.1453    1.1426    0.0033  1.144    6.9%
M_(t−1), S_t         (b) values + a(S_t)              1.1418    1.1387    0.0031  1.140    6.9%
M_(t−1), S_t         (c) as (a), t fixed              1.0855    1.0905    0.0033  1.088    6.6%
M_(t−1), S_t         (d) as (b), t fixed              1.0987    1.0884    0.0033  1.094    6.6%
M_(t−1), S_(t−1)     (a) values + a(M_(t−1))          1.6091    1.6102    0.0031  1.610    9.8%
M_(t−1), S_(t−1)     (b) values + a(S_(t−1))          1.8107    1.8160    0.0033  1.813    11.0%
M_(t−1), S_(t−1)     (c) as (a), t fixed              1.5620    1.5659    0.0032  1.564    9.5%
M_(t−1), S_(t−1)     (d) as (b), t fixed              1.7488    1.7425    0.0033  1.746    10.6%

For orientation, the same code with no age and with both ages (run 1 only, 400,000 groups, SE 0.002–0.004):
pair                 values only   values, t   both ages   both ages, t
M_t, S_t             2.173         2.110       0.570       0.546
M_t, S_(t−1)         2.200         2.127       1.410       1.354
M_(t−1), S_t         1.606         1.553       0.572       0.546
M_(t−1), S_(t−1)     2.001         1.936       1.179       1.170
These match the numbers given in the task (2.17, 2.20, 1.61, 2.00 and 0.57, 1.41, 0.57, 1.18) to 0.01.

----------------------------------------------------------------
4. SPLIT BY THE CASE OF THE NATURAL STATE THAT SUPPLIED q (run 1, V ± SE; run 2 agrees within 2.4 combined SE in every cell)

pair                 set                        x_t below S_(t−1)   new runner-up    new maximum
M_t, S_t             (a) a(M_t)                 1.252 ± 0.004       0.932 ± 0.007    1.873 ± 0.012
M_t, S_t             (b) a(S_t)                 2.077 ± 0.006       1.425 ± 0.008    1.617 ± 0.009
M_t, S_t             (c) a(M_t), t              1.220 ± 0.004       0.805 ± 0.006    1.769 ± 0.013
M_t, S_t             (d) a(S_t), t              2.018 ± 0.006       1.375 ± 0.008    1.548 ± 0.009
M_t, S_(t−1)         (a) a(M_t)                 1.339 ± 0.004       1.343 ± 0.006    4.068 ± 0.015
M_t, S_(t−1)         (b) a(S_(t−1))             1.781 ± 0.004       2.423 ± 0.010    2.418 ± 0.010
M_t, S_(t−1)         (c) a(M_t), t              1.281 ± 0.004       1.326 ± 0.006    3.808 ± 0.014
M_t, S_(t−1)         (d) a(S_(t−1)), t          1.720 ± 0.005       2.353 ± 0.010    2.345 ± 0.010
M_(t−1), S_t         (a) a(M_(t−1))             1.253 ± 0.004       0.935 ± 0.007    0.970 ± 0.008
M_(t−1), S_t         (b) a(S_t)                 1.115 ± 0.004       1.414 ± 0.008    0.963 ± 0.008
M_(t−1), S_t         (c) a(M_(t−1)), t          1.208 ± 0.004       0.801 ± 0.006    0.930 ± 0.008
M_(t−1), S_t         (d) a(S_t), t              1.062 ± 0.004       1.386 ± 0.009    0.943 ± 0.008
M_(t−1), S_(t−1)     (a) a(M_(t−1))             1.691 ± 0.004       2.114 ± 0.008    0.811 ± 0.005
M_(t−1), S_(t−1)     (b) a(S_(t−1))             1.882 ± 0.004       2.452 ± 0.008    0.912 ± 0.005
M_(t−1), S_(t−1)     (c) a(M_(t−1)), t          1.626 ± 0.004       2.105 ± 0.008    0.791 ± 0.005
M_(t−1), S_(t−1)     (d) a(S_(t−1)), t          1.818 ± 0.004       2.385 ± 0.008    0.864 ± 0.005
Both ages, t free, same split (orientation): M_t,S_t 0.390 / 0.822 / 0.964; M_t,S_(t−1) 0.763 / 1.182 / 3.962; M_(t−1),S_t 0.390 / 0.823 / 0.977; M_(t−1),S_(t−1) 1.106 / 1.967 / 0.658.
Note: where q leaves the case open (e.g. pair 2 (b), pair 4), the fresh states of a group are in mixed cases; the split is by the natural state only.

What the numbers say:
- One age alone never comes close to both ages. For (M_t, S_t): 2.17 (values) → 1.31 with a(M_t) only, → 1.88 with a(S_t) only, → 0.57 with both.
- For three pairs the age of the maximum helps more than the age of the runner-up (1.31 vs 1.88; 1.83 vs 2.01; 1.61 vs 1.81). For (M_(t−1), S_t) the two are equal (1.144 vs 1.140).
- (M_(t−1), S_t) is lowest with one age (6.9%), as it was with values only. Its q already reveals a new maximum through s = m′, and a(S_t) = 0 reveals a new runner-up.
- Fixing t as well lowers V by 0.05–0.09 in every set.

----------------------------------------------------------------
5. SELF-CHECKS (all 32 sets of run 1 and the 16 of run 2)

- Exactness: the pair's two values, the fixed age(s) and the fixed t, recomputed from each of the 6.4 million fresh states per set, differ from q in 0 states in every set (values compared with ==).
- Pooled fresh states against the independent natural reference (z = difference / combined SE, the SE of fresh statistics taken over groups): 
  mean y: |z| ≤ 2.4 (16 one-age sets, run 1; e.g. 5.6067 ± 0.0062 against 5.6026);
  distribution of t: max |z| ≤ 2.6 per set; shares of the three cases: ≤ 2.5; distribution of the age that is not fixed: ≤ 2.5; means of M_t, S_t, M_(t−1), S_(t−1), x_t and the third largest: ≤ 2.6; mean of y within each t: ≤ 2.7;
  joint cells (t, case) and (t, age) for each of the four ages (344 cells per set): max |z| 4.10 in run 1, 3.49 in run 2.
  Over all z-scores: run 1 (8991 scores, 32 sets) rms 1.016, 4.9% above 2, 0.26% above 3; run 2 (4496 scores) rms 1.009, 4.4% above 2, 0.18% above 3. That is what exact sampling gives (4.6% and 0.27% for normal scores).
- Law of total variance: Var(group means) − V/K + V against Var(y) = 16.472 ± 0.008: the sixteen one-age sets give 16.41–16.54, each ± 0.032, |z| ≤ 1.9 (run 1); run 2: 16.43–16.52 against 16.470.
- The two runs agree on all sixteen V within 2.2 combined SE.

----------------------------------------------------------------
6. DOUBTS

- Two scores of 4.10 in run 1: "t = 9 and a(M_t) = 0" in pair 1 (a), and "t = 4 and a(M_(t−1)) = 1" in pair 4 (c). In the second, both t and that age are part of q, so the cell frequency is that of the 400,000 natural states that supplied q and cannot come from the sampler. Neither recurs in run 2 (max 3.49). I read both as chance (about 0.4 such scores are expected among 9000, and many scores are duplicates of each other).
- The pooled checks cover marginals and the joint cells (t, case), (t, age); they are not a proof of the full conditional law. The supporting evidence is that the same samplers reproduce the earlier values-only and both-ages numbers to 0.01.
- In pair 3, I treat s = m′ (exact equality) as information in q, as the task note says. If one wanted q not to reveal that case, V for pair 3 would be different (not measured).
- The SE of V does not include the uncertainty of Var(y) (0.05% relative), which matters only for the ratio.
- Earlier message to the user said that (M_t, S_t) and (M_(t−1), S_t) become the same set once both ages are fixed. That stays true here for both ages (0.570 vs 0.572), but not with one age: 1.31 / 1.88 against 1.14 / 1.14.