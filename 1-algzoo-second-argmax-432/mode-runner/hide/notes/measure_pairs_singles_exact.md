V(q) FOR THE SIX PAIRS AND FOUR SINGLE VALUES, BY EXACT CONDITIONAL RESAMPLING (N(0,1) inputs, t uniform on 2..9)

All ten numbers are below, with every self-check passing. Of the pairs, (M_(t−1), S_t) leaves the least variance, 9.76% of Var(y), against 8.21% with all four fixed; (M_(t−1), S_(t−1)) leaves 12.18%.

Notation: Mp = M_(t−1), Sp = S_(t−1), M = M_t, S = S_t; φ and Φ are the density and cdf of N(0,1); y = ζ_runner / w[4].

1. RESULT

Three independent runs (seeds 20261125, 777, 4242), each with G = 200,000 groups of K = 16 fresh states, so 600,000 groups per subset. Var(y) = 16.4753 ± 0.0045 (three natural samples of 8·10⁶ states).

fixed        V(q)     s.e.     V/Var(y)   s.e.
Mp           5.7977   0.0064   0.3519     0.0004
Sp           3.3904   0.0031   0.2058     0.0002
M            7.4825   0.0078   0.4542     0.0005
S            2.6951   0.0033   0.1636     0.0002
Mp,Sp        2.0059   0.0028   0.1218     0.0002
Mp,M         5.5961   0.0064   0.3397     0.0004
Mp,S         1.6075   0.0030   0.0976     0.0002
Sp,M         2.1968   0.0032   0.1333     0.0002
Sp,S         2.1000   0.0027   0.1275     0.0002
M,S          2.1672   0.0035   0.1315     0.0002
(reference, not in my task) Mp,Sp,M,S   1.3525   0.0028   0.0821   0.0002

- The reference row reproduces the quoted 1.35 (8.2%) with the same machinery.
- Pair minus all four fixed, in % of Var(y): Mp,S +1.55; Mp,Sp +3.97; Sp,S +4.54; M,S +4.94; Sp,M +5.12; Mp,M +25.76.
- Mp,M is the only bad pair: it holds no runner-up value.
- Best single value is S (16.4% left), then Sp (20.6%), Mp (35.2%), M (45.4%).

2. WHAT I DID

A state is described by (t, a, b, u, places, others):
- a > b are the two largest of x_0..x_(t−1), and u = x_t;
- places is the ordered pair of distinct steps in 0..t−1 where a and b sit, uniform over the t(t−1) pairs;
- others are the t−2 remaining earlier inputs, iid N(0,1) conditioned on being < b.

The joint density is

  f(t, a, b, u) = (1/8) · t(t−1) · φ(a) φ(b) Φ(b)^(t−2) · φ(u),  a > b.

Every one of the four values is a function of (a, b, u) alone: M = max(a, u), S = max(b, min(a, u)). So given (t, a, b) the places and the others keep their unconditional law, and each sampler only has to draw (t, a, b, u) from f given q.

For each group, q is taken from one naturally sampled state. K fresh (t, a, b, u) are drawn from the conditional law, and the sequences are built with zeros in front. y is computed with my own eigen-decomposition; the row l equals np.real(LEFT["runner"]) of modes.py to 0.0e+00, eigenvalue 0.973486. All truncated normals are drawn by inverse cdf, with strict inequalities enforced by nextafter.

Two integrals are used throughout:
  ∫_(b<c) (t−1) φ(b) Φ(b)^(t−2) db = Φ(c)^(t−1)
  ∫_(a<c) t φ(a) Φ(a)^(t−1) da = Φ(c)^t

"max of n below c" means the largest of n iid N(0,1) given all < c, drawn as Φ⁻¹(Φ(c)·U^(1/n)).

3. DERIVATIONS

Weights are densities of q on each (t, case) branch; factors that do not depend on (t, case) are dropped.

Mp = a.
- Density of (t, a): (1/8) t φ(a) Φ(a)^(t−1), so P(t) ∝ t Φ(a)^(t−1).
- Then b = max of t−1 below a, and u ~ N(0,1) free.

Sp = b.
- Density (1/8) t(t−1) φ(b) Φ(b)^(t−2) (1−Φ(b)), so P(t) ∝ t(t−1) Φ(b)^(t−2).
- Then a ~ N(0,1) given > b, and u free.

M = c.
- New maximum (u = c, a < c): (1/8) φ(c) Φ(c)^t.
- Otherwise (a = c, u < c): (1/8) t φ(c) Φ(c)^t.
- So P(t, new max) ∝ Φ(c)^t and P(t, not) ∝ t Φ(c)^t.
- New max: a = max of t below c. Otherwise: a = c, u given < c. In both, b = max of t−1 below a.

S = d.
- New max (a = d, u > d, b < d): t φ(d) Φ(d)^(t−1) (1−Φ(d)).
- New runner-up (u = d, a > d > b): the same.
- Below (b = d, a > d, u < d): (t−1) times that.
- So P(t, case) ∝ t Φ(d)^(t−1) · (1, 1, t−1).
- The free ones: a or u given > d; b = max of t−1 below d (first two cases); u given < d (below).

(Mp, Sp) = (a, b).
- P(t) ∝ t(t−1) Φ(b)^(t−2); u ~ N(0,1) free. The case is open, decided by the free u.

(M, S) = (c, d).
- New max (u = c, a = d, b < d): t φ(c) φ(d) Φ(d)^(t−1). New runner-up (a = c, u = d, b < d): the same. Below (a = c, b = d, u < d): (t−1) times that.
- P(t, case) ∝ t Φ(d)^(t−1) · (1, 1, t−1), the same weights as for S alone.
- No equality distinguishes the cases.

(Mp, M) = (a, c).
- If c > a: certainly new max, u = c, P(t) ∝ t Φ(a)^(t−1).
- If c = a (an atom, the event u < a, with mass t φ(a) Φ(a)^(t−1) · Φ(a)): P(t) ∝ t Φ(a)^t, and u given < a.
- In both, b = max of t−1 below a.

(Mp, S) = (a, d).
- If d = a (atom, new max, u > a, mass t φ(a) Φ(a)^(t−1) (1−Φ(a))): P(t) ∝ t Φ(a)^(t−1), u given > a, b = max of t−1 below a.
- If d < a: new runner-up (u = d, b < d) has density t φ(a) φ(d) Φ(d)^(t−1); below (b = d, u < d) has (t−1) times that.
- So P(t, new runner-up) ∝ t Φ(d)^(t−1) and P(t, below) ∝ t(t−1) Φ(d)^(t−1).

(Sp, M) = (b, c). Here no equality reveals the case.
- New max (u = c, b < a < c): t(t−1) φ(b) Φ(b)^(t−2) φ(c) (Φ(c) − Φ(b)); then a ~ N(0,1) given b < a < c.
- Otherwise (a = c, u < c): t(t−1) φ(b) Φ(b)^(t−2) φ(c) Φ(c); then u given < c, and new runner-up or below follows from u.

(Sp, S) = (b, d).
- If d = b (atom, below, mass t(t−1) φ(b) Φ(b)^(t−2) (1−Φ(b)) Φ(b)): P(t) ∝ t(t−1) Φ(b)^(t−1), a given > b, u given < b.
- If d > b: new max (a = d, u > d) and new runner-up (u = d, a > d) have the same density t(t−1) φ(b) Φ(b)^(t−2) φ(d) (1−Φ(d)).
- So P(t) ∝ t(t−1) Φ(b)^(t−2), then a fair coin, and the free one of (a, u) is drawn given > d.

Reference, all four: (a, b) known; u known except in "below" (u given < b); P(t) ∝ t(t−1) Φ(b)^(t−2).

4. SELF-CHECKS

Columns:
- check d: an extra exactness test I added. The natural state that supplied q is one more draw from the same conditional law, so E[(y_natural − group mean)²]·K/(K+1) must equal V. Unlike the pooled checks, this tests the conditional law itself.
- total: check (c), Var(group means) − V/K + V. It must equal Var(y) = 16.4753 ± 0.0045.
- χ²: scatter of V between the three runs, 2 degrees of freedom.

fixed        check d   s.e.     total     s.e.     χ²     mismatches
Mp           5.7958    0.0127   16.4452   0.0174   6.53   0
Sp           3.3914    0.0110   16.4587   0.0239   2.77   0
M            7.4738    0.0164   16.4900   0.0160   0.65   0
S            2.7077    0.0094   16.4614   0.0238   5.64   0
Mp,Sp        2.0023    0.0078   16.4820   0.0254   0.50   0
Mp,M         5.5781    0.0128   16.4622   0.0177   1.31   0
Mp,S         1.6088    0.0077   16.5009   0.0256   1.75   0
Sp,M         2.1895    0.0083   16.4475   0.0251   0.87   0
Sp,S         2.1000→see V; check d 2.0943   0.0076   16.5212   0.0250   1.48   0
M,S          2.1599    0.0089   16.4912   0.0247   0.32   0
all four     1.3601    0.0071   16.4602   0.0260   2.00   0

(a) Fixed values recomputed from the fresh sequences: 0 mismatches for every subset, out of 9.6·10⁶ comparisons per single value and 19.2·10⁶ per pair. The comparison is exact float equality. The four values and the case are recomputed from the built sequence, not taken from the sampler.

(b) Pooled fresh states against natural states, over all 33 run × subset combinations:
- t shares within 0.0008 of 1/8.
- Case shares within 0.0014 of the exact (0.17862, 0.17862, 0.64276).
- Pooled mean y within 0.020 of 5.60.
- Means of the four values within 0.0037 of the natural (1.1414, 0.4264, 1.2631, 0.6220).
- Pooled Var(y) within −2.2 to +2.4 standard errors of the natural one.

Each run and subset also has 36 z-scores, computed twice: against the 8·10⁶ natural reference, and paired with the natural states that supplied q (the q-noise cancels there). The statistics are E y, E y², the four value means, 8 shares of t, 3 case shares, E[y·1(t=s)], E[y²·1(t=s)] and E[y·1(case)].
- Largest |z| of all: 3.51.
- 5 of the 66 lists have a maximum above 3; about 5 are expected by chance among roughly 2000 z-scores.
- No statistic is above 3 in two runs of the same subset.

(c) Largest deviations of the total from Var(y): Sp,S at +1.8 s.e. and Mp at −1.7 s.e.

(d) Largest deviations of check d from V: Mp,M at −1.3 s.e. and S at +1.3 s.e.

5. WHAT MADE ME DOUBT A NUMBER, AND WHAT I DID ABOUT IT

- Sp,M looked suspicious, then cleared. Its paired z for E[y²·1(t=6)] was −3.51, −1.74, +0.06 in the three runs (combined −3.0), and Sp,M has the most intricate sampler. I ran nine further seeds for this subset alone, each with 10⁶ groups and K = 4. The combined paired z for that statistic is −0.64, and the largest of all 36 combined z is 1.37, so it was a fluctuation. Those runs give V = 2.1966 ± 0.0013 and check d = 2.1964 ± 0.0020, in agreement with the table.
- Scatter between runs is a little wide for Mp (χ² = 6.53) and S (5.64) on 2 degrees of freedom. Summed over the 11 subsets it is 23.8 on 22, so I read it as noise. Their third digit is the least certain: 5.798 ± 0.006 and 2.695 ± 0.003.
- The standard errors are sample standard deviations of the per-group variances over 200,000 groups per run. The χ² between runs supports them.
- Scope: N(0,1) inputs only, t uniform on 2..9. I did not do uniform inputs.

One error in my own layout above: in the Sp,S row of the check table the check d value is 2.0943 ± 0.0076 (V is 2.1000).

FILES (all in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v3_pairs_exact\)
- pairs_exact.py — samplers with the derivations as comments, and all checks. Usage: python -B pairs_exact.py [groups] [K] [seed] [subsets]. About 7 minutes for 200,000 groups on a busy machine.
- pairs_exact_seed_20261125.txt, pairs_exact_seed_777.txt, pairs_exact_seed_4242.txt — full output of the three runs.
- combine.py and combined.txt — the combined table.
- extra_SpM_K4_seed_11.txt … _13.txt and _21.txt … _26.txt — the nine extra runs for Sp,M.

I opened nothing under mode-runner/ outside my folder, and wrote nothing outside it (no bytecode folders either).