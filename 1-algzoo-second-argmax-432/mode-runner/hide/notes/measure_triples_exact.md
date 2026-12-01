TRIPLES BY EXACT CONDITIONAL RESAMPLING (folder 1-algzoo-second-argmax-432/mode-runner/hide/v3_triples_exact/)

RESULT (400,000 groups, K = 16 fresh states per group, N(0,1) inputs, t uniform on 2..9; Var(y) = 16.4956 ± 0.0110 from 4,000,000 separate natural states)

fixed set            V(q)     s.e.     V/Var(y)   s.e.      rise over all four   s.e.     rise/Var(y)
all four             1.3509   0.0034   0.08189    0.00021   -                    -        -
without M_(t-1)      1.5168   0.0035   0.09195    0.00022   0.1659               0.0013   0.01006
without S_(t-1)      1.6085   0.0037   0.09751    0.00023   0.2576               0.0021   0.01562
without M_t          1.3511   0.0034   0.08191    0.00021   0.0003               0.0002   0.00002
without S_t          1.6925   0.0035   0.10260    0.00022   0.3416               0.0018   0.02071

- M_t is not needed once the other three are fixed: the rise is 0.0003 ± 0.0002 (0.002% of Var(y)).
- Removing any one of the other three raises V by 0.17 to 0.34, i.e. by 1.0 to 2.1% of Var(y) (12 to 25% of the 1.35 that is left with all four fixed). Order: S_t costs most, then S_(t-1), then M_(t-1).
- The all-four value agrees with the 8.2% of the earlier run.

Rises and their errors: every subset uses the same 400,000 natural states as the source of q and the same random numbers, so rise = mean over groups of (s²_triple − s²_four), s.e. = sd of that difference / √G. Because of this pairing the five V estimates share most of their sampling error (they move together; the errors of the rises are the relevant ones for comparisons).

Where the rises come from (mean within-group variance, split by the case of the natural state that supplied q; shares of groups 0.6436 / 0.1776 / 0.1788):

fixed set            below             new runner-up     new maximum
all four             1.3609 ± 0.0039   1.0817 ± 0.0068   1.5819 ± 0.0108
without M_(t-1)      1.3609 (same)     1.7934 ± 0.0095   1.8029 ± 0.0095
without S_(t-1)      1.6276 ± 0.0043   1.2880 ± 0.0072   1.8582 ± 0.0116
without M_t          1.3609 (same)     1.0817 (same)     1.5834 ± 0.0108
without S_t          1.7144 ± 0.0041   1.7242 ± 0.0070   1.5819 (same)

V also grows with the step of the natural state: all four 0.533 (t=2), 0.838, 1.110, 1.326, 1.505, 1.671, 1.847, 1.976 (t=9); without S_t 1.116 … 2.137; without S_(t-1) 0.661 … 2.428; without M_(t-1) 0.844 … 2.062.

DERIVATION

Notation: n = t (number of earlier inputs, 2..9, prior 1/8 each); a = M_(t-1), b = S_(t-1), c = M_t, d = S_t; φ, Φ = density and distribution function of N(0,1).
Joint density given n: the top two of the n earlier inputs have density n(n−1)·φ(a)·φ(b)·Φ(b)^(n−2) on a > b; the place of the maximum is uniform on the n earlier places, the place of the runner-up uniform on the other n−1; the remaining n−2 earlier inputs are iid N(0,1) conditioned on < b; x_t is an independent N(0,1). Cases: below (x_t < b: c = a, d = b), new runner-up (b < x_t < a: c = a, d = x_t), new maximum (x_t > a: c = x_t, d = a). All maps from (a, b, x_t) to the fixed values are coordinate selections, so no Jacobians appear. Weights below are unnormalised in n.

All four (a, b, c, d). The case is known from equalities (d = b: below; c > a: new maximum; else new runner-up). Density of q and n: (1/8)·n(n−1)·φ(a)φ(b)Φ(b)^(n−2) times Φ(b) (below) or φ(x_t) (the other two cases); the last factor does not depend on n. So in every case P(t = n | q) ∝ n(n−1)·Φ(b)^(n−2). x_t = d (new runner-up), = c (new maximum), or N(0,1) conditioned on < b (below). Places and the other earlier inputs as above.

Without M_(t-1): known (b, c, d).
- d = b: below; then a = c, everything as for all four.
- b < d < c: either new runner-up (a = c, x_t = d), density (1/8)·n(n−1)·φ(c)φ(b)Φ(b)^(n−2)·φ(d), or new maximum (a = d, x_t = c), density (1/8)·n(n−1)·φ(d)φ(b)Φ(b)^(n−2)·φ(c). The two are equal, so the case is a fair coin, independent of n, and P(t = n | q) ∝ n(n−1)·Φ(b)^(n−2).

Without S_(t-1): known (a, c, d).
- c > a: new maximum, x_t = c, b unknown below a. Integrating n(n−1)·φ(b)Φ(b)^(n−2) over b < a gives n·Φ(a)^(n−1), so P(t = n | q) ∝ n·Φ(a)^(n−1) ∝ n·Φ(a)^(n−2); the n−1 earlier inputs other than the maximum are iid N(0,1) conditioned on < a (I draw their largest as Φ⁻¹(Φ(a)·u^(1/(n−1))), then the rest below it).
- c = a, d < a: new runner-up (x_t = d, b unknown below d) with weight ∫_(b<d) n(n−1)φ(b)Φ(b)^(n−2) db · φ(d) = n·Φ(d)^(n−1)·φ(d), or below (b = d, x_t < d) with weight n(n−1)·φ(d)Φ(d)^(n−2)·Φ(d). So P(t = n | q) ∝ n²·Φ(d)^(n−1) ∝ n²·Φ(d)^(n−2), and given n the case is new runner-up with probability 1/n (the runner-up of the n+1 inputs sits at any of the n places other than the maximum's, one of which is x_t). New runner-up: the n−1 other earlier inputs iid conditioned on < d. Below: runner-up d at an earlier place, n−2 others and x_t conditioned on < d.

Without M_t: known (a, b, d). The case is known (d = b: below; d = a: new maximum; else new runner-up), and M_t = a except at a new maximum, where x_t ~ N(0,1) conditioned on > a. P(t = n | q) ∝ n(n−1)·Φ(b)^(n−2) in all cases (the extra factor 1 − Φ(a) does not depend on n).

Without S_t: known (a, b, c).
- c > a: new maximum, d = a, everything as for all four.
- c = a: x_t ~ N(0,1) conditioned on < a (factor Φ(a), independent of n), so P(t = n | q) ∝ n(n−1)·Φ(b)^(n−2); the case (below with probability Φ(b)/Φ(a), else new runner-up) follows from the drawn x_t.

Implementation: one natural state per sequence supplies q; t by inverse cdf of the weights; truncated normals by inverse cdf, Φ⁻¹(u·Φ(bound)); the two top values are placed at random distinct earlier places via random keys; y from the network run on the sequence with 9 − t zeros in front. The runner vector is computed from eig(W[o, o]) (eigenvalue 0.973486, l·W[o, 4] = 1) and agrees with np.real(LEFT["runner"]) of modes.py to 9·10⁻¹⁶. V = mean over groups of the unbiased sample variance; s.e. = sd of the group variances / √G.
One implementation detail to know: in "without M_(t-1)" the fair coin is coupled to the natural state's case (coin ≤ 1/2 keeps the natural assignment) so that half of those fresh states coincide with the all-four run. The coin is independent of everything, so the law is unchanged; it only sharpens the rise.

SELF-CHECKS

(a) Fixed values recomputed from every fresh state: 0 mismatches (exact floating-point equality) in 25,600,000 comparisons for all four and in 19,200,000 for each triple.

(b) Pooled fresh states (6.4 million per subset) against 4,000,000 natural states; z = difference / combined s.e., fresh s.e. from group means. Natural: mean y 5.6064 ± 0.0020, Var(y) 16.4956, P(below) 0.6427, P(new runner-up) 0.1784, P(new maximum) 0.1789, means of M_(t-1), S_(t-1), M_t, S_t = 1.1418, 0.4272, 1.2638, 0.6228.

subset             mean y (z)        pooled Var(y)   P(t=2..9), largest |z|   P(below/new r.-up/new max) (z)                 mean of left-out value (z)   largest |z| of 49 features
all four           5.6021 (−0.66)    16.5307         1.30                     0.6436/0.1776/0.1788 (1.14, −1.22, −0.21)      -                            3.11
without M_(t-1)    5.6033 (−0.49)    16.5260         1.30                     0.6436/0.1783/0.1781 (1.14, −0.13, −1.93)      1.1412 (−0.50)               2.16
without S_(t-1)    5.6008 (−0.87)    16.5309         1.62                     0.6425/0.1787/0.1788 (−0.39, 1.21, −0.21)      0.4260 (−1.08)               2.42
without M_t        5.6021 (−0.66)    16.5305         1.30                     0.6436/0.1776/0.1788 (1.14, −1.22, −0.21)      1.2624 (−1.31)               3.11
without S_t        5.6027 (−0.58)    16.5222         1.30                     0.6427/0.1785/0.1788 (0.05, 0.25, −0.21)       0.6221 (−0.68)               2.48

The 49 features also include the second moment of y, x_t, the mean of the earlier inputs, the ages of M_t and S_(t-1), P(y > 0, 2, 5, 9) and the 24 cells (t, case). The largest |z| is always the same cell, P(t = 9, new runner-up), and the five subsets share the same q's and the same reference sample, so this is one fluctuation, not five. A sharper test without the network (check_extra.py: 8,000,000 independent fresh states, one per natural state) does not reproduce it: the table of (t, case) against its exact value (1/8)·(t−1, 1, 1)/(t+1) has largest |z| 1.71, 1.56, 1.50, 1.71, 2.05 and Σz² = 17.9, 15.3, 11.9, 17.9, 20.6 (expected 23 ± 7); a 360-cell table (t, case, bin of S_(t-1), bin of M_t) against 16,000,000 natural states has Σz² = 332, 328, 304, 320, 361 (expected 359 ± 27), largest |z| 2.5 to 3.5.

(c) Law of total variance, total = Var(group means) − V/K + V, against Var(y) = 16.4956 ± 0.0110:

subset             Var(group means)   total               z      V from covariance with the natural state
all four           15.2643            16.5307 ± 0.0319    1.04   1.3613 ± 0.0082
without M_(t-1)    15.1040            16.5260 ± 0.0317    0.91   1.5287 ± 0.0086
without S_(t-1)    15.0230            16.5309 ± 0.0313    1.06   1.6212 ± 0.0091
without M_t        15.2639            16.5305 ± 0.0319    1.03   1.3615 ± 0.0082
without S_t        14.9355            16.5222 ± 0.0316    0.80   1.7074 ± 0.0092

The last column is an extra check: since the natural state and a fresh state are exchangeable given q, V = Var(y_nat) − Cov(y_nat, group mean). All five agree with the main estimates within about 1.2 of their (larger) errors, all on the high side, which is again the shared sample.

Other checks: the zero-prefix identity holds exactly (difference 0.0 on 200 states run both ways). Share of fresh states identical to the all-four run: 0.822, 0.403, 0.821, 0.179 for the four triples.

Direct test of "M_t is not needed" (check_extra.py, 179,495 natural new-maximum states, only x_t redrawn 16 times above M_(t-1), all else kept): the variance of x_t within a group is 0.292 on average, that of y only 0.00496 ± 0.00008 (slope dy/dx_t = −0.0036). Times the share of new-maximum states, 0.1786, this bounds the rise from above at 0.00089, consistent with the measured 0.0003 ± 0.0002. So at the step of a new maximum the runner coordinate hardly responds to how far x_t exceeds the old maximum.

DOUBTS
- None about the ordering or the sizes of the rises. The absolute V values carry the shared sampling error of ±0.0035 (a 50,000-group pilot with the same seed's first chunks gave 1.3470, 1.5085, 1.6071, 1.3471, 1.6938, all within that error).
- V/Var(y) uses Var(y) of the separate reference sample; the pooled fresh variance is 16.52 to 16.53, one standard error higher. Using it instead would lower the ratios by 0.2% of their value.
- "without M_t" rise: 0.0003 ± 0.0002 is not distinguishable from zero by this run alone; the direct test shows it is positive but below 0.0009.
- Truncated draws are clipped to the next float below the bound, which is what makes check (a) exact; this affects draws with probability of order 10⁻¹³ and nothing measurable.

FILES
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v3_triples_exact\triples_exact.py (main script; `python -B triples_exact.py 400000`, 7 min 16 s locally)
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v3_triples_exact\triples_exact.txt (its output, the 400,000-group run)
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v3_triples_exact\check_extra.py (law test without the network and the new-maximum test; 3 min 17 s)
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v3_triples_exact\check_extra.txt
No file under mode-runner/ outside this folder was opened; nothing was written under reverse-engineered-networks/.