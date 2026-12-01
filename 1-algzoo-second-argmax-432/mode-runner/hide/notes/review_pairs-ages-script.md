ADVERSARIAL REVIEW of runner_pairs_ages.py (resample, groups, main) — result: NOT REFUTED. All eight sampler variants confirmed; no bug found. Four doubtful points on the table's side columns and on reading it (section 5).

Notation: F = cdf of one input, f = its density, M' = M_{t-1}, S' = S_{t-1}, x = x_t, aM etc. = ages at step t, y = ζ_runner / w₄. Lines refer to c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\runner_pairs_ages.py.

## 1. Verdicts (pair × fix_t)

| pair | fix_t = False (set ii) | fix_t = True (set iii) |
|---|---|---|
| (M_t, S_t) | CONFIRMED | CONFIRMED |
| (M_t, S_{t-1}) | CONFIRMED | CONFIRMED |
| (M_{t-1}, S_t) | CONFIRMED | CONFIRMED |
| (M_{t-1}, S_{t-1}) | CONFIRMED | CONFIRMED |

One line each (the same three kinds of evidence for every pair):
- (M_t, S_t): my density (1/8)·f(M)·f(S)·F(S)^(t−1), t ≥ max(aM, aS), equals line 70. Brute force at 3 normal + 1 uniform targets (old/old, new maximum, new runner-up) agrees. Sampler-free V: 0.5699 against the lead's 0.5728 (ii), 0.5469 against 0.5474 (iii).
- (M_t, S_{t-1}): aM = 0 ⇔ new maximum: (1/8)·f(M)·f(S')·(t−1)·(F(M) − F(S'))·F(S')^(t−2), t ≥ aS'; M' between S' and M_t at a uniform prefix place other than S'. aM ≥ 1: M' = M_t, (1/8)·f(M)·f(S')·F(M)·F(S')^(t−2), t ≥ max(aM, aS'), x anywhere below M_t. Equals lines 78–82. Brute force at 5 normal + 2 uniform targets agrees. Sampler-free V: 1.4061 against 1.4108, 1.3534 against 1.3564.
- (M_{t-1}, S_t): S_t = M' (same input, aS = aM') ⇔ new maximum: (1/8)·f(M')·(1 − F(M'))·F(M')^(t−1), t ≥ aM', x anywhere above M'. Otherwise M_t = M' and it is the first pair's distribution. Equals line 76. Brute force at 3 normal + 3 uniform targets agrees. Sampler-free V: 0.5703 against 0.5722, 0.5468 against 0.5471.
- (M_{t-1}, S_{t-1}): (1/8)·f(M')·f(S')·F(S')^(t−2), t ≥ max(aM', aS'), x any input. Equals line 74. Brute force at 2 normal + 1 uniform targets agrees. Sampler-free V: 1.1815 against 1.1793, 1.1723 against 1.1673.

For fix_t = True the only change is line 57 (the state's own t); the fill is the same. It was tested separately at every target with t held at its most frequent step, and cell by cell (section 3).

## 2. Derivation against the code

- Which case is revealed: line 69 takes the branch from s["case"] == 2. For (M', S_t) the fixed quantities give it as S_t = M'; for (M_t, S') as aM = 0. Both hold almost surely, so the branch is a function of the fixed quantities.
- Powers of F and counting factors: lines 70, 74, 76, 78, 81 match the densities above, including coef = TT − 1 on line 78.
- Lower limit of t: `TT >= oldest` on line 58 with max(aM, aS), max(aM', aS'), aM', aS', max(aM', aS'). Correct.
- Truncations: M' ∈ (S', M_t) on line 79; x < M_t on line 81; x > M' on line 76; all other inputs below the cut. Correct.
- Place of a free M': `draw_ages(rng, 1, t, aSp)[1]` is uniform on ages 1..t without aS'. Correct.
- No leak of unfixed quantities: line 70 reads s["M"], s["aM"] for (M', S_t), and line 81 reads s["aMp"] for (M_t, S'). In those branches they equal the fixed quantities. Tested: with NaN and arbitrary ages, case and t in every unfixed entry of a one-row dictionary, the output was finite and bit-identical for two different sets of garbage at all 20 targets.
- `step` (lines 54–59): the cumulative-sum draw is right, including leading zero weights and F⁰.

## 3. Brute force

Natural states (t uniform on 2..9), kept if the two ages equal the target and both values lie within δ. "natural" = mean and sd of y after a local linear fit in the two values; "resample" = the lead's resample() on a one-row target, K = 300,000. z = (resample − natural) / s.e.

Normal inputs, 1.4·10⁹ natural states (two seeds), δ = 0.025:

| target (values; ages) | n | mean y: natural | resample | z | sd y: natural | resample | z | t fixed at: n | mean: natural | resample | z | sd: natural | resample | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (M_t, S_t) = (1.2, 0.6); (3, 1) | 48,575 | 4.7829 ± 0.0029 | 4.7826 | −0.11 | 0.6403 ± 0.0019 | 0.6419 | +0.77 | 3: 14,873 | 4.5691 ± 0.0042 | 4.5674 | −0.40 | 0.5103 | 0.5123 | +0.65 |
| (M_t, S_t) = (1.0, 0.3); (0, 2), new maximum | 63,905 | 1.9659 ± 0.0008 | 1.9659 | 0.00 | 0.1691 ± 0.0007 | 0.1685 | −0.78 | 2: 24,989 | 1.9426 ± 0.0005 | 1.9426 | +0.09 | 0.0834 | 0.0844 | +2.24 |
| (M_t, S_t) = (1.5, 0.9); (2, 0), new runner-up | 54,010 | 7.0164 ± 0.0033 | 7.0120 | −1.23 | 0.7594 ± 0.0025 | 0.7573 | −0.76 | 2: 12,392 | 6.5659 ± 0.0026 | 6.5674 | +0.54 | 0.2882 | 0.2922 | +2.04 |
| (M_t, S') = (1.3, 0.4); (0, 2) | 50,180 | 4.9857 ± 0.0082 | 4.9849 | −0.09 | 1.8243 ± 0.0054 | 1.8203 | −0.68 | 3: 9,127 | 5.5897 ± 0.0176 | 5.5912 | +0.08 | 1.6851 | 1.6763 | −0.70 |
| (M_t, S') = (1.0, 0.0); (0, 1) | 56,524 | 2.6633 ± 0.0083 | 2.6517 | −1.28 | 1.9800 ± 0.0042 | 1.9789 | −0.25 | 3: 7,302 | 3.1230 ± 0.0227 | 3.1018 | −0.92 | 1.9393 | 1.9327 | −0.41 |
| (M_t, S') = (1.6, 1.0); (0, 1) | 20,821 | 7.8658 ± 0.0167 | 7.8722 | +0.37 | 2.4003 ± 0.0147 | 2.3811 | −1.26 | 7: 3,122 | 7.2249 ± 0.0512 | 7.2172 | −0.15 | 2.8624 | 2.8188 | −1.20 |
| (M_t, S') = (1.3, 0.5); (2, 4), M_t old | 32,772 | 6.1168 ± 0.0041 | 6.1152 | −0.38 | 0.7292 ± 0.0056 | 0.7271 | −0.35 | 4: 11,425 | 6.1114 ± 0.0068 | 6.1086 | −0.41 | 0.7202 | 0.7169 | −0.64 |
| (M_t, S') = (1.0, 0.2); (1, 3), M_t old | 46,758 | 2.4893 ± 0.0043 | 2.4909 | +0.35 | 0.9228 ± 0.0041 | 0.9236 | +0.17 | 3: 20,194 | 2.4942 ± 0.0065 | 2.4918 | −0.36 | 0.9225 | 0.9154 | −1.46 |
| (M', S_t) = (0.8, 0.8); (2, 2), new maximum | 1,699,758 | 5.5980 ± 0.0004 | 5.5979 | −0.10 | 0.5094 ± 0.0003 | 0.5100 | +0.73 | 2: 423,632 | 5.3108 ± 0.0004 | 5.3104 | −0.75 | 0.2222 | 0.2222 | 0.00 |
| (M', S_t) = (1.2, 0.5); (3, 0), S_t = x_t | 42,813 | 4.6671 ± 0.0020 | 4.6669 | −0.10 | 0.4007 ± 0.0014 | 0.4016 | +0.61 | 3: 14,295 | 4.5802 ± 0.0030 | 4.5779 | −0.74 | 0.3557 | 0.3523 | −1.59 |
| (M', S_t) = (1.2, 0.5); (1, 4), S_t old | 28,415 | 4.2983 ± 0.0018 | 4.2987 | +0.22 | 0.2757 ± 0.0010 | 0.2764 | +0.73 | 4: 9,927 | 4.2577 ± 0.0026 | 4.2526 | −1.93 | 0.2587 | 0.2582 | −0.27 |
| (M', S') = (1.2, 0.8); (1, 2) | 98,957 | 6.6390 ± 0.0023 | 6.6409 | +0.73 | 0.7080 ± 0.0021 | 0.7104 | +1.01 | 2: 24,851 | 6.4718 ± 0.0037 | 6.4707 | −0.29 | 0.5907 | 0.5888 | −0.67 |
| (M', S') = (0.9, 0.3); (4, 2) | 41,664 | 4.1489 ± 0.0048 | 4.1393 | −1.86 | 0.9829 ± 0.0023 | 0.9802 | −1.06 | 4: 16,930 | 4.1381 ± 0.0076 | 4.1211 | −2.17 | 0.9885 | 0.9821 | −1.18 |

Of these 52 z values, 3 exceed 2, none exceeds 3; the largest is 2.24 and the rms is 0.93.

Uniform inputs, 7·10⁸ natural states, δ = 0.02:

| target | n | mean y: natural | resample | z | sd y: natural | resample | z | t fixed: z mean | z sd |
|---|---|---|---|---|---|---|---|---|---|
| (M_t, S_t) = (0.6, 0.2); (2, 0) | 51,875 | 1.7748 ± 0.0011 | 1.7750 | +0.17 | 0.2340 ± 0.0010 | 0.2344 | +0.37 | −0.19 | +1.80 |
| (M_t, S') = (0.7, 0.3); (0, 1) | 50,501 | 3.0199 ± 0.0051 | 3.0243 | +0.80 | 1.1544 ± 0.0042 | 1.1537 | −0.15 | −0.56 | +1.11 |
| (M_t, S') = (0.6, 0.1); (3, 1) | 33,846 | 1.8064 ± 0.0041 | 1.8069 | +0.12 | 0.7548 ± 0.0038 | 0.7526 | −0.55 | −0.78 | −1.33 |
| (M', S_t) = (0.4, 0.4); (2, 2), new maximum | 1,154,070 | 2.7373 ± 0.0002 | 2.7380 | +1.57 | 0.2374 ± 0.0002 | 0.2375 | +0.22 | 0.00 | +0.42 |
| (M', S_t) = (0.6, 0.2); (1, 3) | 30,586 | 1.6591 ± 0.0009 | 1.6583 | −0.87 | 0.1362 ± 0.0007 | 0.1363 | +0.14 | +0.39 | +0.92 |
| (M', S') = (0.5, 0.1); (2, 3) | 42,166 | 2.2098 ± 0.0039 | 2.2119 | +0.51 | 0.7902 ± 0.0016 | 0.7915 | +0.76 | +0.85 | +0.39 |
| (M', S_t) = (0.6, 0.0); (1, 3), at the kink S_t = 0 | 17,433 | 0.5138 ± 0.0005 | 0.4997 | −27.7 | 0.0455 | 0.0375 | −25.3 | −47.5 | −18.2 |

The last row is a tolerance effect of my target, not an error of the sampler. Around S_t = 0 the mean of y bends from slope about 0.7 to about 5.6 within −0.02..0.005, so a line through the window is biased. The natural mean moves toward the resample value as δ shrinks (0.5427, 0.5154, 0.5047 at δ = 0.04, 0.02, 0.01 against 0.4997). In ten thin bins of S_t between −0.04 and 0.04, natural and resample (at the bin centre) agree with |z| ≤ 1.28 for the mean; for example S_t ∈ (−0.0025, 0): 0.4939 ± 0.0008 against 0.4940, and (0, 0.0025): 0.5041 ± 0.0008 against 0.5035.

Other comparisons at the same targets:
- P(t): chi² of the natural counts against my formula has p ≥ 0.033 over 33 target-runs; resample against the formula p ≥ 0.019 (one fixed-seed sample per target).
- The factor t − 1, target (M_t, S') = (1.6, 1.0), ages (0, 1), t = 2..9: natural 0.057 0.100 0.121 0.139 0.141 0.150 0.146 0.145; resample 0.058 0.098 0.125 0.139 0.146 0.149 0.147 0.139; formula 0.059 0.098 0.124 0.139 0.147 0.148 0.145 0.140. Without the factor it would be 0.212 0.178 0.150 0.126 0.106 0.089 0.075 0.063.
- Case shares (below, new runner-up, new maximum), natural against resample: 0.764/0.236/0 against 0.766/0.234/0; 0.689/0.311/0 against 0.689/0.311/0; 0.789/0.097/0.114 against 0.788/0.097/0.116; 0.611/0.201/0.188 against 0.616/0.199/0.184.
- Tolerance-free test: resample() fed with the kept natural states themselves (K = 8, both fix_t) reproduces their distribution: paired |z| ≤ 2.57 for y, y², t, x_t, the third-largest value and the new-maximum share; KS p of y ≥ 0.035.
- Fixed quantities recomputed with my own code: largest change 0 everywhere.

Sampler-free estimate of V (nearest neighbours): each natural state is paired with the nearest other state that has the same two ages (and t), nearest in the plane of the two values; V ≈ E[(y_i − y_j)²] / 2.

| pair | set | lead, normal | nearest neighbour (21M states) | lead, uniform | nearest neighbour (14M states) |
|---|---|---|---|---|---|
| M_t, S_t | ages | 0.5728 ± 0.0033 | 0.5699 | 0.2416 ± 0.0013 | 0.2423 |
| M_t, S_t | ages, t | 0.5474 ± 0.0033 | 0.5469 | 0.2312 ± 0.0012 | 0.2314 |
| M_t, S_{t-1} | ages | 1.4108 ± 0.0052 | 1.4061 | 0.5319 ± 0.0018 | 0.5334 |
| M_t, S_{t-1} | ages, t | 1.3564 ± 0.0050 | 1.3534 | 0.5121 ± 0.0017 | 0.5143 |
| M_{t-1}, S_t | ages | 0.5722 ± 0.0033 | 0.5703 | 0.2421 ± 0.0013 | 0.2425 |
| M_{t-1}, S_t | ages, t | 0.5471 ± 0.0032 | 0.5468 | 0.2312 ± 0.0012 | 0.2318 |
| M_{t-1}, S_{t-1} | ages | 1.1793 ± 0.0036 | 1.1815 | 0.4495 ± 0.0013 | 0.4510 |
| M_{t-1}, S_{t-1} | ages, t | 1.1673 ± 0.0036 | 1.1723 | 0.4444 ± 0.0013 | 0.4467 |

The nearest-neighbour s.e. is 0.0005–0.0010 (normal) and 0.0003–0.0004 (uniform); the distance bias is negligible (k = 1 to 8 change the value by under 0.004).

Cell by cell (one cell = one combination of the two ages, or of ages and t; lead's sampler on 400,000 states against nearest neighbours on 14M): 1,513 cells per distribution. Normal: rms z 0.90–1.09, largest 2.98. Uniform: rms 0.97–1.08, three cells at 3.09–3.30 (about 4 expected by chance); rerun with fresh states, they give z = −0.28, −0.25, +0.26. So there is no error hidden in rare configurations such as old ages or late steps.

## 4. groups() and main()

- Estimator (line 95: unbiased variance in each group, averaged): correct. With my own states, quantities, y and estimator, and only resample() from the lead (100,000 groups, K = 16), I get for normal 0.5732, 0.5484, 1.4139, 1.3565, 0.5724, 0.5503, 1.1868, 1.1794 (s.e. 0.005–0.008) and for uniform 0.2425, 0.2327, 0.5326, 0.5134, 0.2438, 0.2337, 0.4523, 0.4461. All agree with the lead's table.
- y: my own eigen-decomposition (eigenvalue 0.97349, l·W[o,4] = 1) matches the lead's y_final to 10⁻⁹, also against a run without zero padding.
- The lead's files: normal has 103 z values, 9 above 2, none above 3, 'between + V' 16.50–16.54 against 16.5375; uniform has none above 2, 5.114–5.118 against 5.1131. The small version (`normal 20000`) runs and writes nothing into the read-only folder.
- Ratio column: the sub-population (pair's runner-up value > 0, lines 125–126) is a function of the fixed quantities in all three sets, so numerator and denominator refer to the same states. The comparison is legitimate.

## 5. Bugs and doubtful points

No bug in resample(), groups() or main().

1. **Lines 101–108, 135, 137: the two self-checks cannot detect a leak.** Both "largest abs z" and "between + V" pass for any sampler that conditions on more than stated (for example one that keeps x_t), and that is the error that would make V too small. They only show that the sampler leaves the natural distribution unchanged. The garbage test and the sampler-free estimates above close this gap. Also "by chance about 5" on line 137 assumes independent z values; they share the 200,000 natural states.
2. **Lines 96, 125–126, 135: the ratio column has no s.e. and is heavy-tailed.** y does not go to 0 with M_t: for x = (−1, ε, −0.5, ε/2, −0.8), y = 3.50, 0.24, −0.095, −0.123 at ε = 1, 0.1, 0.01, 0.001. So E[(y/M_t)²] diverges logarithmically; it is 644 for M_t < 0.03 against 25–26 for M_t > 0.3.
   - Denominator: stable in practice (3.56–3.58 between quarters of 4M states).
   - Numerator: s.e. about 1% with M_t fixed, larger without. For (M_{t-1}, S_t) with ages one of my runs gave 0.185 ± 0.025, where the lead has 0.157 and my other runs 0.155 and 0.159; one group with S_t = 0.001 carried the difference.
   - My replicates differ from the lead's entries by up to 3.5%. Quote the column to two digits.
   - The denominators differ between pairs (3.60 for S_t > 0, 3.14 for S_{t-1} > 0), so the column is not like for like across pairs.
3. **Line 134: the three case columns are means of Var(y | fixed) over groups whose seed state is in that case.** That is a variance within the case only where the fixed quantities reveal it: (M_t, S_t) and (M_{t-1}, S_t) with ages (all three columns), and "new maximum" for (M_t, S_{t-1}) with ages. For the "nothing" rows, for below / new runner-up of (M_t, S_{t-1}), and for all of (M_{t-1}, S_{t-1}), the groups mix cases (for example 0.651 for "new maximum" of (M_{t-1}, S_{t-1}) with ages).
4. **Line 143: seeds 0 and 5 are those of runner_subsets.py.** The 200,000 seed states are the same, so the "nothing" rows are not an independent replication of the earlier 2.17, 2.20, 1.61, 2.00, and all twelve rows of a table move together. For uniform all eight lead values are 0.0002–0.0023 below the nearest-neighbour ones, each within 1.7 s.e.

Minor: line 8 of the docstring says "no counting factor", and line 16 then has one (t − 1). The text is consistent; only the wording could mislead.

## 6. Could conclusions from the lead's table be wrong?

The V columns are right for both distributions and both settings of t. Three readings need care:

- **"When they arrived" is taken as age, not arrival step.** With t free that is a different set from the arrival steps t − age. Nearest-neighbour estimates (normal, 7M states):

  | pair | ages, t free | arrival steps, t free | with t (same set either way) |
  |---|---|---|---|
  | M_t, S_t | 0.571 | 1.239 | 0.548 |
  | M_t, S_{t-1} | 1.407 | 1.686 | 1.359 |
  | M_{t-1}, S_t | 0.572 | 1.051 | 0.549 |
  | M_{t-1}, S_{t-1} | 1.185 | 1.483 | 1.175 |

  State which reading set (ii) uses. Set (iii) is unambiguous.
- **(M_t, S_t) with ages ≈ (M_{t-1}, S_t) with ages (0.573 against 0.572) is close to a tautology.** Outside new maxima the two sets are identical: same code path, and the "below" and "new runner-up" columns (0.391 / 0.392, 0.824 / 0.817) are two estimates of one number. At a new maximum they differ only in whether the value of x_t = M_t is known (0.976 against 0.978). The table supports "the size of a new maximum does not matter at its own step", not "M_{t-1} is as good as M_t" in general.
- **The 4.0 at new maxima for (M_t, S_{t-1}) with ages is real** (brute-force sd 1.82–2.40 at three such targets). It comes from M_{t-1}, the new S_t, being unknown there. Compare it only with other case columns where the case is revealed (point 3).

The ratio column supports statements at two digits only (point 2).

## Files

All in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v7_pairs_ages_review\ (.py and .txt only; nothing else was edited):
- v7_lib.py — my own y, state quantities, targets, P(t) formula, self-check
- v7_brute.py, v7_pool.py → v7_brute_normal.txt, v7_brute_normal_rep.txt, v7_brute_uniform.txt, v7_brute_normal_pooled.txt, v7_brute_uniform_pooled.txt
- v7_kink.py, v7_kink2.py → v7_kink.txt, v7_kink2.txt
- v7_nn.py → v7_nn_normal.txt, v7_nn_uniform.txt
- v7_cells.py, v7_cells_recheck.py → v7_cells_normal.txt, v7_cells_uniform.txt, v7_cells_recheck_uniform.txt
- v7_table.py → v7_table_normal.txt, v7_table_uniform.txt
- v7_ratio_se.py, v7_ratio_tail.py → v7_ratio_se_normal.txt, v7_ratio_tail.txt
- v7_positions.py → v7_positions_normal.txt
- lead_small_normal.txt — the lead's small run

Each run took under 10 minutes. In v7_brute_*_pooled.txt the P(t) columns are rebuilt from 3-decimal shares; use the single-run files for chi² of P(t).