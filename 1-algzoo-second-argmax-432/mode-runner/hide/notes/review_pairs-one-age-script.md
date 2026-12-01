ADVERSARIAL REVIEW of mode-runner/hide/runner_pairs_one_age.py (function resample)

RESULT IN ONE LINE: I could not refute it. All eight (pair, which age) combinations are CONFIRMED for both settings of fix_t, by derivation, by brute force and by an exact stratified test that rejects eleven deliberately broken copies. The lead's 32 values of V are reproduced by a second estimator. Two reading caveats (case columns, ratio column) are at the end.

Notation: F = cdf of one input, f = its density. M' = M_(t−1), S' = S_(t−1). "Fresh state" = a state drawn by resample. "Free age" = the age of the pair that is not fixed. Case = what x_t is: below S', new runner-up, or new maximum.

AGE DEFINITIONS (as the code has them, checked in describe() of runner_given_four.py lines 62–72 and states() of runner_pairs_ages.py lines 38–41)
- All four ages are counted back from the current step t: x_(t−a) has age a, x_t has age 0.
- age of M_t, age of S_t: place of the largest and second largest of x_0..x_t; range 0..t.
- age of M_(t−1), age of S_(t−1): place of the largest and second largest of x_0..x_(t−1), still counted from step t; range 1..t.
- Forced coincidences: x_t new maximum ⇒ age of M_t = 0 and S_t is the same input as M_(t−1) (same age). x_t not a new maximum ⇒ M_t and M_(t−1) are the same input. x_t new runner-up ⇒ age of S_t = 0. x_t below S_(t−1) ⇒ S_t and S_(t−1) are the same input.
- The docstring (lines 8–10) says the same.

1. DERIVATION against the code. State density is (1/8)·∏ f(x_i), t uniform on 2..9; everything not depending on t cancels in P(t).

| combination | what the fixed age reveals | my P(t), on t ≥ max(2, fixed age) | code line | verdict t free | verdict t fixed |
|---|---|---|---|---|---|
| (M_t, S_t), age of M_t | age 0 ⇔ new maximum; no separate branch needed | t·F(S_t)^(t−1); S_t uniform on the t other places of 0..t | 76–77, 80 | CONFIRMED | CONFIRMED |
| (M_t, S_t), age of S_t | age 0 ⇔ new runner-up | t·F(S_t)^(t−1); M_t uniform on the t other places | 76–77, 80 | CONFIRMED | CONFIRMED |
| (M', S'), age of M' | nothing; x_t is any input | (t−1)·F(S')^(t−2); S' uniform on the t−1 other earlier places | 82–84 | CONFIRMED | CONFIRMED |
| (M', S'), age of S' | nothing | (t−1)·F(S')^(t−2) | 82–84 | CONFIRMED | CONFIRMED |
| (M', S_t), age of M' | S_t = M' in value ⇔ new maximum (one input). Else M_t = M' at that age | equal: F(M')^(t−1), x_t above M'. Else t·F(S_t)^(t−1), S_t on the t other places | 86, 88 | CONFIRMED | CONFIRMED |
| (M', S_t), age of S_t | equal: as above. Age 0 ⇔ new runner-up; age ≥ 1 ⇔ x_t below S' | age 0: t·F(S_t)^(t−1), M' on any of the t earlier places. Age ≥ 1: (t−1)·F(S_t)^(t−1), M' on the t−1 other earlier places | 86, 89–90 | CONFIRMED | CONFIRMED |
| (M_t, S'), age of M_t | age 0 ⇔ new maximum | age 0: t(t−1)·F(S')^(t−2), t ≥ 2, S' and M' ∈ (S', M_t) on two different earlier places. Age ≥ 1: (t−1)·F(S')^(t−2), x_t below M_t | 93–97 | CONFIRMED | CONFIRMED |
| (M_t, S'), age of S' | nothing | (t−1)·F(S')^(t−2); odds "M_t was there, x_t below it" : "x_t = M_t, M' ∈ (S', M_t)" = F(M_t) : F(M_t) − F(S') | 98–100 | CONFIRMED | CONFIRMED |

Why each is confirmed: formula and code agree term by term, and the tests of sections 2–3 pass. With t fixed the code differs only in step() returning the state's own t (line 55–56), so the same derivation applies given t.

Other points of item 1:
- Lower limit of t: step() line 57 masks TT < oldest, and `oldest` is the fixed age in every call (np.full(n, 2) for M_t at age 0). Correct.
- other() line 60–62: uniform on lo..t without `taken`; when taken < lo (S_t at age 0 with lo = 1) it is uniform on all of lo..t. Correct. `taken` > t cannot occur in a used branch because step() enforces t ≥ fixed age.
- Truncation ranges: fill cut is S_t, S' or M' as required; between() is on (S', M_t); below(M_t) for x_t; above(M') for a new maximum. Correct.
- Branch choice by new_max = (case == 2), line 72: used only for (M', S_t) (⇔ S_t = M' in value) and (M_t, S') with the age of M_t (⇔ that age is 0). Both are functions of the fixed quantities. Correct.
- Over-conditioning: the used branches read only fixed quantities or ones they determine (window(True) on line 88 reads M and aM, which equal M' and its age there).
- Power of F: only its slope in t matters. F^(t−1) and F^(t−2) give the same P(t); a copy with that change passes my test, as it must.

2. BRUTE FORCE (v9_brute.py, 400 million natural states per input distribution, own code for y, quantities and states)
Method: keep natural states with exactly the target age, both values within the tolerance, and the same equality S_t = M' as the target. Compare with resample on a one-row dictionary (K = 400,000). The quantities that are not fixed are filled with arbitrary numbers in two different ways; resample must give the same result for both.
Columns: z = (mean y brute − mean y resample)/s.e. at tolerances 0.05 / 0.02 / 0.01; p = two-sample chi-square p for the counts of t, of the free age, of the case ("–" = only one value possible); "t fixed" = largest |z| over the single steps (brute at 0.02 against resample with fix_t); "seeded" = z of resample applied to the kept natural states themselves (exact, no tolerance effect), t free / t fixed.

Normal inputs, n and means at tolerance 0.02:
| target | n brute | mean y brute | resample | z 0.05 / 0.02 / 0.01 | sd y brute | resample | p(t) | p(free age) | p(case) | t fixed: max abs z | seeded z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M_t=1.2, S_t=0.6, age M_t=0 | 50,623 | 3.6308 | 3.6325 | +3.69 / −0.33 / −0.40 | 1.078 | 1.065 | 0.33 | 0.56 | – | 2.16 | −1.94 / −1.34 |
| M_t=1.2, S_t=0.6, age M_t=3 | 42,937 | 5.5860 | 5.5860 | +3.97 / −0.00 / −1.06 | 0.725 | 0.721 | 0.88 | 0.75 | 0.17 | 1.48 | +0.25 / −1.42 |
| M_t=0.8, S_t=−0.1, age M_t=1 | 22,222 | 0.6055 | 0.6051 | −0.78 / +0.40 / −0.06 | 0.139 | 0.139 | 0.78 | 0.73 | 0.57 | 2.02 | −0.56 / +0.69 |
| M_t=1.2, S_t=0.6, age S_t=0 | 50,644 | 4.5532 | 4.5522 | +2.41 / +0.24 / −0.04 | 0.889 | 0.887 | 0.91 | 0.34 | – | 1.43 | +1.65 / +1.39 |
| M_t=1.2, S_t=0.6, age S_t=4 | 34,489 | 5.4021 | 5.4032 | +3.19 / −0.22 / −0.85 | 0.882 | 0.879 | 0.08 | 0.41 | 0.39 | 2.25 | −0.46 / −0.64 |
| M_t=1.5, S_t=0.2, age S_t=1 | 18,060 | 2.9820 | 2.9861 | −0.31 / −0.39 / +0.73 | 1.377 | 1.378 | 0.43 | 0.29 | 0.87 | 1.33 | +0.74 / +0.71 |
| M'=1.2, S'=0.6, age M'=1 | 51,818 | 5.0896 | 5.0885 | +0.39 / +0.18 / +1.10 | 1.317 | 1.320 | 0.11 | 0.16 | 0.98 | 1.12 | +2.10 / +1.80 |
| M'=1.0, S'=0.3, age M'=5 | 21,149 | 3.5523 | 3.5485 | +8.90 / +1.29 / +0.04 | 0.417 | 0.415 | 0.55 | 0.21 | 0.61 | 1.89 | +0.59 / −0.76 |
| M'=1.2, S'=0.6, age S'=1 | 52,039 | 5.4121 | 5.4116 | +1.17 / +0.08 / +0.14 | 1.409 | 1.398 | 0.54 | 0.03 | 0.28 | 2.11 | −1.39 / −0.27 |
| M'=1.0, S'=0.3, age S'=6 | 14,291 | 3.7563 | 3.7608 | +2.00 / −0.40 / +0.76 | 1.335 | 1.340 | 0.10 | 0.59 | 0.66 | 1.05 | +0.30 / +0.13 |
| M'=S_t=1.0, age M'=2 | 304,971 | 7.0769 | 7.0787 | −7.55 / −1.16 / −0.67 | 0.651 | 0.646 | 0.89 | – | – | 2.49 | +0.95 / +0.20 |
| M'=1.2, S_t=0.6, age M'=1 | 50,287 | 4.4238 | 4.4224 | +2.13 / +0.32 / +1.72 | 0.899 | 0.894 | 0.42 | 0.25 | 0.58 | 2.41 | +0.90 / +1.76 |
| M'=1.2, S_t=0.6, age M'=4 | 34,506 | 5.6679 | 5.6700 | +2.74 / −0.70 / −0.50 | 0.544 | 0.534 | 0.71 | 0.24 | 0.06 | 1.85 | +1.83 / +1.37 |
| M'=S_t=1.0, age S_t=3 | 240,070 | 7.4725 | 7.4726 | −6.22 / −0.10 / −0.23 | 0.591 | 0.583 | 0.08 | – | – | 1.57 | −0.01 / −1.35 |
| M'=1.2, S_t=0.6, age S_t=0 | 50,644 | 4.5532 | 4.5524 | +2.31 / +0.19 / −0.07 | 0.889 | 0.887 | 0.73 | 0.56 | – | 1.87 | +1.31 / +2.03 |
| M'=1.2, S_t=0.6, age S_t=2 | 37,797 | 5.6336 | 5.6339 | +3.92 / −0.07 / +0.82 | 0.634 | 0.629 | 0.49 | 0.86 | – | 1.60 | −1.36 / −1.26 |
| M'=1.0, S_t=0.3, age S_t=5 | 13,072 | 3.3857 | 3.3805 | +5.93 / +1.07 / +1.45 | 0.547 | 0.542 | 0.05 | 0.98 | – | 2.37 | +0.43 / +0.87 |
| M_t=1.5, S'=0.5, age M_t=0 | 38,374 | 5.5795 | 5.5799 | −0.19 / −0.03 / +0.93 | 2.095 | 2.106 | 0.83 | 0.05 | – | 2.27 | +0.13 / +0.44 |
| M_t=1.5, S'=0.5, age M_t=1 | 29,009 | 4.7491 | 4.7472 | +0.49 / +0.24 / −1.41 | 1.249 | 1.251 | 0.16 | 0.43 | 0.38 | 1.66 | +1.89 / +1.25 |
| M_t=1.2, S'=0.6, age M_t=4 | 34,611 | 6.0144 | 6.0086 | +2.58 / +1.49 / +0.09 | 0.706 | 0.696 | 0.77 | 0.56 | 0.07 | 2.23 | +0.77 / +0.29 |
| M_t=1.5, S'=0.5, age S'=1 | 36,910 | 5.4700 | 5.4557 | +1.67 / +1.66 / +1.12 | 1.590 | 1.605 | 0.37 | 0.55 | 0.48 | 2.44 | −0.99 / −1.36 |
| M_t=1.2, S'=0.6, age S'=3 | 48,539 | 5.7329 | 5.7381 | −2.36 / −1.22 / −0.17 | 0.893 | 0.889 | 0.45 | 0.73 | 0.62 | 1.18 | +3.39 / +2.17 |
| M_t=1.0, S'=0.8, age S'=2 | 66,787 | 6.6678 | 6.6646 | +1.31 / +1.13 / −0.27 | 0.686 | 0.681 | 0.69 | 0.92 | 0.73 | 1.75 | −0.76 / −0.14 |

- Tolerance effects: the large z at 0.05 (up to +8.9) vanish at 0.02 and 0.01. The sd of y is inflated by the tolerance where the conditional sd is small (ratio up to 1.44 at t = 2 with sd 0.07).
- Summary, normal: 443 z values, 21 above 2 and 2 above 3 (by chance 20 and 1.2); 426 chi-square p-values, 3 below 0.01 (by chance 4.3), smallest 0.003.
- Summary, uniform (same 23 targets at the same quantiles, tolerances 0.025 / 0.01 / 0.005): 441 z values, 21 above 2 and 2 above 3; 424 p-values, 5 below 0.01 (by chance 4.2), smallest 0.001. Full table in v9_compact.txt.
- Fixed quantities of all fresh states (values, fixed age, t when fixed, the equality S_t = M'): largest deviation 0 in both runs.
- Two fillings of the unfixed quantities agree in all 46 targets, apart from the one line below.
- Example of the odds: for M_t = 1.0, S' = 0.8 the formula gives P(new maximum) = (F(1.0) − F(0.8))/(2F(1.0) − F(0.8)) = 0.0595; brute force 0.059–0.062, resample 0.060.

Outliers I followed up (all turned out to be chance):
- Uniform, M' = S_t = 0.68, age of S_t = 3: p(t) < 0.0005 between the two fillings and 0.001 against brute force. Rerun with K = 4,000,000, three times per filling, against the exact P(t) ∝ F^(t−1): p = 0.28–0.86 (v9_step_check.txt). The same file checks P(t) of all 46 targets against my own formulas with K = 2,000,000: largest difference 0.0007, smallest p 0.06.
- Seeded z = +3.39 (normal, M_t = 1.2, S' = 0.6, age S' = 3) and +3.54 (uniform, M_t = 0.87, S' = 0.38, age M_t = 1): on 300 million new natural states with all kept states and K = 8 they are +1.36 and −0.55 (v9_seeded_*.txt).
- Uniform, M_t = 0.77, S_t = 0.45, age M_t = 0: z = +2.66 at the middle tolerance, not shrinking. Seeded test on 1.21 million states: fresh − natural = −0.0003, z = −0.44 (v9_seeded_uniform_MtSt.txt).

3. EXACT TESTS WITHOUT TOLERANCE
(a) v9_tables.py: 3 million natural states, one fresh state each. Inside strata defined by fixed quantities only (fixed age × quartile of the runner-up value × half of the maximum value × equality flag × t when fixed), natural and fresh states must have the same distribution. Chi-square for t, free age, case and the joint cell; paired z for y and y².
- Lead's resample, 16 rows: normal 86 p-values, smallest 0.0014, 2 below 0.01; replicate with another seed smallest 0.0074, and the 0.0014 cell became 0.16; uniform smallest 0.0027, 1 below 0.01. Bonferroni 5% level is 0.0006. Fixed quantities unchanged (0).
- Eleven broken copies are all rejected with p < 10⁻⁵⁰: counting factor t instead of (t or t−1); factor 1 instead of t(t−1), of t−1 and of t; factor t in the one-input branch; power t/2; odds 1 : 1; other() excluding a wrong age; lower limit of t ignored.
(b) v9_big.py: 16 million natural states (normal), d = y fresh − y natural, all 16 rows. Mean d between −0.0002 and +0.0007 with s.e. 0.0004–0.0005, largest |z| 1.85; per fixed age the largest |z| is 2.35. I ran this because the lead's normal table has 12 of 150 |z| above 2 (largest 2.89, on y and on the age of M') and one of my 3-million runs showed +2.5 in the same rows. A real shift of that size would give z ≈ +5.6 here, so it was a fluctuation of the shared natural sample (the z of different rows are correlated).
(c) v9_V.py: V recomputed as E[(y fresh − y natural)²]/2 on 2 million other states with my own y and quantities. All 16 rows agree with the lead's file for both distributions: largest |z| 1.92 (normal), 1.48 (uniform).

4. OUTPUT AND LABELS
- "python -B runner_pairs_one_age.py normal 20000" runs cleanly (copy: lead_small_normal.txt). Line 120 gives "age of <first name>" for which = "M" and "age of <second name>" for "S"; line 122 fixes (kM, kS, that age[, t]). Labels match what resample holds.
- Cells that must be equal are equal in runner_pairs_one_age_normal.txt: (M_t, S_t | age M_t) and (M', S_t | age M') where x_t is not a new maximum: 1.254 / 1.258 and 0.916 / 0.924; (M', S_t) at a new maximum for either age: 0.974 / 0.979; (M_t, S_t | age S_t) and (M', S_t | age S_t) at a new runner-up: 1.403 / 1.409. Every one-age V lies between the values-only V and the both-ages V.

5. BUGS AND DOUBTFUL POINTS
No bug found in resample. Points to know:
- runner_pairs_one_age.py line 125 (case columns). A cell is the mean of Var(y | fixed) over groups whose natural state is in that case; the group itself mixes cases unless the fixed set determines the case. Determined cells: new maximum for (M_t, S_t | age M_t), (M_t, S' | age M_t), (M', S_t | age M'); new runner-up for (M_t, S_t | age S_t); all three for (M', S_t | age S_t). Every cell of both (M', S') rows and of (M_t, S' | age S') is mixed. In v9_V.txt my estimator matches the lead's exactly in the determined cells and differs in the mixed ones (for example 1.146 against 1.254).
- runner_pairs_ages.py line 96 and runner_pairs_one_age.py lines 116–117, 126 ("ratio: variance left"). It is printed for all rows, but M_t is not fixed in the (M', ·) rows, so only the (M_t, ·) rows have the intended meaning. NOT CHECKED by me.
- runner_pairs_ages.py line 86, 102 (K_check = 8): the lead's "largest change of a fixed quantity" and z use 8 of the 32 fresh states of a group. My checks used all fresh states.
- The lead's three checks cannot see over-conditioning (holding more than the label says): group means stay unbiased and "between + V" still equals Var(y). My two-fillings test and the code reading cover it.
- runner_pairs_one_age.py line 16 (docstring): P(t) ∝ F(M')^(t−1) for the one-input case is not written out; the code (line 86) has it.
- Lines 62, 86–100: both branches are always computed and one is thrown away. No effect on results.
- NOT CHECKED: the 16-million mean test for uniform inputs (uniform rests on brute force, the seeded tests, the 3-million stratified test and v9_V).

6. CAN CONCLUSIONS FROM THE LEAD'S TABLE BE WRONG?
- The 32 values of V and their ordering: no. They are reproduced, and resample is exact as far as I can test.
- The case columns: only if read as "variance among states of that case"; see the list of determined cells above.
- The ratio column: do not quote it for the two pairs with M_(t−1).

FILES (all in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v9_pairs_one_age_review\)
- v9_lib.py (own y, quantities, targets, one-row dictionaries), v9_brute.py → v9_brute_normal.txt, v9_brute_uniform.txt; v9_compact.py → v9_compact.txt (one line per target)
- v9_step_check.py → v9_step_check.txt; v9_seeded.py → v9_seeded_normal.txt, v9_seeded_uniform.txt, v9_seeded_uniform_MtSt.txt
- v9_tables.py → v9_tables_normal.txt, v9_tables_uniform.txt, v9_tables_normal_rep.txt (seed 32; it repeats the mutants section)
- v9_big.py → v9_big_normal.txt; v9_V.py → v9_V_normal.txt, v9_V_uniform.txt; lead_small_normal.txt
- Nothing was written to reverse-engineered-networks/ (git status clean, no __pycache__). The lead's files were not edited.
- The machine appears to have slept between about 15:52 and 16:33; no run was lost.