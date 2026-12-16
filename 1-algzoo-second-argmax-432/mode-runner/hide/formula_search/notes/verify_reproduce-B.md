## Verdict
All 36 formulas I checked reproduce. My refit values differ from the lead's seed-2 test values by between −0.59% and +0.55% relative. The 3% threshold was not crossed, so nothing is flagged. That spread is about the same as the gap between the lead's own seed-2 and seed-5 test values (up to 0.5%), so it is sampling noise. The formula texts follow the rules, and every identity the lead lists holds in 100% of my states. The printed-coefficient scores are worse than the refits in a few formulas with large, cancelling cosine terms. That is caused by rounding of the printed coefficients, not by a misreading of the text.

## Method
- **Generator:** my own code. The population is t uniform on 2..9 and x iid N(0,1), zero-padded to length 10, so age = 9 − padded position. y = Re(LEFT["runner"])·h[ORD]/w[4]. At t = 2, S_{t-2} = 0 with age 2. Cases are drawn by rejection from the population. Their shares were 0.1285, 0.1286, 0.1286 and 0.3854, which match the analytic values.
- **Sets:** 2.1M fit states (seed 1101+i) and 2.1M test states (seed 2101+i) per case.
- **Scoring:** the printed formulas are evaluated on the test set. The refits are least squares with no intercept, each cosine becoming a cos column and a sin column. Every design had full rank.
- **Parsing:** the formula text was parsed automatically. The parsed number of terms, and terms + cosines = "fitted numbers", match the table for every row of all four cases, so every cosine has a free phase.

## Table
Values are the variance left within the case, in %. Columns: case | terms | lead test (seed 2) | mine, printed coefficients | mine, refit | refit vs lead (relative).

| case | terms | lead seed 2 | printed | refit | refit vs lead |
|---|---|---|---|---|---|
| (1,>1) | 1 | 11.514 | 11.473 | 11.473 | −0.36% |
| (1,>1) | 2 | 6.902 | 6.878 | 6.878 | −0.36% |
| (1,>1) | 3 | 4.293 | 4.300 | 4.299 | +0.15% |
| (1,>1) | 4 | 1.692 | 1.696 | 1.695 | +0.19% |
| (1,>1) | 5 | 1.067 | 1.146 | 1.071 | +0.37% |
| (1,>1) | 6 | 0.807 | 0.837 | 0.808 | +0.06% |
| (1,>1) | 7 | 0.596 | 0.601 | 0.598 | +0.31% |
| (1,>1) | 8 | 0.492 | 0.497 | 0.495 | +0.51% |
| (1,>1) | 23 | 0.393 | 0.631 | 0.395 | +0.55% |
| (>1,0) | 1 | 22.377 | 22.341 | 22.341 | −0.16% |
| (>1,0) | 2 | 10.342 | 10.324 | 10.324 | −0.18% |
| (>1,0) | 3 | 3.278 | 3.281 | 3.281 | +0.09% |
| (>1,0) | 4 | 1.679 | 1.675 | 1.675 | −0.23% |
| (>1,0) | 5 | 1.458 | 1.457 | 1.456 | −0.12% |
| (>1,0) | 6 | 1.302 | 1.301 | 1.300 | −0.14% |
| (>1,0) | 7 | 1.209 | 1.208 | 1.208 | −0.08% |
| (>1,0) | 8 | 1.155 | 1.157 | 1.156 | +0.10% |
| (>1,0) | 30 | 0.877 | 0.882 | 0.878 | +0.12% |
| (>1,1) | 1 | 19.743 | 19.695 | 19.695 | −0.24% |
| (>1,1) | 2 | 7.187 | 7.149 | 7.149 | −0.53% |
| (>1,1) | 3 | 5.188 | 5.162 | 5.162 | −0.50% |
| (>1,1) | 4 | 2.258 | 2.248 | 2.248 | −0.43% |
| (>1,1) | 5 | 1.425 | 1.417 | 1.417 | −0.58% |
| (>1,1) | 6 | 1.117 | 1.112 | 1.112 | −0.45% |
| (>1,1) | 7 | 1.000 | 0.994 | 0.994 | −0.59% |
| (>1,1) | 8 | 0.862 | 0.859 | 0.859 | −0.37% |
| (>1,1) | 29 | 0.608 | 0.608 | 0.607 | −0.23% |
| (>1,>1) | 1 | 10.980 | 11.010 | 11.010 | +0.28% |
| (>1,>1) | 2 | 2.088 | 2.093 | 2.093 | +0.25% |
| (>1,>1) | 3 | 1.449 | 1.450 | 1.450 | +0.10% |
| (>1,>1) | 4 | 1.387 | 1.388 | 1.388 | +0.09% |
| (>1,>1) | 5 | 1.355 | 1.358 | 1.357 | +0.16% |
| (>1,>1) | 6 | 1.332 | 1.334 | 1.334 | +0.13% |
| (>1,>1) | 7 | 1.316 | 1.318 | 1.318 | +0.12% |
| (>1,>1) | 8 | 1.314 | 1.316 | 1.315 | +0.11% |
| (>1,>1) | 15 | 1.301 | 1.307 | 1.303 | +0.16% |

Variance of y within each case (test set): 14.06 for (1,>1), 12.71 for (>1,0), 13.51 for (>1,1) and 15.90 for (>1,>1).

## Printed coefficients versus refit
The printed coefficients score clearly worse than the refit only in case (1,>1): terms 5 (+7%), 6 (+4%) and 23 (+60%). These formulas have cosine terms with amplitudes of 45–120 that nearly cancel, and their phases are printed to 0.01 steps. With an amplitude A, a phase error of δ steps shifts the term by up to about A·ω·δ, where ω is the cosine's frequency in rad/step (0.746 for 42.75°). For A = 116 and δ = 0.005 that is about 0.43 per unit of the value.

Two checks show this is rounding:
- My refit amplitudes and phases match the printed ones term by term. The phases agree to about 0.03 steps; the large amplitudes are 1–3% apart, because these directions are nearly degenerate.
- I perturbed my refit by random errors of rounding size: half a unit of each printed amplitude's last digit, and ±0.005 steps on each phase. Over 20 draws this gives a median of 0.649% for term 23 (printed text: 0.631%) and 1.143% for term 5 (printed text: 1.146%).

## Rules and identities
- **Allowed quantities:** every formula uses only the quantities allowed for its case. In the main case that is only M_t, S_t, a(M_t) and a(S_t).
- **Terms:** each term has exactly one value factor, the positive or negative part of one value.
- **No indicators:** no formula has an indicator, a lookup table or a comparison.
- **Borderline, not counted as a violation:**
  - Several formulas use max, min and |·| of ages, which are closed-form but piecewise-linear.
  - The last (1,>1) formula uses (−0.9283)^(a(S_t) − a(S_{t-2})), a sign alternation by age.
  - If "no piecewise definitions" is meant strictly, max, min and |·| would need a ruling.
- **Identities:** all identities listed for (1,>1), (>1,0) and (>1,1) hold in 100.0000% of my test states. The main case lists none.

## Side check: the S_{t-2} convention at t = 2
Some formulas use a(S_{t-2}) on values other than S_{t-2}, so the age convention at t = 2 matters for them. I refit them with that age set to 3 or to 0 instead of 2. The scores moved by at most 0.7% relative, for example (>1,0) with 8 terms went from 1.156 to 1.148. So the convention hardly matters, and my agreement with the lead neither confirms nor rules out that they used the same one.

## Files
All in `C:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search\v_reproduce_B\`:
- Scripts: `gen.py` (states and quantities), `parse.py` (formula text to NumPy), `run.py` (scoring, rules and identities), `sens.py` (rounding check and t = 2 convention), `coef.py` (printed vs refit coefficients and the random-rounding check).
- Outputs: `result_1_g1.txt`, `result_g1_0.txt`, `result_g1_1.txt`, `result_g1_g1.txt`, `sens_*.txt`, `coef_1g_5.txt`, `coef_1g_23.txt`.

I did not open any of the lead's files that were off limits.