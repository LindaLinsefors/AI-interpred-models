RUNNER COORDINATE GIVEN G4: NATURAL SAMPLES ONLY (v2)

HEADLINE
y is not a function of G4 alone, but nearly. V4 = E[Var(y | G4)] = 1.3521 ± 0.0008, against Var(y) = 16.4666 ± 0.0028, so V4 / Var(y) = 0.08211 ± 0.00005 and no function of G4 can exceed R² = 0.9179. The two estimators agree within their noise on every number.

FILES
All in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v2_natural_samples\ (only .py and .txt; nothing written elsewhere, no __pycache__; I opened no file of the other implementation).
- states.py / states.txt: weights, l, sampler, cases, neighbour search, self-checks.
- nn_estimator.py / .txt: estimator (a) on 16M states at four densities, with bias checks.
- nn_replicates.py / .txt: estimator (a) on four independent samples of 16M states.
- check_t2_swap.py / .txt: estimator (a) against exactly known values.
- gbt_estimator.py / .txt: estimator (b), plus (a) on the same test states.
- number7_local.py / .txt and number7_regression.py / .txt: number 7, two ways.

WHAT I DID
- Sample: x_0..x_9 iid N(0,1) and one step t per sequence, uniform on 2..9, so no two states share a sequence. y = l·h_t[o] / w[4], with l computed from the weights.
- (a) Nearest neighbour. For state i, j(i) is the nearest other state in the free coordinates of its case; the estimate is the mean of (y_i − y_j)² / 2.
  - Number 4 searches inside (case, t) cells; number 5 searches in (M_t, S_t) over all states.
  - Coordinates were not rescaled: they are all input values with similar spreads, and the measured bias is negligible. Two rescalings (divide by sd; multiply by |slope of y|) gave V4 = 1.3538 and 1.3540 against 1.3535 on the same sample.
  - Convergence: the same 16M states were cut into 64, 16, 4, 1 independent blocks (0.25M, 1M, 4M, 16M states per search). Standard errors come from the 64 independent blocks.
  - Bias at 16M was estimated from smooth surrogates with known answers, and is subtracted in the table below.
- (b) Regression. Held-out mean squared residual, 4M training states and 8M test states from other sequences.
  - "trees" is HistGradientBoostingRegressor on G4, the case, differences and ratios.
  - "lines" is least squares on [1, G4, max(G4, 0)] per case (per case and step for number 4).
  - "lines + trees" fits the trees to the residual of the lines. It was the best of the three everywhere, and it is the (b) column below.

NUMBERS
1. Mean of y = 5.6019 ± 0.0005; Var(y) = 16.4666 ± 0.0028 (64M states).

Column (a) is the mean of four 16M samples minus the bias in the next column; its se is the block se of one sample divided by 2. Column (b) is an upper bound in expectation.

| # | quantity (subset) | (a) NN ± se | bias removed | (b) held-out MSE ± se | Var y of subset ± se | (a) / Var y |
|---|---|---|---|---|---|---|
| 2 | V4 = E[Var(y\|G4)], all states | 1.3521 ± 0.0008 | 0.0001 | 1.3511 ± 0.0020 | 16.4666 ± 0.0028 | 0.08211 |
| 3 | below (share 0.64272) | 1.3628 ± 0.0010 | 0.0000 | 1.3633 ± 0.0026 | 16.4467 ± 0.0034 | 0.08286 |
| 3 | new maximum (share 0.17870) | 1.5855 ± 0.0019 | 0.0003 | 1.5783 ± 0.0049 | 12.5534 ± 0.0055 | 0.12630 |
| 3 | new runner-up (share 0.17858) | 1.0803 ± 0.0013 | 0.0001 | 1.0802 ± 0.0031 | 12.3447 ± 0.0053 | 0.08751 |
| 4 | E[Var(y\|G4,t) \| t], t = 2 | 0.2011 ± 0.0003 | 0.0007 | 0.2017 ± 0.0004 | 7.4219 ± 0.0052 | 0.02710 |
| 4 | t = 3 | 0.4415 ± 0.0004 | 0.0006 | 0.4428 ± 0.0008 | 11.1057 ± 0.0065 | 0.03975 |
| 4 | t = 4 | 0.4675 ± 0.0005 | 0.0005 | 0.4678 ± 0.0009 | 13.5944 ± 0.0072 | 0.03439 |
| 4 | t = 5 | 0.6903 ± 0.0008 | 0.0003 | 0.6905 ± 0.0016 | 14.7142 ± 0.0074 | 0.04691 |
| 4 | t = 6 | 1.3065 ± 0.0020 | 0.0001 | 1.3041 ± 0.0043 | 15.1577 ± 0.0075 | 0.08619 |
| 4 | t = 7 | 1.9801 ± 0.0024 | −0.0001 | 1.9847 ± 0.0073 | 15.1241 ± 0.0074 | 0.13092 |
| 4 | t = 8 | 2.3682 ± 0.0031 | −0.0001 | 2.3604 ± 0.0081 | 14.6361 ± 0.0072 | 0.16181 |
| 4 | t = 9 | 2.4435 ± 0.0036 | −0.0001 | 2.4464 ± 0.0077 | 13.8218 ± 0.0069 | 0.17679 |
| 4 | mean over t | 1.2376 ± 0.0008 | 0.0002 | 1.2366 ± 0.0018 | 16.4666 | 0.07516 |
| 5 | V2 = E[Var(y\|M_t,S_t)] | 2.1702 ± 0.0011 | 0.0000 | 2.1674 ± 0.0025 | 16.4666 | 0.13180 |
| 6 | S_(t−1) > 0 (share 0.75292) | 1.6594 ± 0.0010 | 0.0001 | 1.6580 ± 0.0025 | 13.1601 ± 0.0028 | 0.12609 |

7. Median over states with S_(t−1) > 0 of sd(y | G4) / |E[y | G4]| ≈ 0.156 (quartiles 0.148 and 0.183).
   - Regression (trees for the mean, trees for the squared residual on other states): 0.1555.
   - Local fit among the K nearest states: 0.1596, 0.1612, 0.1589, 0.1571, 0.1559 for K = 32, 128, 512, 2048, 8192.

Detail behind the table:
- The four samples gave V4 = 1.3535, 1.3508, 1.3532, 1.3512 (raw). The spread of the replicates gives se's between 0.4 and 1.5 times the block se's (median 0.95), so the se's are honest.
- Convergence of V4 over blocks of 0.25M, 1M, 4M, 16M: 1.3549, 1.3543, 1.3554, 1.3535 (se 0.0015). For t = 2: 0.2124, 0.2047, 0.2023, 0.2020 (se 0.0005).
- Variants of (b): trees alone give 1.3546 (G4), 1.2411 (G4, t), 2.1702 (M_t, S_t); lines alone give 1.3672, 1.2414, 2.1721.

WHICH ESTIMATOR I TRUST
- **Numbers 2, 3, 5, 6:** (a). It estimates the quantity itself, its bias is at most 0.0003, and only sampling noise is left. (b) is a bound that turned out tight.
- **Number 4:** both. For t = 2..4 the raw (a) is high by 0.0005 to 0.0007 (0.1 to 0.3%), which the table removes; (b) is as precise there and errs upward.
- **Number 7:** the regression value and the local value at K ≥ 2048. The local values at small K are biased (see surprises).

SELF-CHECKS
- **l and y:** l equals real(LEFT["runner"]) from modes.py exactly; y matches modes.coords to 1.6e−14; the eigenvalue 0.973486 is real and second largest in modulus; l·W[o,4] = 1.
- **G4 and cases:** they match a plain loop on 2000 sequences. Shares are 0.64272, 0.17870, 0.17858 against the exact 0.64276, 0.17862, 0.17862.
- **Share with S_(t−1) > 0:** 0.75292 against 0.75293. The exact value is my hand calculation, mean over t of 1 − (t+1)/2^t; no script prints it.
- **Known answer on real y:** at t = 2 in the cases new maximum and new runner-up, G4 leaves only the order of x_0, x_1 free, so Var(y | G4, t = 2) = (y − y_swapped)² / 4 exactly.
  - New maximum: (a) gives 0.05481 against 0.05358 exact, difference +0.00122 ± 0.00014.
  - New runner-up: 0.26785 against 0.26733, difference +0.00052 ± 0.00019.
  - Together that is +0.0006 on the t = 2 number; the surrogate bias used in the table is +0.0007.
  - The swap is used only for this check, not for any reported number.
- **Surrogates:** applied to a pure function of G4 (true value 0), (a) returns 0.0020, 0.0008, 0.0003, 0.0001 at the four densities. On a synthetic target with known conditional variance, all 15 rows land within 2.2 se.
- **Neighbour search:** the share of mutual nearest neighbours is 0.6214 with 2 coordinates and 0.5922 with 3, against 0.6215 and 0.5926 for random points.
- **Ordering:** E[Var(y|G4,t)] ≤ V4 ≤ V2 ≤ Var(y) holds: 1.2376, 1.3521, 2.1702, 16.4666.
- **(a) and (b) on the same 8M test states:** (b) minus (a) is +0.0030 ± 0.0015 for G4, +0.0006 ± 0.0014 for (G4, t), +0.0013 ± 0.0019 for (M_t, S_t). These se's are about 1.2 times too small, because they ignore neighbour pairs.

SURPRISES AND DOUBTS
- **Number 7 depends on how sd(y | G4) is estimated.** With 32 to 256 states per G4 the median ratio reads 0.160 to 0.162, about 3% too high. A noisy sd combined with a right-skewed distribution of the ratio would push the median up; I did not test that explanation. If the other implementation uses a few hundred resamples per G4, expect it to read about 0.16.
- **y given G4 has heavy tails.** The pooled kurtosis of the regression residuals is about 18, so sampling noise is large. The 8M test sample gives V4 = 1.3481 by (a), 1.9 se below the pooled value. Expect differences of 0.002 to 0.005 on V4 between implementations that use fewer than about 10⁷ states.
- **E[y | G4] is almost piecewise linear.** The per-case lines alone leave 1.3672, which is R² = 0.9170 against the possible 0.9179.
- **The unexplained share grows with t,** from 2.7% of Var(y | t) at t = 2 to 17.7% at t = 9. Knowing t on top of G4 removes little: 1.3521 becomes 1.2376.
- **Budget overruns.** nn_estimator.py peaked at 4.33 GB, slightly over the 4 GB guideline; the others stayed lower (2.3 GB for the replicates). Alone, nn_estimator.py takes about 6.5 minutes; under load from other jobs it and nn_replicates.py took about 15 minutes each.
- **Overwritten output.** An earlier number7_local.txt (400,000 queries, K = 32, 64, 128, 256, giving 0.1595, 0.1616, 0.1613, 0.1602) was replaced by the wider-K run.
- **Refused stop.** I tried to stop one of my own background runs to add a cosmetic column; the permission system refused, so I let it finish and left the script unchanged.