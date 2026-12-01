RUNNER COORDINATE GIVEN G4 — EXACT CONDITIONAL RESAMPLING (implementation v1)

Folder: c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\v1_exact_resampling\
  lib.py                      network, runner coordinate, exact samplers, small statistics helpers (derivation in the docstring)
  runner_given_G4.py / .txt   numbers 1-6, number 7 by plain resampling, checks a-d (about 5 min; ran twice, identical output)
  ratio_given_G4.py / .txt    number 7 without the slow convergence (exact mixture over step and positions), about 3-5 min
  check_distribution.py / .txt  Kolmogorov-Smirnov version of check (b), about 4 min
No other file under mode-runner/ was opened. Nothing was written outside this folder (no __pycache__ anywhere; the read-only folder is untouched). I did not edit CLAUDE.md.

ANSWER IN ONE LINE
y is not a function of G4 alone, but G4 fixes most of it: E[Var(y | G4)] = 1.3503 against Var(y) = 16.469, so no function of G4 can exceed R^2 = 0.9180 (0.8684 for functions of (M_t, S_t) only). At fixed G4 the sd of y is 1.16 (rms over groups), in the median 15.5% of its mean for S_{t-1} > 0.

1. WHAT I DID
Notation: phi, Phi = density and distribution function of N(0,1); m' = M_{t-1}, s' = S_{t-1}; y = l @ h_t[o] / w[4].
l was computed from the weights (row of inv(V) for the eigenvalue 0.973486, second largest in modulus, scaled to l @ W[o,4] = 1).
- 4,000,000 natural states (one per sequence, t uniform on 2..9) give the population moments.
- 1,000,000 further natural states each define a group through their G4. For every group K = 16 fresh states are drawn from the exact conditional distribution; the unbiased variance of y within the group is averaged over groups. Standard error = sd of the group variances / sqrt(number of groups). This is done three times: given G4 (numbers 2, 3, 6, 7), given G4 and the group's own t (number 4), given (M_t, S_t) only (number 5). Every chunk asserts that the fresh states reproduce their conditioning values bit for bit.
- States are stored right-aligned (x_0..x_t in the last t+1 of 10 columns, zeros in front), so one 10-step loop serves all t.

Derivation of the conditional distribution
(i) x_0..x_{t-1} are t iid inputs, so the density of their two largest values is
      f_t(m', s') = t (t-1) phi(m') phi(s') Phi(s')^(t-2),   m' > s'
    (t positions for the largest, t-1 for the second, the other t-2 inputs below s').
(ii) x_t is independent of them, t has probability 1/8. G4 lies on one of three pieces:
      new maximum    G4 = (m', s', x_t, m'), x_t > m':        density of (t, G4) = (1/8) f_t(m', s') phi(x_t)
      new runner-up  G4 = (m', s', m', x_t), s' < x_t < m':   (1/8) f_t(m', s') phi(x_t)
      below          G4 = (m', s', m', s'), only x_t < s' known: (1/8) f_t(m', s') Phi(s')
    In all three the only dependence on t is t (t-1) Phi(s')^(t-2), hence
      P(t | G4) = t (t-1) Phi(S_{t-1})^(t-2) / sum_{k=2..9} k (k-1) Phi(S_{t-1})^(k-2)
    (the same in the three cases, and it depends on G4 only through S_{t-1}). For t = 2..9:
      S_{t-1} = -1: 0.5956 0.2835 0.0899 0.0238 0.0057 0.0013 0.0003 0.0001
      S_{t-1} =  0: 0.1322 0.1983 0.1983 0.1653 0.1240 0.0868 0.0579 0.0372
      S_{t-1} =  1: 0.0197 0.0497 0.0837 0.1173 0.1480 0.1744 0.1956 0.2116
      S_{t-1} =  2: 0.0094 0.0275 0.0538 0.0877 0.1285 0.1759 0.2292 0.2879
(iii) Given G4 and t: (position of m', position of s') is uniform over the t (t-1) ordered pairs of distinct positions in 0..t-1 (exchangeability); the other t-2 inputs before x_t are iid with density phi(x)/Phi(s') on x < s', drawn as Phi^-1(U Phi(s')), U uniform; x_t = M_t (new maximum), = S_t (new runner-up), or one more draw below s' (below). x_{t+1}..x_9 do not enter h_t.
(iv) Number 4: keep the group's t, apply (iii). Number 5: x_0..x_t are t+1 iid inputs, density of (t, M_t = m, S_t = s) = (1/8) (t+1) t phi(m) phi(s) Phi(s)^(t-1), so P(t | m, s) is proportional to (t+1) t Phi(s)^(t-1); the two positions are uniform over the (t+1) t ordered pairs in 0..t; the other t-1 inputs are iid below s.

2. THE NUMBERS (N(0,1) inputs; "+-" is one standard error)

 1. mean of y = 5.6028 +- 0.0020        Var(y) = 16.469 +- 0.011   (sd 4.0582)
    quantiles of y at 1, 25, 50, 75, 99%: -0.4287, 2.321, 5.264, 8.358, 16.01

 2. V4 = E[Var(y | G4)] = 1.3503 +- 0.0021      V4 / Var(y) = 0.08199 +- 0.00014
    1 - V4/Var(y) = 0.91801      sqrt(V4) = 1.1620

 3. case            share (sample; exact)   E[Var(y|G4) | case]   Var(y | case)      ratio
    below           0.64314; 0.64276        1.3587 +- 0.0024      16.442 +- 0.014    0.08264 +- 0.00016
    new runner-up   0.17851; 0.17862        1.0828 +- 0.0043      12.337 +- 0.021    0.08777 +- 0.00038
    new maximum     0.17835; 0.17862        1.5873 +- 0.0068      12.564 +- 0.022    0.12634 +- 0.00059

 4. t    E[Var(y | G4, t) | t]   Var(y | t)         ratio
    2    0.2006  +- 0.0011       7.4057 +- 0.021    0.02709 +- 0.00017
    3    0.43776 +- 0.0016       11.075 +- 0.026    0.03953 +- 0.00017
    4    0.46707 +- 0.0015       13.605 +- 0.029    0.03433 +- 0.00013
    5    0.68836 +- 0.0023       14.746 +- 0.030    0.04668 +- 0.00018
    6    1.3118  +- 0.0056       15.153 +- 0.030    0.08657 +- 0.00040
    7    1.9791  +- 0.0081       15.138 +- 0.030    0.13074 +- 0.00059
    8    2.3688  +- 0.0086       14.628 +- 0.029    0.16193 +- 0.00067
    9    2.4369  +- 0.0080       13.790 +- 0.027    0.17671 +- 0.00068
    all steps pooled: E[Var(y | G4, t)] = 1.2354 +- 0.0021 (0.07502 of Var(y))

 5. V2 = E[Var(y | M_t, S_t)] = 2.1671 +- 0.0027     V2 / Var(y) = 0.13159 +- 0.00019

 6. S_{t-1} > 0 (share 0.75295):  E[Var(y | G4) | S_{t-1} > 0] = 1.6573 +- 0.0027    Var(y | S_{t-1} > 0) = 13.159 +- 0.011    ratio 0.12594 +- 0.00023
    (complement S_{t-1} <= 0:     0.41481 +- 0.0021                                  4.3794 +- 0.010                           ratio 0.09472 +- 0.00054)

 7. median over G4 of sd(y | G4) / |E[y | G4]|, S_{t-1} > 0:   0.1555 (0.1552 after extrapolation), +- 0.0002 from the choice of groups
    This number depends on how well each group's sd is estimated, so two estimators:
    (A) plain resampling, K fresh states per group:
        K = 8: 0.13885; K = 16: 0.15288 +- 0.00011 (752,970 groups)
        10,000 groups, nested: K = 16: 0.15292, 64: 0.16155, 256: 0.15991, 512: 0.15854, 1024: 0.15721, 2048: 0.15627 +- 0.00024
        still drifting at K = 2048 (reason below).
    (B) exact mixture (ratio_given_G4.py): given G4, the step and the two positions take one of 240 configurations c with known probability w_c = P(t | G4) / (t (t-1)); only the other inputs are drawn, n per configuration, and
        E[y|G4] = sum_c w_c m_c,   Var(y|G4) = sum_c w_c v_c + sum_c w_c m_c^2 - (sum_c w_c m_c)^2 - sum_c w_c (1 - w_c) v_c / n   (unbiased; m_c, v_c = mean and unbiased variance of y in configuration c).
        10,000 groups: n = 2: 0.15772, n = 4: 0.15657, n = 8: 0.15587, n = 16: 0.15553 +- 0.00023; linear in 1/n to n = infinity: 0.15518 (same value from n = 4, 8 and from n = 8, 16).
        At n = 16: quartiles of the ratio over groups 0.1483 and 0.1813; 5% and 95%: 0.1416 and 0.3195; median sd(y | G4) = 1.085, median |E[y | G4]| = 6.696.
        By case (n = 16): below 0.15335 +- 0.00015, new runner-up 0.15781 +- 0.0013, new maximum 0.25235 +- 0.0047.

3. SELF-CHECKS
The coordinate: |l A - lambda l|_max = 6.2e-15; l @ W[o,4] = 1.000000000000; w[4] = 10.156976; l against the eigenvector of A^T (second route): 7.0e-13; against np.real(modes.LEFT["runner"]): 0 exactly.
(a) Zeros in front: max |h_t(x_0..x_t) - h_9(0,..,0,x_0..x_t)| = 0.000e+00 over 200,000 states (all t = 2..9, all 16 neurons).
(b) Fresh states against natural states, 33 quantities that G4 does not fix (mean of y, of y^2, of t, of the ages of maximum and runner-up, of the third largest input, of the mean input; shares of t = 2..9; mean of y*[t = k]; shares of each age of the maximum). "Pooled" = all fresh states against the independent 4M natural sample; "paired" = the natural state that defined a group against its own fresh states (they are exchangeable given G4 if the sampler is exact).
    given G4:           largest |z| pooled 2.50, paired 1.80; none above 3     (mean of y: natural 5.60280, fresh 5.60124)
    given G4 and t:     2.45, 1.71
    given (M_t, S_t):   2.40, 1.71
    Shares of t = 2..9 in the fresh states: 0.12479 0.12499 0.12506 0.12492 0.12508 0.12500 0.12507 0.12509 (natural sample 0.12532 0.12494 0.12469 0.12498 0.12490 0.12483 0.12522 0.12512).
    Shares of each step within each case (the sampler uses the same P(t | G4) in all cases, the natural shares differ strongly by case, e.g. t = 2: below 0.0649, new maximum 0.2330): 24 paired z values, largest |z| = 2.17.
    Mean of y at t = 2..9: natural 2.2496 3.5816 4.7808 5.7343 6.4199 6.9491 7.3707 7.7393; fresh 2.2554 3.5747 4.7873 5.7250 6.4160 6.9353 7.3662 7.7416.
    Paired differences of t, y and the third largest input within deciles of S_{t-1} or of M_{t-1} - S_{t-1}: 40 z values, largest |z| = 2.22.
    Kolmogorov-Smirnov, 2M natural states against one fresh state from each of 2M groups, 8 quantities x 4 samplers (independent samples per sampler): 3 of 32 with p < 0.05 (1.6 expected), smallest p = 0.0011 ("y in the new-maximum case", given (M_t, S_t)); that test repeated on new samples of 4M: D = 0.00177, p = 0.21. I read it as chance.
(c) Law of total variance, Var(group means) - E[within]/K + E[within] against Var(y) = 16.469 +- 0.011:
    given G4:          15.11334 + 1.35034 = 16.464 +- 0.020  (z = -0.22)
    given G4 and t:    15.22370 + 1.23543 = 16.459 +- 0.020  (z = -0.42)
    given (M_t, S_t):  14.29750 + 2.16711 = 16.465 +- 0.019  (z = -0.19)
(d) (mine) The source state is one more draw from the conditional distribution, so E[(y_source - group mean)^2] K/(K+1) must equal E[within]. This estimates V4 with natural states as test points: 1.3494 +- 0.0054 against 1.3503 +- 0.0021 (paired z = -0.19); given G4 and t: 1.2353 against 1.2354 (z = -0.03); given (M_t, S_t): 2.1694 +- 0.0069 against 2.1671 +- 0.0027 (z = 0.34).
Convergence of V4: ten tenths of the groups give 1.3587 1.3501 1.3517 1.3430 1.3511 1.3480 1.3553 1.3515 1.3370 1.3570 (sd 0.0065; the standard error predicts 0.0066).
Independence of K: the same 10,000 groups with S_{t-1} > 0 give 1.6793 +- 0.018 at K = 2048 and 1.6954 +- 0.023 at K = 16.
Exact mixture against plain resampling of the same 10,000 groups: E[y|G4] differs by 0.00071 +- 0.00081, Var(y|G4) by -0.0017 +- 0.0037; its estimate of number 6 is 1.6525 +- 0.017 (other groups than the main run: 1.6573 +- 0.0027).
Reproducibility: the full main run was executed twice with the same seed; all numbers identical.

4. SURPRISES AND DOUBTS
- Number 7 is the one number that depends on the estimator. y | G4 is heavy-tailed (kurtosis: median over groups 9.52, quartiles 5.68 and 11.5), so the sample sd of a group is noisy and the median of the ratio moves with K, not monotonically (0.139 at K = 8, 0.162 at K = 64, 0.156 at K = 2048). An implementation with few states per group or bin will get another value. E[Var] itself is unbiased at every K, so numbers 2-6 are not affected.
- Group variances are very unequal: quantiles of the K = 16 group variances at 5, 25, 50, 75, 95, 99% are 0.0163, 0.217, 0.644, 1.56, 5.14, 10.5 (mean 1.35). V4 is carried by a minority of G4 values.
- The variance at fixed G4 grows with the step (number 4: 2.7% of Var(y | t) at t = 2, 17.7% at t = 9) and is largest, relative to the case, at a new maximum (12.6%, median ratio 0.25).
- Extra, same method, not one of the seven numbers (sampler "G4, t, positions" in lib.py; its checks b, c, d pass: largest |z| 1.95 / 1.06, z = -0.87, z = -0.77): fixing in addition where M_{t-1} and S_{t-1} sit leaves E[Var(y | G4, t, positions)] = 0.28054 +- 0.00095, i.e. 1.70% of Var(y). So V4 = 1.3503 splits into 0.1149 (8.5%) from the step, 0.9549 (70.7%) from the two positions, 0.2805 (20.8%) from the values of the other inputs. By step, t = 2..9: 0.00158, 0.0472, 0.0778, 0.1208, 0.2329, 0.4221, 0.5960, 0.7482. The exact mixture gives the same split for S_{t-1} > 0 (within-configuration part 0.2263 of Var(y | G4)).
- Extra (ratio_given_G4.txt, 10,000 groups with S_{t-1} > 0): E[y | G4, configuration] / E[y | G4], averaged over groups, by the ages of M_{t-1} and S_{t-1} counted back from x_t. It would be 1 everywhere if y were a function of G4. Range: below 0.465 to 1.169, new runner-up 0.587 to 1.220, new maximum 0.205 to 1.276. In the case "below": lowest when the maximum is one step old and the runner-up 7-9 steps old (0.47-0.52), highest when both are 2-5 steps old (1.10-1.17). At a new maximum: 1.05-1.28 when the old maximum is 2-4 steps old, 0.20-0.72 when it is 6-8 steps old. The full 9 x 9 tables are in the file. Not checked by a second route.
- Scratch observation, not in the saved scripts and in-sample only (100,000 natural states): the least-squares fit y = 0.157 M_t + 3.363 max(S_t, 0) + 1.498 M_{t-1} + 2.495 max(S_{t-1}, 0) - 0.037 has R^2 = 0.9127, against the bound 0.9180 for any function of G4. So what a linear function misses is almost entirely outside G4.
- The network has no biases, so y(c x) = c y(x) for c > 0 (checked: 1.9e-13). Any exact law for y is homogeneous of degree 1 in the inputs; the example c (M_{t-1} - S_{t-1}) / M_{t-1} is of degree 0. Var(y) = 16.47 is largely input scale, which is why number 7 (scale-free) is the more telling measure of what G4 leaves open.
- Small things: the natural sample's share of "below" is 0.64314 against the exact 0.64276 (1.6 standard errors). The by-case medians of number 7 are at n = 16, not extrapolated (expect about 0.2% lower). All numbers are for N(0,1) inputs only.
- Run times: the main script took 5.3 min alone and 12.5 min while the machine was busy.