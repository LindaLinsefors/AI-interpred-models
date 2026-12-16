I found real beats in direction 2 but essentially none in direction 1. Scripts and outputs are in `C:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search\v_beat_special_B\`.

**Setup**
- Fit set: seed 777, about 256k states per case (my nonlinear fits use 200k of them).
- Test set: seed 888, 17M natural states, which gives 2,186,640 / 2,184,225 / 2,187,211 states in cases (1,>1) / (>1,0) / (>1,1).
- "Lead" below is the lead's formula with its coefficients refit on my fit set and scored on my test set. It matches the lead's seed-2 test value within 0.04 pp.
- Ages: a(M_{t-2}) = a(M_t) in (>1,0) and (>1,1); a(S_{t-1}) = a(S_t) and M_{t-2} = S_t in (1,>1).
- Direction 2 was cut short by the time limit: the case (1,>1) relaxation for k = 5 had not finished at hand-back.

**Direction 1: search failures inside the lead's candidate set** (`d1_subset_search.py`, fit Grams of seed 1)
Moves: an exact 2-swap from the lead's top 3 subsets, plus 4000 randomised-greedy starts with 1-swap refinement per (case, k), for k = 4, 5.
- (1,>1), k = 4, 5: the lead's subset is the best found (20 and 58 distinct local optima). No failure.
- (>1,1), k = 4, 5: the lead's subset is the best found. No failure.
- (>1,0), k = 4: the lead's subset is the best found. No failure.
- **(>1,0), k = 5: one search failure, small but above the 0.002 pp threshold.**
  - Subset (group ids 110, 194, 355, 943, 1076), all constants fixed, 7 fitted numbers (same as the lead):
    c1·0.9735^|a(M_t) − a(S_{t-2})|·M_t⁺ + c2·0.951^a(M_t)·cos(42.75°·(a(M_t) − φ1))·S_t⁺ + c3·0.9735^(a(S_{t-1}) − a(M_t))·S_t⁺ + c4·cos(42.75°·(a(M_t) − φ2))·S_{t-2}⁺ + c5·0.9735^max(a(M_t), a(S_{t-2}))·S_{t-2}⁺
  - Fit Gram: 1.45008% against the lead's 1.45648%.
  - My test set: **1.4514%** against the lead's 1.4575% (−0.006 pp).

**Direction 2: gaps in the candidate set (free nonlinear parameters)**

(A) Relaxation (`d2_free.py`, scored by `d2_test.py`). I took each of the lead's top 10 subsets per k, freed every fixed eigenvalue, frequency and the centre of u², fitted by variable projection, and kept the best. Every freed r or ω is one extra fitted number.

Test-set results (lead → mine; fitted numbers lead → mine):

| Case | k | Lead | Mine | Fitted numbers | Formula (best relaxed) |
|---|---|---|---|---|---|
| (>1,1) | 1 | 19.697% | 18.709% | 1 → 2 | 9.09·1.0612^(a(S_t) − a(M_t))·S_t⁺ |
| (>1,1) | 2 | 7.204% | 6.502% | 2 → 4 | 2.14·1.0607^(a(S_t) − a(M_t))·M_t⁺ + 6.05·0.9499^a(M_t)·S_t⁺ |
| (>1,1) | 3 | 5.200% | 3.132% | 4 → 6 | 2.57·0.9247^max(a(M_t), a(S_{t-2}))·M_t⁺ + 6.43·0.8694^a(M_t)·S_t⁺ + 1.90·1.0842^a(M_t)·S_{t-2}⁺ |
| (>1,1) | 4 | 2.259% | 2.124% | 4 → 7 | 2.26·0.9584^max(a(M_t), a(S_{t-2}))·M_t⁺ − 0.389·(a(M_t) + 0.011)²·S_t⁺ + 5.29·0.8036^(a(S_t) − a(M_t))·S_t⁺ + 0.883·(a(M_t) − 1)·S_{t-2}⁺ |
| (>1,1) | 5 | 1.421% | 1.379% | 6 → 10 | 2.34·0.940^a(M_t)·M_t⁺ + 1.49·0.860^a(M_t)·cos(85.43°·a(M_t) − 41.9°)·S_t⁺ − 0.782·a(M_t)·S_t⁺ + 7.70·0.9782^max(a(M_t), a(S_{t-2}))·S_t⁺ + 0.700·a(M_t)·S_{t-2}⁺ |
| (>1,0) | 1 | 22.340% | 21.352% | 1 → 2 | 9.22·1.0624^(a(S_t) − a(M_t))·S_t⁺ |
| (>1,0) | 2 | 10.308% | 9.497% | 2 → 4 | 1.95·0.9495^|a(M_t) − a(S_{t-1})|·M_t⁺ + 6.29·0.9261^a(M_t)·S_t⁺ |
| (>1,0) | 3 | 3.281% | **1.945%** | 4 → 7 | 2.10·0.9653^max(a(M_t), a(S_{t-1}))·M_t⁺ + 11.63·0.7404^a(M_t)·cos(30.45°·a(M_t) − 109.1°)·S_t⁺ + 0.858·a(M_t)·S_{t-2}⁺ |
| (>1,0) | 4 | 1.679% | 1.522% | 6 → 12 | 1.83·0.978^(a(S_{t-1}) − a(M_t))·M_t⁺ + 11.07·0.770^a(M_t)·cos(38.24°·a(M_t) − 126.4°)·S_t⁺ + 13.15·0.720^a(M_t)·cos(38.09°·a(M_t) + 49.8°)·S_{t-2}⁺ + 6.61·0.971^|a(M_t) − a(S_{t-2})|·S_{t-2}⁺ |
| (>1,0) | 5 | 1.4575% | 1.4466% | 7 → 14 | relaxed subset 152, 194, 211, 1052, 1082 (an extra 7 numbers for 0.011 pp; worth little) |

The (>1,0), k = 3 relaxed formula already beats the lead's k = 4 (1.679%) and is close to its k = 5.

Case (1,>1) relaxation, on the 200k fit states only (no test score, because the run was not finished):
- k = 1: 9.28%, lead 11.51%.
- k = 2: 6.09%, lead 6.90%.
- k = 3: 4.02%, lead 4.29%.
- k = 4: **1.020%**, lead 1.692%. This is below the lead's k = 5 (1.068%). One term converged to ω → 0.05° with amplitude 9122, i.e. it is really ≈ 8·a(S_t)·0.747^a(S_t)·S_t⁺. The formula is:
  0.93·0.933^|a(S_t) − a(S_{t-2})|·M_t⁺ + 21.6·0.697^a(S_t)·cos(41.88°·a(S_t) + 117°)·S_t⁺ + ≈8·a(S_t)·0.747^a(S_t)·S_t⁺ + 0.094·(a(S_t) + 0.92)²·S_{t-2}⁺

(B) Best single free damped cosine A·r^u·cos(ωu − φ)·v (`d2_k1_dcos.py`). I screened an (r, ω) grid over all value parts and all age arguments, including sums and a − 2b, refined r and ω freely, then added a second term greedily. Each term has 4 fitted numbers. Test results:
- (1,>1), k = 1: **8.168%**, lead 11.51%: 15.24·0.860^a(S_t)·cos(11.18°·a(S_t) − 67.6°)·S_t⁺. (The search found it as u = a(S_t) − 2a(S_{t-1}) = −a(S_t).)
- (1,>1), k = 2: **4.013%**, lead 6.90%, and also below the lead's k = 3 (4.29%). Formula: 7.68·0.9983^a(S_t)·cos(16.76°·a(S_t) − 39.3°)·S_t⁺ + ≈c·a(S_t)·0.84^(−a(S_t))·S_{t-2}⁺ (the second term is again a degenerate ω → 0 cosine, i.e. a u·r^u term).
- (>1,1), k = 1: 18.460%, lead 19.70%: 15.80·0.878^a(M_t)·cos(6.67°·a(M_t) − 60.1°)·S_t⁺.
- (>1,0), k = 1: 21.057%, lead 22.34%: ≈c·a(M_t)·0.80^a(M_t)·S_t⁺ (ω → 0 again).
- The k = 2 greedy step for (>1,0) and both steps for (>1,1) beyond k = 1 did not finish in time.

**What this means and what did not beat the front**
- The lead's fixed-eigenvalue candidate set is the main limit, not its search. Within the set, the beam search looks near-exact for k = 4, 5: the only miss is −0.006 pp at (>1,0), k = 5.
- Freeing the rates and frequencies beats every front entry I tested. The fitted rates and frequencies are far from the eigenvalues: decays 0.70–0.93 or growth 1.06–1.16, frequencies 11–38°. Two kinds of term do most of the work:
  - a damped cosine with free r and ω on the main age;
  - u·r^u, which appears as ω → 0 cosines. **The lead may want to add u·r^u explicitly as a term.**
- These gains cost extra fitted numbers, not extra terms.
- No improvement: relaxing the (>1,0), k = 5 front formula (my best relaxed subset scored 1.4597% on the fit set, above the front's 1.4565% fixed fit).
- Not tested for lack of time: 1/(1+u), log(1+u), degree-1 value functions such as max(x_t, S_{t-1}), and continuous swaps for k ≥ 3.
- All my comparisons put the lead's formula and mine on the same fit and test data. Every improvement except the direction-1 one exceeds 0.002 pp by far.

Files are in `C:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search\v_beat_special_B\`:
- direction 1: `d1_subset_search.py`, results in `d1_case<c>.txt` / `.json`
- data: `gen.py` writes `data_{fit,test}_c<c>.npz`
- relaxation: `d2_free.py`, results in `d2_relax_case<c>.txt` / `.json`
- test scores: `d2_test.py`, results in `d2_test_case4.txt`, `d2_test_case5.txt`
- free damped cosine: `d2_k1_dcos.py`, results in `d2_k1_case<c>.txt`
- downloaded fit Grams: `gram_c3_s1.npz`, `gram_c4_s1.npz`, `gram_c5_s1.npz`

The case (1,>1) relaxation (`d2_free.py 3`) and the case 4/5 runs of `d2_k1_dcos.py` may still be running in the background.