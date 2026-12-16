## Summary
I beat the lead's fronts in all three special cases. The one gap that costs no extra fitted numbers is in (0,1) at k = 2 to 5 and in (1,0) at k = 1 and 3: products of eigenvalue powers of two different ages, and pure exponentials at the clock moduli. Direction 1 found one search failure, in (1,0) at k = 4. The largest gains per term come from free decay rates and free low frequencies (15 to 25°, about half the clock). Each of those adds 1 or 2 fitted numbers per term.

## Method
- Fresh states, inputs N(0,1). Fit set: seed 41, 20M natural states. Test set: seed 43, 48M natural states.
- Test states per case: 2,401,358 in (0,1); 6,173,385 in (0,>1); 2,398,220 in (1,0).
- Every f depends only on the ages, so all Gram entries are sums over age cells: 57 cells in (0,1) and (1,0), 113 in (0,>1).
- **Pipeline check.** Refitted on my fit set, the lead's front formulas score within sampling noise of the reported values (difference ≤ 0.025 pp at k = 1). A row-level recomputation of two results matches to 4 digits.
- Every comparison below is paired on my test set. "lead" means the lead's front formula refitted on my fit set and scored on my test set.

Notation:
- In (0,1) and (1,0): A = a(S_{t−1}) = a(M_{t−2}) and B = a(S_{t−2}). In (0,1), M_{t−1} = S_t = x_{t−1} and M_{t−2} = S_{t−1}; in (1,0), M_t = M_{t−1} = x_{t−1}, S_t = x_t and M_{t−2} = S_{t−1}.
- In (0,>1): A = a(S_t) = a(M_{t−1}), and M_{t−1} = S_t.
- Fitted numbers = linear coefficients (2 for a cosine with free phase) plus every rate or frequency that is not a network eigenvalue. The eigenvalue moduli 0.735, 0.837, 0.937, 0.951, 0.9735 and 1.0099, and the frequencies 42.75° and 83.28°, cost nothing.
- Rates and frequencies picked from a grid count as fitted. "Refined" means Nelder–Mead on those numbers.

## Direction 1: search failures inside the lead's candidate set
Searched on the lead's own fit Gram (seed 1) for k = 4 and 5. Methods: pair-swap from the lead's top 10 (drop two terms, add the best pair), 4000 (k = 4) or 3000 (k = 5) random starts with single swaps, and a beam of width 20,000 with 80 extensions per subset.

**One beat: (1,0), k = 4, groups [8, 215, 386, 580].**
- Fit 1.0743% against the lead's 1.0986%. On my test set 1.0724% against 1.0976%.
- 5 fitted numbers, the same as the lead's.
- Formula: y ≈ 1.01·0.9735^A·M_t⁺ + 1.64·0.951^(1−A)·cos(42.75°·(A − 3.24))·S_{t−1}⁺ + 4.59·0.9735^A·S_t⁺ + 0.589·A·S_{t−2}⁺
- It is the lead's k = 3 front with the 0.9735^A·S_{t−1}⁺ term replaced by the damped clock and an A·S_{t−2}⁺ term added.

No better subset was found for (0,1) at k = 4 and 5, (0,>1) at k = 4 and 5, or (1,0) at k = 5: the lead's best was reproduced exactly each time.

## Direction 2: gaps in the candidate set
I built a larger candidate set:
- **Rates and frequencies on a grid:** r ∈ {0.5 … 1.2} (17 values) × ω ∈ {0, 15, 25, 33, 38, 42.75, 46, 52, 60, 70, 83.3, 100, 124.8, 150, 180°}.
- **More age arguments:** a+b and a−2b, besides the lead's ones.
- **Other smooth f:** log(1+|u|), 1/(1+|u|), u, u².
- **Products** r₁^(age)·g(other argument), in (0,1) and (1,0) only.

The search was a beam of width 800 with swap refinement. I also ran an eigenvalues-only version (products plus pure powers of the eigenvalue moduli, nothing fitted beyond the linear coefficients) for (0,1) and (1,0). Not done: products in (0,>1), and an eigenvalues-only run for (0,>1).

### (a) Eigenvalues only: same number of fitted numbers as the lead

**(0,1):**

| k | lead | new | gain | fitted numbers |
|---|---|---|---|---|
| 2 | 2.0855% | 1.8926% | 0.19 pp | 2 |
| 3 | 1.0354% | 0.9590% | 0.08 pp | 4 |
| 4 | 0.5447% | 0.5184% | 0.03 pp | 6 |
| 5 | 0.3974% | 0.3714% | 0.03 pp | 7 |
| 1 | 3.9105% | 3.9065% | 0.004 pp | 1 |

The k = 1 gain is marginal. Formulas:
- k = 2: 4.071·0.951^(B+|A−B|)·S_{t−2}⁺ + 6.478·0.951^A·S_t⁺
- k = 3: 6.082·(1.0099·0.951)^A·S_t⁺ + 0.898·0.951^B·0.837^(−A)·cos(42.75°A + 143.3°)·S_{t−1}⁺ + 1.388·0.9735^B·0.837^(−A)·S_{t−2}⁺
- k = 4: 5.541·(1.0099·0.9735)^A·S_t⁺ + 28.51·0.951^(A+B)·cos(42.75°A − 3.4°)·S_{t−1}⁺ + 24.51·0.951^B·cos(42.75°A − 179°)·S_{t−1}⁺ + 0.774·(0.951/0.735)^A·S_{t−2}⁺

**(1,0):**
- k = 1: 9.3780% → 9.3075% with 6.743·1.0099^B·0.9735^A·S_t⁺ (1 number).
- k = 3: 2.1491% → 2.0308% (3 numbers) with 0.987·1.0099^B·0.9735^max(A,B)·M_t⁺ + 3.049·(0.951·0.9735²)^A·S_{t−1}⁺ + 4.401·0.951^B·0.9735^(A−2B)·S_t⁺
- k = 2 gains only 0.005 pp (marginal).
- At k = 4 and 5 this beam does not beat the front (1.2516% and 0.5096%). My eigenvalues-only set lacks the growth 1/0.951 that the lead's 0.951^(1−A) terms contain.

### (b) Free rates and frequencies: more numbers per term
These are the best grid formulas. Refined values are only 0.01 to 0.06 pp lower; two refined fits degenerated (ω → 0 with amplitude about 10⁴, mimicking a linear term), so I quote grid values.

**(0,>1):**

| k | lead | new | fitted numbers |
|---|---|---|---|
| 1 | 15.2581% | 11.5347% | 2 |
| 2 | 6.2995% | 1.6737% | 8 |
| 3 | 2.1849% | 1.3126% | 11 |
| 4 | 1.1454% | 1.0580% | 15 |
| 5 | 0.9317% | 0.7992% | 17 |

- k = 1: 9.344·0.90^A·S_t⁺. A free decay rate of 0.90 replaces the runner's 0.9735; no pure exponential near 0.90 is in the lead's set.
- k = 2: 12.9·0.81^A·cos(30°A − 98°)·S_t⁺ + 1.731·1.25^A·cos(15°A − 97.9°)·S_{t−2}⁺
- At equal fitted numbers the lead still wins from k = 2 up: the lead's k = 5 has 8 numbers and leaves 0.93%.

**(0,1):**

| k | lead | new | fitted numbers |
|---|---|---|---|
| 2 | 2.0855% | 1.7301% | 4 |
| 3 | 1.0354% | 0.5988% | 6 |
| 4 | 0.5447% | 0.4444% | 10 |
| 5 | 0.3974% | 0.3225% | 13 |

- k = 2: 5.438·1.0099^(−A)·S_t⁺ + 2.808·0.937^A·cos(25°A − 88.6°)·S_{t−1}⁺
- k = 3: 5.632·1.0099^B·0.9735^max(A,B)·S_t⁺ + 1.131·1.2^A·cos(25°A − 43°)·S_{t−1}⁺ + 0.726·(0.9735/0.735)^A·S_{t−2}⁺

**(1,0):**

| k | lead | new | fitted numbers |
|---|---|---|---|
| 2 | 4.4621% | 4.1810% | 5 |
| 3 | 2.1491% | 1.8134% | 8 |
| 4 | 1.0976% | 0.5603% | 6 |
| 5 | 0.5059% | 0.4325% | 8 |

- k = 4: 0.943·1.0099^(A−B)·M_t⁺ + 1.284·1.195^A·cos(25°A − 45.4°)·S_{t−1}⁺ + 4.414·1.0099^B·0.9735^max(A,B)·S_t⁺ + 0.598·1.0099^B·(1/0.735)^A·S_{t−2}⁺
- This k = 4 formula with 6 numbers (0.5603%) is close to the lead's k = 5 with 7 numbers (0.5059%).

## What did not beat the front, or was not tried
- **Did not beat:** k = 1 in (0,1) without free numbers (0.004 pp). k = 2 in (1,0) without free numbers (0.005 pp). The smooth functions log and 1/(1+u) never entered a winning formula; u² entered only on negative parts at k = 5.
- **Not tried:** other functions of the values (max(x_t, S_{t−1}), differences), simulated annealing, and products or an eigenvalues-only run in (0,>1).
- **Caveat:** some winners use eigenvalue ratios as growth rates, such as (0.9735/0.735)^A, which follows from a − 2a(M_{t−2}) = −A in these cases. They cost no fitted number, but they come from choosing among many combinations.

## Files
Everything is in `C:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search\v_beat_special_A\`:
- **Scripts:** `gen.py` (data), `cellfit.py` (cell statistics and search), `check_lead.py`, `search_ext.py` (`<case> [noprod|prod eig]`), `dir1.py`, `eval_dir1.py`, `summ2.py` (results with fitted numbers counted), `rowcheck.py`.
- **Results:** logs `ext*.log` and `dir1_*.log`; pickles `ext_case*.pkl`.
- **Large data:** `data_*.npz` (about 1 GB) and `grams\`, the lead's seed-1 Grams. Both can be deleted.