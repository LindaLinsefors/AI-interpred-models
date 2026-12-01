MECHANISTIC ANGLE — RESULT

I found three formulas on a Pareto front: 5, 6 and 9 fitted numbers, leaving 4.03%, 3.93% and 3.87% of Var(y) on the bench. The best possible is 3.49%, and values only leave 9.93%. All three are in `cand_mech.py`, and they reproduce the fitted numbers exactly. The fitted numbers barely move with the data: refitting on seed 6 and validating on seed 7 changes them by at most 0.006 and the variance left by at most 0.008 points.

Files
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\cand_mech.py — `FORMULAS` = {mech5, mech6, mech9}, constants written in, nothing fitted at import.
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\mech\ — scripts with their .txt outputs:
  - `fit_final.py`: fits the exact form of `cand_mech.tables`.
  - `bench_final.py`: the final numbers.
  - `m1`–`m20`: the search.
  - `mlib.py`, `mforms.py`, `mgeneral.py`: helpers. The cell-statistics cache is in the scratchpad, not in mech/.
- Every model was fitted on seed 3 (4M states) and chosen on seed 4 (2M). The bench was used only in `bench_final.py`.

DEFINITIONS (all fixed by the two ages)
- Configurations:
  - diagonal: aS = aMp (x_t is a new maximum, S_t = M_(t−1)); e = aMp, m = 0.
  - after: aS < aMp; e = aMp − aS, m = aS.
  - before: aS > aMp; e = aS − aMp, m = aMp.
- e is the age of the maximum at the event that made the current pair; m is the number of steps since that event.
- x⁺ = max(x, 0), (m−2)⁺ = max(m−2, 0), and [·] is 1 if the condition is true, else 0.
- g(e) = cos(42.75°·(e − 1) − ψ) = cos(42.75°·(e − 2.84)), with ψ = 78.55°.
- Three numbers come from the weights and are not fitted:
  - λ = 0.9735, the eigenvalue of the runner mode.
  - 42.75°, the angle of the clock mode.
  - ψ (derivation below).

FORMULAS

mech5 (5 fitted numbers)
- Off the diagonal: y ≈ 0.9735^((m−2)⁺)·[1.930·Mp⁺ + (5.039 + 1.591·g(e) + 1.167·[e = 1])·S⁺] − 1.167·([aMp = 1]·Mp⁺ + [aS < aMp and aS ≤ 1]·S⁺)
- On the diagonal: y ≈ (5.646 + 1.591·g(aMp))·Mp⁺
- Fitted numbers: a = 1.930, b = 5.039, a_diag = 5.646, G = 1.591, δ = 1.167. The same δ is used in three places.

mech6 = mech5 plus k: in "after", the write is G·g(e)·(S⁺ − k·Mp⁺).
- Off the diagonal: y ≈ 0.9735^((m−2)⁺)·[(2.010 − 0.266·g(e)·[aS < aMp])·Mp⁺ + (4.939 + 1.781·g(e) + 1.172·[e = 1])·S⁺] − 1.172·([aMp = 1]·Mp⁺ + [aS < aMp and aS ≤ 1]·S⁺)
- On the diagonal: y ≈ (5.584 + 1.781·g(aMp))·Mp⁺
- Fitted numbers: k = 0.149 (so k·G = 0.266).

mech9 = mech6 plus a separate base and phase for "before", and a separate step for the runner-up.
- Fitted numbers: a = 2.015, b = 5.121 (after), b_before = 4.770, a_diag = 5.569, G = 1.826, k = 0.190.
- δ = 1.102 for the maximum's step and the e = 1 bump; δ_S = 1.327 for the runner-up's step.
- "before" uses g_b(e) = cos(42.75°·(e − 1) − 72.98°), which peaks at e = 2.71.

Bench (seed 2). Per configuration, the entry is the share of the total Var(y) left in that configuration's states; the four entries add up to the total. Best possible in parentheses.

| formula | all | new maximum | new runner-up (aS = 0) | after (0 < aS < aMp) | before | lack of fit | second test set (seed 5) |
|---|---|---|---|---|---|---|---|
| best possible | 3.49% | 1.06% | 0.89% | 0.73% | 0.81% | — | 3.45% |
| values only (3) | 9.93% | 2.05% | 2.28% | 2.33% | 3.28% | — | 9.85% |
| mech5 (5) | 4.03% | 1.14% | 1.02% | 0.92% | 0.94% | 0.0877 ± 0.0006 | 3.97% |
| mech6 (6) | 3.93% | 1.12% | 0.99% | 0.89% | 0.93% | 0.0716 ± 0.0005 | 3.88% |
| mech9 (9) | 3.87% | 1.11% | 0.99% | 0.87% | 0.89% | 0.0614 ± 0.0004 | 3.82% |

For comparison: free cells (~170 numbers) leave 3.71%, and the earlier harmonic models (23–43 numbers) left 4.3–3.9%.

HOW I CHOSE THE FORM
Each term comes from the update rule of the runner coordinate. On a phone screen, read this list as the five terms (A–E) and the selection method (F).

A. The event write.
- When the current pair is made, the comparators that x switches off write c_n·(x − θ_n) into the coordinate. The c_n are 1.41, −0.20, −5.38 and 4.10 for neurons 1, 6, 7, 8.
- The thresholds θ_n swing with the clock, so this write has the form G·g(e)·S⁺.
- The phase can be derived from the weights. With all comparators off, the clock part of the write is −2·Re(z·λ_clock·κ_C), where κ_C = Σ over n in {1, 6, 7, 8} of ℓ_runner[n]·r_clock[n] = 2.34∠108.2°.
- So the write peaks at clock phase 180° − 108.2° = 71.8°. The clock's first step is 36°, not 42.75°; adding the 6.75° difference gives ψ = 78.55°, i.e. a peak at e = 2.84.
- Fitting ψ gives 76.6–77.1° and saves only 0.005 points, so I fixed it at the derived value (`m9_phase_from_weights`).

B. The pulse timing.
- Neuron 5 writes each input two steps after it arrives, so an input of age 0 or 1 is short by δ.
- Fitted freely, the step is 1.16 for the maximum and 1.16 for the runner-up, so I tied them.
- The split by source (`m12_sources`) explains both steps:
  - For the maximum: neuron 5 adds +2.11, and the clip of neuron 0 that comes with it removes 0.78, net +1.25.
  - For the runner-up: neuron 5 adds +1.10 (after its threshold Θ₅ and the suppression by neuron 8), and the clips add +0.10, net +1.23.
- That the two nets are equal is a coincidence.

C. e = 1, the two inputs arrived on consecutive steps.
- Here the thresholds are set directly by neuron 4's pulse (the launch), not by the clock.
- The launch write, −ℓ_runner[C]·W[C,4], is 4.42 per unit. That is 0.99 of the clock write's peak of 4.45. So at e = 1 the write sits at the cosine's peak, not at g(1) = 0.20.
- In the formula this is the bump +δ·[e = 1]·S⁺. Fitted freely, the bump is 0.9–1.3, the same as δ.
- Using g(1) = 1 taken from the weights instead fits exactly as well at 5 numbers (4.03% on the bench). I kept the bump because the larger formulas fit better with it (6 numbers: 3.89% against 3.92% on validation).
- On the diagonal with aMp = 1, the launch bump and the missing neuron-5 write cancel. The split by source shows both: neuron 5 contributes 1.18 there against 2.8 for older maxima, while the comparator write is already 3.87 against 3.93–4.28.

D. The decay.
- From m = 2 on, the coordinate decays by λ = 0.9735 per step.
- Fitted freely, the decay rates are 0.97–0.98.
- Without the decay, validation is 4.24% instead of 3.99%.

E. The diagonal constant a_diag.
- On the diagonal the coordinate still holds the old pair. S_(t−1) is unknown there, so the diagonal needs its own constant.

F. Selection.
- Greedy backward elimination from 17 parameters (`m6`), then forward selection (`m8`), ties where the fit made numbers equal (`m7`), and fixing the numbers the weights give (`m10`, `m14`).

WHAT I LEARNED
1. Your guess is right. The age enters as G·cos(42.75°·(|aS − aMp| − 2.84))·S⁺, in the stored coefficient of the runner-up, which then ranges from 3.4 to 6.6 per unit (mech5).
   - On the diagonal the age is aMp itself. This is the same rule if it is stated with the ages of M_t and S_t, because the new maximum x_t has age 0.
   - The peak at 2.84 steps comes from the weights.
2. The frequency is the clock's, once pulse timing is in the model (`m20`).
   - With pulse timing, the fitted ω is 43.1°, and the peak stays at e ≈ 2.80 for every ω tried.
   - Without the pulse terms, the best ω is 34–36°. That explains the earlier scan result of about 40°.
3. The split by source confirms where the e-dependence comes from.
   - Mainly neurons 8 (+4.10) and 7 (−5.38).
   - On the diagonal, the summed comparator write over aMp = 1..9 is 3.87, 3.93, 4.28, 3.50, 2.06, 0.66, 0.11, 0.56, 1.37: peak at 3, trough at 7.
   - Neuron 5 partly compensates. In "after" at m = 2 it rises from 1.73 to 2.91 for e = 1..7, because it is not suppressed when neuron 8 stayed on.
4. "Values first, then a correction" works, but both age corrections are needed.
   - Values only: 9.85% (validation).
   - Values plus the cosine: 7.19%.
   - Values plus the pulse steps: 7.06%.
   - Both, but without the e = 1 bump: 5.07%.
   - Both with the bump (mech5): 3.99%.
   - The young states are 44% of all states: aS ≤ 1 in "after", and aMp = 1.
5. In young cases the coefficient falls short of its m ≥ 2 value by about δ.
   - "before", m = 1: the coefficient of Mp is 0.84, i.e. only neuron 4's write; it becomes 2.10 at m = 2.
   - "after", m ≤ 1: the coefficient of S is 1.0–1.6 below its value at m = 2.
6. Where the mechanism-based form falls short.
   - The cosine is not the limitation. A free 9-value shared g(e) gains only 0.03 points. Free shapes per configuration (32 numbers) reach 3.80% (validation), against 3.67% for free cells.
   - The remaining 0.2 points are spread over many young cells (`m16`). Three effects the formula does not have:
     - The step δ depends on e, because neuron 5 is suppressed when neuron 8 was off. The free-cell steps for e = 1..7 are 1.01, 1.59, 1.06, 0.81, 0.96, 1.36, 1.30.
     - The all-off write at an overtaking has a different shape from the partial write of a new runner-up.
     - In "before" at m = 1, the coefficient of Mp falls from 0.84 to 0.56 as e goes from 1 to 8.
   - Linear-per-cell itself misses 0.18 points (3.67% against 3.49%). Per-cell negative parts, an intercept and terms in S⁺/Mp⁺ recover it (3.50%). Global versions of those terms add only 0.03–0.05 points (`m18`, `m19`).