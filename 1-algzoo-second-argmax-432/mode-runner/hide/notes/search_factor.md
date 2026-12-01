## Result: four formulas. The clock term is a factor on the S⁺ coefficient, and it needs e = |a_S − a_M|, not the signed difference

**Files**
- Deliverable: c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\cand_factor.py. It defines `FORMULAS` with `clock5`, `clock6`, `clock7` and `clock10`, plus a generic `predict(q, p, plateau)`. The constants are written in the file and it needs only numpy. I checked it the way eval_candidates.py calls it: bench scores 4.186%, 3.994%, 3.876%, 3.809%.
- Fitting scripts and their outputs (.py and .txt only) are in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\factor\: steps f1 to f26, plus the helpers common_f.py, cstats.py, models.py, builder.py and diag_tools.py.
- The final scores are in factor\f24_final.txt. It refits every formula, matches the written constants, and runs report() by configuration.
- Seeds: fitting on seed 3 (2M states), model choice on seed 4 (2M states), the bench (seed 2) only for reporting. Seed 5 was never used. Data caches went to the scratchpad. Each run took under 2 minutes.
- Speed: inside a cell (a_M, a_S) every candidate is linear in (M⁺, S⁺, 1). So with per-cell sums of squares (cstats.py) a model fits in milliseconds. That made it possible to search all subsets of the parts exhaustively, 8k to 25k models per search, about 1 minute each.

**Notation**
- M = M_(t−1), S = S_t, a_M = age of M_(t−1), a_S = age of S_t, x⁺ = max(x, 0).
- Diagonal: a_S = a_M (x_t is a new maximum, and S_t is the old maximum). After: a_S < a_M. Before: a_S > a_M.
- e = |a_S − a_M| off the diagonal and e = a_M on it. Equivalently e = |a_S − age of M_t|, because M_t has age 0 at a new maximum. It is the age of the older input of the pair at the moment the younger one arrived.
- m = min(a_S, a_M) off the diagonal, 0 on it: the number of steps since that event.
- ω = 42.75° (main clock) and ρ = 0.9735 (runner eigenvalue) are network constants. They are not fitted and not counted as parameters.
- "Points" means percentage points of Var(y).

**General form**
- y = A·M⁺ + B·S⁺ + γ·max(a_M, a_S)
- A = 0 on the diagonal; A = a − δ·[a_M = 1] off it.
- B = (ℓ − δ·[a_S ≤ 1] + η·[e = 1] + j·[a_S > a_M ≥ 2])·g(e)·ρ^max(m−2, 0). The indicator terms act off the diagonal only. Off the diagonal, a_S ≤ 1 implies the "after" configuration.
- ℓ = c on the diagonal, b off it.
- g(e) = 1 + κ·cos(ω·φ). Off the diagonal, φ = max(e − e₀, 0) (a plateau); on the diagonal, φ = e − e₀.

**The four formulas** ("left" is the share of Var(y) left on the bench; the best possible is 3.49%):

| formula | fitted constants | left |
|---|---|---|
| clock5 (5 parameters) | a = 1.714, b = 5.305 (c = b), κ = 0.2904, e₀ = 2.762, δ = 1.042 | 4.19% |
| clock6 (6) | a = 1.871, b = 4.918, c = 5.587, κ = 0.3256, e₀ = 2.860, δ = 1.004 | 3.99% |
| clock7 (7) | a = 2.033, b = 5.080, c = 5.828, κ = 0.2959, e₀ = 2.911, δ = 1.099, γ = −0.06544 | 3.88% |
| clock10 (10) | no plateau (φ = e − e₀ everywhere); a = 2.052, b = 5.291, c = 5.749, κ = 0.3282 (diagonal and before), κ_R = 0.2606 (after), e₀ = 2.830, δ = 1.209, η = 0.9759, j = −0.2305, γ = −0.06621 | 3.81% |

clock5 written out:
- y = (1.714 − 1.042·[a_M = 1])·M⁺ + (5.305 − 1.042·[a_S ≤ 1])·(1 + 0.2904·cos(42.75°·max(e − 2.762, 0)))·0.9735^max(m−2, 0)·S⁺ if a_S ≠ a_M
- y = 5.305·(1 + 0.2904·cos(42.75°·(a_M − 2.762)))·M⁺ if a_S = a_M

clock7 written out:
- y = (2.033 − 1.099·[a_M = 1])·M⁺ + (5.080 − 1.099·[a_S ≤ 1])·(1 + 0.2959·cos(42.75°·max(e − 2.911, 0)))·0.9735^max(m−2, 0)·S⁺ − 0.06544·max(a_M, a_S) if a_S ≠ a_M
- y = 5.828·(1 + 0.2959·cos(42.75°·(a_M − 2.911)))·M⁺ − 0.06544·a_M if a_S = a_M

**By configuration on the bench.** Each cell gives the lack of fit, then the contribution to the variance left (share of the total).

| | new maximum | new runner-up (a_S = 0) | after (0 < a_S < a_M) | before |
|---|---|---|---|---|
| best possible | 1.06% | 0.89% | 0.73% | 0.81% |
| clock5 | 0.157, 1.23% | 0.113, 1.01% | 0.118, 0.96% | 0.087, 0.98% |
| clock6 | 0.047, 1.11% | 0.104, 1.00% | 0.114, 0.96% | 0.059, 0.92% |
| clock7 | 0.020, 1.09% | 0.100, 1.00% | 0.089, 0.91% | 0.040, 0.89% |
| clock10 | 0.0195, 1.08% | 0.085, 0.98% | 0.071, 0.87% | 0.033, 0.87% |

**References on the same bench**
- Values only (3 parameters: 1.631 M⁺ + 5.673 S⁺, and 6.162 M⁺ on the diagonal): 9.93%.
- A free A, B in every cell (about 170 parameters): 3.71%.
- Your harmonic models (23 to 43 parameters): 4.3% to 3.9%.
- On validation every model scores 0.03 to 0.04 points lower than on the bench.

**Pareto front (exhaustive search, f23; validation)**

| parameters | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 13 | 17 |
|---|---|---|---|---|---|---|---|---|---|
| left | 4.15% | 3.96% | 3.84% | 3.81% | 3.80% | 3.77% | 3.76% | 3.75% | 3.74% |

Beyond 10 parameters, each extra parameter buys less than 0.01 points.

**How the form was chosen**
1. **Base first.** I started from the values-only base, as the user suggested. Negative parts add nothing.
2. **Free tables (f1).** Arranged by configuration, e and m, the S⁺ coefficient follows one cosine in e in all three configurations, with the same phase. On the diagonal the free coefficient for e = 1..9 is 5.97, 7.06, 7.47, 6.84, 5.43, 4.04, 3.56, 4.13, 5.02, which is 5.5 + 2·cos(42.75°·(e − 3)) to within 0.3.
3. **Which correction.** I compared an additive term against a factor, the young-case parametrisations, how the e = 1 cases are handled, and a value-independent term (f2–f22). Then I searched all subsets of the parts (f8, f12, f14, f17, f19, f23).

**What I learned about the structure**
1. **The variable.** With the signed difference a_S − a_M the cosine gives nothing (9.85% → 9.81%, validation, with its own diagonal level). With e = |a_S − a_M| (a_M on the diagonal) and a phase e₀ it gives 9.85% → 6.72% for 2 parameters. When the after and before configurations may have their own phases, they fit the same value (e₀ = 2.7 to 2.9). So the signed form, which would need mirrored phases, is ruled out.
2. **Frequency: 42.75° is right.** Fitted values are 42.2° to 42.7°, and scans of ω have their minimum at 42.75° (f15, f21).
   - Before the e = 1 cases were handled, the fits wanted 34° to 37° (f2–f4). That was only because the e = 1 values sit above the cosine.
3. **Shape: a pure cosine.** Damping, a second harmonic or clipping each gain at most 0.01 points (f11).
   - κ ≈ 0.30 to 0.33, so S's coefficient is about ×1.3 at e ≤ 3 and ×0.7 at e ≈ 7, half a period (4.2 steps) later.
4. **Factor or term.** A factor on S's coefficient is best. At 7 parameters it leaves 3.93%, against 4.01% for an additive term and 4.21% for a factor on the whole formula.
   - The base has to be refitted. Freezing the 3-parameter base and fitting only κ and e₀ leaves 7.97% to 7.99%.
5. **One correction for all configurations.** The same κ and e₀ serve new maximum, after and before. Own amplitudes or phases per configuration gain at most about 0.01 to 0.03 points in the factor form.
   - What differs is the diagonal's level, c instead of b (0.19 points).
   - At a new maximum the formula has no maximum term at all. The coordinate holds the overtaken maximum like a runner-up, and the new maximum is not written yet, which fits with M_t not being needed.
6. **Young cases: one shared deficit δ ≈ 1.0 to 1.2** for an input at most one step old.
   - It applies to the maximum at a_M = 1 (coefficient about 0.85 to 0.93 instead of 1.7 to 2.05) and to the runner-up at a_S = 0 or 1 that arrived after the maximum.
   - This is neuron 5's pulse, which reaches the coordinate two steps after an input arrives.
   - One shared δ instead of separate young parameters: at 6 parameters, 5.53% → 4.50%.
   - Once the write is complete, the S term decays as 0.9735^(m−2), the runner eigenvalue. Fitting the decay gives 0.960 to 0.963 (gain 0.02 to 0.03 points). Without any decay it costs 0.25 points.
7. **The e = 1 cases** (e ≤ 2, off the diagonal): the factor stays at its peak.
   - The plateau φ = max(e − e₀, 0) costs no parameter and takes the 6-parameter model from 4.44% to 3.96%. An extra η·[e = 1] does about the same at +1 parameter.
   - On the diagonal the plain cosine is better (a plateau there gives 4.13%).
8. **What the factor means (f10, a diagnosis).** I added T⁺ (the third largest input, not one of the four) to each cell's fit. The variance left drops from 3.67% to 1.25%.
   - At e = 1–3, S's coefficient is 4.0–7.0 and T's is 0.8–2.1.
   - At e = 6–7, at the event or one step later, S's coefficient is −1.7 to −0.6 and T's is 6.1–8.4.
   - So the cosine measures whether the event that made the current pair overwrote the old runner-up in the coordinate. At e ≈ 7 the coordinate keeps the old runner-up, which matches report.md section 8. A formula in M and S alone sees this as a clock factor on S.
9. **The term γ·max(a_M, a_S), γ ≈ −0.065.** E[y | four quantities] is not scale-free, because the hidden inputs have a fixed scale.
   - It gains 0.12 points; a plain constant gains 0.08.
   - Diagnosis (f25): setting the hidden negative inputs to 0 changes y by −0.06 to −0.23, more for older pairs. It also removes the drift of clock6's residual with max(a_M, a_S): the slope goes from −0.017 to +0.005 per step.
   - The fitted γ is larger than this effect alone, because it trades off against the slopes. clock5 and clock6 are the scale-free formulas.
10. **Ratio forms.** y/M⁺ = A + B·S/M is the same family as above.
    - A quadratic in S/M per cell lowers the floor only from 3.67% to 3.63% (validation); a constant per cell lowers it to 3.57%. Nonlinear ratio functions are not worth their parameters.
11. **Where the remaining error is.** The largest lack of fit left is at a new runner-up and in the after configuration, in the young cells (m ≤ 1, e ≤ 4).
    - clock10 is 0.10 points above the per-cell linear floor (3.71%) and 0.32 points above the best possible.

I did not edit any CLAUDE.md.