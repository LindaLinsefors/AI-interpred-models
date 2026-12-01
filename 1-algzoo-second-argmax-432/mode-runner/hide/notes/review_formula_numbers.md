NUMBERS REVIEW of 1-algzoo-second-argmax-432/mode-runner/formula.md

Paths below are relative to mode-runner/hide/formula/ unless stated otherwise. My scripts and outputs:
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_numbers\r1_bench.py → r1_bench.txt (both cached test sets and the weights; about 2 s)
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_numbers\r2_fits.py → r2_fits.txt (refits on seed 1, 2,000,000 states, scored on the seed-2 test set; about 6 min)
I ran both with python -B. No __pycache__ was written and nothing under reverse-engineered-networks/ changed.

FINDINGS (most serious first)

1. Section 4, bullet 2 (line 74): "Negative parts and a constant gain 0.01 points."
   What is wrong: the gain is 0.08 points, not 0.01, and that is half of the 0.15-point gap to the best function of the two values. No file gives 0.01.
   Evidence: factor/f1_tables.txt lines 4–8 give 9.9320% on the test set for the values alone and 9.8536% with negative parts and a constant. My refit (r2_fits.txt lines 4–7) gives 9.932% for the values alone, 9.903% with negative parts, 9.854% with a constant, and 9.851% with both.
   Replacement: "Negative parts and a constant gain 0.08 points (9.85%). Almost all of the gain comes from the constant (the negative parts alone give 0.03 points), and a constant breaks the scaling (section 6)."

2. Section 8, bullet "The formula as printed in section 1" (line 187): "It differs from the agent's code by at most 0.009."
   What is wrong: 0.009 is not the difference between the printed formula and the agent's code.
   Evidence:
   - The 0.009 is check_mech5.txt line 6, measured over only 20,000 states. That script compares cand_mech with its own version, which keeps the unrounded fitted constants (check_mech5.py line 42: 1.9301, 5.0389, 5.6457, 1.5908, 1.167) and rounds only the peak.
   - The printed formula with rounded constants (identical to formula_final.with_ages) differs from cand_mech's mech5 by up to 0.021 on seed 2 and 0.022 on seed 5, with a mean of 0.002 (r1_bench.txt lines 2 and 6). The largest differences are on the diagonal at a_M = 5 with M ≈ 2.9, coming from 5.65 against 5.6457.
   - The variance left agrees: 4.028% against 4.027%, and 3.971% against 3.970%.
   Replacement: "Its predictions differ from the agent's code (unrounded constants) by at most 0.022 (mean 0.002) on the 400,000 test states, and its variance left by 0.001 points."

3. Section 3, last sentence (line 67): "gives the same numbers within 0.06 points."
   What is wrong: the claim fails for the values-only formula and for every scale-free number, and the differences are a shift, not scatter.
   Evidence (eval_candidates.txt; r1_bench.txt lines 19–38):
   - Values only: 9.932% against 9.847%, a difference of 0.085 points.
   - Scale-free numbers differ by 0.32 to 0.71 points (46.18% against 45.47% for the values).
   - Every difference has the same sign: seed 5 is lower for all 18 formulas, by 0.044 to 0.085 points, and the best possible is lower by 0.047.
   Replacement: "A second test set (seed 5) gives every variance left 0.04 to 0.09 points lower (best possible 3.45% against 3.49%) and every scale-free number 0.3 to 0.7 points lower. The order of the formulas is the same."

4. Seed-5 provenance:
   - Section 1, last paragraph (line 40): "a second set of 200,000 that no search used".
   - Section 3 (line 67): "built after the searches had finished".
   - Section 8 (line 185): "the second test set that no search used".
   What is wrong: the timing claim is contradicted by the file times, and two agents scored on the set. No agent reports fitting or selecting on it (the factor agent says "Seed 5 was never used", search_factor.md line 7).
   Evidence:
   - bench_normal_seed5.npz was last modified at 22:06:12. The agents' outputs run from 22:07:32 (factor/f1_tables.txt) to 22:51.
   - The mechanistic agent scored its final formulas on seed 5: search_mech.md table, column "second test set (seed 5)"; mech/bench_final.txt lines 9, 18, 27, 36, 45.
   - The harmonic agent did too: search_harm.md line 33 ("On the lead's untouched seed-5 set …"); harm/h20_fresh.txt.
   Replacement:
   - Section 3: "A second test set (seed 5), built before the searches started and used by none of them for fitting or selection (two agents scored their final formulas on it), …"
   - Sections 1 and 8: "that no fit or selection used".

5. Section 5.1, last paragraph (line 91): the ladder 9.85 / 7.19 / 7.06 / 5.07 / 3.99.
   What is wrong: the numbers match the agent's output (mech/m11_variants.txt lines 1, 3, 5, 7, 15), but the labels do not describe the models (mech/m11_variants.py lines 29–37):
   - The 7.19% model has no decay.
   - "With the young step 7.06%" is decay + young step + the same step as the e = 1 bump.
   - The 5.07% model includes the decay.
   - A model with only the young step (no decay, no bump) leaves 7.27% on the test set (r2_fits.txt line 13).
   My refits of the agent's models on the test set give 9.93, 7.23, 7.12, 5.12 and 4.03%, and 4.28% without the decay (r2_fits.txt lines 11–17). The agent's validation numbers are 0.04–0.06 points lower throughout.
   Replacement: "The mechanistic agent tested the parts on its validation set (`mech/m11_variants.txt`): the values only leave 9.85%; with the cosine (no decay) 7.19%; with the decay and the young step, the same step also at $e = 1$, but no cosine 7.06%; with the cosine, the decay and the young step but no $e = 1$ bump 5.07%; the whole formula 3.99%, and 4.24% without the decay. Refitted on seed 1 and scored on the test set, these are 9.93%, 7.23%, 7.12%, 5.12%, 4.03% and 4.28%."

6. Section 1, item 4 (line 36): "5.4–6.2 and 0.7–0.8 … but 0.4–1.6 and 3.7–5.0 …".
   What is wrong: these ranges hold only for the two groups with a_new ≥ 2 (check_T.txt lines 5–8). The section-7 rows for the other groups give different numbers:
   - x_t a new runner-up (check_T.txt lines 9–10): S 4.0–5.0 and T 1.1–2.0 at e = 1–3; S −1.4 to −1.3 and T 6.4–6.7 at e = 6–7.
   - The diagonal (line 12): T 1.0–1.6 at e = 1–3 and 7.8–8.4 at e = 6–7.
   Replacement: "Fixing the third largest input $T_t$ as well, in the states whose event is at least two steps old the coefficient of $S_t^+$ is 5.4–6.2 and that of $T_t^+$ 0.7–0.8 when the older input was 1–3 steps old at the event, but 0.4–1.6 and 3.7–5.0 when it was 6–7 steps old. At the event itself ($x_t$ a new runner-up) the contrast is larger: 4.0–5.0 and 1.1–2.0, against −1.4 to −1.3 and 6.4–6.7 (section 7)."

7. Section 5.1, "The cosine" bullet (line 84), and the first paragraph (line 81).
   What is wrong:
   - "78.8° when the older input is 3 steps old at the event, and 42.75° less per step before that" contradicts its own source. check_mech5.txt line 3 gives 42.75° at e = 2 and 78.75° at e = 3, which are 36° apart, because the clock's first step is 36° (report_v2.md section 5, line 362; section 7.4, lines 629–631).
   - The value 2.84 extrapolates from e = 3 at 42.75° per step. Interpolating between the two actual phases gives 2.81 (r1_bench.txt lines 43–44). The data prefer 2.80: my scan (r2_fits.txt lines 24–29); mech/m20_omega_scan.txt ("peak at e = 2.80"); mech/m10_compact.txt (fitted ψ 76.58°, i.e. 2.79).
   - "The numbers 42.75°, 2.84 and 0.9735 come from the weights" omits that 2.84 also uses the 36° first step.
   Replacement (line 84): "The phase at the event is that of $\lambda_{\text{clock}} z$: 42.75° when the older input is 2 steps old at the event and 78.8° when it is 3 steps old (the clock's first step after a new maximum is 36°, `report_v2.md`, sections 5 and 7.4). Counting back from $e = 3$ at the formula's 42.75° per step, the peak is at $e = 3 - (78.8° - 71.8°)/42.75° = 2.84$. Interpolating between the phases at $e = 2$ and 3 gives 2.81, and a free fit puts it at 2.80."
   Replacement (line 81): "42.75° and 0.9735 are eigenvalues of the resting map; 2.84 follows from the weights together with the clock's 36° first step."

8. Fitted frequencies:
   - Section 1, item 3, bullet 1 (line 31): "42.2° to 43.1°".
   - Section 5.4, last paragraph (line 140): "34° to 40° … and at 42.2° to 43.1°".
   What is wrong: these are agent numbers, not marked as such, and the ranges do not match the sources.
   Evidence:
   - With an e = 1 term (or the sparse agent's large term sets), 42.0° to 43.1°:
     - factor 42.15–43.12 (f6_forms.txt lines 25 and 27; f15_compact.txt line 16; f21_plateau.txt line 20; f4_specs.txt line 29)
     - harm H11 and H14: 42.74° and 42.71° (h15_frequency.txt lines 4–5)
     - mech 43.13° (m20 line 11)
     - sparse 42.0° with 16 terms and 42.5° with 20 (select_final.txt lines 37–38)
     - my refit of the section-1 structure: 42.50° (r2_fits.txt line 32)
   - Without an e = 1 term, 33° to 38°:
     - mech 34–36°
     - factor 34.3–36.8°
     - harm 33.3–34.6° with the young terms (h06 line 10, h18 line 9) and 38.3° for H5
     - sparse 33.75–38.3°
     - my refits: 34.0–34.5°, with or without the young step (r2_fits.txt lines 33–35)
   - The only source for 40° is an "earlier scan" mentioned in search_mech.md line 98, with no file. The values in between are harm H7 (e = 1 term on $M_{t-1}^+$ only) at 40.7°, and the sparse agent's 8–12-term sets at 40.0–41.5°.
   - The young terms do not matter: with the young step but no bump the fitted frequency is still 34.0°.
   Replacement (item 3): "The frequency is the clock's: the agents' fitted values are 42.0° to 43.1° once an $e = 1$ term is in (42.5° for the formula of section 1)."
   Replacement (5.4): "For the same reason, a free frequency comes out at 33° to 38° in models without an $e = 1$ term, with or without the young step, and at 42.0° to 43.1° in the agents' larger models with it."

9. Section 8, first bullet (line 184): "its peak at e ≈ 2.4 to 3.0 on the coefficient of $S_t^+$".
   What is wrong: this holds for the agents' formulas with an e = 1 term (2.36–3.05 by configuration; harm/h18_variants_bench.txt lines 15–17, cand_mech, cand_factor). The smallest formulas peak at 2.11: H5 (h18 line 14) and sparse_5 both use sin(42.75° e). sparse_3 puts the clock term on $M_{t-1}^+$ (search_sparse.md line 13).
   Replacement: "… with its peak at $e \approx 2.4$ to 3.0 on the coefficient of $S_t^+$ (at 2.1 in the smallest formulas, which have no $e = 1$ term) …"

10. Section 5.1, "The step for young inputs" (line 86): "1.25 for the maximum (neuron 5: +2.11; the clip of neuron 0 that comes with it: −0.78)".
    What is wrong: 2.11 − 0.78 = 1.33, not 1.25, and the −0.78 is not neuron 0 alone. The text does mark the split as unchecked.
    Evidence: mech/m12_sources.txt line 41 attributes the rest to neuron 9 (−0.07) and the input term (−0.02). "wave clips" there is the sum over all clipped wave neurons (m12_sources.py line 35), not neuron 0 alone.
    Replacement: "(neuron 5: +2.11; the clipped wave neurons together: −0.78; neuron 9 and the input term: −0.09)".

11. Same bullet: "The deficit is the same for the maximum ($a_M = 1$) and for a runner-up that arrived after it ($a_S \le 1$)."
    What is wrong: this is the mechanistic agent's claim (1.16 and 1.16, search_mech.md line 68), not marked. When the two steps are fitted separately, the runner-up's comes out larger.
    Evidence: my refit gives 1.11–1.14 for the maximum and 1.24–1.25 for the runner-up, a gain of 0.01 points (r2_fits.txt lines 21–22). mech9 has 1.10 and 1.33 (cand_mech.py line 31). The harmonic agent has 1.1–1.2 and 1.3–1.6 (search_harm.md lines 78–79).
    Replacement: "The deficit is nearly the same for the maximum and for a runner-up that arrived after it: fitted separately it is 1.1 and 1.25 (1.10 and 1.33 in mech9), and sharing one number costs 0.01 points."

12. Section 2, table "share of states" (lines 51–53): 18.0%, 49.9% (of which 17.7%), 32.2%.
    What is wrong: these are sample shares of the seed-2 test set. The exact population shares are 17.9%, exactly 50.0% at every t (of which 17.9% with a_S = 0), and 32.1% (r1_bench.txt line 16; the new-maximum share is the mean of 1/(t+1) over t = 2..9). report.md gives 17.9% for both of the first two. "of which 17.7%" also reads as a share of the 49.9%.
    Replacement cells: "17.9%" | "50.0%, of which 17.9% of all states with $a_S = 0$" | "32.1%".

13. Section 5.4, intro (line 130): "Each model below was fitted on seed 1."
    What is wrong: not the last row. The formula of section 1 has the mechanistic agent's constants, fitted on seed 3 (cand_mech.py line 21).
    Replacement: "The first four models were fitted on seed 1; the last row is the formula of section 1 with its constants as printed (fitted by the mechanistic agent on seed 3). All five are scored on the test set."

14. Section 6, last bullet (line 162): "It is the reason clock7 and clock10 do well in the scale-free measure."
    What is wrong: sparse_16 has a constant (−0.25), which also breaks the scaling, and it does as well: 19.85% against 19.86% for clock10 (eval_candidates.txt lines 19 and 75).
    Replacement: "… It is the reason clock7 and clock10 do well in the scale-free measure; sparse_16, whose constant also breaks the scaling, does as well (19.9%)."

15. Nit, section 5.2 (line 103): "best possible 18.4%" is the seed-2 value. For the second set it is 18.1% (eval_candidates.txt line 2). Add "(second set 18.1%)".

AGENT NUMBERS NOT REPRODUCED BY THE LEAD'S OWN SCRIPTS
For each: where it comes from, whether formula.md marks it as an agent number, and what my scripts found.
- 1.25 / 1.23, +2.11, −0.78 (5.1, 8): mech/m12_sources.txt. Marked ("I did not check this split"). I did not reproduce the split either; see finding 10.
- 4.42 and 0.99 (5.1, 8): mech/m9_phase_from_weights.txt. Marked ("Not checked by me"). Reproduced from the weights: 4.419 and 0.993 (r1_bench.txt line 42), so this caveat can go.
- Five fitted constants 1.93, 5.04, 5.65, 1.59, 1.17: mechanistic agent, seed 3; the lead only scores them. Not marked (only named "mech5" in section 6). My refit on seed 1 gives 1.933, 5.032, 5.645, 1.594, 1.171 (r2_fits.txt line 16).
- e = 1 bump "fitted freely 0.9 to 1.3": search_mech.md line 77. Not marked. Reproduced: 1.22–1.25 (r2_fits.txt lines 20 and 22).
- Decay "fitted freely 0.96 to 0.98": factor 0.960, mech 0.97–0.98, harm 0.972–0.974. Not marked. Within the section-1 formula the best rate is 0.975 (r2_fits.txt line 23).
- "Without any decay … about 0.25 points": mech validation 4.24 against 3.99, and factor. Not marked. Reproduced: 4.275% against 4.028% on the test set.
- Ladder 9.85 / 7.19 / 7.06 / 5.07 / 3.99: mech validation. Marked, but mislabelled (finding 5).
- 42.2° to 43.1° and 34° to 40°: agents. Not marked; see finding 8.
- "As a factor on the whole formula it is worse": the factor agent (4.21% against 3.93%), harm (4.66% against 4.53%) and sparse (7.32% against 7.22%). Not marked and given without a number. Reproduced: 4.22% against 4.03% (r2_fits.txt lines 38–40).
- "1.77 M + 5.31 S … 10.6%": factor/f2_ladder.txt lines 5–6 (10.61%). Not marked. Reproduced: 1.767, 5.314, 10.611% (r2_fits.txt line 8).
- "Deficit the same": mech. Not marked; see finding 11.
- 2.4–3.0, 1.0–1.6, 14,500 terms (14,510 in search_sparse.md), "mainly a constant": marked as agents' findings in section 8 / section 6.
- 9.78%: lead's own data (fdata v_vals), but no output file prints it. Reproduced: 9.778% ± 0.029 (r1_bench.txt line 12). report.md gives 9.75% for the same quantity, which agrees within 1 s.e.

CHECKED AND FOUND CORRECT
- Formula identity. The section-1 equations equal formula_final.py's values_only and with_ages exactly. cand_mech's mech5 has the same structure with unrounded constants and peak 2.8374 (ψ = 78.55°). My re-implementation from the printed text reproduces 4.03% and 3.97%, all four per-configuration cells, and 22.0% and 21.6% (r1_bench.txt lines 2–9).
- Section 1 and section 4 numbers: 1.63, 5.67, 6.17 (user_form.txt line 2 and my refit), 9.93% and 9.85%, 9.9% / 9.8%, 4.0% / 3.5%, 22.0%, 46.2%, 18.4%, 9.90% against 9.93%, and 0.32 (1.59/5.04 = 0.3155).
- Section 5.2: all 15 cells match formula_final.txt; the row sums are 3.49, 4.03 (4.027) and 9.93.
- Section 5.3: all 72 non-empty cells match formula_final.txt lines 27–32. The formula cells recompute from the printed constants. The empty cells are exactly the impossible e (t ≤ 9). The period is 8.42 steps.
- Section 5.4: every cell matches user_form.txt, including 1.41 cos(42.75°(e − 2.34)).
- Section 6:
  - All 30 numeric cells match eval_candidates.txt.
  - The parameter counts match the constants in cand_*.py.
  - The constants match: −0.066, −0.065, 5.31, 0.29, plateau 2.9.
  - The front is non-dominated: the omitted candidates clock6, H5, H7, H11, sparse_3, sparse_5 and sparse_9 are dominated by listed ones.
  - The 3.71% floor matches the free table on the test set.
- Section 7: every cell matches check_T.txt; 3.69% → 1.24%; the agent's 1.25% (search_factor.md line 90).
- Weights:
  - κ_C = 2.340 at 108.17°
  - the write's peak phase is 71.83°
  - the phase at e = 3 is 78.75°
  - the arithmetic of 2.84 (2.838)
  - cos(42.75°(1 − 2.84)) = 0.197
  - clock eigenvalue 0.9509 at 42.75°, runner eigenvalue 0.9735
  - w_4 = 10.157, variance 16.48, coefficient 1.72
  - φ = 0°, 36°, 79° (report_v2.md section 5)
- Text comparisons: "3.45 against 4.33 at e = 7" and "4.06 against 3.58".
- Agent claims reproduced here: the e = 1 bump, the decay rate, the cost of dropping the decay, and the factor-on-the-whole-formula comparison (details in the list above).