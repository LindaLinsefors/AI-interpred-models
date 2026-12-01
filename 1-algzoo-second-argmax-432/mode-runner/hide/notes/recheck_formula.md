RE-CHECK OF THE REWRITTEN mode-runner/formula.md (line numbers are those of the current file, l.NN)

My script and output (I edited no existing file, wrote nothing under reverse-engineered-networks/ and created no __pycache__):
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_recheck\recheck_formula.py
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_recheck\recheck_formula.txt
It runs with python -B in about 1 s.
I also ran mechanistic-report/hide/lint_report.py on formula.md. It passes: dollar signs balance, every display is alone on its line, and no table row has a pipe inside math.

==== 1. STATUS OF EVERY NUMBERED REVIEW FINDING ====

Numbers review (review_formula_numbers.md)
- N1 (negative parts and constant "0.01 points"): APPLIED. l.86 now says "lower it to 9.85% … negative parts alone give 0.03 points".
- N2 ("0.009" against the agent's code): APPLIED. l.248 now says at most 0.022, mean 0.002, 0.001 points; I reconfirmed 0.0211 / 0.0216 and mean 0.0018.
- N3 ("within 0.06 points"): APPLIED at l.78. I confirmed that the order of the 18 formulas is the same on both test sets.
- N4 (seed-5 provenance): APPLIED at l.78 and l.52. The section-8 phrase is gone.
- N5 (ladder labels): APPLIED. The two-column table at l.150–157 matches mech/m11_variants.py and .txt and rev_numbers/r2_fits.txt l.11–17.
- N6 (item-4 ranges hold only for a_new ≥ 2): APPLIED through sceptic 4. l.44 uses the old runner-up "for pairs whose inputs are both at least two steps old"; the rows at the event are in section 7.
- N7 (phase step; where 2.84 comes from): APPLIED at l.114 and l.120 (42.8°, 78.8°, first step 36°). The interpolated value 2.81 is not mentioned; the free fit's 2.80 is given instead. Acceptable.
- N8 (fitted frequencies): PARTLY.
  - l.110 has 33–38° and 42.0–43.1°.
  - l.38 drops "once an e = 1 term is in".
  - l.110's split by the e = 1 term misplaces H7 and the sparse sets. See problem P1.
- N9 (peak 2.4–3.0, and 2.1 in the smallest formulas): APPLIED at l.245.
- N10 (arithmetic of the young-step split): APPLIED at l.132.
- N11 ("deficit the same"): APPLIED at l.131 (1.1 and 1.25; sharing one number costs 0.01 points).
- N12 (configuration shares): APPLIED at l.62–64.
- N13 (which seed each row was fitted on): APPLIED at l.93.
- N14 (sparse_16's constant): APPLIED at l.216.
- N15 (18.1% on the second set): APPLIED at l.78 and l.169.
- The list "agent numbers not reproduced": handled. The constants, 4.42/4.45, the decay 0.975, 4.28% without the decay and 4.22% for the factor form are now marked or reproduced. Two leftovers:
  - The free bump is printed as 1.22–1.25 (mismatch M4).
  - 9.78% (l.85) still cites no file. rev_numbers/r1_bench.txt l.12 prints it.

Sceptic review (review_formula_sceptic.md)
- S1 (item 3 and the old 5.4 rows): APPLIED at l.36–42, l.97–103 (split rows and the 8.96% row) and l.107–108.
- S2 (derivation holds only at overtakings; pre-activations; the 36° step): APPLIED at l.114 and l.118–122. Section 1 no longer says the peak follows from the weights.
- S3 (size of the cosine): APPLIED at l.123–128.
- S4 (section 7 with the old runner-up, the diagonal row for M, item 4, the new-maximum bullet): APPLIED at l.220–241, l.44 and l.142–145. T_t is kept as a comparison.
- S5 ("independent searches"): APPLIED at l.52 and l.245.
- S6 (seed-5 timing): APPLIED at l.78.
- S7 (free values depend on holding M at 1.93): APPLIED at l.191–192. l.191 says "own amplitude", but those fits also had their own phases (M8).
- S8 (tested vs reading): PARTLY.
  - Fixed: the size, e = 1 (0.86), the new-maximum bullet and the launch caveat.
  - Missing: the spread of the young step over e (0.8–1.6) and the e = 1 write at a new runner-up (through neurons 6 and 8 only, 4.06).
  - Handled another way: instead of the suggested "(tested)/(reading)" tags, the 5.2 bullets say "is fitted", "derived at an overtaking, measured at a new runner-up" and "I did not check this split".
- S9 (the 17.7% wording): APPLIED at l.63.

Reader review (review_formula_reader.md)
- R1 (the question, item 3, and the option to use the age of M_t throughout):
  - The question and item 3: APPLIED at l.18 and l.36–42.
  - The option: NOT ADOPTED, and the text gives no reason. The point is handled another way:
    - l.11 says that report_v2's a_M is the age of M_t and differs only at a new maximum.
    - l.39 and l.66 say that with that a_M, |a_S − a_M| = e in every configuration.
    - l.16 defines a_new only off the diagonal, which removes the diagonal problem the option was meant to fix.
- R2 (\mathbb 1): APPLIED. No \mathbb is left.
- R3 (a_new on the diagonal): APPLIED at l.16 and l.66. l.220 defines the old runner-up separately on the diagonal.
- R4 (values-only cases written with the values): APPLIED at l.22 and l.82. I verified it is identical to formula_final.values_only.
- R5 (phase derivation): APPLIED at l.114 and l.120.
- R6 ("independent searches"): APPLIED, but "final" was dropped from "final vocabulary", which makes l.245 false (M3, P3).
- R7 (e vs exp): APPLIED at l.67, l.119 and l.247.
- R8 (factor on the whole formula): APPLIED with numbers at l.42 and l.109. The three agents' numbers are validation numbers, and the text no longer says so (M6).
- R9 (T_t is not always the old runner-up): APPLIED another way. Section 7 now uses the old runner-up itself (check_R.txt) and keeps T_t as a comparison.
- R10 (item 5 wording): PARTLY. "three" and "about 1.17 lower" are done. "the write" at l.50 is still undefined in section 1.
- R11 (terms defined before use): APPLIED with the notation block at l.7–16. Still used before their definition: "comparators" and "the write" (l.50), "runner mode" (l.49) and M_t (l.11).
- R12 (table cells): APPLIED.
- R13 (wide equation, redundant condition, count of fitted numbers): APPLIED at l.26 and l.32. The shortened condition is exactly equivalent (section 3 below).
- R14 (rows split, the letter a): APPLIED. The new letters clash: A is also the resting map (l.56), and C is also the comparator set (l.119, 122, 135, 247) (P2).
- R15 (launch sentence): APPLIED at l.134–137. The optional g(1) = 1 simplification was not taken, which is fine.
- R16 (young-step parts): APPLIED at l.132.
- R17 (three wrong numbers): APPLIED.
  - (a) is at l.86.
  - (b) is at l.78, using the corrected provenance instead of the reader's "after the searches".
  - (c) is at l.248.
- R18 (scale-free wording; the two-formulas sentence): APPLIED at l.34 and l.52.
- R19 (section 6 cells, intro, last bullet): APPLIED, with two problems (P7):
  - The adopted intro "for each size, the one that leaves least" does not describe the table: H11 is left out.
  - Several "how it differs" cells are incomplete.
- R20 (a–f): APPLIED at l.173 (with the "fit" column), l.56 and l.10, l.66, l.146, l.163, and the two-column ladder.
- R21 (her form first): APPLIED. It is now 5.1.

==== 2. NUMBER MISMATCHES (formula.md line | printed | source) ====

Every other number I checked matches its source. That covers:
- sections 1, 3, 4 and 5.3;
- every cell of 5.1, 5.4, 6 and 7;
- l.44, l.237 and l.240;
- l.107–108, l.119–121, l.130–136, l.140–146, l.169 and l.192;
- l.245 apart from M3, and l.247–248.

- M1. l.38: "the search agents' formulas give 42.0° to 43.1°". Many agents' formulas do not:
  - sparse_9 uses a fitted 38.3° (search_sparse.md l.17);
  - H5 has 38.31° and H7 40.67° (harm/h15_frequency.txt l.2–3);
  - factor's models without an e = 1 term have 35.02°, 34.27° and 36.81° (factor/f2_ladder.txt l.12, f3_where.txt l.27 and l.139).
  - 42.0–43.1° holds only when e = 1 is treated separately (factor 42.15–43.12: f6_forms.txt l.25, f4_specs.txt l.29; harm 42.74 and 42.71; mech 43.13: m20_omega_scan.txt l.11), or for the 16- and 20-term sparse sets (sparse/select_final.txt l.37–38).
- M2. l.110: "without an e = 1 term … 33° to 38° … With the e = 1 term … 42.0° to 43.1°".
  - The sparse sets have no e = 1 term, and they give 40.0°, 41.0°, 41.5°, 42.0° and 42.5° at 8, 10, 12, 16 and 20 terms (select_final.txt l.34–38).
  - The 42.0° is sparse_16's, which has no e = 1 term.
  - H7 has an e = 1 term (on M⁺ only) and 40.67°.
- M3. l.245: "the sparse search, whose vocabulary had no indicator of e". Its 14,510-term dictionary had "indicators of single values of e, m, aMp, aS" (sparse/select_all.py l.6). Its greedy path took [e=2] and [e=1] (select_all.txt l.19 and l.55). Only the final readable vocabulary had none (select_clean.py l.3–6).
- M4. l.137: "Fitted freely it is 1.22 to 1.25". The free bump is 1.235 (rev_numbers/r2_fits.txt l.20) and 1.217 (l.22); the coefficient order is in r2_fits.py l.68 and l.72. The 1.253 at l.21 is the runner-up's own step, not the bump. It should read 1.22 to 1.24.
- M5. l.137: "1.59 (1 − 0.20) = 1.28". With the printed factors this is 1.27; 1.28 needs the cosine 0.197 (r1_bench.txt l.45: 0.1966).
- M6. l.109: "4.21% against 3.93% … 4.66% against 4.53% … 7.32% against 7.22%". All three are validation-set numbers, printed next to test-set numbers without saying so:
  - factor/f18_factor_vs_term.txt l.4 and l.6: validation 4.2050 and 3.9329, test 4.2349 and 3.9676;
  - search_harm.md l.74 says "on validation";
  - the sparse pair is on validation too (search_sparse.md l.49 and l.63–65).
- M7. l.122: "per unit of x_t − S_{t−1} it is 1.55 + 3.23 cos(…)". The source (sc_phase.txt l.36) is the "coefficient of x+" in a regression on M_old+, S_old+ and x+ (sc_events.txt l.47–55). At e = 6–7 the S_old coefficient is +0.89 / +0.85 against −1.38 / −1.44 for x (l.53–54), so the write is not a multiple of x_t − S_{t−1} there. This wording came from the sceptic.
- M8. l.191: "With its own amplitude per configuration … 1.39 / 1.68 / 1.95 … 3.93%". sc_phase.txt l.22 is "own free phase per configuration": own amplitude and own phase (peaks 2.82, 2.74, 2.83).
- M9. l.239: "fits on three independent sets of states agree to within 0.1".
  - These are fits with T_t (sc_T.txt l.3–43), not with the old runner-up of the table, which was fitted on one seed (12: check_R.txt; sc_T.txt l.56).
  - At e = 7 they differ by up to 0.3:
    - before, T⁺: 5.00 / 5.30 / 4.99 (l.10, 24, 38);
    - before, S⁺: 0.38 / 0.20 / 0.32 (l.9, 23, 37);
    - after, T⁺: 4.05 / 3.98 / 3.81 (l.7, 21, 35).
  - "Correlation about 0.75" is 0.70–0.75 (VIF 2.6–3.0) in l.46–48.
- M10. l.124: "at e = 1–3: 4.4–5.0 times at an overtaking, 3.8–4.9 times at a new runner-up".
  - Overtaking (sc_events.txt l.38–40): S_t (= M_old) 4.42, 4.35, 4.99; old runner-up −4.37, −4.24, −4.75.
  - New runner-up (l.48–50): S_t (= x) 4.06, 3.88, 4.87; old runner-up −4.12, −3.62, −4.42.
  - The 3.8 is the value at e = 4 (3.82, l.51).
- M11. l.126: "the new maximum's own value … −0.3 to +0.4". The x⁺ coefficient at an overtaking runs from −0.07 to −0.36 (sc_events.txt l.38–46; −0.34 at e = 7, −0.36 at e = 8).
- M12. l.236: "after a late overtaking also a negative amount of the overtaken maximum". The amount is negative only at the step of the overtaking: −0.67 and −1.64 (check_R.txt l.16). Two or more steps later the overtaken maximum (S_t in "before") has +0.93 and +0.62 (check_R.txt l.11).
- M13. l.197: "for each size, the one that leaves least". H11 is the only 11-number formula (3.82%, eval_candidates.txt l.30–32), and it is not listed.
- M14 (nit). l.120 gives the free-fit peak as 2.80, l.108 as 2.79. Both are right: 2.80 is the 0.1-step scan (sc_phase.txt l.10; r2_fits.txt l.26), 2.79 the free cos+sin fit (sc_literal.txt l.29; r2_fits.txt l.32). They should not differ in the text.
- M15 (nit). l.114: "42.75° and 0.9735 are eigenvalues". 42.75° is the angle of the eigenvalue 0.951 exp(i 42.75°) (report_v2.md l.141).

==== 3. THE FORMULA OF SECTION 1, AND SYMBOLS ====

- Shortened condition: it is the same formula. Implemented from the printed text with 1[a_S ≤ 1], it equals formula_final.py's with_ages exactly: the largest difference is 0 and no state differs, on seed 2 and on seed 5 (400,000 states). I took formula_final's functions from the file with ast, because the file has no __main__ guard.
- On all 81 off-diagonal pairs of ages (a_M = 1..9, a_S = 0..9, a_S ≠ a_M), 1[a_S ≤ 1] = 1[a_S ≤ 1 and a_S < a_M]. Off the diagonal a_M ≥ 1 and a_S ≠ a_M, so a_S ≤ 1 implies a_S < a_M.
- The values-only formula, with its cases written as S_t < M_{t−1} and S_t = M_{t−1}, is identical to values_only. On both sets S_t = M_{t−1} holds exactly when a_S = a_M, and S_t > M_{t−1} never occurs.
- Scores reproduced:

  | formula | variance left, seed 2 / seed 5 | scale-free, seed 2 / seed 5 |
  |---|---|---|
  | with the ages | 4.028% / 3.971% | 21.99% / 21.61% |
  | values only | 9.932% / 9.847% | 46.18% / 45.46% |

  Per configuration, the formula with the ages leaves 1.141, 1.020, 0.923 and 0.943% (sum 4.028). The share of the gap it closes is 91.7% (scale-free 87.2%). Against cand_mech it differs by at most 0.0211 / 0.0216, mean 0.0018.
- Symbols used before their definition, or with two meanings:
  - A means the resting map at l.56 and a fitted coefficient at l.93.
  - C means a fitted coefficient at l.93, 101 and 102, and the comparator set in κ_C, ℓ_runner[C] and W[C,4] at l.119, 122, 135 and 247. C as a set is never defined.
  - W (l.56, l.135) and h_t (l.56) are not defined in formula.md.
  - "comparators", "the write" and "runner mode" appear in section 1 (l.49–50) before section 2 defines them; "the write" is never defined.
  - M_t (l.11) is not defined.
  - t and the inputs x (l.9) appear before l.11.
  - b, k, k₁, k₂ in the 5.1 table are self-explanatory.

==== 4. NEW PROBLEMS, MOST SERIOUS FIRST, WITH REPLACEMENT TEXT ====

P1. The frequency claims in the direct answer to her guess are overstated (M1, M2).
- l.38, replace with:
  "- The frequency is the clock's. Inside the formula above a free frequency comes out at 42.5° (any value from 40° to 45° costs at most 0.02 points). The search agents' formulas that treat $e = 1$ separately give 42.15° to 43.13°; formulas that do not prefer 33° to 38° (section 5.1)."
- l.110, replace with:
  "- The frequency and the peak depend on the case $e = 1$. Where $e = 1$ is treated separately (a term on the coefficient of $S_t^+$, or a plateau), the fitted frequency is 42.15° to 43.13° and the peak 2.8. Where it is not, a free frequency comes out at 33° to 38° and the peak near $e = 2.1$ to 2.3: the states with $e = 1$ lie above the cosine and pull it towards them (the reviewer's `sc_phase.txt`: adding only the bump moves the peak of row 5 from 2.34 to 2.81). Exceptions: the harmonic agent's H7, whose $e = 1$ term is on $M_{t-1}^+$ only, 40.7°; and the sparse search's readable sets, which have no $e = 1$ term, 40.0° to 41.5° with 8 to 12 terms and 42.0°, 42.5° with 16, 20 terms (the agents' notes)."

P2. The rewrite introduced clashing letters, which breaks the user's notation rules.
- l.56: replace "of the resting map $A = W[\bar{\mathrm P}, \bar{\mathrm P}]$" with "of the resting map $W[\bar{\mathrm P}, \bar{\mathrm P}]$ ($h_t$ is the state of the 16 neurons at step $t$, and $W = W_{hh}$ the recurrent weights)".
- l.93, replace with:
  "In the first six rows, $\zeta_{\text{runner}} = A\,M_{t-1}^+ + B\,S_t^+$ off the diagonal, with a constant $A$ and $B$ as listed, and a constant times $M_{t-1}^+$ on the diagonal unless the row says otherwise. They were fitted on seed 1 and scored on the test set. The last row is the formula of section 1 with its numbers as printed."
- Rows 5 and 6: replace "and $C$ with cos and sin of $42.75°\,a_M$" with "and the diagonal's coefficient with cos and sin of $42.75°\,a_M$".
- l.119: replace "and $\kappa_C = \sum_{n \in \{1, 6, 7, 8\}} \ell_{\text{runner}}[n]\,r_{\text{clock}}[n]$" with "and, with $C = \{1, 6, 7, 8\}$ the set of comparators, $\kappa_C = \sum_{n \in C} \ell_{\text{runner}}[n]\,r_{\text{clock}}[n]$".

P3. l.245 is false about the sparse search (M3), and the clock term of sparse_3 is on M⁺.
- Replace "with its peak at $e \approx 2.4$ to 3.0 (at 2.1 in the smallest formulas, which have no $e = 1$ term)" with "with its peak at $e \approx 2.4$ to 3.0 (at 2.1 in the smallest formulas, which have no $e = 1$ term; in sparse_3 the clock term is on $M_{t-1}^+$)".
- Replace "Three also found the special case $e = 1$; the sparse search, whose vocabulary had no indicator of $e$, uses harmonics instead." with "Three also found the special case $e = 1$. The sparse search's first dictionary of 14,510 terms had indicators of single values of $e$, and its greedy path took $\mathbf 1[e = 2]$ and $\mathbf 1[e = 1]$; its final, readable vocabulary had none, so its formulas use harmonics instead."

P4. l.109 mixes validation and test numbers (M6). Replace its last sentence with:
"Three of the search agents found the same on their own validation sets: 4.21% against 3.93% at 7 fitted numbers (`search_factor.md`; on the test set 4.23% against 3.97%, `factor/f18_factor_vs_term.txt`), 4.66% against 4.53% (`search_harm.md`), 7.32% against 7.22% (`search_sparse.md`)."

P5. l.122 says "per unit of x_t − S_{t−1}" (M7). Replace "The write is partial; per unit of $x_t - S_{t-1}$ it is $1.55 + 3.23\cos(42.75°\,(e - 2.75))$ (the same reviewer)." with:
"The write is partial. Regressed for each $e$ on $M_{t-1}^+$, $S_{t-1}^+$ and $x_t^+$ (here $x_t = S_t$), its coefficient on $x_t^+$ is $1.55 + 3.23\cos(42.75°\,(e - 2.75))$ for $e = 2..8$ (the same reviewer)."

P6. l.239 rests its stability claim on the T_t fits (M9). Replace its second sentence with:
"Within a cell, $S_t^+$ and the third largest input have correlation 0.70 to 0.75 (variance inflation 2.6 to 3.0) at every $e$, and fits with the third largest input on three independent sets of states agree to within 0.1, except in the single cells at $e = 7$ (up to 0.3)."

P7. Section 6: the intro and several cells (M13).
- l.197, replace with:
  "The four searches (section 8) gave formulas of many sizes. The table lists every formula that leaves less than all formulas with fewer fitted numbers (H11, with 11 numbers and 3.82%, is left out: clock10 leaves less with 10), and clock5, a formula of the same size as that of section 1 with the cosine written as a factor. "Fitted numbers" does not count 42.75° and 0.9735."
- Add "; no decay on the term in $M_{t-1}^+$" to the cells of clock5, clock7 and clock10 (cand_factor.py l.41).
- Add to clock10's cell "; its own number (0.98) for the $e = 1$ term".
- H14's cell, replace with "own amplitudes and phases per configuration and for young inputs; a share of the cosine and an $e = 1$ term on $M_{t-1}^+$; a lower level before the maximum; a second harmonic for young runners-up" (search_harm.md l.26 and l.31).

P8. l.191 (M8): replace "With its own amplitude per configuration the cosine is 1.39 after the maximum, 1.68 before it and 1.95 on the diagonal, against the shared 1.59" with:
"With its own amplitude and phase per configuration the cosine is $1.39\cos(42.75°\,(e - 2.82))$ after the maximum, $1.68\cos(42.75°\,(e - 2.74))$ before it and $1.95\cos(42.75°\,(e - 2.83))$ on the diagonal, against the shared $1.59\cos(42.75°\,(e - 2.84))$".

P9. l.137 (M4, M5): replace "($1.59\,(1 - 0.20) = 1.28$ would make up all of it). Fitted freely it is 1.22 to 1.25" with "($1.59\,(1 - 0.197) = 1.28$ would make up all of it). Fitted freely it is 1.22 to 1.24".

P10. l.124 and l.126 (M10, M11):
- Replace "at $e = 1$–3: 4.4–5.0 times at an overtaking, 3.8–4.9 times at a new runner-up;" with "at $e = 1$–3: 4.3–5.0 times at an overtaking and 3.9–4.9 times at a new runner-up (the coefficient of $S_t^+$; that of the old runner-up is −4.2 to −4.8 and −3.6 to −4.4);".
- Replace "−0.3 to +0.4" with "−0.4 to +0.4".

P11. Section 1 uses undefined terms (R10, R11).
- After l.13, add: "- The *comparators* are neurons 1, 6, 7, 8. An input above a comparator's threshold switches it off; the change of $\zeta_{\text{runner}}$ that this causes is the comparators' *write*."
- l.11: replace "the age of $M_t$" with "the age of $M_t$, the largest of $x_0..x_t$".

P12. l.236 (M12): replace "and after a late overtaking also a negative amount of the overtaken maximum" with "and at the step of a late overtaking also a negative amount of the overtaken maximum".

P13. Off by one at l.49 and l.139. Neuron 5's write arrives at the second step after the event (l.48, l.130), and the decay starts after it (exponent max(a_new − 2, 0); the check in sc_misc.txt l.5 uses the newer input ≥ 3 steps old).
- l.49, replace with: "- Two steps after the event the writes for the pair are complete; after that nothing more is written, and the coordinate decays by the eigenvalue of the runner mode, 0.9735 per step."
- l.139, replace with: "  - Two steps after the event the writes for the pair are complete; after that nothing more is written, and the coordinate decays by the runner eigenvalue: $0.9735^{\max(a_{\text{new}} - 2,\,0)}$."

P14 (nits).
- l.114: replace "42.75° and 0.9735 are eigenvalues of the resting map." with "0.9735 is the eigenvalue of the runner mode and 42.75° the angle of the clock's eigenvalue $0.951\exp(i\,42.75°)$."
- l.120: replace "A free fit of the formula puts the peak at 2.80" with "A free phase in the formula puts the peak at 2.79 to 2.80".
- l.85: add the source of 9.78%: "(`hide/formula/rev_numbers/r1_bench.txt`)".