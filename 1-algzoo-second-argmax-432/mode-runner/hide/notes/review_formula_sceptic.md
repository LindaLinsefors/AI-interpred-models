SCEPTIC REVIEW of 1-algzoo-second-argmax-432/mode-runner/formula.md

My scripts and outputs (.py and .txt only) are in
c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_sceptic\
- rev_lib.py: helpers. It imports fdata.py and eval_candidates.bench2.
- sc_literal.py / .txt: lens (a).
- sc_events.py / .txt and sc_phase.py / .txt: lens (b).
- sc_T.py / .txt: lens (c).
- sc_misc.py / .txt and sc_freq.py / .txt: lens (e) and smaller checks.

Every script was run with python -B and finishes in under 1.5 minutes. I edited no existing file, wrote nothing under reverse-engineered-networks/, and no __pycache__ was created.

FINDINGS, most serious first

1. Section 1 item 3: the heading "Your guess is right in its frequency and wrong in its variable" and the bullet "The variable must be e, not a_S − a_M. As written, cos(42.75°(a_S − a_M)) explains nothing (9.90% left against 9.93%), with or without a phase. The sign of the difference has to go…". Also section 5.4, table rows 2–4.

Problem. The cosine is an even function. Without a phase, cos(42.75°(a_S − a_M)) is therefore identical to cos(42.75° e) off the diagonal. So the 9.90% says nothing about the variable; it only shows that a phase is missing. If a_M is read as the age of M_t, as in report_v2, then |a_S − a_M| = e exactly, on the diagonal too. The sign of the difference only matters once a phase is added.

The 5.4 table also changes two things at once between row 3 (9.90%) and row 4 (6.63%): the variable, and cos/sin terms on the diagonal. The conclusion "the sign has to go" is right, but the evidence cited for it is not evidence for it.

Evidence, from sc_literal.txt:
- Lines 3–4: the literal form and cos(42.75° e) give identical fits (9.90%, k = 0.147).
- Skeleton with a phase:
  - signed difference: 9.90% (line 5);
  - e, diagonal constant: 7.57% (line 7);
  - diagonal terms alone: 8.99% (line 9);
  - both: 6.63% (line 8);
  - signed difference plus diagonal terms: 8.96% (line 6).
- Inside the formula of section 1 (decay, young step and e = 1 bump kept, everything refitted on seed 1):
  - no cosine: 7.12% (line 12);
  - literal cos(42.75°(a_S − a_M)): 6.90% (line 16). That gains 0.22 points, against 3.09 points for the formula's own cosine (4.03%, line 14);
  - signed difference with a free phase: 6.72% (line 26);
  - e with a free phase: 4.02%, peak at 2.79 (lines 28–29);
  - formula's cosine with the diagonal held constant: 4.92% (line 34).
- What actually shows that the sign must go: free phases per configuration peak at e = 2.82 (after), 2.74 (before) and 2.83 (diagonal) (sc_phase.txt line 22).

Replacement for item 3 (heading and first three bullets; keep the "belongs on the coefficient" bullet):

"**3. Your guess is right in its frequency and, off the diagonal, in its variable; it lacks a phase.**
   - The frequency is the clock's: fitted values come out at 42.2° to 43.1° once the other terms are in (42.5° inside the formula of section 1 with a free phase; any value from 40° to 45° costs at most 0.02 points).
   - The cosine is even, so off the diagonal $\cos(42.75°\,(a_S - a_M))$ is $\cos(42.75°\,e)$. Without a phase it explains almost nothing: 9.90% left against 9.93% for the two values, and 6.90% against 7.12% inside the formula of section 1 with its cosine taken out.
   - It needs a phase: the coefficient of $S_t^+$ is largest when the older input was about 2.8 steps old at the event (section 5.1).
   - Once there is a phase, the sign of the difference has to go. Inside the formula, a free phase on $a_S - a_M$ leaves 6.72% and a free phase on $e$ leaves 4.02%. A runner-up that arrived after the maximum and an old maximum that was overtaken depend on $e$ in the same way (fitted peaks at $e = 2.82$ and $2.74$).
   - On the diagonal $a_S - a_M = 0$, but there the coordinate depends on $a_M$: a constant on the diagonal leaves 4.92% instead of 4.03%. (With $a_M$ read as the age of $M_t$, as in `report_v2.md`, $|a_S - a_M| = e$ everywhere.)"

Replacement for the 5.4 rows between "the two values" and "the formula of section 1":

| your form, as written; the same as $\cos(42.75°\,e)$, because the cosine is even | $b + k\cos(42.75°\,(a_S - a_M))$ | 4 | 9.90% | 46.1% |
| the signed difference with a phase | $b + k_1\cos(42.75°\,(a_S - a_M)) + k_2\sin(\dots)$ | 5 | 9.90% | 46.1% |
| $e$ with a phase | $b + k_1\cos(42.75°\,e) + k_2\sin(42.75°\,e)$ | 5 | 7.57% | 38.2% |
| the same, and $c$ with cos and sin of $42.75°\,a_M$ | as above | 7 | 6.63% | 30.3% |
| for comparison: the signed difference with a phase, and $c$ with cos and sin of $42.75°\,a_M$ | | 7 | 8.96% | 38.2% |

Add after the table: "Inside the formula of section 1, with its other terms kept and refitted, the cosine of $a_S - a_M$ leaves 6.90% (no cosine at all: 7.12%), and a free phase on $a_S - a_M$ leaves 6.72%." The age term 1.41 cos(42.75°(e − 2.34)) is the same in both "$e$ with a phase" rows.

2. Section 5.1, bullet "The cosine". Also section 1 item 3 ("That number follows from the weights (section 5.1)") and the first paragraph of 5.1 ("The numbers 42.75°, 2.84 and 0.9735 come from the weights").

Problem. The derivation sums κ_C over all four comparators, so it assumes that all four switch off at the event. That holds at an overtaking (the 'before' configuration and the diagonal). It never holds at a new runner-up, which is the 'after' configuration, 49.9% of the states. There the write is a partial write, and κ_C does not describe it. In addition, 2.84 uses the measured clock phase (first step 36°), not the weights alone. Finally, a clipped comparator has activation 0, so "receives their activations" should be "pre-activations".

Evidence, from sc_events.txt (300,000 sequences, exact pre-activations at each event step):
- Overtakings (lines 14–22): all four comparators are off in 98% of events at e ≤ 3 and in 70–90% at e ≥ 4.
  - The exact write per unit of gap is 4.24, 4.95, 3.38, 0.28, −2.73, −3.85, −2.69 for e = 2..8.
  - That is 0.57 + 4.44 cos(42.75°(e − 2.80)), rms 0.03 (sc_phase.txt line 34). On data the all-four formula peaks at 2.84 (line 35). So the derivation is confirmed for overtakings.
- New runners-up (lines 26–34): all four off in 0.0% of events; on average 0.5–1.4 of the four are off; neuron 7 (c = −5.38) is never off for e ≤ 3.
  - At e = 2–4 the all-four formula overstates the clock part of the actual write by 1.3–2.7×.
  - At e = 6–8 it predicts −3.1 to −4.2, where the actual clock part is −0.1 to −0.3.
  - The actual write per unit of x − S_(t−1) is 1.55 + 3.23 cos(42.75°(e − 2.75)), rms 0.31 (sc_phase.txt line 36). Its peak is close to 2.84, but not because of κ_C.
- Phase of λz at the event: about 43° at e = 2 and 77–78° at e = 3 (lines 15–16, 27–28). This matches the law used. Interpolating these measured phases gives a peak at 2.81; the report's "42.75° less per step before that" is not the measured step (36°).

Replacement for the bullet:

"- **The cosine.** At the event the input switches off the comparators whose thresholds lie below it, and the coordinate receives minus their pre-activations (the update rule, `report_v2.md`, section 7). At an overtaking (the configuration 'before' and the diagonal) all four are off in 70% to 98% of the events. The clock's share of their pre-activations then gives the write $-2\,\mathrm{Re}(\lambda_{\text{clock}}\,z\,\kappa_C)$, where $z$ is the clock coordinate before the step, $\lambda_{\text{clock}}$ its eigenvalue, $r_{\text{clock}}$ its mode pattern, and $\kappa_C = \sum_{n \in \{1, 6, 7, 8\}} \ell_{\text{runner}}[n]\,r_{\text{clock}}[n] = 2.34\,e^{i\,108.2°}$. This write is largest when the phase of $\lambda_{\text{clock}} z$ is $180° - 108.2° = 71.8°$. That phase is measured as about 43° when the older input is 2 steps old at the event and 77°–79° when it is 3 steps old (the clock's first step is 36°). On a cosine with 42.75° per step through the phase at $e = 3$, the peak is at $e = 3 - (78.8° - 71.8°)/42.75° = 2.84$. The exact write at overtakings agrees: per unit of the gap at the event it is $0.57 + 4.44\cos(42.75°\,(e - 2.80))$ for $e = 2..8$. At a new runner-up (the configuration 'after', half of all states) the derivation does not apply. The four comparators are never off together: on average 0.5 to 1.4 of them are, and neuron 7 never is while the maximum is at most 3 steps old. The write is then partial, set by which thresholds lie below the new runner-up. Per unit of $x_t - S_{t-1}$ at the event it is $1.55 + 3.23\cos(42.75°\,(e - 2.75))$: the peak is at nearly the same $e$, but this is measured, not derived from $\kappa_C$ (`hide/formula/rev_sceptic/sc_events.txt`)."

In 5.1, paragraph 1: replace "The numbers 42.75°, 2.84 and 0.9735 come from the weights." with "42.75° and 0.9735 come from the weights, 2.84 from the weights and the measured clock phase."

In section 1 item 3: replace "That number follows from the weights (section 5.1)." with "For an overtaking that number follows from the weights and the measured clock phase; for a runner-up that arrived after the maximum it is measured (section 5.1)."

3. Section 5.1, bullet "The size of the cosine", the sentence "Mechanistically the write is proportional to the clock radius, which follows the gap between maximum and runner-up at the event, and not to S_t; the fit puts it on S_t^+."

Problem. The exact write contradicts this sentence. In both configurations the write is close to a multiple of S_t − (the runner-up just before the event).

Evidence, sc_events.txt lines 37–56: the write at the event regressed on M_(t'−1)^+, S_(t'−1)^+ and x^+.
- Overtaking:
  - at e = 1–3 the write is 4.4–5.0 M_old − 4.2–4.8 S_old (R² 0.99), where M_old is the overtaken maximum, which is S_t;
  - at e = 6–7 it is −2.1 to −2.9 M_old + 1.7 to 2.7 S_old;
  - the new maximum x itself enters with only −0.07 to −0.34.
- New runner-up:
  - at e = 1–4 the write is 3.8–4.9 x − 3.5–4.4 S_old (R² 0.94–1.00), where x is S_t;
  - at e = 6–7 it is −1.4 x + 0.9 S_old;
  - the coefficient of M_(t−1) is only −0.27 to +0.38: the write does not depend on the maximum.

Replacement:

"- **The size of the cosine**, 1.59, is fitted. The write at the event is close to a multiple of $S_t^+ - S_{t-a_{\text{new}}-1}^+$, the new runner-up value minus the runner-up just before the event. At an overtaking $S_t$ is the overtaken maximum, and this difference is the gap that sets the clock's radius. At a new runner-up $S_t$ is the new input, and the write does not depend on $M_{t-1}$ (coefficient −0.3 to +0.4). The multiple is 4 to 5 when the older input was 1 to 3 steps old. When it was 6 to 7 steps old it is −2 to −3 at an overtaking; at a new runner-up the write is then $-1.4\,S_t^+ + 0.9\,S_{t-a_{\text{new}}-1}^+$. So the cosine belongs on $S_t^+$, as fitted. Its other half, on the old runner-up, cannot be written with the four quantities (section 7). I have not derived the fitted size 1.59 from these numbers."

4. Section 7 (first paragraph, table and bullets), section 1 item 4, and the 5.1 bullet "A new maximum" ("The coordinate still holds the overtaken maximum, which is now S_t = M_{t−1}…").

Problems:
- (i) T_t stands in for the old runner-up, but for pairs made at least two steps ago it is the same input in only 25% (e = 1) to 75% (e = 7) of the states.
- (ii) The table leaves out the coefficient of M_(t−1)^+. On the diagonal that coefficient turns negative for a late overtaking, which contradicts 5.1's "still holds the overtaken maximum".
- (iii) The ranges quoted in item 4 hold only for pairs at least two steps old. At the event itself, S's coefficient is −1.3 to −1.4 at e = 6–7.
- (iv) Collinearity is not an alternative explanation, so the reading survives. The direct event-step evidence (finding 3) supports it and is not used.

Evidence, sc_T.txt:
- Three fit seeds (12, 14, 15) give coefficients that agree within ±0.1. The exception is the single cell at e = 7 before the maximum, where S ranges 0.20–0.38. Variance left is 1.24% for all three (lines 3, 17, 31).
- Within cells, corr(S+, T+) is 0.70–0.75 and the variance inflation factor 2.6–3.0, the same at every e (lines 46–48).
- The exact derivative with respect to the input that holds S_t (gates held) shows the same drop:
  - after: 5.45, 5.82, 6.09 at e = 1–3, falling to 1.23, 1.14 at e = 6, 7 (line 80);
  - before: 5.54, 5.74, 5.93, falling to 0.40, −0.02 (line 84).
- The share of states with T_t equal to the runner-up just before the event (called R below) is 0.25 at e = 1, rising to 0.75 at e = 7 (section 3 of the output).
- With R in place of T_t: 1.03% left (line 56). R's coefficients are 0.30–0.56 at e = 1–3 and 3.81–5.19 at e = 6–7. S's coefficients are 5.73–6.40 at e = 1–3 and 0.62–1.92 at e = 6–7.
- Where T ≠ R and both are in the fit, R takes 3.6–4.4 at e = 6–7 and T keeps 0.5–1.6 (line 70 ff.).
- Diagonal, coefficient of M_(t−1)^+ for e = 1..8: 5.29, 6.44, 6.98, 5.35, 2.26, −0.67, −1.64, −0.69 (line 14). The derivative is −0.89 and −1.47 at e = 6, 7.

Replacement for section 1 item 4:

"**4. What the cosine stands for.** It says whether the event replaced the old runner-up (the runner-up just before the event) in the coordinate. With the old runner-up fixed as well, for pairs made at least two steps ago, the coefficient of $S_t^+$ is 5.7–6.4 and that of the old runner-up 0.3–0.6 when the older input was 1–3 steps old at the event, but 0.6–1.9 and 3.8–5.2 when it was 6–7 steps old (section 7). A formula in $M_{t-1}$ and $S_t$ alone sees this as a clock factor on $S_t$."

Replacement for the first paragraph of section 7:

"The old runner-up, the runner-up just before the event ($S_{t-a_{\text{new}}-1}$), is not one of the four quantities. As a diagnosis, the free fit in every cell of the two ages was repeated with it added (fitted on seed 12, scored on the natural $\zeta_{\text{runner}}$ of seed 13). The variance left falls from 3.69% to 1.03%. With the third largest input $T_t$ instead it falls to 1.24%: $T_t$ is the old runner-up at the event, but for pairs made at least two steps ago it is the same input in only 25% to 75% of the states. The coefficients, averaged over the cells of each group:"

Replacement table:

| group | coefficient | e = 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| runner-up after, $a_{\text{new}} \ge 2$ | $S_t^+$ | 5.73 | 6.24 | 6.40 | 5.61 | 3.79 | 1.92 | 1.37 |
| | old runner-up | 0.38 | 0.43 | 0.56 | 1.00 | 2.57 | 3.81 | 4.24 |
| runner-up before, $a_{\text{new}} \ge 2$ | $S_t^+$ | 5.80 | 5.90 | 5.94 | 4.96 | 2.90 | 0.93 | 0.62 |
| | old runner-up | 0.30 | 0.46 | 0.47 | 1.25 | 2.93 | 4.58 | 5.19 |
| $x_t$ a new runner-up | $S_t^+$ | 4.14 | 3.97 | 4.98 | 3.92 | 1.22 | −1.31 | −1.37 |
| | old runner-up ($= S_{t-1}$) | 1.84 | 1.99 | 1.12 | 2.50 | 5.07 | 6.74 | 6.42 |
| $x_t$ a new maximum | $M_{t-1}^+$ | 5.29 | 6.44 | 6.98 | 5.35 | 2.26 | −0.67 | −1.64 |
| | old runner-up ($= S_{t-1}$) | 1.62 | 1.48 | 1.00 | 2.78 | 5.50 | 7.81 | 8.37 |

Bullets to add to section 7:

"- When the older input was 6–7 steps old at the event, the coordinate keeps the old runner-up. It holds little of the new one, or a negative amount at the event itself, and after a late overtaking also a negative amount of the overtaken maximum.
- The write at the event shows the same directly (`hide/formula/rev_sceptic/sc_events.txt`). Regressed on the values just before the event, the comparators' write is 4 to 5 times $S_t^+$ minus the old runner-up when the older input was 1–3 steps old (R² 0.94–1.00). When it was 6–7 steps old the write is −2 to −3 times that difference at an overtaking, and $-1.4\,S_t^+ + 0.9$ times the old runner-up at a new runner-up.
- The split is not an effect of collinearity. Within a cell $S_t^+$ and $T_t^+$ have correlation 0.75 at every $e$ (variance inflation 3), and fits on three independent sets of states agree to within 0.1. The exact derivative of $\zeta_{\text{runner}}$ with respect to the input that holds $S_t$ (gates held) shows the same drop: 5.5–6.1 at $e = 1..3$; at $e = 6, 7$ it is 1.1–1.2 after the maximum and −0.02 to 0.4 before it (`hide/formula/rev_sceptic/sc_T.txt`)."

Replacement for the 5.1 bullet:

"- **A new maximum** ($a_S = a_M$). Before the step the coordinate holds the old pair: $M_{t-1}$, which is now $S_t$, and the old runner-up $S_{t-1}$. The comparators' write of the overtaking moves weight between the two with the same cosine, with $e = a_M$ (section 7). The coefficients are 7.0 on $M_{t-1}^+$ and 1.0 on $S_{t-1}^+$ at $a_M = 3$, but −1.6 and 8.4 at $a_M = 7$. The new maximum's own value does not enter, as in `report.md` (section 5, $M_t$ is not needed). The level 5.65 has to be fitted separately, because $S_{t-1}$ is not among the four quantities."

5. Section 1, last paragraph ("Four independent searches arrived at the same structure (section 8)"), and the first bullet of section 8 ("They found the same structure: the variable e, …").

Problem. The agents were given e, m and the three configurations, so their agreement on e is not independent evidence.

Evidence:
- `explore_basis.py` (21:48) already defines e as "the age of the maximum at the event that made the current pair".
- `factor/f1_tables.txt`, written at 22:07:32, about 30 s after that agent's first script, is already printed as "tables by configuration; rows e (age of the maximum at the event), columns m (steps since the event)".
- `harm/hlib.py` line 29 and `mech/m1_cells.py` use the same words.
- I could not see the task prompts, so this is inferred from file contents and times.

Replacement for section 1: "Four searches, which started from my definition of $e$, arrived at the same structure (section 8)."

Replacement for the section 8 bullet: "**Four searches.** Four agents searched for a formula from different angles: from the mechanism, from harmonics of the clock angle, by sparse selection from about 14,500 candidate terms, and as a base formula times a correction, as you suggested. They started from my definitions of $e$, of the steps since the event and of the three configurations (the factor agent's first table, `hide/formula/factor/f1_tables.txt`, is already arranged by them). So their agreement on $e$ is not independent evidence; the comparisons with the signed difference are (section 5.4). Within that frame they found the same structure: a cosine at the clock frequency with its peak at $e \approx 2.4$ to $3.0$ on the coefficient of $S_t^+$, a decay with the runner eigenvalue, a step of about 1.0 to 1.6 for inputs at most one step old, and the special case $e = 1$. Each fitted and selected on its own states and used the test sets only for its final numbers."

6. Section 3: "A second test set (seed 5), built after the searches had finished". Also section 1 ("that no search used") and section 8 ("the second test set that no search used").

Problem. The second test set was built before the searches started, and two agents scored their final formulas on it.

Evidence:
- bench_normal_seed5.npz is dated 22:06:12. The first search files are factor/f1_tables.py 22:07:04, sparse/stats.py 22:07:48, harm 22:09 and mech 22:15.
- mech/bench_final.py (line 38) and harm/h20_fresh.py (line 15) read the set. Both did so after their cand_*.py files were final (22:48 and 22:43), so it was not used for choosing.

Replacements:
- Section 3: "A second test set (seed 5), built when the searches started and used by two of them only to score their final formulas, gives the same numbers within 0.06 points."
- Sections 1 and 8: change "that no search used" to "that no search used for fitting or choosing".

7. Section 5.3: the "free" rows and the bullet "The formula's cosine is too deep for a runner-up that arrived after the maximum (3.45 against 4.33 at e = 7)…".

Problem. The free values depend on holding the coefficient of M_(t−1)^+ at 1.93. The direction of the bullet's claim holds.

Evidence:
- With M free (check_mech5.txt lines 10–13):
  - after: 6.23, 6.76, 6.95, 6.33, 5.29, 4.15, 3.99;
  - before: 6.27, 6.41, 6.40, 5.78, 4.54, 3.63, 3.63.
- So there is a peak at e = 3 rather than a broad maximum, and at e = 7 the formula is 0.5 too deep after the maximum, not 0.9.
- Own amplitudes per configuration inside the formula: 1.39 after, 1.68 before and 1.95 on the diagonal, against the shared 1.59 (sc_phase.txt line 22).

Add this bullet: "- The free values depend on holding the coefficient of $M_{t-1}^+$ at 1.93. With it free as well (`check_mech5.txt`), the rows for $a_{\text{new}} \ge 2$ are 6.23, 6.76, 6.95, 6.33, 5.29, 4.15, 3.99 (after) and 6.27, 6.41, 6.40, 5.78, 4.54, 3.63, 3.63 (before). That is a peak at $e = 3$, and at $e = 7$ the formula is then 0.5 too deep after the maximum. Fitted with its own amplitude per configuration, the cosine is 1.39 after the maximum, 1.68 before it and 1.95 on the diagonal, against the shared 1.59."

8. Section 5.1 overall (lens d): it does not separate tested terms from readings. Only the agent's split by source is marked as unchecked. Status of each term:
- Stored pair: a label for fitted numbers; fine.
- Cosine: tested here. It holds at overtakings and fails as a derivation at new runners-up (finding 2).
- Size: contradicted by the exact write (finding 3).
- Young step: fitted. "Neuron 5 timing" is a reading; the split by source is unverified (already marked).
  - "The deficit is the same for the maximum and for a runner-up" holds only for the fitted averages (1.16 and 1.16). Per e, the agent's free-cell steps are 0.81–1.59 (search_mech.md line 116).
  - Proposed text: "The deficit is on average the same (1.16 for both when fitted separately; per value of $e$ it ranges from 0.8 to 1.6)."
- e = 1: now checked. −ℓ_runner[C]·W[C,4] = 4.419 (sc_events.txt line 2).
  - At overtakings with e = 1, all four comparators are off in 98% of events and the write is 4.27 per unit of gap (line 14), about 0.85 of the peak.
  - At a new runner-up with e = 1, only neurons 6 and 8 are off (P = 0.59 and 0.58, line 26), and the write is 4.06 per unit of x_t − S_(t−1) (line 48).
  - Replace "so the write sits at the peak" with "so the write sits near the peak (0.85 of it, measured)".
  - Replace section 8's "Not checked by me: … and the launch write of 4.42" with "The launch write, 4.42, was recomputed from the weights (4.419) by a reviewer; at a new runner-up with $e = 1$ the write goes through neurons 6 and 8 only (4.06 per unit of $x_t - S_{t-1}$). Not checked by me: the agent's split of the young step by source (1.25 and 1.23)."
- Decay: supported (see the checked list).
- A new maximum: "still holds the overtaken maximum" is false for e ≥ 6 (finding 4).

Also suggest tagging each 5.1 bullet as "(tested: …)" or "(reading)".

9. Nit, section 2 table: "49.9%, of which 17.7% with a_S = 0". The 17.7% is a share of all states, which is 35% of this configuration. Replace with "49.9% (17.7% of all states have $a_S = 0$)".

CHECKED AND FOUND CORRECT
- Arithmetic of the derivation:
  - κ_C = 2.340∠108.2° and the peak phase 71.8°; the sign −2Re(λzκ_C) is right (clipping adds −ℓ[n] times the pre-activation).
  - The phase that matters is that of λ z(t−1): 42.8° at e = 2 and 77–78° at e = 3 on data (sc_events.txt lines 1, 15–16).
- Fitted phase agrees with 2.84:
  - the profile minimum is at 2.80 (bench 4.021% against 4.03% at 2.84; sc_phase.txt lines 2–19);
  - a free phase inside the formula gives 2.79;
  - per configuration 2.74–2.83.
- Section 5.4's explanation of the skeleton's 2.34: adding only the e = 1 bump moves it to 2.81; the young step alone gives 2.28 and the decay alone 2.29 (sc_phase.txt lines 26–29).
- Frequency: inside the formula with a free phase the best is 42.5° (sc_freq.txt). It is only weakly pinned: 40°–45° are within 0.02 points.
- Refit of the formula on seed 1: 1.933, 5.032, 1.171, 5.645, 1.594, leaving 4.03% / 3.97% and scale-free 22.0% / 21.6% (sc_literal.txt lines 14–15).
- Section 4 numbers: 9.78% for the best function of the two values; 10.61% for 1.77 Mp⁺ + 5.31 S⁺. Configuration shares 18.0 / 49.9 / 32.2%. (sc_misc.txt)
- Decay claim ("from the second step after the event on, the coordinate only decays"): on unchanged pairs at least 3 steps old, y_t − 0.9735 y_(t−1) has mean −0.015 and sd 0.165 against a mean y of 7.7; the least-squares rate is 0.9733 (sc_misc.txt).
- Tables in sections 5.2, 5.3, 5.4 and 7 match formula_final.txt, user_form.txt and check_T.txt. All rows of section 6 match eval_candidates.txt.
- "As a factor on the whole formula it is worse" agrees across agents (4.21% against 3.93% from the factor agent; 4.66% against 4.53% from harm).
- The T-diagnosis coefficients are stable and not a collinearity artefact (finding 4); only its proxy and its omitted rows need fixing.
- Quality statements are fair. Raw: 4.03% against 3.49% best. Scale-free: 22.0% against 18.4% best. Both are reported side by side. The formula closes 92% of the gap between the two-value formula and the best function (raw) and 87% (scale-free). Nothing is overstated in the quality numbers themselves; the overstatements are in findings 2, 3, 5 and 6.