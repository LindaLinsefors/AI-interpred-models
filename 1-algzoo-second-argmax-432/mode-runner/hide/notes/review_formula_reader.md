READER REVIEW of 1-algzoo-second-argmax-432/mode-runner/formula.md. Line numbers refer to the current file. All replacement text uses \mathbf 1, following finding 2.

FINDINGS (most serious first)

1. Section 1: Question (line 7) and item 3 (lines 30–34). The answer to her guess puts the failure in the wrong place, and it relies on one undefined symbol and one clashing symbol.
- What is wrong:
  - The $a$ in "$\cos(42.75°\,(a - a_M))$" is never defined. Section 5.4 silently reads it as $a_S$.
  - In the question, $a_M$ is her symbol: in report_v2.md it is the age of $M_t$, which is 0 at a new maximum. Line 9 redefines $a_M$ as the age of $M_{t-1}$, and section 1 never says that this is a different quantity (only section 2, line 46, does).
  - With her $a_M$, $|a_S-a_M| = e$ in all three configurations. Because the cosine is even, $\cos(42.75°(a_S-a_M)) = \cos(42.75°\,e)$. So her term as written is already a function of $e$. It explains nothing because it has no phase: it peaks at $e = 0$. The sign of the difference matters only once a phase is added.
  - So "wrong in its variable" and "The variable must be $e$, not $a_S - a_M$ … with or without a phase" misplace the failure. A physicist will notice the evenness at once.
- Evidence:
  - hide/formula/user_form.txt rows (b), (c), (d): 9.90%, 9.90%, 6.63%.
  - My split (hide/formula/rev_reader/check_reader.txt, part 5), all fitted on seed 1 and scored on the test set:
    - signed difference with a phase, constant on the diagonal: 9.90%
    - $e$ with a phase, constant on the diagonal: 7.57%
    - signed difference with a phase plus a cosine in $a_M$ on the diagonal: 8.96%
    - $e$ with a phase plus a cosine in $a_M$ on the diagonal: 6.63%
    So once there is a phase, the sign costs 2.3 points, and the diagonal cosine is worth another 0.9.
  - search_factor.md (Notation: "Equivalently e = |a_S − age of M_t|") and search_mech.md ("What I learned" 1) say the same.
- Replace the last sentence of line 7 with: "First from the two values, then with a correction from the two ages, where you expected a term like $\cos(42.75°\,(a - a_M))$, with $a$ the age of the runner-up and $a_M$ that of the maximum."
- Replace item 3 with:
"**3. Your guess is right in its frequency and, up to the sign, in its variable; it lacks a phase.**
   - The frequency is the clock's: fitted freely it comes out at 42.2° to 43.1° once the formula has its other age terms (section 5.4).
   - The variable: take your $a$ as $a_S$ and your $a_M$ as the age of $M_t$, which equals the $a_M$ of this report except at a new maximum, where it is 0. Then $|a_S - a_M| = e$ in every configuration, and $\cos(42.75°\,(a_S - a_M)) = \cos(42.75°\,e)$ because the cosine is even.
   - The phase: as written the term explains nothing (9.90% left against 9.93%), because it peaks at $e = 0$. The coefficient of $S_t^+$ has a broad maximum at $e = 1$ to 4 and a minimum at $e = 6$ to 7 (section 5.3). The formula's cosine peaks at $e = 2.84$, which follows from the weights and the clock's phase at age 2 (section 5.1).
   - With a phase, the sign has to go. $\cos(42.75°\,(a_S - a_M - c))$ gives a runner-up that arrived after the maximum and an old maximum that was overtaken opposite phases, but both depend on $e$ in nearly the same way. Signed, the term still leaves 9.90%; with $e$ it leaves 7.57%, and 6.63% when a new maximum gets its own cosine (section 5.4).
   - It fits best on the coefficient of $S_t^+$: $5.04 + 1.59\cos(\dots) = 5.04\,\big(1 + 0.32\cos(\dots)\big)$. As a factor on the whole formula it fits worse (section 5.4)."
- Option, which I prefer: use report_v2's $a_M$ (the age of $M_t$) throughout. The four quantities fix it: it is 0 if $S_t = M_{t-1}$ and the age of $M_{t-1}$ otherwise.
  - Then $e = |a_S - a_M|$ and $\min(a_S,a_M)$ = "steps since the event" hold in every configuration, with no special case. This also fixes finding 3 and removes the clash.
  - A new maximum becomes $a_M = 0$, and the diagonal formula reads $(5.65 + 1.59\cos(42.75°\,(a_S - 2.84)))\,M_{t-1}^+$.
  - Places to change: lines 9, 11, 12, 22, 46, the table at line 49, lines 55 and 89, and 5.4 row 4. The $\max(a_S, a_M)$ terms of section 6 are unchanged, because on the diagonal $\max(a_S, 0) = a_S$.

2. Lines 9, 26 (three times) and 87: `\mathbb 1` renders as a plain "1" in VS Code.
- What: the KaTeX in the built-in markdown-math extension and the KaTeX 0.13.11 in her mdmath extension both lack a double-struck 1. KaTeX falls back silently to the normal font. The preview therefore shows "1.17 1[e = 1]" and "1[·] is 1 if the condition holds".
- Evidence:
  - check_reader.txt part 6: in AMS-Regular, the font of \mathbb, the digit '1' has no metrics in all five VS Code builds and in mdmath, while 'A' does.
  - mdmath's katex.js, lines 5347–5365: the font is used only if `lookupSymbol(...).metrics` exists; otherwise KaTeX uses the default font.
- Replace: `\mathbb 1` with `\mathbf 1` everywhere. report_v2.md already writes $B_c\mathbf 1$. Line 9 becomes "$\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise."

3. Line 12 and the last sentence of line 55: $a_{\text{new}}$ is defined wrongly on the diagonal.
- What: on the diagonal, $\min(a_S, a_M) = a_M \ge 1$, but the event is now (0 steps ago). Line 55 even adds "(in the first configuration the event is now)", which contradicts its own formula. "The age of the newer input" is also undefined there, because there is only one input. This is harmless for the formula, which uses $a_{\text{new}}$ only off the diagonal. But anyone who applies the definition goes wrong: my first version of rev_reader/check_reader.py did (50% instead of 0% in part 5c). The agents' code sets it to 0 on the diagonal (cand_mech.py line 38, cand_factor.py line 33, cand_sparse.py line 25).
- Evidence: check_reader.txt part 2.
- Replace line 12 with: "- Off the diagonal ($a_S \neq a_M$), $a_{\text{new}} = \min(a_S, a_M)$ is the age of the newer input, i.e. the number of steps since the event. On the diagonal the event is now; $a_{\text{new}}$ is not used there."
- Replace the last sentence of line 55 with: "Off the diagonal, $a_{\text{new}} = \min(a_S, a_M)$ is the number of steps since the event; in the first configuration the event is now."
- Alternative, following her rule against redundant variables: drop $a_{\text{new}}$. Write $0.9735^{\max(\min(a_S, a_M) - 2,\,0)}$ in the formula, and name the table groups "both inputs at least two steps old". Or adopt the option in finding 1.

4. Line 16 and line 71: the formula "from the two values alone" is conditioned on the ages.
- What: the conditions are written as $a_S \neq a_M$ and $a_S = a_M$. Section 4 says the case can be read from the values, but the equation does not show it.
- Evidence: check_reader.txt part 2: $a_S = a_M$ exactly when $S_t = M_{t-1}$, on all 200,000 test states.
- Replace both lines with:
"$$\zeta_{\text{runner}} \approx 1.63\,M_{t-1}^+ + 5.67\,S_t^+ \quad (S_t < M_{t-1}), \qquad \zeta_{\text{runner}} \approx 6.17\,M_{t-1}^+ \quad (S_t = M_{t-1}:\ x_t \text{ is a new maximum}).$$"

5. Section 5.1, line 84 (and lines 33 and 81): the phase derivation contains a wrong statement, and "from the weights" overstates where 2.84 comes from.
- What:
  - "78.8° when the older input is 3 steps old at the event, and 42.75° less per step before that" is wrong for the step before: at $e = 2$ the phase is 42.8°, only 36° less. The value 2.84 extrapolates back from $e = 3$ at 42.75° per step.
  - 36° is the clock's measured phase at age 2. It comes from a fitted law in report_v2.md, section 5 (line 51, "when the gap is large"). So 2.84 rests on the weights plus a measurement. search_mech.md, part A, says so ("The clock's first step is 36°, not 42.75°").
- Evidence: check_mech5.txt line 3 gives the phases [42.8, 78.8, 121.8, …].
- Replace the last two sentences of line 84 with: "The phase at the event is that of $\lambda_{\text{clock}} z$: 78.8° when the older input was 3 steps old at the event, and about 42.75° more for each further step; at $e = 2$ it is 42.8°, because the clock's first step is only 36° (`check_mech5.txt`). A cosine that turns by 42.75° per step and has the right phase at $e = 3$ peaks at $e = 3 - (78.8° - 71.8°)/42.75° = 2.84$."
- Replace line 81, second sentence, with: "The numbers 42.75° and 0.9735 come from the weights, and 2.84 from the weights and the clock's phase at age 2 (36°, `report_v2.md`, section 5)."
- Line 33 is covered by the replacement in finding 1.

6. Line 40 and section 8, line 184: "Four independent searches arrived at the same structure" is overstated.
- What:
  - The sparse search has no $e = 1$ term. Its final vocabulary had no indicator of $e$ (sparse/select_clean.py lines 3–5), and cand_sparse.py contains none.
  - All four agents define $e$ and $m$ in the words of the lead's own exploration. explore_basis.py lines 3–4 say "age of the maximum at the event that made the current pair … steps since that event"; search_mech.md line 19 repeats this verbatim. All four notes also cite the lead's harmonic models. So $e$ was very likely given to the agents, which makes their agreement on $e$ a test of the lead's hypothesis rather than an independent finding. The task prompts should be checked to confirm this.
- Replace line 40, second sentence, with: "Four searches with different methods arrived at nearly the same structure (section 8)."
- Replace the section 8 bullet with: "**Four searches.** Four agents searched for a formula from different angles: from the mechanism, from harmonics of the clock angle, by sparse selection from about 14,500 candidate terms, and as a base formula times a correction, as you suggested. They started from the variable $e$ of my first exploration (`explore_basis.py`), and each tested it against the signed difference. All four found a cosine at the clock frequency on the coefficient of $S_t^+$ with its peak at $e \approx 2.4$ to $3.0$, a decay with the runner eigenvalue, and a step of about 1.0 to 1.6 for inputs at most one step old. Three also found the special case $e = 1$; the sparse search, whose final vocabulary had no indicator of $e$, uses second and third harmonics instead. Each fitted and selected on its own states and used the test set only for its final numbers."

7. Lines 56, 84 and 186: the letter $e$ is used both for Euler's number and for the age variable.
- What: line 56 writes "$0.951\,e^{i\,42.75°}$" one line after the age $e$ is defined. Line 84 writes "$2.34\,e^{i\,108.2°}$" in the same paragraph as "peak at $e = 2.84$". Line 186 has both on one line.
- Replace: line 56 with "$0.951\exp(i\,42.75°)$"; line 84 with "$\kappa_C = \dots = 2.34\exp(i\,108.2°)$"; line 186 with "$\kappa_C = 2.340\exp(i\,108.2°)$".

8. Line 34: "As a factor on the whole formula it is worse" has no support in the body.
- What: no section of formula.md contains this comparison. Also, "belongs" sits badly with section 5.1, which says the write is mechanically proportional to the clock radius and not to $S_t$, and that the fit puts it on $S_t^+$.
- Evidence:
  - search_factor.md item 4: 4.21% as a factor on the whole formula, against 3.93% as a factor on the coefficient of $S_t^+$ and 4.01% as an additive term, at 7 numbers.
  - search_harm.md line 74: 4.66% against 4.53% (validation).
  - search_sparse.md line 65: 7.32% against 7.22%.
- Replace: "belongs" with "fits best" (done in finding 1). Add after the 5.4 table: "Put on the whole formula instead of on the coefficient of $S_t^+$, the cosine fits worse in all three searches that tried it: 4.21% against 3.93% at 7 fitted numbers (`search_factor.md`), 4.66% against 4.53% (`search_harm.md`, validation), 7.32% against 7.22% (`search_sparse.md`, validation)."

9. Line 36 and section 7: the ranges in item 4 hold only for older pairs, and $T_t$ is not always "the old runner-up".
- What:
  - The ranges 5.4–6.2 / 0.7–0.8 and 0.4–1.6 / 3.7–5.0 come from the rows of check_T.txt with both inputs at least two steps old. For "$x_t$ a new runner-up" they are 4.0–5.0 / 1.1–2.0 and −1.4 to −1.3 / 6.4–6.7.
  - In the groups with both inputs at least two steps old, $T_t$ arrived after the event in 60% of states: a later input below $S_t$ is third. The share runs from 83% at $e = 1$ to 25% at $e = 7$.
  - The reading survives, and is stronger for the displaced runner-up. With separate coefficients for the two kinds of $T_t$, the displaced runner-up gets 0.6–0.9 at $e$ = 1–3 and 4.2–5.5 at $e$ = 6–7; a later third input gets 0.7–0.8 and 2.8–3.7.
- Evidence: check_T.txt; rev_reader/check_reader.txt part 5c; rev_reader/check_T_split.txt.
- Replace line 36 with: "**4. What the cosine stands for.** It says whether the event overwrote the previous runner-up in the coordinate. With the third largest input $T_t$ fixed as well, for pairs whose inputs are both at least two steps old, the coefficient of $S_t^+$ is 5.4–6.2 and that of $T_t^+$ 0.7–0.8 when the older input was 1–3 steps old at the event, but 0.4–1.6 and 3.7–5.0 when it was 6–7 steps old (section 7). A formula in $M_{t-1}$ and $S_t$ alone sees this as a clock factor on $S_t$."
- Add to section 7, after the table: "- $T_t$ is the runner-up that the event displaced only if no later input fell between the two. With both inputs at least two steps old, a later input is third in 60% of the states (83% at $e = 1$, 25% at $e = 7$). Fitted separately, the displaced runner-up has a coefficient of 0.6–0.9 at $e = 1$–3 and 4.2–5.5 at $e = 6$–7, and a later third input 0.7–0.8 and 2.8–3.7 (`hide/formula/rev_reader/check_T_split.txt`)."

10. Line 38 (item 5): the miscount and two unclear phrases.
- What: "The other two age effects" is followed by three effects (the young step, the decay, and $e = 1$). "1.17 short" does not say 1.17 of what; it is a coefficient. "The write" is not yet defined in section 1.
- Replace with: "**5. The other three age terms are timing.** Neuron 5 writes an input into the coordinate two steps after it arrives, so the coefficient of an input that is at most one step old is 1.17 lower. From the second step after the event on, nothing more is written for the pair, and the coordinate decays by the eigenvalue of the runner mode, 0.9735 per step. When the two inputs arrived on consecutive steps ($e = 1$), neuron 4's pulse rather than the clock sets the comparators' thresholds at the second arrival, and their write is as large as at the cosine's peak (section 5.1)."

11. Section 1 uses terms that are defined only in section 2 or in report.md.
- What: $M_{t-1}$ and $S_t$ (line 7), $w_4$ (line 9), "the clock" (line 31, defined at line 56), and "the runner eigenvalue" (line 38). The question also uses $a_M$ before line 9 defines it.
- Replace line 9 with the following, and move the paragraph above **Question.**: "**Notation used in this section** (section 2 has the details). $M_{t-1}$ is the largest of $x_0..x_{t-1}$ and $S_t$ the second largest of $x_0..x_t$, the runner-up. $\zeta_{\text{runner}}$, the runner coordinate of `report.md`, is in units of $w_4 = 10.157$, the input weight of neuron 4. An input that arrived $a$ steps before the current step $t$ has age $a$; $a_M$ is the age of $M_{t-1}$ and $a_S$ that of $S_t$ (in `report_v2.md`, $a_M$ is the age of $M_t$, which is 0 when $x_t$ is a new maximum). $M_{t-1}^+ = \max(M_{t-1}, 0)$ and $S_t^+ = \max(S_t, 0)$. $\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise. The *clock* is the mode of the network whose coordinate turns by about 43° per step while a maximum stands. The *event* is the arrival of the newer of the two inputs that hold $M_{t-1}$ and $S_t$; when $a_S = a_M$ ($x_t$ is a new maximum, and $S_t$ and $M_{t-1}$ are the same input) it is the arrival of $x_t$."

12. Section 2 table, line 52: two cells are misleading.
- What: the "what happened" cell describes only the subcase $a_S = 0$. "49.9%, of which 17.7%" reads as 17.7% of the 49.9%, but it is 17.7% of all states.
- Evidence: formula_final.txt lines 8–11 give the shares 0.180, 0.177, 0.322 and 0.322.
- Replace with: "| runner-up after the maximum | $a_S < a_M$ | $S_t$ arrived after $M_{t-1}$; with $a_S = 0$, $x_t$ is a new runner-up | 49.9% (17.7% with $a_S = 0$, 32.2% with $a_S \ge 1$) |"

13. Line 26: the main equation is hard to read and apply as printed.
- What:
  - It is one display line of about 125 symbols. KaTeX does not wrap display math, and the markdown-math styles add no scrolling, so it is wider than a typical preview pane.
  - "and $a_S < a_M$" is implied off the diagonal, where $a_M \ge 1$ and $a_S \ne a_M$.
  - "(5 fitted numbers)" sits above equations that show 1.59 twice and 1.17 three times, plus 2.84, 42.75° and 0.9735, without saying which numbers are shared or not fitted.
- Evidence: check_reader.txt part 2 shows the two indicators agree on all 200,000 test states.
- Replace line 20 and the equation of line 26 with the following. The $$…$$ block must stay on one line of the file, as lint_report.py requires.
  "**2. With the two ages** (5 fitted numbers: 1.93, 5.04, 5.65, 1.59 and 1.17, of which 1.59 and 1.17 each appear twice; 42.75°, 2.84 and 0.9735 are not fitted, section 5.1). If $x_t$ is a new maximum ($a_S = a_M$):"
  "$$\begin{aligned}\zeta_{\text{runner}} \approx{}& 0.9735^{\max(a_{\text{new}} - 2,\,0)}\Big(1.93\,M_{t-1}^+ \\ &\qquad + \big(5.04 + 1.59\cos(42.75°\,(e - 2.84)) + 1.17\,\mathbf 1[e = 1]\big)\,S_t^+\Big) \\ &- 1.17\,\big(\mathbf 1[a_M = 1]\,M_{t-1}^+ + \mathbf 1[a_S \le 1]\,S_t^+\big).\end{aligned}$$"

14. Section 5.4 (lines 130–140): one row makes two changes, and a symbol clashes.
- What:
  - Row 4 makes two changes at once: it replaces the signed difference by $e$, and it adds a cosine on the diagonal.
  - $a$ is used for the coefficient of $M_{t-1}^+$ here, but means an age everywhere else.
  - "In all of them … $a\,M_{t-1}^+ + B\,S_t^+$" is not true of the last row, where the coefficient of $M_{t-1}^+$ depends on the ages.
- Evidence: check_reader.txt part 5.
- Replace the first sentence of line 130 with: "Each model below was fitted on seed 1 and scored on the test set. In the first five, $\zeta_{\text{runner}} = C\,M_{t-1}^+$ on the diagonal and $A\,M_{t-1}^+ + B\,S_t^+$ off it, with $B$ as listed and constants $A$, $C$ unless the row says otherwise."
- Replace row 4 with two rows:
  "| with $e$ in place of $a_S - a_M$, with a phase | $b + k_1\cos(42.75°\,e) + k_2\sin(42.75°\,e)$ | 5 | 7.57% | 38.2% |"
  "| the same, and $C$ with cos and sin of $42.75°\,a_M$ | as above | 7 | 6.63% | 30.3% |"
- Add below the table: "The signed difference with a phase and the same diagonal terms leaves 8.96% (scale-free 38.2%), so $e$ gains 2.3 points and the diagonal's cosine another 0.9 (`rev_reader/check_reader.txt`)."
- In line 140, change "In the fourth row" to "In the row with 7 numbers".

15. Section 5.1, line 87: the launch sentence cannot be followed.
- What: "4.42 per unit, 0.99 of the cosine's peak" does not say per unit of what, or what the peak is. The fitted cosine amplitude is 1.59, so a reader cannot get 4.42/0.99 from the text.
- Evidence: search_mech.md, part C: the launch write $-\ell_{\text{runner}}[C]\cdot W[C,4] = 4.42$ against the clock write's peak 4.45; and $2\,|\kappa_C|\,|\lambda_{\text{clock}}| = 2 \times 2.340 \times 0.951 = 4.45$.
- Replace with: "- **$e = 1$.** When the two inputs arrived on consecutive steps, the comparator thresholds at the second arrival are set by neuron 4's pulse (the *launch*, `report_v2.md`, section 4.3), not by the clock. The agent computes that the launch writes $-\ell_{\text{runner}}[C]^\top W[C, 4] = 4.42$ per unit of neuron 4's pulse, against $2\,|\lambda_{\text{clock}}\,\kappa_C| = 4.45$ per unit of clock radius for the clock's write at its best phase. So at $e = 1$ the write is as large as at the cosine's peak, where the cosine alone gives $\cos(42.75°\,(1 - 2.84)) = 0.20$ instead of 1. The bump $1.17\,\mathbf 1[e = 1]$ makes up the difference, which would be $1.59\,(1 - 0.20) = 1.28$; fitted freely it is 0.9 to 1.3, so the formula uses one fitted number, 1.17, for this bump and for the young step."
- Optional simplification: search_mech.md part C and mech/m13_launch.txt report that putting the cosine at its peak at $e = 1$, instead of the bump, fits equally well (4.03%) if the diagonal also gets the young step.

16. Section 5.1, line 86: the parts of the young step do not add up.
- What: +2.11 − 0.78 = 1.33, not the stated 1.25. In m12_sources.txt the −0.78 is "wave clips", summed over all wave neurons, not neuron 0 alone. The rest is neuron 9 (−0.07) and the input (−0.02). The agent also calls the equal totals a coincidence, which the text omits.
- Evidence: mech/m12_sources.txt lines 41 and 43; search_mech.md, part B.
- Replace the last two sentences with: "The mechanistic agent's split by source (`mech/m12_sources.txt`) gives 1.25 for the maximum (neuron 5: +2.11; the clipped wave neurons: −0.78; neuron 9 and the input: −0.09) and 1.23 for the runner-up (neuron 5: +1.10; the clipped wave neurons: +0.10; the rest: +0.03). The parts differ, and the agent calls the equal totals a coincidence. I did not check this split."

17. Three numbers that the files contradict.
- (a) Line 74, "Negative parts and a constant gain 0.01 points": the gain is 0.08 points.
  - Evidence: factor/f1_tables.txt lines 4–8 (9.932% to 9.854%); my refit in check_reader.txt part 5b (9.93% to 9.85%).
  - Replace with: "Adding the negative parts $\min(M_{t-1}, 0)$, $\min(S_t, 0)$ and a constant lowers it to 9.85%."
- (b) Line 67, "gives the same numbers within 0.06 points": the formula of the two values differs by 0.08 (9.93% against 9.85%), and every scale-free number by 0.3 to 0.7 points.
  - Evidence: eval_candidates.txt.
  - Replace with: "A second test set (seed 5), built after the searches had finished, gives numbers 0.04 to 0.08 points lower (0.3 to 0.7 points lower for the scale-free measure)."
- (c) Line 187, "It differs from the agent's code by at most 0.009": with the printed, rounded numbers the largest difference over the 200,000 test states is 0.021, and the 99th percentile is 0.009. The 0.009 of check_mech5.txt (line 6) compares the unrounded numbers on 20,000 states.
  - Evidence: check_reader.txt part 3.
  - Replace with: "It differs from the agent's code by at most 0.021 (at most 0.009 with the unrounded fitted numbers, `check_mech5.txt`)."

18. Lines 28 and 40: two sentences that had to be read twice.
- Line 28: section 1 calls the measure "Without the size of the inputs", while sections 3, 5.2, 5.4 and 6 call it "scale-free". It also does not say how a formula is scored on the ratio. Replace with: "Scale-free, that is for the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_t > 0.2$, predicted by the formula divided by $M_{t-1}$, it leaves 22.0% of the ratio's variance, against 46.2% for the formula of the two values and 18.4% for the best possible function (section 3)."
- Line 40: "The two formulas … (4.03% and 3.97%)" reads as one number per formula. Replace with: "Both formulas were scored on 200,000 test states that no fit used and on a second set of 200,000 that no search used: the formula with the ages leaves 4.03% and 3.97% on the two sets, the formula of the two values 9.93% and 9.85%." The second sentence is as in finding 6.

19. Section 6 (lines 144–162): an ambiguous column and two loose sentences.
- What: the column "what it adds" has a different baseline in each row. mech9's cell is relative to mech6 (it omits k), clock10's is partly relative to clock7, and sparse_16's to nothing. "A front of formulas" is jargon, and clock5 is not on the front, since mech5 beats it at 5 numbers. The constant that the agents found breaks the scaling just as $\max(a_S, a_M)$ does, but only the latter is said to.
- Replacements, checked against cand_*.py:
  - Line 144: "The four searches (section 8) give formulas of many sizes; the table lists, for each size, the one that leaves least, and clock5, the factor form of the formula of section 1."
  - Header: "how it differs from the formula of section 1".
  - Cells:
    - sparse_16: "second and third harmonics of the clock angle, own phases before and after the maximum, a constant; no $e = 1$ term"
    - H14: "own cosine amplitudes per configuration and for young inputs"
    - clock10: "the cosine as a factor on the coefficient of $S_t^+$; own amplitude after the maximum; a lower level before the maximum once it is two steps old; $-0.066\,\max(a_S, a_M)$"
    - mech9: "a share of the cosine on $M_{t-1}^+$ after the maximum; own level and phase before the maximum; own young step for the runner-up"
    - clock7: "the cosine as a factor, with a plateau at $e \le 2.9$ in place of the $e = 1$ term; $-0.065\,\max(a_S, a_M)$"
    - mech6: "a share of the cosine on $M_{t-1}^+$ after the maximum"
    - clock5: "the cosine as a factor $5.31\,(1 + 0.29\cos(\dots))$ with a plateau at $e \le 2.8$ in place of the $e = 1$ term; one level on and off the diagonal"
  - Line 162: "The term in $\max(a_S, a_M)$, like a constant, breaks the scaling of the network (a law must be of degree 1 in the inputs). It helps because the inputs that are not among the four quantities (the third largest, the negative ones) come from a fixed distribution, so their mean contribution does not shrink with $M_{t-1}$ and $S_t$. It is the reason clock7 and clock10 do well in the scale-free measure."

20. Smaller wording points.
- (a) Line 107: "Each row gives the free values for e = 1..9, then the formula's" describes the script's output, not the table, which has two rows per group. Replace with: "For each group, the row 'free' gives the fitted coefficients for $e = 1..9$ and the row 'formula' those of the formula." Also give the empty second header cell the label "fit".
- (b) Line 44: "the cases" of report.md are never used; drop "and the cases". The "In short" summary uses $\bar{\mathrm P}$ and $\ell_{\text{runner}}$ without saying what they are. Add: "($\bar{\mathrm P}$: the 13 neurons other than the pulse neurons; $\ell_{\text{runner}}$: the left eigenvector of the runner mode, eigenvalue 0.9735)". Also add "the input weight of neuron 4" after $w_4 = 10.157$.
- (c) Line 55: "the age of the maximum of that moment when the current pair was made" is awkward. Replace with: "Put differently, $e$ is the age that the maximum of the time had when the current pair was formed: the age of $M_{t-1}$ when the runner-up arrived, or the age of the old maximum when it was overtaken."
- (d) Line 89: the reader wonders why the diagonal formula has neither the young step nor the $e = 1$ bump when $a_M = 1$. Add: "The diagonal formula has neither the young step nor the $e = 1$ bump: at $a_M = 1$ the two cancel (neuron 5 writes 1.18 there against 2.8 for older maxima, while the comparators' write is already near its peak; `search_mech.md`, C)."
- (e) Line 97: the header "runner-up before" lacks its condition. Make it "runner-up before ($a_S > a_M$)".
- (f) Line 91: the sequence of fits is on the agent's validation set, so its last value is 3.99%, not 4.03%. Add "(3.99% here is the 4.03% of the test set)".

21. Order, optional. Section 5.4 (her form step by step) motivates $e$ and the phase on which 5.1 builds. Placing it first, as 5.1, would follow the rule "order by what supports what".

CAN A READER APPLY THE FORMULA FROM SECTION 1 ALONE? Yes. It is easy to find (section 1, item 2, as two display equations, with $e$ and $a_{\text{new}}$ defined just above) and easy to apply by hand.
- Worked example: $x = (0.3, 1.5, -0.2, 0.1, 0.9, -0.5, 0.4)$, $t = 6$.
  - $M_{t-1} = 1.5$ is $x_1$, so $a_M = 5$; $S_t = 0.9$ is $x_4$, so $a_S = 2$. This is a runner-up after the maximum, with $e = 3$ and $a_{\text{new}} = 2$, so the decay factor is 1. No young-step or $e = 1$ term applies.
  - $\zeta \approx 1.93 \cdot 1.5 + (5.04 + 1.59\cos 6.84°) \cdot 0.9 = 2.895 + 6.619 \cdot 0.9 = 8.852$.
  - cand_mech's mech5 gives 8.851. The network's own value for this sequence is 8.43, as expected, since the formula estimates the mean over all states with the same four quantities.
- Three more states agree with cand_mech within 0.007, which is the rounding of the printed numbers (check_reader.txt part 1):
  - a new maximum with $a_M = 4$
  - $a_S = 0$ under a maximum one step old (both young steps and the $e = 1$ bump)
  - a runner-up before the maximum with decay $0.9735^4$
- The printed formula is unambiguous. The obstacles to applying it are findings 2, 3, 13 and 20(d): indicators that render as plain 1s, one very wide line, a definition of $a_{\text{new}}$ that is wrong on the diagonal, a redundant condition, and no word on why the diagonal formula has no young step.

CHECKED AND FOUND CORRECT
- Every variance-left number in sections 1, 4, 5.2, 5.4 and 6 matches formula_final.txt, user_form.txt and eval_candidates.txt. These include 9.93/9.85, 4.03/3.97, 3.49/3.45, 22.0/21.6/18.4 and 46.2. The per-configuration entries of 5.2 add up to the totals.
- The best possible function of the two values leaves 9.78% (my check, from the test-set groups).
- The 5.3 table matches formula_final.txt lines 27–32. Its empty cells are age combinations that would need $t > 9$.
- The section 7 table and the drop from 3.69% to 1.24% match check_T.txt.
- These numbers check: $\kappa_C = 2.340$ at 108.2°, 71.8°, the peak at 2.84, $2|\lambda_{\text{clock}}\kappa_C| = 4.45$, $\cos(42.75° \cdot (1 - 2.84)) = 0.20$, $1.59/5.04 = 0.32$, $360°/42.75° = 8.4$, and $1.41\cos(42.75°(e - 2.34))$ (user_form.txt line 6).
- $1.77\,M + 5.31\,S$ leaves 10.6% (factor/f2_ladder.txt).
- These match the agents' notes: the free decay rate 0.96–0.98, the 0.25 points lost without decay, the $e = 1$ bump fitted freely at 0.9–1.3, the 14,510 candidate terms, the ceiling of 3.71% for formulas linear in the values, and "mainly a constant".
- The fitted frequency of 42.2° to 43.1° with the $e = 1$ and young terms matches the notes (mech 43.1°, factor 42.2–42.7°, harm 42.71–42.74°). For "34° to 40°" without those terms, harm reports 33–38°.
- The configuration shares are 18.0%, 17.7% + 32.2% = 49.9%, and 32.2%.
- The printed condition "$a_S \le 1$ and $a_S < a_M$" is correct, only redundant.
- Markdown: the dollar signs balance, every display equation is alone on its line, and no table row has a pipe inside math (mechanistic-report/hide/lint_report.py). The tables inside list items render. The text says "neurons" throughout and uses "units" only for units of measurement.

FILES (my checks, .py and .txt only)
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_reader\check_reader.py and check_reader.txt: worked examples, the simplifications, rounded formula against the agent's code, best function of the two values, the 5.4 split, the negative parts, the arrival of $T_t$, the KaTeX font check. Runs in about 10 s.
- c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\rev_reader\check_T_split.py and check_T_split.txt: section 7 with separate coefficients for a third input that arrived before or after the event.