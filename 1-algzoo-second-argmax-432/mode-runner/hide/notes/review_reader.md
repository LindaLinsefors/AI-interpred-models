READER'S REVIEW of 1-algzoo-second-argmax-432/mode-runner/report.md
(Reviewed the 283-line version, in which item 4 of section 1 is one inline sentence; the file changed once while I was reading. I cite sections and sentences, not line numbers.)

Are the answers easy to find? Yes. Question 1 is the bold first sentence of item 1, question 2 is the table in item 2, and "only M_{t-1} and S_{t-1}" is the bold start of item 3. One gap: the "Questions" paragraph lists two questions, but item 3 answers a third. Add to it: "What is left when only $M_{t-1}$ and $S_{t-1}$ are fixed?"

FINDINGS, most serious first

1. Section 5, table "Leaving one value out": "rise" has two units, and the uniform column misleads.
- Section 1 gives the rise in points of the total variance (+0.98, +1.56, +2.06). Section 5 gives it in absolute $V$ (+0.162, +0.258, +0.340) under the same word.
- The uniform column (+0.035, +0.098, +0.138) sits beside the normal one although the total variances are 5.12 and 16.48. It reads as if the values mattered 3 to 5 times less for uniform inputs. In points they matter as much or more.
- Evidence: hide/runner_subsets_uniform.txt lines 27-30 ("rise / Var(y)": +0.0069, +0.0191, -0.0002, +0.0270) and runner_subsets_normal.txt lines 27-30 (+0.0098, +0.0156, +0.0002, +0.0206).
- Replacement: caption "The rise is $V(\text{three values}) - V(\text{four values})$, given as absolute $V$ and in points (percent of the variance of $\zeta_{\text{runner}}$ over all states: 16.48 for normal, 5.12 for uniform inputs)." Columns and rows:
  | left out | $V$ | rise of $V$ | rise in points | rise of $V$, uniform | rise in points, uniform | what becomes free |
  | $M_t$ | 1.351 | $+0.003 \pm 0.003$ | $+0.02 \pm 0.02$ | $-0.001 \pm 0.001$ | $-0.02 \pm 0.02$ | ... |
  | $M_{t-1}$ | 1.510 | $+0.162 \pm 0.003$ | $+0.98 \pm 0.02$ | $+0.035 \pm 0.001$ | $+0.69 \pm 0.02$ | ... |
  | $S_{t-1}$ | 1.606 | $+0.258 \pm 0.004$ | $+1.56 \pm 0.02$ | $+0.098 \pm 0.001$ | $+1.91 \pm 0.02$ | ... |
  | $S_t$ | 1.688 | $+0.340 \pm 0.004$ | $+2.06 \pm 0.02$ | $+0.138 \pm 0.001$ | $+2.70 \pm 0.02$ | ... |
- In section 1, item 2, change the heading "rise over all four, in points" to "rise over all four, in percentage points of the total variance". "Points" is never defined.

2. Section 1, last sentence: "All numbers of items 1 to 3 were reproduced by agents that did not see my scripts (section 7)."
- Item 1 contains "8.8% for uniform inputs". Section 7 has only normal inputs.
- Evidence: hide/notes/measure_pairs_singles_exact.md line 147, "Scope: N(0,1) inputs only ... I did not do uniform inputs"; measure_triples_exact.md and measure_exact-resampling.md are N(0,1) only.
- Replacement: "All numbers of items 1 to 3 for normal inputs were reproduced by agents that did not see my scripts (section 7)." Change this back if a later check covers uniform inputs.

3. Section 6, first bullet: "So what matters is how the two arrivals lie relative to each other, not each on its own."
- The numbers show an interaction (5.8 points jointly against 3.4 + 1.3). They do not show that the relative position is the variable; $V$ with only the difference of the two arrival steps fixed was not measured.
- "Not each on its own" contradicts the same table: the arrival step of $M_{t-1}$ alone removes 3.4 of the 7.5 points.
- Replacement: "So the two act jointly: what one arrival step tells depends on the other. Whether their difference alone carries this was not measured."

4. Terms and symbols used before or without definition.
Is the forward reference from section 1 to section 2 acceptable? Mostly. These need a few words in place or a line in section 2:
a. Section 1, Test: "states" means (input sequence, step $t$), but elsewhere in the project "state" is $h_t$. Add "(a state is an input sequence together with a step $t$)".
b. Section 1, Questions: gloss the four values once: "(the largest and second largest of $x_0..x_{t-1}$, and of $x_0..x_t$)".
c. Section 1, item 2: "needed" is never defined. Add after the bold sentence: "A value is called needed if the variance left rises when it alone is no longer fixed."
d. Section 1, item 4: "With $a^+ = \max(a, 0)$" uses $a$, which is the age in the notation of report_v2.md that section 2 adopts. The superscript is also defined only here, although sections 5 and 8 use it and section 2 is supposed to hold the definitions. Section 8 adds a second notation, $[\,\cdot\,]_+$, without definition. Replacement in item 4: "With $M^+ = \max(M, 0)$, and likewise for $S$, the fit ...". Add to section 2: "$[y]_+ = \max(y, 0)$ is the positive part; $M^+$, $S^+$, $T^+$ are short for $[M]_+$, $[S]_+$, $[T]_+$."
e. Section 1, item 7: $\lambda$ is a scale factor here, but section 2 gives "the eigenvalue 0.9735" and report_v2.md uses $\lambda_k$ for eigenvalues. No symbol is needed. Replacement: "The network has no biases, so multiplying all inputs by a positive factor multiplies $\zeta_{\text{runner}}$ by the same factor. A law for it has to be homogeneous of degree 1 in the inputs."
f. Section 3, sampler test: $z$ is not defined, and "above 2" means $|z|$. See finding 8 for the rewrite.
g. Section 5, "Why $M_t$ is not needed": "comparators" and "neuron 4's pulse" appear before any definition (comparators are first identified in section 8; "pulse" never). Section 8 also uses "wave neurons", "level coordinate"/$\zeta_{\text{level}}$, "echo mode" and "the tape work" without definition. Add one line to section 2: "Neuron groups, as in report_v2.md: comparators 1, 6, 7, 8; pulse neurons 4, 5, 9 (neuron 4 fires at the step of a new maximum, neuron 5 one step after an input that comes close to the runner-up, neuron 9 one step after a new maximum); wave neurons 0, 2, 3, 10 to 15. The level mode is the eigenvector of $A$ with eigenvalue 1.0099, with coordinate $\zeta_{\text{level}}$; the echo mode is the one with eigenvalue 0.001." The eigenvalue values and the description of neuron 5 are taken from the project CLAUDE.md; please confirm them against report_v2.md.
h. Section 8, colleague bullet: "holds for a re-mixed coordinate and not for the eigen-coordinate" is an "X, not Y" with neither defined. Replacement: "He notes that 'the runner level is $S$' holds for a coordinate he builds as a combination of several mode coordinates, and does not hold for the coordinate of the eigenvector itself (our $\zeta_{\text{runner}}$ up to normalisation)." Confirm the wording against read_colleague.md.
i. Section 8, last bullet: "the sizes of the writes" is jargon. Replacement: "... matches the amounts by which a new runner-up raises the coordinate (above: 5.7 to 6.5 or 2.6 to 3.8 per unit of $x_t - S_{t-1}$), which depend on how old the maximum is when the runner-up arrives."
j. Section 8, "What reads it", third bullet: "the scores" and the normalisation of $r_{\text{runner}}$ are not given. Add: "(scores $= U h_t$; $r_{\text{runner}}$ scaled so that $\ell_{\text{runner}}^\top r_{\text{runner}} = 1$)", if that is the normalisation used.
k. Letter clashes, minor: $V$ is the comparator part of the scores in report_v2.md, and $c$ (item 7) is close to $c_n$ (section 8). Neither clashes inside this report. Acceptable; say so if you keep "the notation is that of report_v2.md".

5. Section 1, item 3: "The best pair is $M_{t-1}$ with $S_t$: 9.8%, which is the three needed values without $S_{t-1}$."
- I read it three times. Item 2 gives "all but $S_{t-1}$" as 9.7%; both are 9.75% in section 5 (1.606 and 1.607 of 16.475). The reader sees 9.7 against 9.8 for what the sentence calls the same thing.
- Replacement: "The best pair is $M_{t-1}$ with $S_t$: 9.75%. These are the three needed values with $S_{t-1}$ left out, and the result equals the 9.75% of 'all but $S_{t-1}$' in item 2, as it must if $M_t$ adds nothing." Write 9.75% in the item 2 row as well, or give two decimals throughout that table (8.18, 8.20, 9.16, 9.75, 10.25).

6. "Variance left" has four denominators, and only one switch is announced.
- Defined in section 1 and section 3 as a share of the variance over all states.
- Section 4 "By step": share of the variance at that step (announced).
- Section 4 "By case": share of the variance in the case (not announced). Add before the table: "Here the variance left is relative to the variance of $\zeta_{\text{runner}}$ in the case."
- Section 4 bullet on positive $S_{t-1}$: share of "their variance" (clear enough).
- "Pooled over the steps, with $t$ fixed, 7.5% is left" switches back silently. Replacement: "Averaged over the steps, $V(\text{four values}, t) = 1.239$, which is 7.5% of the variance over all states."
- By-step table, last three row labels ("$V$ where $x_t$ is below $S_{t-1}$" and so on): it is unclear whether $t$ is fixed and whether these are the cases of section 2. Replacement labels: "$V$(four values, $t$), case below", "..., case new runner-up", "..., case new maximum".
- Section 7, first table: the rows "below, new runner-up, new maximum" and "at $t = 2$ and $t = 9$" make sense only as continuations of the row above. Replacement labels: "$V$(four values) by case: below, new runner-up, new maximum" and "$V$(four values, $t$) at $t = 2$ and at $t = 9$".

7. "Arrival step" against "age" (sections 1, 2, 3, 6, 7 against 6, 8, 9).
- The report introduces "arrival step" although the project's notation (report_v2.md: only step $t$ and age $a$) already has the age. Section 6 then says the two are equivalent, section 8 uses "steps old" and "ages", and the scripts print "ages".
- Every row that fixes an arrival step also fixes $t$, so the conditioning is identical.
- Proposal: use "age" in section 1 item 5, section 6 and section 7 ("with the step $t$ and the ages of $M_{t-1}$ and $S_{t-1}$ fixed as well"). Delete the definition bullet in section 2 and the sentence "'Its arrival step' is equivalent to its age ..." in section 6. In section 3 step 2 write "The steps at which $M_{t-1}$ and $S_{t-1}$ arrived: two different steps among $0..t-1$, ...", which needs no defined term.
- Also in section 6: "More quantities are fixed, one after the other" is wrong for the table (rows 3 and 4 are alternatives; the last two rows are different sets). Replacement: "Further quantities are fixed in addition to the four values. The last two rows fix other sets, which determine the four values."

8. Section 3, sampler test: "for twelve quantities ... for all 15 subsets ...: of 136 values of $z$, 9 are above 2".
- 12 x 15 = 180, so the reader stops at 136. The 44 missing ones are quantities fixed or determined by the subset; I recounted: 32 fixed values and 12 case indicators.
- The heading says "inside the scripts", but 9 and 7 come from the separate check_exactness.py. The production runs print their own count: 18 above 2 for normal inputs (hide/runner_subsets_normal.txt line 23; in all 15 rows the largest $|z|$ is on the age of $M_{t-1}$, 2.0 to 2.8) and 4 for uniform.
- The 15 values in one column share the sampled states, so this is one fluctuation of about 2.5 standard errors, and the 2,000,000-state test does not show it ($|z| \le 0.95$ in that column, check_exactness.txt lines 4-18). But the report should not leave it for the reader to find, because the age of $M_{t-1}$ is the hidden variable that matters most (section 6).
- Replacement: "... For twelve quantities (...) the mean of (fresh − own), divided by its standard error, is called $z$. It was computed for all 15 subsets on 2,000,000 states (`check_exactness.py`). 44 of the 180 combinations are fixed or determined by $q$, which leaves 136 values: 9 have $|z| > 2$ and none $|z| > 3$ for normal inputs (7 and none for uniform inputs; 6 and 0.4 are expected by chance). The 200,000 groups of the production run for normal inputs give 18 with $|z| > 2$, 15 of them for the age of $M_{t-1}$, one in each subset; these 15 share the sampled states and so are one fluctuation, which the larger test does not show."

9. Sentences I had to read twice, with rewrites.
a. Section 1, Test, first sentence and "that variance". Rewrite: "**Test.** Groups of states were built that share chosen values exactly, while everything else about the input is drawn anew from its exact conditional distribution. The variance of $\zeta_{\text{runner}}$ within a group, averaged over the groups, is what the chosen values leave open. The *variance left* is this average as a share of the variance of $\zeta_{\text{runner}}$ over all states (16.5). Below, $\zeta_{\text{runner}}$ is in units of $w_4 = 10.157$ (the input weight of neuron 4), the inputs are iid $\mathcal N(0,1)$ unless uniform inputs (iid on $(-1,1)$) are named, and the steps are $t = 2..9$."
b. Section 1, item 1, last sentence. Rewrite: "For one set of four values, the standard deviation of $\zeta_{\text{runner}}$ is typically 16% of its mean (median over the states with $S_{t-1} > 0$)." In section 4, "Relative spread", say why the restriction: "(for $S_{t-1} \le 0$ the mean can be close to 0)", if that is the reason.
c. Section 2, last line: "For uniform inputs these are 3.56 and 5.12" follows three numbers. Rewrite: "For uniform inputs the mean is 3.56 and the variance 5.12."
d. Section 3: "the docstrings of the two scripts". Rewrite: "the docstrings of `hide/runner_given_four.py` and `hide/runner_subsets.py`".
e. Section 3, step 1: the reader wonders where $x_t$ went. Add: "The current input contributes the same factor at every $t$."
f. Section 4, first line. Rewrite: "$V = 1.346 \pm 0.004$, which is 8.2% of 16.48. $\sqrt V = 1.16$ is the root-mean-square standard deviation of $\zeta_{\text{runner}}$ at fixed four values; over all states the standard deviation is 4.06."
g. Section 4, "Size of the inputs": "Of the 45.4% that $M_t$ leaves, the four values leave 18%" can be read as 18% of the total. Rewrite: "The best function of $M_t$ alone explains 54.6% of it (section 5). The 8.2% that the four values leave is 18% of the 45.4% that $M_t$ leaves."
h. Section 4, "Three examples": "the law of `report_v2.md` (section 8)" does not say whose section 8. Rewrite: "The last two columns are the fit of result 4 and the earlier law $1.9\,M_t + 5.5\,S_t^+$ (quoted in section 8 below)." The table has no takeaway; add: "The fit of result 4 is within 0.4 of the mean in all three. The earlier law is 1.4 and 2.4 too high in the two states where $S_t$ has just changed."
i. Section 5, standard-error sentence: rows 12 and 13 ($S_t$, $S_{t-1}$) are neither among "the first ten" nor "30% or more". Rewrite: "The standard errors of $V$ are 0.004 to 0.005, except 0.01 for the three rows with more than 30% left."
j. Section 5, row $M_{t-1}$, "what becomes free" ("a new maximum over the old maximum $S_t$"). Rewrite: "where $S_t > S_{t-1}$: which of the two is the current input. Either $x_t = S_t$ (new runner-up, $M_{t-1} = M_t$) or $x_t = M_t$ (new maximum, $M_{t-1} = S_t$); the two are equally likely".
k. Section 5, direct test: "variance 0.005" and then "0.179 × 0.0052". Write 0.0052 in both places.
l. Section 8, "Without it": "leaves 22% correct, and putting neuron 5 back restores 72%" (72% of what?). The source, mechanistic-report/hide/rev2_S/s4_runner_out.txt lines 4 and 6, gives 0.220 and 0.720 as fractions correct. Rewrite: "... leaves 22% correct; with neuron 5 put back it is 72%".
m. Section 8, $\Theta_5$ bullet: "coordinates not divided by $w_4$" breaks the convention of section 2 for one line. Rewrite in the report's units: "$\Theta_5 = 0.1285\,\zeta_{\text{runner}} - 0.2917\,\zeta_{\text{level}} + \dots$ (in units of $w_4$ as everywhere here; ...)". The factors are 0.01265 × 10.157 and 0.02872 × 10.157. The resulting $0.72\,S - 0.03\,M$ checks out with runner $\approx 1.9M + 5.5S$ and level $\approx 0.936M$: $0.707\,S - 0.029\,M$.
n. Section 1, item 4 writes $\zeta_{\text{runner}}/w_4$ although the Test paragraph says $\zeta_{\text{runner}}$ is already in units of $w_4$; the tables and section 8's update rule write $\zeta_{\text{runner}}$ alone. Pick one. Simplest: drop "$/w_4$" in item 4.

10. $V$(four values) appears as 1.35 (section 4), 1.348 (section 5 and the second table of section 7) and 1.346 (section 6 and the first table of section 7) with no explanation. Add to section 4: "(1.346 in `runner_given_four.py`, 1.348 in `runner_subsets.py`; two independent runs)".

11. Section 5, "Why $M_t$ is not needed", second bullet: correct, but the reader cannot connect it to the measured variance.
- The two quoted terms give a slope of $0.101 - 0.08 = 0.02$, hence a variance of $0.02^2 \times 0.29 = 0.0001$. The direct test gives 0.0052.
- My own quick check (scratch script, not in the project: C:\Users\linda\AppData\Local\Temp\claude\0c13cd028550ec56\23e260f3-210f-464f-9496-0871fee90061\scratchpad\slope_at_new_max.py; 400,000 normal sequences, $t = 2..9$; its last lines failed on a numpy error after the numbers below had printed):
  - a new maximum switches all four comparators off in 90% of cases;
  - there the exact local slope $\partial\zeta_{\text{runner}}/\partial x_t$ has mean 0.006 and rms 0.028;
  - in the other 10% its rms is 2.3.
- So the remaining variance sits almost entirely in the new maxima that leave a comparator on. This is one unverified run of mine; have it checked before using the numbers.
- Proposed addition after "... when all four comparators are off": "That is the case for 90% of new maxima (slope $0.006$ on average, rms $0.03$); the variance 0.0052 comes almost entirely from the other 10%."

12. Rendering.
- No unbalanced `$` (every line has an even count), no closing `$` followed by a digit, no `|` inside math in a table. The two tables inside list items are indented to the item's content column and should render.
- Section 8, the update rule: one display line of about 110 characters, which will overflow a side-by-side preview pane. It also contains prose, "(wave neurons clipped at zero)", where an equation exists. Replacement (confirm the last term against report_v2.md section 7; I took it from the project CLAUDE.md):
  $$\begin{aligned}\zeta_{\text{runner}}(t) ={}& 0.9735\,\zeta_{\text{runner}}(t-1) + 0.101\,x_t + \frac{h_{t-1}[4] + 1.72\,h_{t-1}[5] - 0.44\,h_{t-1}[9]}{w_4} \\ &+ \sum_{n \in \{1, 6, 7, 8\}} c_n\,[x_t - \theta_n(t)]_+ + \frac{1}{w_4}\sum_{n \in \text{wave}} \ell_{\text{runner}}[n]\,[-\tilde h_t[n]]_+ ,\end{aligned}$$
  with "$\tilde h_t$ the pre-activation" added to the line below.
- Section 5: "$V$(three values) $- V$(four values)" renders the minus as a sign with no space. Use $V(\text{three values}) - V(\text{four values})$.

13. Redundancy and digressions that could go.
- Section 8, "Its vectors": nothing else in the report uses these numbers. Drop it, or move it to section 2 under the definition of $\ell_{\text{runner}}$.
- Section 8, first paragraph: "This is what they contain." can go.
- Section 2: "(it is the $o$ of `modes/report.md`)" is a second name for the same set. Keep it only if she is expected to compare with that file.
- Section 1, item 7 (scale) is the only result with no place in the body. Either add two lines to section 4 next to "Size of the inputs" or accept it as a direct reply to her message. I could not check the quoted form $c\,(M_{t-1} - S_{t-1})/M_{t-1}$ against her message.
- Section 5, "Linear combinations": the sentence "In a state where nothing changes ... $1.67\,M^+ + 5.81\,S^+$" stops before the obvious comparison. Add: ", close to the earlier $1.9\,M + 5.5\,S^+$ (section 8)."
- A question the reader will ask and the report does not answer: why are the values of both steps needed? Section 8 has the material (the pulse terms $h_{t-1}[4]$, $h_{t-1}[5]$ in the update rule enter one step late). One bullet under "How the new results fit" would do, for example: "That $S_{t-1}$ and $M_{t-1}$ are needed beside $S_t$ fits the update rule: part of what an input adds arrives one step later, through the pulse neurons." This is my reading, not a tested statement; mark it as such or leave it out.

CHECKED AND FOUND CORRECT
- Section 1 against the body: 8.2% and 8.8%, $R^2$ bound 0.918, all four rises in points (0.0025, 0.1615, 0.2578, 0.3399 over 16.475), 12.1%, 13.2%, the fit and its $R^2$ 0.916, 1.7%, 0.5%, 0.07%, 2.6% and 17.7%.
- Section 2 case shares (mean of $1/(t+1)$ over $t = 2..9$ is 17.9%); 75% of states with $S_{t-1} > 0$; the four values do determine the case.
- Section 3: $P(t \mid q)$ is right ($x_t$ contributes a $t$-independent factor); the expected counts 6 and 0.4 for 136 values; 136 itself.
- Section 4: by-step case rows average to the row $V$(four values, $t$) at $t = 2$ and $t = 9$; the "variance left" rows; the mean over steps 1.24, which is 7.5%; the by-case percentages; the two formula columns of the examples table.
- Section 5: the subset table matches runner_subsets_normal.txt and runner_subsets_uniform.txt; "the two are equally likely" (row $M_{t-1}$); which cells of the case table must repeat the first row; the bound $0.179 \times 0.0052 = 0.0009$, which is 0.006%, and that it is a valid upper bound; "within 0.003" for the four listed sets; 0.912 for uniform.
- Section 6: 5.8 against 3.4 + 1.3 (from the unrounded $V$); $0.643 \times 0.38 + 0.357 \times 0.10 = 0.28$; in the two cases with a change the fixed quantities are the three largest inputs with their arrival steps.
- Section 7: the relative-spread quartiles 0.15 and 0.18 are in measure_exact-resampling.md line 76 and measure_natural-samples.md line 50. The by-case medians in section 4 (0.15, 0.16, 0.25) are the lead's 32-state estimates (runner_given_four.txt lines 30-32), which is fine for medians.
- Eigenvalue 0.9735 agrees with report_v2.md (table of modes); the project CLAUDE.md has 0.9736.
- "Neurons" is used throughout; "unit" appears only as a unit of measurement.