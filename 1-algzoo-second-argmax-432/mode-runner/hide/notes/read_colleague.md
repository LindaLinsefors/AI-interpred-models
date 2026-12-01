# read_colleague

## Summary

Paths are relative to c:\Users\linda\VS Code Workspace\AI interpred models; symbols: m[1] and m[0] are the colleague's coordinates of the modes with eigenvalues 0.9736 and 1.0098 (eigenvectors scaled to largest entry 1), R and L are his re-mixed "semantic" runner and level coordinates, ζ_runner is our coordinate (l_runner·W_hh[o,4] = 1), w_4 = 10.157, M ≥ S ≥ T are the three largest inputs before the current step, VE is variance explained. Names: "runner-up level" (short paper, explainer), "runner mixture" for m[1] (working notes), "runner ... a second, slowly leaking level" for R (exact_rewrite.py), "level: real eigenvalue 0.9736" (program-route paper), "value registers (M and S scale)" and "slow memory" (third parties Snider and Panahi); the decomposition-route paper only lists the eigenvalue 0.97, and ARC's material (sources_arc.md: ARC never describes modes), original-papers/README.md, code/README.md, analysis.py (one example trace only) and the check scripts for the two papers (eigenvalues only) say nothing about what the mode holds. What it holds rests on three fits by the original authors that nobody re-ran: m[1] ≈ 3.81·M + 8.52·S + 0.82·x_t (VE 0.915, one global fit, 4,000 sequences), R = m[1]/8.52 − 0.447·L ≈ S⁺ + 0.10·x_t (VE 0.80), and R² = 0.986 when a separate linear function of M, S, T is fitted for every pair of ages of maximum and runner-up. By my hand conversion the first fit reads ζ_runner ≈ w_4·(2.3·M + 5.1·S + 0.5·x_t), against w_4·(1.9·M + 5.5·S⁺) in our report: the same sum 7.4 but a different split, and the colleague's M and S are explicitly those of x_0..x_(t−1). Tension 1: "the runner level is S" holds only for R, which is not an eigen-coordinate (the eigen-coordinate is a mixture with M:S ≈ 0.45:1), and the short paper's "about 0.974 S − 0.016 M" is the one-step free flow of R, not a stored value (corrected in digest_explainer.md §5.3). Tension 2: the fits say the coordinate lags one step, yet in the one worked example R jumps in the same step when a new runner-up arrives below the maximum (0.36 → 0.84 for S 0.3 → 0.9), dips after a new maximum and loses 4–6% per quiet step; with VE 0.80–0.92 globally against 0.986 per age cell this hints that the ages or T carry much of the remainder, and our digest notes that the 0.986 comes without coefficients and does not show that the mode holds S. Writes exist only as uninterpreted table entries: per unit of activation neurons 4, 5, 9 add 0.164, 0.285, −0.074 to m[1] (1, about 1.73, about −0.45 for ζ_runner), and in the linear picture a new maximum's trace has a 0.973-mode component of norm 10.4 per unit of excess against 40 in the level mode, while a record has 10.8 against 5.9. Reads: neuron 4's threshold "~ .85 level + .18 runner + .99 previous record", neuron 5's pulse +1.24·echo − 1.03·R (the idealised 12·[x_(t−1) − S]₊), the newest position's logit "+45.9 echo − 41.5 runner − 50.7 record (level only +.93)", which in the eigen gauge is a cancellation of about +19 from the level against −41.5 from the runner coordinate; the right eigenvector is positive on neurons 1, 2, 3, 6, 7, 8, 13 and negative on 0, 10, 11, 12, 14, 15 (independently recomputed), and the left eigenvector sits on the comparators (51%) and neuron 2 (43%). Interventions never isolate the mode: both level eigenvalues set to 1 together keep 88.8% of answers and 58.8% of mistakes without refit (98.5% and 86.1% with everything else refitted), comparators reading only the two levels and the main clock keep 36%, and in one constructed pair the runner mode supplies −0.03 of a 5.46-logit difference caused by a displaced runner-up; no removal, scaling or transplant of the 0.9736 mode alone exists in these files. Open in these sources: the read and write couplings ("We have no interpretation for most of them"), whether the two level modes are the offset that keeps the wave neurons on, and why neuron 5 switches at 0.7–0.78 of the runner-up, which no source here derives or ties to this mode; a small discrepancy is the eigenvalue itself, 0.9736 (rounded to the 1/2048 grid) against 0.9735 from the weights.

## Statements

### 1. reverse-engineered-networks/1-algzoo-second-argmax-432/paper.typ; reverse-engineered-networks/1-algzoo-second-argmax-432/explainer.html (paper.typ: table “Modes and gains of the two accounts” (line 127) and its caption (line 134); explainer.html: section “Evidence”, modes table (line 185))

Row “runner-up level”: in the full account it is the “mode with factor 0.9736; in level coordinates about 0.974 S − 0.016 M”; in the idealised account it is “held exactly”. Caption: “The runner-up's level-coordinate form is a regression from the original notes, not a coefficient of full_account.py.”

- **numbers:** factor 0.9736; 0.974·S − 0.016·M (S = runner-up so far, M = maximum so far)
- **basis:** The factor is the eigenvalue of W_hh restricted to the 13 non-pulse neurons (POLES[1] = 1994/2048 in full_account.py). The level-coordinate form is copied from accounts_working_notes.md (regression on 4,000 N(0,1) sequences); the short paper did not measure it.
- **status:** corrected later, by 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_explainer.md §5.3 item 3: the expression is the one-step free flow R → 0.974·R − 0.016·L of the colleague's re-mixed coordinates (R ≈ S, L ≈ M); “It is not the value that the coordinate stores.”

### 2. reverse-engineered-networks/1-algzoo-second-argmax-432/paper.typ; reverse-engineered-networks/1-algzoo-second-argmax-432/explainer.html; reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py (paper.typ abstract (line 22), §3 “Memory” (line 55), Fig. 1; explainer.html “Short answer” (line 44), “The algorithm, step by step” (line 128), diagram box “two levels”; exact_rewrite.py docstring lines 5–6)

“Memory holds approximately two levels: M, the largest value so far, and S, the runner-up (second-largest so far)”; they “are not stored in dedicated units: they are a fixed linear re-coding of the 13 non-pulse units, comparators included”. exact_rewrite.py: the network keeps “the runner-up, as a second, slowly leaking level”. The runner-up's age is assigned to other modes (two harmonics and the short-lived clock), not to this one.

- **numbers:** none
- **basis:** Stated without measurement in the short paper and the explainer (their own samples measure only the clock, the near ties and the readout votes). It rests on the fits in exact_rewrite.py and accounts_working_notes.md.
- **status:** lead only (claim of the original authors' agents, repeated by the colleague; not checked by us)

### 3. reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py (docstring “THE NAMED QUANTITIES” (lines 20–24); flow (line 105); constants (lines 142–143))

For the carry after step t, with M⁺ and S⁺ “the positive parts of the max and runner-up of x_0..x_{t-1}”: “runner ~ 1.00 S+ + 0.10 x_t (VE .80). Pole .9735, minus a .0159 * level leak” and “level ~ 1.00 M+ - 0.06 S+ (VE .994)”. Free flow in the code: runner ← 0.97349·runner − 0.0159·level, level ← 1.0099·level.

- **numbers:** VE (variance explained) 0.80 for runner, 0.994 for level; RUNNER_POLE 0.97349, RUNNER_LEAK −0.0159, LEVEL_POLE 1.0099
- **basis:** “fits on 4,000 training rows” (N(0,1) inputs, the original authors' own sample; the kind of fit is not stated). This “runner” is not the eigen-coordinate of the 0.9735 mode: because of the leak term the eigen-coordinate is proportional to runner + 0.44·level (my algebra: 0.0159/(1.0099 − 0.97349) = 0.437; the working notes give 0.447).
- **status:** lead only (original authors' agents; code/README.md says the docstring's statistics “come from the authors' own samples”; neither the colleague's verify.py nor our digests re-fitted them). The constants are an exact re-coding of the weights (verify.py: 99.98% agreement with the network).

### 4. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md (“Account 2”, subsection “Which weights carry the ideal quantities?”, table row 2 (line 197) and line 208)

Row “runner mixture”: coordinate m[1] of the full program, “second real pole”, value 0.9736328125; ideal counterpart “perfectly held runner-up, pole 1”. “These level coordinates have arbitrary linear scales, not numerical values equal to the order statistics.”

- **numbers:** 0.9736328125 = 1994/2048 (eigenvalue rounded to the 1/2048 grid; from the weights it is 0.9735)
- **basis:** Eigen-decomposition of the recurrent submatrix of the 13 non-pulse neurons; each real eigenvector is scaled to largest absolute entry 1, and m = B⁻¹·(activations of the 13 neurons) with B the eigenvector matrix.
- **status:** independently verified for the eigenvalue (0.9735 in check_program_paper_output.txt, check_decomposition_paper_weights_output.txt and thirdparty_check_claims_output.txt, all in 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/)

### 5. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md (same subsection, lines 208–217)

“m_0 ≃ 19.7955M − 1.22693S − 0.06739x (VE = 0.99533)” and “m_1 ≃ 3.81090M + 8.52406S + 0.81503x (VE = 0.91548)”, where “m is measured after the current step and M,S immediately before it: the fresh record is still partly in the current pulse”. “Thus L = m0/19.8 is approximately M − .062S; R = m1/8.52 − .447L is approximately S + .1x. In these semantic coordinates the free runner flow is approximately .97363 R − .01615 L, versus the ideal R.” “This recovers the earlier write-up's runner leak rather than assigning a literal maximum or runner-up to a raw eigenvector coordinate.”

- **numbers:** m_1: 3.81090 (M), 8.52406 (S), 0.81503 (x), VE 0.91548; m_0: 19.7955, −1.22693, −0.06739, VE 0.99533; flow 0.97363·R − 0.01615·L. My conversion to the normalisation of modes.py (ζ = m divided by the kick of neuron 4, which is 42/256 for m[1] and 517/256 for m[0] in PULSE_DRIVE of full_account.py; hand arithmetic, about ±1%): ζ_runner ≈ w_4·(2.3·M + 5.1·S + 0.5·x_t) and ζ_level ≈ w_4·(0.965·M − 0.06·S), with w_4 = 10.157. Two checks of the conversion: the second expression equals the 0.936·w_4·M of our report at S = M/2, and the converted level eigenvector has length 4.39 against the 4.40 quoted in CLAUDE.md.
- **basis:** “A descriptive regression on 4,000 rows [0,4000), all 40,000 steps”: one global linear fit over all steps, N(0,1) inputs, coordinates of the rounded full account. M and S are presumably the positive running maximum and runner-up of x_0..x_(t−1) as defined for Account 1 (“initially zero”); the regression paragraph does not restate this.
- **status:** lead only (original authors' agents; code/README.md: “We did not re-run those experiments”; our digests did not re-fit it)

### 6. reverse-engineered-networks/1-algzoo-second-argmax-432/original-papers/agent-program-route_second-argmax-paper-v3.pdf; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_program_paper.md (paper Sec. 4.3 (p. 7), Sec. 5 Table 2 with caption (p. 9), p. 10 first paragraph; digest §2.4 claim S1, §4 Table 2, §8.1, §8.3 items 1 and 9)

Table 2 pairs the idealised quantity “runner-up S” with “level: real eigenvalue 0.9736” and gives “R² by M, S, T” = 0.986. “We name the modes by what they carry, and the last column of Table 2 checks the names. The two levels, the main clock and the reset transient are 98–99.9% explained by the top three earlier values within each age cell.”

- **numbers:** R² 0.986 for the 0.9736 mode, 0.999 for the 1.0098 mode, 0.989 for the main clock; “756,592 steps from step 3 on, of 131,072 held-out inputs”
- **basis:** “share of the variance of each mode's coordinate explained, within each pair of ages of the maximum and runner-up, by a linear function of the top three earlier values M, S, T”: a separate linear fit in every age cell, N(0,1) inputs; no coefficients are reported.
- **status:** lead only (original authors; digest §8.1: nothing about the full account was re-checked). Qualified by digest §8.3 item 1: the R² shows that each level is a linear function of the top three within age cells, “they do not show that one is M and the other S. No coefficients are given”; item 9: the step count matches steps ≥ 3 with at least two positive earlier inputs (756,736 expected), so other states were probably left out.

### 7. reverse-engineered-networks/1-algzoo-second-argmax-432/code/analysis.py; reverse-engineered-networks/1-algzoo-second-argmax-432/code/analysis.json; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/check_explainer_example_output.txt (analysis.py lines 33–37 (writes example.level and example.runner); analysis.json lines 249–272; check output, last table (lines 30–40))

For the worked example x = (0.3, 1.4, −0.5, 0.2, 0.9, −1.0, 1.8, 0.1, −0.3, 0.4) the exact rewrite's runner after steps 0–9 is −0.003, 0.177, −0.014, 0.358, 0.844, 0.790, 1.094, 0.901, 1.205, 1.153 and its level is 0.001, 0.317, 1.441, 1.324, 1.320, 1.341, 1.258, 1.850, 1.742, 1.757. No source comments on these values, and analysis.py computes no statistic of the runner.

- **numbers:** Running runner-up S_t (x_t included, floor 0): 0, 0.3, 0.3, 0.3, 0.9, 0.9, 1.4, 1.4, 1.4, 1.4; running maximum M_t: 0.3, then 1.4 for steps 1–5, 1.8 for steps 6–9. My reading with the file's constants: the runner jumps in the same step when a new runner-up arrives below the maximum (0.358 → 0.844 at step 4, of which +0.52 is same-step write-back by clipped neurons); after the new maximum at step 6 it reads 1.094, 0.901, 1.205, 1.153 against S = 1.4 (kick −0.15 from the neuron-4 pulse, then +0.52 from the neuron-5 pulse); on quiet steps it loses 4–6% (0.844 → 0.790, 1.205 → 1.153). The level takes its new value one step after each new maximum.
- **basis:** One sequence; coordinates of exact_rewrite.py (the re-mixed runner, not the eigen-coordinate).
- **status:** independently verified for the values (our check script reproduces analysis.json and the network's hidden state within 0.0033). The reading of the trace is mine and rests on this single example.

### 8. reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py; reverse-engineered-networks/1-algzoo-second-argmax-432/code/full_account.py; reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md (exact_rewrite.py comment lines 125–127 and PULSE_DRIVE rows “runner”, “level” (lines 195–196); full_account.py PULSE_DRIVE rows 1 and 0 (line 21); working notes line 192)

How the coordinate is written: “Only the input drive and the clipping of units at zero move memory off its free flow”, plus the kicks of the previous step's pulses. Table entries, given without comment: runner gets −0.26098·record + 0.42939·contender − 0.0041·coincidence and level gets +1.0368, −0.0886, −0.0193, where record = neuron 4 / 10.157, contender = neuron 5 / 12, coincidence = neuron 9 / 1.5.

- **numbers:** full_account.py, per unit of activation of neurons 4, 5, 9: m[1] gets 42/256 = 0.164, 73/256 = 0.285, −19/256 = −0.074; m[0] gets 2.020, −0.145, −0.254. My conversion to the modes.py normalisation: per unit of neurons 4, 5, 9 the coordinate ζ_runner gets 1 (by definition), about 1.73, about −0.45.
- **basis:** Exact change of basis of the weight columns W_hh[o, {4, 5, 9}] (o = the 13 non-pulse neurons); 5 significant digits in exact_rewrite.py, grid 1/256 in full_account.py; no sampling.
- **status:** independently verified as constants (verify.py: exact rewrite 99.98%, full account 99.64% agreement with the network; the kicks are also consistent with our eigen-split in check_decomposition_paper_weights_output.txt, by my arithmetic). No interpretation: paper.typ §4.3 says of these couplings “We have no interpretation for most of them.”

### 9. reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py (docstring lines 33–34 and 43–48; comment lines 119–121; PULSE_READ row “record” (line 172); PULSE_FEEDBACK (line 177); SYNTHESIS columns “runner” and “level” (lines 152–166))

What reads it, thresholds: “record = unit 4 / 10.157 = max(x - theta, 0), theta ~ .85 level + .18 runner + .99 previous record (+ clock ripple), i.e. the running max”. For neuron 7: “theta7 ~ the running max (sagging toward the runner-up as the clock turns)”.

- **numbers:** PULSE_READ record row: level −0.84763, runner −0.18372, clock −0.0567 and −0.1498; previous record −0.98561. My division of the SYNTHESIS columns by the comparator gains: the thresholds of neurons 1, 6, 7, 8 read the flowed runner with 0.27, 0.21, 0.20, 0.18 and the flowed level with 0.72, 0.81, 0.84, 0.79.
- **basis:** Exact re-coding of rows of W_hh in the exact rewrite's coordinates (its runner is the re-mixed coordinate ≈ S⁺ + 0.10·x_t, not the eigen-coordinate); no sampling.
- **status:** independently verified as constants (verify.py 99.98% agreement); the reading “i.e. the running max” is lead only (original authors)

### 10. reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py; .../code/full_account.py; .../code/accounts_working_notes.md; .../code/idealised_account.py; .../original-papers/decomposition-route_second-argmax-paper.pdf; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_explainer.md, digest_program_paper.md, sources_thirdparty.md (exact_rewrite.py PULSE_READ row “contender” (line 173), PULSE_FEEDBACK (line 178), docstring lines 35–36; full_account.py PULSE_READ (line 22); working notes lines 44 and 219; idealised_account.py lines 41–43; decomposition paper pp. 4–5 and 15; digest_explainer §5.3 item 2; digest_program_paper §8.2 item 1; sources_thirdparty §3.3 (open questions))

What reads it, neuron 5: in the exact rewrite the contender pulse (neuron 5 / 12) is max(1.2393·echo − 1.0319·runner − 0.0326·level + 1.0047·record − 0.421·contender + small terms, 0), read from the previous step; echo is the mode that holds the current input (“~ x_t for ordinary inputs (VE .88)”). The idealised account replaces this by h_5 = 12·[x_(t−1) − S]₊ with S the runner-up before x_(t−1) arrived; working notes: “The full contender and coincidence read all memory modes through C; neither is literally the ideal 12e or 1.5Mr.”

- **numbers:** full_account.py, per unit of m[1] and of m[0]: neuron 5 reads −1.416 and +0.253 (echo −1.407), neuron 4 reads −0.214 and −0.394, neuron 9 reads −2.102 and −3.018. My arithmetic: −1.416·m[1] + 0.253·m[0] = −12.1·R − 0.4·L, so neuron 5 reads the re-mixed runner R with the idealised gain 12 and hardly reads L. Decomposition paper: neuron 5 ≈ 18.0·x_t − 12.8·(runner-up so far) for an input that passes no threshold; of the mean coefficient −11.7 on the runner-up so far, −1.5 comes through neuron 7, −3.7 through neuron 8 and −6.6 through the other neurons; measured switch point at 0.72–0.77 of the runner-up so far.
- **basis:** Constants: exact change of basis of row 5 of W_hh. Decomposition paper: near ties in the order maximum, runner-up, third, 2²¹ N(0,1) sequences, coefficients of neuron 5 on each input's trace.
- **status:** open question: no source in this group says that neuron 5's threshold is read from the 0.9736 mode, and none derives the 0.7–0.78 from the weights (decomposition paper p. 5: “we have not split them by neuron”; digest_program_paper §8.2: the subtracted terms “are not derived anywhere in the paper”; third party DraggonZ lists “Why does the keep gate cut at about 0.75 of the second-largest rather than nearer 1?” as open). The constants are verified re-codings.

### 11. reverse-engineered-networks/1-algzoo-second-argmax-432/code/exact_rewrite.py; reverse-engineered-networks/1-algzoo-second-argmax-432/paper.typ; reverse-engineered-networks/1-algzoo-second-argmax-432/explainer.html (exact_rewrite.py docstring “HOW THE READOUT ANSWERS” (lines 58–60); paper.typ §3.2 (line 73); explainer.html “Walk through one input” (line 156))

What reads it, logits: “class 9 (the newest input) ~ +45.9 echo - 41.5 runner - 50.7 record (level only +.93, clock -6.1 cos + 1.6 sin): x_9's logit grows with x_9 against the runner-up level and is knocked down if x_9 is a new record.” Short paper: the rewrite “reads position 9 through a separate route: the current input, the runner-up level and the record pulse”.

- **numbers:** +45.9 (echo), −41.5 (runner), −50.7 (record pulse = neuron 4 / 10.157), +0.93 (level). My algebra for the eigen gauge: the same readout row reads the 0.9735 eigen-coordinate with −41.5 and the level eigen-coordinate with 0.93 + 0.437·41.5 ≈ +19 per unit of the exact rewrite's coordinates (about −8.0 per unit of ζ_runner/w_4), so the “level only +.93” hides a large cancellation between the level piece and the runner piece on the newest position's logit, which is the cancellation our e49 reports.
- **basis:** Readout row W_out[9] applied to the exact rewrite's SYNTHESIS columns (weights, no sampling); coordinates are the re-mixed ones.
- **status:** lead only for the interpretation (original authors); −50.7 = w_4·W_out[9,4] is independently verified in both digests; the −41.5 was not recomputed by us

### 12. reverse-engineered-networks/1-algzoo-second-argmax-432/code/full_account.py; .../code/exact_rewrite.py; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/thirdparty_check_modes13_output.txt; .../check_explainer_example_output.txt; .../digest_explainer.md (full_account.py SYNTHESIS column 1 (lines 8–20); exact_rewrite.py SYNTHESIS column “runner” (lines 152–166); thirdparty_check_modes13_output.txt line 12; check_explainer_example_output.txt line 27; digest_explainer §5.4(b))

Right eigenvector of the mode (how the 13 non-pulse neurons read the coordinate), scaled to largest entry 1, for neurons 0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15: −1.000, +0.326, +0.550, +0.211, +0.267, +0.308, +0.259, −0.687, −0.775, −0.902, +0.205, −0.702, −0.191. digest_explainer: “The runner column adds a second offset, positive for units 1, 2, 3, 6, 7, 8, 13 and negative for units 0, 10, 11, 12, 14, 15.”

- **numbers:** exact_rewrite.py's runner column is 8.74 times that vector (−8.74, 2.85, 4.80, 1.84, 2.33, 2.69, 2.26, −6.00, −6.78, −7.89, 1.79, −6.14, −1.68). For comparison the level eigenvector has one sign on all 13 neurons (0.12 to 1.00).
- **basis:** Eigenvector of W_hh restricted to the 13 non-pulse neurons; weights only.
- **status:** independently verified (our recomputation from the weights in thirdparty_check_modes13.py matches full_account.py to two decimals; the overall sign is arbitrary)

### 13. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/sources_thirdparty.md; .../thirdparty_check_modes13.py; .../thirdparty_check_modes13_output.txt (sources_thirdparty.md §6, table after “One further own check”; output line 3)

For the 0.9735 mode the squared weight of the right eigenvector on (comparators 1, 6, 7, 8 / neuron 2 / memory neurons 0, 3, 10–15) is 0.08 / 0.07 / 0.85, and that of the left eigenvector is 0.51 / 0.43 / 0.07. “The shares depend on the per-neuron scale gauge, so read them qualitatively”.

- **numbers:** “Readout visibility” ‖W_c·r‖/(‖W_c‖₂·‖r‖), with W_c the row-centred readout and r the right eigenvector: 0.129 for this mode, 0.027 for the level mode, 0.033 for the main clock, 0.347 for the short-lived clock.
- **basis:** Eigen-decomposition of the 13-neuron matrix from the weights; no sampling. The entries of the left eigenvector l_runner are not listed anywhere in this group of files.
- **status:** lead only (the digest agent's own script; no second check)

### 14. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md; .../paper.typ; .../explainer.html; .../code/figures.py; .../original-papers/agent-program-route_second-argmax-paper-v3.pdf; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_program_paper.md; .../digest_explainer.md (working notes, table “Named corrections” (line 269) and line 288; paper.typ §5 (line 147) and Fig. 5; explainer line 200; figures.py line 89; program paper p. 10 and Fig. 7 (p. 11); digest_program_paper claim M5 and Fig. 7 table; digest_explainer E5 table)

“level calibration | both level poles → 1”: the eigenvalues 1.0098 and 0.9736 of the frozen full account are both set to 1, all other constants fixed, no refit. Short paper: “Idealising the levels or the clock's decay is costly without refitting.”

- **numbers:** agreement with the network 88.79%, task accuracy 87.39%, the network's errors kept 58.8% (unchanged full account: 99.65%, 95.23%, 96.7%)
- **basis:** 19,776 development sequences (rows [180224, 200000), N(0,1)), 931 network errors; intervention on the rounded modal rewrite, not on the network itself.
- **status:** lead only (original authors' agents; code/README.md: “We did not re-run those experiments”; digest_program_paper §8.1: not checked). The two level eigenvalues were only changed together; no row removes or changes the 0.9736 mode alone.

### 15. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md; .../original-papers/agent-program-route_second-argmax-paper-v3.pdf; .../paper.typ; .../explainer.html (working notes lines 294 and 296; program paper Table 4 (p. 14), row “full account, levels 1, refit (float)”; paper.typ line 147; explainer line 200)

“both level poles were fixed at exactly 1 and all remaining dense constants refitted”; “Thus the level detuning can be compensated by dense recalibration.”

- **numbers:** 98.473% agreement, 86.144% errors reproduced, 97.492% minimum single-neuron agreement on the 19,776 development sequences. With the levels at 1, the main clock radius at 1, all three angles ideal and the echo eigenvalue 0, same refit: 96.486%, 72.932%, 94.782%.
- **basis:** Float refits trained on rows [0, 100000), seed 0, 1,500 Adam steps, batch 4,096, learning rate 0.0001, state-error and output-KL losses.
- **status:** lead only (original authors' agents; not re-run)

### 16. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md; .../paper.typ; .../explainer.html; .../original-papers/agent-program-route_second-argmax-paper-v3.pdf (working notes, table “Named corrections” (line 280) and line 288; paper.typ line 149; explainer line 202; program paper p. 10 and Fig. 7)

“threshold-history calibration | comparators read only the two level modes and main clock”: the comparators' rows of the eigenvector matrix are masked for reading only, the write-back is kept. So the level, runner and main-clock reads together do not reproduce the comparators.

- **numbers:** 36.01% agreement, 36.18% task accuracy, 22.8% errors kept
- **basis:** Same 19,776 development sequences, no refit.
- **status:** lead only (original authors' agents; not re-run)

### 17. reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md; .../original-papers/agent-program-route_second-argmax-paper-v3.pdf; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_program_paper.md (working notes line 292; program paper pp. 11–12 (“almost nothing from the levels”); digest claim E7 and §9 (row “constructed pair”))

For the pair (1.2, 0.1, 0, 1.23, 1.26, 0, 0, 0, 0, 0) and the same with x_1 = 1.1 (same final top three; x_1 = 1.1 was runner-up for two steps and ends fourth), “an exact-modal decomposition of the final 5.46 difference between the two class-3 minus class-0 margins” gives “level −0.007, and runner mode −0.03”. “This is a descriptive decomposition in the stated gauge, not a mode ablation.”

- **numbers:** runner mode −0.03 and level −0.007 of 5.46 logits; short-lived clock +6.46, second harmonic +0.90, third harmonic +0.64, main clock −1.11, alternating mode −1.28, transient −0.11, pulses 0
- **basis:** One constructed pair of sequences, coordinates of the full account at t = 9, readout difference W_out[3] − W_out[0]. It indicates that the runner mode's piece keeps no trace of the displaced runner-up along that readout direction.
- **status:** lead only for the modal split (our digest reproduced only the two answers, 3 and 0, and the total 5.46)

### 18. reverse-engineered-networks/1-algzoo-second-argmax-432/original-papers/decomposition-route_second-argmax-paper.pdf; 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_decomposition_paper.md; .../check_decomposition_paper_weights_output.txt (paper Appendix A “The tape” (p. 16) and p. 5; digest §5.5 claim T8; check output lines 21–23 and 45–53)

“The eigenvalues of A with modulus above 0.5 are 1.01 and 0.97 (real), 0.95 at ±43°, 0.94 at ±83°, −0.93 (real), 0.84 at ±125° and 0.74 at ±43°.” The paper gives the 0.97 mode no name and no role: its split of a record's own effect names only the pairs at 83°, 125° and 43° (modulus 0.74) and the −0.93 mode.

- **numbers:** Our recomputation of that split: the 0.97 mode supplies 1.67, 3.47, 3.71, 3.45, 1.55, 2.21, 1.73 logits per unit of a recorded input at ages 1–7, out of an own effect of 62–76.
- **basis:** Eigen-split of A^(a−1)·r along the eigenvectors of the resting map A, r = record of an input that passed no threshold (18.0 on neuron 5 per unit of input); weights only, resting gate pattern assumed.
- **status:** independently verified for the eigenvalue (digest mark ✓W: 0.973); the 0.97 column of the split is the digest agent's own computation (lead only)

### 19. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_decomposition_paper.md; .../check_decomposition_paper_weights_output.txt (digest §9.4 item 1 (marked as not in the paper); check output lines 64–74)

“Splitting w_4 A^(a−1) D W_hh e_4 along A's eigenvectors, the norms of the components go from age 2 to age 8 as follows: 40.45 to 42.91 for the real mode 1.010, 10.09 to 8.59 for the real mode 0.973, and 27.97 to 19.53 for the 0.951∠42.75° pair”; “the centre is the part in the 1.010 and 0.973 modes.” The digest adds “An inference I have not tested”: successive new maxima add increments, so the non-rotating parts add up to roughly the running maximum.

- **numbers:** 0.973 mode: 10.37, 10.09, 9.82, 9.56, 9.31, 9.06, 8.82, 8.59 at ages 1–8, per unit of a new maximum's excess over the threshold of neuron 4. A record at age 2 has components 10.76 in the 0.97 mode and 5.93 in the 1.01 mode (26.03 at 83°, 26.86 in the short-lived clock). My conversion: at age 2 a new maximum has put about 3.0·w_4 per unit of excess into ζ_runner, 1.0 directly from neuron 4 and 2.0 through the neuron-5 pulse that follows.
- **basis:** Linear picture from the weights with assumed gate patterns (only neuron 4 off one step after the new maximum, then the resting map); norms of non-orthogonal eigen-components in neuron space; no sampling.
- **status:** lead only (side-check of the digest agent; the inference is marked untested by its author)

### 20. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/digest_program_paper.md; reverse-engineered-networks/1-algzoo-second-argmax-432/code/idealised_account.py (digest §8.5; idealised_account.py EMIT (lines 19–29), second column)

“The centre is carried by two real eigenmodes of the resting map with eigenvalues near 1 (1.0098 and 0.9736), which play the part of the missing bias”; the centre “drifts (+1% and −2.6% per step)”. “The paper does not test whether the level components are what keeps the tape neurons on, nor which stored value sets the centre for which neuron.”

- **numbers:** In the idealised program the runner-up moves the wave neurons 0, 2, 3, 10, 11, 12, 13, 14, 15 by S times (−5.5, 7.5, 1.5, −5.5, −6.0, −4.0, 1.5, −1.5, −1.5). My comparison: these signs agree with the network's runner eigenvector on all nine neurons.
- **basis:** The digest author's reading of the constants of the two accounts; no measurement.
- **status:** open question

### 21. reverse-engineered-networks/1-algzoo-second-argmax-432/code/idealised_account.py; .../code/accounts_working_notes.md; .../paper.typ (idealised_account.py lines 37–49; working notes “Account 1” (lines 17–46) and “What it gets wrong” (line 140); paper.typ §3.1 (lines 61–65) and Table 1)

Idealised counterpart of the mode: S' = max(S, min(M, x)) held exactly, both levels starting at 0; S enters the comparator thresholds θ_j = S + (M − S)·α_j, the pulse h_5 = 12·[x_(t−1) − S]₊ and the nine wave neurons. The working notes list among what this gets wrong that it “uses exact nonleaking levels” and “floors both order statistics at zero”.

- **numbers:** Idealised account: 96.46% task accuracy, 93.18% agreement with the network, 5.2% of its mistakes reproduced; one idealised comparator in place of the real one keeps 33–49% of the network's answers.
- **basis:** Program fitted to the task loss through the network's readout plus 0.02 times the mean squared hidden-state error; measured by the colleague's verify.py on 131,072 N(0,1) sequences.
- **status:** independently verified for the scores (digest_program_paper §9 reproduces 96.57%, 93.24%, 5.2%); it describes the idealised program, not what the network's mode holds

### 22. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/sources_thirdparty.md (§3.4 (Josh Snider, REPORT.md §2.3), table of eigenvalues of “the usually-active neurons (13 of 16)”)

Third party: the real eigenvalues “1.01, 0.97” are labelled “value registers (M and S scale)”. His rotations and mean-ablations of modes cover only the clocks and harmonics, not the real modes.

- **numbers:** 1.01, 0.97
- **basis:** Third party's eigen-decomposition; the label is given without a reported measurement (as far as our summary of his report shows).
- **status:** unknown (third-party claim; the eigenvalues are own-checked in §6 of the same file, the role is not)

### 23. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/sources_thirdparty.md (§3.7 (Ali Panahi, m16/FINDINGS.md))

Third party: “With the gates that stay on after a record (13 of 16 neurons), the recurrence's eigenvalues form an approximate harmonic series”, with “integrator 1.010 (n2 (running max), plus a share of every clock)” and “slow memory 0.973 (n0, n10–n12, n14)”. His caveat: “this gate set is only the most common one, covering 16% of states at steps 6-10... only 2 of 5 independently trained seeds show a similar series.”

- **numbers:** 0.973; 16% of states
- **basis:** Third party's eigen-decomposition and labels; no measurement of what the 0.973 coordinate holds.
- **status:** unknown (third-party claim; the eigenvalue and the listed neurons agree with our own eigenvector check, where neurons 0, 12, 11, 14, 10 have the largest entries)

### 24. reverse-engineered-networks/1-algzoo-second-argmax-432/paper.typ; reverse-engineered-networks/1-algzoo-second-argmax-432/code/accounts_working_notes.md (paper.typ §4.3 (line 137) and §7; working notes “What remains unexplained” (line 302))

“256 of its 285 coefficients are dense couplings: how the units and pulses read the modes, and how the pulses write into them. We have no interpretation for most of them.” Working notes: the correction groups are “not an assertion that all their entries have a unique semantic role; modal gauges mix meanings”.

- **numbers:** 256 of 285 coefficients
- **basis:** stated without measurement
- **status:** open question (this covers every read and write coefficient of the 0.9736 mode listed above)
