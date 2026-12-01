# Review of tape_v2.md: reader

## Summary

The answer to her question is on the first screen (section 1, six points), the structure of the text is right, the numbers I compared with the outputs and notes match, and Markdown/LaTeX hygiene is clean. But section 1 breaks her first requirement (its words are defined later or not at all, and its closing sentence "Every term used above is defined in section 2" is false for about ten of them), and five of its sentences say more than sections 3 to 8 support: the rest "does not hold" the runner-up's age (0.61–0.65 against chance 0.13), the tape "holds" the contenders' ages and comparisons (section 8 point 3 says this is not shown), multiplication by the eigenvalues is "what one quiet step does" (undefined, and a median with a 42% tail), the offset is "set by where the maximum and the runner-up sit", and the tape "is a lookup table" that includes displaced runners-up (equation 8 has none and explains 80%). Before it goes to her I would also fix the three means or medians that read as rules (the 145°–168° phase, Θ ≈ 0.74 S in equation 7, f = 0.24 in equation 4), give equations (6) and (7) real content (define the offset and Δ, say which part is the network's own update), state the population of the 80% in 6.4 (it exceeds the 75% ceiling of the section 3 table as written), and explain the rows of the two tables exactly (rows 1–3 of section 3; the two kinds of ranges in section 4).

## Issues (44)

### [major] Every term used above is defined in section 2.

- quote: Every term used above is defined in section 2.
- problem: Section 1 is read before section 2, so every project word in it is used before its definition (tape, old input, runner-up, rest of the state, mode, tape coordinate, age). And the sentence is false: these are not defined in section 2 either: "quiet step" (only "quiet state" is), "tape entry" / "old tape entry", "logits", "full score", "offset", "displaced runners-up" (first defined in section 3, after the table that uses it), "lookup table" and "main part" (only in 6.4), "graded record", "turns as it ages", "your original idea" (never stated), and "$x - S$" (no indices).
- fix: Put a short glossary directly under the title, before "The answer": "Words used. $M_t \\ge S_t \\ge T_t$: the three largest of $x_0..x_t$ (maximum, runner-up, third). Age of $x_p$ at step $t$: $t - p$; old: age $\\ge 2$. Quiet state: $a_M \\ge 2$, $a_S \\ge 2$, $S_t > 0$. Tape: the part of the state $h_t$ that lies in four eigenmodes of the resting map (alt, short, h2, h3), with coordinates $c \\in \\mathbb R^7$. Rest: $h_t$ minus its tape part. Scores: $s_t = U h_t$; entry $9 - a$ belongs to the input of age $a$. Contender: $x_p > 0.75\\max(S_{p-1}, 0)$." Then write section 1 with these words only ("score units" for logits, "$s^{\\text{tape}}_t[9-a] - s^{\\text{tape}}_t[9-a_S]$" for old tape entry, the definition of the displaced runner-up in a parenthesis), and end it with "Section 2 gives the full definitions."
- source: tape_v2.md sections 1 and 2

### [major] It can be read back from the tape alone, the rest of the state does not hold it, and when the tape of one state is put into another state the network's answer g

- quote: It can be read back from the tape alone, the rest of the state does not hold it, and when the tape of one state is put into another state the network's answer goes with the tape.
- problem: The table of section 4 gives 0.61–0.65 from the rest against chance 0.13, and section 5 says a runner-up two steps old is "still held partly by the rest". The same overstatement is the first bullet under that table: "The runner-up's age is in the tape and not in the rest."
- fix: Section 1: "It can be read back from the tape alone (accuracy 0.95) and much less well from the rest (0.61–0.65, chance 0.13), and when the tape of one state replaces the tape of another, the network's answer goes with the tape (85–94%)." Section 4 bullet: "**The runner-up's age is mainly in the tape:** 0.95 from the tape, 0.61–0.65 from the rest, chance 0.13. What the rest holds is mostly a young runner-up: read through $U$, the rest piece alone has the runner-up as its largest old entry in 69, 19, 17, 0, 0, 1, 0, 15% of states for $a_S = 2..9$."
- source: hide/notes/tv_D_transplant.md verdict 3; hide/outputs/e39_tape_checks.txt

### [major] Of these it holds their ages and how they compare with the runner-up.

- quote: Of these it holds their ages and how they compare with the runner-up.
- problem: Not supported later and disclaimed in section 8 point 3 ("That each contender's value and age can be read back is not shown"). Section 3 shows that the tape depends on the contenders, which is not the same as holding each one's age and comparison. The heading "it holds a graded record" has the same problem, and "graded" is undefined.
- fix: "**Beyond that it depends on the few inputs that competed for second place.** ... The tape depends on their ages and values (section 3). What can be read back is shown only for the runner-up's age (0.95), partly the third's age (0.54), and whether an old input is within $0.1\\,M_t$ of the runner-up (section 4); for the other contenders it is not shown (section 8, point 3)."
- source: tape_v2.md sections 3, 4, 8.3

### [major] One quiet step multiplies each tape coordinate by its eigenvalue $\lambda_m$.

- quote: One quiet step multiplies each tape coordinate by its eigenvalue $\lambda_m$.
- problem: "Quiet step" is undefined (only "quiet state" is, and that is defined by the order statistics, not by the gates). Read as a statement about real steps it is a median rule: for consecutive quiet states the error of pure multiplication, $\lvert c(t+1) - \lambda c(t)\rvert / \lvert c(t+1)\rvert$, has median 9.4% and 90th percentile 42%, and a unit is clipped on 44% of such steps; section 8 point 4 says the tape's content sets the next writes. Section 1 point 4 repeats it ("which is what one quiet step does") and adds "turns as it ages", which then reads as observed dynamics although equation (5) is an intervention.
- fix: "The exact update of the tape coordinates is $c_m(t+1) = \\lambda_m c_m(t) + w_m(t+1)$, where $w_m$ is what step $t+1$ writes (the input's direct term, the pulses of units 4, 5, 9, and the units clipped at zero). Equation (5) is the intervention $w = 0$ applied once to a final state; it is not what the network does on a typical step: on steps from one quiet state to the next, $\\lvert w\\rvert / \\lvert c(t+1)\\rvert$ has median 9.4% and 90th percentile 42%." Section 1: "Multiplying each tape coordinate once by its eigenvalue (an intervention; real steps also write to the tape) moves the answer to the position one step older in 90% of quiet final states."
- source: hide/notes/t1_E_dictionary.md claim 6; tape.md section Limits

### [major] $\arg z_{\text{short}} - 43.0° \cdot a_S$ stays between 145° and 168° for every age, with a concentration of 0.82 on a scale where 1 is exact.

- quote: $\arg z_{\text{short}} - 43.0° \cdot a_S$ stays between 145° and 168° for every age, with a concentration of 0.82 on a scale where 1 is exact.
- problem: 145°–168° are the circular means per age (e39 output), not a band in which single states stay. A resultant length of 0.81–0.86 corresponds to a circular standard deviation of about 31°–37° (my arithmetic, $\sqrt{-2\ln R}$), nearly one step of 43°. This is a mean presented as a rule. "Concentration" is not defined, and the offset 145°–168° depends on the normalisation of the eigenvectors, which the text never states.
- fix: "Let $\\omega = 42.99°$ and $\\phi = \\arg z_{\\text{short}} - \\omega a_S$. Over the states with a given $a_S$ the circular mean of $\\phi$ goes from 145° ($a_S = 2$) to 168° ($a_S = 9$), and the resultant length $R = \\lvert\\langle e^{i\\phi}\\rangle\\rvert$ is 0.81–0.86 (0.82 over all states). $R = 0.82$ is a circular standard deviation of about 36°, nearly one step, which is why this phase alone gives $a_S$ in only 51% of states. The value of the offset depends on the normalisation of the eigenvectors and carries no meaning."
- source: hide/outputs/e39_tape_checks.txt part 3

### [major] explains 80% of the tape's variance.

- quote: explains 80% of the tape's variance.
- problem: The table of section 3 says that full knowledge of maximum and runner-up (values and positions) explains 75% at $t = 9$; a function of $(a_M, a_S, S_t/M_t)$ cannot explain more than that on the same states, so the reader sees a contradiction. The 80% is for quiet states of steps 3 to 9 pooled (ceiling there 81–82%). The next number, "86–92%", is a third quantity (each tape mode's piece at $t = 9$, range over the four modes, from another investigation), and the sentence has no subject ("With one pair ..., (8) explains").
- fix: "Fitted by least squares on quiet states of steps 3 to 9 pooled, with one pair of 7-vectors $A$, $B$ per pair of ages (56 pairs), equation (8) explains 80% of $\\mathrm{Var}(c/M_t)$ on held-out states of the same population. No function of the two ages and $S_t/M_t$ can explain more than 81–82% there (75% at $t = 9$, section 3), so (8) is close to the best such function and the missing part needs other inputs. A second fit, linear in $(M_t, S_t, T_t)$ for each triple of ages, explains 86–92% of each tape mode's piece at $t = 9$ (range over the four modes; ceiling for the three largest inputs 92%)."
- source: hide/notes/t1_A_decode.md claim 3; t1_B_sufficiency.md claim 1; tv_F_unit.md verdict 7

### [major] For the maximum, the runner-up and displaced runners-up, the tape is a lookup table over the two ages, linear in the values.

- quote: For the maximum, the runner-up and displaced runners-up, the tape is a lookup table over the two ages, linear in the values.
- problem: Equation (8) contains no displaced runner-up; it explains 80% of the variance; and section 9 says that "the two ages and $S_t/M_t$ and nothing else" did not survive (two states with the same three quantities have tapes that differ by 0.6 of their size). "Is a lookup table" states a fit as an identity. "Lookup table", "the two ages", "the values" and "main part" are undefined here.
- fix: "**No closed formula was found for the part due to the maximum and the runner-up.** The best description is a fit, $c/M_t \\approx A(a_M, a_S) + B(a_M, a_S)\\,S_t/M_t$ with one fitted pair of 7-vectors per pair of ages (56 pairs). It explains 80% of the variance of $c/M_t$ over quiet states of steps 3 to 9. It does not contain the displaced runner-up or the other contenders, which carry most of the remaining 20%. Only late contenders below the runner-up follow a simple rule, and they are 3.5% of the variance (section 6.3)."
- source: tape_v2.md sections 6.4, 9

### [major] $$\Delta\zeta_{\text{alt}} = u_5\,k_{\text{alt}}\,\lambda_{\text{alt}}^{\,a-2}, \qquad \Delta z_m = u_5\,k_m\,\lambda_m^{\,a-2}, \qquad u_5 \approx 19\,\big(x_p

- quote: $$\Delta\zeta_{\text{alt}} = u_5\,k_{\text{alt}}\,\lambda_{\text{alt}}^{\,a-2}, \qquad \Delta z_m = u_5\,k_m\,\lambda_m^{\,a-2}, \qquad u_5 \approx 19\,\big(x_p - \Theta\big)_+ , \tag{7}$$
- problem: (i) "The input's contribution to the tape" ($\Delta$) is not defined: the change relative to which sequence? (ii) $k$ is not given. It is $k_m = \ell_m^\top W[o,5]$, so at $a = 2$ the first two equations are the network's own update term for unit 5's activation, an identity; the measured content is only that nothing else is written and that later steps are free. (iii) $u_5 \approx 19(x_p - \Theta)_+$ with $\Theta$ "the level above which unit 5 fires" is the definition of a ReLU threshold. In named quantities it is a median with wide scatter: with $\Theta = 0.75\,S$ put in, single writes are missed by 57% in the median, which the text does not say; the "range of 0.45 to 0.85" is the 10%–90% range, not min–max. (iv) "describes 98%, 95%, 92%" is an uncentred $R^2$ with the real $u_5$ as amplitude; age 5 (0.81) is left out and the per-case error (median 12%, 90th percentile 59%) is not given. "Pulse", "fires", "write" and $(\cdot)_+$ are undefined.
- fix: "Let $u_5 = h_{p+1}[5]$ be the activation of unit 5 one step after the input, and $\\Delta c$ the change of the tape coordinates at step $p + a$ when $x_p$ replaces [name the reference input]. By the network's own update the activation of unit 5 adds $u_5 k_m$ to coordinate $m$, with $k_m = \\ell_m^\\top W[o,5] \\propto (1,\\ 0.55e^{-i146°},\\ 0.80e^{-i85°},\\ 0.85e^{-i53°})$ for (alt, short, h2, h3); this is an identity. The measured statement is that this is nearly all the input leaves and that it then evolves freely, $\\Delta c_m \\approx u_5 k_m \\lambda_m^{a-2}$: uncentred $R^2$ = 0.98, 0.95, 0.92, 0.81, 0.51, below 0 at ages 2 to 7 (error of a single case: median 12%, 90th percentile 59%). The amplitude is not a function of named quantities: $u_5 = g\\,(x_p - \\Theta)_+$ with $g = 19.1$ (10%–90%: 15.3–19.4) defines $\\Theta$; $\\Theta / S_{p-1}$ has median 0.74 and 10%–90% range 0.45–0.85, each earlier write raises it by about 0.41 of that write's excess, and with $\\Theta = 0.75\\,S_{p-1}$ put in, single writes are missed by 57% in the median."
- source: hide/notes/tv_E_dictionary.md corrected answer point 2 and verdict 1

### [moderate] The state of the 13 non-pulse units, $h_t[o]$, is an exact sum of nine mode patterns (section "Exact synthesis" of `tape.md`).

- quote: The state of the 13 non-pulse units, $h_t[o]$, is an exact sum of nine mode patterns (section "Exact synthesis" of `tape.md`).
- problem: The central definition is delegated to another file. Undefined at this point: "non-pulse units" and "pulse units" (which units, why the name), $o$, "mode pattern", the matrix whose eigenvalues are quoted, $\zeta$ and $z$, the normalisation, and the five other mode names (level, runner, clock, transient, echo have no eigenvalues; "transient mode" is used in 6.2 and "main clock" in section 7). "0.735 at 42.99°" is not explained as $0.735\,e^{\pm i42.99°}$.
- fix: "Let $o$ be the 13 units other than 4, 5, 9 (the *pulse units*, zero at most steps) and $A = W[o,o]$ the recurrent weights among them. $A$ has nine eigenmodes (five real, four complex pairs) with right and left eigenvectors $A r_m = \\lambda_m r_m$, $\\ell_m^\\top A = \\lambda_m \\ell_m^\\top$, $\\ell_m^\\top r_n = \\delta_{mn}$ [state the normalisation used in modes.py]. Mode coordinates: $\\zeta_m = \\ell_m^\\top h_t[o]$ (real modes), $z_m = \\ell_m^\\top h_t[o]$ (pairs), and exactly $h_t[o] = \\sum_{\\text{real}} \\zeta_m r_m + \\sum_{\\text{pairs}} 2\\,\\mathrm{Re}(z_m r_m)$. Modes: level (1.0098), runner (0.9736), clock ($0.951\\,e^{\\pm i42.75°}$), h2 ($0.937\\,e^{\\pm i83.28°}$), alt ($-0.928$), h3 ($0.837\\,e^{\\pm i124.78°}$), short ($0.735\\,e^{\\pm i42.99°}$), transient (0.231), echo (0.001). Tape part: $h^{\\text{tape}}_t[o] = \\zeta_{\\text{alt}} r_{\\text{alt}} + \\sum_{m \\in \\{\\text{short, h2, h3}\\}} 2\\,\\mathrm{Re}(z_m r_m)$, zero on units 4, 5, 9. Rest: $h_t - h^{\\text{tape}}_t$."
- source: hide/tape_common.py docstring; hide/modes.py

### [moderate] The scores are $s_t = U h_t$, one entry per input: the entry of the input of age $a$ is $s_t[9 - a]$.

- quote: The scores are $s_t = U h_t$, one entry per input: the entry of the input of age $a$ is $s_t[9 - a]$.
- problem: $U$ is not defined. For $t < 9$ there are ten entries but $t + 1$ inputs, and the index $9 - a$ needs the zero-prefix identity. "The network's answer" and "names" (used throughout sections 3 to 7) are never defined, nor are "entry", "old entry", "tape entry", "top old entry" and "full score". The tape piece is defined only by a reference to equation 4a of another file.
- fix: "$U$ is the $10 \\times 16$ readout matrix. The scores at step $t$ are $s_t = U h_t$. Because $h_t(x_0..x_t) = h_9(0,..,0,x_0..x_t)$ exactly, entry $s_t[9-a]$ belongs to the input of age $a$. The *answer* at step $t$ is the position $p = t - 9 + \\arg\\max_i s_t[i]$ (at $t = 9$ the network's output); 'the network names $x_p$' means the answer is $p$. *Tape piece*: $s^{\\text{tape}}_t = U[:,o]\\,h^{\\text{tape}}_t[o]$; *rest piece*: $s_t - s^{\\text{tape}}_t$; *full score*: $s_t$. An *old entry* is an entry with $a \\ge 2$ (indices 0 to 7); the *top old entry* is the largest of them."
- source: hide/tape_common.py

### [moderate] Take two states A and B at the same step. The hybrid state is the rest of A plus the tape part of B. The run is then continued with A's remaining inputs (or rea

- quote: Take two states A and B at the same step. The hybrid state is the rest of A plus the tape part of B. The run is then continued with A's remaining inputs (or read out at once at the last step).
- problem: "Donor" and "recipient", used from section 5 on, are not attached to A and B. The definition does not cover two readouts used later: the answer read out at once at steps 5 to 8 (section 5) and continuation with chosen inputs ("further low inputs"). It also omits that the donor is rescaled to the recipient's maximum (done in e40 for every row of the section 3 table). An equation is clearer.
- fix: "A is the *recipient*, B the *donor*. Hybrid: $h^{\\text{hyb}} = h_A - h^{\\text{tape}}_A + h^{\\text{tape}}_B$, with B's state first multiplied by $M_A / M_B$ if the maxima differ. Three readouts are used and each number says which: (a) at $t = 9$, the answer of the hybrid; (b) at $t < 9$, the answer of the hybrid read out at once; (c) at $t < 9$, the final answer after continuing with A's remaining inputs or with chosen inputs."
- source: hide/e40_tape_resampling.py line 94; hide/notes/tv_D_transplant.md

### [moderate] the inputs in the set keep their values and positions, and every other input is redrawn from $\mathcal N(0,1)$, restricted so that the set stays what it was and

- quote: the inputs in the set keep their values and positions, and every other input is redrawn from $\mathcal N(0,1)$, restricted so that the set stays what it was and the state stays quiet.
- problem: This does not describe rows 1 to 3, in which no input is kept, and the "—" cells are unexplained. Also unstated: each redraw is divided by its own maximum, the variance is over the four redraws without the original state, the redrawn state is rescaled before the transplant, and the sum over seven coordinates weights the modes by the normalisation of the eigenvectors. The variance is described in prose where an equation is exact.
- fix: "Row 1: the donor is another quiet final state. Row 2: the same ten values in a random order (redrawn until the state is quiet). Row 3: ten new values from $\\mathcal N(0,1)$; the largest is put at the maximum's position, the second largest (required positive) at the runner-up's, the other eight in random order. Rows 4 to 9 as described above. '—': no input keeps both value and position. With $c^{(n,k)}$ the tape coordinates of redraw $k = 1..4$ of state $n$ and $M^{(n,k)}$ its maximum, explained $= 1 - \\big\\langle \\sum_{j=1}^{7} \\mathrm{Var}_k[c^{(n,k)}_j / M^{(n,k)}] \\big\\rangle_n \\big/ \\sum_{j=1}^{7} \\mathrm{Var}_n[c^{(n)}_j / M^{(n)}]$. The sum weights the modes by the normalisation of their eigenvectors; coordinate by coordinate the unexplained share for the contenders is 0.4–2.3%. Before the transplant the redrawn state is multiplied by $M^{(n)} / M^{(n,k)}$."
- source: hide/e40_tape_resampling.py; hide/notes/t1_B_sufficiency.md claim 2

### [moderate] The *displaced runner-up* is the largest input that arrived before the younger of maximum and runner-up. It is the single most useful quantity to add to the fir

- quote: The *displaced runner-up* is the largest input that arrived before the younger of maximum and runner-up. It is the single most useful quantity to add to the first two.
- problem: The term is defined after the table that uses it and after section 1 point 6. Read literally the definition returns the older of maximum and runner-up itself; the code excludes it. Section 6.4 then uses "displaced runners-up" (plural) for something else (any earlier runner-up that was later displaced). "Single most useful" rests on 93% against 92% for the third largest input in the same table, where the third largest does better on answers changed (7.2% against 8.1%).
- fix: Move to section 2: "Let $q = \\max(p_M, p_S)$ be the step at which the younger of maximum and runner-up arrived. The *displaced runner-up* is $D = S_{q-1}$, the second largest of $x_0..x_{q-1}$: the input that was runner-up until step $q$. It exists ($q \\ge 2$) in 96.5% of quiet final states." After the table: "Among single quantities tried (the third largest input, the input of any fixed age, the largest input after step $q$), $D$ raises the variance explained most (93% against 92% for the third largest), but the third largest does better on answers changed (7.2% against 8.1%)." In 6.4 use another name for the plural sense.
- source: hide/e40_tape_resampling.py lines 55-62; hide/notes/t1_B_sufficiency.md claim 3

### [moderate] These are mostly near ties: the rate is 20% when the runner-up leads the third by less than $0.02\,M_t$, and 2.5% when it leads by more than $0.1\,M_t$.

- quote: These are mostly near ties: the rate is 20% when the runner-up leads the third by less than $0.02\,M_t$, and 2.5% when it leads by more than $0.1\,M_t$.
- problem: Rates conditional on the gap do not show that most changed answers are near ties. With about 70% of states above $0.1\,M_t$ (the share quoted in the transplant check) a rate of 2.5% there is about 1.7 of the 4.7 points, so more than a third of the changes are not near ties (my arithmetic from quoted numbers; to be recomputed). The following sentence gives the broken cancellation as "part of it" without a number, and the verified finding that leaving the two newest inputs fixed lowers the rate from 4.7% to 1.7% is missing.
- fix: "The rate rises towards near ties: 20%, 10%, 4.6%, 2.5% for a lead of the runner-up over the third of below 0.02, 0.02–0.05, 0.05–0.1 and above $0.1\\,M_t$. [Add the share of the changed answers in each bin.] If the two newest inputs $x_8$, $x_9$ are also kept, 1.7% change instead of 4.7%: the newest inputs write to the tape directly."
- source: hide/outputs/e40_tape_resampling.txt; hide/notes/tv_E_dictionary.md corrected answer point 1

### [moderate] | age of the runner-up $a_S$ | 0.90 | 0.95 | 0.61–0.65 | 0.13 |

- quote: | age of the runner-up $a_S$ | 0.90 | 0.95 | 0.61–0.65 | 0.13 |
- problem: The ranges in this table are of two kinds and neither is explained: 0.61–0.65, 0.88–0.89, 0.52–0.56 and 0.94–0.95 are the spread between two computations (the investigation and e39); 0.87–0.95, 0.96–0.98, 0.14–0.24, 0.53–0.69 and 0.42–0.54 are ranges over the age of the input (2 to 9). "Chance" is not defined (majority class for ages, 0.5 for the ROC area, 0 for $R^2$). The row $M_t$ cannot come from coordinates "with the scale removed" as the reading guide says (the investigation used the raw coordinates). The target of the last row is not defined, nor which inputs the two per-input rows cover (old inputs that are neither maximum nor runner-up). The second bullet relies on a "from the rest, linear" number that is not in the table.
- fix: Add to the reading guide: "Scale removed: the decoder sees $c / \\lvert c\\rvert$; only the row $M_t$ uses the raw $c$. Chance is the share of the most frequent class for ages, 0.5 for the area under the ROC curve and 0 for $R^2$. A range $a$–$b$ in the rows 'age of ...', $S_t/M_t$ and $M_t$ is the spread between two independent computations; in the two rows about a single input it is the range over that input's age, 2 to 9, with one decoder per age, trained on states where that input is neither maximum nor runner-up. The last row's target is $(S_t - x_{t-a})/M_t$. 'Flexible' is a lower bound on what is present." Add a column "from the rest, linear" (0.30–0.35 for $a_S$, 0.89–0.90 for $a_M$).
- source: hide/notes/t1_A_decode.md claims 1, 6, 7, 8; hide/outputs/e39_tape_checks.txt

### [moderate] **Values are held weakly.** The ratio $S_t/M_t$ is recovered with $R^2$ of 0.52–0.56 (0.82 once the two ages are known). The scale $M_t$ is not in the tape.

- quote: **Values are held weakly.** The ratio $S_t/M_t$ is recovered with $R^2$ of 0.52–0.56 (0.82 once the two ages are known). The scale $M_t$ is not in the tape.
- problem: A linear fit per pair of ages (0.82) beats the "flexible" decoder (0.52–0.56), so the flexible column is not "an estimate of what is present at all" but a loose lower bound, and "held weakly" is not what 0.82 says. "Is not in the tape" and, in section 7, "cannot be read from the tape" overstate $R^2 = 0.45$.
- fix: "**Values are held, but not linearly.** $S_t/M_t$ is not linearly readable ($R^2 = 0.00$); a general flexible decoder reaches 0.52–0.56 and a linear fit per pair of ages 0.82, so the flexible column is a lower bound and here a loose one. The scale $M_t$ is read poorly: $R^2 = 0.45$ from the raw tape coordinates against 0.996 from the rest." Section 7: "$M_t$ is read poorly from the tape ($R^2 = 0.45$, against 0.996 from the rest)."
- source: hide/notes/t1_A_decode.md claim 7

### [moderate] the network names the donor's runner-up in 85% of states at the last step and in 92–94% at steps 5 to 8.

- quote: the network names the donor's runner-up in 85% of states at the last step and in 92–94% at steps 5 to 8.
- problem: The numbers at steps 5 to 8 are answers read out at once at step $t$, which the definition of a transplant in section 2 does not cover. The partner of the exchange is an old input more than $0.4\,M_t$ below the runner-up, a selection that is not stated. No untouched baseline is given (96%). "Low inputs" in the next sentence is undefined, and the limit found by the check is missing (70–85% when the later inputs are 0.5 to 0.9 of the runner-up).
- fix: "If the donor is the recipient with the runner-up exchanged with an old input more than $0.4\\,M_t$ below it, the hybrid's answer, read out at once at step $t$, is the donor's runner-up in 85% of states at $t = 9$ and in 92–94% at $t = 5..8$ (untouched network: 96%), and the recipient's runner-up in under 1%. After one to five further inputs between $-0.6\\,M_t$ and $-0.05\\,M_t$ the rate is 91–95%; with small positive inputs 90–92%; with inputs at 0.5 to 0.9 of the runner-up 70–85%."
- source: hide/notes/tv_D_transplant.md verdict 1 and attack on later inputs

### [moderate] $$\theta = S_{\text{rest}} + f\,\big(S_{\text{tape}} - S_{\text{rest}}\big), \qquad f = 0.24 , \tag{4}$$

- quote: $$\theta = S_{\text{rest}} + f\,\big(S_{\text{tape}} - S_{\text{rest}}\big), \qquad f = 0.24 , \tag{4}$$
- problem: $\theta$ is not defined operationally (it is the half-point of a measured response curve), so the equation looks like a law of the network. The pooled 0.24 hides that the two signs of the change differ by up to 0.10 (the check calls it a blur, not a shift). The subscripts "rest" and "tape" mean recipient and donor here, which collides with rest piece and tape piece.
- fix: "Let the donor differ from the recipient only in the runner-up's value ($S_B$ instead of $S_A$), transplant at $t = 6$, and let the next input be $z$. Define $\\theta$ as the value of $z$ at which the hybrid names $z$ in half of the cases, and $f = (\\theta - S_A)/(S_B - S_A)$. Pooled, $f = 0.24$; by ages 0.14–0.33, and the two signs of $S_B - S_A$ can differ by 0.10, so the threshold is blurred, not simply shifted. For the maximum's value $f = 0.03$ (0.13–0.14 when the maximum is the first input)."
- source: hide/notes/tv_D_transplant.md verdict 5

### [moderate] it is followed in 74% of cases, and in 4% when the maximum is nine steps old.

- quote: it is followed in 74% of cases, and in 4% when the maximum is nine steps old.
- problem: The 74% holds for $a_M \le 7$ only; $a_M = 8$ (22%) is left out. "Followed" is undefined.
- fix: "A donor's runner-up of age 2 is named in 74% of cases when $a_M \\le 7$, in 22% when $a_M = 8$ and in 4% when $a_M = 9$ (one of age 9 in 80%)."
- source: hide/notes/tv_D_transplant.md corrected answer point 2

### [moderate] $$s^{\text{tape}}_t[9 - a] - s^{\text{tape}}_t[9 - a_S] \approx b\,\big(x_{t-a} - S_t\big) + \text{offset}, \qquad b = 72 . \tag{6}$$

- quote: $$s^{\text{tape}}_t[9 - a] - s^{\text{tape}}_t[9 - a_S] \approx b\,\big(x_{t-a} - S_t\big) + \text{offset}, \qquad b = 72 . \tag{6}$$
- problem: As written the equation has no content: any quantity equals $b\,(x - S)$ plus an unspecified offset. "Close to the runner-up" is not quantified (the fit used inputs within $0.1\,M_t$ below $S_t$), the maximum is not excluded, the offset has no symbol and no stated size, and "off by $0.12\,M_t$ (standard deviation, as an error in the input)" is not defined. The key comparison is missing: the offset's spread, $0.12\,M_t$, is larger than the $0.1\,M_t$ window in which the line was fitted.
- fix: "For an old input that is not the maximum and lies within $0.1\\,M_t$ below the runner-up, let $y = s^{\\text{tape}}_t[9-a] - s^{\\text{tape}}_t[9-a_S]$. A least-squares line over all such entries gives $y = b\\,(x_{t-a} - S_t) + r$ with $b$ = 71–73 score units per unit of input at $t = 9$ (63 over steps 3 to 9). I call the residual $r$ the offset. Expressed as an error in the input, $\\mathrm{sd}(r)/b = 0.12\\,M_t$, which is larger than the window; with the rest piece added to $y$ it is $0.039\\,M_t$."
- source: hide/notes/tv_F_unit.md verdict 2

### [moderate] The offset does not depend on the entry's own input. It depends on the three ages $a$, $a_M$, $a_S$ and on $S_t/M_t$.

- quote: The offset does not depend on the entry's own input. It depends on the three ages $a$, $a_M$, $a_S$ and on $S_t/M_t$.
- problem: The first sentence is true by construction of a linear fit. The second reads as a complete rule, but the only numbers behind it (next paragraph) are 64% (three ages) and 77% (ages and $S_t/M_t$ in three bins), and those are $R^2$ of median curves over the whole range of $(S_t - x_{t-a})/M_t$ in `tape.md`, not of this offset. Section 1 point 5 shortens it further to "set by where the maximum and the runner-up sit", which drops the entry's own age and $S_t/M_t$.
- fix: "The offset varies from state to state. What share of it the three ages $a$, $a_M$, $a_S$ and $S_t/M_t$ explain was not measured directly; for the median curves of `tape.md` the ages give $R^2 = 0.64$ and ages with $S_t/M_t$ 0.77. The remainder depends on the other contenders (section 3)." Section 1: "The offset depends on the ages of the entry, the maximum and the runner-up and on $S_t/M_t$, and to about a quarter on other inputs."
- source: tape.md table under equation (13)

### [moderate] The rest piece carries nearly the opposite offset.

- quote: The rest piece carries nearly the opposite offset.
- problem: The evidence beside it is a fall of the error from $0.12\,M_t$ to $0.039\,M_t$, that is, two thirds of the spread removed. Entry by entry the two are not mirror images: the check found a correlation of $-0.31$ for entries below the runner-up ($-0.77$ at the maximum's entry). Section 1 says "the opposite offset" without "nearly".
- fix: "With the rest piece added the error falls from $0.12\\,M_t$ to $0.039\\,M_t$ and the runner-up is the top old entry in 97% instead of 84% of quiet final states: the rest piece removes about two thirds of the offset's spread. The two are not mirror images entry by entry (correlation $-0.31$ for entries below the runner-up, $-0.77$ at the maximum's entry)."
- source: hide/notes/tv_F_unit.md verdicts 2 and 3

### [moderate] So the comparison with the runner-up is made in the tape.

- quote: So the comparison with the runner-up is made in the tape.
- problem: Two lines further the text says that with the tape piece alone the comparison is off by $0.12\,M_t$ and names the runner-up in 84% against 97%. Only the slope is in the tape, and only for entries of age 4 or more (age 2: 18–22 of 72 in the transient mode; age 3: 2–4).
- fix: "So the slope of the comparison is in the tape for entries of age 4 or more (age 3: 2–4 of the 74 are in the rest; age 2: 18–22, in the transient mode). The comparison itself also needs the rest's offset (below)."
- source: hide/notes/tv_F_unit.md verdict 2

### [moderate] This is what we ran into: one curve for all entries explained 10% of the variance, and a separate curve for each arrangement of the three ages explained 64–77%.

- quote: This is what we ran into: one curve for all entries explained 10% of the variance, and a separate curve for each arrangement of the three ages explained 64–77%.
- problem: "Curve" (of what against what) and "variance" (of what) are undefined in this text, and "64–77%" merges two models into one range: 64% is one curve per $(a, a_M, a_S)$, 77% has $S_t/M_t$ as a second argument.
- fix: "In `tape.md` the left side of (6), for all old entries, was fitted by a median curve $-M_t\\,\\Phi\\big((S_t - x_{t-a})/M_t\\big)$. One curve for all entries gave $R^2 = 0.10$; one curve per triple $(a, a_M, a_S)$ gave 0.64; with $S_t/M_t$ in three bins as a second argument, 0.77."
- source: tape.md equations (11), (13) and the table below

### [moderate] Put in place of the real tape at any step, with the run continued, it gives a final accuracy of 0.947–0.961, against 0.947–0.965 untouched.

- quote: Put in place of the real tape at any step, with the run continued, it gives a final accuracy of 0.947–0.961, against 0.947–0.965 untouched.
- problem: Two ranges over steps 3 to 9 hide the pairing: step by step the fit is 0 to 0.9 points below the untouched run. Equal accuracy also hides that 2–7% of the answers differ from the untouched run's (agreement 0.93–0.98): the fitted tape removes some of the network's near-tie errors and adds errors elsewhere (for the related two-input tape the check found 96.0% against 99.2% on states without a near third and 91.7% against 89.6% on states with one). A pooled number is presented as equivalence.
- fix: "Put in place of the real tape at step $t = 3..9$, with the run continued, it gives a final accuracy of 0.947, 0.949, 0.951, 0.953, 0.957, 0.961, 0.954, against 0.947, 0.953, 0.957, 0.959, 0.964, 0.965, 0.963 untouched. 2–7% of the answers differ from the untouched run's: the fit removes some of the network's near-tie errors and adds errors on other states, so equal accuracy does not mean an equal tape."
- source: hide/notes/t1_A_decode.md claim 3; hide/notes/tv_D_transplant.md verdict 2

### [moderate] When the amounts were written: 54% of the variance of the old tape entries comes from writes made when the current maximum arrived, 34% from when the current ru

- quote: When the amounts were written: 54% of the variance of the old tape entries comes from writes made when the current maximum arrived, 34% from when the current runner-up arrived, and 9% from an earlier runner-up that was later displaced. What was written at the maximum's arrival is how far it rose above the old maximum, which is now the runner-up.
- problem: "Write" and "amounts" are never defined. The pooled shares hide the order of arrival (runner-up after the maximum: 77% runner-up's arrival, 10% maximum's; before: 82% maximum's, 6% runner-up's; less extreme at a fixed age). The shares are covariance shares attributed by the input that caused the write, not by whose value is held (by value the runner-up has 0.97 and the maximum 0.12). "Which is now the runner-up" is true only when the runner-up is older than the maximum.
- fix: Define first: "A *write* at step $s$ is $w(s)$ in $c(s) = \\lambda c(s-1) + w(s)$ (coordinate by coordinate); each write is attributed to the input that caused it." Then: "Covariance shares of the old tape entries by causing input: if the runner-up arrived after the maximum, 77% from the runner-up's arrival, 10% from the maximum's, 10% from an earlier, displaced runner-up; if before, 82% from the maximum's, 6% from the runner-up's, 9% from an earlier one (pooled: 54%, 34%, 9%). This says when the amounts were written, not whose value they hold: by input value, with the gates fixed, the runner-up's value has a share of 0.97 and the maximum's 0.12. In the second order, what is written when the maximum arrives is its excess over the old maximum, which is now the runner-up."
- source: hide/notes/tv_C_writes.md corrected answer point 4 and verdict 3

### [moderate] What trace there is, the rest of the state mostly cancels.

- quote: What trace there is, the rest of the state mostly cancels.
- problem: The heading says "inputs far below the runner-up", the evidence is for negative inputs and for non-contenders (below three quarters of the runner-up at arrival); "far" is never defined. The eight old entries in the measurement include the entries of the redrawn inputs themselves (e40 uses all indices 0 to 7), so part of the $3.6\,M_t$ is those inputs' own record, not a trace on other entries. "Mostly cancels" is 3.6 to 1.8 in rms (half), and no reference size is given, so "faint" (section 1 point 3: "leave only a faint trace, which the rest of the state cancels") cannot be judged. The same redraw changes 4.7% of answers (2.9% for negatives only), which is close to the network's own error rate.
- fix: "**Non-contenders.** With the contenders fixed and every other input redrawn, 1.3% of $\\mathrm{Var}(c/M_t)$ changes (0.6% if only the negative inputs are redrawn). In score units: over all eight old entries (those of the redrawn inputs included), each minus the runner-up's entry, the tape piece changes by $3.6\\,M_t$ (rms), the rest piece by $3.0\\,M_t$ and the full score by $1.8\\,M_t$ (correlation $-0.86$), so the rest removes half of the tape piece's change. [Give the rms of the same differences across states as the reference.] A transplant of such a tape still changes 4.7% of answers." Section 1: "It depends only weakly on the other inputs (1.3% of its variance), and the rest of the state cancels about half of that in the scores."
- source: hide/e40_tape_resampling.py lines 106-115; hide/outputs/e40_tape_resampling.txt

### [moderate] The tape's pattern depends on the maximum's age, but the network never names the tape's maximum after a transplant. Once the maximum is overtaken, its position 

- quote: The tape's pattern depends on the maximum's age, but the network never names the tape's maximum after a transplant. Once the maximum is overtaken, its position is taken mostly from the main clock.
- problem: "Never" is contradicted by the transplant check: after a later new maximum the hybrid names the tape's old maximum in 18% (rest's 43%, neither 38%). The second sentence has no number in this text, concerns states that are not quiet, uses the undefined "main clock", and the check calls it a difference of degree (a foreign tape still changes 39–52% of those answers).
- fix: "Exchange the tape between two states that differ only in the maximum's position. The present answer goes to the tape's maximum in 1–2% of states. After a later new maximum, when the old maximum should be named, the hybrid names the recipient's old maximum in 43%, the donor's in 18% and neither in 38%. In that situation replacing the clock mode ($0.951\\,e^{\\pm i42.75°}$, part of the rest) by another state's changes 75–79% of answers and replacing the tape 39–52%: the clock matters more, the tape still matters."
- source: hide/notes/tv_D_transplant.md verdict 6; hide/notes/tv_F_unit.md verdict 6

### [moderate] Its content helps set the size of the next writes (through unit 5, comparators 1 and 8 and the clips of the wave units).

- quote: Its content helps set the size of the next writes (through unit 5, comparators 1 and 8 and the clips of the wave units).
- problem: "Writes", "comparators", "clips" and "wave units" are not defined anywhere in the text, and the point has no number although the check measured it. It also contradicts section 6.1 as written (issue on "quiet step").
- fix: "Comparators are units 1, 6, 7, 8; wave units are 0, 2, 3, 10–15; a unit is *clipped* when its pre-activation is negative. When the tape's share of a unit's input is removed or taken from another sequence, the final answer changes in 19–25% of quiet final states through unit 5, 15–20% through comparators 1 and 8, 18–40% through the clipped wave units, and under 2% through unit 4 and comparators 6 and 7."
- source: hide/notes/tv_C_writes.md verdict 6

### [moderate] **Your original idea survives in a precise form.** Near the runner-up, an old tape entry does change by about 72 logits per unit of $x - S$, as the full score d

- quote: **Your original idea survives in a precise form.** Near the runner-up, an old tape entry does change by about 72 logits per unit of $x - S$, as the full score does.
- problem: The idea is never stated, so the sentence cannot be checked. "Old tape entry" here means the entry minus the runner-up's entry. "Near" is not quantified, "logits" is undefined and $x$, $S$ have no indices. "Survives" is generous: only the slope does, since the offset ($0.12\,M_t$ as an input error) is larger than the $0.1\,M_t$ window.
- fix: "**Of your original idea the slope survives.** You proposed that an old entry, relative to the runner-up's, is a function of its own input alone, $-\\min(k\\,\\lvert x_{t-a} - S_t\\rvert, \\text{floor})$ with $k$ = 60–80. Within $0.1\\,M_t$ below the runner-up, $s^{\\text{tape}}_t[9-a] - s^{\\text{tape}}_t[9-a_S]$ does change by 71–73 score units per unit of $x_{t-a} - S_t$ (full score: 74). But it is not a function of the input alone: it carries an offset with a spread of $0.12\\,M_t$ in input units, larger than that window."
- source: tape.md equation (2); hide/notes/tv_F_unit.md verdict 2

### [minor] The tape is, to 99% of its variance, a function of three to four inputs per state

- quote: The tape is, to 99% of its variance, a function of three to four inputs per state
- problem: The measured value is 98.7% (98.6% over steps 3 to 9), and "three to four" is an average (3.6 at the last step, 3.0 over steps 3 to 9); single states have from 2 to 5 or more contenders. The same wording is in section 3 ("The contenders, three to four per state").
- fix: "98.7% of the variance of the tape (coordinates divided by $M_t$) is fixed by the contenders, on average 3.6 of the 10 inputs (from 2 up to 5 or more)."
- source: None

### [minor] **The other inputs matter little.** With all positive inputs fixed, redrawing every negative input changes 0.6% of the tape's variance.

- quote: **The other inputs matter little.** With all positive inputs fixed, redrawing every negative input changes 0.6% of the tape's variance.
- problem: The same row of the table shows 2.9% of answers changed, which is not little next to the network's error rate. Also "explains 68% of the tape" in the first bullet should say "of the tape's variance".
- fix: "**The other inputs matter little for the variance.** ... changes 0.6% of the tape's variance (and 2.9% of the answers in a transplant)."
- source: None

### [minor] **At earlier steps the numbers are better,** because later inputs can still repair the answer

- quote: **At earlier steps the numbers are better,** because later inputs can still repair the answer
- problem: Only the answers-changed number is better (2.3% against 4.7%); the variance explained is the same (98.6% against 98.7%). The cause is not tested.
- fix: "**Over all quiet states of steps 3 to 9** the contenders explain 98.6% (the same) and their transplant changes 2.3% of final answers (fewer). A possible reason, not tested: later inputs overwrite the difference."
- source: None

### [minor] makes the network name the position one step older than the runner-up in 90% of quiet final states, and stay with the runner-up in 0.6%.

- quote: makes the network name the position one step older than the runner-up in 90% of quiet final states, and stay with the runner-up in 0.6%.
- problem: The base is the 215,311 of 246,204 quiet final states in which a position one step older exists. Later in the paragraph "34–51%" is unexplained (it is the range over the three complex modes, each phase decoded alone: short 51%, h2 37%, h3 34%), and "The phase of the third harmonic follows the younger of maximum and runner-up" has no number (resultant length 0.81).
- fix: "... in 90% of the quiet final states in which the runner-up is not $x_0$ (87% of them) ..."; "One phase alone gives $a_S$ in 51% (short), 37% (h2) and 34% (h3) of states."; "The phase of the third harmonic follows $\\min(a_M, a_S)$ with resultant length 0.81."
- source: hide/outputs/e39_tape_checks.txt; hide/notes/t1_A_decode.md claims 4, 5

### [minor] For the maximum, the runner-up and displaced runners-up there is no rule of the form (7). Their contributions do not add: the tape of a maximum and a runner-up 

- quote: For the maximum, the runner-up and displaced runners-up there is no rule of the form (7). Their contributions do not add: the tape of a maximum and a runner-up together differs from the sum of the two single tapes by about its own size.
- problem: "There is no rule" is more than was measured (the form was tried and failed), with no number. "Single tapes" is undefined, and the statement is clearer as an equation.
- fix: "The form (7), with the real activations of units 4, 5, 9 as amplitudes, fails for the maximum, the runner-up and earlier, displaced runners-up: $R^2 = 0.23$ at $t = 9$ and negative for $t \\le 7$. Their contributions do not add: with $c(M,S)$, $c(M)$, $c(S)$ the tapes of sequences that contain both, only the maximum, only the runner-up (zeros elsewhere), $\\lvert c(M,S) - c(M) - c(S)\\rvert \\approx \\lvert c(M,S)\\rvert$."
- source: hide/notes/tv_E_dictionary.md corrected answer point 3

### [minor] How it depends on the two ages beyond "two patterns that turn" is not known; that simpler form loses 1 to 10 points of accuracy.

- quote: How it depends on the two ages beyond "two patterns that turn" is not known; that simpler form loses 1 to 10 points of accuracy.
- problem: "Two patterns that turn" is undefined, and "loses 1 to 10 points" has no reference.
- fix: "The simpler form $c \\approx M_t\\,k^{(M)}_m \\lambda_m^{a_M} + S_t\\,k^{(S)}_m \\lambda_m^{a_S}$ (one fixed pattern per input, each turning with the eigenvalues) gives a final accuracy 1 to 10 points below that of (8) when it replaces the tape."
- source: hide/notes/t1_A_decode.md claim 11

### [minor] No other choice of modes does better: the four are the best of all 126 sets of four modes.

- quote: No other choice of modes does better: the four are the best of all 126 sets of four modes.
- problem: The criterion is not stated, and the margin is small.
- fix: "Among all 126 sets of four of the nine modes, the tape's four are the set whose score piece alone most often has the runner-up as top old entry (83.9%; next best set 82.7%)."
- source: hide/notes/tv_F_unit.md

### [minor] Clipping them at zero changes the rates by at most 5 points and no conclusion.

- quote: Clipping them at zero changes the rates by at most 5 points and no conclusion.
- problem: The checks found larger effects outside the matched pairs at the tested steps: 5.4 points at $t = 7$, up to 7 for single-mode transplants, 9.5 for unrelated donors at $t = 6$. "38–64%" is for the matched pairs of section 5; in the section 3 table it is 26–39%. "Slightly" has a tail (one in ten affected hybrids below $-3\,M_t$).
- fix: "Clipping at zero changes the rates of matched pairs by at most 5.4 points (single-mode transplants up to 7, unrelated donors at $t = 6$ up to 9.5) and no conclusion. The negative activation has median $-0.84\\,M_t$ (activations are about $10\\,M_t$); one in ten is below $-3\\,M_t$."
- source: hide/notes/tv_D_transplant.md verdict 9

### [minor] How far below the runner-up a single input is cannot be read well, which agrees with what we found for single entries.

- quote: How far below the runner-up a single input is cannot be read well, which agrees with what we found for single entries.
- problem: "What we found for single entries" points to something not yet in this text (section 6.2 comes later).
- fix: "... is read only roughly ($R^2$ 0.53–0.69), which fits section 6.2: a single entry carries an offset as large as the comparison itself."
- source: None

### [minor] **The maximum's age is in both,** in the tape only in a form that a linear decoder cannot read.

- quote: **The maximum's age is in both,** in the tape only in a form that a linear decoder cannot read.
- problem: The linear decoder gets 0.35 against chance 0.12: poor, not nothing. In the summary line of section 5, "all of the maximum's value" has the same kind of overstatement ($f = 0.03$, and 0.13–0.14 when the maximum is the first input).
- fix: "... in the tape in a form that a linear decoder reads poorly (0.35, chance 0.12)." and "nearly all of the maximum's value".
- source: None

### [minor] **Without the tape** the network names the runner-up in 6% of states.

- quote: **Without the tape** the network names the runner-up in 6% of states.
- problem: The operation and the population are not stated.
- fix: "**With the tape part set to zero** at $t = 9$ the network names the runner-up in 6% of quiet final states (untouched: 96%)."
- source: None

### [minor] All experiments use independent $\mathcal N(0,1)$ inputs.

- quote: All experiments use independent $\mathcal N(0,1)$ inputs.
- problem: Section 8 point 6 says a few results were repeated on uniform inputs. "Final state" (used in the next paragraph) is not defined.
- fix: "Unless stated, inputs are independent $\\mathcal N(0,1)$. The final state is $h_9$."
- source: None

### [minor] Six investigations ran in parallel, each from a different direction, and each was then given to a second agent who recomputed its numbers with separate code and

- quote: Six investigations ran in parallel, each from a different direction, and each was then given to a second agent who recomputed its numbers with separate code and tried to refute its reading.
- problem: Reads as if all six checks are done; the status line and the table say two are still running.
- fix: "... and each was then given to a second agent ...; four of these checks have reported, two are running (table)."
- source: None

### [minor] where $S_{\text{rest}}$ and $S_{\text{tape}}$ are the runner-up values of the recipient and the donor ($f$ is 0.14 to 0.33 depending on the ages).

- quote: where $S_{\text{rest}}$ and $S_{\text{tape}}$ are the runner-up values of the recipient and the donor ($f$ is 0.14 to 0.33 depending on the ages).
- problem: Markdown: equation (4) and this line start at column 0 inside a bullet list, so the list is split in two and this line is rendered as a paragraph outside the bullet. Also accuracies are written as fractions in 6.4 (0.947–0.961) and as percentages elsewhere.
- fix: Indent the display equation and the "where" line by two spaces so they stay inside the bullet; use one format for rates.
- source: None

## Survived

- The answer to her question is in the first screen: section 1 gives it in six numbered points directly after a one-paragraph status line.
- LaTeX hygiene: no line has an odd number of dollar signs; all eight display equations are on their own lines with blank lines around them; tags (1) to (8) are sequential and every equation referred to exists; no vertical bar occurs inside math in any table row.
- The two references to tape.md exist: the section "Exact synthesis" and equation (4a).
- The definitions of age, old, quiet state (equation 1), contender (equation 3) and hybrid state are exact; "In a quiet state the maximum and the runner-up are always contenders" follows from equation (3).
- Section 3 table: all nine rows, the near-tie rates (20%, 2.5%) and the cancellation numbers of section 7 (3.6, 3.0, 1.8, -0.86) agree with hide/outputs/e40_tape_resampling.txt.
- Section 6.1 numbers (90%, 0.6%, 5/19/31/9%, 0.82) agree with hide/outputs/e39_tape_checks.txt.
- Section 5 numbers (85%, 92-94%, under 1%, 91-95%, 75% against 86%, f = 0.24 with 0.14-0.33, f = 0.03, 6%) agree with hide/notes/tv_D_transplant.md.
- Section 6.4 numbers for the third (86-92%, 3-4%, 57-79%) and the shares 54/34/9% agree with tv_F_unit.md and tv_C_writes.md.
- Section 8 points 2, 3, 6 and 7 and the last paragraph of section 9 state limits and withdrawn readings plainly; equation (8) is correctly called a table, not a law, in section 8.
- Section 9 table: rows and columns are self-explanatory.

## Files

- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/tape_v2.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/tape.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tape_common.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/e40_tape_resampling.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e40_tape_resampling.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e39_tape_checks.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/t1_A_decode.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/t1_B_sufficiency.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/t1_D_transplant.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/t1_E_dictionary.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/tv_C_writes.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/tv_D_transplant.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/tv_E_dictionary.md
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/notes/tv_F_unit.md