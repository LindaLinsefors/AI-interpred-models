# Review of tape_v2.md: numbers

## Summary

Checked every number in tape_v2.md against the t1_*/tv_* notes, the raw output files behind them, and e39/e40. Most numbers are quoted correctly (list under "survived"). Two problems change a conclusion, nine are wrong or mis-conditioned but harmless, the rest are minor.

Major:
1. The 4.7% of answers changed with the contenders fixed (section 3) is the variant in which the two newest inputs are redrawn too. tv_E has 1.6–1.7% with them kept, and my recomputation gives 1.8%, so about 3 of the 4.7 points are the newest two inputs, not near ties. "Mostly near ties" is also not what the split says: 50% of the changed answers have a lead below 0.05 M and 36% a lead above 0.1 M.
2. "The rest of the state does not hold it" (section 1 item 1, section 4 first bullet) contradicts the write-up's own table: a flexible decoder reads the runner-up's age from the rest in 0.61–0.65 against chance 0.13.

Moderate:
- The single-mode rates 19% and 31% in section 6.1 pool in the 14% of states where "one position older" is the maximum's own position. Without them they are 13% and 23%, which is the difference between e39 and t1_A.
- "Explains 80%" for equation (8) is pooled over steps 3–9. At t = 9 it is 65%, below section 3's 75% ceiling.
- Equation (8) is reported as accuracy; in "answers changed" it is 4–5% at steps 6 and 8 and 6.6% at t = 9.
- u_5 ≈ 19 (x_p − Θ)_+ should be 18.0; 19.1 is the slope of the alt-coordinate amplitude.
- The M_t row of the section 4 table comes from raw coordinates, not scale-removed ones.
- "One quiet step multiplies each coordinate by its eigenvalue" is exact on only 47% of quiet-to-quiet steps.
- "Never names the tape's maximum" is contradicted by 18–19% after a later new maximum.
- "At earlier steps the numbers are better" holds for answers changed only, not for the 98.6%.
- "Single most useful quantity" holds for variance only; the table's answers column says the opposite.

Numbers from the decoding arm that neither an agent nor e39 has recomputed are listed in the last issue.

I ran one script (6 s) in my own folder; nothing else was touched.

## Issues (28)

### [major] With the contenders fixed, 4.7% of answers still change. These are mostly near ties: the rate is 20% when the runner-up leads the third by less than $0.02\,M_t$

- quote: With the contenders fixed, 4.7% of answers still change. These are mostly near ties: the rate is 20% when the runner-up leads the third by less than $0.02\,M_t$, and 2.5% when it leads by more than $0.1\,M_t$.
- problem: Two sources give different numbers for the same thing, and the write-up uses the less informative one without stating the condition. e40 (4.7%) and t1_B (4.78% at t = 9) redraw every non-contender, including those of age 0 and 1. tv_E ran both variants: 1.6–1.7% changed (accuracy 96.0% against 96.4%, variance 98.9%) when the two newest inputs are kept, 4.6–4.7% when they are redrawn too. My recomputation on e40's sampler (74,238 quiet final states, 4 redraws) gives 4.7% and 98.7% with them redrawn, 1.8% and 99.0% with them kept. So about 3 of the 4.7 points come from the two newest inputs (tv_E: the newest input enters the tape linearly, 0.3% of variance, about 3% of answers). "Mostly near ties" is not what the split says: of the changed answers 28% have (S − T+)/M below 0.02, 50% below 0.05, and 36% above 0.1. The two rates are right (19.8% and 2.4% in my run). The same applies to every row of the table's last column (tv_E, redrawn against kept): maximum and runner-up 11.4% / 9.0%, top three 7.2% / 4.9%, top four 4.8% / 2.7%, all positive 2.9% / 1.1%. With the newest two kept the four largest (2.7%, 97.1%) no longer tie with the contenders (1.7%, 98.9%), which weakens "the exact rule that picks the handful matters little".
- fix: State that the redraw includes the two newest inputs. Add: "with x_t and x_(t−1) left as they are, 1.7% of answers change (accuracy 96.0% against 96.4%); about 3 of the 4.7 points are the newest two inputs, whose linear trace in the tape the rest cancels." Replace "mostly near ties" by "half of the changed answers have a lead below 0.05 M_t and a third a lead above 0.1 M_t". With the newest two kept the rates are 10.5% (lead below 0.02 M) and 0.7% (above 0.1 M), and 64% of changes are below 0.05 M. Carry this into section 8 item 2 and add "plus a linear trace of the newest input" to item 2 of section 1.
- source: hide/notes/tv_E_dictionary.md (corrected answer 1, verdict on claim 3); hide/tv_E_dictionary/v4_more.txt part (a); hide/outputs/e40_tape_resampling.txt; hide/t1_resampling/s5_final.txt; hide/tr_numbers/n1_checks.txt part 3

### [major] It can be read back from the tape alone, the rest of the state does not hold it, and when the tape of one state is put into another state the network's answer g

- quote: It can be read back from the tape alone, the rest of the state does not hold it, and when the tape of one state is put into another state the network's answer goes with the tape.
- problem: Contradicted by the write-up's own table in section 4, where the same claim is repeated as "The runner-up's age is in the tape and not in the rest." The table gives 0.61–0.65 for a flexible decoder from the rest against chance 0.13 (t1_A 0.648, e39 0.605; linear 0.30–0.35). tv_F gets the runner-up's position from the six other mode coordinates in 0.678 with boosted trees (0.345 linear) and says "the rest is not empty of this information either". For a runner-up two steps old the rest piece alone has it on top in 69% of states (tv_D, verdict 3). What was measured is that the network does not use the rest's copy: after a transplant the recipient's runner-up is named in under 1%.
- fix: "The rest of the state holds it only partly (a flexible decoder gets 0.61–0.68 from the rest, against 0.95 from the tape and chance 0.13), and the network does not read it from there: after a transplant it names the recipient's runner-up in under 1%." Change the section 4 bullet in the same way.
- source: hide/t1_decoding/d1_headline.txt (row a_S); hide/outputs/e39_tape_checks.txt part 2; hide/notes/tv_F_unit.md verdict 9; hide/notes/tv_D_transplant.md verdict 3

### [moderate] Doing it to one mode alone moves the answer by one position in 5% of states (short clock), 19% (second harmonic), 31% (third harmonic) and 9% (alternating).

- quote: Doing it to one mode alone moves the answer by one position in 5% of states (short clock), 19% (second harmonic), 31% (third harmonic) and 9% (alternating).
- problem: Two sources differ: e39 gives 5.4%, 19.3%, 31.2%, 8.8%; t1_A (d6_functional.txt part C) gives 4.7%, 13.4%, 23.3%, 8.6%. The condition that explains it: e39 pools in the 14.4% of states in which the position one step older than the runner-up is the maximum's own position, and d6 leaves them out. My split of e39's computation: where p_S − 1 is not the maximum 4.7%, 13.4%, 23.4%, 8.5%; where it is the maximum 9.8%, 54.4%, 76.9%, 10.7%. A damaged tape sends the answer to the maximum anyway (after an h2-only or h3-only change the maximum is named in 19–20% of all states), so the pooled 19% and 31% overstate how often one mode shifts the answer. The same pooling explains 90% (e39: 0.897) against 89% (t1_A: 0.888); the rate is 0.958 where the target is the maximum. Also "of quiet final states" in the sentence before should read "of the 87.5% of quiet final states in which the runner-up is not the first input" (215,311 of 246,204).
- fix: Quote the rates for states where the older position is not the maximum: 5%, 13%, 23%, 9% for one mode, 89% for all four (96% where the older position is the maximum's). State the restriction a_S ≤ 8.
- source: hide/outputs/e39_tape_checks.txt part 1; hide/t1_decoding/d6_functional.txt parts B, C; hide/tr_numbers/n1_checks.txt part 2

### [moderate] explains 80% of the tape's variance.

- quote: explains 80% of the tape's variance.
- problem: The population is not stated and differs from the rest of the write-up. 0.802 is on quiet states of steps 3–9 pooled (d9_encoding_continue.txt). On quiet final states the same table explains 0.650, and ages alone 0.586 (d8_encoding.txt). As written it contradicts section 3, where holding the maximum's and runner-up's values and positions fixed (the ceiling for any function of them at t = 9) explains 75%. The next number, "86–92%" for adding the third, is yet another quantity: tv_F's share of each tape mode's score piece at t = 9, for which the top-two version is 70–78%.
- fix: Give matched pairs. Tape coordinates, steps 3–9 pooled: 80% with equation (8), 92% with the third added (t1_A). Tape coordinates at t = 9: 65% and 81% (t1_A, d8), against ceilings of 75% and 92% from section 3. Per-mode score pieces at t = 9: 70–78% and 86–92% (t1_F, tv_F).
- source: hide/t1_decoding/d9_encoding_continue.txt line 2; hide/t1_decoding/d8_encoding.txt; hide/notes/tv_F_unit.md verdict 7; hide/outputs/e40_tape_resampling.txt

### [moderate] it gives a final accuracy of 0.947–0.961, against 0.947–0.965 untouched.

- quote: it gives a final accuracy of 0.947–0.961, against 0.947–0.965 untouched.
- problem: The numbers are right (E3 for t = 3..9: 0.947, 0.949, 0.951, 0.953, 0.957, 0.961, 0.954; untouched 0.947 … 0.963), but the metric switches from "answers changed", used everywhere else, to accuracy, which hides compensating changes. The same output gives the agreement with the untouched run's answer: 0.984, 0.977, 0.970, 0.959, 0.954, 0.949, 0.934. So equation (8) changes 1.6–6.6% of final answers: 4.1% and 5.1% at steps 6 and 8, 6.6% at t = 9. tv_F's top-two fit agrees (3.9% and 5.3% at steps 6 and 8). The next sentence's "3–4%" for adding the third therefore compares with 4–5% for equation (8). t1_A's caveat is also dropped: when the maximum or runner-up changes after the replacement, accuracy is 0.925–0.935 against 0.947–0.964.
- fix: "Put in place of the real tape and the run continued, it changes 1.6–6.6% of final answers (4–5% at steps 6 and 8; accuracy 0.947–0.961 against 0.947–0.965). Adding the third lowers this to 3–4% at steps 6 and 8."
- source: hide/t1_decoding/d9_encoding_continue.txt (values in brackets); hide/notes/t1_A_decode.md claim 3 caveats; hide/notes/tv_F_unit.md verdict 7

### [moderate] u_5 \approx 19\,\big(x_p - \Theta\big)_+ , \tag{7}

- quote: u_5 \approx 19\,\big(x_p - \Theta\big)_+ , \tag{7}
- problem: 19 is attached to the wrong quantity. The slope of unit 5's pulse in x_p after an input below the runner-up is 18.0 (t1_C 17.9–18.2; tv_C 17.9–18.1; examples in d1_single_input.txt part 5; my finite difference on 97,444 natural cases: median 18.01, 10%–90% 17.94–18.13). t1_E's g = 19.1 is the slope of the amplitude A, defined as the alt coordinate on a pattern normalised to k_alt = 1 (d1_single_input.py section 4), not of u_5. With k_m = ℓ_m·W[o,5], "the pattern that unit 5's pulse writes", k_alt = 1.094, so the two normalisations differ by 6–9%. The "four numbers k" are never given.
- fix: Either u_5 ≈ 18.0 (x_p − Θ)_+ with k_m = ℓ_m·W[o,5] = (1.09, 0.60∠−146°, 0.87∠−85°, 0.94∠−53°), or keep 19 and call the amplitude A (the change of ζ_alt at age 2) with k normalised to k_alt = 1: (1, 0.55∠−146°, 0.80∠−85°, 0.85∠−53°).
- source: hide/t1_dictionary/d1_single_input.py and .txt (parts 4, 5); hide/notes/t1_C_writes.md claim 7; hide/notes/tv_C_writes.md verdict 7; hide/tr_numbers/n1_checks.txt part 1

### [moderate] | $M_t$ ($R^2$) | — | 0.45 | 0.996 | 0 |

- quote: | $M_t$ ($R^2$) | — | 0.45 | 0.996 | 0 |
- problem: The row is attached to the wrong condition. The table's stated procedure is decoding from "the seven tape coordinates with the scale removed (divided by their own length)", from which M_t cannot be decoded by construction. 0.448 and 0.996 come from the raw coordinates with a homogeneous decoder |c|·g(c/|c|) (d1_headline.txt, block "VALUES from raw coordinates (not scale-free)"). The conclusions drawn from it, "The scale $M_t$ is not in the tape" (section 4) and "$M_t$ cannot be read from the tape" (section 7), are stronger than R² = 0.45. From the same source: raw S from the tape 0.77; given the two ages, a per-class linear fit on the raw tape coordinates gives M 0.75 and S 0.86 (d10_structure.txt part B, steps 3–9 pooled).
- fix: Note under the table that this row uses the raw coordinates. Reword to "M_t is read poorly from the tape (R² 0.45; 0.75 once the two ages are known) and almost exactly from the rest (0.996)".
- source: hide/t1_decoding/d1_headline.txt lines 24–31; hide/t1_decoding/d10_structure.txt part B

### [moderate] One quiet step multiplies each tape coordinate by its eigenvalue $\lambda_m$.

- quote: One quiet step multiplies each tape coordinate by its eigenvalue $\lambda_m$.
- problem: Stated as a fact (also "which is what one quiet step does" in item 4 of section 1), but the sources measured otherwise, and "quiet step" is not defined. t1_E claim 6 and tv_E, on consecutive quiet states at t = 5..8: pure multiplication misses c(t+1) by a median 9.4–9.5% of its length (90th percentile 42–43%). It is exact, apart from the new input's direct and pulse writes, on 47% of steps; on 44% one wave unit is clipped (median error 14%), mostly when the maximum is 4 or 5 steps old.
- fix: "A resting step (no unit clipped, no new input) multiplies each tape coordinate by its eigenvalue. Real steps between quiet states do this only approximately: median deviation 9% of the tape, exact up to the new input's own write on 47% of steps."
- source: hide/notes/t1_E_dictionary.md claim 6; hide/notes/tv_E_dictionary.md verdict 6; hide/tv_E_dictionary/v4_more.txt (c1)

### [moderate] but the network never names the tape's maximum after a transplant.

- quote: but the network never names the tape's maximum after a transplant.
- problem: "Never" contradicts the numbers. For the present answer the tape's maximum is named in 1.8% (t = 9) and 0.9% (t = 6) (t1_D claim 6). After a later new maximum, which is the case the sentence leads into, the hybrid names the tape's old maximum in 18.4% (new maximum at step 7) and 19.5% (at step 9), against 43.1% and 37.6% for the rest's (tv_D: 18.4%, 19.4%; 1–35% by the donor's a_M). tv_F: a foreign tape changes 39–52% of answers when the old maximum should be named.
- fix: "the network rarely names the tape's maximum: 1–2% as the present answer; after a later new maximum 18–19%, against 38–43% for the rest's maximum and 38% neither."
- source: hide/notes/t1_D_transplant.md claim 6; hide/notes/tv_D_transplant.md verdict 6; hide/notes/tv_F_unit.md verdict 6

### [moderate] **At earlier steps the numbers are better,** because later inputs can still repair the answer: over all quiet states of steps 3 to 9, the contenders explain 98.

- quote: **At earlier steps the numbers are better,** because later inputs can still repair the answer: over all quiet states of steps 3 to 9, the contenders explain 98.6% and their transplant changes 2.3% of final answers.
- problem: Only one of the two numbers is better. 98.6% (t1_B, FU 0.014) is not better than the 98.7% at t = 9; t1_B claim 8 has FU 0.010–0.014 at every step, so the variance share does not depend on the step and later inputs do not explain it. The pooled 98.6% is also the unstable figure: t1_B reports 0.012–0.036 unexplained across six samples (96.4–98.8% explained), because of states with small M_t, and 0.007 (99.3%) on the 96% of states with M_t > 0.5. Its denominator is the variance over all quiet states of steps 3–9, not the one defined above the table. 2.3% is right (2.29%) and includes t = 9.
- fix: "At earlier steps fewer answers change, because later inputs can still repair them: 2.3% over all quiet states of steps 3 to 9. The variance explained is the same at every step (98.6–99.0%)."
- source: hide/notes/t1_B_sufficiency.md claims 2, 4, 8; hide/t1_resampling/s5_final.txt

### [moderate] It is the single most useful quantity to add to the first two.

- quote: It is the single most useful quantity to add to the first two.
- problem: True for variance only (93% against 92% for the third largest; t1_B 0.049 against 0.058 unexplained). The table's own last column says the opposite for the answer: 8.1% changed with the displaced runner-up against 7.2% with the three largest (t1_B at t = 9: 8.21%).
- fix: "In variance it is the single most useful quantity to add to the first two; for the answer the third largest does slightly better (7.2% against 8.1%)."
- source: hide/outputs/e40_tape_resampling.txt; hide/notes/t1_B_sufficiency.md claim 3

### [minor] 61% of final states are quiet.

- quote: 61% of final states are quiet.
- problem: The share is 61.6%: 246,204 of 400,000 = 0.6155 (e39); 0.615 (t1_A), 0.616 (tv_C), 0.619 (e40).
- fix: 62%.
- source: hide/outputs/e39_tape_checks.txt line 1; hide/tr_numbers/n1_checks.txt part 1

### [minor] The *displaced runner-up* is the largest input that arrived before the younger of maximum and runner-up.

- quote: The *displaced runner-up* is the largest input that arrived before the younger of maximum and runner-up.
- problem: Read literally this is the older of the maximum and the runner-up itself. e40 takes the largest input other than those two that arrived before the younger of them (it exists in 96.5% of quiet final states, hence 2.96 inputs kept). Related omission in the transplant definition of section 2: in e40 and t1_B the donor's tape is rescaled by M_recipient/M_donor, which matters for the rows "nothing" and "positions … not their values".
- fix: "the largest input, other than the maximum and the runner-up, that arrived before the younger of the two (it was the runner-up until then; it exists in 96.5% of quiet final states)". Add the rescaling to the transplant definition.
- source: hide/e40_tape_resampling.py lines 55–62, 94; hide/outputs/e40_tape_resampling.txt line 2

### [minor] This is what we ran into: one curve for all entries explained 10% of the variance, and a separate curve for each arrangement of the three ages explained 64–77%.

- quote: This is what we ran into: one curve for all entries explained 10% of the variance, and a separate curve for each arrangement of the three ages explained 64–77%.
- problem: The source is tape.md / e38, which is not in the table of section 9 ("one run, not checked by anyone else"). 0.10 and 0.64 are right; 0.77 is not for the three ages alone but for curves that also depend on S_t/M_t in three bins. Population: 3.28 million entries below the runner-up at steps 4–9 (not final states), median curves fitted and scored on the same entries.
- fix: "… a separate curve for each arrangement of the three ages explained 64%, and 77% when the curve also depends on S_t/M_t (entries below the runner-up at steps 4 to 9; hide/outputs/e38_tape_fixed_triple.txt, not independently checked)."
- source: hide/outputs/e38_tape_fixed_triple.txt part C; tape.md lines 170–180

### [minor] (For an entry of age 2 the transient mode still holds 18–22 of the 72.)

- quote: (For an entry of age 2 the transient mode still holds 18–22 of the 72.)
- problem: 18–22 is the slope of the whole rest piece at age 2 in two seeds (17.7 and 22.4). The transient mode's share was measured once: 19.6, with runner 3.0. "The 72" is then the full score's slope at age 2 (73.4 and 71.4); the tape piece's slope there is 55.6 and 49.0, so equation (6) with b = 72 does not hold for age-2 entries. At age 3 the rest has 2–4.
- fix: "For an entry of age 2 the tape piece's slope is only 49–56; the rest holds 18–22 of the full 71–73, almost all of it in the transient mode (19.6 in the one seed where it was split)."
- source: hide/notes/tv_F_unit.md verdict 2 and attack "Split of the comparison slope"

### [minor] Its median is $0.74$ of the runner-up at that time, with a range of 0.45 to 0.85.

- quote: Its median is $0.74$ of the runner-up at that time, with a range of 0.45 to 0.85.
- problem: 0.45–0.85 is the 10%–90% range over 100,940 random prefixes, not the range. Outside it: unit 5 never fires below the runner-up in 1.2% of prefixes and already fires at −0.5 S in 1.7%. The median depends on S/M: 0.62 (10%–90%: 0.00–0.82) for S/M < 0.4, 0.78 for S/M > 0.7.
- fix: "… with a 10%–90% range of 0.45 to 0.85 (median 0.62 when the runner-up is below 0.4 of the maximum)."
- source: hide/tv_E_dictionary/v4_more.txt part (b); hide/notes/tv_E_dictionary.md verdict 1

### [minor] The rule holds for young writes: it describes 98%, 95%, 92% of the contribution at ages 2, 3, 4 and fails from age 6.

- quote: The rule holds for young writes: it describes 98%, 95%, 92% of the contribution at ages 2, 3, 4 and fails from age 6.
- problem: Conditions are missing. These are uncentred R² values (0.983, 0.946, 0.918) with unit 5's real pulse as amplitude and with the direct write (ℓ_m·w[o]) x_p λ^a added, a term equation (7) does not contain; equation (7) alone gives 0.982, 0.945, 0.914. The cases are late inputs between 0.5 S and S after which unit 5 fired (26,723 of 58,434); contenders between 0.75 S and 0.8 S fire unit 5 in only 58%. Single cases scatter: error median 7%, 11%, 19% and 90th percentile 27%, 45%, 56% at ages 2, 3, 4. Age 5 is in between (0.81). With a named threshold Θ = 0.75 S the same form gives R² 0.57 and a median error of 57%.
- fix: Add: "(uncentred R², with unit 5's measured pulse as amplitude; error for a single write: median 7–19%, 90th percentile 27–56%; 81% at age 5. With Θ = 0.75 S put in for the pulse, the median error is 57%.)"
- source: hide/tv_E_dictionary/v5_entry_in_random_states.txt; hide/notes/tv_E_dictionary.md verdict 1

### [minor] These writes are 3.5% of the tape's variance in quiet final states.

- quote: These writes are 3.5% of the tape's variance in quiet final states.
- problem: 3.5% is 1 − R² (0.965; t1_E 0.966) when unit 5's writes of all inputs below the runner-up of their time are dropped. That class is wider than the one this section defines (a contender that arrives after both the maximum and the runner-up). A second source uses another metric and gets less: t1_C's covariance share in the old tape entries is 1.2% for inputs within (0.7 S, S] at arrival, plus 0.4% for positive inputs further below.
- fix: "Unit 5's writes of all inputs below the runner-up of their time are 3.5% of the tape's variance, so the late contenders are at most that (1–2% by the accounting of section 6.4)."
- source: hide/tv_E_dictionary/v2_random.txt line 12; hide/notes/t1_E_dictionary.md claim 2; hide/notes/t1_C_writes.md claim 3

### [minor] that simpler form loses 1 to 10 points of accuracy.

- quote: that simpler form loses 1 to 10 points of accuracy.
- problem: "1 to 10" is t1_A's range over both simpler forms it tried. The form named here, two patterns that turn (FREE2), gives 0.931, 0.931, 0.939, 0.931, 0.918, 0.909, 0.872 for t = 3..9 against 0.947 … 0.954 for equation (8): a loss of 1.2 to 8.2 points (1.6 to 9.1 against the untouched network). The additive form loses 2.0–9.4 points, or 0–4.3 when fitted per order of arrival.
- fix: "that simpler form loses 1 to 8 points of accuracy against equation (8), most at the last steps."
- source: hide/t1_decoding/d10_structure.txt part A

### [minor] where the network is wrong, the best description reproduces its wrong choice in 3–12% of cases.

- quote: where the network is wrong, the best description reproduces its wrong choice in 3–12% of cases.
- problem: The range is over three descriptions, not "the best" one: 3.0% (fit on the top two and their ages), 11.5% (top three), 11.8% (top three plus the two newest inputs). Condition: substitution at the readout at t = 9, in the 2.7% of states where the network's top old entry is not the runner-up.
- fix: "… the descriptions reproduce its wrong choice in 3% (top two) to 12% (top three) of cases."
- source: hide/notes/tv_F_unit.md verdict 7 and attack "Circularity control for the tape-contents substitution"

### [minor] In the transplants, 38–64% of hybrid states have a slightly negative activation, which the network cannot produce. Clipping them at zero changes the rates by at

- quote: In the transplants, 38–64% of hybrid states have a slightly negative activation, which the network cannot produce. Clipping them at zero changes the rates by at most 5 points and no conclusion.
- problem: 38% and 64% are one pair kind (runner-up moved) at t = 9 and t = 6. Over the transplants quoted in the write-up the share is 26–75% (t1_D claim 9; e40 26–39%; e39 29–47%; tv_F 31–65%). "At most 5 points": tv_D finds 5.4 points at t = 7 (93.4% to 88.0%), one of the "92–94% at steps 5 to 8" quoted in section 5, and 8–9.5 points for unrelated donors at t = 6. "Slightly": median −0.84 M against activations of 10–12 M rms, but one in ten affected hybrids is below −3.15 M.
- fix: "26–75% of hybrid states, depending on the test, have a negative activation (median −0.84 M_t, against 10–12 M_t rms). Clipping changes the quoted rates by at most 5.4 points and no conclusion."
- source: hide/notes/tv_D_transplant.md verdict 9; hide/notes/t1_D_transplant.md claim 9; hide/outputs/e40_tape_resampling.txt; hide/outputs/e39_tape_checks.txt

### [minor] it is followed in 74% of cases, and in 4% when the maximum is nine steps old.

- quote: it is followed in 74% of cases, and in 4% when the maximum is nine steps old.
- problem: 74% holds only for a maximum at most seven steps old (t1_D 74.0%, tv_D 74.3%); for eight steps it is 21–22%, which is left out. All at t = 9.
- fix: "it is followed in 74% of cases when the maximum is at most seven steps old, 21% at eight and 4% at nine (last step)."
- source: hide/notes/t1_D_transplant.md claim 1 caveats; hide/notes/tv_D_transplant.md verdict 1

### [minor] ($f$ is 0.14 to 0.33 depending on the ages). For the maximum's value $f = 0.03$.

- quote: ($f$ is 0.14 to 0.33 depending on the ages). For the maximum's value $f = 0.03$.
- problem: The numbers are right, but the conditions are missing: transplant at t = 6, later input at step 7, half-point by interpolation on a grid of 0.05. t1_D gives 0.02 for the maximum and tv_D 0.03; same measurement, grid resolution. tv_D's exception is dropped: f = 0.13–0.14 for the maximum's value when the maximum is the first input (a_M = 6 at t = 6). The two signs of the change can differ by 0.10.
- fix: Add "(transplant at step 6, later input at step 7)" and "0.02–0.03, but 0.13–0.14 when the maximum is the first input".
- source: hide/notes/tv_D_transplant.md verdict 5; hide/notes/t1_D_transplant.md claim 5

### [minor] (0.82 once the two ages are known)

- quote: (0.82 once the two ages are known)
- problem: 0.817 is a per-class affine (linear) fit on the tape direction over quiet states of steps 3–9 pooled (d10_structure.txt part B). It is neither the flexible decoder nor the 246,000 quiet final states that the table and the sentence are about.
- fix: "(0.82 with a linear fit per pair of ages, quiet states of steps 3 to 9)".
- source: hide/t1_decoding/d10_structure.txt part B

### [minor] | is the input of a given age within $0.1\,M_t$ of the runner-up? (area under the ROC curve) | 0.87–0.95 | 0.96–0.98 | 0.71–0.78 for ages 3 to 9 | 0.5 |

- quote: | is the input of a given age within $0.1\,M_t$ of the runner-up? (area under the ROC curve) | 0.87–0.95 | 0.96–0.98 | 0.71–0.78 for ages 3 to 9 | 0.5 |
- problem: The numbers are right, but the omitted age-2 value changes the reading of "Near ties are marked": at age 2 the rest reads it almost as well as the tape (0.946 flexible, 0.888 linear, against 0.974 and 0.946 from the tape). The states are those in which that input is neither the maximum nor the runner-up, so "within" means within 0.1 M below S.
- fix: Add "(0.95 at age 2)" in the rest column and "below" in the row label.
- source: hide/t1_decoding/d2_per_age.txt

### [minor] Negative inputs and inputs far below the runner-up leave only a faint trace, which the rest of the state cancels.

- quote: Negative inputs and inputs far below the runner-up leave only a faint trace, which the rest of the state cancels.
- problem: Section 7 and the sources say the cancellation is partial: redrawing the non-contenders changes the tape piece by 3.6 M, the rest piece by 3.0 M and the full score still by 1.8 M (correlation −0.86). That is half in amplitude and three quarters in variance. tv_D: the residual costs 2.3 points of accuracy at t = 9 ("weakly read at t = 9, not read after further steps").
- fix: "… which the rest of the state cancels by half (3.6 M_t in the tape piece, 1.8 M_t in the full score)."
- source: hide/outputs/e40_tape_resampling.txt last line; hide/notes/t1_B_sufficiency.md claim 5; hide/notes/tv_D_transplant.md verdict 7

### [minor] "the tape does not contain the runner-up's position on its own" was true only for linear readouts (a flexible decoder gets 95%).

- quote: "the tape does not contain the runner-up's position on its own" was true only for linear readouts (a flexible decoder gets 95%).
- problem: Internal inconsistency with the section 4 table, where a linear decoder reads the runner-up's age from the tape in 0.90. The low figure is the network's own readout pattern U applied to the tape piece (84%); fitted linear decoders get 0.90 (tv_F 0.902).
- fix: "… holds only for the network's own readout (84%); a fitted linear decoder gets 90% and a flexible one 95%."
- source: hide/notes/tv_F_unit.md verdict 9; section 4 table of tape_v2.md

### [minor] The agent checks of the other two (decoding and resampling, sections 3, 4 and 6.1) were interrupted when the machine went to sleep and are running again; I have

- quote: The agent checks of the other two (decoding and resampling, sections 3, 4 and 6.1) were interrupted when the machine went to sleep and are running again; I have recomputed their main numbers myself in the meantime.
- problem: The list of sections that rest on unverified arms is incomplete, and the table of section 9 gives decoding as "4, 6.1" only. From t1_A alone, with no agent check and no recomputation in e39: all of section 6.4's equation (8) numbers (80%, 0.947–0.961 against 0.947–0.965), "1 to 10 points" in section 8 item 1, and in section 4 the rows a_T, both ages (0.86), near-tie AUC, M_t, depth below the runner-up, plus "0.82", "34–51%" and the h3 phase statement in 6.1. tv_F supports equation (8) indirectly (top-two fit: 3.9% and 5.3% of answers changed at steps 6 and 8, 70–78% of variance at t = 9). e39 covers only the 90% test, the a_S, a_M and S/M decoding, and the short-clock phase; e40 covers the section 3 table and the cancellation numbers of section 7.
- fix: Add 6.4 (equation 8) and section 8 item 1 to the status line and to the decoding row of the section 9 table, and mark the table rows of section 4 that e39 did not recompute.
- source: hide/e39_tape_checks.py; hide/e40_tape_resampling.py; hide/notes/t1_A_decode.md

## Survived

- Section 2, eigenvalues of the four tape modes: −0.928, 0.735 at 42.99°, 0.937 at 83.28°, 0.837 at 124.78° (recomputed from modes.py; matches the tape_common.py docstring).
- Section 2, contenders: definition (3) is the one coded in e40 and used by tv_E. 3.6 per quiet final state (3.56 in e40, tv_E and my run); 3.0 of 7.8 over steps 3–9 (t1_B: 3.03 of 7.81). "Maximum and runner-up are always contenders" holds (asserted on 74,238 quiet final states).
- Section 3, setup: 37,138 quiet final states, 4 redraws, variance explained as defined (e40).
- Section 3, table: all nine rows match e40 in all three columns (0/0.001/0.873; 0.012/0.872; 0.684/0.166; 2/0.752/0.114; 2.96/0.928/0.081; 3/0.916/0.072; 4/0.971/0.047; 3.56/0.987/0.047; 5.03/0.994/0.029). t1_B at t = 9 agrees on answers changed (87.4, 11.5, 8.2, 4.8, 3.0%), and tv_E's "redraw all" column agrees on both.
- Section 3: "68%" and "1%" (e40). t1_B's 69% and 8% are over steps 3–9 with the step held fixed, which explains the difference for "all values".
- Section 3: "0.6%" for redrawing negative inputs (e40 0.994; also section 7).
- Section 3: rates 20% and 2.5% by the runner-up's lead over the third (e40 0.197 and 0.025; my run 0.198 and 0.024). The lead uses T clipped at zero. t1_B's 11.8% and about 1% are over steps 3–9, which explains the difference.
- Section 3: 2.3% of final answers changed over steps 3–9 (t1_B 2.29%).
- Section 4, a_S row: 0.90 / 0.95 / 0.61–0.65 / 0.13 (t1_A 0.900, 0.949, 0.648, 0.126; e39 0.902, 0.946, 0.605, 0.128).
- Section 4, a_M row: 0.35 / 0.88–0.89 / 0.91 / 0.12 (t1_A 0.345, 0.893, 0.909, 0.124; e39 0.345, 0.881, 0.915, 0.127).
- Section 4, both ages: 0.86 against 0.02 (t1_A kNN 0.862, majority 0.019). a_T row: 0.12 / 0.54 / 0.34 / 0.12 (0.119, 0.536, 0.344, 0.124).
- Section 4, near-tie AUC: 0.87–0.95 linear, 0.96–0.98 flexible, rest 0.71–0.78 for ages 3–9 (d2_per_age.txt).
- Section 4, S/M row: 0.00 / 0.52–0.56 / 0.94–0.95 (t1_A 0.002, 0.563, 0.953; e39 0.520, 0.941). Depth row: 0.14–0.24 / 0.53–0.69 / 0.42–0.54 (d2_per_age.txt).
- Section 4: 246,000 quiet final states, a quarter held out (246,144; 184,608 / 61,536).
- Section 5: 85% at the last step (t1_D and tv_D 85.4%), 92–94% at steps 5–8 (tv_D 92.7, 93.9, 93.4, 91.7), recipient's under 1% (at most 0.9%), 91–95% after one to five low inputs (91.4, 95.2, 92.5).
- Section 5: 4% when the maximum is nine steps old (3.8–4.0%); 75% against 86% at +0.02 M (75.5 / 85.7; tv_D 75.4 / 86.1); f = 0.24 pooled, 0.14–0.33 by configuration; f = 0.03 for the maximum (tv_D); 6% without the tape (5.6–5.7%).
- Section 6.1: 90% and 0.6% (e39 0.897 and 0.006, pooled over all states with a_S ≤ 8); phase offset 145°–168° (144.9–168.1) and concentration 0.82 (0.822); one phase alone 34–51% (kNN 0.514, 0.373, 0.341).
- Section 6.2: b = 71–73 (t1_F 71.6; tv_F 73.3 and 70.8), full score 74, rest about −1 at ages ≥ 4 (−1.1); 0.12 M and 84% for the tape piece alone, 0.039 M and 97% with the rest (t1_F 0.121, 83.9%, 0.039, 97.3%).
- Section 6.3: uncentred R² 0.98, 0.95, 0.92 at ages 2, 3, 4 and 0.51 / below 0 at ages 6 / 7 (tv_E v5); median threshold 0.74 (tv_E v4).
- Section 6.4: pair differs from the sum of the singles by about its own size (tv_E 1.00–1.02; 10%–90% 0.87–1.26; controlled sequences, filler 0).
- Section 6.4: 3–4% of final answers changed with the third added at step 6 or 8 (tv_F 3.1% and 4.4%); deletion 57–79% (56.5% and 78.9%); 86–92% (tv_F per-mode pieces 0.856–0.918).
- Section 6.4: 54% / 34% / 9% by time of writing (t1_C 0.533, 0.302 + 0.037, 0.090; tv_C 0.538, 0.340, 0.090). These are covariance shares in the tape scores of ages ≥ 2 on quiet final states.
- Section 7: 3.6 M, 3.0 M, 1.8 M and correlation −0.86 (e40 3.58, 3.03, 1.84, −0.86; t1_B 3.53, 3.03, 1.78, −0.86); R² 0.45 against 0.996 (d1_headline.txt, raw coordinates).
- Section 8: 56 pairs of ages; 16% of quiet final states with runner-up and third within 0.05 M (tv_E; tv_C 19,803 of 122,970; my run 16.1%); best of all 126 four-mode sets (t1_F, tv_F); uniform-input repeats (tv_D 83–93%; tv_E).
- Section 9: tapes of two real states with the same (a_M, a_S, S/M) differ by 0.6 of their size (tv_D median 0.59–0.61 at t = 9; 0.28–0.30 at t = 6); a flexible decoder gets 95% (tv_F 0.949–0.954).
- Internal consistency: 90% (section 1 item 4 and 6.1), 72 (section 1 item 5 and 6.2), 0.6% (sections 3 and 7), f = 0.03 (sections 5 and 7), R² 0.45 (sections 4 and 7), 3.6 contenders (section 2 and table), 4.7% (table and bullet) agree with each other.
- Section 1 item 2, "99% of its variance": rounding of 98.7% (e40, t = 9) and 98.6% (t1_B, pooled); 98.9–99.0% with the two newest inputs kept (tv_E, my run).

## Files

- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tr_numbers/n1_checks.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tr_numbers/n1_checks.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tr_numbers/n1_checks.err