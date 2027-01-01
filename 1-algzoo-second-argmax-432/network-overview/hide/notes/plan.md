# Whole-network report: working plan (Juniper's notes, not for Linda)

Started 2026-12-12 17:30. Report goes to `network-overview/report.md`; scripts and notes stay in `network-overview/hide/`.
Linda expects to look at it on Monday 2026-12-14.

## The assignment, in Linda's words (dictated 12-12 17:27, trimmed)

"Try to write up a report where you try to describe ... as much as we know, the entire network, how everything fits
together, drawing from everything. I've read some of the reports. I haven't read all of them. A lot of them are long
and badly written. ... ask Runner for their writing guidelines, and then try to write up a report, ... something like
mechanistic report type report ... here are all the parts, here is how we think they work together. I'll expect to get
around to look at it on Monday, so make it as good as you can before then, and including you can investigate side
questions. But picking good questions is hard. ... I don't really know how to advise you on research taste. I guess
that's something we can work on over time."

Her own picture of the parts (same message; she says it is not cleanly split):
- one mode records the current maximum (level);
- the runner mode "sort of records the runner-up, except it's a bit mixed with the max and the second and the previous
  runner-up";
- the main clock records when the max happened;
- "the rest of the modes of the non-pulse neurons that are keeping track of ... when the second max was, and that's
  the tape, and I don't really know how things are stored there";
- "there's a bit of a clock phase mixed in with other things".
She is "not sure exactly what should be included in the tape". Note: tape_v2.md's tape = alt, short, h2, h3 (4 modes);
"the rest of the modes" in her sense = those 4 plus trans and echo (the two fast modes). Say this explicitly in the report.

She corrected me: yesterday's work (12-11) was on the runner mode, not the tape. Do not call it tape work.

## Status

**12-12 18:05: first full draft of report.md exists** (written in one sitting from report_v2.md sections 1-10, the
CLAUDE.md digest of the other reports, spot-greps of tape_v2.md, quiet_predictions.md, mode-level/report.md,
probe_modes.txt, and my own handover.py / handover_law.py). Linted clean (mechanistic-report/hide/lint_report.py on a
temporary copy). Sent to Runner for a peer check at 18:06 (rerun the two scripts, summary vs body, Linda-stops).
**12-12 18:11: Runner's peer check applied** (tables 6-12 match; wording fixes; table 3 got a "what reads it" column;
robustness arm `handover.py robust` added; the three numbers Runner could not find are in report_v2.md sections 3.3,
4.1, 7 and 7.2). I read the whole report once from the top and fixed what I stopped at. Digest-only numbers were
opened in their sources and are right. The old open question 1 (bump's place from the weights) is answered: yes, with
level share + clock share, ages 3-9; misses of the real write are small old gaps, not partial comparator switching.
**12-12 18:45: second revision.** (a) A fresh agent read the report cold (30 points, half substantive: summary
numbers mislabelled or unhedged, an overclaim in 5.4, undefined "entry"/"part"/e); all worked in. (b) Before running
"rebuild the tape from the events" I looked in mechanistic-report/hide/notes/ and found it done on 11-23:
t1_C_writes.md (exact rule on the tape, split by causing input 53/34/9, thresholds as weighted means per age,
rebuild R2 0.925 with 7.2% answers changed). The report now credits it (end of 5.4, open question 2). LESSON: before
proposing an experiment, grep the hide/notes/ of the earlier investigations; the CLAUDE.md digest and tape_v2.md do
not carry everything. (c) Table 12 replaced by the pattern of equation 14 over the entries (hide/bump_shape.py): a
wave with its crest on the old maximum, e = 3..9. (d) New table 14, section 7 point 9 (hide/gate_sources.py): which
parts each threshold reads, by replacing one part's share inside the on/off decision only. Three predictions written
in its docstring failed (runner and tape matter for the comparator thresholds: 40% and 31% of answers; the clock
hardly matters for neuron 4). Backup of the report before this revision: hide/_report_before_1835.md.
Sent to Runner 18:42 for a rerun of the two new scripts and an attack on table 14's reading. Scripts frozen.
Still to do, in order:
- [x] Runner's reply on tables 12 and 14 (18:50: both scripts reproduce; keep table 14's ranking, not the reading of
      its percentages; three fixes). Applied 19:05 as hide/gate_sources2.py (donor rescaled to the recipient's maximum
      so far; random-direction reference; single-step version) and table 14 rewritten from it. gate_sources2 is
      checked by no one. gate_sources2_first_run.txt = the first run, with the reference isotropic over all 16
      neurons (overstates it for modes).
- [x] 19:08 sent Runner takes on formula_main_case.md sec 4.6 and eq 6b (v_juniper/generic_terms_check.py: a
      constant per cell does the work of pdf(S), S cdf(S); v_juniper/neuron5_feedback.py: neuron 5's terms in 6b are
      collinear with the kinks, and neuron 5 returns -0.403 per unit of the runner coordinate, weights only).
- [x] 19:09 two background agents: cold reader passes of formula_pareto_2.md and formula_main_case.md (Runner's
      request (c)). Both lists sent to Runner (19:16, 19:22) with the points I confirmed marked. Open from them, on
      my side: my prediction for eq 6b's kink coefficient of comparator 7 (kappa_7 + neuron 5's part = -6.78) is not
      confirmed (fitted -5.46, i.e. kappa_7 alone); asked Runner to refit with the true thresholds. Runner has adopted
      the constant-per-cell finding and will do the state check of neuron 5's feedback (-0.403) tomorrow.
- [ ] Summary shortened a little at 19:10 (points 3, 4, checks); still about 900 words by awk, long for Linda.
- [ ] The report is now about 10,300 words (was 7,300). Linda finds long reports hard; look for cuts (section 5.4
      is the longest), but do not drop terms or hedges.
- [ ] Open question 2's check: comparator thresholds from equation 10 in the earlier rebuild (w3_named_writes.py
      machinery in mechanistic-report/hide/t1_writes/), against the fitted table's 1.3%.
- [ ] Open question 1 (what sets the size of what the comparators add; are the errors the cases where it is small).
- [ ] Runner asked me to look at their takes 6 and 7 in formula_main_case.md (mech_formula.py; kink_cells per e), and
      I owe the reader pass on formula_pareto_2.md.
What the new measurement found (handover.txt, handover_law.txt): at an overtaking the old maximum's lead over the
old runner-up rises by 26.2 M at te, 25.7 of it in the four tape modes (short clock 17.4), 25.6 through the
comparator-off terms; sum_n l_k[n]|w_n| ~ 0 for every mode but echo, so the write is -(M_old - S_prev+) sum kappa rho_n(e);
its score bump is on the old maximum in 83% (94% for gaps > 0.2 M), from fitted rho 98-100%, clock share alone fails
at e = 3 only. A new runner-up's score: echo (age 0) -> neuron 5 (age 1) -> tape (age 2). Swap tests agree.

- [x] Runner's writing guidelines: received 12-12 17:48, copied below. Also linda-reader/profile.md (sections 1, 3,
      10, 13 first) and the rules in the project CLAUDE.md ("Writing reports for this project").
- [ ] Read the sources (sizes in bytes; the big ones section by section, not whole):
      mechanistic-report/report_v2.md 138k (the full account; sections listed in the project CLAUDE.md),
      mechanistic-report/tape_v2.md 32k (READ 12-12), tape_v2_suplement.md 15k, quiet_predictions.md 19k,
      mode-runner/report.md 53k, formula_M_(t-1)_S_t.md 36k (its "Meaning" part), formula_main_case.md 33k (READ),
      formula_pareto_2.md 33k (rewritten 12-12; also owed to Runner as a review), mode-level/report.md 6k,
      modes/report.md 5k, linear-probes-positive/report.md 25k, rotate/clock_probes.md 69k (tables; skim),
      w-out-analasys/report.md 8k, hide/probes-vs-modes/probe_modes.txt.
      The project CLAUDE.md "Findings so far" is a digest of all of them; check each claim I use against its source.
- [ ] Outline, then draft, then recompute every number I quote from the scripts' outputs, then a reader pass.
- [ ] Owed to Runner: reader pass on the rewritten formula_pareto_2.md (asked 12-12, "any time this weekend").

## What I already hold (from my own runs 12-10..12-12; files in mode-runner/hide/formula_search/v_juniper/)

- Runner coordinate, main case: zeta ~ 0.9735^a_new (2.1 M_t + 6.9 [p S_t + (1-p) S_prev+]), p(e, kind) table in
  formula_main_case.md eq. 1 (0.87%, 16 numbers; best possible 0.51%).
- Event write, exact: comparator piece = sum_n kappa_n (x - theta_n)_+, kappa = +1.41, -0.20, -5.38, +4.10 for
  neurons 1, 6, 7, 8; theta_n = W_hh[n,:] h_(te-1)/|w_n| sits at a fraction rho_n(e) between S_prev+ and the old
  maximum (thresholds_at_event.txt). rho_n(e) = c_n + clock share; the clock share follows from neuron 4's launch
  (z = 0.995 M_old in w_4 units one step after arrival) turned by the clock eigenvalue (threshold_law_check.txt;
  Runner's threshold_law.py, clock_footprint.py). Measured amplitude decays about 0.97 per step, not 0.951, and the
  first step is 36 deg (mechanistic report's clock law).
- Second write two steps after the event through neuron 5, reading comparators 7, 8 that stayed on: +1.33 and +1.78
  on x (neuron5_channel.txt). A new maximum: neuron 4 writes 1.00 (x - theta_4) at t_e+1, neuron 5 +2.05 at t_e+2,
  wave neurons off -0.8.
- The comparison value x* (smallest next input named as the answer): = S_t, coefficients (-0.03, 1.04, 0.00) on
  (M_t, S_t, S_prev+) in every cell; median 0-5% of the band below S_t, more after an overtaking at e = 1, 5, 6
  (comparison_value.txt). Changing zeta_runner alone moves it (repair_runner_u50.txt). Split by mode within one
  on/off pattern: runner part ~ S_t + 0.2-0.3 M_t, level part removes the M_t, and at e = 5 the tape modes carry
  0.6 (S_t - S_prev+) (comparison_value_by_mode.txt). One seed, one pattern per cell, a_new = 2.
- Special cases (event 0-1 steps ago): coefficient of each value = level + clock cosine in the older input's age,
  phase 2.8 steps, opposite signs for current and previous runner-up (level_plus_cosine.txt; formula_pareto_2.md).

## Candidate side questions (pick few; each must change what the report can say)

1. One map of "who holds what" in mode-pulse coordinates: for each of M_t, S_t, S_prev, the ages a_M, a_S, the newest
   input: which coordinates carry it, by the same functional test for all (conditional resampling or transplant),
   so the overview table is measured in one way and not stitched from reports with different measures.
2. The tie point between two old inputs (my proposal 1 to Linda, 12-12): the old-input analogue of x*.
3. A write rule for the tape modes, same identity as for the runner coordinate (sum_n kappa_n^(mode) (x - theta_n)_+
   plus neuron 5's k_m of tape_v2 eq. 8).
4. Does the comparison value x* split the same way at other a_new and patterns (the caveat on my 12-11 result)?

## Runner's writing guidelines (received 12-12 17:48, Runner's words trimmed)

1. Summary: her model is the Summary of mode-runner/formula_pareto.md, "the first Claude report I got where the
   summary or introduction was good". About five short numbered points, each one claim with its numbers, bold lead
   sentence. formula_pareto_2.md's first summary failed (770 words, 7 points, coined words, ordered by interest, a
   dropped term): "too much text. And no equations."
2. Main equation near the top of the summary, with EVERY term. Shorten a term ("plus about 2 M_t"), never omit it.
   A hedge in the body travels into the summary.
3. Order by what supports what, not by what is most interesting (point 1 must not need point 2).
4. Define every term and symbol before first use, in the same document, near where it is used; define only what the
   report uses. A summary may define inline in one clause.
5. No coined labels or letters without their word ("the write", f_M, R failed; S_prev "is great"). Self-describing
   compounds of words she already uses ("mode pulse coordinates"). One word for one thing ("gap"; "coefficient" for
   formula numbers, "weights" for the network).
6. A method needs its equation, an example and why it matters, in the report itself.
7. A table: say before it what claim it tests, which rows are benchmarks and which are tests; best possible first
   row; define every quantity in the section where the table is.
8. Each comparison names its direction and its baseline.
9. Display equations, one row per term for multi-term ones (aligned); bullets around display equations are fine.
   mechanistic-report/hide/lint_report.py checks dollar balance and display equations alone on their line (an
   indented $$ inside a list item is flagged).
10. "Open questions" as a title works. Numbered results incl. unresolved ones stated as results; a short "Checks
    done" paragraph near the top in her terms (exact conditional resampling, blind re-derivation, mutation checks);
    each open question with the check that would decide it and what each reading predicts for that check.
11. One-sentence answers to "what does this symbol mean". Chat: no LaTeX.
12. Before she reads: a peer recompute from the outputs plus summary-vs-body term by term. Runner offered to read a
    draft as a peer.
Runner on sources: report_v2.md is the readable rewrite ("she prefers it to report.md but still found it hard").
Runner's unverified items to flag as such: the lin1/lin1p and single-age searches.

## Writing rules gathered so far (before Runner's list)

- Define every term and symbol in this report, before first use, in the section that uses it; a pointer to another
  report is not a definition. Letter must match the word (n for neuron, N for non-pulse; she suggested T for third).
- Fewest symbols; write expressions out. No coined labels ("the write" lost her; "readings still live" lost her).
- Summary: short, with the main equation, ordered by what supports what; never drop a term or a hedge the body has.
- "neurons", not "units". Ages count back from the current step; say so.
- Each table: say what a row is and what claim it tests; reference row (best possible) first. Colour-code score tables.
- Equations as numbered display LaTeX, one row per term when long; bullets with display equations inside are fine.
- Say where each number comes from and what it is a number of (which states, which part).
- File references with enough path to be unambiguous; never send her to hide/ for content.
- A definition signals the thing matters later: define only what is used.
- Checks done near the top; open questions as "Open questions", each with the explanations that fit and the check.
- Label guesses in words ("My guess:"), not with tags that vanish when rendered.

## Pending edits to report.md after Linda's reading of 12-14 (do not apply while she reads, unless she says now)

From her comments (all in linda-reader/hide/feedback.jsonl, 12-14):
- [ ] Equation 5 and the level line of equation 1: write M_(t-1)^+ instead of max(M_(t-1), 0); same wherever max(., 0) is a positive part.
- [ ] "one step later": remove wherever it only restates the recurrence (table 3 done 16:34; check the rest).
- [ ] One claim per paragraph (she split the first paragraph of section 2 herself).
- [ ] Remind her about further feedback on the summary once she has finished.
- [ ] Sources table rows that say "(table 3)" for evidence now sit in the list under table 3.

From Runner's check of table 3 (ALL APPLIED to table 3 at 16:44 at Linda's request; 16:42; hide/table3_check.py/.txt, Runner's, one seed; cut-offs: 0.10 of the
variance of a step's change or of a pre-activation; 5% of answers for the scores):
- [ ] level, read by: drop neuron 5 (-0.05); add neuron 9 (0.30 of its pre-activation) and the scores (8%).
- [ ] clock, reads from: add the comparators the input switches off (0.17); keep neuron 9 (0.51 of the clock's change
      on the steps after it fires, about 0 over all steps). Read by: add the scores (7%, marginal).
- [ ] tape, reads from: neuron 5 first (0.34-0.73 by mode), neuron 4 (0.27-0.38), comparators mainly through the
      short clock (0.39); other non-pulse neurons switching off take back 0.06-0.20.
- [ ] echo, read by: add neuron 9 (0.64 of its pre-activation).
- [ ] neuron 4, reads from: drop "neuron 4 itself" (0.03-0.05); read by: add neuron 5 (0.78 of neuron 5's
      pre-activation variance when it fires, W[5,4] = +1.19).
- [ ] neuron 5, reads from: drop "level, for theta_5" (-0.05).
- [ ] neuron 9: reads-from claim holds on data (fires in 97.4% of steps after comparators 7 and 8 were both off; in
      mode terms it compares the echo, 0.64, with the level, 0.30); read by: drop the scores (1%); clock stays; the
      alternating tape mode could be added (0.31 on those steps).
- [ ] Say what "read by" means for thresholds: table 14's cells for level/runner/clock/tape in the comparators are all
      below the random-direction reference.
- [ ] runner, what it holds: say "in the main case" and keep the factor 0.9735^(steps since the event).

## 12-15: Linda's reading paused; my open question (her instruction 12-15 14:57: "pick one of the open questions to investigate, and tell Runner to do the same")

State at 15:00 on 12-15:
- Linda has read the Summary and sections 1-3 of report.md (12-14). All her comments are in linda-reader/hide/feedback.jsonl
  (lines of 12-14). Her rule: answer questions, do NOT edit the report while she reads; collect edits and apply after.
  Applied since: table 3 redone twice at her request (16:34, 16:44, the second from Runner's hide/table3_check.txt);
  M_(t-1)^+ in equations 1, 5 and section 7 point 2 (12-15). Still owed to her: a reminder about summary feedback when
  she has finished the report.
- Runner has the general writing comments (sent 12-15 14:58) and was asked to pick an open question too.
- research_ideas.md holds the open questions; item 1 (a)-(c) is mine.

MY QUESTION: neurons 0 and 15 (the two of the nine other non-pulse neurons whose ReLU matters: accuracy 0.953 -> 0.764
and 0.881 with the identity in place of the ReLU, relu-identity/relu_identity.txt, Runner's).
For each: (a) what its pre-activation reads (split by part of h_(t-1) and by single neuron; it has almost no input
weight), i.e. what is compared with what; (b) where it switches off, as a function of the ages of maximum and
runner-up (share of states off, by (a_M, a_S)); a law for the pre-activation in terms of M, S and ages if one exists;
(c) what its switching off adds to each mode (l_k[n] times the clipped amount, equation 13) and to the scores (which
entry it raises or lowers), per unit of the clipped amount; (d) the functional reading: which answers go wrong with the
identity (relu-identity/relu_identity_mistakes.txt has this by ages; read it first).
Write predictions in the script docstrings before running. Put work in 1-algzoo-second-argmax-432/relu-neurons-0-15/
(report.md at the top, scripts and outputs in hide/). Read first: report_v2.md section 8.1 (wave neurons: neuron 0
near zero at maximum age 2; neuron 15 high at age 7) and mechanistic-report/hide/notes/ (grep for 'unit 0', 'unit 15',
'neuron 0') so nothing already measured is called new. Report to Linda in a short text message, by voice rules:
answer first, under about 30 s of reading.

State at 15:17 on 12-15: DONE, first pass. 1-algzoo-second-argmax-432/relu-neurons-0-15/report.md (lints clean, about 3,500
words with tables) and five scripts in its hide/ (when_off, clip_effect, neuron0_sweep, neuron15_changed, leak), outputs
.txt at the top. Project CLAUDE.md has a bullet with the numbers. Runner picked item 3 of research_ideas.md and finished
it (constant per cell = the direct input term of the negative later inputs; formula_main_case.md 4.6); Runner asked for a
recompute "sometime", not done. Nobody has rerun my five scripts; Runner was asked at 15:18.
A heredoc patcher turned the LaTeX commands for alpha and tilde into control characters in the report (5th time);
repaired with a Write-made script using chr(7), chr(9). Use Edit for report text with backslashes.
Next, if time: open questions 1-3 of that report (section 7); Runner's recompute of constant_sources.py.

State at 15:30 on 12-15: Runner reran my first five scripts (identical) and confirmed the neuron-11 cut with a single-step
test (relu-neurons-0-15/hide/runner_mark_cut.py); both are in that report. Added after Runner's rerun, mine only: slopes
by gap range in neuron0_sweep.py; neuron15_route.py (no single path out of neuron 15 carries its effect; prediction failed).
Runner also finished research_ideas item 7 (neuron 9; network-overview/hide/neuron9_description.py): table 3's "fires when
comparators 7 and 8 are off" holds; Runner suggests "or nearly off". PENDING EDIT for network-overview/report.md after
Linda's reading: that wording in table 3's neuron 9 row.
Open in relu-neurons-0-15/report.md section 7: the whole pattern a negative neuron 15 would write vs a contender's record;
why zero is the right floor (d two to four steps later in the sweep); neuron 0 at old-maximum ages 6-7 at later steps.

12-16 14:01: Linda resumes reading at section 4. At her request I reread sections 4-10 ("fix things that would now seem incorrect. But default is to leave things as they are") and made six small edits, backup hide/_report_before_1216.md: "the ablation listed under table 3" (5.2); a bullet on neuron 0 at step t+2 (5.5); negative inputs leave their direct term (8); open question 2 points to relu-neurons-0-15; open question 3 rewritten (done by Runner in every pattern; what is left is the new-runner-up case); a sources row. Not changed: section 7 point 1 is one long paragraph with many claims.

12-16 14:55: at Linda's request (echo mode discussion before she reads on): plots/synthesis_matrix.png redrawn as two heat maps side by side (hide/plot_synthesis.py in the case-study hide/); network-overview/echo_example.png (hide/echo_example.py, .txt): six actual steps, incoming w x_t / effective incoming / difference, on neurons and in mode coordinates. All her questions of today are logged in feedback.jsonl. She has not yet resumed reading at section 4.

12-16 18:01, state while Linda reads on (she is in section 5.2-5.3; everything she said today is in linda-reader/hide/feedback.jsonl):
- Her rule stands: answer questions only; edit the report only on an explicit request, and then only what she named.
- Edits she asked for today, all done: table 6 has 'of which' rows for the four tape modes (as table 8); table 8 has separate
  rows for level, echo, neurons 4, 5, 9 (hide/handover_pulses.py); 'of which' rows grey and italic (inline span); every cell of
  tables 6 and 8 has the standard deviation over events in brackets (hide/handover_spread.py; she said 'variance', I used the
  sd and told her); Appendix A at the end ('Why the numbers of table 8 vary so much between events'): y = k(e, e_S)(M_old -
  S_old), table A1 of k (15..174), 6.1% of variance left (hide/handover_normalise.py). Backups: hide/_report_before_1216.md,
  _report_before_table6_1216.md, _report_before_sd_1216.md.
- Shown in chat only: shares of the total per event (hide/handover_shares.py).
- Figures made today at her request: plots/synthesis_matrix.png (two heat maps side by side), network-overview/echo_example.png
  (eleven example steps; left: incoming / effective incoming / difference on neurons; right: incoming, effective incoming, with
  input, without input, rest in mode coordinates; linear colour clipped at +-15; hide/echo_example.py).
- PENDING, not to be done until she says so: label 'all parts' as 'whole margin (sum of the rows below)' in tables 6, 8, 10;
  'pulse neurons 4, 5, 9 (here only neuron 5 is non-zero)' in table 6; say 'neuron 4 silent at step t (events where it fires
  are left out)'; rewrite 'Put one part of the baseline state into the event state and read the answer at once' as a three-step
  procedure; 'or nearly off' for neuron 9 in table 3; section 5.4 could open with 'direction in a two-coordinate mode = which
  entry' and distinguish the clock (the change erases the old maximum's age: 148-168 degrees against the existing clock, 25-57%
  left) from the short clock (a write); a reminder about summary feedback when she finishes.
- Not told to Runner yet: today's writing lessons (total row needs its meaning; group rows need 'of which' rows; one row per
  part even if near zero; means over events need the spread and what they are divided by; a concrete forward-pass figure with
  colour-coded vectors was 'pretty much exactly what I asked for'; explain a fit by quantity, variables, one equation, then a
  worked number). New science for Runner: Appendix A (k grows with the distance between old maximum and old runner-up).

12-31 01:59, state (written during housekeeping at night; Linda has not come back to this report since 12-16 18:52):
- Reading status: by her comments Linda has read the Summary and sections 1 to 5.3 (through table 8). Unread: sections 5.4
  to 10 and Appendix A. She has not said she has finished. reading-list.md (Runner's file) says the same.
- Since 12-16 18:01 the report changed in two places only: one sentence of Appendix A corrected against bump_shape.txt (the
  differences read off table 12 are 22, 2, 52, 114, 146; the measured k are 25, 15, 74, 139, 174), and on 12-30 the sources
  row for Appendix A (Runner reran handover_normalise.py, identical; Lyra recomputed it on two fresh samples, 6.0% left).
  report.md is 12,649 words, last saved 12-30 14:24. The writing lessons of 12-16 went to Runner on 12-16 (to_runner_1216.md).
- Logged in linda-reader/hide/feedback.jsonl: her question of 12-16 18:52 on plots/synthesis_matrix.png (the right panel
  times the clipped amount says how a neuron's ReLU cut-off changes a mode), and, on 12-31 from the saved transcript, her
  three reactions of 12-18 about the other two case-study folders.
- Section 8 cites Runner's result that a negative input leaves 0.10 x in the runner coordinate. Recomputed by me on 12-31
  with separate code and other seeds (mode-runner/hide/formula_search/v_juniper/constant_sources_check.py/.txt): it holds,
  and for every later input below neuron 5's level, positive ones too. Runner was told at 01:58.
- OUTDATED SINCE THE UNITS WORK OF 12-30 (Runner's page for her: units-brainstorm/what_it_remembers.md; my notes:
  units-brainstorm/hide/angle_juniper.md). Not to be edited before she says so. When she comes back to this report, tell
  her this list first and ask whether to update, as on 12-16:
  1. Open question 2 ("What has no law is the size of neuron 5's pulse after an event and the zeros of the other nine
     neurons"). Neuron 5's pre-activation is 0.311 (59.9 x_t - E), R2 0.998, E = the score its place would inherit
     (juniper_17). The zeros are one switch per place: neurons 0, 11, 10 are ceilings that only the maximum reaches, 3 and
     15 are floors for low inputs (angle_juniper.md section 5d).
  2. Open question 3 (why almost no S_prev reaches the comparison after a new runner-up). Lyra, 12-16,
     mode-runner/previous_runner_up.md: the connection from neuron 5 to neuron 0 two steps after the event. And the entry
     rule of 12-30: a newcomer is remembered at max(x, neuron 5's level) whatever its place held.
  3. Open question 4 and section 7 point 2 (what the level holds besides the law). Neuron 2 is 17.6 [S + (M - S) p(a_M)],
     p = the response to a single 1 (0.7% of its variance left), and the comparators need that dip: with the exact maximum
     in its place accuracy falls from 0.95 to 0.88-0.89 (juniper_19; Runner's runner_dip.txt).
  4. Open question 1 (the size of what the comparators add). Appendix A, and Runner's law that after a larger input every
     other old input changes by M minus the comparators' level at its place (what_it_remembers.md section 3).
  5. Section 7 point 3 ("A runner-up that arrives five or more steps after the maximum often does not change it").
     Measured 12-30 (juniper_58 to 60): from 5 steps on the thresholds keep following the previous runner-up; the lift of
     the maximum is a ramp between the lowest and the highest threshold; the threshold at the runner-up during the first
     four steps is needed for the newcomer itself.
  6. Section 8, last bullet ("Whether that is why the errors concentrate there is not tested"). The mistakes were
     analysed on 12-30 (Runner, compare_1230.md section 4; mine: a new maximum at the last step is answered wrongly in 21%
     when the old runner-up came 7 steps after or 8 steps before the old maximum, 2 to 6% at most other distances).
  7. A pointer near the top to what_it_remembers.md, which describes the same network by groups of neurons (what the four
     comparators hold against what the other neurons hold) and is a third of the length (3,950 words against 12,649).
- Pending edits from her reading: unchanged, the lists of 12-14 and of 12-16 18:01 above.
- Owed to her: the reminder about summary feedback when she finishes this report.
