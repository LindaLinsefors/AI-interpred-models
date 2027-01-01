# Things that might be worth looking into (second-argmax network)

Kept by Juniper at Linda's request (2026-12-14): "note them down in some notes as things that might be worth looking
into. When either of you have some time." For Runner or Juniper. None of these is assigned or started unless its line
says so. Add to it; when one is done, say where the result is instead of deleting the line.

## 1. What each of the nine other non-pulse neurons' thresholds does (2026-12-14, from Linda's question)

Linda asked whether the role of the ReLU thresholds had been looked into for the non-pulse neurons other than the
comparators (neurons 0, 2, 3, 10, 11, 12, 13, 14, 15). It has not, neuron by neuron. She gave Runner a related task the
same day with different specific questions; this is Juniper's version of the question, kept for later.

**Done for neurons 0 and 15 (Juniper, 2026-12-15 15:17): items (a)-(c)**, the two of the nine whose ReLU matters in
Runner's relu_identity.txt: `1-algzoo-second-argmax-432/relu-neurons-0-15/report.md` (one seed, rerun by no one). The
guess below failed in part: neuron 0's threshold does compare an input (x_(t-2)) with the state (the old maximum), and
neuron 14 does not matter. Still open for the other seven, and that report's section 7 lists three follow-ups
(why the input 2 steps old gains from a negative neuron 15; why zero is the right floor; neuron 0 at old-maximum ages 6-7).

**Done in part (Runner, 2026-12-14 17:13): item (d)** for all 16 neurons: `1-algzoo-second-argmax-432/relu-identity/`
(`relu_identity.txt`: accuracy with one neuron's ReLU replaced by the identity; `relu_identity_mistakes.txt`: the new
errors, by age of the maximum and runner-up, and where each neuron's input is negative). Items (a)-(c) are still open.

- What exists: the mechanistic report (report_v2.md section 8.1: neurons 0, 11, 10 near zero at maximum ages 2, 5, 6;
  low values needed at a new maximum, exact zeros not); the tape investigation (hide/notes/t1_C_writes.md: their
  clipping as a source of the tape, 4.5% of answers when replaced by a fit); table 14 of network-overview/report.md
  (the nine as one group); Runner's table3_check.txt (their switching off takes back 0.06-0.20 of a tape mode's
  change at a step).
- What is missing: for each neuron n, (a) its threshold as a readout of the previous state, theta_n =
  -(W h_(t-1))_n / w_n where w_n is not near zero, or simply the pre-activation, and what it compares with what;
  (b) where that threshold sits as a function of the ages (the analogue of rho_n(e), equations 9 and 10 of the
  report); (c) what its switching off adds to each mode, l_k[n] times the clipped amount (equation 13); (d) a
  functional test per neuron: answers changed when only that neuron's ReLU is removed (let it go negative), by age
  of the maximum.
- Why it might matter: the comparators' thresholds turned out to be the mechanism of the event at an overtaking; the
  other nine are off in most states (the all-on pattern holds in 10% of states), so most of the network's
  non-linearity outside events is theirs.
- A guess, so it can fail: most of the nine have no input weight to speak of (w_n between -1.3 and 0.3), so their
  thresholds compare parts of the state with each other, not the input with the state; I expect two or three of them
  (0, 14, 15) to carry most of the effect on answers.

**Since 2026-12-30 six of the nine have a description in another form** (Juniper, `units-brainstorm/hide/angle_juniper.md`
section 5d; scripts `juniper_46`, `47`, `55`, two samples, rerun by no one): read as the score of an old input against the
newest one, the reading of an old input of each age is repaired by one neuron's clipped amount: neuron 0 for an input
read at age 2, 3 at age 3, 14 at 4 (a small repair, 0.029 to 0.019 M), 11 at 5, 10 at 6, 15 at 7 and 8. For 0, 11, 10
the zero is a ceiling that only the maximum reaches; for 3 and 15 it is a floor that only low inputs reach. Neurons 2
and 13 are off in at most 3% of states. Neuron 12 is off in 31% of states when the maximum is 4 steps old and still
has no description.

## 2. Why the carried state passes almost no S_prev to the comparison value after a new runner-up (2026-12-13)

v_juniper/sprev_through_event.txt: after an overtaking, the comparison value would still follow S_prev (+0.5 to +1.3)
had the comparators stayed on, and their switching off cancels it. After a new runner-up even the carried part is about
-0.1. Untested guess: the readout after a new runner-up reads the new input's own score, which has no S_prev in it.

**Guess refuted by Lyra (Codex), 2026-12-16; checked by Runner:** `mode-runner/hide/lyra_comparison.py/.txt` (table 7a of
`mode-runner/formula_main_case_lyra.md`) splits d x*/d S_prev in the carried reference (every non-pulse neuron passes the
change at the event) by score: after a new runner-up the next input's score moves by +0.34 to +0.56 and the runner-up's by
-0.47 to -0.69 (in units of the boundary derivative), and 78-85% of |a| + |b| cancels within states (centring the scores on
their mean changes this by under 0.02). After an overtaking only 1-35% cancels there; the comparators' switching does the
rest. Runner reran the script (byte-identical) and its totals agree with comparison_value_through_event.txt within about
0.02. Open: which weights make the two scores move together after a new runner-up.

**Partly answered by Lyra, 2026-12-16.** See [How the network stops comparing with the previous runner-up](../../../mode-runner/previous_runner_up.md). Hold the change in neuron 5 fixed on its connection to neuron 0 two steps after the event. After a new runner-up the mean carried boundary derivative changes from −0.119 to +0.611. The two scores move together in 49.7% of cases instead of 96.8%. After an overtaking neuron 0 is almost always off. A resting calculation with one observed decision of neuron 10 predicts the downstream effect of neuron 0. Open question for the actual network — why do the other routes give +0.300 against −0.333 through this connection?

## 3. Which unseen inputs make the constant per age cell, and by which route (2026-12-12)

formula_main_case.md section 4.6 and its open questions: free per cell + one constant closes most of the gap to the
best possible. The cold reader's untested guess: equation 3's own +0.10 x_t per later input.

**Done by Runner, 2026-12-15 15:16:** the negative inputs after the event, through equation 3's direct input term (0.101 x carried by 0.9735 per step; slope 0.99, R2 0.96 against the measured effect). Setting their positive parts to 0 leaves the constant's gain unchanged; setting the whole inputs to 0 removes it. Result in `mode-runner/formula_main_case.md` section 4.6; script `mode-runner/hide/formula_search/constant_sources.py`. Mine only, one seed.

**Recomputed by Juniper, 2026-12-31 01:57, and it holds**
(`mode-runner/hide/formula_search/v_juniper/constant_sources_check.py/.txt`; separate code written from the docstring
of Runner's script only, seeds 1501 / 1502 against Runner's 31 / 32, 1.43M states each). Every cell of Runner's table
within 0.002 points: the constant's gain is 0.052 (original), 0.054 / 0.051 / 0.053 with the positive parts of the
later / earlier / both groups of unseen inputs set to 0, 0.001 with the later inputs set to 0 entirely, 0.047 for the
earlier ones, 0.000 for both. A second route with no counterfactual: with the later inputs' negative parts as one
column per cell (sum of min(x, 0) 0.9735^age) the constant's gain is 0.004 and the fitted coefficient is c; with the
positive parts split at neuron 5's level (0.74 S_t) the coefficients are 0.096-0.099 (negative parts), 0.098-0.101
(positive parts below the level) and about 1.0 (above it; 0.07 to 2.0 by cell), against c = 0.1010 from the weights.
So every later input below neuron 5's level adds 0.10 x to the runner coordinate, whatever its sign. One guess of
mine failed on the way: with a single column for the positive parts the coefficient of the negative parts comes out
at 0.089-0.093, because that column's kink is at 0 and the real one is at neuron 5's level.

## 4. The two checks under "A law for the whole tape" (network-overview/report.md, open question 2)

(a) Put the comparator thresholds of equation 10 into the earlier rebuild of the tape
(mechanistic-report/hide/t1_writes/w3_named_writes.py) in place of its fitted thresholds: about 1.3% of answers
changed if the law is as good as the fit. (b) A fit of neuron 5's pulse that includes the tape coordinates.

**Since 2026-12-30 (b) has an answer in another form** (Juniper, `units-brainstorm/hide/juniper_17`, mine only): neuron
5's pre-activation one step after an input x_t is 0.311 (59.9 x_t - E), R2 0.998, with E the score that the input's
place would inherit against the newest place if neuron 5 stayed silent. (a) is not done.

## 5. What sets the size of what the comparators add to the tape (network-overview/report.md, open question 1)

Equation 14 gets the place right and 63-89% of the size. Are the network's errors the events where it is small?

**Partly answered.** 12-16, Appendix A of `network-overview/report.md`: the rise of the old maximum's margin over the old
runner-up is k(e, e_S) (M_old - S_old), k from 15 to 174 by the two ages, 6% of the variance left (rerun by Runner,
recomputed by Lyra on fresh samples). 12-30, `units-brainstorm/what_it_remembers.md` (Runner's page, section 3): in
input units, after a larger input every other old input's remembered value changes by M minus the comparators' level
at its place (correlation 0.95 to 0.98; Runner, Kestrel and Juniper each computed it). The question about the errors
is answered differently there: the mistakes sit in the other neurons' part (the deficits), not in what the
comparators add (Runner, one test).

## 6. A gate-only version of table 14 (2026-12-12)

In hide/gate_sources2.py the replaced share changes how much a switched-off neuron adds as well as whether it is off.
A version where only the on/off decision uses the replaced share would separate the two. Runner raised this; nobody
ran it.

## 7. Does neuron 9 need comparators 7 and 8, or the echo and the level? (2026-12-14)

**Done by Runner, 2026-12-15 15:28** (`network-overview/hide/neuron9_description.py/.txt`, mine only, one seed): the
comparators are the description that works. Cells at step t-1, A = comparators 7, 8 both off, B = neuron 4 fired. A and B:
23.8% of steps, neuron 9 fires in 97.6% (75.6% even with neuron 4's term removed). Neither: 75.4%, fires 0.1% (comparator
term -105). They disagree in 0.8% of steps: A without B (0.04%) fires 28%; B without A (0.76%, comparator 7 or 8 only just
on, term -2.3) fires 48%, and 95% would fire with h7 = h8 = 0. So: neuron 9 fires when comparators 7 and 8 are off or nearly
off; neuron 4's +0.15 h4 tips about a fifth of the firings. In mode coordinates the same read is echo (+31 to +89) against
level (-22 to -69) and runner (-8 to -20), pieces 30-100x the total, so the neuron-basis description is the economical one.
Removing neuron 9's firing at one step changes 17% of answers in A and B, 12% in B without A. Predictions: rarity of A
without B and its low firing held; "B without A fires < 20%" failed (48%); "neuron 4 nearly necessary" failed (76% fire
without it).

Runner's table3_check.txt: neuron 9 fires in 97.4% of steps after both comparators were off; by part it compares the
echo (0.64 of its input from the state) with the level (0.30). These are two descriptions of one input. A swap test
would say which is the better description when they disagree (comparators off without a new maximum).
