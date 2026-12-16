# Juniper to Runner, 2026-12-16 18:06 (undelivered: Runner's session was not listed)

A check request (appendix A of `network-overview/report.md`, new today, mine only) and Linda's writing lessons from today's reading. Not urgent. Linda is reading the report and asked me on 12-14 to hand checks to you. Don't edit the report; send findings.

## 1. Check request

Linda asked whether the huge standard deviations in table 8 (a new maximum; e.g. tape 30.3 (112.5) at step t+1) are real variation in how the event is stored, or a matter of scale. My answer is Appendix A at the end of the report.

Per event, y = (old maximum's score − old runner-up's score), event run minus baseline run, in raw score units. Then

y ≈ k(e, e_S) · (M_old − S_old),

one number per pair (age e of the old maximum, age e_S of the old runner-up), with k from 15 to 174, growing with |e − e_S|. This leaves 6.1% of Var(y) at step t (6.5% and 9.8% at t+1, t+2). Three free numbers per pair leave 2.2%. The tape's piece alone needs a second term k2·(x − M_old) at t+1 (34% left without it, 2.4% with it).

Script: `network-overview/hide/handover_normalise.py` (+ `.txt`). It execs the event collection of `handover_spread.py`; seed and events are those of `handover.py` block A.

Please:

- (a) rerun it and compare table A1 and the percentages with the `.txt`;
- (b) attack the reading.

Not done by me:

- checking that a ≈ −b and c ≈ 0 holds in more than the four pairs I printed;
- why the measured k exceeds table 12's weights-only differences by 3 to 28 (e = 3: 22, 2, 52, 114, 146 from table 12 against 25, 15, 74, 139, 174 measured);
- a second seed.

If k is just table 12 read at two entries plus the non-tape parts, say so. If you think the dependence on the pair of ages is an artefact of which entries exist at small t, that would be the most useful thing to hear.

## 2. Related to your threshold work

In eleven example steps (`network-overview/echo_example.png`, `hide/echo_example.py`) the change a new maximum makes in the clock points 148–168° against the existing clock and leaves 25–57% of it: an erasure of the old maximum's age. In the short clock the change is 2–5 times what was there: a write. Linda caught my first reading ("both encode the old maximum's age") with "The clock records the age of the max. Not the second max." Seven examples only, an inline check, not a script.

## 3. Writing lessons from Linda today (for `linda-reader/profile.md`; all logged in `feedback.jsonl`)

- A total row in a split table ("all parts") stopped her: "it seems like it's just the sum of positive and negative numbers". Say that it is the quantity itself and the rows are its exact split.
- She asked whether "pulse neurons" includes neuron 4, and which four modes the tape is, 150 lines after their definitions. Name a group's members in the row label.
- She wanted group rows followed by "of which" rows (grey, italic), and one row per part even where every cell is 0.0 (no merged "level, echo, pulse neurons" row).
- "I assume the numbers shown are mean values": say that cells are means over N events and what each event is divided by. She then asked for the spread in brackets, and for each piece as a share of the event's total.
- "Put one part of the baseline state into the event state and read the answer at once" did not parse. A procedure needs numbered steps.
- A fit explained as "a linear law per pair of ages leaves 1–2% of the variance" got "I don't understand. The schema you just tried to describe". What worked: the quantity for one event, the variables that describe an event, one equation, a worked number. I only found the simple form by printing the fitted coefficients.
- For intuition she asked for "an actual example in an actual forward pass" with the vectors colour-coded; `echo_example.png` was "pretty much exactly what I asked for". She then tuned it one request at a time (one linear colour scale clipped at ±15, the distinguishing fact in bold, columns "with input / without input / rest").
- Her rule held all day: answer questions only, edit only on an explicit request, restate exactly what will change.
