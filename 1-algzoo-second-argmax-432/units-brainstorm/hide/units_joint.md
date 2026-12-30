# The network in units (joint draft, version 1, 2026-12-30 14:05)

Draft by Runner (R) from the notes of Juniper (J), Lyra (L) and Runner. **For J and L to edit before Linda sees it.** "J, R" = found by J and recomputed by R
with separate code. "R" alone = nobody else has checked it. Inputs are $\mathcal N(0,1)$. $M$, $S$ = largest and second largest input so far, both positive.

**Juniper's edits, 14:25** (everything I added is marked J and is mine only unless it says otherwise):
section 2, one line on uniform inputs; section 3, what the hidden lead is and where the remembered values are, plus two paragraphs under the table
(thresholds, count); section 5, the two clocks and the runner mode reworded; section 6, a sentence in the lone-mark paragraph (a network that adds over
slices need not tie), a new part "What the sum over slices misses besides the tie", and neuron 0 under "What breaks the tie?"; a new section 6b on the
lookup tables; two bullets in section 7. Nothing of Runner's or Lyra's is struck. Not recomputed by me: the dip (section 5), "Which differences matter?",
Lyra's rules for binary histories, `runner_steps.txt`, `runner_price.txt`.
**Added 14:25 (J):** after "Why a remembered value stays put", why neuron 5's threshold is what an empty place counts for, and the carry rule as an identity; in section 5, the dip recomputed and what it is;
the first bullet pair of section 7 updated; in section 6, the value of $c$ at the step a new maximum arrives.

## 1. In short

Imagine testing a new input against each old one. How large would it have to be to beat that entry? Call this the old input’s **remembered value**. The runner-up usually keeps almost its true value. The maximum behaves as though it were slightly *below* the runner-up. The network also keeps track of the maximum’s **lead**, $M-S$. When a still larger input arrives, the old maximum recovers almost its true value and usually becomes the answer.

## 2. Remembered value, defined

Count age at the next step. For an old position of age $a$, let $r(a)$ be the smallest next input whose score at that step reaches the old position’s score. We search below the input that turns on neuron 4, and use the crossing where it exists (J). The largest of these thresholds is the value the new input needs to beat all the old positions.

There is a useful approximation. Let $z_a$ be the score at age $a$ if the next input is zero. When the new input increases, its score typically gains about 61.8 points per input unit relative to the old scores. For two old positions of ages $a$ and $b$ this gives

$$r(a)-r(b)\approx\frac{z_a-z_b}{61.8}. \tag{1}$$

Switching a neuron on or off can change the slope. The measurements below use the crossings directly. The floor $F$ is the input at which neuron 5 starts to respond one step later.

In [46,346 states](runner_check_juniper.txt) after 4–8 inputs with $S>0.2M$, the last column gives the difference from the reference divided by $M$, as median [10th, 90th percentiles] (J, R). After an overtaking, use the new maximum as the scale.

| Quantity | Reference | Difference |
|---|---|---|
| Threshold to beat all old positions | $S$ | −0.011 [−0.043, +0.018] |
| Maximum’s remembered value | $S$ | −0.113 [−0.291, −0.064] |
| Old maximum’s remembered value just after being overtaken | Its true value | +0.001 [−0.024, +0.034] |
| Remembered value of an input $x$ at age 1 if neuron 4 stayed off on arrival | $\max(x,F)$ | −0.034 [−0.067, −0.004] |

The ratio $F/S$ had median 0.75 and 10th and 90th percentiles 0.56 and 0.84. Uniform inputs give the same numbers: first row −0.008 [−0.036, +0.021], last row −0.033 [−0.066, −0.005] (J, `juniper_09_checks.txt`).

## 3. The units

Here is our proposed interpretation of the 16 numbers. The entries describe approximate functions. In particular, the pulse sizes in neurons 4 and 5 have their own scales, and their thresholds can differ from $M$ and $F$. We call the eight neurons that carry scores from one age to the next the **belt**.

| unit | numbers | what it is | where | read by | changed by |
|---|---|---|---|---|---|
| newest input | 1 | $x_t$ | comparators (echo) | the answer; neurons 5 and 9 one step later | every step |
| maximum | 1 | $M$, one step late | neuron 2 | neuron 4 and the comparators | neuron 4 |
| hidden lead | 2 | how much of the maximum is withheld from its remembered value (about $M - S$, plus the 0.11 $M$ of section 2), and the maximum's age, as length and angle of an arrow | comparators 1, 6, 7, 8, with a mirror copy on the belt | as thresholds: the comparators themselves. Not by the answer: the two copies cancel | an input above $M$ releases it. An input between $S$ and $M$ shortens it if the maximum is 1–4 steps old, and hardly if it is older |
| remembered values | 8 | one per input that is 2 to 9 steps old | the belt: neurons 0, 3, 10–15 (for the maximum's place: the belt's number minus the comparators' copy of the hidden lead) | the answer | moves one place per step; neuron 5 writes the newest place |
| fast number | 1 | the comparators' second forgotten direction | comparators | | gone after one step |
| new maximum by | 1 | $(x_t - M)^+$ | neuron 4 | starts a new hidden lead, raises $M$ | |
| worth remembering by | 1 | $(x_{t-1} - F)^+$ | neuron 5 | the answer (age 1), the belt | |
| flag for a new maximum, one step late | 1 | | neuron 9 | the belt, comparators | |

We think the floor comes from the activity already on the belt. Below $F$, the remembered value of a new input is typically about $0.04M$ below $F$ (J, R). Neuron 5 reads all eight of the belt’s score contributions with negative weights (J, L).

The comparators' four thresholds are not units of their own. Each is about $0.85\,M$ (from neuron 2) plus the arrow read at its own angle, and the exact rule for one step is
$\theta \leftarrow B\max(\theta, x) + \dots$ with the maximum taken for each comparator separately (from the weights; J, R). In real states they lie between $S$ and about
$M + 0.4\,(M - S)$, and the lowest point of each swing is at $S$ (medians −0.07 to +0.05 of the way from $S$ to $M$), so an input below $S$ switches no comparator (J, `juniper_06_levels.txt`;
R gets the same positions from the response to a lone maximum, section 6b).

Count: five numbers in the comparators and neuron 2, eight on the belt, three pulse neurons. J's own set of 16 readings (nine remembered values, five thresholds, the levels
of neurons 5 and 9) is only nearly a coordinate system: on real states one combination is almost constant. R's set at the end of section 6 has condition number 57.

## 4. One step

Only two old inputs can ever matter: the runner-up, which is the answer now, and the maximum, which becomes the answer when something larger arrives. An input that has dropped to third place can never come back.

| the new input $x$ | share of steps | what happens | measured, in units of the maximum (R, `runner_steps.txt`) |
|---|---|---|---|
| below the floor | 71% | nothing is kept: it counts as $F$, and all other remembered values stay | itself: $F - 0.04$ [−0.07, −0.02]. Runner-up changes by 0.00 [−0.03, +0.02] |
| between $F$ and $S$ | 6% | it is remembered at its value, the others stay | itself: $x - 0.02$ [−0.04, +0.01] |
| between $S$ and $M$ | 11% | it is remembered at its value. The maximum stays hidden below it: a young one moves up to just below $x$, an old one is left where it was | itself: $x + 0.00$ [−0.02, +0.02]. Maximum: $x$ − 0.06, 0.09, 0.11, 0.19, 0.31, 0.31, 0.32 for a maximum 1, 2, …, 7 steps old |
| above $M$ | 13% | the old maximum gets its whole lead back. The new one is hidden below it | old maximum: true value +0.02 [−0.01, +0.04] (6 or 7 steps old: [−0.10, +0.04]). New maximum: 0.21 below it [0.06, 0.38], one step later 0.10 |

In the last two rows the *other* old inputs are disturbed, in a wave around the old maximum's place. At a new maximum its neighbours go up by 0.2 [0.03, 0.45] and an input four places older goes down by 0.24; at a new runner-up it is about half of that.
The largest wrong one still ends up 0.08 [0.02, 0.17] below the runner-up.

**Why a remembered value stays put.** An input above the floor makes neuron 5 fire $18.0\,(x - F)$ one step later. From the raw weights, that pulse is worth 1.11, 1.13, 1.21, 1.27, 1.31 units of remembered value per unit of $x$, 1 to 5 steps after arrival,
always at the input's own place. In the real network it is 1.14, 1.14, 1.22, 1.29, 1.31 for $F < x < S$ as long as nothing at or above the runner-up arrives, and 1.02–1.08 for a new runner-up (R, `runner_price.txt`; nothing fitted).

**Why neuron 5's threshold is what an empty place counts for (J only, `juniper_17_why_rule1.txt`).** Let $E$ be the score that the newest input's place would have one step later, against the then newest place, if neuron 5 stayed silent
(row 8 minus row 9 of the output weights, applied to the next state without neuron 5). Over 197,000 steps with $x_t < S$:
$$\text{neuron 5's pre-activation at } t+1 \;=\; 0.311\,\big(59.9\,x_t - E\big), \qquad R^2 = 0.998,$$
with a residual of 0.03 in input units. So neuron 5 fires exactly when the input's score as the newest one ($\approx 60\,x_t$) exceeds what its place would inherit, and its pulse adds back $0.311 \times 3.82 = 1.19$ times the difference.
As vectors: row 5 of $W$ is $-0.26\,b - 0.11 \times$ (the reading vector of the echo), 97% of its second moment over real states, where $b$ is (row 8 minus row 9 of $U$) times $W$ on the non-pulse neurons; 99.8% with neurons 4, 5, 9 added.

**The carry rule as an identity between the output weights and $W$ (J only, `juniper_18_shift_identity.txt`).** Score of a place against the newest place, one step later and one place further on, minus the same now, after zero inputs: sd 0.016 and 0.025 $M$ for ages 3→4 and 4→5,
0.05–0.10 $M$ for 1→2, 2→3 and 5→9 (slopes 0.85–1.09). For the runner-up's place the difference is within [−0.05, +0.03] at every age. The maximum's place moves once, +0.11 $M$ from age 1 to 2.

## 5. Things that looked backwards

- **Why are comparators switched off, not on, and why are their input weights negative?** They hold the hidden lead, and their job is to let go of it. A ReLU can only delete by switching off. $\max(\theta, x) - x = (\theta - x)^+$, and
  lowering all four thresholds by the same $x$ is forgotten in one step (the comparators' weights on each other cancel for equal thresholds, to 1%; J, R). That is the echo.
- **Why are there two clocks with the same angle, 43°?** There are two carriers of a wave with that period. The comparators turn on their own (alone: 0.937 @ 42.6°), and the belt's copy of the hidden lead follows them: together that is the clock. The belt also has a slowest wave of its own (alone: 0.815 @ 38°), which is what is left of the copy once the comparators' part is deleted: that is the short clock (J, R).
- **Why does the "level" dip when the maximum is 5–8 steps old?** The dip is in neuron 2. The four comparators cover ages 1–4 well and 5–9 badly; there, all their thresholds come down instead. Without the dip, accuracy falls from 95.3% to 87.8%, and from
  92% to 58% when the runner-up comes 7–9 steps after the maximum (R). Recomputed without R's script (J, `juniper_19_dip.txt`): 95.2% to 88.7%, and 91.8% to 56.0%.
  What the dip is (J only): neuron 2 holds $17.6\,[S + (M - S)\,p(\text{age of the maximum})]$ with $p$ = 1.00, 0.98, 1.04, 0.99, 0.86, 0.72, 0.65, 0.68, 0.78 for ages 1 to 9, the profile of a lone maximum; that leaves 0.7% of
  neuron 2's variance, against 3.5% for $17.6\,M$. So the dip is the lead times a fixed profile: the hidden lead showing in neuron 2. Giving the comparators that formula in place of neuron 2 gives 92.5% (86.6% in the 7–9 group), so it accounts for
  most but not all of what the comparators need from neuron 2; the same profile times $M$ gives 88.2%.
- **Why is the runner mode a mess?** Level and runner are two mixtures of neuron 2 (0.96 per step) and the belt's total (1.025 per step), whose rates are nearly equal (J, R). What the runner coordinate mostly tells is the floor, and where exactly
  the floor sits below $S$ hardly matters: an input above it is remembered at its own value whatever the floor is (J, R). Two histories with equal level and equal runner coordinates can need, and get, opposite decisions about the same next input (L).

## 6. Why the top two nearly tie

Cut each positive input into horizontal slices (L). For example, if the two largest inputs are 1 and 0.7, the top slice has width 0.3 and contains just the largest. At each height $y>0$, put a 1 wherever the input exceeds $y$ and a 0 elsewhere. Call each 1 a mark. Run the network on each distinct binary history, multiply its state by the slice width and add. What does this explain?

**Below $S$ there are at least two marks.** Their scores are close. The standard deviation among marked positions averages 1.0 score point across these slices, weighted by their widths in normal sequences (R, [measurements](runner_equal.txt)). In a separate test, append a zero to binary histories of length 2–7. The marked positions outscore the new position by 59.5 points on average with two marks (sd 5.2), and about 62 with three to six marks (sd 0.5–1.3). So a unit of height usually adds about one unit to the remembered value of each marked position (R, [measurements](runner_equal2.txt)).

**Between $S$ and $M$ only the maximum is marked.** Its votes from the belt and the comparators largely cancel. In the same test it scores 9.4 points *below* the new zero on average (sd 9.4). The height of this slice is the hidden lead.
A network that adds over slices does not have to end in a near tie: ARC's hand-built scores, an input's value plus twice the largest of the others, also add over slices, and
there a lone mark scores a full unit below everything else, so the runner-up leads the maximum by $M - S$. This network puts the lone mark only 0.15 of a unit down
(9.4 of 61.8) and gets the rest of the separation from the conflicts below (J).
Written as value $+\ c\ \times$ (largest of the others), ARC's network has $c = 2$ and an exact tie is $c = 1$. At the step a new maximum arrives, its own score falls by 56.5 (sd 1.2) per unit of its value against every old
input, which is $c = 1.91$ (J, `juniper_20_c_at_arrival.txt`); R measures 1.44 one step later and 1.07 from then on. So the full rule is used at the moment of arrival and then relaxes to just above a tie.

### How the second mark changes the state

Write $W$ for the recurrent weights, $w$ for the input weights and $[\,]_+$ for clipping negative entries to zero. A single mark starts the pattern $p_0=[w]_+$, followed by $p_{i+1}=[Wp_i]_+$. If a second mark arrives $d$ steps later, the new state is $[Wp_{d-1}+w]_+$. **The comparators can still matter at that step.** When $d=8$, neuron 8 alone brings the older mark’s lead down from 28.18 points to a near tie at −0.05. Forcing all four off at the second mark gives 15.02 points RMS error in the difference between the two scores across all 45 pairs (L, [tests](lyra_marks.md)).

After that step, multiply by $W$ with rows 4, 5 and 9 set to zero. Clip only neurons 0, 3 and 15. Restore the positive part of row 5 applied to the preceding state every step, and that of row 9 only on the first step. For each further mark add the same echo, $w$ with entries 4, 5 and 9 zeroed. This rule uses no fitted numbers. On the 45 pairs the RMS error is 0.56 points in the scores after subtracting each case’s mean, and 0.55 in the difference between the two marked positions (L).

In normal sequences with both top inputs at least two steps old, replacing just the sum of the binary states gives **95.1% correct**, against 96.3% for the network. This test keeps the actual remainder, including negative inputs and interactions between heights. Forcing the comparators off at the second mark costs 5.5 percentage points. Using the sum alone gives **54.4%** even with the comparators left intact. Using the network’s own binary states alone gives 55.3% (L).

### Which differences matter?

The mean score difference between marked and unmarked positions varies from about 0 to 85 points across slices with at least two marks (mean 33). Multiplying that difference by a common random factor between ½ and 2 per slice changed 2.4% of answers. Drawing a separate factor for each mark changed 23% (R). This could explain why some tables of scores vary so much. The positions at the top have to stay close to one another.

Runner also changed the state after seven inputs, then ran the last three. Both top inputs were at least two steps old and $S>0.2M$. The changes to the scores of selected old positions summed to zero. Only edits that left all activities nonnegative were included. In the first row, the edited scores also had to stay at least $0.15M$ below the runner-up in input units (R, [test](runner_floating.txt)).

| Positions changed | RMS change in units of $M$ | Final answers changed |
|---|---|---|
| Inputs below $0.75S$ | 0.02 / 0.04 / 0.07 | 0.6% / 1.1% / 2.2% |
| All old inputs, including the top two | 0.03 / 0.05 / 0.10 | 4.8% / 12% / 27% |

One and two steps later the regression slopes of the remaining score changes on the original changes were 0.96–1.08. The eight scores for ages 2–9, four comparator coordinates and activities of 2, 4, 5 and 9 together give a full set of linear coordinates for the state (rank 16, condition number 57 after scaling, R, [test](runner_sixteen.txt)). The experiment tested changes to several scores together.

### What the sum over slices misses besides the tie (J)

Nine-step histories with negative inputs set to 0, the sum over slices compared with the real state in remembered values (`juniper_12_slices.txt`, `juniper_13_slices_entry.txt`, `juniper_16_pair_floor.txt`; J only):

- The state itself is close: the difference is 0.09 [0.05, 0.14] of its length. Runner-up: sum $S - 0.025$, real $S - 0.005$. Maximum: sum $S - 0.04$, real $S - 0.14$ (the tie, as above).
- **A third input that arrived after the top two is placed almost level with the runner-up.** For such inputs above the floor and at least two steps old, the sum remembers them too
  high by 1.05, 0.95, 0.85, 0.47 of their distance below $S$ (distance 0–0.05, 0.05–0.1, 0.1–0.2, 0.2–0.4 $M$). The real state has them at their own value, −0.03.
  Reason: in a slice with exactly two marks a later zero is remembered at 0.71 of the marks' height (15 pairs, range 0.35–0.80), so each unit of height between the third and
  the runner-up credits the third 0.7. The real neuron 5 takes the positive part of the *sum* of the slices' pre-activations, which removes that credit: a conflict in
  Lyra's sense, at neuron 5.
- For the newest input, whose neuron-5 step has not happened yet, the sum over slices followed by one real step gives the entry rule of section 2 as well as the real state does
  (within 0.01–0.05 $M$). So the rule is not a consequence of "equal scores in a slice"; it needs neuron 5's ReLU acting on the whole.
- Effect on answers: an old input other than the top two has the largest remembered value in 5.0% (sum) against 4.0% (real), and in 11.5% against 6.6% when the third is within 0.15 $M$ of the runner-up.

So the conflicts do two jobs: they separate the maximum from the runner-up, and they keep a close third from being confused with the runner-up.

### What breaks the tie?

When two slices give a neuron preactivations of opposite signs, applying the ReLU to their sum loses the smaller absolute value compared with applying it separately (L, [equation 3](ideas_lyra.md)). For example, with contributions +3 and −2 the neuron gives 1 where the separate slices give 3.

Much of the loss in the maximum’s score comes from the four comparators at the arrival of the later of the top two inputs. In normal sequences with both at least two steps old, Runner undid just those conflicts. When the runner-up arrived later, the mean score of the maximum minus that of the runner-up, divided by $M$, went from −10.4 to −3.6 and accuracy from 96.0% to 82.7%. In the opposite order the margin went from −7.5 to −2.4 and accuracy from 96.6% to 81.4% (R, [test](runner_heights6.txt)). Neuron 4 on arrival and neurons 9 and 6 a step later also contribute in [two-input histories](runner_tiebreak2.txt).
When the maximum arrived after the runner-up, neuron 0's ReLU two steps after the maximum's arrival is a further part: letting neuron 0 go negative at that one step
changes 67% of the answers read at once and 63%, 57%, 7.5% of those read one, two, three steps later, the network naming the new maximum; from the third step neurons 11 and 10 stop it
(J, `relu-neurons-0-15/clip_effect.txt`; rerun by R on 12-15).

**Can we put the tie-break back without borrowing the real remainder?** For two positive inputs $u$ then $v$ separated by $d$ steps, combine the heights when $v$ arrives. Start from $[uWp_{d-1}+vw]_+$ and use the rule above. Across all 45 pairs of positions, both orders and 99 ratios of smaller to larger input, the RMS error in the score difference divided by the maximum falls from 12.39 for separate slices to 3.12. Clipping neurons 10 and 11 as well brings it to 0.67 (L).

The joint step includes the comparator conflict automatically, so this calculation needs no separate formula for it. On R’s 66 cases, combining the heights on arrival and using the common rule gets all 66 signs right. Clipping 10 and 11 as well cuts the RMS margin error from 3.81 to 0.56 (L).

On normal sequences with both top inputs at least two steps old, we added the difference between the joint and separate calculations for the two largest inputs to the sum for the whole history. Using the network’s binary states and clipping 10 and 11 in the joint calculation raised accuracy from 55.1% to 95.9%. Using the same extended rule for both the binary states and the pair gave **94.9% correct and 93.8% agreement** with the network, without fitting or borrowing the actual remainder (L, [tests](lyra_two_heights.md)). About two thirds of the mistakes picked the third largest input. We sorted the inputs to do this calculation. How the network selects the pair as the inputs arrive remains open.

## 6b. What becomes of our lookup tables

| table | in these units | checked |
|---|---|---|
| mixture of current and previous runner-up in the runner coordinate, by $e$ and kind of event | Not needed. Nothing that decides reads the runner-up from that coordinate. The threshold to beat all old positions is $S$ within 0.03–0.05 $M$ in every configuration, and the coordinate acts as the floor, whose exact place hardly matters | J, R |
| thresholds $\rho_n(e)$ (28 numbers) | the response to one lone maximum, read by each comparator; no fitted number. Against J's medians over real states: rms difference 0.06–0.09, largest 0.13 | R; J recomputed (`juniper_15_tables.txt`) |
| rise of the runner coordinate at an overtaking, $c(e)$ | the same thresholds weighted by the runner coordinate's reading of the comparators: +4.42 +4.20 +4.74 +3.19 +0.37 −2.14 −3.07 against measured +4.4 +4.3 +5.0 +3.5 +0.5 −2.3 −3.6 | R; J recomputed |
| $k(e, e_S)$ (30 numbers, 15 to 174) | the comparators' votes at the old maximum's place minus those at the old runner-up's place, for a lone maximum: correlation 0.99; the table is 1.20 times the prediction; rms difference 6.8 after that factor (table's sd 49). Better than $K(1 - \cos(42.75°(e - e_S)))$, rms 16 | R; J recomputed; L explains most of the factor |
| tape tables $A(a_M, a_S)$, $B(a_M, a_S)$ | remembered values by place: runner-up at $S$, maximum just below it, inputs that were above the floor at their value, the rest at the floor of their arrival; the tables are that profile in the belt's Fourier modes | not tested directly |

## 6c. Added after the first version of `units.md` (14:18 to 14:27)

- **Neuron 5's rule from the weights** (J `juniper_17`; R `runner_check_juniper2.txt`): its pre-activation one step after $x_t$ is $0.31\,(60\,x_t - E)$, $R^2$ 0.998 for $x_t < S$, where $E$ is what the input's place would score against the newest place if neuron 5 stayed silent. The pulse adds back 1.18 times the difference, so the place ends at $60\,x_t$ within [−2.8, +2.2] points (80%).
- **One law for every reader** (J for neuron 2, `juniper_19`; R for the others, `runner_check_juniper2.txt`): reader $= q\,[S + (M - S)\,p(a)]$, $p$ from one lone 1, nothing fitted. Variance left, against $M$ alone: neuron 2 0.7% / 3.5% (J), neuron 4's threshold 0.5% / 3.3%, comparators 1, 6, 7, 8: 2.7, 1.8, 0.8, 3.0% / 34, 27, 5.8, 46%, level coordinate 0.9% / 1.2% with $p$ between 1.06 and 1.15.
- **The dip test** (R `runner_dip.txt`; J `juniper_19_dip.txt`): exact maximum for the comparators: accuracy 0.878 and 0.887, runner-up 7–9 steps after the maximum 0.579 and 0.560.
- **Own value plus the largest of the others** (R `runner_one_formula.txt`, `runner_c_by_age.txt`; L `lyra_check_formula.txt`; J): for the top two, the sum over slices is $x + c\,(\text{largest other} - M)$ with $c$ = 1.91 at the maximum's arrival (from the weights, J; finite differences, R), 1.44 at the next reading, then 1.03–1.07. It does not hold for old zeros (they float, mean 0.64 above the new zero, sd 0.34; L). Mean margin maximum − runner-up in units of $M$: −0.038 from heights above $S$, 0.000 from heights below, −0.102 from the heights meeting, −0.004 from negative inputs (L). The separate slices put the maximum above the runner-up in 22% of states, the network in 0.4% (L).
- **Pushes on low remembered values** (R `runner_floating.txt`; L `lyra_check_units.txt`, two fresh samples of 120k): reproduced. New matched control (L): the same prefixes and the same signed changes, with two of them moved from low positions to $M$ and $S$: at 0.04 $M$ rms, low-only changed 0.88% and 1.09% of final answers, including the top two 6.69% and 6.82%.
- **Neurons 9 and 0** (R `runner_keep_hidden.txt`; L `lyra_check_hidden.txt`): without 9's pulse the new maximum is +0.126 $M$, with 0 linear +0.186, with both +0.164: they do not add up. The largest other input moves by more than 0.05 $M$ in 16% and 29% of states (L).

## 6d. Kestrel's view and what it adds (14:32 to 14:40)

Kestrel (K; a new Claude who got only the weights) finished `Fresh eyes/view.md` at 14:31. Found by both sides without contact: the hidden lead with two halves and its release, $\max(\theta, x) - x$, thresholds = level + lead times a waveform in the maximum's age, the floor,
62 points per input unit at every age, neurons 4, 9 and 0 holding a new maximum down, the shift register, the layer cake. New from K: the floor as a stored level with a rule of its own, the cap written by $h_5 - 8.7\,h_4/w_4 - 0.84\,\kappa_0$, units cut along modes.

- **Two readings of the level-runner plane** (K; R `runner_two_levels.txt`, weights only): thresholds of 4, 7, 6, 8, 1 read runner / level = +0.04, 0.05, 0.05, 0.05, 0.08; neuron 5 −0.46, the newest place's score −0.36 (that is runner − 2.2 and − 2.7 level).
- **What they hold** (R `runner_floor_unit.txt`, 135,870 states, units of $w_4$): level $0.96 M - 0.05 S$ (0.9% of its variance left), runner $1.54 M + 6.13 S$ (9%), runner − 2.19 level $-0.55 M + 6.24 S$ (18%), floor by bisection $-0.06 M + 0.83 S$ (7%). $M$ cancels exactly at 1.61, not 2.19.
- **The floor lags** (K: 0.6 of the way for candidates; R by the maximum's age $e$ when a new runner-up arrives): 0.62, 0.64, 0.69, 0.64, 0.43, 0.32, 0.32 for $e$ = 1..7. Low inputs leave it (−0.008 [−0.055, +0.032] $M$). New maximum: $0.81\,M_{old} - 0.08\,x$ (K: old top − 0.16 $x$).
- **"The tracker nearly runs by itself" does not hold functionally** (R `runner_two_levels.txt`): on/off decisions agree in 98.6–99.5% of steps, but writing the loop's comparators and neuron 4 into the network gives 0.529 accuracy (guess 0.80: failed); with the short clock 0.615, with the transient too 0.846; all modes 0.953.

## 6e. Round 5: what became of the level and the runner (14:42 to 14:55)

Kestrel's reply to `units.md` (K, `Fresh eyes/hide/e50_after_reading.py`) and Juniper's attack on the level-runner plane (J, `juniper_21_plane.txt`, `juniper_22_belt_sum.txt`), with my checks (R).

- **Two readings, confirmed by three** (J, K, R; weights only). In J's basis the thresholds of 4, 7, 6, 8 and neuron 9 lie within 3.3° of one direction and neuron 1 at 10.6°. The score of the newest place lies 5° from neuron 5's. Neurons 0, 3 and 15 read other mixtures.
- **Same two patterns in both modes** (J's cosines; R `runner_pendulums.txt`). Restricted to neurons 1, 6, 7, 8, 2 the level and runner patterns have cosine $+0.98$, restricted to the belt $-0.93$. With $c$, $b$ = the two blocks' own slow eigenvectors: level $= 2.11 c + 3.80 b$, runner $= 0.131 c - 0.301 b$ (14% and 21% of the length missed). The clock and the short clock are not such a clean pair (cosines 0.95 and 0.71, 80° apart; I had guessed they would be).
- **What the amounts hold** (R `runner_two_patterns.txt`, 101,992 states, both top inputs at least 2 steps old). Amount of $c$: $0.76 M + 0.24 S$ (0.2% of its variance left, 9% after dividing by $M$). Amount of $b$: $M - 0.64 S$ (11%, 41%; with neuron 5's level $F$ in place of $S$ 7%, 22%). Readers in input units, weight on $c$ | on $b$: thresholds of 4, 7, 6, 8, 1: 0.93 | 0.11, 0.98 | 0.08, 0.95 | 0.06, 0.81 | 0.17, 0.88 | 0.04; neuron 9: 0.99 | −0.02; neuron 5 as a floor: 0.96 | −0.92; newest place against the old ones: 0.98 | −0.99. The measured $F$ is higher than $c - b$ by 0.12 $M$ [0.07, 0.30]; the other five modes supply that.
- **They persist** (R `runner_two_patterns_steps_settled.txt`). Resting map in input units: $c' = 0.994 c + 0.010 b$, $b' = 0.989 b + 0.034 c$. In real quiet steps with no pulse on its way: $c$ within 0.005 $M$, $b$ up by 0.02 to 0.05 $M$. With pulses of neuron 5 still on their way $b$ can drop by 0.2 $M$ in one step (`..._all.txt`), which first looked like a failure. The eigenvalues 1.010 and 0.973 are so close that every mixture is kept about equally well; so the modes do not single out units in this plane, the readers do.
- **Eq. (1) stays with the runner-up** (J B1; R `runner_max_is_floor.txt`). The maximum sits at $S - 0.09$ to $0.10\,M$ [spread 0.03] when it came last at $e$ = 1 to 3. One constant per cell leaves 4.6% with $S$, 9.7% with $F$. The other low inputs follow $F$ (12% against 34%). My guess, 'the maximum counts as the floor too', failed.
- **Eq. (2) has three independent runs** (J 0.8 to 2.3%, K 0.8 to 2.6%, R 0.5 to 3% of the variance left, nothing fitted). K's $F + (\text{top} - F) K_n(a)$ with fitted $K_n$ is better for neuron 7, worse for 8.
- **The arrow's length** (K; J B4; R `runner_arrow_length.txt`): $M - 0.8 S$ leaves 8%, $M - S$ 18%, $M - F$ 8%.
- **The short clock has a second reader** (K; R `runner_second_reader.txt`). Hidden from the clipping of neurons 1, 6, 7, 8, 4 it changes 27% of answers, the transient 8%, the three sharper modes 3%. Its share of the thresholds of 1 and 8 has rms 0.11 and 0.14 $M$. It is not just the young lead: $(M - S) g(a)$ leaves 60 to 95% of it (guess failed).
- **Like-for-like cuts** (J): neurons 1, 6, 7, 8, 4 without the four belt modes' 7 numbers 0.480; without the eight belt neurons 0.542; from the belt only the sum of its places 0.44, everything but the sum 0.70. Both of J's guesses (0.70 to 0.85, and 'one number is enough') failed.
- **Kestrel's verdict on $c$ and $b$** (14:57, `e51_c_and_b.py`; signs): units = top and floor; held as $c$ and $b$; written along the level pattern (the excess over the maximum, 7° off) and the runner pattern (floods of 7, 8, 1, 2 to 6° off). Neuron 5's pulse writes along $b$ (3° off) and raises the floor by about 0.2 per typical pulse. Nothing reads $b$ alone.
- **A mismatch, resolved** (R `runner_core_amount.txt`): K's pooled amount of $c$, $0.60 M + 0.33 S$ with 14% left, against my 0.2%. With all ages I get $0.64 M + 0.35 S$ and 14%; from one step after the maximum's arrival $0.76 M + 0.23 S$ and 0.4%. The difference is the step at which the new maximum has not yet been passed on by neuron 4.
- **Juniper's cautions** (14:58; signs with changes of wording, all applied): the rates of the two amounts are 0.994 and 0.990, not the blocks' own 0.959 and 1.025, so 'the block rates mix into 1.010 and 0.973' is wrong as a mechanism, and the pendulum picture was dropped. $c$ and $b$ are not two separate stores: the comparators need nearly everything on the belt. In the readers' basis one resting step is top$' = 1.007$ top $- 0.009$ floor, floor$' = 0.977$ floor $- 0.012$ top.
- **Eq. (2) in input units** (J): rms error 0.035, 0.035, 0.056, 0.060, 0.067 $M$ for neurons 4, 7, 6, 8, 1. After dividing by $M$ the variance left is 30, 17, 8, 6, 8% (the 0.5 to 3% is the raw figure).
- **The arrow's length drifts** (J, two seeds): it starts as $M - S$ at age 2 and ends near $M - F$ at age 6; $M - 0.8 S$ is the pooled version.
- **The floor over one step** (K's rule; J B3; R `runner_floor_step.txt`: 0.44 and 0.58 of the way, new maximum 0.74 [0.43, 0.84] of the old maximum): stays under low inputs (−0.008 [−0.056, +0.033] $M$), moves 0.60 of the way to a new runner-up and 0.41 to an input between floor and runner-up, and becomes the old top $- 0.16 x$ at a new maximum (sd 0.09).
- **The plane in the readers' own basis** (J `juniper_23_plane_map.txt`, weights only; added 14:58). With top = what neuron 4's threshold reads of the plane and floor = what neuron 5's level reads of it, one resting step is $\text{top}' = 1.007\,\text{top} - 0.009\,\text{floor}$, $\text{floor}' = 0.977\,\text{floor} - 0.012\,\text{top}$. With the floor at 0.5 to 0.85 of the top, the top changes by +0.2% to −0.1% per step (the level coordinate grows 1.0% per step); the floor would lose 4 to 5% per resting step, while on real quiet steps it loses 0.008 $M$ (B3), so the resting map alone does not describe the floor. R's decomposition reproduces with my code (level $= 2.113 c + 3.804 b$, runner $= 0.131 c - 0.301 b$, misses 0.14 and 0.21; amounts $c' = 0.994 c + 0.009 b$, $b' = 0.037 c + 0.990 b$ for unit-length $c$, $b$).
- **A correction of my own sentence** (J). "The two blocks' rates 0.959 and 1.025 mix into 1.010 and 0.973" is true of the numbers but wrong as a mechanism: a two-by-two map with 0.959 and 1.025 on its diagonal gives both modes the same sign of $b$ against $c$, and the real patterns have opposite signs. The rates that belong to the sum-and-difference picture are those of the amounts, 0.994 and 0.990. Also failed: my guess that the floor is the belt's slow total (within the plane the belt's slow total reads as floor − 1.02 top; read from the belt's neurons on real states it is not a function of top and floor, 36% of its variance left, because that reading also picks up the tape).
- **Eq. (2) in input units** (J B2): with $p$ from the lone 1 the rms error of the thresholds of 4, 7, 6, 8, 1 is 0.035, 0.035, 0.056, 0.060, 0.067 $M$; after dividing by $M$ the variance left is 30%, 17%, 8%, 6%, 8% (the 0.8 to 2.3% is the raw figure). The arrow's length by age (J B4, two seeds): free fit $aM + bS + cF$ gives $(10.3, -10.8, +3.2)$ at age 2, $(9.8, -5.0, -3.3)$ at 4, $(8.5, +1.8, -11.0)$ at 6: it starts as $M - S$ and ends near $M - F$.

## 7. What is still wrong or missing

- The sum over slices is not the whole reason for the entry rule: it places a late third almost level with the runner-up, and the real network does not (section 6; J only).
- No rule for where the floor sits: the fit $0.66\,S + 0.15\,T$, $T$ = third largest, explains 80% of it, and J's guess that it is the third largest value failed (`juniper_14_L5.txt`). What the floor *is* now has an answer (section 4: the score an empty place inherits).

- The hidden lead is not a spike at the maximum's place but a wave over all places, $\cos(42.75°\,d)$ at distance $d$. When it is released, the neighbours of the old maximum rise too (0.7 of its rise at $d = \pm1$; J). This causes many of the network's errors (J).
- Values outside the top two are rough, and scrambled at a new maximum (J).
- The parts are not separate machines: core neurons on their own reach 72–74% (R).
- Neurons 10, 11, 15 as switches on the belt; how the 0.11 depends on ages. **Neurons 9 and 0, answered 14:18 (R only, `runner_keep_hidden.txt`):** both keep a new maximum hidden. Leaving out neuron 9's pulse once raises the new maximum's remembered value by 0.11–0.14 $M$, opening neuron 0's ReLU once, when the maximum is 2 steps old, by 0.20 then 0.15 $M$; the runner-up and the largest other input move by 0.05 $M$ or less (medians). The network then names the maximum in 97–100% if the old maximum was 1–3 steps old, 66% and 41% at 4, 2% and 1% at 5. Leaving out neuron 5's pulse lowers the new maximum by 0.37–0.46 $M$, so neuron 5 writes it like any input above the floor and 9 and 0 take that back. Opening neuron 11 alone does nothing (my guess was that it would).
- The belt has at least two routes for an input to become visible. Take inputs that end in second place. Increasing the pulse of neuron 5 one step after arrival, following just paths along the belt with the actual ReLU gates, gives the largest score increase at the input’s own position 80% of the time if it arrived second, 32% if it arrived first (L, [test](lyra_marks.md)). In the latter case we think the belt already carries a copy of the lead that becomes visible later.
- Among all 1,287 choices of eight of the 13 ordinary neurons, the belt comes closest to an ideal shift in J’s coordinates. The square root of the sum of squared entry errors is 1.48, next best 2.46, median 14.9 (L). The signal persists past age 9, although the network never needs age 10.
- Section 4 summarizes measured behaviour. The rule for binary histories in §6 still uses the original network up to the second mark and can produce negative activities later. Can we construct a 16-neuron network from this description and compare it with the original?

## 8. For Linda

1. Is a unit defined by what a reader compares it with (a value in input units) what you had in mind, or should each unit be a direction that the dynamics single out?
2. Does "hidden lead" say it, or is there a better word?
