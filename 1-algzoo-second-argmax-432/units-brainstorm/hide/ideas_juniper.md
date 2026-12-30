# Units for $M_{16,10}$: Juniper's ideas, from the reading end

Status, 2026-12-30 13:57. Written before opening `ideas_runner.md`, `ideas_lyra.md` or any of their scripts.
Everything here is from my scripts `juniper_01` to `juniper_11` in this folder (outputs `.txt` beside them): one seed
each, $\mathcal N(0,1)$ inputs unless stated, **checked by nobody**. Guesses were written in the docstrings before each
run; section 9 lists the ones that failed. My first draft (12:41, no calculations) is kept as
`ideas_juniper_draft_1241.md`; this file replaces it.

Notation: $h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1})$, scores $U h_t$. $M$, $S$ = largest and second largest of the
inputs read so far. Comparators = neurons 1, 6, 7, 8. Pulse neurons = 4, 5, 9.

## 0. The proposal in short

1. **The network is a cascade of two blocks.** Five non-pulse neurons (comparators 1, 6, 7, 8 and neuron 2), with
   pulse neurons 4 and 9, read almost only each other. The other eight non-pulse neurons (0, 3, 10 to 15) read those
   five and each other. Level and runner are the two blocks' slow modes mixed together, which is why the runner mode
   has no clean content.
2. **Describe the state by what its readers compare the next input with.** Every neuron whose ReLU matters, and the
   output, asks "is an input above a level?". Each level is a fixed reading of the state, in input units, with the
   same definition at every step.
3. **For each old input there is such a level: the value the next input needs in order to outscore it.** I call it that
   input's *remembered value*. These nine numbers obey three rules without any table:
   - an input below the maximum is remembered, one step after it arrives, at the larger of its own value and
     neuron 5's level, $\max(x_t, L5)$;
   - after that its remembered value stays as it is while the input ages;
   - the maximum's remembered value is held a little below the runner-up's, and jumps to its true value at the step
     a larger input arrives.
   The largest remembered value is the runner-up, to within 3% of $M$.
4. What moves between units is always an **excess over a level**, $(\text{input} - \text{level})^+$: neuron 4, the four
   comparators, neuron 5 and neuron 9 each hold exactly one such excess.

## 1. Two blocks (weights only, `juniper_02_blocks`)

Split the 13 non-pulse neurons into core $= \{1, 6, 7, 8, 2\}$ and satellites $= \{0, 3, 10, \dots, 15\}$ (the
mechanistic report's words). Sizes of the four blocks of $W$ (Frobenius norm): core reads core 2.62, satellites read
satellites 3.39, satellites read core 3.13, **core reads satellites 0.27**. Among all 1287 ways to pick five of the
thirteen, this split has the smallest feedback (next best 0.74) and its block eigenvalues are closest to the full
ones (mismatch 0.23, next best 0.71).

| | eigenvalues (modulus @ angle) |
|---|---|
| all 13 | 1.010, 0.973, 0.951@42.7°, 0.937@83.3°, −0.928, 0.837@124.8°, 0.735@43.0°, 0.231, 0.001 |
| core alone | 0.959, 0.933@42.1°, 0.084, 0.005 |
| satellites alone | 1.025, 0.996@83.5°, −0.918, 0.858@126.6°, 0.815@38.3° |

- Clock, transient and echo are core modes: their reading vectors sit on the core (97%, 98%, 99% of the squared
  length). Second harmonic, third harmonic, alternating and short clock are the satellites' own modes: their patterns
  sit on the satellites (99.5% or more; short clock 94%).
- **Level (1.010) and runner (0.973) come from the pair 0.959 (core) and 1.025 (satellites)**, mixed by the weak
  feedback. Both of their reading vectors sit mostly on the core (89%, 93%) and both patterns mostly on the satellites
  (77%, 85%). The runner coordinate reads $+5.08\,h_2$, the comparators with $(+1.36, -0.19, -4.15, +3.38)$ and the
  satellites with mostly negative weights: roughly "neuron 2's level minus the satellites' level, plus differences of
  comparator thresholds".

Consequence: an event (a comparator switching off, a pulse) acts on a block, never on a mode. A mode coordinate that
straddles the blocks changes in a way that needs a table.

## 2. Levels (`juniper_06_levels`, helper `juniper_levels.py`)

For a state in which $x_0,\dots,x_{t-1}$ have been read, each of the following is a value of the next input $x_t$,
found by bisection. All are in input units.

| level | definition: $x_t$ above it means | where it sits (median [10%, 90%]) |
|---|---|---|
| $L4$ | neuron 4 fires at step $t$ | 0.91 [0.63, 0.98] of the way from $S$ to $M$ |
| $L7$ | comparator 7 is off at step $t$ | 1.00 [0.57, 1.03] |
| $L1$, $L6$, $L8$ | that comparator is off at step $t$ | swing between about $S$ and $M + 0.4\,(M - S)$ with the age of the maximum |
| $L9$ | neuron 9 fires at step $t+1$ | 0.97 [0.79, 1.03] |
| $L5$ | neuron 5 fires at step $t+1$ | $0.74\,S$ [0.54, 0.84] |
| $x^\ast$ | the network names $x_t$ at step $t$ (searched below $L4$) | $(x^\ast - S)/M = -0.01$ [−0.04, 0.02], sd 0.033 |

Median position between $S$ (0) and $M$ (1), by age of the maximum (states with $M - S > 0.2\,M$):

| age of maximum | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| $L4$ | 0.98 | 0.96 | 0.94 | 0.85 | 0.72 | 0.63 | 0.62 | 0.70 | 0.82 |
| $L7$ | 1.03 | 1.02 | 1.01 | 0.87 | 0.68 | 0.55 | 0.56 | 0.66 | 0.84 |
| $L1$ | 0.83 | −0.07 | 0.22 | 0.80 | 1.31 | 1.43 | 1.14 | 0.59 | 0.09 |
| $L6$ | −0.07 | 0.63 | 1.05 | 1.20 | 1.08 | 0.80 | 0.50 | 0.33 | 0.37 |
| $L8$ | −0.01 | 0.33 | 0.05 | 0.03 | 0.41 | 0.98 | 1.42 | 1.48 | 1.16 |
| $x^\ast$ | 0.02 | −0.04 | −0.02 | −0.02 | −0.03 | −0.04 | −0.03 | −0.01 | −0.03 |

- **$x^\ast$ is the runner-up**, at every age of the maximum and of the runner-up (sd by age of the runner-up 0.024
  to 0.055 of $M$), for normal and for uniform inputs (sd 0.032 both). This is the clean quantity the runner mode was
  supposed to be. It is defined without mentioning $S$.
- "Is it a new maximum?" is asked four times: by neuron 4 and comparator 7 at once, by neuron 9 one step later, and by
  neuron 0 two steps later (its threshold on $x_{t-2}$ is at 0.97 to 1.00 of the way from old runner-up to old maximum,
  `relu-neurons-0-15/report.md`).
- The lowest points of $L1$, $L6$, $L8$ are at the runner-up (−0.07 to 0.05): an input below $S$ switches no comparator
  off, an input above $M$ usually all four (89 to 94% in our reports).

## 3. Remembered values (`juniper_06`, `07`, `09`)

Definition. For a state before step $t$ and an old input $x_s$: $c_t(s)$ = the smallest $x_t$ (below $L4$) at which
the score of $x_t$ at step $t$ is at least the score of $x_s$. So $x^\ast = \max_s c_t(s)$. Within one on/off pattern
$c_t(s)$ is a fixed linear reading of the state (a score difference divided by the slope of the newest input's score,
about 60 per unit of input).

**Rule 1, entry** (states with $S > 0.2\,M$; units of $M$; median [10%, 90%]). One step after $x_t$ arrived:

| where $x_t$ fell | share of steps | remembered value minus | result |
|---|---|---|---|
| below $L5$ and below $S$ | 71% | $L5$ | −0.04 [−0.07, −0.01] |
| between $L5$ and $S$ | 6% | $x_t$ | −0.02 [−0.04, 0.00] |
| between $S$ and $M$, neuron 4 silent | 9% | $x_t$ | 0.00 [−0.02, 0.03] |

Below $L5$ the remembered value does not follow the input (it changes by 0.04 $M$ while the input goes from $L5$ to
$L5 - 1.5\,M$); above $L5$ it follows with a slope close to 1 (0.9 to 1.1 between bins). In one line:

$$c_{t+1}(t) = \max(x_t,\ L5_t) - 0.03\,M \quad \text{for } x_t < L4_t .$$

So neuron 5 fires exactly when the new input is worth more than an unmarked slot would be credited with, and by that
amount. $L5$ varies a lot between states (0.54 to 0.84 of $S$) and the rule holds for all of them, which is the
non-trivial part: neuron 5's threshold and the output's credit for an unmarked slot are two different readings of
the state, and they agree to 0.03 $M$. Uniform inputs give the same numbers.

**Rule 2, carry.** Change of an old input's remembered value over a step in which the new input is low (71% of steps):
runner-up −0.003 [−0.036, 0.018], third −0.014 [−0.050, 0.030], fourth and lower −0.016 [−0.060, 0.042]. Over the
hand-over from neuron 5 (one step old) to the satellites (two steps old): −0.012 to −0.024.

**Rule 3, the maximum.** Its remembered value is held at $S - 0.12\,M$ [−0.30, −0.06]. At the step a new maximum
arrives, the old maximum's remembered value becomes its true value: remembered minus true = 0.003 [−0.048, 0.064].
The new maximum is then held below the new runner-up (by 0.34 [0.08, 1.2] of the new runner-up one step later).

**What is remembered for the rest** (old inputs outside the top two, median of $(c - S)/M$ against their true
$(x - S)/M$): true −0.03 → −0.05; −0.08 → −0.10; −0.15 → −0.15; −0.25 → −0.20; −0.4 → −0.25; below −1 → −0.33. Inputs
within about $0.2\,M$ below the runner-up are remembered at their value; everything lower is remembered at about the
level $L5$ had when it arrived.

Worked sequence of the reports (`juniper_09_checks.txt`), state before step $t$:

| $t$ | $M$ | $S$ | $L4$ | $L5$ | $x^\ast$ | $x_0$ = 0.8 | $x_1$ = −0.5 | $x_2$ = 0.3 | $x_3$ = 1.2 | $x_4$ = −1.0 | $x_5$ = 0.9 | $x_6$ = −0.7 | $x_7$ = 1.6 | $x_8$ = −0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1.2 | 0.8 | 1.18 | 0.63 | 0.80 | **0.80** | 0.60 | 0.58 | 0.57 | | | | | |
| 5 | 1.2 | 0.8 | 1.17 | 0.64 | 0.78 | **0.78** | 0.55 | 0.56 | 0.69 | 0.56 | | | | |
| 6 | 1.2 | 0.9 | 1.17 | 0.80 | 0.91 | 0.67 | 0.54 | 0.61 | 0.82 | 0.58 | **0.91** | | | |
| 7 | 1.2 | 0.9 | 1.14 | 0.72 | 0.90 | 0.67 | 0.46 | 0.62 | 0.79 | 0.67 | **0.90** | 0.77 | | |
| 8 | 1.6 | 1.2 | 1.59 | 1.06 | 1.21 | 0.21 | 0.33 | 0.84 | **1.21** | 1.02 | 0.97 | 0.91 | 0.95 | |
| 9 | 1.6 | 1.2 | 1.58 | 0.99 | 1.21 | 0.18 | 0.31 | 0.82 | **1.21** | 1.01 | 0.93 | 0.82 | 1.06 | 1.02 |

Read it as: at $t = 4$ the old maximum $x_0$ has just been released to its true value 0.80 and the new maximum $x_3$
is held at 0.57. At $t = 6$ the new runner-up $x_5$ is remembered at 0.91. At $t = 8$ the old maximum $x_3$ is
released to 1.21. Low inputs sit near the $L5$ of their arrival ($x_4$: 0.56, $x_6$: 0.77, $x_8$: 1.02).
The table also shows the weak side: at $t = 8$ the values of the inputs outside the top two are scrambled
($x_0$: 0.67 → 0.21, $x_4$: 0.67 → 1.02).

**Functional test** (`juniper_11_plant`). After step 5, I changed the eight satellite neurons so that their vote for
one third-or-lower input rises and the votes for the other seven old inputs fall by an eighth of that (zero sum), with
later inputs all negative.
- Target halfway between the old value and $S$: remembered value lands at target +0.006 [−0.023, 0.031], stays
  (−0.014 three steps later), and the answer does not change (true runner-up named 93%, against 98% untouched).
- Target above the runner-up ($S + 0.19\,M$): lands 0.08 $M$ short [−0.27, 0.06], stays (−0.11 three steps later), and
  the network names that input in 77% (untouched: 0.5%). In 88% of these a satellite neuron hit zero and had to be
  clipped, so this arm is not clean. It suggests the satellites cannot hold a mark much larger than about $0.3\,M$.

## 4. The hold-down of the maximum is the clock (`juniper_04_votes`, `juniper_10_mask`)

- A lone maximum (one input 1, zeros elsewhere) leaves every score within 3.4 of the others from its age 2 on, while
  the part read from the core and the part read from the rest are each up to ±88. The two parts are the same wave
  over the ages with opposite sign, centred on the maximum.
- When a new maximum switches the comparators off, the core's part goes and the old maximum is released. The other
  old inputs move too. As a share of the amount the old maximum rises, by the distance $d$ in arrival steps from the
  old maximum: $d = \pm 1$: 0.66 to 0.80; $\pm 2$: 0.01 to 0.14; $\pm 3$: −0.45 to −0.64; $\pm 4$: −0.64 to −0.90
  ($\cos(42.75°\,d)$ = 0.73, 0.08, −0.62, −0.99). That is the mean; the spread (sd) around it is 0.2 to 0.7 of the rise.
- This predicts the known main error: an old runner-up that arrived next to the old maximum is lifted by about 0.7 of
  what the old maximum is lifted, so with a small old gap the new third can end above the new runner-up.

So the clock, as far as the answer goes, is "where the dent is and how deep": the dent is centred on the maximum, and
its depth is $M$ minus the held-down value, about $M - S + 0.12\,M$ (compare the clock law's radius $M - 0.87\,S$).

## 5. The comparators (weights only, `juniper_04_votes` part C; walk-throughs in `juniper_03_walk.txt`)

Write $\theta_n$ for the level of comparator $n$. Because the four input weights are annihilated by the comparators'
mutual weights (row sums of $B$ are 0.001, −0.001, −0.012, −0.011), the exact update is

$$\theta_{t+1} = B\,\max(\theta_t,\ x_t) + 0.05\,h_t[2]\,\mathbf 1 + (\text{kicks from neurons 4 and 9}) + (\text{small reads of satellites}),$$

with the maximum taken entry by entry. $B$ has eigenvalues $0.937$ at $\pm 42.6°$ and two of size 0.04, so it keeps
a rotating pair and forgets the rest each step.
- A new input acts on the comparators only by raising every threshold that is below it up to it. Below all four:
  nothing. Above all four: all four are set equal, $B$ forgets a common value, the old rotation is gone.
- The common part is re-supplied every step by neuron 2: $0.05 \times 17.3\,M = 0.83$ to $0.89\,M$.
- Neuron 4's firing lifts $\theta_7$ and $\theta_1$ (by 1.02 and 0.84 times the excess) and not $\theta_6$, $\theta_8$,
  which stay at the old maximum. So right after a new maximum two thresholds are at the new maximum and two at the
  new runner-up.
- The four are in rough quadrature (highest at maximum ages 1 to 3, 4, 6, 8 for comparators 7, 6, 1, 8).

## 6. The satellites as a shift register (weights only, `juniper_05_belt`)

Take as coordinates of the eight satellite neurons their share of the scores of the eight old ages 2 to 9 (an 8 × 8
change of basis, condition number 15). In those coordinates their own map is a shift from age $a$ to $a + 1$, with
factors 1.19, 1.17, 1.13, 1.23, 0.81, 0.74, 0.81 and other entries mostly below 0.3.
- Neuron 5 writes at the entry only: +2.85 at age 2, between −0.03 and −0.88 at the others, with sum near zero.
- The comparators write along the whole register (waves of ±40), which is how the copy of the maximum's wave gets
  there. A common shift of all four thresholds writes almost nothing (at most 2).
- The satellites' share of the newest input's score is minus the sum of their votes for the old ones, and neuron 5's
  pre-activation falls by 0.26 to 0.44 per unit of vote at every age. So neuron 5 and the newest input's score both
  read the register's total.

## 7. What this does to our tables

| table | in these units |
|---|---|
| mixture of current and previous runner-up in the runner coordinate, by $e$ and kind of event | Not needed. Nothing that decides reads the runner-up from that coordinate. The output's level $x^\ast$ is $S$ within 0.03 $M$ in every configuration. The coordinate acts as $L5$, and rule 1 holds whatever $L5$ is, so its exact content does not matter as long as it stays below $S$. |
| threshold positions $\rho_n(e)$, overtaking update $c(e)$ | One rule, $\theta' = B\max(\theta, x) + \dots$: a common part from neuron 2 plus a rotating pair read at four phases. |
| $k(e, e_S)$ (appendix A of the overview) | The release of the old maximum, seen at two inputs: about $\cos(42.75°\,d)$ times the rise. Only the mean; the spread is large. |
| tape tables $A(a_M, a_S)$, $B(a_M, a_S)$ | Remembered values by slot: runner-up at $S$, maximum at $S - 0.12\,M$, inputs within $0.2\,M$ of $S$ at their value, the rest at the $L5$ of their arrival. The tables are this profile written in the satellites' Fourier modes. |

## 8. The units I would propose (16 numbers)

| unit | meaning | carried by | read by | changed by |
|---|---|---|---|---|
| $L4$ | the maximum so far (sags by up to 0.4 of the gap at ages 5 to 8) | neuron 2 and the level pattern | neuron 4, comparator 7 | neuron 4's excess |
| excess over $L4$ | $(x_t - L4)^+$ | neuron 4 | neuron 2, comparators 7 and 1, the newest input's score | |
| dent: position and depth (2 numbers) | where the maximum is, and how far it is held down | the comparators' thresholds, and a copy with opposite sign in the satellites | the output; neurons 9, 0, 3 | $\max(\theta, x)$; neuron 4 restarts it |
| current input | $x_t$ | echo | the output; neuron 5 and 9 one step later | replaced every step |
| $L5$ | credit of an unmarked slot, about $0.74\,S$ | runner mode (the register's total against neuron 2) | neuron 5 | rises when inputs are admitted; rule unknown |
| excess over $L5$ | $(x_{t-1} - L5)^+$ | neuron 5 | the output (age 1), the register's entry | |
| remembered values, ages 2 to 9 (8 numbers) | $\max(\text{value}, L5 \text{ at arrival})$; the maximum held down | satellites, plus the dent | the output | shift; release at a new maximum |
| new-maximum flag, one step late | | neuron 9 | thresholds 1 and 6, neurons 0, 14, 11, 12 | |
| one fast number in the core | not looked at | transient | | |

## 9. Guesses that failed, and weak points

- Failed: "what the core writes into the satellites lands at the young end" (it writes along the whole register).
- Failed: "neuron 5 reads newest score minus the average old score": that form explains 69% of its pre-activation, free
  coefficients on the ten scores 77%; the rest is outside the scores.
- Failed: "after a new maximum the other inputs move by a fixed share with spread below 0.2" (sd 0.2 to 0.7).
- Failed narrowly: planting above the runner-up names the planted input in 77% (I wrote over 80%) and lands 0.08 $M$
  short (I wrote within 0.05).
- Failed: my 12:41 guess that the satellites' slow mode is the runner mode. It is 1.025; level and runner are both
  mixtures.
- Remembered values of inputs outside the top two are rough (third: remembered minus true 0.02 [−0.09, 0.29]) and are
  scrambled at a new maximum. The framework says what they are for, not that they are accurate.
- Rules 1 to 3 are measured, not derived from the weights. I do not know why neuron 5's threshold equals the credit
  of an unmarked slot, only that it does.
- No rule for $L5$ itself. The ReLUs of neurons 0, 11, 10 (floors under the maximum's mark) are not placed in the
  table of section 8.
- The 16 readings of section 8 are nearly a coordinate system: on real states one combination is almost constant
  (smallest singular value 0.003 against 0.03 for the next).

## 10. Where I disagree with the brief, and one question for Linda

- "Read the same way at every step" has to allow a reading that moves with the input: "the input that arrived $a$
  steps ago" is read by row $9 - a$. Without that the positions cannot have units at all.
- I would not look for the runner-up's value as a unit in the hidden state. The network never needs it there. It needs
  the comparison "is the new input above the best old one", and that comparison is exact.
- Question: is a unit defined by a reader's comparison (a level in input units) acceptable to her, or does she want
  a direction singled out by the dynamics?

## 11. Files

`juniper_01_weights` (raw weights, how often each neuron is off), `02_blocks`, `03_walk` (thresholds step by step for
seven sequences), `04_votes` (lone maximum; maximum + runner-up; matrix $B$), `05_belt`, `06_levels`, `07_dynamics`,
`08_reader5`, `09_checks` (worked example, uniform inputs, hand-over), `10_mask`, `11_plant`; helper
`juniper_levels.py`.
