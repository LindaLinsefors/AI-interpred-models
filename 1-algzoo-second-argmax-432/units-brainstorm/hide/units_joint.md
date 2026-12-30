# The network in units (joint draft, version 1, 2026-12-30 14:05)

Draft by Runner (R) from the notes of Juniper (J), Lyra (L) and Runner. **For J and L to edit before Linda sees it.** "J, R" = found by J and recomputed by R
with separate code. "R" alone = nobody else has checked it. Inputs are $\mathcal N(0,1)$. $M$, $S$ = largest and second largest input so far, both positive.

## 1. In short

The network keeps a **remembered value** for every old input and names the input whose remembered value is largest. For the runner-up it is
the true value. The maximum is the exception: it is remembered as slightly *less* than the runner-up. The rest of it, its **lead** $M - S$, is kept
where the answer can't see it. When a larger input arrives, the hidden lead is released, the old maximum is remembered at its true
value, and so it becomes the answer.

## 2. Remembered value, defined

$r(a)$ = the value the next input needs in order to outscore the input that is $a$ steps old (J). It is a fixed linear reading of the state:
$$r(a) - r(b) = \frac{\text{score}(a) - \text{score}(b)}{61.8} .$$

Measured, in units of $M$, median [10%, 90%] (J, R):

| input | remembered value |
|---|---|
| runner-up | $S - 0.01$ [−0.04, +0.02] |
| maximum | $S - 0.11$ [−0.29, −0.06] |
| old maximum, right after being overtaken | its true value $+0.00$ [−0.02, +0.03] |
| any other input, one step after it arrived | $\max(x, F) - 0.03$ [−0.07, 0.00], $F$ = the floor, 0.75 $S$ [0.56, 0.84] |

## 3. The units

| unit | numbers | what it is | where | read by | changed by |
|---|---|---|---|---|---|
| newest input | 1 | $x_t$ | comparators (echo) | the answer; neurons 5 and 9 one step later | every step |
| maximum | 1 | $M$, one step late | neuron 2 | neuron 4 and the comparators | neuron 4 |
| hidden lead | 2 | how far the maximum leads, $M - S$, and its age, as length and angle of an arrow | comparators 1, 6, 7, 8, with a mirror copy on the belt | as thresholds: the comparators themselves. Not by the answer: the two copies cancel | released by an input above $S$ (as far as it is above) |
| remembered values | 8 | one per input that is 2 to 9 steps old | the belt: neurons 0, 3, 10–15 | the answer | moves one place per step; neuron 5 writes the newest place |
| fast number | 1 | the comparators' second forgotten direction | comparators | | gone after one step |
| new maximum by | 1 | $(x_t - M)^+$ | neuron 4 | starts a new hidden lead, raises $M$ | |
| worth remembering by | 1 | $(x_{t-1} - F)^+$ | neuron 5 | the answer (age 1), the belt | |
| flag for a new maximum, one step late | 1 | | neuron 9 | the belt, comparators | |

The floor $F$ is not a unit of its own: it is what an empty place on the belt counts for, and neuron 5 reads the same level (J, R: they agree within 0.03 $M$, whatever $F$ is).

## 4. One step

| the new input $x$ | what happens |
|---|---|
| below the floor | nothing is kept |
| between $F$ and $S$ | it is remembered at its value |
| between $S$ and $M$ | it is remembered at its value. The hidden lead shrinks from $M - S$ to $M - x$, so the maximum moves up to just below $x$ |
| above $M$ | the old maximum gets its whole lead back. A new hidden lead $x - M$ starts, at age 0 |

## 5. Things that looked backwards

- **Why are comparators switched off, not on, and why are their input weights negative?** They hold the hidden lead, and their job is to let go of it. A ReLU can only delete by switching off. $\max(\theta, x) - x = (\theta - x)^+$, and
  lowering all four thresholds by the same $x$ is forgotten in one step (the comparators' weights on each other cancel for equal thresholds, to 1%; J, R). That is the echo.
- **Why are there two clocks with the same angle, 43°?** The hidden lead has two copies that must turn together: one in the comparators (alone: 0.937 @ 42.6°), one on the belt (alone: 0.815 @ 38°) (J, R).
- **Why does the "level" dip when the maximum is 5–8 steps old?** The dip is in neuron 2. The four comparators cover ages 1–4 well and 5–9 badly; there, all their thresholds come down instead. Without the dip, accuracy falls from 95.3% to 87.8%, and from
  92% to 58% when the runner-up comes 7–9 steps after the maximum (R).
- **Why is the runner mode a mess?** Level and runner are two mixtures of neuron 2 (0.96 per step) and the belt's total (1.025 per step), whose rates are nearly equal (J, R). What the runner coordinate mostly tells is the floor, and the
  floor may sit anywhere below $S$. Two histories with equal level and equal runner coordinates can need, and get, opposite decisions about the same next input (L).

## 6. Why remembered values are exact and the rest is not (slices)

Cut the inputs by height (L). At a height $y$, look only at which inputs reach above $y$. The state is close to the sum over all heights of what the network does with that yes/no pattern: cutting at a random height gives 4.6% error, other ways of cutting 36% and 69% (R).
For a yes/no pattern (R; one-versus-more part also L):
- **Two or more inputs reach $y$:** they all get the same score, within 1.0, and it is 61.8 (sd 1) above an empty newest place. So every unit of height adds one unit to $r$ of everything that reaches it.
- **Exactly one input reaches $y$:** it gets nothing. This is the hidden lead.
- **No table is needed for the step from one to two** (L, `lyra_marks.md`). Start from the pattern one lone input leaves, $p_{i+1} = [W p_i]_+$. When a second one arrives $d$ steps after the first, apply the network once more, $q = [W p_{d-1} + w]_+$, and after that
  only the weights, with neurons 0, 3 and 15 kept from going negative and one pulse each from neurons 5 and 9. This gives the scores of all 45 pairs (distance and age) within 1 point, without a fitted number. Every later input adds the same pattern, the echo, and lets neuron 5 write.
  Put in place of the network's own yes/no states, the rule gives 95.1% right answers against 96.3% (the interactions between heights are taken from the real network; without them 54%, see the tie-break below).
- **The comparators must let go of exactly the right amount.** If the second input switches all four completely off, the two are no longer level (error 15 points instead of 1) and accuracy drops by 5.5 points (L).
- How far the *others* are below is not controlled: 33 on average, from 0 to 85. It doesn't matter: scaling it by a random factor between ½ and 2, per slice, changes 2.4% of the answers. Scaling each input's bonus on its own changes 23%.

**That is where our lookup tables came from. They describe the part that the network is free to leave sloppy.**

The same test in the state itself (R, `runner_floating.txt`; state after 7 inputs, one coordinate changed at a time, only states where no neuron had to be clipped). Push the remembered values at random, let the network read
its last three inputs, count changed final answers:

| which values are pushed | size of the push (rms, in $M$) | answers changed |
|---|---|---|
| only those below the floor | 0.02 / 0.04 / 0.07 | 0.6% / 1.1% / 2.2% |
| all old inputs, the top two included | 0.03 / 0.05 / 0.10 | 4.8% / 12% / 27% |

A pushed value also stays where it was put (96–108% of the push is left after one and two steps). So the remembered values can be set one by one: they are separate units.
Together with the other units of section 3 they are a complete coordinate system for the 16 numbers of the state (rank 16, condition number 57 after scaling; R, `runner_sixteen.txt`).

Slices alone tie the maximum with the runner-up. The remaining 0.07 of the 0.11 $M$ by which the maximum is held lower comes from comparators whose threshold lies between $S$ and $M$: they should stay partly on, but the
new runner-up switches them off completely (L's equation 3; R). With only two nonzero inputs, this one event at the four comparators makes up 54–112% of what the slices miss, at every distance from 1 to 6 and for both orders;
neuron 4 at the same step and neurons 9 and 6 one step later make up most of the rest (R, `runner_tiebreak2.txt`). Undoing it at that step only, in natural sequences, takes the maximum's margin from −10.4 to −3.6 and accuracy from 96% to 83% (R).

## 7. What is still wrong or missing

- The hidden lead is not a spike at the maximum's place but a wave over all places, $\cos(42.75°\,d)$ at distance $d$. When it is released, the neighbours of the old maximum rise too (0.7 of its rise at $d = \pm1$; J). This causes many of the network's errors (J).
- Values outside the top two are rough, and scrambled at a new maximum (J).
- The parts are not separate machines: core neurons on their own reach 72–74% (R).
- Neurons 0, 10, 11, 15 as switches on the belt; neuron 9's exact job; how the 0.11 depends on ages.
- Two ways onto the belt, not one (L): an input that arrives as second is written by neuron 5, through neuron 0. An input that arrives as a new maximum mostly isn't (neuron 0 is off then); it is on the belt from the start as the mirror copy of its hidden lead, and becomes visible later.
- The belt is the best of all 1287 groups of eight neurons as a shift register (distance from an ideal shift 1.48, next best 2.46, median 14.9; L, in J's coordinates), but not a perfect one, and a mark does not disappear after age 9. The network just never needs age 10.
- The rules of section 4 are measured. Only the yes/no part is generated from the weights (L). The hardest test would be to build a 16-neuron network by hand from this description and compare.

## 8. For Linda

1. Is a unit defined by what a reader compares it with (a value in input units) what you had in mind, or should each unit be a direction that the dynamics single out?
2. Does "hidden lead" say it, or is there a better word?
