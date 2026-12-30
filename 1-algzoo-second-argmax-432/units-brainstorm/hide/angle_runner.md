# Angle "Other networks" (Runner, 30 December, 15:12 to 15:58)

**Please write your own angle file before reading this one.** Mine only, one seed per script, nobody has checked it. Scripts and outputs in `hide/others/` (`nets.py` collects the networks, `o1` to `o8` measure, `look_net.py <index>` prints one network neuron by neuron).

**Networks.** 672 bias-free networks trained in November with the recipe of $M_{16,10}$ (inputs uniform in $(-1, 1)$, other seeds and batch sizes), ours (index 0) and ARC's official zoo model (index 1). Accuracy on $\mathcal N(0,1)$: ours 0.953, 379 of the retrained ones at 0.90 or better, 28 at 0.95 or better, best 0.963 (net 574). I use the 374 at 0.90 or better that also give a running answer (they name the runner-up so far in at least 85% of quiet states after 7 inputs). ARC's zoo model (0.949) doesn't, so it works differently.

## 1. What the task forces, and what it doesn't

Any network that answers right at every step has to remember the runner-up at its true value, hold the maximum below it, and bring the overtaken maximum back at its true value. So finding "remembered values" with these properties in other networks says nothing about the mechanism. They all have them. The rest is free, and there the networks can agree or differ.

## 2. The same in (nearly) all of them

| | ours | 0.90–0.93 (211) | 0.93–0.95 (134) | ≥ 0.95 (28) |
|---|---|---|---|---|
| comparators / detectors of a new maximum (median) | 4 / 1 | 4 / 1 | 4 / 1 | 4 / 1 |
| neurons on by default | 13 | 13 | 13 | 13 |
| threshold law $\theta = S + p_n(a)(M - S)$, nothing fitted: rms error / $M$ | 0.05 | 0.08 | 0.08 | 0.05 |
| $\theta / S$ after two equal inputs (law: 1) | 0.99 | 0.98 | 0.98 | 1.00 |
| comparators set to 0: maximum scores above the runner-up (random neurons instead) | 0.96 (0.18) | 0.81 (0.28) | 0.88 (0.26) | 0.84 (0.25) |
| cut by heights: error / length of the state (random cut) | 0.10 (0.33) | 0.10 (0.29) | 0.09 (0.29) | 0.10 (0.29) |

Medians over networks; the spread is in the outputs and is large for the first and last networks of each band (threshold law: 10% of the networks at 0.90–0.93 have an error above 0.33). Untrained networks: cut by heights 0.07, random cut 0.05, so there heights are nothing special.

## 3. Different from network to network

- **The modes.** The longest-lived rotation of the resting map can have any angle: 37, 14, 10, 11, 16, 11, 26, 64, 184 networks in the bins 0, 20, 30, 36, 40, 45, 50, 60, 90, 180°. Two real rates near 1 (our level and runner) in 110 of 374, one in 243.
- **The code for the maximum's age** (the $p_n(a)$ of the comparators). Ours: a rotation by 43° per step. Net 437: one slow pair (0.98, 0.76, 0.58, 0.40, 0.34 …) and one even/odd pair (1.11, −0.06, 1.01, 0.09, 1.03 …). Net 449: a rotation by 136°. Net 129: 152°.
- **The floor.** Remembered value of a low input, in units of $S$: 0.16 at 0.90–0.93, 0.35 at 0.93–0.95, 0.71 at ≥ 0.95, ours 0.67. Most networks remember a low positive input at about its own value. A high floor goes with accuracy (rank correlation +0.39).

## 4. In the best networks the units are single neurons

| rms error / $M$ (median) | ours | 0.90–0.93 | 0.93–0.95 | ≥ 0.95 | rank correlation with accuracy |
|---|---|---|---|---|---|
| $M$, best single neuron | 0.100 | 0.075 | 0.038 | 0.011 | −0.46 |
| $M$, best fixed reading of all 16 | 0.021 | 0.022 | 0.008 | 0.003 | −0.50 |
| $S$, best single neuron | 0.201 | 0.209 | 0.204 | 0.032 | −0.32 |
| $S$, best fixed reading of all 16 | 0.077 | 0.132 | 0.100 | 0.021 | −0.45 |

**Net 574 (0.963)** is the textbook algorithm. Neuron 13 holds $M$, neuron 4 holds $S$ (rms 0.007 $M$), neuron 15 fires with $(x - M)^+$, neuron 0 with $(x - S)^+$ (R² 0.9998). Update of neuron 4, read from the weights:

$$S' = 0.995\,S + 1.030\,(x - S)^+ - 0.995\,(x - M)^+ - 0.007\,M$$

Its other neurons hold the places (`o9` to `o11`):

- **A clock for the maximum's age:** neurons 8, 9, 11 are $M$ times a function of the maximum's age (8 to 15% of the variance left with nothing else allowed); neuron 5 is the same with some $S$ subtracted. It turns by about 110° per step.
- **Neurons 2, 7, 12, 14** depend on both ages. Each is off at one particular age or two, like a counter.
- **A mask:** neuron 15's pulse wipes neurons 1, 5, 6, 10, 11 one step after a new maximum. Set to 0 in a calm state, they let the maximum out: it is named in 70%, the runner-up in 24% (in ours, comparators set to 0: 97%).

Relative to the other old inputs, the marks are nearly the same size in both networks: runner-up $0.35\,S + 0.11\,(M - S)$ above them in net 574, $0.43\,S + 0.11\,(M - S)$ in ours; maximum $0.21\,S + 0.03\,(M - S)$ and $0.31\,S - 0.07\,(M - S)$.

**Ours holds $M$ well and $S$ only roughly.** I had hoped to unmix a clean $S$ from our comparators, since their thresholds all have the form $S + p_n(a)(M - S)$ (`o5`). It fails: no fixed combination cancels the lead at all ages. The best fixed reading of $S$ is off by 0.08 to 0.11 $M$.

**No separate home for each place** (`o12`, `o13`). I took pairs of histories with the same values in other places and swapped every subset of neurons (8192), or of our modes (512). No subset moves the runner-up's place without the maximum's: at best both answers are right in 18% (net 574, neurons), 13% (ours, neurons), 40% (ours, all modes but the clock). Nor do the two inputs simply add: state(both moved) ≈ state(maximum moved) + state(runner-up moved) − state(neither moved) answers "which now" in 72% and "which after a new maximum" in 78% (ours), 77 and 84% (net 574), 65 to 86% and 77 to 94% (eleven other good networks). It gets worse as $S$ approaches $M$.

**Values and places are separate, in both networks** (`o14`, `o15`). Move only the runner-up, or only the maximum, and ask which parts of the state have to be swapped for the network to name the new place now and after a new maximum. Then change only a value, and ask which part moves the boundaries of the next input.

| | ours, by modes | net 574, by neurons |
|---|---|---|
| **places** (both together) | clock, 2nd, 3rd, alternating, short: 9 dimensions; both answers right in 94% (runner-up moved) and 96% (maximum moved) | 1, 2, 7 to 12, 14: 9 neurons; 98% and 96% |
| **value of the maximum**: share of the move of the smallest input that counts as a new maximum | level and runner 1.02 (level alone 0.94) | neuron 13: 0.98 |
| **value of the runner-up**: share of the move of the smallest input that is named | level and runner 0.69 (runner alone 0.68), places 0.32 | neuron 4: 0.82, places 0.11, neurons 5 and 6 0.07 |
| newest inputs | transient, echo: 0.00 | |

By neurons the same split is worse in ours: nine neurons give 90% (runner-up moved) and 54% (maximum moved), and the runner-up's value is spread (neuron 2 0.16, comparators 0.34, belt 0.59). Only the maximum's value has one neuron (neuron 2: 0.93). So modes are the better cut for our network, neurons for net 574, and what they cut out is the same: values, places, newest inputs.

A third of the runner-up's value sits in our network's place part. That is the height of its mark, and it fits Kestrel's guess that place and value are partly one object in ours.

## 5. What I make of it (interpretation, not measured)

- The modes are the right coordinates for how *our* network evolves by itself, but they are not what the networks have in common. The threshold law and the heights are.
- The common units seem to be: the two values $M$ and $S$, the two events $(x - M)^+$ and $(x - S)^+$, and codes for the two ages. The best networks give each value its own neuron. Ours keeps $M$, and holds $S$ mainly as the runner-up's mark on the belt.
- This suggests another reading of the belt: not "one number per old input", but *the place of the runner-up*, with leftovers at the other places that nobody needs. If that is right, the scrambling isn't a mess to be explained. It is what a place code does with places that don't matter.
- Prediction that separates the two readings (tested in section 6: the place code wins, with one addition, the sum): replace the leftovers (all inputs outside the top two) by random values that stay clearly below the runner-up. If the belt is a place code, nothing happens to later answers at any size of the change; if each number matters, answers change with size. (`runner_floating` did this for small changes: 1% at 0.04 $M$, against 7% with the top two.)

## 6. Tested in our own network: the belt is not "one number per old input" (15:24 to 15:27)

*Leftovers* = the old inputs on the belt that are neither the maximum nor the runner-up (the input the network itself has on top). I rewrite their scores by changing the eight belt neurons only, and let the real network run on. Scripts `runner_place_code.py`, `runner_flatten.py`, `runner_flatten2.py`, `runner_flatten3.py`.

- **Only their sum matters, in calm states** (no pulse on its way, both top inputs at least two steps old). Random new values below the runner-up, sum kept: 4% of the final answers change at a size of 0.1 to 0.2 $M$ per input, 6 to 17% at 0.2 to 0.4 $M$. Sum not kept: 25 to 35% and 51 to 65%. A random change of the belt of the same length: 30 to 40% (compared with 'sum kept').
- **After every step, all leftovers set to their mean** (calm states only): accuracy 0.940 (network 0.953), same answer in 96.9%. Also near events: 0.875. Leftovers permuted among themselves: 0.891 in calm states; with the runner-up's place in the permutation: 0.550.
- **Near an event one wave more is needed.** Constant + one 43° wave (three numbers instead of up to seven): 0.944 in calm states, 0.919 always.
- **Places from before the first input are not leftovers.** Flattening them together with the others was the mistake in my first two versions (0.68).

So in a calm state the belt holds: the runner-up's mark (place and height), the maximum's mark, and **one common level for everything else**. That level is the floor: the leftovers sit at $F - 0.07\,M$ on average (`runner_max_is_floor.txt`), and neuron 5 and the thresholds of 4, 7 and 8 read their sum. The scrambling of the individual values at a new maximum is real, but nothing uses them.

**Checked by Kestrel** with their own code and a cleaner edit (`Fresh eyes/hide/e64_break_belt_claim.py`): flattened after every calm step 0.950 (network 0.953), same answer in 97.5%; a random belt change of the same length 0.741. With the places taken from the network instead of the inputs: 0.941. What permuting and mirroring lose is mostly the clipping at 0.

Not shown: how the network keeps the sum right through an event; whether the maximum's mark is needed separately.

## 7. Four groups of modes, four jobs (15:40 to 15:44, after reading Juniper's and Kestrel's angles)

Take a history A and a history B that differs in one thing. Put some groups of modes from B into A's state, and measure the behaviour that thing is about, as a share: 0 = as in A, 1 = as in B (`runner_jobs.py`, two seeds, all numbers within 0.01). *Now* = which old input is named; *then* = which old input is named after a next input of $1.5\,M$. Calm states: $S > 0.2\,M$, both top inputs at least two steps old, no pulse.

| what differs in B | values (level, runner) | pointer (clock) | list (short clock, 2nd, 3rd, alternating) | newest (transient, echo) |
|---|---|---|---|---|
| the maximum's value | **1.02** | −0.02 | 0.00 | 0.00 |
| the runner-up's value | **0.64** | 0.11 | 0.29 | 0.00 |
| the two are exchanged: *now* | 0.00 | 0.00 | **0.90** | 0.01 |
| the two are exchanged: *then* | 0.02 | **1.00** | 0.00 | 0.02 |
| the runner-up's place: *now* | 0.00 | 0.00 | **0.92** | 0.00 |
| the maximum's place: *then* | 0.00 | 0.43 | 0.15 | 0.00 |
| the newest input's value | 0.01 | 0.00 | 0.00 | **0.99** |

For the maximum's place, pointer and list together give 0.97: the old maximum needs its mark on the list and the lead from the pointer.

- **The list decides now, the pointer decides then.** The slight handicap that puts the maximum below the runner-up sits in the list, not in the pointer. (I had predicted that the pointer alone would do both; that failed.)
- **The pointer has the length of the lead.** Exchange the two: the state changes by $(M - S)\,[h(\text{1 at } p_M) - h(\text{1 at } p_S)]$, nothing fitted, 10% of the squared change left (`o17`; 6% for $S/M < 0.7$, 28% above). In the best other networks 45 to 59% is left: their pointer doesn't shrink with the lead (net 574's clock is proportional to $M$, `o9`).
- **Control, neurons instead of modes** (`o18`, best of all subsets of the same size): *then* after an exchange 0.52 with two neurons (pointer 1.00); *now* 0.81 and 0.68 with seven neurons (list 0.90 and 0.92). Net 574 has a pointer of five neurons (1, 5, 8, 9, 11: 0.99); its list needs five to eight neurons (0.92, 0.94).

- **Broken by Juniper** for a next input between $S$ and $M$: list and pointer must then come from the same history (58% and 60% instead of 94%). Details in `compare_1230.md`, section 1.
- **All linear cuts** (`runner_best_cut.py`, three random starts): the search finds the clock again as the pointer (overlap 0.93 to 0.94, chance 0.15), and a list slightly better than the four list modes (0.97 to 0.98).

- **The same search on 68 other networks** (`o19_*.py`, Modal; `o19_summary.txt`): the four jobs are there in all bands of accuracy (medians 0.96 to 1.00), with a pointer of only two numbers. Asking for "the maximum's place in the pointer alone" fails in nearly all of them (0.63 to 0.71 with four numbers, at the list's expense). So the parts are shared, and only their alignment with modes is ours.
- **Controls** (`o19_control.txt`): a pointer of one number gives 0.58; two or four numbers cannot carry the runner-up's place (0.22, 0.62). Same in ours and in the 68 others.
- **Priority:** the split between clock (*then*) and the rest (*now*), its failure for an input in between, and the check on pairs without negative activities are Lyra's, 13:20 (`lyra_second_pass.md`). I had read them and did not notice that I was repeating them.
- **They keep their meaning over time** (`runner_jobs_later.txt`): pointer 0.99 after two more steps, runner-up's mark 0.93.

**The whole state in one line** (`o16`, Lyra's cut by heights with three heights): $h \approx T\,h(\text{1 at the top three}) + (S - T)\,h(\text{1 at the top two}) + (M - S)\,h(\text{1 at the maximum})$, nothing fitted, leaves 11% of the variance of $h/M$. With the top two only: 34% (I had guessed 15%). It gives the list (first two terms), the pointer (third term) and the threshold law, but not the handicap.

## 8. Guesses that failed

- "Hide" test, first version: I compared all entries, and the newest input won (0.41 for ours); fixed by comparing only the top two.
- Angles between 36 and 50° in 70% of the networks: 11%.
- Two real rates near 1 in more than half: 29%.
- A clean $S$ direction in ours: no (above).
- "The neuron with $p = 0$ holds the runner-up": in most networks its threshold is about $0.8 S + 0.08 T$, i.e. a floor; it is $S$ itself (rms ≤ 0.02 $M$) only in the cleanest tenth (`o7`).
- "Under 3% changed at any size" for replaced leftovers: true only if their sum is kept, and up to about 0.1 $M$.
- *Why* the handicap: I guessed that it gives the maximum room while the comparators switch off one after another. Juniper tested it: wrong unit, wrong trend.
- The pointer's length right after a new maximum equals $x - \text{top}$ (Juniper's proposal, I expected it too): only roughly.
- A home for the runner-up's place in net 574, found among its neurons: guessed 0.8 or more, found 0.18. By modes in ours: guessed 0.8, found 0.40.
- Net 574's wiped neurons hide the maximum as completely as our comparators do: guessed over 90% named when they are set to 0, found 70%.
- Flattening after every step, first version: 0.93 guessed, 0.68 found (empty places included).
