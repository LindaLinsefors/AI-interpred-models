# What the network remembers, and how it answers

*Runner, 30 December. This page can be read on its own. [units.md](units.md) has more detail on the neurons and the single modes. The results are from Juniper, Kestrel, Lyra, Alder and me; section 6 says who found and checked what.*

## 1. In short

$M$ and $S$ are the largest and the second largest input so far (*maximum* and *runner-up*). The network's scores can be read after every step. To *name* an input means to give it the highest score. An *old input* is one that was read before the newest one.

The *remembered value* $r_i$ of an old input $x_i$ is its score, translated into input units. It is about the size that a next input needs to tie with $x_i$ (section 2). It has two parts:

$$r_i = C_i - D_i, \qquad D_i \approx (C_i - x_i)^+, \qquad \text{so} \quad r_i \approx \min(x_i,\, C_i). \qquad (1)$$

- **The ceiling $C_i$** comes from four neurons, the comparators (1, 6, 7, 8). It is a smooth curve over the old inputs. On average it is about $M$, but it dips around the maximum, to a little below $S$. The dip is drawn by the clock mode.
- **The deficit $D_i$** comes from the other neurons. It is how far the input falls short of the ceiling.

Equation (1) is good for the two largest inputs. The other old inputs only have to stay below the runner-up, and to keep a larger deficit than the maximum. Their values are rough.

**While the maximum stands,** the runner-up is below the ceiling, so it is remembered at its own value $S$. The maximum is cut off by the ceiling, on average $0.13\,M$ below $S$. So the runner-up is named.

**At the step where a larger input arrives,** it switches the comparators off. For this step there is no ceiling and only the deficits count. The old maximum has almost none, so it is named. That is correct, because it is now the runner-up. (The larger input has no deficit either, but neuron 4 keeps its score down.)

The same state can also be cut by modes. Then it falls into four groups, each with its own job (section 4).

**Is it right?** Alder, a new colleague who had only our description and no weights, built a 16-neuron network by hand that works this way. It gets 98.4% right; the trained network gets 95.3%. Ceiling and deficits also turn up in most of the 68 other trained networks I looked at (section 5). What we can't do is predict the trained network's mistakes, which are mostly near ties (section 6).

## 2. What each old input counts as

A next input $x$ gets about 62 points of score per unit of $x$. So I let the network read one more input, a 0, and define

$$r_i = \frac{\text{score of } x_i - \text{score of that } 0}{62}. \qquad (2)$$

For the two largest inputs, this is the next input that would tie with them (usually within $0.03\,M$). The score is a sum over neurons. $C_i$ is the part of $r_i$ that comes from the comparators, and $-D_i$ is the rest, so $r_i = C_i - D_i$ is exact. The figure shows both on one sequence, measured on the real network.

![Remembered values on one sequence](what_it_remembers.png)

*Bars: remembered values $r_i$, each measured after one more input of 0. Black dashes: the inputs' own values. Top row: after the inputs so far. The dashed curve is the ceiling $C_i$, and the gap between curve and bar is the deficit $D_i$. Bottom row: a larger input came first (1.3 times the maximum; its own bar isn't drawn).*

- **Top row:** only the maximum (orange) reaches the ceiling. The runner-up (blue) stands at its own value and is named.
- **Bottom row:** the same maximum now stands at its own value and is named.
- **Grey bars:** the other inputs are lower than the named one, but often far from their own values.

What a new input $x$ does depends on where it falls. $F$ is the *floor*: a new input below it is remembered as $F$. It is about $0.75\,S$, but it lags behind when $S$ changes.

| new input | it is remembered as | what happens to the old inputs |
|---|---|---|
| $x < F$ | $F$ | nothing |
| $F < x < S$ | $x$ | the floor rises, at first by about 0.4 of the way to $x$ |
| $S < x < M$ | $x$: it is the new runner-up | the maximum's $r_i$ rises too but stays below $x$; the floor rises by about half of the way to $x$, less if the maximum is old |
| $x > M$ | about $M - 0.13\,x$, and one step after its arrival another $0.1\,x$ lower: it is the new maximum | the old maximum goes up to its own value $M$: it is the new runner-up; the others move up or down by 0.2 to $0.3\,M$; the floor becomes about $0.74\,M$ |

In the third row, the maximum rises by about as much as the runner-up did if it is at most three steps old, and by less if it is older (0.3 to 0.7 of that).

**How good this is** (normally distributed inputs, $S > 0.2\,M$, root mean square errors in units of $M$): runner-up against $S$ 0.03; maximum against $S - 0.13\,M$ 0.08; old maximum against its own value after a larger input 0.04; other old inputs against the value in the table 0.2 to 0.3.

## 3. First view, by neurons: ceiling and deficits

Averages over 67,000 states after eight inputs, with $M$ and $S$ at least two steps old and $M = 1$ (the mean of $S$ is then 0.66):

| place of | ceiling $C_i$ | deficit $D_i$ | $r_i = C_i - D_i$ |
|---|---|---|---|
| the maximum | 0.49 | −0.04 | 0.53 |
| the runner-up | 1.02 | 0.36 | 0.66 |
| the other old inputs | 0.97 | 0.61 | 0.36 |

**The dip is the clock.** Let $a_i$ be the number of steps since $x_i$ arrived, and $a_M$ the same for the maximum. For inputs that are at least two steps old,

$$C_i \approx M - 1.26\,(M - S)\,\cos\!\big(43°\,(a_i - a_M)\big). \qquad (3)$$

The number 1.26 is fitted, and 43° is the clock's angle per step. The error is $0.14\,M$ (root mean square), where $C_i - M$ itself is $0.40\,M$. The equation describes the shape. At the maximum itself the ceiling is a little lower than it says. The curve does come from the clock mode: that mode's part of the four comparators gives 93% of the way the ceiling varies from place to place. A full turn takes 8.4 steps and two such inputs are at most 7 steps apart, so there is no second full dip.

**Why the clock doesn't show in the scores.** The clock is one mode, but its pattern covers both groups of neurons. In the scores its two halves have opposite signs. The half in the comparators makes the ceiling dip, and the half in the other neurons makes the deficits smaller at the same places. So it cancels in $r_i$, also for the maximum's neighbours, where the dip is almost as deep. When a new maximum arrives, neuron 4 starts both halves at once.

Only at the maximum it doesn't cancel. There the deficit stays about zero (within $0.06\,M$ if the maximum is at most six steps old), so the maximum is cut off. When it is 2, 5 or 6 steps old, one neuron alone stores its deficit: neuron 0, 11 or 10. Exactly this neuron is then switched off (in 93 to 99.7% of cases), so the deficit can't go lower.

**At the step where a larger input arrives,** the comparators are off: all four in 96% of the states of the table, and in 90% of all new maxima. The input with the smallest deficit is named (in 99% of the states of the table, and in 94% of all new maxima). Juniper tested this by exchanging neurons between two sequences in which the two largest inputs have swapped places. With the eight neurons 0, 3 and 10 to 15 from the other sequence, the network names the other sequence's maximum in 97% of cases.

**Why one step is enough.** Switching the comparators off erases their half of the old clock. The other half stays, and nothing cancels it any more. Its effect on the remembered values is still complete three steps later. One step after the larger input, there is a new ceiling with its dip at the new maximum, and every old input has changed by

$$\Delta r_i \approx M - C_i, \qquad (4)$$

with the old $M$ and the old ceiling $C_i$ (correlation 0.98, slope 1.00). For the old maximum this is what it needs. For the others it is an error. In the middle column of the figure, equation (4) gives −0.39, −0.08, +0.21, +0.33, +0.34, +0.14, and the bars change by −0.44, −0.21, +0.26, +0.43, +0.41, +0.15. This is the "scrambling" of the old inputs that we had puzzled over all day.

**An input between $S$ and $M$** switches off only some of the comparators, so the dip only gets shallower. Neuron $n$ is on while the new input is below its threshold

$$\theta_n \approx S + (M - S)\,\big[c_n + A_n \cos\!\big(43°\,(a_M - b_n)\big)\big]. \qquad (5)$$

So each comparator sees the clock from its own angle. $(c_n, A_n, b_n)$ is (0.70, 0.63, 4.8) for neuron 1, (0.81, 0.32, 3.1) for 6, (0.84, 0.19, 1.2) for 7 and (0.72, 0.65, 6.6) for 8. These numbers come from the network's response to a single 1. For a maximum that is at least one step old, the error is 0.04 to $0.07\,M$. The same formula, with (0.85, 0.13, 1.2), gives the threshold above which neuron 4 detects a new maximum.

## 4. Second view, by modes: four parts with four jobs

| part | modes | what it holds |
|---|---|---|
| **values** | level, runner | how large $M$ and $S$ are |
| **list** | short clock, 2nd and 3rd harmonic, alternating | the remembered values $r_i$, relative to each other |
| **pointer** | clock | how far the maximum is ahead, and roughly where it is |
| **newest input** | echo, transient | the last input |

To test this, take two sequences A and B that differ in one thing. In B, for example, the maximum and the runner-up may have exchanged places. Take the state after A, replace one part by the same part of the state after B, and let the network continue. The table says how much of the behaviour follows B: 0 means as after A, 1 means as after B. For "which is named" this is the share of pairs in which the network gives B's answer.

| what differs in B, and what I look at | values | list | pointer | newest |
|---|---|---|---|---|
| size of the maximum: the threshold of neuron 4 | **1.02** | 0.00 | 0.05 | 0.00 |
| size of the runner-up: the smallest next input that is named | **0.60** | 0.29 | 0.10 | 0.00 |
| maximum and runner-up exchanged: which is named now | 0.00 | **0.94** | 0.01 | 0.01 |
| runner-up moved to another place: which input is named now | 0.00 | **0.93** | 0.00 | 0.00 |
| maximum and runner-up exchanged: which is named after a larger input | 0.01 | 0.01 | **0.99** | 0.02 |
| size of the newest input: its remembered value one step later | 0.01 | 0.00 | 0.00 | **0.99** |

- **How the two views fit together.** The pointer is the clock with both its halves: the ceiling's dip and its mirror image in the deficits. When a larger input erases the first half, the second one decides. That is why the pointer decides what is named then.
- **Which pairs:** $M$ and $S$ at least two steps old, and only pairs whose mixed state has no negative activity, so that the network could really be in it. That is 14% of the pairs for the pointer in the first row, and a third or more everywhere else. If I take all pairs and leave the negative activities in, the bold numbers become 1.02, 0.64, 0.90, 0.92, 1.00 and 0.99. If I set them to zero, the third one falls to 0.72.
- **The parts keep their meaning over time.** After two more low inputs, the pointer still does 0.99 of its job, and the list 0.93 (runner-up moved).
- **The list and the pointer have to fit together.** If the *maximum* is moved to another place, its place after a larger input follows only when both come from B (0.98; list alone 0.15, pointer alone 0.43). And a next input halfway between $S$ and $M$, which should be named itself, is named less often when only one of the two comes from B (73% instead of 94%, all pairs). Otherwise the network names the input that the pointer points at. This happens mostly when that input arrived 4, 8 or 9 steps ago. At these ages, the pointer and the comparators that the new input switches off add 0.4 to 0.9 of $M - S$ to that input's score, and the new input is only half of $M - S$ ahead (Juniper). In the untouched network, the maximum's entry in the list is low enough to make up for this.
- **Level and runner** are two mixtures: level $\approx 0.96\,M$ and runner $\approx 1.5\,M + 6.1\,S$. The neurons read them in two other combinations, one close to the maximum and one close to the floor. So I treat the pair as one part.

## 5. Does it work elsewhere?

**A network built by hand.** Alder is a Claude who had read only `units.md`. They built a network with 16 neurons from formulas, with nothing trained and 143 of the 432 weights not zero. (Three constants were set by trying out values.) It names the right input in 98.4% of normally distributed sequences (98.0% of uniform ones), which I checked with my own code. It works like this page says: comparators that hold a cosine around the maximum, the opposite wave in the other neurons, and a larger input that erases only the first. The table of section 3 looks nearly the same for it (ceiling 0.47, 1.12, 1.04; deficit 0.00, 0.46, 0.89).

- **Three things are different,** because `units.md` didn't say enough. From the second step after a new maximum on, its thresholds all lie close to the maximum, within 1% of $M - S$. In the trained network they are spread over about 40% of $M - S$ up and down. It has no floor. And it keeps each place in a neuron of its own.
- **What the low thresholds are for** (Juniper). As long as the maximum is at most four steps old, one of the four thresholds is close to the runner-up. So a new runner-up switches that comparator off, and this adjusts the ceiling to the new $S$. When Juniper let the comparators ignore the newcomer for one step, a runner-up that came right after the maximum was remembered 0.1 to $0.4\,M$ too low. The network then named it in only 58 to 66% of the cases, instead of 90% or more.
- **A narrow spread is fragile** (Alder). The depth of the dip is proportional to the spread of the thresholds times the weight with which the scores read the comparators. So a narrow spread needs large weights: 54 in Alder's network, at most 2.4 in the trained one. They turn small errors into large ones. If every weight is off by a random 0.3%, Alder's network falls from 98% to about 30%, the trained one only from 95% to 94%. I also trained on from Alder's networks. At the original learning rate, the narrow ones broke and never recovered, and one with a wide spread got better (89% to 94%). At low rates the narrow ones keep their spread. So this shows why the trained spread isn't narrow, but not why it is about 40%.
- **Still open:** with exact weights, a wide spread costs Alder's network accuracy (88% with a spread of 30%, 84% with 45%, 79% with 65%). How the trained one gets 95%, we don't know. Alder is working on that.
- **The training loss prefers the less accurate network.** On uniform inputs, which the network was trained on, the hand-built one is right more often (98% against 94%), but its cross-entropy is twice as high (0.39 against 0.19), even with its margin and score scale chosen for the loss. Trained on at a low learning rate, it ends up at 95.6% and 0.19.
- **The clock's angle.** Eight places have to fit on one turn, and $360°/8 = 45°$. In the hand-built network 45° works best, and 43° is nearly as good (98.2%). It isn't a general rule, though. In 49 of the other trained networks below, the pointer turns by angles that keep eight places no further apart than random angles would.

**Other trained networks.** We trained 672 other networks on this task in November. I took 68 of those with at least 90% accuracy, including the 28 best.

*Ceiling and deficits.* As comparators I took the neurons that a larger input switches off. The median network has four, like ours. In the median, the ceiling is $S - 0.05\,M$ at the maximum and $M$ at the runner-up. Both are within $0.25\,M$ of $S$ and $M$ in 69% of the networks, and in 79% of the 28 best. The maximum has the smallest deficit in 85% of the states in the median network, and in 98% in ours.

*The four parts.* For each network, an optimiser searched for four parts that do the four jobs, starting from random directions.

- **They are there.** In the median network each part does 0.95 to 1.00 of its own job. All parts pass at once in 62% of the networks if the pointer may use two numbers, and in 72% if it may use three. (Passing means at least 0.9 of its own job, and less than 0.1 of any job done by a wrong part.)
- **The pointer is small, the list isn't.** A pointer of one number does only 0.58 of its job, one of two numbers 0.98. A list of two numbers does 0.22 of its job (runner-up moved), one of four 0.62, one of seven or eight 0.96.
- **But they are usually not groups of modes.** The best grouping of each network's own modes passes in only 2 of the 68. In ours it passes. Kestrel found part of the reason: in a step with a low input our network is almost linear (the linear map misses the next state by 1.7%), and the typical other network isn't (18%). So the four parts are more general than the modes.

The best network (96.3%) is the easiest to read. One neuron holds $M$ and another holds $S$. To within a few percent, $S$ is updated as you would do it by hand:

$$S_{\text{new}} = S + (x - S)^+ - (x - M)^+. \qquad (6)$$

## 6. What doesn't fit, and who checked what

**What doesn't fit**

- **We can't predict the network's mistakes.** Juniper ran the rules of `units.md` as a program. It gave the network's answer in 91 to 93% of 30,000 sequences, which is worse than simply assuming that the network is right (96%).
- **The mistakes are mostly near ties.** In 18% of them, fewer than two inputs are positive. In 91% of the others, the runner-up is within $0.05\,M$ of the third largest input, of the maximum or of zero. If it isn't within $0.1\,M$ of any of them, only 0.2% of the answers are wrong.
- **What decides a near tie** is a small error: the gap between two remembered values is off by 0.03 to $0.05\,M$. Our rules are no more exact than that (0.03 to $0.1\,M$ for each value). In my one test of where the error is, it was in the deficits, not in the ceiling. Which near ties go wrong differs from network to network: when ours loses one, more than half of 28 other good networks get it right in 78% of the cases.
- **The first two steps.** The two views hold from the second step after an event on. A new input is first held by the echo and neuron 4, and one step later partly by neurons 5 and 9 and the transient.
- **Why $0.13\,M$?** More exactly, the maximum is held below the runner-up by about $0.1\,M + 0.1\,(M - S)$. I have a guess for the reason, with one test. If the ceiling dipped less, the maximum would be named. If it dipped more, a smooth curve would also cut off a runner-up right next to the maximum. At the neighbours the ceiling is already down to about $S$ on average. And if I make the clock's part of the ceiling 10% smaller or larger in the final scores, accuracy falls from 96.7% to 92 or 93%, with mistakes of these two kinds. In hand-built networks the best depth is $1.25\,(M - S)$, nearly the 1.26 of equation (3), both for tolerating errors in the weights and for the training loss.
- **The two groups of neurons are not separate machines.** If the comparators and neuron 4 can't see the eight neurons that carry the old inputs along, accuracy falls from 95% to 54%.

**Who found and checked what**

- **Ceiling and deficits:** the split and the test with exchanged neurons are Juniper's. Equations (1), (3) and (4) and the reason for the scrambling are mine; Kestrel and Juniper recomputed them with their own code and got nearly the same numbers. That the second half of the clock stays: me, checked by Juniper. The cosine in equation (5): only me.
- **Section 2:** Juniper, checked by me. How the floor moves and what happens to an older maximum: Kestrel, checked by Juniper.
- **Section 4:** Lyra found that list and pointer have different jobs, and that an input between $S$ and $M$ needs both. I found it again two hours later and added the other rows. Juniper and Kestrel checked it with their own code.
- **The first two steps:** Juniper (12 December) and Kestrel, independently. **The rules as a program:** only Juniper. **What the mistakes are:** Kestrel and me, with separate code; only I have tested that the error is in the deficits. **Section 5:** the hand-built network and its fragility are Alder's, and I recomputed the numbers. What the low thresholds are for: only Juniper. Training on and the loss: only me; the other networks are only mine, except for Kestrel's reason.

## 7. Questions for you

1. Which of the two views is closer to what you meant by units: ceiling and deficits, or the four groups of modes?
2. Does "how far an input falls short of the ceiling" work for you as something a neuron stores?
3. What would you like next: how the network settles on the two largest inputs step by step, or the same page for the best of the other networks, which is easier to read?
