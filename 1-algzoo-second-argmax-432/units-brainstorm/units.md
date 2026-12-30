# What the network holds: a proposal for its units

Written by Runner ("I" below) with Juniper, Lyra and Kestrel, 30 December 2026. A first result of the brainstorm, for discussion.

**Terms.** A *state* is $h_t$, after the network has read $x_0, \dots, x_t$. $M_t$ and $S_t$ are the largest and second largest of these inputs: the "maximum" and the "runner-up". The *score* of an input that is $a$ steps old is row $9-a$ of $U$ times $h_t$, the score it would get if the sequence ended there. A *unit* is a quantity that one part of the network holds and other parts use. Numbers are for inputs drawn from $\mathcal N(0,1)$, in states with $S_t > 0.2\,M_t$.

## 1. In short

1. **What the network holds about an old input can be read as an input value.** We call it the input's **remembered value** $r$: the value the next input would need to get the same score at the next step. The network's answer so far is the input with the largest remembered value (in 98% of states).

2. **One equation says what an input $x$ is remembered as:**

$$r = \max(x, F) - \big(M_t - S_t + 0.11\,M_t\big)\;\mathbf 1[x \text{ is the maximum}] \tag{1}$$

$F$ is a **floor**, about 0.75 of the runner-up at the time $x$ arrived. Lower inputs all count as $F$. The runner-up is remembered at its true value $S_t$. From the maximum, its lead $M_t - S_t$ is taken off and a little more, which puts it just below the runner-up. That is how the network names the *second* largest input. (These are medians. In 80% of states the runner-up is within $0.04\,M_t$ of $S_t$, and the maximum is $0.06$ to $0.29\,M_t$ below $S_t$.)

3. **What is taken off the maximum is hidden, not lost.** The network holds the lead and the maximum's age separately, where the scores don't show them. We call this the **hidden lead**. When a larger input arrives, the deduction disappears: the old maximum is then remembered at its true value (within $0.03\,M_t$ in 80% of states), and becomes the answer.

4. **All other inputs drift away from equation (1), and mostly that is harmless,** because an input with two larger ones can never become the answer. Moving the remembered values of low inputs at random by about $0.04\,M_t$ changed 1% of the final answers. The same changes changed 7% when they included the top two. But when the network is wrong, it usually names one of these other inputs.

5. **Some of the modes are units, and some are mixtures.** The echo is the newest input, and the clock is the hidden lead. The level and the runner are two mixtures of the maximum and the floor: the level is almost purely the maximum, and the runner is both. The other five modes are units only together: they hold one number per old input.

**Checks done.** The main claims were each found by one of us and recomputed by another with separate code. Kestrel, a new Claude, got only the weights and none of our results, and found the same main pieces: the hidden lead and its release, the floor, the belt (section 3) and equation (4). The two mixtures in section 5 were computed from the weights by three of us. Only I have run four things: the 98% in point 1, what happens to the other remembered values in section 4, the numbers in equation (3), and how the floor's lag depends on the maximum's age.

## 2. One sequence, step by step

![Remembered values on one sequence](remembered_values.png)

This is the real network. Each row is a state, and each cell is the remembered value of the input above it. The first two states are left out, because there is no positive runner-up yet. After the last input, $x_9 = 0.4$, the network answers 1.2, which is right.

- **$x_3 = 1.2$ is a new maximum.** The old maximum, 0.8, is now the runner-up and is remembered as 0.80. The new maximum is held down at 0.57.
- **$x_5 = 0.9$ is a new runner-up.** It is remembered as 0.91 and becomes the answer. The old runner-up isn't deleted. It is at 0.67 now, and no longer the largest.
- **$x_7 = 1.6$ is a new maximum.** The old one, 1.2, comes out of hiding: from 0.79 to 1.21.
- **The last column shows that the maximum was never forgotten.** For each row I gave the network one more input, 1.3 times the maximum, and then measured the old maximum's remembered value. It is close to the true value every time.
- **The rest drifts.** $x_4 = -1.0$ first counts as 0.56, the floor. After $x_7$ it is at 1.02, only 0.19 below the answer, while $x_0 = 0.8$ has dropped to 0.21. Section 7 says why.

## 3. The units

The state is 16 numbers, and these units use up all of them. The **belt** is the eight neurons 0, 3 and 10–15.

| unit | numbers | mode | neurons | used by |
|---|---|---|---|---|
| the newest input | 1 | echo | comparators 1, 6, 7, 8, all four together | the scores; neurons 5 and 9 |
| the maximum | 1 | level, plus a little runner | the comparators and neuron 2 | neurons 4 and 9; the comparators |
| the floor | 1 | runner − 2.2 × level | the comparators and neuron 2, minus the belt | neuron 5; the score of the newest input |
| the hidden lead: its size, and the age of the maximum | 2 | clock | one half in the comparators, one on the belt | the comparators and neuron 4 |
| how far each old input stands above the floor | 8 | the other five together: short clock, 2nd and 3rd harmonic, alternating, transient | the belt (the amount of the transient is set by the comparators) | the scores; neurons 1 and 8 |
| by how much the newest input beats the maximum | 1 | | neuron 4 | the level and the clock |
| by how much the input before it beat the floor | 1 | | neuron 5 | the scores; the floor; the belt |
| "the input before it was a new maximum" | 1 | | neuron 9 | the belt |

**The belt** is called that because it works like a conveyor belt. Everything on it moves one place per step, so the place tells how old the input is. A place is a pattern over the eight neurons, not a single neuron.

**Neuron 5 and the floor.** One step after an input arrives, its echo is gone, and the network would from then on count it as $F$, whatever it was. Neuron 5 compares the input with $F$ and fires in proportion to $(x - F)^+$. That tops it up to about its own value: $F + (x - F) = x$.

**The hidden lead is an arrow.** Its length is about the lead ($M_t - 0.8\,S_t$ fits best), and it turns by 43° per step, so its direction tells the maximum's age. Its two halves have opposite effects on the scores, which cancel. When a larger input switches the comparators off, their half is gone. The other half then shows, and lifts the old maximum by its lead.

**Thresholds.** The threshold $\theta_n$ of neuron $n$ is the value of the next input at which it switches on or off. For neuron 4 and the four comparators,

$$\theta_n = S_t + p_n(a)\,(M_t - S_t) \tag{2}$$

where $a$ is the age of the maximum, and $p_n(a)$ is the threshold after a single input of 1 followed by $a$ zeros. So $p_n(a)$ says how much of the lead neuron $n$ sees. Nothing is fitted. The law is off by $0.035\,M_t$ (neurons 4 and 7) to $0.07\,M_t$ (neuron 1), rms.

- **Neuron 4 sees most of the lead** ($p$ between 0.72 and 0.99), because it has to detect a new maximum. When $p$ is low, it also fires for inputs that only come close to the maximum.
- **Each comparator sees it at some ages and not at others** ($p$ between about 0 and 1.3), because the arrow turns.
- **The scores hardly see it** (in the same measure, $p = -0.07$).

## 4. What one input does

| the new input | how often (steps 4 to 7) | the remembered values | the floor |
|---|---|---|---|
| below the floor | 71% | it counts as the floor, and the others stay | stays |
| between the floor and the runner-up | 6% | it is remembered at its value, and the others stay | moves about 0.4 of the way up to it |
| between the runner-up and the maximum | 11% | it is remembered at its value and becomes the answer. The maximum stays hidden below it | moves about 0.6 of the way up to it |
| above the maximum | 13% | the old maximum is remembered at its true value and becomes the answer. The new maximum is hidden below it | becomes about three quarters of the old maximum (less if the new one is much larger) |

"Stay" means within about $0.05\,M_t$. Two exceptions: a new maximum starts about $0.2\,M_t$ below the runner-up and rises by $0.1\,M_t$ at the next step, and a maximum that is overtaken when it is 6 or 7 steps old can come out $0.1\,M_t$ too low. In the last two cases the inputs outside the top two get disturbed (section 7).

## 5. Things that looked backwards

**Why is the runner mode a mess?** Because it mixes two units, the maximum and the floor. The level and the runner have nearly the same eigenvalue (1.01 and 0.97), so any mixture of the two is kept almost equally well from step to step. The modes therefore can't tell us which mixtures are the units. The weights can. Apart from the belt's own neurons, what reads them uses one of just two mixtures:
- Neurons 4 and 9 and the comparators read the level plus a little of the runner (0.04 to 0.08 times). That is the maximum, pulled a little towards the runner-up: $0.76\,M_t + 0.24\,S_t$, from one step after the maximum arrives.
- Neuron 5 and the score of the newest input read the runner minus 2.2 and 2.7 times the level. That is the floor, except for about $0.1\,M_t$ that comes from the other five modes.

Each of the two also stays the same from step to step: in a step with a low input, both typically change by only about $0.01\,M_t$ (with a spread of 0.03 to $0.04\,M_t$). In the units we have used for the modes,

$$\text{level} \approx 0.96\,M_t, \qquad \text{runner} \approx 1.5\,M_t + 6.1\,S_t, \qquad \text{runner} - 2.2\,\text{level} \approx 6.2\,(S_t - 0.09\,M_t). \tag{3}$$

You can also see this in the neurons. On the comparators and neuron 2, the level and the runner have the same pattern (cosine 0.98). On the belt, their patterns are opposite (cosine −0.93). So whatever reads only the comparators and neuron 2 sees a single number, the maximum. The floor is the difference between the two groups.

**Why does it mix the current and the previous runner-up?** Because the floor lags behind. When a new runner-up arrives, the floor moves only part of the way up to it: 0.6 to 0.7 of the way if the maximum is at most four steps old, 0.3 to 0.45 if it is older. That does no harm, because the floor only has to lie below the runner-up.

**Why are the comparators' input weights negative, and why do they switch off instead of on?** With $w_n < 0$ the input weight of comparator $n$,

$$h_t[n] = |w_n|\,(\theta_n - x_t)^+ = |w_n|\,\big(\max(\theta_n, x_t) - x_t\big), \qquad n = 1, 6, 7, 8. \tag{4}$$

The last part, $-x_t$, is the same for all four, and 96% of what is the same for all four is gone one step later. That is the echo. So only $\max(\theta_n, x_t)$ lasts. An input below the threshold leaves no trace in comparator $n$. An input above it wipes out what the comparator held. That is what the hidden lead needs: it has to survive every low input and be deleted by a high one. It also fits your guess that the echo's trace resets a clock.

**Why does the level dip?** The level mode hardly does. Neuron 2 dips, and so does neuron 4's threshold. Both follow equation (2): they show the runner-up plus a part of the lead, and that part goes up and down as the arrow turns. For neuron 2 it falls from all of the lead to 0.65 of it by the seventh step. So this is interference between two units, not a flaw in how the maximum is stored. The comparators count on it. When I gave them the exact maximum instead, accuracy fell from 95% to 88%, and from 92% to 58% for runner-ups that arrived 7 to 9 steps after the maximum.

**Why does neuron 9 fire after a new maximum, and why does neuron 0 switch off two steps after one?** Both keep the new maximum hidden. Neuron 5 tops up a new maximum like any other input, and these two push it back down. I disabled each of them once, at the step where it acts, and read the answer one step later. If the runner-up was at most three steps old when the maximum arrived, the network then names the maximum in at least 97% of cases. If the runner-up was five steps old, it almost never does.

**Where did the lookup tables go?** Three of them come from one run of the network on a single 1:
- the comparators' thresholds by the age of the maximum are the $p_n(a)$ of equation (2);
- how far the runner mode jumps when the maximum is overtaken, by the maximum's age: 7 numbers between −3.6 and 5.0, reproduced with an rms error of 0.3;
- how much the old maximum's score then gains on the old runner-up's, per unit of lead, by both ages: 30 numbers. The pattern is right (correlation 0.99), but the real numbers are 1.2 times larger, which we only partly understand.

## 6. Why exactly the lead is taken off

**Cut the inputs by height** (Lyra's idea). At a height $y > 0$, write 1 for every input above $y$ and 0 for the rest. The network's state is close to the sum of its responses to these 0–1 sequences:

$$h_t(x_0, \dots, x_t) \approx \int_0^\infty h_t\big(\mathbf 1[x_0 > y], \dots, \mathbf 1[x_t > y]\big)\,dy \tag{5}$$

(With the negative inputs set to 0, the difference is 9% of the state's length.) For heights between $S_t$ and $M_t$ the 0–1 sequence has a single 1. Below $S_t$ it has at least two.

On 0–1 sequences the network does something simple. Compare each 1 with a 0 read right after the sequence, and measure scores in multiples of 62 points, which is what one unit of the next input is worth.

- **Two or more 1s are all shown equally.** Each scores 1.0 above that 0, whatever its age.
- **A single 1 is not shown.** From its second step on it scores 0.07 *below* that 0.

Now add up the heights. The maximum and the runner-up both get 1 for every unit of height below $S_t$. Between $S_t$ and $M_t$ the maximum gets nothing. So exactly its lead is missing.

**What puts the maximum below the runner-up?** Adding up heights leaves the two almost level: the maximum is only $0.04\,M_t$ lower on average, and higher in 22% of states. Another $0.10\,M_t$ comes from the part that is not a sum, because a ReLU can't be on at one height and off at another. Most of that happens in the comparators, at the step when the later of the two arrives. The same part keeps a third input that arrives late below the runner-up.

Lyra checked this with a calculation that uses only the original weights. Adding up heights alone names the right input in 55% of sequences. If the step at which the later of the two arrives is computed for both inputs together, it is 94–95%. The network gets 96% (both inputs positive and at least two steps old at the end).

## 7. What doesn't fit yet

- **The hidden lead is a wave over the whole belt, not a spot at the maximum's place.** When it is released, the old maximum's neighbours are lifted too, by about $0.2\,M_t$, and places further away are lowered. That is what happened to $-1.0$ and $0.8$ in the figure.
- **The units are not separate machines.** When the comparators and neuron 4 no longer receive anything from the neurons of the belt, the right answers fall from 95% to 54%. When they no longer receive the belt's own modes (short clock, 2nd and 3rd harmonic, alternating), they fall to 48%. One reason is that neurons 1 and 8 also read the short clock.
- **We haven't shown how the network settles on the two largest inputs step by step.** Lyra's calculation is told which two they are.
- **We only partly know** what the ReLUs of neurons 3, 10, 11 and 15 do in this picture.

## 8. Questions for you

1. We chose the units by which neurons hold them and what reads them, not by how the state would evolve on its own. For the echo and the clock that gives the same answer, for the level and the runner it doesn't. Is that the kind of unit you meant?
2. An old input moves one place along the belt per step. So it is read with different weights as it ages, but by the same rule at every step. Does that count as "read the same way" for you?
3. Do the names "remembered value", "floor" and "hidden lead" work for you?

Working notes with all tests: `hide/units_joint.md`. Kestrel's own account: `Fresh eyes/view.md`, in the folder next to this workspace.
