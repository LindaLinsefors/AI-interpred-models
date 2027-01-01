# Angle "run the explanation" (Juniper, 30 December, 15:12 to 15:45)

Written before opening the other angles' files. Scripts `juniper_30` to `juniper_39` in this folder, each with a `.txt` output. Everything is mine and unchecked. One sample of 30,000 $\mathcal N(0,1)$ sequences (seed 1300) for measuring and fitting; the program comparison and the tolerance test were repeated on a fresh sample (seed 1301) with the same tables, and every number moved by less than 0.6 points.

**Terms.** $M_t$, $S_t$: largest and second largest input so far. The *remembered value* $v_i$ of an old input $i$ is measured here by a linear reading: give the network one more input of 0, take (score of $i$ − score of that newest input), and divide by what one unit of input is worth against an input of that age (61 to 62 points). It equals the crossing value of `units.md` to 0.0003 in the median, and it exists for every input (the crossing does not exist for 1 to 3% of old inputs, often the answer itself). *Floor* $F$, *top* (neuron 4's threshold) and the comparators' thresholds $\theta_n$ as in `units.md`. A *kick* is how far the new input is above a threshold: $k_n = (x_t - \theta_n)^+$, for the four comparators and neuron 4.

## 1. In short

1. **Reading the answer off the units works.** With the network's own units one step before the end, one rule (equation 1 below) names the network's input in 99.2% of sequences and reproduces 92% of its mistakes.

2. **Running our rules alone does not give the network's answers.** A program that holds only the units, from the first input on, is right in 93 to 96% of sequences, but agrees with the network less often (90.7 to 93.2%) than the plain algorithm "keep the two largest" does (96.1%). It names the same wrong input in 16 to 20% of the network's mistakes. The plain algorithm on noisy values, my control, gets 30 to 36%.

3. **The reason is precision.** With noise of $0.02\,M_t$ added to the network's own remembered values, the read-out differs from the network in 4.7% of sequences (0.8% without noise). That is more than the network gets wrong (3.9%). Our rules for how the values change are right to 0.03 to $0.10\,M_t$ per step.

4. **The belt after a new maximum is not a mess: one rule covers it.** Every old input's remembered value changes by $\sum_n K_n(\text{age})\,k_n$, with one table $K$ that follows from the weights. With the thresholds of equation (2) of `units.md` this gives a release wave $(M - S)\,R(a_i, a_M)$ with nothing fitted (correlation 0.986 with the measured table). But this is not where the network's mistakes are made (point 5), and added to the program it makes the answers worse.

5. **Where the network's mistakes are made, read off its units:** 47% at the last step, 28% when one of the two inputs concerned arrives, 23% at quiet steps (10% in the two steps after a new maximum), 2% at a step where a high input moves the two as bystanders.

6. **Added 16:20: what the unit table lacked, and a second cut of every remembered value (section 5d).** Read against the newest place, the place of age 2 gets from the belt neuron 0 alone, with a negative weight; age 5 neuron 11; age 6 neuron 10. Their zeros are ceilings: the maximum stands at its ceiling (neuron off in 93 to 99.7%), which is a mix of the four thresholds. At every age, exactly, remembered value = ceiling (comparators) − deficit (belt). The network names the largest ceiling − deficit after a low input, and the smallest deficit after an input above all thresholds (94%).

7. **Added 18:10: what a threshold at the runner-up is for (section 5e).** While the maximum is 1 to 4 steps old, one comparator's threshold sits at the runner-up and one at the maximum, so the maximum is lifted by a ramp between the two: Alder's $\mathrm{clip}(x - S, 0, M - S)$. Only a comparator that a new runner-up switches off updates the thresholds. Without that update for one step, a runner-up that arrives right after the maximum is remembered 0.1 to $0.4\,M$ too low and is named in 58 to 66% of events (network: 90 to 99.9%). From 5 steps on no threshold is low and the thresholds keep the previous runner-up; my prediction that this causes mistakes when a larger input comes later failed.

So my answer to "which rule is missing": no single one. The picture is right enough to say what the network should answer, and too coarse by a factor of 3 to 10 to say when it will be wrong.

## 2. The program

It sees the inputs one by one and keeps, per sequence: $\rho_i$ for every input so far (its estimate of $v_i$), the floor, and the maximum's value and position. It may use constants that come from the weights or from one run on a single 1: the profiles $p_n(a)$ of equation (2) of `units.md`, the table $K$, and the read-out gains below. At step $t$, with $S$ = the largest $\rho$ (not below 0), $M$ and $a$ = the maximum's value and age:

- **Thresholds:** $\theta_n = S + p_n(a)\,(M - S)$ for the four comparators and neuron 4 (the top).
- **Answer** (read-out), with $a_i$ the age of old input $i$, $\beta(a) \approx 61.8$, and $c_n(a)$ = (score row of that age − score row of the newest) $\times\,|w_n|$:

$$g_i = \beta(a_i)\,(\rho_i - x_t) + \sum_{n} c_n(a_i)\,(x_t - \theta_n)^+ \tag{1}$$

Name the newest input if every $g_i < 0$, otherwise the input with the largest $g_i$. The sum is what lets a new maximum release the old one at the same step.

- **Old inputs.** Version *page*: unchanged, except that a new maximum sets the old maximum to its true value and a new runner-up $x_t$ puts the maximum at $x_t - 0.11\,M$. Version *marks*: $\rho_i \mathrel{+}= \sum_n K_n(a_i)\,k_n$. Version *mixed*: marks for inputs 2 or more steps old, page rules for a maximum that is 1 step old.
- **Newest input:** below the top, $\rho_t = \max(x_t, F)$ minus 0.04, 0.02 or 0 times $M$ (below the floor, up to the runner-up, above it). A new maximum enters $0.2\,x_t$ below the largest old $\rho$ and rises by $0.1\,x_t$ one step later. All four numbers are measured (`juniper_32`, part 2).
- **Floor:** stays; moves 0.4 or 0.6 of the way to $x_t$; $0.88\,\text{top} - 0.09\,x_t$ at a new maximum.

*page2* and *mixed* count an input as a new maximum only if it is above the maximum so far. *page* follows neuron 4 (above the top), and then half of its own mistakes come from inputs just below the maximum that it takes for a new one.

## 3. Results

**Read-out alone** (`juniper_32` part 0, `juniper_34` last block). Units and thresholds taken from the network after step 8, answer at step 9:

| thresholds | same answer as the network | of the network's mistakes, same wrong input | of the read-out's mistakes, also the network's |
|---|---|---|---|
| the network's own | 99.2% | 92% | 87% |
| equation (2) from the units | 95.2% | 82% | 44% |
| the network's own, but without the sum in equation (1) | 90% | | |

**The program alone, answer at the last step** (`juniper_34`; 29,701 sequences with a positive runner-up; the network is wrong in 1,161):

| version | right | same answer as the network | of the network's mistakes, same wrong input | of the program's mistakes, also the network's |
|---|---|---|---|---|
| plain: the second largest | 100% | 96.1% | 0 | |
| plain on values with noise of 0.03 / 0.045 / 0.06 $M$ (control) | 91.9 / 87.8 / 84.0% | 90.5 / 87.0 / 83.3% | 30 / 35 / 36% | 14 / 11 / 9% |
| page (`units.md` as written) | 92.8% | 90.7% | 20% | 11% |
| page2 | 95.8% | 93.2% | 16% | 15% |
| page2, the network's thresholds | 96.5% | 94.3% | 20% | 22% |
| mixed, $K$ from the weights | 84.4% | 82.7% | 23% | 6% |
| mixed, $K$ fitted | 85.7% | 83.9% | 23% | 6% |
| mixed, $K$ fitted, the network's thresholds | 92.7% | 91.5% | 31% | 17% |
| mixed + late marks (fitted), the network's thresholds | 89.6% | 89.3% | 41% | 16% |
| marks on all ages | 73% | 72 to 73% | 29% | 4% |
| marks with the ages reversed (control) | 50.6% | 49.9% | 26% | 2% |

**Started from the network's units after step $t_0$, then alone** (mixed, $K$ fitted, the network's thresholds): same answer as the network in 99.2% ($t_0 = 8$), 94.1% (7), 92.7% (6), 91.7% (5), 91.1% (4), 90.6% (3). One step of our rules costs five points.

**How exact the units must be** (`juniper_37`): noise added to the network's own units after step 8, then equation (1).

| noise (sd, in $M$) | on the remembered values: same answer | of the network's mistakes kept | on the thresholds and top: same answer |
|---|---|---|---|
| 0 | 99.2% | 92% | 99.2% |
| 0.01 | 97.7% | 78% | 98.8% |
| 0.02 | 95.3% | 69% | 98.4% |
| 0.03 | 92.5% | 62% | 98.0% |
| 0.05 | 85.4% | 54% | 97.0% |
| 0.10 | 67.5% | 42% | 94.5% |

**The same on the state itself** (`juniper_40_nudge`, 12,000 sequences). After step 8 a random pattern is added to the eight belt neurons (clipped at zero). Then the real network reads $x_9$, and separately the units are measured again on the changed state and equation (1) is applied.

| size of the pattern (in $M$) | remembered values move by (rms, in $M$) | answers that change | read-out from the new units = changed network |
|---|---|---|---|
| 0 | 0 | 0 | 99.2% |
| 0.10 | 0.008 | 1.2% | 99.2% |
| 0.25 | 0.019 | 2.8% | 99.3% |
| 0.50 | 0.038 | 6.7% | 99.2% |
| 1.0 | 0.076 | 17.7% | 99.1% |
| 2.0 | 0.15 | 35.6% | 98.8% |

So the units carry what the answer depends on, also when the state is pushed off its usual path, and a change of 0.02 $M$ in the remembered values is enough to change 3% of the answers. A pattern on the comparators and neuron 2 gives the same picture (0.035 $M$: 6.2% changed, read-out 99.1%).

**How exact our rules are, one step at a time** (`juniper_32` part 1; the network's units and thresholds before $x_t$, prediction after it; rms error in units of $M$):

| $x_t$ is | old input | no change | marks, $K$ fitted | marks, $K$ from the weights | the same with thresholds from equation (2) | $K$ with ages reversed (control) |
|---|---|---|---|---|---|---|
| below the floor (72%) | maximum / runner-up / others | 0.062 / 0.030 / 0.068 | (no kick) | | | |
| runner-up to top | maximum | 0.287 | 0.056 | 0.120 | 0.128 | 0.427 |
| runner-up to top | runner-up / others | 0.139 / 0.155 | 0.032 / 0.055 | 0.038 / 0.064 | 0.047 / 0.080 | 0.318 / 0.306 |
| above the top | maximum | 0.574 | 0.095 | 0.210 | 0.273 | 0.909 |
| above the top | runner-up / others | 0.287 / 0.323 | 0.098 / 0.081 | 0.143 / 0.178 | 0.145 / 0.204 | 0.688 / 0.650 |

Set next to the tolerance table, every entry is above the 0.02 $M$ at which the answers start to differ.

## 4. The mark rule and the release wave

At a step where $x_t$ passes at least one threshold, the change of every old remembered value is linear in the five kicks:

$$v_i(t) - v_i(t-1) = \sum_{n \in \{7, 1, 6, 8, 4\}} K_n(a_i)\,k_n, \qquad k_n = (x_t - \theta_n)^+ \tag{2}$$

One fit per age (5 numbers) leaves 3.3% of the variance of these changes, over all old inputs and all kinds of such steps (`juniper_31`). From the weights (a raised threshold is $|w_n|$ more activity on neuron $n$; one linear step; read by the score rows) the table leaves 2 to 5% at ages 2 to 5 and 8, and 15 to 23% at ages 1, 6 and 7. The fitted and the weights' tables agree once comparator 7 and neuron 4 are added up (their thresholds nearly coincide, so only their sum is determined).

The five $K_n(a)$ add up to between −0.14 and +0.07 at every age. So when $x_t$ passes all five thresholds, $x_t$ and $S$ drop out, and with $\theta_n = S + p_n(a_M)(M - S)$:

$$v_i(t) - v_i(t-1) = (M - S)\,R(a_i, a_M), \qquad R(a_i, a_M) = -\sum_n K_n(a_i)\,p_n(a_M) \tag{3}$$

$R$ is a wave in the distance between the two ages: +0.9 to +1.1 at distance 0 (the old maximum itself), +0.5 to +0.9 one place away, and negative from three or four places away, down to −1.4 (`juniper_39_release_wave.txt` has all 64 cells). Against the measured slopes: correlation 0.986, rms difference 0.19 on cells of rms 0.86. The measured values at distance 0 are 1.25 to 1.57, because the old maximum also gets back the $0.1\,M$ it was held under the runner-up.

So "the other old inputs get scrambled" is equation (3): each moves by the lead times a number that depends on its distance from the old maximum.

## 5. Where the program and the network part ways

Ranked by what they cost:

1. **Everything is right to 0.03 to 0.10 $M$ and the answers need 0.01 to 0.02 $M$.** The tolerance table is the whole story of table 2. In particular the maximum is hidden only about $0.10\,M$ below the runner-up, and our rule for it ($S - 0.11\,M$) is off by 0.07 to 0.13 $M$ rms (`juniper_35_where.txt`).
2. **Thresholds from equation (2).** Good enough to describe (0.035 to 0.067 $M$), not to run: in the read-out alone they cost 4 points (99.2 → 95.2%).
3. **An event takes three steps.** At quiet steps the remembered values still move by 0.03 to 0.10 $M$ rms (by age). The kicks of the two previous inputs explain 23 to 75% of that (by age), and the low input itself another part at ages 3 to 5 (`juniper_36`). After three quiet steps in a row the movement is 0.025 to 0.04 $M$ per step. Fitted late marks raise the share of the network's mistakes that the program reproduces (31 → 41%) and lower its accuracy.
4. **An input that is one step old.** Marks on it are the worst cell of every table (23% left from the weights). In the program they do the damage: marks on all ages give 73%, marks from age 2 on give 86%.
5. **The first three steps.** The marks program is already at 70% agreement on the largest remembered value after step 2 (`juniper_35`).

## 5b. What the units lack (added 15:45, `juniper_41`, `juniper_42`)

Is the coarseness the fault of my hand-written rules, or of the units? I fitted the best rule of the same kind: each remembered value after a step as a linear function of the units before it (nine remembered values, four thresholds, top, floor, the new input, its five kicks, its height above the floor, its negative part: 22 numbers). Fitted on one sample, tested on the other, step 8 to 9, rms error in $M$ by the input's age:

| age at step 9 (corrected 17:19: I had written "at step 8"; the value is read at this age plus one) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| no change | 0.105 | 0.112 | 0.111 | 0.128 | 0.156 | 0.153 | 0.163 | 0.140 |
| my marks (fitted $K$) | 0.052 | 0.044 | 0.040 | 0.066 | 0.071 | 0.070 | 0.091 | 0.056 |
| best linear rule over the units | 0.015 | 0.032 | 0.029 | 0.021 | 0.014 | 0.052 | 0.062 | 0.036 |
| the same, plus how far the belt's neurons and neuron 2 are below zero | 0.013 | 0.010 | 0.018 | 0.013 | 0.008 | 0.015 | 0.016 | 0.009 |

- **Tables over these units could do much better than my rules** at ages 1, 3, 4 and 5 (0.014 to 0.029 $M$ against 0.040 to 0.071), which is close to what the answers need. Used one step before the read-out (units after step 7, remembered values after step 8 predicted, answer at step 9), the best linear rule gives the network's answer in 96.0% and 67% of its mistakes; half of its own mistakes are the network's. My rules on the same sample: 94.0%, 60%, 36%. The network's own units: 99.2%, 92%, 87%.
- **At ages 2, 6, 7 and 8 the units are not enough**, whatever the rule: 0.03 to 0.06 $M$, at quiet steps too. What is missing there are the switches of the belt's own neurons (0, 3, 10 to 15). Adding how far each is below zero brings every age to 0.018 $M$ or better. Those amounts come from the network's state, so this is a diagnosis and not a program. `units.md` lists these ReLUs as only partly understood; this says where they act and that they cost up to 0.05 $M$ per step.

## 5c. Two things done for Runner after the first version (15:45 to 15:50)

**How far the maximum is held under the runner-up** (`juniper_44_dent`). Call that distance the dent. When a new runner-up arrives at a share $u$ of the lead $L$ above the old one, and the maximum is $e$ steps old, the mark rule with the thresholds of equation (2) of `units.md` gives, with nothing fitted,

$$\text{dent after} = \text{dent before} + L\,\Big[u - \sum_n K_n(e)\,\big(u - p_n(e)\big)^+\Big] \tag{4}$$

| $e$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| dent before (mean, in $M$) | 0.09 | 0.10 | 0.11 | 0.14 | 0.18 | 0.20 |
| dent after, measured | 0.110 | 0.127 | 0.191 | 0.327 | 0.308 | 0.311 |
| dent after, equation (4) | 0.105 | 0.130 | 0.174 | 0.294 | 0.325 | 0.350 |

Over $e$ = 2 to 7 it leaves 12% of the variance of the dent after the event, against "dent = 0.11 $M$" (leaving the dent unchanged: 74%). The reason for the growth with $e$: the maximum is lifted only by the comparators that the new runner-up passes. At $e$ = 2, 3, 4 one comparator has its threshold at the bottom ($p$ = 0.02, 0.10, 0.14) and its mark falls on the maximum's place with weight 0.85, 0.92, 1.02. At $e$ = 5 to 7 no threshold is below half the lead, so most new runners-up lift nothing and the dent grows by their whole rise. At $e$ = 1 the law fails (it predicts 0.33, measured 0.07): a maximum that is one step old is put about 0.07 $M$ below a new runner-up whatever came before. **A new maximum is remembered at the level it had to beat** (`juniper_45_newmax_dent`, added 15:53). One step after it arrives, with $x$ its value and $k_n$ its kicks, a fit of seven numbers gives

$$v_{\text{new}} = 0.97\,x - 0.76\,k_4 - 0.28\,k_7 - 0.06\,k_6 \approx \text{top} - 0.03\,x - 0.07\,(x - \text{top}) \tag{5}$$

with an rms error of $0.017\,x$ (comparator 7's threshold is nearly the top, so only the sum of the two coefficients, $-1.04$, is determined; the other three coefficients are below 0.03). So the newcomer is capped at the old top, whatever its size. At the step it arrives it is lower by another 0.45 of its excess over the top (the same seven numbers leave 0.2% of the variance; the weights' own table gives the right sum for comparator 7 and neuron 4, $-1.40$ against $-1.45$, and leaves 37%). The old maximum is released to its true value. So the dent of a new maximum is how far the top had sagged below the old maximum, plus about $0.05\,x$. Equation (5) leaves 10% of the variance of the dent one step later, and gives its mean by the old maximum's age $e$ = 1 to 7 as 0.061, 0.080, 0.102, 0.149, 0.155, 0.144, 0.137 against the measured 0.065, 0.078, 0.101, 0.145, 0.161, 0.145, 0.130 (in units of $x$). My first attempt, the measured sag alone with one constant, left 66%.

**Runner's jobs table** (`juniper_43_jobs_attack`). Taking one group of modes from a history with the two largest exchanged: Runner's two numbers reproduce (which input is named now follows the four tape modes, 0.83; which is named after a larger input follows the clock, 0.98 to 1.00, also for an input only 2% above the maximum). But for a next input between runner-up and maximum, where the right answer is that input in both histories, the network names it in 48 to 60% with only the clock or only the tape modes exchanged (intact: 92 to 94%). The clock decides which comparators the input passes, and their marks land on the tape; they only come out right if both belong to the same history.

## 5d. The belt's switches: three ceilings and two floors (16:02 to 16:20, `juniper_46` to `juniper_49`)

This is open point 3 of `compare_1230.md`. Section 5b found that the unit table lacks the switches of the belt's neurons. Here: when each is off, what that does, and why it sits where it does. Two samples (seeds 1300, 1301), every number below within 0.01 on both; nobody else has run it.

**When.** Share of states (%) in which the neuron is off, by $a_M$, the number of steps since the maximum arrived (`juniper_46`; steps 3 to 9, $S > 0.2\,M$):

| neuron | $a_M = 0$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 20.5 | 0.7 | **99.8** | 0.3 | 0.1 | 0.1 | 0.1 | 0.3 | 1.7 |
| 11 | 6.4 | 0.0 | 0.0 | 0.0 | 0.1 | **93.6** | 0.2 | 0.0 | 0.1 |
| 10 | 6.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **95.6** | 22.3 | 6.9 |
| 3 | 24.8 | 32.2 | 41.9 | 2.5 | 43.8 | 36.5 | 24.5 | 4.6 | 1.7 |
| 15 | 33.1 | 28.7 | 49.8 | 48.2 | 39.8 | 27.7 | 0.7 | 0.0 | 0.0 |
| 12 | 0.7 | 0.0 | 0.0 | 2.0 | 31.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| 14 | 9.5 | 0.0 | 7.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Neurons 13 and 2 are off in at most 3%. The first three rows are the "zeros that travel with the maximum's age" of `report_v2.md` section 8.1.

**What it does.** Let one neuron be negative for one step and read the remembered values with and without:

- Neuron 0, maximum 2 steps old: the maximum would be remembered $0.19\,M$ higher (0.42 of the lead on average; half of the variance follows the lead) and the runner-up $0.02\,M$ higher. With all nine un-clipped at that step the maximum is remembered above the runner-up in 79% of the states (0.5% as it is).
- Neuron 10, maximum 6 steps old: $+0.04\,M$ for the maximum. Neuron 11, 5 steps old: $+0.003\,M$.
- Neurons 3 and 15: under $0.03\,M$ for the top two; they move the other old inputs by 0.03 to $0.07\,M$ (rms).
- Neurons 12, 13, 14, 2: under $0.01\,M$.

**Why there.** The remembered value of an input that is $a$ steps old at the reading is the score of its place against the newest place, $(U[9-a] - U[9])\cdot h / \beta(a)$. Split by neuron (`juniper_47` part A), with $\omega_n(a) = (U[9-a,n] - U[9,n])\,\lvert w_n\rvert / \beta(a)$ for the comparators:

| age at the reading | what the place gets from the belt | $\omega_n$ for comparators 7, 1, 6, 8 (sum) |
|---|---|---|
| 2 | neuron 0: $-3.59$; every other within 0.03 | $-0.34$, 0.83, 0.29, 0.22 (1.00) |
| 5 | neuron 11: $-5.34$; every other within 0.13 | 2.06, $-0.76$, $-0.87$, 0.55 (0.99) |
| 6 | neuron 10: $-5.54$; neuron 11 $-0.49$, neuron 15 $-0.28$; others within 0.13 | 2.38, $-0.92$, $-0.10$, $-0.36$ (0.99) |
| 3, 4, 7, 8 | several neurons with both signs (age 3: neuron 3 $+2.30$, 12 $-2.49$, 14 $-2.19$, 13 $-1.65$; ages 7 and 8: neuron 15 $+3.47$, $+3.15$; age 8: neuron 3 $+2.29$) | sums 1.03, 1.02, 0.99, 1.00 |

So at the readings of age 2, 5 and 6, with $m$ = neuron 0, 11, 10 and $k_m$ = 17.3, 11.6, 11.1 per unit of input,

$$v = \underbrace{\textstyle\sum_n \omega_n(a)\,\theta_n}_{\text{ceiling}} \; - \; \frac{h_m}{k_m}, \qquad \textstyle\sum_n \omega_n(a) = 1. \tag{6}$$

On states the two sides differ by 0.011, 0.024, 0.060 $M$ (rms). The neuron cannot go below zero, so **the input of that age cannot be remembered above the ceiling**, and the ceiling is a mix of the four thresholds. Who stands at it (`juniper_47` part C):

| reading (neuron) | the maximum is there | the runner-up is there | another input |
|---|---|---|---|
| age 2 (0) | neuron off in 99.7%; ceiling $= S - 0.106\,M$ | 4.8%; ceiling $0.27\,M$ above its remembered value | 0.1%; $0.49\,M$ |
| age 5 (11) | 93.4%; $S - 0.136\,M$ | 0.4%; $0.42\,M$ | 0.0%; $0.71\,M$ |
| age 6 (10) | 92.6%; $S - 0.194\,M$ | 13.1%; $0.47\,M$ | 1.1%; $0.83\,M$ |

- **The maximum's remembered value at those ages is its ceiling** (mean difference 0.000 to $0.003\,M$). So how far it is held under the runner-up is a reading of the four thresholds alone there.
- The ceiling is low only at the maximum's own place. At the runner-up's place it is 0.26 to $0.48\,M$ above $S$.
- It is not proportional to the lead: $S - \text{ceiling} = a\,S + b\,(M - S)$ has $a = 0.09$, $b = 0.10$ at age 2, so about $0.1\,M$ whatever the lead, and half of its variance is left. Equation (2) of `units.md` for the thresholds would put this ceiling above $S$ (by 0.33 of the lead, with the single-1 thresholds one step after the maximum). The weights $\omega_n$ are large and of both signs, so the ceiling is made of what equation (2) leaves over.

**Entry.** Neuron 5's pulse reaches the place of age 2 through neuron 0: $W[0,5]\,(U[7,0] - U[9,0]) = 3.28$ points per unit of the pulse, times 18.62 (the pulse per unit of input, `juniper_17`) = 61.1 points per unit of input, of the 62.1 that a unit is worth there (11.3 more through all other neurons). So a newcomer's value is written by taking it out of neuron 0, and neuron 0 at zero means "at the ceiling". The window of `compare_1230.md` section 1b is two ReLUs: neuron 5's for the floor and neuron 0's for the top.

**At every age** (`juniper_48`). The linear reading is linear in the state after one more input of 0, so exactly: remembered value = comparators' part + belt's part + pulse neurons' part. Means in units of $M$:

| age at the reading | maximum: comparators' part $- S$ | belt's part | runner-up: comparators' part $- S$ | belt's part | another input: comparators' part $- S$ | belt's part |
|---|---|---|---|---|---|---|
| 2 | $-0.092$ | $-0.015$ | $+0.263$ | $-0.284$ | $+0.230$ | $-0.498$ |
| 3 | $-0.041$ | $-0.056$ | $+0.251$ | $-0.258$ | $+0.247$ | $-0.524$ |
| 4 | $-0.090$ | $-0.021$ | $+0.302$ | $-0.317$ | $+0.281$ | $-0.596$ |
| 5 | $-0.150$ | $+0.010$ | $+0.391$ | $-0.406$ | $+0.353$ | $-0.702$ |
| 6 | $-0.219$ | $+0.020$ | $+0.477$ | $-0.478$ | $+0.416$ | $-0.859$ |
| 7 | $-0.335$ | $+0.111$ | $+0.504$ | $-0.516$ | $+0.404$ | $-0.900$ |
| 8 | $-0.359$ | $+0.137$ | $+0.420$ | $-0.435$ | $+0.333$ | $-0.837$ |

The pulse neurons' part is within $0.015\,M$ from age 2 on (at age 1 it is $+0.59\,M$ for the maximum and $+0.35\,M$ for the runner-up: neuron 5's mark). Call the comparators' part the *ceiling* of a place and minus the belt's part the *deficit* of the input there:

- the maximum has a deficit within $0.06\,M$ of zero at ages 2 to 6, and a ceiling 0.04 to $0.22\,M$ below $S$;
- the runner-up has a ceiling 0.25 to $0.50\,M$ above $S$ and a deficit that takes just that off;
- the other inputs have the same high ceilings and deficits of 0.5 to $0.9\,M$.

**Now and then** (`juniper_49`). The belt's neurons hardly read the current input, so the deficits are fixed before the next input comes. After a low input the network names the largest (ceiling − deficit). After an input above all four thresholds the comparators are zero, the ceilings drop out, and the score of an old input against the newest is $-\beta\,\text{deficit} + c_4(a)\,(x - \text{top})$; the second term is neuron 4's pulse, 55 to 58 points per unit whatever the age. So the network should name the smallest deficit. On the 15,346 steps where the input is a new maximum and all four comparators are off, it does in 93.8% (98.1 to 99.5% with the old maximum 4 to 7 steps old, 90 to 96% at 0 to 3, 40% at 8, where the oldest place has weights adding up to 1.13 and neuron 14 reads the input directly). It names the input with the largest remembered value in 0.6 to 5.6% of those steps.

**The same as a transplant, by neuron group** (`juniper_51_neuron_cut`, 16:25; two seeds, 59,679 and 59,924 calm pairs; predictions written first). B is A with the two largest inputs exchanged. One group of neurons is taken from the state after B, the rest from the state after A. Activities are never negative in A or B, so no mixed state has a negative activity and nothing is clipped or left out.

| neurons from B | after a 0: A's answer | B's answer | after $1.5\,M$: A's | B's | an input halfway between $S$ and $M$ is named | named input's remembered value $- S$ |
|---|---|---|---|---|---|---|
| none | 0.98 | 0.01 | 0.98 | 0.02 | 0.94 | $-0.003\,M$ |
| comparators 1, 6, 7, 8 | 0.00 | 0.63 | 0.97 | 0.02 | 0.14 | $+0.465\,M$ |
| belt 0, 3, 10 to 15 | 0.62 | 0.00 | 0.02 | 0.97 | 0.17 | $+0.448\,M$ |
| neuron 2 | 0.96 | 0.00 | 0.95 | 0.03 | 0.77 | $+0.017\,M$ |
| comparators and belt | 0.00 | 0.96 | 0.03 | 0.95 | 0.77 | $+0.018\,M$ |

- **Which input is named after a larger one follows the eight belt neurons alone** (0.97), as the smallest deficit. Which is named now changes with either group: with the comparators from B it is B's answer in 63% and never A's; with the belt from B it is A's in 62% and never B's. The remaining third is another input, because every place then has a ceiling and a deficit that do not belong together (the named input's remembered value is $0.45\,M$ too high, as predicted: 0.3 to 0.5).
- Held: both predictions for the larger input (at least 80%), the size of the error, the halfway input under 50%, neuron 2 within 10 points. Failed: "at least 80%" for which input is named now (62 to 63%).
- Next to Runner's table by modes: the pointer (clock mode) and the belt both carry "then", because the clock's half on the belt sets where the smallest deficit is. "Now" is a difference of two parts of 0.3 to $0.9\,M$ and belongs to neither group of neurons; the four list modes are the combination in which it comes out clean.
- A caution on "the belt holds nothing at the maximum's place": that is counted against the newest place. Between maximum and runner-up at the same reading age (2 to 6), whatever the reference, the belt favours the maximum by 0.27 to $0.50\,M$ and the comparators favour the runner-up by 0.36 to $0.70\,M$.

**The ceiling's shape over the places** (`juniper_52_roof`, `juniper_53_page_checks2`; after Runner had fitted $C_i \approx M - 1.26\,(M - S)\cos(43°(a_i - a_M))$, equation (3) of `what_it_remembers.md`). With $d$ = the place's age minus the maximum's age, the ceiling minus $S$ in units of the lead $M - S$ (least squares through zero):

| $d$ | 0 | $\mp 1$ | $\mp 2$ | $\mp 3$ | $\mp 4$ | $\mp 5$ | $\mp 6$ |
|---|---|---|---|---|---|---|---|
| place younger than the maximum ($d < 0$) | $-0.33$ | $-0.07$ | 0.63 | 1.34 | 1.66 | 1.44 | 0.86 |
| place older ($d > 0$) | $-0.33$ | $+0.13$ | 0.91 | 1.69 | 2.11 | 1.86 | 1.42 |

- So it is a wave over the places and not a flat roof with one notch (my guess). At the maximum and its two neighbours it is at or below $S$; four places away it is at $S + 1.7$ to 2.1 leads, far above $M$.
- Runner's one-cosine form fits my states with $A = 1.21$ and 19% of the mean square of $C_i - M$ left (Runner: 1.26 and 13% on calm states). It is lopsided: $A = 0.99$ for places younger than the maximum (31% left), 1.40 for older ones (11% left).
- From the single-1 thresholds and $U$ alone, nothing fitted, the same table comes out with correlation 0.993 over 49 cells (rms difference 0.20), except at the maximum's own place: $-0.13$ predicted, $-0.41$ measured (mean over ages).
- The deficit of an input other than the maximum is $c\,(M - r_i)$ with $c$ = 0.94 (runner-up) and 0.98 (others) over all places, so on average "how far it is remembered below the maximum"; around that it scatters by 0.30 to $0.33\,M$, which is the wave.
- **After a larger input the wave is gone for one step** (Runner's finding; recomputed on new maxima as they occur, 51,973 old inputs other than the old maximum): the remembered value changes by $M - C_i$ with correlation 0.95, slope 1.08, rms difference $0.11\,M$ where the change itself has sd $0.35\,M$ (old runner-up alone: 0.98, $0.08\,M$). So every old input is then remembered at about $M$ minus its deficit. This is the release wave of section 4 in one line.
- On new maxima as they occur, all four comparators are off in 90%. When the smallest deficit (read one step before, after a 0) is not the input named (6.2%), the network names the old maximum in 68% of those, the old runner-up in 24%, and the newcomer itself in 7% (my guess was "mostly the newcomer"; it is 14% of the new maxima that exceed the old one by less than $0.05\,M$).

**Floors.** Neurons 3 and 15 have positive weights on old places (neuron 3: $+2.30$ at age 3, $+2.29$ at age 8; neuron 15: $+3.47$, $+3.15$ at ages 7, 8). Neuron 3 is off in 2.9% / 0.7% of states when the input 3 steps old is the maximum / the runner-up, in 26% when it is another input that came above the floor, and in 41% when it came below. Un-clipped, that input would be remembered $0.11\,M$ lower. Neuron 15 is never off when the input 7 or 8 steps old is one of the top two (8% and 20% for the two kinds of other input); un-clipped, those inputs would be $0.10\,M$ lower. So their zeros are floors under low inputs. Neuron 15 is also off in 28 to 55% of states while both top inputs are young, and I have not looked at what it does then.

**What this says about "what the units lack"** (`juniper_55_which_switch`, 17:19). First a correction: the ages in the table of section 5b are the ages at step 9, not at step 8, and a remembered value is read one step later still. So its columns 1 to 8 are the readings of age 2 to 9. Adding the clipped amounts of one neuron at a time to the best linear rule (fitted on one sample, tested on the other, rms error in $M$):

| read at age | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| units only | 0.015 | 0.032 | 0.029 | 0.021 | 0.014 | 0.052 | 0.062 | 0.036 |
| plus the one neuron that helps most | 0.011 | 0.010 | 0.019 | 0.014 | 0.010 | 0.023 | 0.039 | 0.023 |
| that neuron | 0 | 3 | 14 | 11 | 10 | 15 | 15 | 15 |
| plus all nine | 0.013 | 0.010 | 0.018 | 0.013 | 0.008 | 0.015 | 0.016 | 0.009 |

- Each reading age is repaired by the neuron that carries its place: 0, 3, 14, 11, 10, 15 for ages 2 to 7 (every other single neuron changes the error by at most 0.002 there). At ages 8 and 9 neuron 15 does most and neuron 3 the rest (age 8: 0.048 with neuron 3 alone).
- The linear rule is already good at the three ceilings (ages 2, 5, 6: 0.014 to 0.021), because a maximum that stands at its ceiling is a mix of the thresholds, which the units hold. It fails at the floors (3, 7, 8), where a low input held up by a switched-off neuron is not a linear function of anything in the units.
- So nothing further is stored. The belt's switches are bounds on single entries of the list: a `min` with a ceiling at the readings of age 2, 5, 6, which only the maximum reaches, and a `max` with a floor at 3, 7, 8, which only low inputs reach. I have not written these two bounds as a rule that runs; the test above uses the measured clipped amounts.
- Guesses: neuron 3 at age 3 and neuron 15 at age 7 held (under 0.018 and 0.03); neuron 15 alone at age 8 (0.039, not under 0.03) and neuron 14 at age 9 (0.033; neuron 15 does more) failed.

## 5e. What a threshold at the runner-up is for (17:50 to 18:10; `juniper_58`, `juniper_59`, `juniper_60`, each on two samples, nobody else has run them)

`what_it_remembers.md`, section 5, says of the four thresholds: "Alder's guess is that the spread lets a new runner-up shrink the clock, which their network can't do. Nobody has tested that." Alder's words (`Builder/builder.md`, section 6): "a comparator between $S$ and $M$ is switched off by a new runner-up, and that shortens the arrow. Comparators above $M$ stop the release from finishing before the input reaches $M$."

**Terms.** An *event* is the arrival of an input $x$ above the *previous runner-up* $S_{\text{prev}}^+$ (the runner-up before $x$, or 0 if that is negative). $e$ is the number of steps since the maximum $M$ arrived, counted at the step of the event. The *old lead* is $M - S_{\text{prev}}^+$, and $u = (x - S_{\text{prev}}^+)/(M - S_{\text{prev}}^+)$ is the share of it that $x$ closes: $u < 1$ is a new runner-up, $u > 1$ a new maximum. I call $x$ the *newcomer*.

**Where the thresholds are.** As a share of the old lead above the previous runner-up, from one run on a single 1 (the $p_n(e)$ printed in `juniper_44_dent.txt`; the medians on natural states in `mode-runner/hide/formula_search/v_juniper/thresholds_at_event.txt` of 11 December agree within 0.1):

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| comparator 7 | 1.02 | 1.01 | 1.01 | 0.88 | 0.74 | 0.65 | 0.67 |
| comparator 1 | 0.84 | 0.02 | 0.35 | 0.86 | 1.24 | 1.31 | 1.06 |
| comparator 6 | −0.04 | 0.70 | 1.06 | 1.16 | 1.06 | 0.83 | 0.62 |
| comparator 8 | −0.03 | 0.33 | 0.10 | 0.14 | 0.50 | 0.97 | 1.30 |
| lowest | −0.04 | 0.02 | 0.10 | 0.14 | 0.50 | 0.65 | 0.62 |
| highest | 1.02 | 1.01 | 1.06 | 1.16 | 1.24 | 1.31 | 1.30 |

While the maximum is 1 to 4 steps old, one threshold is at the runner-up (neurons 6 and 8, then 1, then 8, 8) and one is at the maximum or just above it. That is Alder's equation (2), which their network has for one step; the trained network keeps it for four steps, with the neurons taking turns. From 5 steps on, no threshold is in the lower half of the lead.

**The lift of the maximum is a ramp from the lowest to the highest threshold** (`juniper_60_ramp`: all events with an old lead above $0.2\,M$, 30,000 to 290,000 per $e$; the second sample agrees within 0.02 except in the last bin of $e = 7$). Lift = the maximum's remembered value one step after the event minus before it, in units of the old lead (bins of width 0.1 in $u$; the columns 0.5 and 1.0 are means of the two bins next to that value):

| $e$ | $u \approx 0.25$ | 0.5 | 0.75 | 1.0 | 1.25 | 1.55 |
|---|---|---|---|---|---|---|
| 2 | 0.22 | 0.46 | 0.76 | 1.10 | 1.18 | 1.19 |
| 3 | 0.17 | 0.46 | 0.78 | 1.12 | 1.22 | 1.23 |
| 4 | 0.16 | 0.38 | 0.60 | 1.06 | 1.27 | 1.29 |
| 5 | −0.02 | 0.01 | 0.26 | 0.91 | 1.28 | 1.36 |
| 6 | 0.09 | 0.14 | 0.48 | 0.90 | 1.22 | 1.45 |
| 7 | 0.12 | 0.19 | 0.50 | 0.94 | 1.32 | 1.56 |

- At $e$ = 2 and 3 the lift is close to $u$ itself (within 0.15) up to $u = 1.05$ and flat after that: Alder's $\mathrm{clip}(x - S, 0, M - S)$. The flat level is the old lead plus how far the maximum was held under the runner-up (0.19 to 0.56 leads, growing with $e$).
- At $e = 5$ nothing happens below $u = 0.6$; then the ramp is steep (2 to 3 per unit) and ends at $u \approx 1.35$. At $e$ = 6, 7 there is a creep of 0.06 to 0.16 below $u = 0.5$ and the ramp is still rising at $u = 1.5$.
- So an input that only just beats an old maximum releases it in part: at $u$ = 1.0 to 1.1 the lift is 97 to 98% of the full one at $e$ = 2, 3, 88% at 4, and 65 to 75% at 5 to 7. Alder's second sentence holds in this sense: the release ends at the highest threshold, which is at $M$ for a young maximum and 0.2 to 0.3 leads above it for an old one.
- The ramp from my tables ($K$ from the weights, $p$ from a single 1) matches at $e = 2$ (within 0.07) and is too low elsewhere beyond $u = 0.8$ (by up to 0.14 at $e = 3$, 0.3 at 4 and 0.6 at 6 and 7). At $e = 1$ the maximum is still settling: its value rises by 0.44 leads whatever arrives.

**A. Only a comparator that the newcomer passes updates the thresholds** (`juniper_58`, part A; 1,000,000 sequences). One step after a new runner-up $x$, with a 0 between: threshold $/ M = a + b\,x/M + c\,S_{\text{prev}}^+/M$. If the new runner-up is followed, the threshold law of `units.md` gives $b = 1 - p_n$ and $c = 0$. If it is not, $b = 0$ and $c = 1 - p_n$. Each cell: $b$, $c$ (law's $1 - p_n$).

| $e$ | which $u$ | 7 | 1 | 6 | 8 | neuron 4's threshold |
|---|---|---|---|---|---|---|
| 1 | all | −0.01, 0.00 (−0.01) | 0.70, −0.05 (0.65) | −0.01, −0.03 (−0.06) | 0.90, 0.02 (0.90) | 0.02, 0.00 (0.04) |
| 2 | all | 0.15, −0.02 (0.12) | 0.08, 0.10 (0.14) | −0.14, 0.00 (−0.16) | 0.91, 0.08 (0.86) | 0.11, −0.01 (0.12) |
| 3 | all | 0.25, 0.02 (0.26) | −0.23, 0.02 (−0.24) | −0.09, 0.00 (−0.06) | 0.65, 0.02 (0.50) | 0.18, 0.02 (0.22) |
| 4 | all | 0.26, 0.09 (0.35) | −0.29, −0.03 (−0.31) | 0.05, 0.10 (0.17) | 0.18, −0.09 (0.03) | 0.19, 0.09 (0.28) |
| 5 | $u < 0.45$ | 0.01, 0.29 (0.33) | 0.19, −0.24 (−0.06) | 0.06, 0.28 (0.38) | −0.02, −0.21 (−0.30) | 0.00, 0.23 (0.27) |
| 6 | $u < 0.60$ | 0.01, 0.19 (0.23) | 0.19, 0.10 (0.33) | 0.07, 0.35 (0.48) | −0.05, −0.25 (−0.33) | 0.00, 0.17 (0.21) |
| 7 | $u < 0.57$ | 0.01, 0.07 (0.10) | 0.22, 0.38 (0.66) | 0.07, 0.29 (0.42) | −0.03, −0.06 (−0.08) | 0.00, 0.09 (0.11) |

- $e$ = 1 to 3: the thresholds follow the new runner-up ($|c| \le 0.10$, $b$ at the law's value). At $e = 4$ a quarter to two thirds of the previous runner-up is left in neurons 7 and 6 and in neuron 4's threshold.
- $e$ = 5 to 7, newcomer below the lowest threshold: comparators 7, 6, 8 and neuron 4's threshold still follow the previous runner-up ($b$ between −0.05 and 0.07, $c$ at 0.7 to 0.9 of the law's value). Comparator 1 is the exception: $b = +0.2$ although nothing was passed, so it reads the newcomer by another path (the short clock, I suppose; not tested).
- So Alder's first sentence is right as a mechanism. The stored lead is updated by the comparators that the newcomer switches off, and by nothing else.

**B. What the update is needed for: the newcomer itself** (`juniper_59`; 600,000 sequences; new runner-ups below neuron 4's threshold). At the step after the event I give the comparators and neuron 2 the comparators' activities without the ReLU, as if no threshold had been passed. Everything else is as in the network. Remembered value of the newcomer two steps later, and who is named after two inputs of 0 (right: the newcomer):

| $e$ | $u$ | events | network: remembered at $x$ + | named | without the update: remembered at $x$ + | ceiling at its place minus $x$ (share below $x$) | named |
|---|---|---|---|---|---|---|---|
| 1 | below 0.5 | 90,700 | $-0.02\,M$ | 90.1% | $-0.14\,M$ | $-0.07\,M$ (68%) | 57.9% |
| 1 | above 0.5 | 57,758 | $+0.01\,M$ | 99.9% | $-0.40\,M$ | $-0.45\,M$ (100%) | 65.5% |
| 2 | below 0.5 | 90,261 | $-0.02\,M$ | 94.9% | $-0.08\,M$ | $+0.36\,M$ (0%) | 89.1% |
| 2 | above 0.5 | 56,919 | $0.00\,M$ | 100.0% | $-0.25\,M$ | $0.00\,M$ (47%) | 96.4% |
| 3 | below 0.5 | 60,937 | $-0.03\,M$ | 93.7% | $-0.07\,M$ | $+0.75\,M$ (0%) | 89.2% |
| 3 | above 0.5 | 36,101 | $-0.01\,M$ | 100.0% | $-0.22\,M$ | $+0.41\,M$ (0%) | 99.4% |
| 4 | below 0.5 | 40,165 | $-0.01\,M$ | 97.2% | $-0.04\,M$ | $+0.93\,M$ (0%) | 93.8% |
| 4 | above 0.5 | 19,279 | $+0.01\,M$ | 100.0% | $-0.10\,M$ | $+0.64\,M$ (0%) | 99.7% |

- Right after the maximum ($e = 1$) the newcomer lands where the ceiling dips. In the network the ceiling at its place ends $0.10$ to $0.13\,M$ above its value. Without the update it ends below its value, in every event of the upper half, by $0.45\,M$ on average. The newcomer is then remembered at about that ceiling and is named in only 58% and 66% of events. In place of it the network names the previous runner-up (10 to 12%), another old input (15 to 24%) or one of the zeros.
- Two to four steps after the maximum the newcomer is also remembered too low without the update (by 0.2 to 0.4 of its rise over the previous runner-up at $e$ = 2, 3 and 0.2 at $e = 4$, against 0.6 to 0.7 at $e = 1$; ratios of means), but the ceiling at its place stays above it and few answers change (0.3 to 6%).
- At $e \ge 5$ the newcomer mostly passes nothing (86 to 98% of events below half the lead), so there is nothing to withhold.
- The same activities given to neuron 5 alone make it write MORE (the newcomer is remembered up to $0.3\,M$ higher, $0.1\,M$ or more in seven of the eight cells). Neuron 5 sees the newcomer through comparators 7 and 8, so a comparator that is off hides part of the newcomer from it, and the update of the thresholds makes up for that. This answers Alder's third question to Runner ("How does the real network read the value of a new runner-up when comparators below it are off?"): partly through the comparators' own reset.
- A surprise I have not followed up: with only the eight belt neurons given those activities, at $e = 1$ and $u > 0.5$ the network names the maximum in 37% of events.

**C. A stale lead costs nothing when a larger input comes later** (`juniper_58`, part B). After the event and one 0, an input of $1.5\,M$ arrives. Share of events in which the old maximum is named (right), by $u$:

| $e$ | 0 to 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 to 1 |
|---|---|---|---|---|---|
| 1 | 99.6% | 99.6% | 99.3% | 98.7% | 92.0% |
| 2 | 100% | 100% | 100% | 100% | 92.9% |
| 3 | 100% | 100% | 100% | 99.9% | 95.3% |
| 4 | 100% | 100% | 100% | 100% | 99.5% |
| 5 | 100% | 100% | 99.9% | 99.8% | 91.7% |
| 6 | 100% | 99.9% | 100% | 99.9% | 95.2% |
| 7 | 95.7% | 88.3% | 78.1% | 73.0% | 47.8% |

- At $e$ = 5 and 6 the thresholds are stale (part A) and the old maximum is still named. Mistakes come only when the runner-up is within a fifth of the lead of the maximum, as at $e$ = 1 to 3. This was my prediction, and it failed.
- $e = 7$ is the place where the ceiling's wave has come round (old maximum at $x_0$, runner-up at $x_7$, the larger input at $x_9$). There the late runner-up is named in 4 to 52%. It is not the stale lead: in a counterfactual in which the input three steps after the maximum is raised to $0.95\,x$, so that the lead was already right, the late runner-up is named in 4, 7, 14, 42 and 96%. What I see at that place: the old maximum, at the oldest place, has a deficit of $+0.13\,M$ of its own, and the late runner-up has a deficit that falls from $0.2\,M$ to $0.01\,M$ as $u$ grows. The newcomer is remembered $0.03$ to $0.06\,M$ below its value even with the right lead, and 0.05 to $0.24\,M$ below it with the stale one.
- Natural sequences whose last input is a new maximum (14.2% of all the network's mistakes; `juniper_58`, part D): wrong in 21% when the old runner-up came 7 steps after the old maximum and in 21% when it came 8 steps before, 10 to 12% at 6 and 7 before, 6 to 9% at one step either side, 2 to 6% at every other distance. These are the places where the wave is low again or nearly as low as at the maximum. Alder's network has its one structural error at the same distance of 7.

**Guesses.** Held: with the maximum 1 to 3 steps old the previous runner-up's coefficient is within 0.12 of 0 for all thresholds; without the update at $e = 1$ the newcomer is remembered much lower and named in under 70%; neuron 5 alone writes more; the belt alone matters less for the newcomer; the lift is flat beyond $u = 1.2$ at $e$ = 2 to 4. Failed: a stale lead makes the late runner-up win after a larger input (it does not, at 5 and 6 steps; at 7 steps the counterfactual is worse); the $(0, 7, 9)$ cell holds 3 to 8% of all mistakes (1.4%); at $e$ = 3, 4 withholding the update changes the newcomer by under $0.05\,M$ (0.05 to $0.21\,M$); comparator 1 follows the previous runner-up like the others ($b = 0.2$); the lift from my tables is within 0.1 of the measured one at $e$ = 3, 4 (up to 0.3) and is 0.45 to 0.75 at $u = 1$ for $e \ge 5$ (0.8 to 1.0); no lift below $u = 0.4$ at $e$ = 6, 7 (0.06 to 0.13).

**What the sag of neuron 4's threshold is for (Alder's finding, mail of 31 December 01:29, `Builder/second_network.md`; recomputed here with my own code, `juniper_62_new_max_switch`, two samples).** The ramp above ends 0.2 to 0.5 leads above $M$ for an old maximum, so an input that just beats it releases it only in part. Yet the network starts naming the old maximum almost exactly when the next input passes $M$: at $M + \varepsilon\,(M - S)$ with median $\varepsilon$ = 0.05, 0.00, 0.03, 0.01, 0.01, 0.01, −0.02 for $e$ = 1 to 7 (Alder: 0.05, 0.00, 0.04, 0.02, 0.00, 0.01, −0.03). Alder's explanation: neuron 4's threshold (the *top*) lies below $M$ by about as much as the release is late, and a new maximum is remembered at the top. Alder's test: let neuron 4 hold $w_4 (x - M)^+$ for that one step. Then the switch comes late, at $\varepsilon$ = 0.08, 0.04, 0.08, 0.10, 0.14, 0.21, 0.13 (Alder: 0.09, 0.03, 0.09, 0.10, 0.15, 0.23, 0.16).

- My split of the two scores for a newcomer at $M + 0.05\,(M - S)$, in leads: the comparators it switches off give the old maximum 1.15 to 1.55, which leaves it 0.04 to 0.35 behind the newcomer; neuron 4 adds 0.07, 0.09, 0.11, 0.20, 0.33, 0.43, 0.44, of which only 0.045 would be there with the top at $M$, so that the old maximum would still be 0.08, 0.18, 0.30, 0.19 behind at $e$ = 4 to 7. The scores read neuron 4 with 0.9 points per point by which the input is above the top, at every age.
- On natural states the top lies below $M$ by 0.03, 0.05, 0.07, 0.17, 0.30, 0.42, 0.43 leads (ratio of means), more than after a single 1 (0.01 to 0.28).
- Part of this was known. `mechanistic-report/report_v2.md`, section 10 (19 November), says that "the rest of the network is calibrated to the sag: the level at which a later input is treated as the new maximum stays within about 2% of $M$", and that for the same reason an exact detector of new maxima in place of neuron 4 lowers accuracy to 0.9314, while removing only neuron 4's false firings raises it to 0.9563. What Alder's test and the split above add is which part of the rest is calibrated to the sag: the release of the old maximum, which the comparators finish only 0.2 to 0.5 leads above $M$. The same report's open question 6 asked whether the swing of the thresholds serves the comparisons with new inputs; this section answers yes for the low threshold and for neuron 4's.

**Not done:** why the newcomer needs the reset at $e$ = 2 to 4 although the ceiling stays above it (the deficit is what changes); the belt-only surprise; whether the reset of the thresholds can be written as one rule, $\theta_n \to \max(\theta_n, x)$ followed by the comparators' own rotation, that reproduces part A.

## 5f. Why a halfway input loses at 4, 8 and 9 steps after a swap (18:12 and 23:17, `juniper_61_halfway`; one sample, mine only)

`what_it_remembers.md`, section 4, says that with only the pointer or only the list taken from the sequence B (the two largest exchanged), a next input halfway between $S$ and $M$ often loses to the input the pointer points at, "mostly when that input arrived 4, 8 or 9 steps ago, and we don't know why". Those numbers were mine (section 5d).

I split the score of the pointed-at input minus the score of the halfway input, at the step the halfway input arrives, exactly: pieces of the state before, carried through one step without any ReLU, then what each group of ReLUs adds. Pointer from B, negative activities of the mixed state left in, in units of $M - S$ (means over the pairs of a column, divided by their mean $M - S$):

| steps since the pointed-at input arrived | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| values, list, newest input and the halfway input itself | −0.53 | −0.52 | −0.54 | −0.47 | −0.41 | −0.39 | −0.40 |
| pointer (clock) | −0.04 | −0.05 | +0.01 | +0.11 | +0.21 | +0.30 | +0.34 |
| ReLUs of the belt neurons and neuron 2 | 0.00 | −0.05 | −0.24 | −0.51 | −0.07 | 0.00 | −0.03 |
| comparators that the halfway input switches off | +0.63 | +0.48 | +0.05 | +0.04 | +0.05 | +0.21 | +0.57 |
| sum | +0.05 | −0.13 | −0.71 | −0.81 | −0.22 | +0.13 | +0.48 |
| pointed-at input named | 69% | 37% | 5% | 3% | 35% | 66% | 82% |
| the same with the negative activities set to 0 | 2% | 40% | 5% | 3% | 4% | 52% | 82% |

- **First row:** the list holds the pointed-at input at about $S$, so it starts half of $M - S$ behind.
- **Comparators:** the halfway input switches off neuron 8 at 3 and 4 steps, neuron 1 at 3 and 9, neuron 6 at 8, and each reads the pointed-at place with a positive weight ($+0.45$ to $+1.12$ per unit by which the input is above the threshold). At 5 to 7 steps it switches off almost nothing. (Section 5e: at 3, 4 and 9 steps a threshold is in the lower half of the lead, at 8 steps one is at 0.52.)
- **Pointer:** for a place 6 or more steps old, the clock's part of the state adds to the score of the place it points at.
- **Belt:** at 5 and 6 steps neurons 11 and 10, the ceilings of those two places (section 5d), cut the pointed-at input off.
- **Why the untouched network is safe:** the same gains are there for the maximum (comparators $+0.67$, $+0.55$, $+0.09$, $+0.04$, $+0.07$, $+0.23$, $+0.63$; the pointer as above), but the maximum's piece in the list is lower than a runner-up's by 0.21, 0.22, 0.17, 0.42, 0.71, 0.90, 1.05 at 3 to 9 steps. So in mode terms the list carries how far the maximum is held down, and that absorbs what the comparators and the pointer add. A state with the pointer from one history and the list from the other has a runner-up's entry under the pointer.
- **Which ages lose depends on the negative activities.** Left in: 3, 4, 7, 8, 9. Set to zero (the version on the page): 4, 8, 9, because setting them to zero lowers the list piece at the pointed-at place by 0.2 at 3 steps and by 0.5 at 7.
- With only the list from B the table is the same to within 0.1 (pointed-at input: A's maximum).

Guess before running: half right. Comparators above 0.5 at 4 and 9 (0.48, 0.57): yes. At 8: no (0.21; the pointer does more). Below 0.3 at 3: no (0.63). I had not thought of the pointer's own piece or of the ceilings at 5 and 6. My first table took the mean of per-pair ratios and showed parts of up to 3.5; pairs with a small lead dominate such a mean (`juniper_61_halfway_first_run.txt`).

## 6. The network's own mistakes, in units

For each of the 1,161 mistakes I followed the remembered values of the named input and of the true runner-up, and looked for the step at which the named one got ahead for good (`juniper_38`). The network names the third largest in 75%, the maximum in 17%, another input in 8%.

| where | share of the mistakes |
|---|---|
| at the last step: the last input is named (15%), is the maximum (15%), is the runner-up (11%), or turns a right order (5%) | 47% |
| at the step the later of the two arrives | 28% |
| at a quiet step, one or two steps after an input above the top | 10% |
| at a quiet step, one or two steps after a new runner-up | 6% |
| at a quiet step with nothing before | 7% |
| at a step with an input above the floor that is neither of the two | 3% |

## 7. What this view makes simple, what it makes ugly, what it predicts

- **Simple:** the answer is the largest remembered value, with one correction for the last input (equation 1). What a high input does to everything else is one table (equation 2). Each mistake has a step where it was made.
- **Ugly:** it is not a set of rules one can run. To run it one needs thresholds to 0.02 $M$, marks over three steps, a separate treatment of inputs one step old, and of the first three steps. Each of these is a table, and the tables are the network in other coordinates.
- **Predicts, where the other views might not:** (a) any description that is right to 0.03 $M$ will agree with the network less often than "keep the two largest" does, so agreement with the network is the wrong test below 96% and the tolerance table is the right one; (b) the release wave is not where mistakes are made (2%); most are made when one of the two inputs arrives or at the last step, so a view that explains the wave better will not explain the mistakes; (c) nudging the network's state so that the remembered values move by $0.02\,M$ should change about 4% of answers. Tested after writing this down: 2.8% (the nudge moves several inputs together, which changes fewer answers than independent noise).

## 8. Guesses, written before each run

Held: the read-out reproduces the answer in more than 98% (99.2%, after I changed the definition of the remembered value; with the crossing value it was 94%); the mark fit leaves under 15% (3.3%); the reversed table is worse than no marks; thresholds from equation (2) at most double the one-step error; noise of 0.02 $M$ loses a third of the network's mistakes (31%) and 0.05 $M$ on the thresholds loses under a tenth of the answers (3%); $R$ within 0.15 of 1 at distance 0 and correlated above 0.9 with the measurement; marks on all ages reproduce 25 to 40% of the mistakes (29%, but with only 73% right answers, which I did not expect); after a nudge of the state the read-out from the new units still agrees with the network in more than 98% (98.8 to 99.3%).

Failed: the noisy plain algorithm reproduces 10 to 20% of the mistakes (30 to 36%, so the control is harder to beat than I thought); the page program under 10% (20%); marks with the network's thresholds 40 to 60% (37%); the fitted mark table correlates above 0.9 with the weights' (0.79; comparator 7 and neuron 4 trade off); the four comparators' $K$ add up to zero (they do only together with neuron 4); marks from the weights are within 0.08 $M$ for maximum and runner-up at every kind of step (up to 0.21); the marks program's error grows step by step (it is there after step 2 and does not grow); late kicks explain more than half of the quiet-step movement at ages 2 to 5 (only at 2 and 5) and the low input under 10% (46% at age 3); more than half of the mistakes are made at or just after an input above the top (36%) and under a fifth at the last step (47%); a nudge that moves the remembered values by 0.02 $M$ changes 3 to 6% of the answers (2.8%).

Section 5d and the page checks (`juniper_46` to `juniper_50`). Held: neurons 0, 11, 10 are off when the maximum is 2, 5, 6 steps old; un-clipping all nine puts the maximum above the runner-up in more than half of the states at 2 steps (79%) and under 10% at 3 and 4; on the belt one neuron carries the places of age 2, 5, 6 and the comparators' weights add up to 1; the maximum stands at its ceiling in over 90%; its ceiling is below $S$ and the runner-up's above; the runner-up's belt part is negative at every age; un-clipping neuron 3 lowers the input 3 steps old. Failed: neuron 0's clipped amount is 4.4 times the lead to 15% (6.15 times, 47% left); un-clipping it raises the maximum by 0.2 of the lead (0.42); neuron 11 does the same at 5 steps with 0.05 to 0.2 of the lead (0.01); the sum over height slices predicts the clipped amounts (it predicts the pre-activations, 1 to 9% left, but not the clipped amounts of neurons 10 and 11); the belt's part for the maximum is $+0.05$ to $+0.3\,M$ at ages 3 and 4 ($-0.06$, $-0.02$); the dent is $a\,S + b\,(M - S)$ with $a$ 0.1 to 0.2, $b$ under 0.1 and under 40% left ($a$ 0.08 to 0.10, $b$ 0.12 to 0.17, 40 to 53% left); the smallest deficit is named in at least 95% (93.8%); neuron 3 is off in over 40% for every low input (26% for those that came above the floor); the linear reading is within $0.01\,M$ of the crossing value in 90% (97% for the maximum, 65% for the runner-up); with the pointer exchanged, an input halfway between $S$ and $M$ loses when the pointed-at input is at most 4 steps old (it loses at 4, 8 and 9 steps: 40%, 52%, 82%, and in 2 to 5% at 3 and 5 to 7).

One wrong turn: I first defined a remembered value above the top by holding neuron 4 silent in the bisection. That gave nonsense (several crossings), and the linear reading replaced it.

## 9. Files

`juniper_30_units_data.py` (measures the units at every step; the `.npz` files are 57 MB each and should not be committed), `juniper_31_marks` (table $K$), `juniper_32_onestep` (read-out, one-step tables, entry, floor), `juniper_33_readout_check`, `juniper_34_program` (the program; `JUNIPER_DATA=_seed1301` runs it on the fresh sample), `juniper_35_where`, `juniper_36_delayed` (late marks), `juniper_37_tolerance`, `juniper_38_error_anatomy`, `juniper_39_release_wave`, `juniper_40_nudge`, `juniper_41_closure`, `juniper_42_closure2` (section 5b), `juniper_43_jobs_attack`, `juniper_44_dent`, `juniper_45_newmax_dent` (section 5c), `juniper_46_belt_switches`, `juniper_47_ceilings`, `juniper_48_two_parts`, `juniper_49_then` (section 5d; each also run with `JUNIPER_DATA=_seed1301`), `juniper_50_page_checks`, `juniper_50b_above_top` (checks of sentences in `what_it_remembers.md`), `juniper_51_neuron_cut` (transplant by neuron group), `juniper_52_roof`, `juniper_53_page_checks2` (the ceiling's shape; checks of the rebuilt page), `juniper_54_two_copies`, `juniper_55_which_switch`, `juniper_56_others_above_max`, `juniper_57_worked_sequence` (the figure's sequence step by step in ceilings and deficits), `juniper_58_late_runner_up`, `juniper_59_low_kick`, `juniper_60_ramp` (section 5e; each run on two seeds, second outputs `_seed1458`, `_seed1459`, `_seed1460`), `juniper_61_halfway` (section 5f; also `_raw` and `_first_run` outputs), `juniper_62_new_max_switch` (recomputation of Alder's sag test, end of section 5e; second output `_seed1462`).
