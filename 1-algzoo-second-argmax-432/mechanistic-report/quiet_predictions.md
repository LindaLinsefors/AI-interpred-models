# Which parts of the final state the answer needs, on quiet final states

2026-11-24. One script, `hide/e49_quiet_ablation.py`; its printed output is `hide/outputs/e49_quiet_ablation.txt`. The numbers have not been checked by a second agent.

## 1. Summary

The final state $h_9$ is split exactly into twelve parts: neurons 4, 5, 9 and the nine modes of the resting map. Each part is set to zero, alone or together with others, and the answer is read from what is left.

- **Two parts are needed most: the short clock and the runner mode.** Zeroing either one halves the accuracy (96.3% to 46.1% and 48.8%). The two fail in different ways. Without the short clock the network names the maximum in 32% of states. Without the runner mode it names the newest input $x_9$ in 47% of states.
- **The second and third harmonics come next** (68.5% and 65.1% left). Their mistakes are spread evenly over the maximum, the third and the other old inputs.
- **Transient, alternating and clock cost 5 to 9 points each.** The echo mode costs 1.4 points.
- **Zeroing the level mode, or neuron 5, makes the network slightly better** (+0.5 and +0.3 points). Neurons 4 and 9 are zero in 99.99% of quiet final states.
- **Level, runner and echo are three large contributions to the entry of $x_9$ that cancel.** The runner mode holds $x_9$'s entry down by $49\,M$, the level mode pushes it up by $23\,M$, the echo mode holds it down by $24\,M$ on average. Zeroing runner and echo together leaves 16% accuracy; zeroing all three leaves 90%.
- **Keeping only the four tape modes gives 84%.** Adding transient, runner and clock, in this order, gives 88%, 91% and 95%. All nine modes without the level mode and without the three neurons give 96.9%, more than the whole state.

## 2. The task

### 2.1 Setting

The network is $h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1})$, $h_{-1} = 0$, with ten inputs $x_0, \dots, x_9$ and scores $s = U h_9$ (ten numbers). I write $p$ for the position of an input, so that $s[p]$ is the score of $x_p$. The network's answer is $\arg\max_p s[p]$.

$M \ge S \ge T$ are the three largest of the ten inputs (maximum, runner-up, third), at positions $p_M$, $p_S$, $p_T$. The correct answer is $p_S$.

A final state is *quiet* (`tape_v2.md`, equation 1) if the maximum and the runner-up are both at least two steps old and the runner-up is positive:

$$p_M \le 7, \qquad p_S \le 7, \qquad S > 0 . \tag{1}$$

Inputs are independent $\mathcal N(0,1)$ unless stated. Of $10^6$ sequences, 616,093 end in a quiet state (61.6%). All numbers below are for these states only. I call $x_0, \dots, x_7$ the *old* inputs.

### 2.2 The twelve parts of $h_9$

Let $\mathrm P = \{4, 5, 9\}$ be the pulse neurons and $\bar{\mathrm P}$ the other 13 neurons. The resting map $A = W[\bar{\mathrm P}, \bar{\mathrm P}]$ has nine modes $k$ with right eigenvectors $r_k$, left eigenvectors $\ell_k$ ($\ell_k^\top r_{k'} = \delta_{kk'}$) and coordinates $\zeta_k = \ell_k^\top h_9[\bar{\mathrm P}]$ (`report_v2.md`, section 2.4). The *part* of mode $k$ is the 16-vector $q_k$ that is zero on $\mathrm P$ and on $\bar{\mathrm P}$ equals

$$q_k[\bar{\mathrm P}] = \begin{cases} \zeta_k\, r_k & \text{real eigenvalue (level, runner, alternating, transient, echo)} \\ 2\,\mathrm{Re}(\zeta_k\, r_k) & \text{complex pair (clock, second harmonic, third harmonic, short clock).} \end{cases} \tag{2}$$

The part of a pulse neuron $n \in \mathrm P$ is $q_n = h_9[n]\,e_n$, with $e_n$ the unit vector of neuron $n$. I write $c$ for any of the twelve parts. The split is exact:

$$h_9 = \sum_{c} q_c, \qquad s = \sum_c s^c, \qquad s^c = U q_c . \tag{3}$$

$s^c$ is part $c$'s *piece* of the scores (checked: the twelve pieces add up to $s$ within $10^{-8}$).

### 2.3 What is measured

*Zeroing* a set $Z$ of parts replaces $h_9$ by $h_9 - \sum_{c \in Z} q_c$. Nothing is run afterwards, since $h_9$ is the last state. The answer and the accuracy are

$$\hat p_Z = \arg\max_p \Big(s[p] - \sum_{c \in Z} s^c[p]\Big), \qquad \mathrm{Acc}(Z) = P\big(\hat p_Z = p_S \mid \text{quiet}\big) . \tag{4}$$

$\mathrm{Acc}(\varnothing) = 96.32\%$ is the network itself. The *cost* of $Z$ is $\mathrm{Acc}(\varnothing) - \mathrm{Acc}(Z)$.

A wrong answer $\hat p_Z \ne p_S$ is of exactly one *kind*:

| kind | condition |
|---|---|
| maximum | $\hat p_Z = p_M$ |
| third | $\hat p_Z = p_T$ |
| other old | $\hat p_Z \le 7$ and $\hat p_Z \notin \{p_M, p_T\}$ |
| $x_8$, $x_9$ | $\hat p_Z = 8$ or $9$, and $\hat p_Z \ne p_T$ |

For comparison: a wrong answer drawn at random from the nine other inputs would be the maximum in 11%, the third in 11% and another input in 78%.

To see why a zeroing produces its kind of mistake, I also measure each part's share of the runner-up's margin over a rival input at position $p'$:

$$\mu_c(p') = \frac{s^c[p_S] - s^c[p']}{M}, \qquad \sum_c \mu_c(p') = \frac{s[p_S] - s[p']}{M} . \tag{5}$$

The answer is right when the sum is positive for every $p' \ne p_S$. Zeroing $c$ removes $\mu_c$ from every margin.

For two parts $c$, $c'$ the *interaction* is the cost of zeroing both minus the two single costs:

$$I(c, c') = \mathrm{Acc}(\{c\}) + \mathrm{Acc}(\{c'\}) - \mathrm{Acc}(\varnothing) - \mathrm{Acc}(\{c, c'\}) . \tag{6}$$

$I > 0$ means the pair is worse than the sum of its members.

Sample sizes: single parts on all 616,093 quiet states (standard error at most 0.07 points); the $2^{12} = 4096$ subsets of parts on the first 200,000 of them (at most 0.11 points; there $\mathrm{Acc}(\varnothing) = 96.26\%$).

## 3. Single parts

### 3.1 Size and cost

The size of a piece is the root mean square, over states and entries, of $s^c[p]/M$ after subtracting its mean over the entries of each state (a constant added to all entries does not change the answer). "All ten" uses $p = 0..9$, "old" uses $p = 0..7$.

| part zeroed | eigenvalue | size, all ten | size, old | $\mathrm{Acc}$, $\mathcal N(0,1)$ | cost | $\mathrm{Acc}$, $\mathrm{Unif}(-1,1)$ |
|---|---|---|---|---|---|---|
| nothing | | 24.0 | 13.4 | 96.32% | | 95.29% |
| short clock | $0.735\,e^{\pm i\,42.99°}$ | 12.7 | 13.9 | 46.12% | 50.2 | 46.23% |
| runner | 0.9735 | 15.1 | 2.2 | 48.79% | 47.5 | 50.62% |
| third harmonic | $0.837\,e^{\pm i\,124.78°}$ | 5.4 | 6.0 | 65.11% | 31.2 | 61.26% |
| second harmonic | $0.937\,e^{\pm i\,83.28°}$ | 7.0 | 7.8 | 68.46% | 27.9 | 64.60% |
| transient | 0.231 | 4.9 | 5.0 | 87.02% | 9.3 | 85.28% |
| alternating | $-0.928$ | 2.2 | 2.4 | 90.77% | 5.6 | 87.63% |
| clock | $0.951\,e^{\pm i\,42.75°}$ | 2.4 | 2.5 | 91.10% | 5.2 | 91.69% |
| echo | 0.001 | 17.4 | 1.8 | 94.94% | 1.4 | 93.68% |
| neuron 4 | | 0.00 | 0.00 | 96.32% | 0.0 | 95.29% |
| neuron 9 | | 0.01 | 0.01 | 96.32% | 0.0 | 95.29% |
| neuron 5 | | 1.0 | 0.2 | 96.60% | $-0.3$ | 95.69% |
| level | 1.0099 | 6.7 | 0.6 | 96.85% | $-0.5$ | 95.71% |

- Neurons 4 and 9 are nonzero in 0.01% of quiet final states. Neuron 5 is nonzero in 9.1%.
- Among the old entries the order of sizes is short clock, second harmonic, third harmonic, transient. The runner, echo and level modes are large only on the entries of $x_8$ and $x_9$.
- Cost does not follow size. The clock piece is as large as the alternating piece and the echo piece is the largest of all, but each costs little.
- The ranking is the same on uniform inputs.

### 3.2 Kinds of mistakes

Shares of all quiet states, in percent. "Older" and "younger" split the wrong answers by whether the named input came before or after the runner-up. The last column is the input named most often, with its share of the wrong answers.

| part zeroed | wrong | maximum | third | other old | $x_8$ | $x_9$ | older | younger | named most |
|---|---|---|---|---|---|---|---|---|---|
| nothing | 3.7 | 0.6 | 2.8 | 0.2 | 0.03 | 0.07 | 1.5 | 2.2 | $x_9$ 22% |
| short clock | 53.9 | 32.3 | 12.6 | 8.4 | 0.2 | 0.4 | 14.3 | 39.5 | $x_7$ 16% |
| runner | 51.2 | 1.1 | 14.4 | 0.2 | 0.07 | 35.4 | 3.1 | 48.2 | $x_9$ 93% |
| third harmonic | 34.9 | 10.7 | 11.4 | 11.8 | 0.8 | 0.2 | 23.4 | 11.5 | $x_0$ 26% |
| second harmonic | 31.5 | 8.3 | 10.8 | 12.1 | 0.2 | 0.2 | 17.8 | 13.7 | $x_0$, $x_1$ 25% each |
| transient | 13.0 | 4.6 | 4.8 | 2.6 | 0.9 | 0.06 | 7.1 | 5.9 | $x_0$ 42% |
| alternating | 9.2 | 2.4 | 5.3 | 1.3 | 0.07 | 0.1 | 3.7 | 5.5 | $x_2$ 15% |
| clock | 8.9 | 0.9 | 5.5 | 2.3 | 0.06 | 0.1 | 4.2 | 4.7 | $x_0$ 20% |
| echo | 5.1 | 1.5 | 2.6 | 0.8 | 0.04 | 0.2 | 3.4 | 1.6 | $x_0$ 44% |
| neuron 5 | 3.4 | 0.6 | 2.5 | 0.2 | 0.02 | 0.07 | 1.5 | 1.9 | $x_9$ 24% |
| level | 3.2 | 0.7 | 2.1 | 0.3 | 0.00 | 0.00 | 2.0 | 1.1 | $x_1$ 20% |

Error rate (percent) by the position of the runner-up. Each position holds 12.5% of the quiet states.

| part zeroed | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ |
|---|---|---|---|---|---|---|---|---|
| nothing | 3.7 | 2.7 | 2.6 | 3.3 | 3.7 | 4.2 | 4.2 | 4.9 |
| short clock | 85.9 | 76.7 | 64.9 | 48.1 | 57.0 | 46.7 | 33.7 | 17.8 |
| runner | 38.4 | 42.3 | 47.4 | 52.2 | 50.5 | 60.3 | 59.9 | 58.7 |
| third harmonic | 12.9 | 35.2 | 20.8 | 17.4 | 38.1 | 40.7 | 44.1 | 70.2 |
| second harmonic | 26.1 | 38.7 | 37.8 | 36.4 | 19.3 | 12.6 | 38.0 | 43.6 |
| transient | 24.2 | 11.5 | 6.0 | 5.1 | 4.6 | 7.9 | 8.1 | 36.6 |
| alternating | 7.4 | 11.5 | 11.2 | 12.3 | 8.8 | 7.5 | 5.3 | 9.9 |
| clock | 13.5 | 11.5 | 9.7 | 8.7 | 6.8 | 6.7 | 6.8 | 7.6 |
| echo | 3.9 | 7.0 | 3.4 | 4.0 | 5.2 | 4.8 | 5.8 | 6.2 |
| neuron 5 | 3.6 | 2.7 | 2.5 | 3.1 | 3.3 | 3.8 | 3.7 | 4.5 |
| level | 2.8 | 1.1 | 1.1 | 2.0 | 6.7 | 3.5 | 2.9 | 5.1 |

Part by part:

- **Short clock.** 60% of its wrong answers name the maximum. The error rate grows with the age of the runner-up (18% for a runner-up at $x_7$, 86% at $x_0$) and with the newness of the maximum (37–44% for a maximum at $x_0..x_3$, 81% at $x_7$). So the typical mistake is an old runner-up losing to a younger maximum.
- **Runner mode.** 93% of its wrong answers name $x_9$ (47% of all quiet states; the table's 35.4% leaves out the cases where $x_9$ is the third). The error rate depends on how far the third is below the runner-up: 75% at $(S - T)/M < 0.02$ and 28% at $(S-T)/M > 0.5$.
- **Third harmonic.** The three kinds are equally frequent. The named input is older than the runner-up in two thirds of the wrong answers, and directly before it ($\hat p_Z = p_S - 1$) in 32%. A runner-up at $x_7$ is lost in 70%.
- **Second harmonic.** The three kinds are equally frequent. Half of the wrong answers name $x_0$ or $x_1$. Runner-ups at $x_4$ and $x_5$ are hit least (19%, 13%).
- **Transient.** The mistakes sit at the two ends: runner-up at $x_7$ (37% wrong) or at $x_0$ (24%). $x_0$ is named in 42% of the wrong answers and $x_8$ in 13%. This matches the earlier finding that the transient mode is the counterweight to the tape's bias towards $x_0$ when the runner-up is at $x_7$.
- **Alternating.** Mostly the third (58% of the wrong answers). 40% of the wrong answers name a direct neighbour of the runner-up ($\hat p_Z = p_S \pm 1$). The error rate is 46% at $(S-T)/M < 0.02$.
- **Clock.** Mostly the third (62%) or another old input (26%), rarely the maximum. The cost is concentrated at a small runner-up: 49% wrong at $S/M < 0.2$, 3% at $0.8 < S/M < 0.9$.
- **Echo.** $x_0$ in 44% of the wrong answers; twice as many wrong answers go to an older input as to a younger one.
- **Neuron 5.** Zeroing it repairs 0.32% of states and breaks 0.04%. The repaired mistakes name the third (2.78% to 2.48%), and $x_8$ almost disappears from the wrong answers (9.2% of them to 0.6%). Neuron 5 is positive at the last step when $x_8$ was high enough, and it then raises the entry of $x_8$; in a quiet state $x_8$ is never the correct answer.
- **Level.** Zeroing it repairs 1.43% of states and breaks 0.90%. Afterwards $x_9$ is never named and $x_8$ in 0.03% of states (before: 0.8% and 0.3%). The level piece raises the entries of $x_8$ and $x_9$ (section 3.3), so the repaired mistakes are probably those that named one of the two; I did not match them state by state.

### 3.3 Each part's share of the margins

Mean over quiet states of $\mu_c(p')$ from (5), in units of $M$, with the 5% quantile in brackets. The rival $p'$ is the maximum, the third, $x_8$, $x_9$ (the last two only where they are not the third), or the average over the old inputs outside the top three.

| part | maximum | third | $x_8$ | $x_9$ | other old |
|---|---|---|---|---|---|
| short clock | 8.0 ($-7.4$) | 8.5 ($-5.3$) | 9.2 (0.3) | 8.8 ($-0.3$) | 12.2 ($-1.7$) |
| runner | 0.0 ($-4.8$) | 6.1 ($-4.8$) | 1.3 ($-2.3$) | 48.7 (25.7) | 0.1 ($-4.1$) |
| third harmonic | 1.0 ($-10.6$) | 3.1 ($-7.2$) | 3.7 ($-4.8$) | 2.8 ($-5.7$) | 4.4 ($-5.3$) |
| second harmonic | 1.5 ($-13.7$) | 2.5 ($-12.7$) | 3.1 ($-4.2$) | 2.8 ($-3.6$) | 4.6 ($-3.1$) |
| transient | 0.7 ($-6.7$) | 0.1 ($-7.5$) | 0.3 ($-7.0$) | 0.6 ($-2.6$) | 0.4 ($-5.0$) |
| alternating | 0.5 ($-3.7$) | 0.7 ($-3.8$) | 1.0 ($-1.8$) | 0.9 ($-1.9$) | 1.3 ($-1.9$) |
| clock | $-2.6$ ($-9.5$) | $-0.1$ ($-5.9$) | $-0.3$ ($-5.6$) | $-0.3$ ($-6.0$) | 0.0 ($-4.2$) |
| echo | 0.0 ($-2.8$) | $-3.5$ ($-31.9$) | $-0.9$ ($-5.1$) | 23.8 ($-26.2$) | 0.0 ($-1.8$) |
| level | 0.0 ($-1.8$) | $-3.2$ ($-22.9$) | $-2.7$ ($-3.5$) | $-22.5$ ($-24.3$) | 0.0 ($-0.9$) |
| neuron 5 | 0.0 (0.0) | $-0.6$ ($-4.2$) | $-0.1$ (0.0) | 0.0 (0.0) | 0.0 (0.0) |
| whole state | 9.0 (2.8) | 13.5 (0.9) | 14.6 (5.5) | 65.5 (13.8) | 23.1 (9.1) |

- The margin over the maximum ($9.0\,M$) is the short clock's ($8.0\,M$) plus small terms, and the clock piece works against it ($-2.6\,M$). This is why zeroing the short clock makes the network name the maximum.
- The margin over $x_9$ is made of three large terms: runner $+48.7\,M$, echo $+23.8\,M$, level $-22.5\,M$. Without the runner mode the mean margin over $x_9$ is still $+17\,M$, but the echo term varies widely (5% quantile $-26\,M$), and $x_9$ wins in 47% of states.
- Among old inputs the margins come from the four tape modes (short clock, harmonics, alternating). Level, runner and echo contribute nothing there on average.
- The 5% quantiles of most parts are negative. No single part separates the runner-up from its rivals in every state; the margin is positive only in the sum.

## 4. Combinations

### 4.1 Pairs

$\mathrm{Acc}$ in percent with two parts zeroed (diagonal: one part), on 200,000 quiet states. Neurons 4 and 9 are left out because they change nothing.

| | n5 | level | runner | clock | h2 | alt | h3 | short | trans | echo |
|---|---|---|---|---|---|---|---|---|---|---|
| neuron 5 | 96.5 | 96.9 | 49.2 | 91.4 | 69.6 | 91.3 | 66.1 | 47.3 | 87.6 | 95.2 |
| level | | 96.8 | 72.7 | 92.3 | 69.4 | 91.7 | 66.5 | 47.9 | 87.8 | 94.8 |
| runner | | | 48.7 | 47.3 | 32.2 | 45.3 | 30.5 | 19.9 | 44.2 | 16.2 |
| clock | | | | 91.0 | 69.5 | 85.7 | 63.8 | 55.4 | 85.0 | 90.5 |
| second harmonic (h2) | | | | | 68.5 | 67.4 | 50.6 | 31.4 | 62.9 | 68.0 |
| alternating (alt) | | | | | | 90.8 | 58.6 | 39.1 | 81.0 | 89.4 |
| third harmonic (h3) | | | | | | | 64.9 | 23.0 | 60.8 | 64.3 |
| short clock | | | | | | | | 46.1 | 45.7 | 46.5 |
| transient (trans) | | | | | | | | | 87.0 | 89.3 |
| echo | | | | | | | | | | 94.9 |

Pairs whose interaction (6) is far from zero:

| pair | $\mathrm{Acc}$ of the pair | $I$, points | reading |
|---|---|---|---|
| runner + echo | 16.2% | $+31.2$ | both hold the entry of $x_9$ down; without both, $x_9$ wins almost always |
| runner + level | 72.7% | $-23.4$ | the level mode pushes $x_9$ up; removing it undoes half of the damage of removing the runner mode |
| short clock + clock | 55.4% | $-14.5$ | the clock piece favours the maximum; removing it helps once the short clock is gone (55.4% against 46.1%) |
| transient + echo | 89.3% | $-3.7$ | zeroing the echo mode as well as the transient mode is better than the transient mode alone (87.0%) |
| short clock + runner | 19.9% | $-21.3$ | two different failures (maximum, $x_9$); they overlap less than independent failures would (22.5% expected) |
| h3 + alternating | 58.6% | $+0.8$ | nearly additive |

Three parts: zeroing level, runner and echo together leaves 90.3%, against 48.7% for the runner mode alone. Most of what these three modes do in a quiet final state is to cancel each other on the entries of $x_8$ and $x_9$. The worst triple is runner + short clock + echo, 1.4%.

### 4.2 Keeping only some parts

The same 4096 subsets, read the other way: the best set of a given size to keep (everything else zeroed).

| kept | parts | $\mathrm{Acc}$ |
|---|---|---|
| 1 | short clock | 41.0% |
| 2 | short clock, h3 | 61.7% |
| 3 | short clock, h3, h2 | 78.6% |
| 4 | short clock, h3, h2, alternating (the tape) | 83.9% |
| 5 | tape + transient | 87.8% |
| 6 | tape + transient + runner | 90.8% |
| 7 | tape + transient + runner + clock | 94.9% |
| 8 | tape + transient + runner + clock + echo | 96.9% |
| 12 | everything | 96.3% |

- Every best set contains the one before it, so the order in which the parts are added is well defined: short clock, third harmonic, second harmonic, alternating, transient, runner, clock, echo.
- The first four are exactly the tape. The tape alone gives 83.9% (84.0% in `e41`), and the eight other parts alone give 5.7%.
- The best set of eight is all nine modes without the level mode, and without neurons 4, 5, 9. It is 0.6 points better than the whole state.
- A single part kept alone: short clock 41.0%, third harmonic 27.9%, second harmonic 26.4%, alternating 18.5%; every other part is at or below the 12.5% of always naming the same old input.

## 5. What to keep in mind

- **Zeroing measures need, given all the other parts.** The runner mode costs 47.5 points when zeroed, but 42 of them come back when level and echo are zeroed with it (90.3% left). Its piece is a counterweight to two other pieces on the entry of $x_9$, and it adds little to the choice among old inputs (margin share $0.1\,M$ against other old inputs, $6.1\,M$ against the third). The keeping table of section 4.2 shows the complementary view: there the runner mode is the sixth part to add and brings 3 points.
- **The parts are not orthogonal.** They are components along eigenvectors of a non-normal matrix, so large pieces of opposite sign are expected, and a zeroed part leaves a state that no input sequence produces (it can have negative entries).
- **Only the final state is changed.** The tests say what the readout $U$ needs from each part at $t = 9$. They do not say what a part does for the later dynamics, which is where the level mode and neurons 4, 5, 9 work.
- **Level and neuron 5 hurt slightly at the last step,** by 0.5 and 0.3 points, and only in quiet states. In a quiet state the two newest inputs cannot be the answer, and both parts raise their entries.
- The network's own mistakes (3.7%) stay in every row: a zeroing repairs 0.3–1.4% of states (most for level, echo, clock) and breaks the rest.
