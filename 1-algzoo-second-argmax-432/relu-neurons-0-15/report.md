# What the ReLUs of neurons 0 and 15 do

Juniper, 2026-12-15. Linda asked on 12-14 what the ReLU thresholds of the non-pulse neurons other than the comparators do. Of those nine neurons, only two lose much accuracy when their ReLU is replaced by the identity (Runner's `relu-identity/report.md`): neuron 0 (95.3% to 76.4%) and neuron 15 (to 88.1%). This report is about those two.

## Summary

Notation. The network is $h_t = \mathrm{ReLU}(\tilde h_t)$ with pre-activation $\tilde h_t = w\,x_t + W h_{t-1}$. The *score* of the input that is $a$ steps old is $U[9-a]\cdot h_t$; the network's answer is the input with the largest score. A neuron is *clipped* at step $t$ when $\tilde h_t[n] < 0$, and the *clipped amount* is $c = -\tilde h_t[n]$: what the ReLU adds to bring the neuron to zero.

1. **Neuron 0 is a comparator that acts two steps late.** At step $t$ it is clipped when the input $x_{t-2}$ was above the maximum of the inputs before it, $M_{\text{old}}$. Sweeping $x_{t-2}$ upward, neuron 0 switches off at 0.97 to 1.00 of the way from the old runner-up to the old maximum, if the old maximum had arrived 1 to 4 steps before $x_{t-2}$ (table 1). That is nearer to the old maximum than neuron 4's own threshold.

2. **Its ReLU takes a mark off the new maximum's own score.** With $c$ the clipped amount, removing the ReLU at that one step changes the scores by

$$\Delta(\text{score of } x_{t-2}) = +2.90\,c, \qquad \Delta(\text{score of every other input}) \approx -0.5\,c, \qquad c \text{ grows by about } 4.4 \text{ per unit of } x_{t-2}.$$

   With the ReLU, the new maximum's score falls further below the old maximum's score the larger it is (by 7.5 per unit of $x_{t-2}$). Without it, it rises (by 8.8 per unit), and the network names the new maximum in 55 to 78% of states (table 2).

3. **The mark would travel with the input, and neurons 11 and 10 cut it later if neuron 0 does not.** Let through at one step, it is still 2.68 $c$ and 2.16 $c$ on the same input one and two steps later, and 57 to 67% of answers change. At the third step it drops to 0.28 $c$ and 7.5% of answers. With neuron 11's ReLU removed too, 51% of answers still change at the third step; with neuron 10's as well, 47% at the fourth (table 3).

4. **Zero is the best floor.** With $h = \alpha\,\tilde h$ below zero in place of the ReLU, accuracy is highest at $\alpha = 0$ and falls smoothly on both sides: for neuron 0, 93.7% at $\alpha = \pm 0.25$ against 95.3% (table 6).

5. **Neuron 15 has no threshold on a single input.** It is clipped in 25% of states, mostly when the maximum or the runner-up is 2 to 5 steps old, and in at most 1% of states when either is 7 or more steps old (table 4). Its ReLU stops a smaller mark: without it, the input that was 2 steps old gains about $1\,c$ three to four steps later, and the network then names that input in 64% of the answers that change (5.9% of answers change).

**Checks done.** All numbers are from my scripts of today, one seed each. Runner reran all five scripts with identical outputs, and tested point 3 with a sharper intervention of their own, which it passed (section 3). Nobody has derived the results independently. I wrote 14 predictions before running; 6 held, 7 failed and 1 held in part (section 6). What earlier reports already had is in section 7.

## 1. Neuron 0 compares $x_{t-2}$ with the old maximum

Claim tested: neuron 0's on/off state at step $t$ is a threshold on the input two steps back.

Setup. Take a state at step $t$. Let $M_{\text{old}}$ and $S_{\text{old}}$ be the maximum and runner-up of the inputs before step $t-2$, with $S_{\text{old}} > 0$, and let the two newest inputs $x_{t-1}$, $x_t$ be below $S_{\text{old}}$. Replace the input at step $t-2$ by

$$x = S_{\text{old}} + u\,(M_{\text{old}} - S_{\text{old}}),$$

so $0 < u < 1$ is a new runner-up and $u > 1$ a new maximum, and recompute steps $t-2$ to $t$. Let $u^*$ be the value of $u$ at which neuron 0's pre-activation at step $t$ crosses zero. Let $e$ be the age of the old maximum at step $t-2$.

**Table 1.** Median of $u^*$ (quartiles in brackets), and the same for neuron 4's threshold on $x_{t-2}$, which is exact from the weights. 21,886 to 127,676 states per row.

| $e$ | neuron 0, read at step $t$ | neuron 4, read at step $t-2$ |
|---|---|---|
| 1 | 0.97 (0.94–0.98) | 0.97 (0.94–0.98) |
| 2 | 0.99 (0.98–1.00) | 0.94 (0.88–0.96) |
| 3 | 0.99 (0.98–1.00) | 0.93 (0.88–0.94) |
| 4 | 1.00 (0.95–1.03) | 0.83 (0.74–0.85) |
| 5 | 0.95 (0.87–0.98) | 0.69 (0.54–0.73) |
| 6 | 0.83 (0.69–0.90) | 0.55 (0.34–0.63) |
| 7 | 0.29 (0.08–0.38) | 0.54 (0.29–0.63) |

- For $e$ = 1 to 5, neuron 0's threshold is within 5% of the old maximum. For $e$ = 2 to 6 it is nearer to it than neuron 4's threshold, which sags as the maximum ages.
- So an input between neuron 4's threshold and the old maximum makes neuron 4 fire, but leaves neuron 0 on.
- At $e = 7$ neuron 0's threshold is far below the old maximum, and neuron 0 is clipped after 98% of new runners-up with $0.4 \le u \le 0.9$. That costs no answers at step $t$: the new runner-up has the largest score in 99.9% of those states with the ReLU and 100.0% without. I have not looked at later steps.

What neuron 0 reads. Its pre-activation is $\tilde h_t[0] = \sum_m W[0,m]\,h_{t-1}[m] + 0.069\,x_t$. The two terms that push it below zero are $-0.913\,h_{t-1}[5]$ and $-1.424\,h_{t-1}[9]$: they average $-11.5$ and $-2.6$ in clipped states, against $-1.3$ and $-0.1$ in the others. Neuron 5 fires one step after any input above about 0.75 of the runner-up, and neuron 9 one step after neuron 4 fired.

## 2. What the clip does to the scores

Claim tested: the ReLU of neuron 0 lowers the new maximum's own score.

Same sweep as in section 1, for states with $0.3 \le (M_{\text{old}} - S_{\text{old}})/M_{\text{old}} \le 0.7$ and $e \le 5$. Let $d$ be the score of the swept input minus the score of the old maximum, at step $t$.

**Table 2.** Means over states, in units of $M_{\text{old}}$. "Names" is the share of states in which the swept input has the largest score. The right answer is the swept input for $0 < u < 1$ and the old maximum for $u > 1$.

| $u$ | neuron 0 clipped | clipped amount $c$ | $d$ with the ReLU | $d$ without | names, with the ReLU | names, without |
|---|---|---|---|---|---|---|
| −0.50 | 0.000 | 0 | −2.6 | −2.6 | 0.00 | 0.00 |
| 0.10 | 0.000 | 0 | +8.2 | +8.2 | 0.98 | 0.98 |
| 0.55 | 0.000 | 0 | +11.3 | +11.3 | 1.00 | 1.00 |
| 0.85 | 0.007 | 0.00 | +8.1 | +8.1 | 1.00 | 1.00 |
| 1.00 | 0.780 | 0.45 | +0.4 | +2.1 | 0.67 | 0.86 |
| 1.15 | 1.000 | 1.97 | −6.4 | +0.9 | 0.00 | 0.55 |
| 1.30 | 1.000 | 2.44 | −8.2 | +0.6 | 0.00 | 0.61 |
| 1.60 | 1.000 | 3.09 | −9.4 | +1.8 | 0.00 | 0.68 |
| 2.05 | 1.000 | 4.04 | −10.9 | +3.8 | 0.00 | 0.70 |
| 2.50 | 1.000 | 4.98 | −12.4 | +5.8 | 0.00 | 0.78 |

- Below the old maximum the ReLU does nothing, and the new runner-up's score is 8 to 11 above the old maximum's.
- Above it, with the ReLU, $d$ falls by 7.5 per unit of $x$ (measured between $u = 1.3$ and $u = 2.0$). Without the ReLU it rises by 8.8 per unit.
- The clipped amount grows by 4.4 per unit of $x$ there. The difference between the two columns of $d$ is about $3.6\,c$.
- The signs do not depend on the gap between old maximum and old runner-up, but the sizes do. For $(M_{\text{old}} - S_{\text{old}})/M_{\text{old}}$ in 0.1–0.3, 0.3–0.7 and 0.7–0.9 the slope of $d$ is −11.4, −7.5, −6.9 with the ReLU and +5.6, +8.8, +9.6 without. The clipped amount grows by 4.8, 4.4, 4.4 per unit.

In natural states (maximum 2 steps old, runner-up positive, no later input above the runner-up) the clipped amount averages 3.9 to 4.2 in the neuron's own units, and removing the ReLU at that step raises the maximum's score over the runner-up's by 14.3 score units.

## 3. The mark travels with the input

Claim tested: what neuron 0 would hold below zero is a mark on one input's score that stays on that input, and other neurons' ReLUs cut it later.

Intervention: at one step $t_0$ where the maximum is 2 steps old, let neuron 0 take its negative pre-activation. Every other neuron and step is untouched. Read the scores and the answer $j$ steps later.

**Table 3.** Change of the maximum's score per unit of $c$ (no later input above the runner-up), and share of answers at step 9 that change, with $j = 9 - t_0$. The last two columns repeat the test in a network where neuron 11, or neurons 11 and 10, have no ReLU at any step, compared with that network. 39,065 to 182,460 states per row.

| $j$ | score of the maximum, per $c$ | from the weights, all non-pulse neurons on | answers changed | with neuron 11 linear | with neurons 11 and 10 linear |
|---|---|---|---|---|---|
| 0 | +2.90 | +2.90 | 0.674 | 0.673 | 0.655 |
| 1 | +2.68 | +2.77 | 0.634 | 0.632 | 0.629 |
| 2 | +2.16 | +3.35 | 0.567 | 0.566 | 0.566 |
| 3 | +0.28 | +3.25 | 0.075 | 0.509 | 0.509 |
| 4 | +0.56 | +3.52 | 0.080 | 0.175 | 0.470 |
| 5 | +0.53 | | 0.086 | 0.157 | 0.365 |
| 6 | | | 0.086 | 0.112 | 0.312 |

- From the weights alone the mark does not decay: one unit taken from neuron 0 is +2.9 to +3.5 on the score of the same input for at least four steps.
- In the network it is gone at $j = 3$, when the maximum is 5 steps old. That is the age at which neuron 11 is at zero, and with neuron 11's ReLU removed the mark survives that step. One step later neuron 10 does the same.
- The changed answers at $j \le 2$ name the maximum in 87 to 93%.
- Runner's check (`runner_mark_cut.txt`): the cut is neuron 11's ReLU at that single step. With neuron 11 linear only at step $t_0 + 3$, the answers changed are 0.509, 0.174, 0.156 at $j$ = 3, 4, 5, the same as with neuron 11 linear at every step. Neuron 10 or neuron 15 linear at that step changes nothing (0.075). Neuron 5 linear at that step gives 0.145, so neuron 5's ReLU is a small second floor there.

The mechanistic report (section 8.1) lists neurons 0, 11 and 10 as "zeros that travel with $a_M$": at zero when the maximum is 2, 5 and 6 steps old. Table 3 says what they have in common: each is a floor under the same travelling mark on the maximum's score.

## 4. Neuron 15

Claim tested: neuron 15's on/off state is set by the ages of the maximum and runner-up.

**Table 4.** Share of states in which neuron 15 is clipped, by the age of the maximum $a_M$ (rows) and of the runner-up $a_S$ (columns), steps $t \ge 2$, runner-up positive.

| $a_M$ \ $a_S$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7–9 |
|---|---|---|---|---|---|---|---|---|
| 0 | | 0.17 | 0.31 | 0.49 | 0.48 | 0.27 | 0.01 | 0.00 |
| 1 | 0.09 | | 0.25 | 0.18 | 0.50 | 0.48 | 0.01 | 0.00 |
| 2 | 0.15 | 0.23 | | 0.72 | 0.63 | 0.72 | 0.38 | 0.00 |
| 3 | 0.46 | 0.25 | 0.95 | | 0.28 | 0.87 | 0.22 | 0.00–0.01 |
| 4 | 0.60 | 0.73 | 0.89 | 0.14 | | 0.04 | 0.04 | 0.00 |
| 5 | 0.14 | 0.35 | 0.63 | 0.53 | 0.00 | | 0.00 | 0.00 |
| 6–9 | 0.00 | 0.00 | 0.00–0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- The ages do not settle it: most cells are between 0.15 and 0.75. The share also depends on the ratio of runner-up to maximum, in opposite directions at different ages (at $a_M = 4$: 0.74 for a ratio below 0.2, 0.33 above 0.8; at $a_M = 2$: 0.02 and 0.56).
- It is clipped in at most 1% of states when the maximum or the runner-up is 7 or more steps old. Neuron 15's output weights are +2.6, +2.3, +1.0 on the inputs of age 7, 8, 9 and −0.7 to −1.1 on all younger ones.
- Its pre-activation reads several parts of the previous state. Shares of its variance: clock 0.42, level 0.30, the four tape modes 0.24, neuron 5 0.09. By single neuron the largest terms are $-1.09\,h_{t-1}[10]$ and $+1.28\,h_{t-1}[11]$.

What the clip does. Removing neuron 15's ReLU at one step where it is clipped changes 5.9% of the answers the network had right (0.9% if that step is the last one, 9% six steps later). Per unit of $c$, the score of the input that was 2 steps old at that step rises by 0.7, 1.0 and 1.2 two, three and four steps later; the inputs that were 3 or 4 steps old lose 0.2 to 0.4; the input that was 7 steps old loses 2.6 at once.

**Table 5.** Among the 57,381 changed answers: how old, at the step of the intervention, the newly named input was, and how old the true runner-up was.

| age at that step | 0 | 1 | 2 | 3 | 4 | 5 | 6–9 | arrived later |
|---|---|---|---|---|---|---|---|---|
| newly named input | 0.02 | 0.03 | 0.64 | 0.00 | 0.02 | 0.11 | 0.00 | 0.14 |
| true runner-up | 0.06 | 0.13 | 0.10 | 0.45 | 0.12 | 0.00 | 0.00 | 0.13 |

- The newly named input is the third largest in 57% and the maximum in 28%.
- The most common case (32%) is a runner-up that was 3 steps old losing to its neighbour that was 2 steps old.

Through which neuron. A negative neuron 15 reaches the other neurons one step later, through the weights $W[m, 15]$. The large ones are +0.81 (to neuron 3), +0.65 (neuron 13), +0.45 (neuron 12), +0.23 (itself), −0.19 (neuron 14), −0.12 (neuron 11). I cut the path to one neuron $m$ at a time: at the next step neuron $m$ sees neuron 15 as 0, all others see the negative value (`neuron15_route.txt`).

- No single path carries the effect. Cutting the path to neuron 3 raises the share of changed answers from 5.9% to 10.1%; to neuron 13, to 7.6%; to neuron 14, to 7.2%; to neuron 12, to 6.5%. Only the path to neuron 11 lowers it, to 5.2%. Cutting all paths gives 0, as it must.
- The mark on the input that was 2 steps old goes through neuron 13: with that path cut, the newly named input was 2 steps old in 2% of changed answers, against 64%.
- So what neuron 15 passes on is spread over neurons 3, 12, 13 and 14, and the parts partly cancel.

## 5. Zero is the best floor

Claim tested: the ReLU acts as a floor whose level matters, not only as an on/off switch.

Replace one neuron's ReLU at every step by $h = \tilde h$ for $\tilde h > 0$ and $h = \alpha\,\tilde h$ for $\tilde h < 0$. Then $\alpha = 0$ is the network, $\alpha = 1$ the identity, and $\alpha < 0$ lifts the neuron above zero where the network holds it at zero.

**Table 6.** Accuracy, 500,000 sequences.

| $\alpha$ | −1 | −0.5 | −0.25 | −0.1 | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| neuron 0 | 0.817 | 0.899 | 0.937 | 0.950 | 0.953 | 0.951 | 0.937 | 0.866 | 0.804 | 0.763 |
| neuron 15 | 0.870 | 0.934 | 0.950 | 0.953 | 0.953 | 0.952 | 0.948 | 0.936 | 0.914 | 0.881 |
| neuron 11 | 0.947 | 0.951 | 0.952 | 0.953 | 0.953 | 0.953 | 0.953 | 0.952 | 0.951 | 0.950 |
| neuron 10 | 0.944 | 0.950 | 0.952 | 0.953 | 0.953 | 0.953 | 0.953 | 0.951 | 0.949 | 0.945 |

- Accuracy changes smoothly with $\alpha$ and is highest at $\alpha = 0$ for all four neurons.
- For neuron 0 the two sides cost about the same near zero: 1.6 points at $\alpha = \pm 0.25$. So the mark on the new maximum's score must be neither larger nor smaller than what the floor at zero leaves.

## 6. Predictions written before running

Each script's docstring has them with the time written.

| prediction | outcome |
|---|---|
| Neuron 0 is clipped in more than 99% of states with the maximum 2 steps old and under 2% otherwise | held for the first part (99.9%); it is also clipped when the *previous* maximum arrived 2 steps ago and was just overtaken (99%) |
| The clock is more than half of neuron 15's pre-activation variance, the pulse neurons more than half of neuron 0's | failed: 0.42 and 0.40 |
| Neuron 15 follows the clock: clipped in more than 80% at $a_M$ = 3, 4 for a small runner-up, under 30% for a large one | failed: 0.31 and 0.43 at $a_M = 3$ |
| Without neuron 0's clip the maximum's score rises by about $3\,c$, for three steps | held (table 3) |
| Neuron 11's ReLU is what ends it at the third step | held: 7.5% against 51% |
| Neuron 10's ReLU is the next cut | held: 17.5% against 47% |
| Neuron 0's threshold on $x_{t-2}$ is within 0.1 of the old maximum for every $e \ge 2$ | held for $e$ = 2 to 5, failed for $e$ = 6, 7 |
| With the ReLU the swept input's score is flat above the old maximum | failed as stated: it falls, by 7.5 per unit |
| Without neuron 0's ReLU the new maximum is named in more than 60% for $1.3 \le u \le 2$ | held (61 to 70%) |
| Without neuron 15's clip the score that moves most belongs to a maximum or runner-up that was 3 to 5 steps old | failed: it is the input that was 2 steps old, whatever its rank |
| The newly named input was 2 steps old in more than 40% of changed answers | held: 64% |
| At $e = 6, 7$ neuron 0's low threshold costs answers | failed: none at step $t$ |
| Accuracy falls steadily as $\alpha$ goes from 0 to 1, and $\alpha = -0.25$ costs under 1 point | first part held; second part failed for neuron 0 (1.6 points) |
| Cutting the path from neuron 15 to neuron 3 removes more than half of the changed answers | failed: it nearly doubles them (5.9% to 10.1%) |

## 7. What was known, and open questions

Already in the mechanistic report and its notes (`mechanistic-report/report_v2.md` sections 7.4, 7.5, 8.1; `hide/notes/r1_A_census.md`):

- Neuron 0 is off at $t$ if and only if a new positive maximum arrived at $t-2$ and none at $t-1$ (right on 99.6% of steps), pushed down by neurons 5 and 9.
- Forcing neuron 0 on at that step gives 76% accuracy, and 66% of the changed answers are the maximum. "Neuron 5 raises the maximum's own score, and neuron 9 with neuron 0 lower it again."
- Neurons 0, 11, 10 are at zero at maximum ages 2, 5, 6.
- Neuron 15 has no simple on/off rule in the ages (a lookup table reaches 83%). The census left open which score its clip corrects.

New here: the threshold as a position between old runner-up and old maximum (table 1), the size and sign of the mark and the sweep (table 2), that neurons 11 and 10 cut the same mark (table 3), and tables 4 and 5 for neuron 15.

Open questions:

1. **Why does the input that was 2 steps old gain when neuron 15 goes negative?** The check I named here is done (end of section 4): no single path out of neuron 15 carries the effect, and the mark itself goes through neuron 13. What is still missing is a description of the whole pattern that a negative neuron 15 would write, in the way table 3 describes neuron 0's. Check: compare that pattern, from the weights, with the pattern a contender leaves through neuron 5. If they match, neuron 15's ReLU prevents a false record of a contender; if not, it is something else.
2. **Why is zero the right floor for neuron 0?** Table 6 says the mark must have one particular size. Guess: with the floor at zero the new maximum's score sits a fixed amount below the old maximum's, whatever the size of the new maximum. Check: in table 2's sweep, read $d$ two to four steps later, when the pulses have passed. The guess predicts a $d$ that no longer depends on $u$ above 1; if it still falls with $u$, the floor is not what fixes it.
3. **Later steps at $e$ = 6, 7.** Neuron 0 is clipped after a large new runner-up when the maximum is old. I only checked the answer at the same step.

## 8. Files

All in `relu-neurons-0-15/hide/`, each script with its output one folder up.

| script | output | what |
|---|---|---|
| `when_off.py` | `when_off.txt` | when each neuron is clipped; sources of the pre-activation; table 4 |
| `clip_effect.py` | `clip_effect.txt` | one-step removal of the ReLU: scores and answers; table 3 |
| `neuron0_sweep.py` | `neuron0_sweep.txt` | the sweep of $x_{t-2}$; tables 1 and 2 (`hide/neuron0_sweep_first_run.txt`: first version, whose table divided by a gap that can be tiny) |
| `neuron15_changed.py` | `neuron15_changed.txt` | table 5 |
| `leak.py` | `leak.txt` | table 6 |
| `neuron15_route.py` | `neuron15_route.txt` | the paths out of neuron 15 (end of section 4) |
| `runner_mark_cut.py` (Runner's) | `runner_mark_cut.txt` | Runner's single-step check of table 3 |
