# Supplement to `tape_v2.md`: the answer read from the tape piece alone

2026-11-24. This uses the definitions of `tape_v2.md`, section 1. None of it has been checked by an independent agent; the scripts are `hide/e41`–`e48_tape_piece_*.py` and their printed outputs are in `hide/outputs/`.

## 1. The question and the short answer

**Question.** Take quiet final states only. Read the answer from the tape piece of the scores alone, $\arg\max s^{\text{tape}}_9$ over all ten entries, in place of $\arg\max s_9$. How often is it right, what kind of mistakes does it make, and can they be predicted?

**Notation.** $M \ge S \ge T$ are the three largest of the ten inputs. "The runner-up is at $x_7$" means $S = x_7$. Entry $x_p$ is the score entry that belongs to input $x_p$. Entries are given in units of $M$. All numbers are for inputs drawn from $\mathcal N(0,1)$, on about 615,000 quiet final states, unless stated.

**Answer.**

1. The tape piece alone is right in 84.0% of quiet final states (full score 96.4%, rest piece alone 5.7%). The full network is right in 86% of the states that the tape piece gets wrong.
2. Half of the states with the runner-up at $x_7$ (two steps old) are wrong, and they are 39% of all errors. The cause is that a fresh mark in the tape piece has a second bump at entry $x_0$, which the transient mode cancels in the full score.
3. The other errors are mostly an older third that is close to the runner-up, an older maximum nearly tied with the runner-up, or a runner-up that is small against the maximum. The runner mode and the clock mode repair most of them.
4. The errors can be predicted from the top three inputs (positions, and values divided by $M$): a classifier reaches AUC 0.96. There is no short sharp rule.

## 2. Accuracy of each piece

The share of quiet final states in which the largest entry of a piece is the runner-up's. In a quiet state the runner-up is old, so the largest entry is taken twice: over all ten entries, and over the eight old entries.

| answer read from | all ten entries, $\mathcal N(0,1)$ | old entries only, $\mathcal N(0,1)$ | all ten entries, $\mathrm{Unif}(-1,1)$ |
|---|---|---|---|
| full score $s_9$ | 96.4% | 97.4% | 95.3% |
| tape piece $s^{\text{tape}}_9$ | 84.0% | 84.0% | 82.6% |
| rest piece $s_9 - s^{\text{tape}}_9$ | 5.7% | 15.1% | 7.1% |

The two columns agree for the tape piece because it never puts the entry of $x_8$ or $x_9$ on top in a quiet final state. So this 84.0% is the 84% of section 6.2 of `tape_v2.md` ("the runner-up's entry is the largest old entry").

## 3. Where the errors are

**By position of the runner-up.**

| runner-up at | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ |
|---|---|---|---|---|---|---|---|---|
| tape piece wrong | 10.5% | 11.1% | 8.5% | 8.0% | 6.0% | 16.4% | 17.8% | 49.6% |
| share of all errors | 8% | 9% | 7% | 6% | 5% | 13% | 14% | 39% |

With the runner-up at $x_7$ the error rate depends on where the maximum is: 79% and 75% with the maximum at $x_0$ and $x_1$, and 28–50% with the maximum at $x_2$ to $x_6$.

**What it names when wrong.** An input older than the runner-up in 87% of its errors (the full network's own errors on quiet final states: 41%). $x_0$ in 52%, $x_0$ or $x_1$ in 69%.

**Three kinds of error,** by which input the tape piece names:

| it names | share of states | share of errors | when |
|---|---|---|---|
| an input outside the top three | 6.3% | 39% | Runner-up at $x_7$ (22.5% of those states; 58% if the maximum is at $x_1$), or $S/M < 0.2$ (36% of those states with an older runner-up). The named input is $x_0$ in 65% of these errors and negative in 56%: its value plays no part. |
| the third | 6.2% | 39% | The third is older than the runner-up and close to it (table below). |
| the maximum | 3.5% | 22% | Maximum at $x_0$ and runner-up at $x_7$ (77–100% for $S/M > 0.5$), or maximum older than the runner-up and $S/M > 0.98$ (30–83%, depending on the distance between the two). With a younger maximum and $S/M > 0.98$: 1–7%. |

**The third, older or younger.** The share of states in which the third is named, by the lead of the runner-up and by whether the third is older or younger than the runner-up. Ranges are over the distance between the two positions; the pair "third at $x_0$, runner-up at $x_7$" is left out of the ranges and given in its own column.

| $(S - T)/M$ | tape piece, third older | tape piece, third at $x_0$ and runner-up at $x_7$ | tape piece, third younger | full network, third older | full network, third younger |
|---|---|---|---|---|---|
| below 0.02 | 46–66% | 98% | 0–14% | 20–50% | 17–55% |
| 0.02 to 0.05 | 27–54% | 97% | 0–6% | 2–16% | 3–27% |
| 0.05 to 0.1 | 9–46% | 98% | 0–4% | 0–2% | 0–7% |
| 0.1 to 0.2 | 1–22% | 95% | 0–3% | below 0.5% | 0–2% |
| 0.2 to 0.4 | 0–4% | 67% | 0–1% | 0% | below 0.5% |

So the tape piece leans towards the older of two close inputs, and the full network does not.

## 4. Entry $x_0$ and its counterweight

**The hypothesis** (Linda's, on seeing the failures): the tape is biased towards $x_0$; the network has no bias term, so some other mode acts as a counterweight, and the errors come from removing it.

**Measure.** The *lift of $x_0$* in a piece of the scores is its entry $x_0$ minus the mean of its entries $x_1..x_7$, counting only inputs outside the top three, averaged over states.

| piece | runner-up at $x_7$ | at $x_6$ | at $x_5$ | at $x_4$ or older |
|---|---|---|---|---|
| tape piece | $+11.7$ | $-4.8$ | $-12.2$ | $-9.8$ |
| transient mode | $-17.2$ | $-1.2$ | $+2.1$ | $+3.4$ |
| runner mode | $-3.9$ | $-3.8$ | $-3.9$ | $-4.3$ |
| clock mode | $-2.0$ | $-0.9$ | $0.0$ | $-1.1$ |
| echo mode | $-1.4$ | $-1.5$ | $-1.5$ | $-1.5$ |
| level mode | $0.1$ | $0.0$ | $0.1$ | $0.0$ |
| neurons 4, 5, 9 | $0.0$ | $0.0$ | $0.0$ | $0.0$ |
| full score | $-12.7$ | $-12.1$ | $-15.5$ | $-13.3$ |

**Verdict: right for a runner-up at $x_7$, and only there.**

- The tape piece lifts $x_0$ only while the runner-up is two steps old. For older runner-ups its entry $x_0$ lies below its other entries.
- The counterweight is the transient mode (eigenvalue 0.231). It is not a constant: the level mode, the nearest thing the network has to a bias, is flat across the entries.
- The transient mode reads out almost only into entry $x_0$. Its score piece is its coordinate times a fixed vector, $U[:, o]\, r_{\text{trans}}$, which over the entries $x_0..x_9$ is proportional to

$$(-1.00,\ -0.21,\ -0.02,\ 0.10,\ 0.23,\ 0.02,\ 0.12,\ 0.18,\ 0.42,\ 0.21) .$$

**Why: a fresh mark has two bumps.** A contender is written into the modes when it is two steps old, by the pulse of neuron 5 (equation (8) of `tape_v2.md`). The table gives what a unit pulse of neuron 5 puts into the scores, $U[:, o]\, P\, A^{j}\, W[o, 5]$, $j$ steps after it is written, where $A = W[o,o]$ is the resting map and $P$ projects on the modes named. The input that caused the pulse then has age $2 + j$. No gate changes are assumed.

| steps after the write | the input's own entry | tape piece there | tape piece at $x_0$ | transient + echo at $x_0$ | all modes at $x_0$ |
|---|---|---|---|---|---|
| 0 | $x_7$ | $+2.53$ | $+3.64$ | $-3.62$ | $-0.01$ |
| 1 | $x_6$ | $+3.35$ | $+0.97$ | $-0.84$ | $+0.19$ |
| 2 | $x_5$ | $+3.62$ | $-0.34$ | $-0.19$ | $-0.41$ |
| 3 | $x_4$ | $+3.81$ | $-1.55$ | $-0.04$ | $-1.44$ |

At the write the tape piece has a larger bump at $x_0$ than at the input's own entry. The transient mode receives the opposite amount at $x_0$ from the same pulse, and fades at the rate at which the tape's bump at $x_0$ moves away. This is the cancellation between the tape and the fast modes of section 3 of `tape_v2.md`, seen in the entries.

**Functional test.** With the runner-up at $x_7$ the tape piece is wrong in 49.6% of states. With the transient mode added it is wrong in 16.7%; with the transient mode added at entry $x_0$ only, in 27.4%.

**Limit of this account.** The pulse of neuron 5 is not all of a runner-up's mark, and real steps change gates. The table explains the sign and size of the lift; it was not tested as a prediction for single states.

## 5. Which part of the rest repairs which errors

The rest piece is a sum of six terms: the modes level, runner, clock, transient, echo, and neurons 4, 5, 9. The table gives the error rate when some of them are added to the tape piece.

| added to the tape piece | all | runner-up at $x_7$ | at $x_6$ | at $x_5$ | at $x_4$ or older |
|---|---|---|---|---|---|
| nothing | 16.0% | 49.6% | 17.8% | 16.4% | 8.8% |
| transient | 12.3% | 16.7% | 16.3% | 16.9% | 9.7% |
| runner | 12.6% | 38.2% | 7.5% | 6.6% | 9.7% |
| clock | 13.8% | 49.5% | 18.3% | 15.9% | 5.3% |
| neurons 4, 5, 9 | 16.2% | 49.7% | 18.3% | 17.0% | 8.9% |
| echo | 33.0% | 58.3% | 37.1% | 39.6% | 25.8% |
| level | 83.8% | 97.6% | 95.0% | 96.1% | 76.3% |
| runner + transient | 9.2% | 8.9% | 6.8% | 6.6% | 10.3% |
| runner + clock + transient | 5.2% | 7.2% | 4.9% | 4.7% | 4.9% |
| all six (the full score) | 3.7% | 4.9% | 4.3% | 4.3% | 3.1% |

- Each of three modes repairs its own group: the transient mode a runner-up at $x_7$, the runner mode a runner-up at $x_5$ or $x_6$, the clock mode an older one.
- The level and echo modes make things worse when added without the others. Their score pieces are large and mostly cancel against the runner mode's (for the newest entry $x_9$: level $+17.7$, runner $-48.6$, echo $-15.5$ on average with the runner-up at $x_7$ and the maximum at $x_3$, $x_4$ or $x_5$).
- Tape piece plus runner, clock and transient modes is wrong in 5.2%, against 3.7% for the full score.

## 6. Can the errors be predicted from the inputs

**A classifier.** Gradient boosting, fitted on 300,000 quiet final states and tested on the other 315,000, predicts "the tape piece is wrong" from a set of features. All values are divided by $M$. *Classed correctly* is the share of test states in which the prediction is right; always answering "right" gives 84.0%. *Precision* is the share of flagged states that are errors, and *recall* the share of errors that are flagged.

| the classifier sees | AUC | classed correctly | precision | recall |
|---|---|---|---|---|
| position of $S$ | 0.72 | 84.0% | — | 0% |
| positions of $M$ and $S$ | 0.79 | 86.0% | 68% | 23% |
| and $S/M$ | 0.87 | 89.0% | 77% | 45% |
| and the position and value of $T$ | 0.96 | 93.2% | 85% | 70% |
| and $x_8$, $x_9$ | 0.97 | 94.0% | 88% | 73% |
| and all ten inputs | 0.98 | 94.7% | 89% | 76% |

So the top three inputs fix most of it, as they fix most of the tape (section 3 of `tape_v2.md`).

**Five conditions written by hand,** chosen from the tables of section 3 and then checked on a fresh sample of 616,000 quiet final states:

| condition | share of states | tape piece wrong | share of errors |
|---|---|---|---|
| 1. $S$ at $x_7$, $M$ at $x_0$ or $x_1$ | 3.6% | 77% | 17% |
| 2. $S$ at $x_7$, $T$ at $x_0$, $x_1$ or $x_2$, $(S - T)/M < 0.16$ | 1.8% | 89% | 10% |
| 3. $T$ older than $S$, $(S - T)/M < 0.05$ | 6.1% | 58% | 22% |
| 4. $M$ older than $S$, $S/M > 0.98$ | 1.8% | 64% | 7% |
| 5. $S/M < 0.2$ | 2.8% | 48% | 8% |
| any of the five | 14.0% | 62% | 54% |
| none of them, $S$ at $x_7$ | 6.6% | 24% | 10% |
| none of them, $S$ older | 79.4% | 7% | 36% |

The rule "wrong if any of the five holds" classes 87.3% of states correctly. The conditions say where the errors concentrate, but they are not sharp. Decision trees on the top three reach 87% with 12 leaves and 91% with 200, against 93.2% for the classifier with the same information: the boundary depends smoothly on $S/M$ and $(S - T)/M$, differently for each arrangement of the three positions.

## 7. Twenty failures

Random quiet final states that the tape piece gets wrong. M, S, T mark the maximum, the runner-up and the third; "rank" is the rank among the ten inputs of the input that the tape piece names (1 is the maximum).

```
   x0      x1      x2      x3      x4      x5      x6      x7      x8      x9
  0.34   -1.28   -0.24   -1.71    1.11M  -0.04    0.06    0.58S  -0.60    0.55T | tape names x0 (rank 4), full network x7 ok
  1.76M   1.41S   0.02    0.50   -0.43   -1.64    0.62    1.31T   0.33    0.07  | tape names x0 (rank 1), full network x1 ok
  0.53M   0.07    0.22S  -0.24    0.20T  -0.54   -1.05   -0.54   -0.83   -1.23  | tape names x4 (rank 3), full network x2 ok
  0.20   -0.42    1.20T  -1.12    0.13   -1.01    2.49M   1.42S  -1.42    0.49  | tape names x2 (rank 3), full network x7 ok
  0.55T   0.01   -1.72   -1.34   -0.43   -1.10    1.11M   0.61S   0.22   -0.47  | tape names x0 (rank 3), full network x7 ok
 -1.77    0.65S  -1.57   -1.64    0.06    0.68M  -1.51    0.65T  -1.55   -0.22  | tape names x0 (rank 10), full network x7 WRONG
  0.88T  -0.30    0.18    1.35M  -0.23    0.64   -1.07    0.96S   0.35    0.44  | tape names x0 (rank 3), full network x7 ok
  0.06    0.45T  -0.01   -1.01    0.27    0.65M  -0.06    0.49S   0.03   -0.26  | tape names x0 (rank 5), full network x7 ok
 -2.54    1.44M  -0.47   -0.68   -0.50   -1.00   -0.14T   1.20S  -1.26   -0.18  | tape names x0 (rank 10), full network x7 ok
  2.46M   0.63T   0.18   -0.02   -0.84   -0.02   -0.39    1.34S  -0.73    0.51  | tape names x0 (rank 1), full network x7 ok
 -0.35   -0.44   -1.26   -0.72    1.04M  -0.21    0.10T   0.25S  -0.64    0.00  | tape names x0 (rank 6), full network x7 ok
 -0.84   -0.19   -0.48    1.83M   0.70T   0.66   -0.71    1.80S  -0.09    0.29  | tape names x3 (rank 1), full network x7 ok
 -0.05   -0.65   -0.28    1.32T  -0.23    1.82M   1.35S   0.36   -1.26   -0.18  | tape names x3 (rank 3), full network x6 ok
 -0.72    0.97T   1.00S   2.48M   0.41    0.18   -1.19    0.10   -0.59    0.27  | tape names x1 (rank 3), full network x2 ok
 -0.64    1.64    1.58    0.01    1.74T   0.90    1.84S   2.16M   0.91   -0.04  | tape names x4 (rank 3), full network x6 ok
 -0.16   -0.13    0.27T  -0.80    0.90M  -0.83   -0.32    0.38S  -0.21   -0.89  | tape names x0 (rank 5), full network x7 ok
  0.58M  -1.21   -0.95   -1.13    0.54T  -0.43    0.32    0.58S  -1.11    0.54  | tape names x0 (rank 1), full network x9 WRONG
  0.77    0.98S   1.96M  -1.81   -0.54   -1.84   -0.97    0.77T   0.73   -1.08  | tape names x0 (rank 4), full network x1 ok
 -0.69    0.29T  -0.91   -1.32    1.52M   0.16    0.06    0.59S  -0.28    0.26  | tape names x0 (rank 8), full network x7 ok
  2.67M   0.00    0.33   -1.52   -0.09    0.42   -0.22    1.67S   1.40T   0.07  | tape names x0 (rank 1), full network x7 ok
```

## 8. Files

All in `hide/`; each script prints to `hide/outputs/<script name>.txt`.

| script | what it computes |
|---|---|
| `e41_tape_piece_accuracy.py` | section 2 |
| `e42_tape_piece_errors.py` | error rates by position, lead and $S/M$; with the argument `list`, the failures of section 7. The scripts e43–e46 and e48 import its sample. |
| `e43_tape_piece_error_sources.py` | section 5 |
| `e44_tape_piece_error_predict.py` | the classifier of section 6 |
| `e45_tape_piece_error_types.py` | the three kinds of error, section 3 |
| `e46_tape_piece_error_rule.py` | decision trees; the pulse table of section 4 |
| `e47_tape_piece_error_verify.py` | the five conditions on a fresh sample |
| `e48_tape_piece_x0_bias.py` | the lift of $x_0$ and the readout vector, section 4 |
