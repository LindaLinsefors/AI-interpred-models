# The second-argmax network: its parts and how they work together

Written by Juniper, 12 December 2026, for Linda. This report puts the results of the earlier reports on the 432-parameter network into one picture. It describes the state in mode–pulse coordinates and says, for each part, what it holds, what changes it and what reads it. Sections 5.2 to 5.4 contain one new measurement, made for this report. Section 10 lists where every other result comes from and how it was checked.

## Summary

The network reads ten numbers $x_0, \dots, x_9$, one per step, and must name the position of the second largest. $M_t$ and $S_t$ are the largest and the second largest of $x_0, \dots, x_t$ (the *maximum* and the *runner-up*), and $S^+ = \max(S, 0)$. An input that arrived $a$ steps ago has *age* $a$; $a_M$ and $a_S$ are the ages of the maximum and the runner-up.

1. **The state holds a running answer.** Read with the output weights at any step, it gives one score per earlier input, and the largest score is on the runner-up so far in 96–99% of the states with $S_t > 0$. So it must keep four things: the values $M_t$ and $S_t$, when the maximum arrived, and where the runner-up is.

2. **Each of the four has its own part of the state.** The parts are nine modes of the 13 non-pulse neurons and the three pulse neurons 4, 5, 9 (section 1). In units of $w_4 = 10.157$:

$$\begin{aligned} \text{level:}\quad & \zeta_{\text{level}} \approx 0.94\,\max(M_{t-1}, 0) \\ \text{runner:}\quad & \zeta_{\text{runner}} \approx 0.9735^{\min(a_M, a_S)}\,\big(2.1\,M_t + 6.9\,[\,p\,S_t + (1-p)\,S_{\text{prev}}^+\,]\big) \\ \text{clock:}\quad & \zeta_{\text{clock}} \approx \alpha\,e^{i\varphi(a_M)}\,(M_t - S_t^+) + \beta\,S_t^+ \\ \text{tape (four modes):}\quad & \text{the scores of the inputs of age} \ge 2, \text{ largest at } a_S \end{aligned} \tag{1}$$

   $S_{\text{prev}}$ is the runner-up just before the newer of $M_t$, $S_t$ arrived. $p$ falls from about 1 to about 0 as $|a_M - a_S|$ grows. $\varphi(a_M)$ grows by about 43° per step, $\alpha$ is 0.8–1.0 and $|\beta| \le 0.38$. The runner line holds when $M_t$ and $S_t$ are both at least two steps old.

3. **An input's score moves through three parts as the input ages** (new, section 5.2): the echo mode, which holds only the current input, at age 0; neuron 5 at age 1; the tape from age 2. The lead of a new runner-up over the old one is 33.7 at age 0 (echo $+37.0$, runner $-6.9$), 21.4 at age 1 (neuron 5: 18.5) and 21.5 at age 2 (tape: 18.5), in score units per unit of $M_{t-1}$.

4. **When the maximum is overtaken, the comparators turn "when the maximum arrived" into "where the runner-up is"** (new, sections 5.3 and 5.4). Neurons 1, 6, 7, 8 (the *comparators*) each compare the input with a threshold, and a new maximum switches all four off. At that step the old maximum's lead over the old runner-up rises by 26.2, of which 25.7 is in the tape. What is added to the tape contains the four thresholds and not the new input, and the thresholds turn with the clock. With the tape put back to what it would be without the new maximum, the network names the old runner-up in 65% and the old maximum in 3%. All of this is measured for an old maximum that is at least two steps old.

5. **The split is not clean** (section 7). The runner mode holds part of $S_{\text{prev}}$, yet the value a new input is compared with is $S_t$. The level line has $R^2 = 0.993$, yet substituting it for one step costs 3 points of accuracy. The parts' contributions to a score cancel: for the newest input, level, runner and echo give $-23$, $+49$ and $+24$ times $M_t$.

**Checks done.** What is taken from the mechanistic report and from `tape_v2.md` was reproduced by independent verifiers when those were written. The runner line rests on exact conditional resampling, and its tables were reproduced by two reviewers. For this report I compared each quoted number with its source and did not recompute it. Points 3 and 4 are from my own two scripts, one seed each; Runner reran them and compared the tables with the outputs, and nobody has re-derived them independently.

## 1. The network and the coordinates

$$h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1}),\qquad h_{-1} = 0,\qquad \text{answer} = \arg\max\,(U h_9). \tag{2}$$

$h_t$ is the state after step $t$: 16 numbers, one per neuron. $w$ is the vector of input weights, $W$ the $16 \times 16$ recurrent weights, $U$ the $10 \times 16$ output weights. There are no biases. Inputs are independent $\mathcal N(0,1)$ numbers.

**Neurons.** $h_t[n]$ is the activation of neuron $n$ and $w_n$ its input weight.

- The *pulse neurons* 4, 5, 9 are zero at most steps and fire after particular inputs. $w_4 = 10.157$.
- The *comparators* 1, 6, 7, 8 have large negative input weights ($-10.6$ to $-13.2$).
- The other nine neurons have small input weights. Together with the comparators they are the 13 *non-pulse neurons*.

**Ages.** At step $t$ the input $x_{t-a}$ has age $a$. Ages are counted back from the current step. The state knows ages and not step numbers: $h_t(x_0, \dots, x_t) = h_9(0, \dots, 0, x_0, \dots, x_t)$ exactly.

**Scores.** Because of this, the output weights mean the same at every step. The *score* of the input of age $a$ at step $t$ is

$$s_t(a) = \sum_n U[9-a,\,n]\;h_t[n]. \tag{3}$$

At $t = 9$ the ten scores are the network's outputs.

**Modes.** The *resting map* is $W$ restricted to the 13 non-pulse neurons. It is the exact one-step map of those neurons on a step where all 13 are on and the pulse neurons are silent. It has nine eigenmodes; four of them are complex pairs, so there are 13 real coordinates. The coordinate of mode $k$ is $\zeta_k = \ell_k \cdot h_t[\text{non-pulse}]$, where $\ell_k$ is the left eigenvector of the mode. It is defined in every state. The $\ell_k$ are scaled so that a pulse of neuron 4 adds its own size to every coordinate one step later. I quote coordinates in units of $w_4$, which is the coordinate that one unit of input above neuron 4's threshold produces.

| mode | eigenvalue | named in equation 1 as |
|---|---|---|
| level | 1.0099 | level |
| runner | 0.9735 | runner |
| clock | $0.951\,e^{\pm i\,42.75°}$ | clock |
| second harmonic | $0.937\,e^{\pm i\,83.28°}$ | tape |
| alternating | $-0.928$ | tape |
| third harmonic | $0.837\,e^{\pm i\,124.78°}$ | tape |
| short clock | $0.735\,e^{\pm i\,42.99°}$ | tape |
| transient | 0.231 | |
| echo | 0.001 | |

*Table 1. The nine modes of the resting map.*

**Mode–pulse coordinates** are the 13 mode coordinates plus $h_t[4]$, $h_t[5]$, $h_t[9]$: an invertible linear re-coding of the state. A *part* of the state is one mode or the three pulse neurons.

**The tape.** `tape_v2.md` uses *tape* for the four modes marked in table 1, and so do I. In your message of 12 December the tape was all six modes other than level, runner and clock. I keep transient and echo apart because they hold something different: the newest two inputs (section 5.2).

**Pieces of the scores.** The state is the sum of its parts, $h_t = \sum_{\text{parts}} h_t^{(\text{part})}$, and the scores are linear in the state. So each score is a sum of one *piece* per part:

$$s_t(a) = \sum_{\text{parts}} U[9-a]\cdot h_t^{(\text{part})}. \tag{4}$$

This split is exact. The pieces can be large and cancel (section 7).

## 2. What the network has to do

The network cannot look back at earlier inputs. An algorithm that solves the task online keeps four things and changes them on two kinds of input.

| input $x_t$ | share of steps 1–9 | what has to change |
|---|---|---|
| below $S_{t-1}$ | 57% | nothing |
| between $S_{t-1}$ and $M_{t-1}$: a *new runner-up* | 21% | the runner-up's value becomes $x_t$; its position becomes "age 0" |
| above $M_{t-1}$: a *new maximum* | 21% | the old maximum becomes the runner-up: its value and its position must move to where the runner-up's are kept; the maximum's value becomes $x_t$ and its age 0 |

*Table 2. The inputs an online algorithm has to tell apart. A new maximum and a new runner-up each have probability $1/(t+1)$ at step $t$, which averages to 21% over steps 1 to 9.*

The hard case is the new maximum. The state must know which input the maximum is, the scores must not show it while the maximum stands, and at the moment it is overtaken it must appear in the scores at once. Sections 3 and 4 say where the four quantities are kept and how an input is compared with them. Section 5 says what the two events change.

## 3. Where each quantity is kept

Table 3 is the overview. A row is one part of the state. The evidence column names a test that goes beyond a fit, where there is one.

| part | what it holds | what reads it | evidence |
|---|---|---|---|
| level | the maximum before the current step, equation 5 | the thresholds of neuron 4, of the comparators (the constant in equation 10) and of neuron 5 (equation 11) | $R^2 = 0.993$; but see section 7, point 2 |
| runner | the runner-up's value, mixed with the previous runner-up, plus about 2 times the maximum, equation 6 | neuron 5's threshold (equation 11); the comparison of the next input with the runner-up (section 7, point 1) | 0.87% of the variance left, where the best possible is 0.51% (exact conditional resampling) |
| clock | phase: the age of the maximum; size: about $M_t - S_t^+$, equation 7 | the comparator thresholds (the cosine in equation 10) and, through them, the tape when the maximum is overtaken (section 5.4) | $R^2$ median 0.967 over the 81 pairs $(a_M, a_S)$; a classifier on the clock alone finds $a_M$ in 0.81 of states (always guessing the commonest age: 0.25) |
| tape | the scores of the inputs of age $\ge 2$; their largest entry is the network's choice of runner-up among those inputs | the output weights | tape piece alone: the runner-up's entry is on top in 84% of quiet final states (whole state: 97.4%); a tape transplanted from another state makes the network name that state's runner-up in 85–94%, its own in under 1% |
| neuron 5 | how far the previous input was above a threshold at about $0.75\,S_{t-1}$ (section 4): the score of the input of age 1 | the output weights; one step later the tape and the runner coordinate | setting $U[8, 5]$ to zero: accuracy for a runner-up at $x_8$ falls from 0.944 to 0.017 |
| echo | the current input: its coordinate changes by $-15.3$ per unit of $x_t$ and is gone one step later | the output weights: the score of the current input | section 5.2 |
| neuron 4 | how far the current input is above a threshold a little below $M_{t-1}$ (section 4) | one step later, every mode: its pulse adds its size to every coordinate | fires on 99.9% of positive new maxima |
| neuron 9, transient | neuron 9 fires one step after a new maximum; the transient mode is large for one step after an event | the output weights (table 10); neuron 9's pulse also turns the clock back (section 5.5) | section 5.3 |

*Table 3. What each part holds. A quiet final state is a state at $t = 9$ whose maximum and runner-up are both at least two steps old, with $S_9 > 0$ (61% of final states).*

**Level.**

$$\zeta_{\text{level}}(t) \approx 0.936\,\max(M_{t-1}, 0). \tag{5}$$

It lags by one step: at a new maximum it still reads the old one. Neuron 4's pulse raises it one step later.

**Runner.** For states in which $M_t$ and $S_t$ are both at least two steps old and positive,

$$\zeta_{\text{runner}}(t) \approx 0.9735^{\min(a_M, a_S)}\,\Big(2.1\,M_t + 6.9\,\big[\,p\,S_t + (1 - p)\,S_{\text{prev}}^+\,\big]\Big). \tag{6}$$

- $S_{\text{prev}}$ is the runner-up just before the newer of $M_t$, $S_t$ arrived.
- $\min(a_M, a_S)$ is the number of steps since that arrival; 0.9735 is the mode's eigenvalue.
- $p$ depends on $|a_M - a_S|$, the age the older of the two had when the newer arrived, and on which of the two is newer:

| $\lvert a_M - a_S\rvert$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $p$ if $S_t$ is the newer (a new runner-up arrived) | 0.98 | 0.96 | 0.93 | 0.81 | 0.52 | 0.31 | 0.20 |
| $p$ if $M_t$ is the newer (the maximum was overtaken) | 0.96 | 0.97 | 0.96 | 0.77 | 0.39 | 0.04 | −0.07 |

*Table 4. The share $p$ of the current runner-up in equation 6. From `mode-runner/formula_main_case.md`.*

So the runner coordinate holds $S_t$ when the newer of the two arrived within about three steps of the older, and mostly the previous runner-up when it arrived six or seven steps after it.

**Clock.**

$$\zeta_{\text{clock}}(t) \approx \alpha(a_M)\,e^{i\varphi(a_M)}\,(M_t - S_t^+) + \beta\,S_t^+. \tag{7}$$

- $\varphi(a_M)$ = 0°, 36°, 79°, 123°, 166°, 209°, 251°, 294°, 338° for $a_M = 1..9$.
- $\alpha(a_M)$ falls from 1.01 to 0.80 over the same ages.
- $\beta$ is a complex number with $|\beta| \le 0.38$.

The clock is started by neuron 4's pulse and then turns with its eigenvalue.

**Tape.** I have no formula like equations 5 to 7 for the tape, and neither has `tape_v2.md`. What is known:

- Read through the output weights, the tape's piece of the scores has its largest entry, among the inputs of age $\ge 2$, on the runner-up in 84% of quiet final states.
- One free step moves every entry to the next age: multiplying the four coordinates by their eigenvalues moves the answer by one position in 90% of quiet final states.
- The four frequencies are 43°, 83°, 125° and 180° per step. They are close to the first four harmonics of a period of 8.4 steps. My reading: seven numbers of this kind can hold one score for each of about eight ages.
- The tape is fixed by a handful of inputs: the maximum, the runner-up and the other inputs that came close to the runner-up of their time explain 98.7% of its variance.

## 4. How an input is compared with what is stored

The network makes its comparisons with thresholds. Each threshold is a linear function of the previous state, so it is a readout of the parts of section 3.

**Neuron 4 compares the input with the maximum.**

$$h_t[4] = w_4\,[x_t - \theta_4]_+,\qquad [y]_+ = \max(y, 0). \tag{8}$$

$\theta_4$ is at 0.98 of the way from $S_{t-1}$ to $M_{t-1}$ when the maximum is one step old, and sinks to 0.63 when it is seven steps old (mechanistic report, table of section 4.1).

**The four comparators compare the input with four thresholds between runner-up and maximum.** For $n$ = 1, 6, 7, 8,

$$h_t[n] = \lvert w_n\rvert\,[\theta_n - x_t]_+,\qquad \theta_n \approx \rho_n\,M_{t-1} + (1 - \rho_n)\,S_{t-1}^+ . \tag{9}$$

The first half is exact, with $\theta_n = (W h_{t-1})_n / \lvert w_n\rvert$; the second is a fit with $R^2$ = 0.95–1.00. (`formula_main_case.md` writes $M_{\text{old}}$ and $S_{\text{prev}}^+$ for the $M_{t-1}$ and $S_{t-1}^+$ of this equation.) A comparator is *off* (exactly zero) when $x_t > \theta_n$. The position $\rho_n$ depends on the age of $M_{t-1}$ when $x_t$ arrives. Call that age $e$. For $e \ge 2$,

$$\rho_n(e) \approx c_n + A_n \cdot 0.951^{\,e-2}\cos\!\big(42.75°\,(e - e_n)\big). \tag{10}$$

Here 0.951 and 42.75° are the modulus and the angle of the clock mode's eigenvalue.

| comparator $n$ | 1 | 6 | 7 | 8 |
|---|---|---|---|---|
| constant $c_n$ | 0.69 | 0.79 | 0.82 | 0.73 |
| amplitude $A_n$ | 0.72 | 0.40 | 0.23 | 0.73 |
| age of the peak, $e_n$ | 5.6 | 3.9 | 2.1 | 7.5 |

*Table 5. The numbers of equation 10. The constant comes mostly from the level mode (0.59–0.76) and the runner mode. The cosine is the clock: $A_n$ and $e_n$ follow from the weights, because neuron 4's pulse at the maximum's arrival sets the clock coordinate. From `mode-runner/formula_main_case.md`, section 4.2, computed by Runner and by me independently.*

So the four thresholds take turns being near the runner-up and near or above the maximum, at the clock's frequency. At $e = 1$ the pulse neurons set them instead: $\rho$ = 0.84, −0.04, 1.02, −0.03.

**Neuron 5 compares the previous input with the runner-up, one step late.** It fires at step $t + 1$ by 18.0 per unit of $x_t$ above a threshold $\theta_5 \approx 0.75\,S_{t-1}$ (0.70 to 0.86), and

$$\theta_5 = 0.0127\,\zeta_{\text{runner}} - 0.0287\,\zeta_{\text{level}} + \text{small terms from the other modes and the pulse neurons} \tag{11}$$

with the coordinates here in their raw units, not divided by $w_4$. This is where the runner coordinate is read: together with the level it sets neuron 5's threshold (mechanistic report, section 7.2, where this threshold is written $\Theta_5$).

**The comparison with the runner-up itself is made in the scores.** No threshold sits at $S_{t-1}$. For an input below the runner-up,

$$s_t(0) - s_t(a_S) \approx 61.6\,(x_t - S_{t-1}). \tag{12}$$

Scores are in the units of the network's outputs (logits); I call them score units.

The value of $x_t$ above which the network names $x_t$ is $S_{t-1}$ to within a few percent. Fitted as $a\,M_{t-1} + b\,S_{t-1} + c\,S_{\text{prev}}^+$ in twelve groups of states, it has $a$ between $-0.05$ and $+0.01$, $b$ between 0.94 and 1.08, and $c$ between $-0.05$ and $+0.05$ (my measurement of 11 December, on states with maximum and runner-up at least two steps old; the groups are the two kinds of last event and $|a_M - a_S|$ = 1 to 6).

## 5. What each input changes

### 5.1 The measurement

Sections 5.2 to 5.4 are new. They use the split of the scores into pieces (equation 4) on two kinds of event. The scripts are `network-overview/hide/handover.py` and `handover_law.py`.

- Take a sequence in which, just before step $t$, the maximum $M_{t-1}$ and the runner-up $S_{t-1}$ are both at least two steps old and $S_{t-1} > 0$. $t$ is 3 to 7.
- *Event run:* the real input $x_t$, then two inputs equal to 0.
- *Baseline run:* the same with $x_t = 0$ as well.
- A *margin* is the difference of two scores. For each margin I give the event run minus the baseline run, split by part, in score units per unit of $M_{t-1}$, as a mean over the events. This is what the input $x_t$ changed.
- The input 0 is below every threshold when $S_{t-1} > 0$, but zero is also the network's reference value. As a check I repeated everything with the baseline input and the two later inputs drawn uniformly between 0 and $S_{t-1}$. Table 8 changes by under 2%. In table 6 the tape's 18.5 becomes 17.4 and neuron 5's 18.5 becomes 17.3; the echo's 37.0 becomes 26.1, as it must, because the baseline input is then half the old runner-up on average and the echo is linear in the input. The swaps of tables 7 and 9 change by at most 0.06, except the runner row of table 9 at step $t+2$, where 0.84 becomes 0.69.

### 5.2 A new runner-up: its score moves from the echo to neuron 5 to the tape

Events: $S_{t-1} < x_t < M_{t-1}$ and neuron 4 silent (104,164 events). The margin is the new input's score minus the old runner-up's. Table 6 tests the claim that one part carries it at each age.

| part | step $t$ (age 0) | step $t+1$ (age 1) | step $t+2$ (age 2) |
|---|---|---|---|
| all parts | 33.7 | 21.4 | 21.5 |
| echo | **37.0** | 0.0 | 0.0 |
| pulse neurons (here: neuron 5) | 0.0 | **18.5** | 0.0 |
| tape (four modes) | 3.2 | 2.5 | **18.5** |
| transient | 1.0 | 0.9 | 2.9 |
| runner | −6.9 | −0.3 | 0.6 |
| clock | −0.5 | −0.3 | −0.4 |
| level | −0.1 | 0.0 | 0.0 |

*Table 6. What a new runner-up changes in the margin of its own score over the old runner-up's. Rows are parts of the state; the first row is their sum. Within the tape at age 2: third harmonic 8.4, short clock 7.0, second harmonic 2.4, alternating 0.7.*

- At age 0 the input is in the echo mode, whose eigenvalue is 0.001, so it is gone one step later.
- At age 1 neuron 5 has fired and is read directly.
- Neuron 5's pulse then enters the tape modes, where the score stays and moves one age per step.

A swap confirms that these parts carry the answer and the others do not. Put one part of the baseline state into the event state and read the answer at once.

| part taken from the baseline | names the new input, at step $t$ | names the old runner-up, at step $t$ | names the new input, at step $t+2$ | names the old runner-up, at step $t+2$ |
|---|---|---|---|---|
| none | 1.00 | 0.00 | 0.98 | 0.02 |
| tape (four modes) | 0.97 | 0.03 | 0.02 | 0.64 |
| tape, transient and echo | 0.02 | 0.93 | 0.05 | 0.90 |
| clock | 1.00 | 0.00 | 0.98 | 0.02 |
| runner | 1.00 | 0.00 | 0.97 | 0.02 |
| level | 1.00 | 0.00 | 0.98 | 0.02 |
| pulse neurons | 1.00 | 0.00 | 0.98 | 0.02 |

*Table 7. Share of events in which the network names the new input or the old runner-up after one part of the state is replaced by the baseline's. The first row is the benchmark.*

At step $t + 2$ the four tape modes alone undo the event in 64% and the six modes in 90%. At step $t$ the tape does nothing and the echo decides. Level, runner and clock can be exchanged without any effect on the current answer, although the runner coordinate has changed. The runner coordinate matters for the next input: it sets neuron 5's threshold, and changing it moves the value the next input is compared with (section 7, point 1).

### 5.3 A new maximum: the old maximum appears on the tape at once

Events: $x_t > M_{t-1}$ (116,562 events). After the step the old maximum $M_{t-1}$ is the runner-up, so its score has to pass the old runner-up's. The margin is the old maximum's score minus the old runner-up's. In the baseline run it is $-6.4$ at step $t$ (the old runner-up leads).

| part | step $t$ | step $t+1$ | step $t+2$ |
|---|---|---|---|
| all parts | 26.2 | 29.6 | 30.9 |
| tape (four modes) | **25.7** | **30.3** | **33.8** |
| of which short clock | 17.4 | 21.7 | 26.7 |
| of which second harmonic | 5.5 | 5.6 | 4.3 |
| of which third harmonic | 2.6 | 2.6 | 2.0 |
| of which alternating | 0.2 | 0.4 | 0.7 |
| transient | 0.8 | 0.2 | −0.9 |
| runner | 0.3 | 0.2 | 0.2 |
| clock | −0.6 | −1.4 | −2.2 |
| level, echo, pulse neurons | 0.0 | 0.2 | 0.0 |

*Table 8. What a new maximum changes in the margin of the old maximum's score over the old runner-up's. Rows are parts of the state; the first row is their sum.*

The whole change is on the tape, at the step of the new maximum, and two thirds of it is in the short clock. The clock's own piece hardly changes.

The same swap as in section 5.2:

| part taken from the baseline | names the old maximum, at step $t$ | names the old runner-up, at step $t$ | names the old maximum, at step $t+2$ | names the old runner-up, at step $t+2$ |
|---|---|---|---|---|
| none | 0.97 | 0.02 | 0.98 | 0.01 |
| tape (four modes) | 0.03 | 0.65 | 0.12 | 0.66 |
| tape, transient and echo | 0.02 | 0.95 | 0.10 | 0.67 |
| clock | 0.96 | 0.02 | 0.93 | 0.05 |
| runner | 0.76 | 0.02 | 0.84 | 0.01 |
| level | 0.97 | 0.02 | 0.98 | 0.01 |
| pulse neurons | 0.39 | 0.01 | 0.98 | 0.01 |

*Table 9. Share of events in which the network names the old maximum (correct) or the old runner-up after one part of the state is replaced by the baseline's. The first row is the benchmark.*

- With the baseline's tape the network names the old runner-up, as if nothing had happened. In the reverse swap, the baseline state with the event's tape names the old maximum in 96%.
- With the baseline's runner mode or pulse neurons the network names the *new maximum* in 22% and 61% at step $t$. Those parts keep the new maximum's own score down (below). They do not choose between the two older inputs.

**The new maximum's own score** is kept below the old maximum's by a different part at each age, as in section 5.2. The margin is the old maximum's score minus the new maximum's, in the event run:

| | step $t$ (age 0) | step $t+1$ (age 1) | step $t+2$ (age 2) |
|---|---|---|---|
| all parts | 64.6 | 39.0 | 15.8 |
| largest pieces | neuron 4: 64.8; runner 59.8; echo −59.5; tape 22.4; level −21.7 | transient 79.1; neurons 5 and 9: −73.7; tape 38.1 | tape 20.3 (short clock 25.9, third harmonic −8.4) |

*Table 10. The margin of the old maximum over the new maximum, with its largest pieces. At age 1 the transient mode and the pulse neurons nearly cancel.*

### 5.4 Why the tape's score rises at the old maximum: the comparators' thresholds

This section uses the same kind of event at steps $t$ = 3 to 9 (175,869 events). The input exceeds all four comparator thresholds in 89% of them, and the four comparators are then zero. The update of a mode coordinate is exact (mechanistic report, section 7). A comparator that is switched off adds

$$\Delta\zeta_k = \ell_k[n]\,\lvert w_n\rvert\,(x_t - \theta_n) \tag{13}$$

to the coordinate of mode $k$. Three facts follow from the weights and the event data.

**1. All of the change at step $t$ comes through this term.** Of the 26.2 in table 8, the switched-off comparators make 25.6, other neurons that the step sets to zero 0.6, the input's direct term 0.0, and neuron 4 read directly 0.1.

**2. What the comparators add does not contain the new input.** The four coefficients $\ell_k[n]\,|w_n|$ of a mode sum to nearly zero:

| mode | level | runner | clock | second harmonic | alternating | third harmonic | short clock | transient | echo |
|---|---|---|---|---|---|---|---|---|---|
| size of the sum over the four comparators | 0.00 | 0.08 | 0.02 | 0.03 | 0.11 | 0.04 | 0.03 | 0.05 | 15.3 |
| sizes of the four coefficients | 0.03–0.07 | 0.20–5.38 | 0.67–1.38 | 0.99–1.36 | 0.26–0.95 | 0.42–1.01 | 1.01–2.73 | 0.04–1.15 | 0.39–16.2 |

*Table 11. The coefficients of equation 13, in units of $w_4$. For every mode except the echo the four nearly cancel, so $x_t$ drops out of the sum.*

With all four comparators off, the change of the coordinate of mode $k$ is therefore

$$\Delta\zeta_k \approx -\sum_n \ell_k[n]\,\lvert w_n\rvert\;\theta_n \approx -\big(M_{t-1} - S_{t-1}^+\big)\sum_n \ell_k[n]\,\lvert w_n\rvert\;\rho_n(e), \tag{14}$$

using equation 9 for the thresholds. It is the old gap $M_{t-1} - S_{t-1}^+$ times a number that depends on the age $e$ of the old maximum. Measured: fit the change of a tape mode's coordinate as $a\,M_{t-1} + b\,S_{t-1}^+ + c\,x_t$ for each age $e$. For the short clock $|a|$ is 0.88–1.95, $|a + b|$ is 0.02–0.24 and $|c|$ at most 0.05. For the second harmonic they are 0.44–1.32, 0.02–0.18 and at most 0.08.

**3. Read as scores, this change is largest on the old maximum.** I call the raised score at one entry a *bump*. Table 12 tests it four ways. The first row is what the switched-off comparators really added in each event (equation 13 with the real thresholds). The other three use equation 14 with different positions $\rho_n(e)$:

- fitted to the thresholds, one set per age;
- from the weights, with no number fitted to these events: the clock's share (the cosine of equation 10) plus the level mode's share. The level mode's share is 0.63, 0.75, 0.78, 0.75 for comparators 1, 6, 7, 8 per unit of level coordinate, and the level coordinate is $1.00\,M_{t-1}$ one step after the maximum arrived and $0.92\,M_{t-1}$ times 1.0099 per step afterwards (section 5.5);
- the clock's share alone.

| age $e$ of the old maximum | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| what the comparators added | 0.84 | 0.83 | 0.78 | 0.88 | 0.81 | 0.87 | 0.72 | 0.99 |
| equation 14, $\rho_n(e)$ fitted per age | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| equation 14, level share and clock share from the weights | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| equation 14, clock share alone | 0.90 | 0.14 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| size of the bump the comparators added | 75 | 59 | 47 | 72 | 79 | 102 | 124 | 223 |

*Table 12. Rows 1–4: share of new maxima in which what is added to the four tape modes, read as scores, has its largest entry among the inputs before $x_t$ on the old maximum. In row 1 the old runner-up's entry is the largest in 1%. There is no column for age 1, because the events have an old maximum at least two steps old; at age 1 the pulse neurons set the thresholds (section 4) and this section does not apply. Row 5: the old maximum's entry minus the mean of the other earlier entries, per unit of $M_{t-1} - S_{t-1}^+$ (median).*

- What the comparators added puts the bump on the old maximum in 83% of events. The misses are the small gaps: the rate is 94% when the old gap is above $0.2\,M_{t-1}$, 64–70% between 0.05 and 0.2, and 34–38% below 0.05. It does not matter whether all four comparators are off or only some (94% against 95% for the large gaps). The change is proportional to the old gap, so for a small gap the terms that equation 14 leaves out decide.
- The positions computed from the weights put it there at every age from 3 to 9, and in 90% at age 2, the same as the fitted positions. So the place of the bump follows from the weights. The positions themselves do not yet: computed from the weights they differ from the fitted ones by up to 0.25 (comparator 1 at ages 5 to 7). (At age 2 the bump is on another input in 10% for both; I have not looked at why.)
- The clock's share alone fails at age 3 only. The level mode's share is needed there because it is not the same for the four comparators.
- The size of the bump is less well described than its place: with the fitted positions equation 14 gives 42–141 where row 5 has 47–223.
- The bump is joint over the four modes. With the change of one mode alone it is on the old maximum in 53% (short clock), 45% (second harmonic), 31% and 21%.

So the chain is: neuron 4's pulse at the maximum's arrival starts the clock; the clock turns the four thresholds; when the maximum is overtaken the comparators switch off, and what they would have held is missing from the tape coordinates; that missing part is a bump at the entry whose age is the clock's phase. The same term of equation 13, with the runner mode's coefficients, moves the runner coordinate from the old runner-up's value towards the old maximum's (table 4, second row). One mechanism sets both the new runner-up's position and its value.

In the mechanistic report this event is described in neuron terms: the scores are split into the part read through the comparators and the rest, the two parts cancel, and at a new maximum the comparators' part vanishes. Equation 13 is the same fact in mode–pulse coordinates. It adds which part of the state receives the bump (the tape, mostly the short clock) and what sets its place (the thresholds).

### 5.5 What else a new maximum does

These are from the mechanistic report, section 7.4. $d = x_t - \theta_4$ is the amount by which the new maximum exceeds neuron 4's threshold.

- *Step $t$.* Neuron 4 fires $w_4\,d$.
- *Step $t+1$.* Neuron 4's pulse adds $d$ to every mode coordinate (in units of $w_4$). Neurons 5 and 9 fire, because the comparators that hold them down were zero.
- *Step $t+2$.* The pulses of neurons 5 and 9 arrive. They lower the level from about 1.0 to 0.92 times the new maximum and turn the clock back, so that its first step is 36° and not 43°. After this step $d$ is held as $0.92\,d$ in the level, $2.2\,d$ in the runner coordinate and $1.04\,d$ at phase 36° in the clock.

## 6. One sequence in mode–pulse coordinates

$x = (0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4)$, the example of the mechanistic report. The second largest is $x_3 = 1.2$. Level, runner and clock are in units of $w_4$.

| $t$ | $x_t$ | event | $M_t$ | $S_t$ | level | runner | clock, size | clock, phase | $h_t[4]$ | $h_t[5]$ | $h_t[9]$ | largest score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.8 | new maximum | 0.8 | | 0.00 | 0.0 | 0.00 | | 8.13 | 0 | 0 | $x_0$ |
| 1 | −0.5 | | 0.8 | −0.5 | 0.81 | 0.7 | 0.80 | 0° | 0 | 9.91 | 1.31 | $x_0$ |
| 2 | 0.3 | new runner-up | 0.8 | 0.3 | 0.75 | 2.4 | 0.58 | 25° | 0 | 0 | 0 | $x_2$ |
| 3 | 1.2 | new maximum | 1.2 | 0.8 | 0.74 | 5.2 | 0.31 | −8° | 4.40 | 4.84 | 0 | $x_0$ |
| 4 | −1.0 | | 1.2 | 0.8 | 1.15 | 6.4 | 0.61 | 9° | 0 | 10.69 | 2.02 | $x_0$ |
| 5 | 0.9 | new runner-up | 1.2 | 0.9 | 1.07 | 7.9 | 0.44 | 31° | 0 | 0 | 0 | $x_5$ |
| 6 | −0.7 | | 1.2 | 0.9 | 1.08 | 7.6 | 0.42 | 75° | 0 | 4.82 | 0 | $x_5$ |
| 7 | 1.6 | new maximum | 1.6 | 1.2 | 1.02 | 9.8 | 0.11 | 47° | 4.64 | 0 | 0 | $x_3$ |
| 8 | −0.2 | | 1.6 | 1.2 | 1.49 | 10.0 | 0.47 | 13° | 0 | 10.30 | 1.78 | $x_3$ |
| 9 | 0.4 | | 1.6 | 1.2 | 1.42 | 10.9 | 0.50 | 39° | 0 | 0 | 0 | $x_3$ |

*Table 13. One row per step: the input, the true maximum and runner-up so far, six of the 16 mode–pulse coordinates, and the input with the largest score. The clock's phase is left blank where its size is 0.*

- *Level:* one step behind the maximum. It reads 0.74 at step 3, when the maximum has just become 1.2, and 1.15 at step 4. Later it is about 0.9 of the maximum.
- *Runner:* at step 9 equation 6 gives $0.9735^2\,(2.1 \times 1.6 + 6.9\,[0.77 \times 1.2 + 0.23 \times 0.9]) = 10.6$, against 10.9.
- *Clock:* restarted one step after each new maximum (steps 1, 4, 8), then turning. Its size drops when a new runner-up arrives (0.80 to 0.58; 0.61 to 0.44).
- *Neuron 4* fires at each new maximum; *neuron 5* one step after each new maximum and each new runner-up; *neuron 9* one step after each new maximum.
- *Largest score:* from step 2 on it is the second largest so far, at every step. At steps 3 and 7 it jumps to the old maximum at once.

## 7. Where the split into parts is not clean

1. **The runner mode holds the previous runner-up, but the network does not compare with it.** At $|a_M - a_S| = 5$ to 7 the coordinate is mostly $S_{\text{prev}}$ (table 4). The value a new input is compared with is still $S_t$ (section 4). Inside one on/off pattern of the neurons, after a new runner-up with $|a_M - a_S| = 5$, the tape modes supply the missing $0.6\,(S_t - S_{\text{prev}}^+)$ (my measurement of 11 December; one pattern, two steps after the event only). Changing the runner coordinate to hold $S_t$ fully makes the network worse: after a new runner-up with $|a_M - a_S|$ = 5 or 6, the accuracy on a next input near the runner-up falls from 0.84 to 0.66.
2. **The level law is not enough.** Setting the level coordinate to $0.936\,w_4\max(M_{t-1}, 0)$ at one step costs 3.05 points of accuracy, although the law has $R^2 = 0.993$ (`mode-level/report.md`). The 0.7% it misses matters.
3. **The clock's size is not the gap.** The best one-term law is $M_t - c\,S_t^+$ with $c$ from 0.87 to 0.75; at a tie a fifth of it remains. A runner-up that arrives five or more steps after the maximum often does not change it, because it then exceeds no comparator threshold.
4. **The clock is nearly invisible in the scores, but not quite.** Its piece is small because its pattern on the 13 neurons is nearly in the kernel of the output weights. Deleting it from the final state still changes 7.4% of answers.
5. **Pieces cancel.** For the newest input, level, runner and echo are $-23$, $+49$ and $+24$ times $M_t$ in the runner-up's margin over it. At age 1 the transient mode and the pulse neurons are $+79$ and $-74$ (table 10). A large piece is therefore no evidence that a part decides something. That is why sections 5.2 and 5.3 give swaps next to the pieces.
6. **The tape alone is not the answer.** It names the runner-up in 84% of quiet final states. Adding one part after another: with the transient mode 88%, then the runner mode 91%, then the clock 95%, then the echo 96.9% (`quiet_predictions.md`). It is wrong most often when the runner-up is two steps old (49.6% wrong there).
7. **The tape holds more than one position.** Inputs that came close to the runner-up of their time each leave a score (through neuron 5), and a close third leaves a weaker second bump.
8. **The modes are those of one on/off pattern.** That pattern, all 13 non-pulse neurons on and the pulse neurons silent, holds in 10% of states. The coordinates are defined in every state, and equations 5 to 7 are measured on states of every pattern, but statements derived from the resting map alone are approximations. Equation 13 is exact in every state.

## 8. Where the network fails

It is wrong on 4.7% of inputs (mechanistic report, section 10).

- 18% of the errors have a runner-up that is not positive. Zero is the network's reference, and negative values are not stored.
- 75% have two of the three largest inputs within $0.05\,M$ of each other. With a positive third and both differences above $0.2\,M$ the accuracy is 99.97%.
- Confusions of runner-up and third concentrate where the maximum arrives at the last step, or the runner-up arrived on the step just before the maximum. In the second case the old runner-up is one step old when the maximum is overtaken, so by section 5.2 its score is still in neuron 5 and not yet on the tape. Whether that is why the errors concentrate there is not tested.

## 9. Open questions

1. **Is the bump's size right, and not only its place?** Table 12 gives 47 to 223 score units per unit of old gap, and the old runner-up led by only 6.4 before. I have not shown what sets the size, or that the errors of section 8 are the cases where it is too small. *Check:* the old maximum's lead after the event against the old gap and the age, compared with equation 14; then the error rate in the cases the equation predicts as too small.
2. **Can the tape be rebuilt from the events?** `tape_v2.md` has only a fitted table for what maximum and runner-up leave on the tape (80% of its variance). Section 5 gives two rules for what an event adds to the tape: neuron 5's pulse for a new runner-up, and equation 14 for an overtaken maximum. *Check:* build the tape from these two rules and the eigenvalues, and score it by variance explained and by the answers after a transplant. If it reaches the table's 80%, the table has a law; the remainder says what is still missing (I expect the feedback of the tape on later thresholds).
3. **Where is the runner-up's value held, if not in the runner mode alone?** Point 1 of section 7 rests on one on/off pattern per case. *Check:* the same split at other patterns and at more than two steps after the event.
4. **What does the level coordinate hold besides the law?** Point 2 of section 7. *Check:* substitute the law plus one more term at a time (the age of the maximum; the runner-up's value) and see which removes the 3 points.

## 10. Sources

| statement | source | how it was checked |
|---|---|---|
| running answer; thresholds; update rule; clock law; level law; errors (sections 1, 2, 4, 5.5, 8; equations 5, 7, 8, 11, 12; tables 2 and 3) | `mechanistic-report/report_v2.md`, sections 2–7 and 10 | eight independent verifiers recomputed every number |
| tape (table 3, section 3, section 7 points 6–7) | `mechanistic-report/tape_v2.md`, `tape_v2_suplement.md`, `quiet_predictions.md` | `tape_v2.md`: six investigations, each independently verified; the other two: one author's scripts only |
| runner law, equation 6, table 4 | `mode-runner/formula_main_case.md` | exact conditional resampling for the best possible; tables reproduced by a reviewer and by me |
| threshold positions, equations 9–10, table 5 | `mode-runner/formula_main_case.md`, section 4.2 | computed by Runner and by me with separate code |
| comparison value; runner mode changed by hand (section 4, section 7 point 1) | my scripts in `mode-runner/hide/formula_search/v_juniper/` | comparison value: rerun by Runner, same output; the change by hand: mine only; one seed each |
| level substituted (section 7 point 2) | `mode-level/report.md` | one author's script |
| which part a classifier reads the maximum's age from (table 3) | `hide/probes-vs-modes/probe_modes.txt` | one author's script |
| sections 5.2–5.4 and 6, tables 6–13 | `network-overview/hide/handover.py`, `handover_law.py`; outputs `handover.txt`, `handover_robust.txt`, `handover_law.txt` beside them | my scripts, one seed each; Runner reran both and compared tables 6–12 with the outputs |
