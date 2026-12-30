# The second-argmax network: its parts and how they work together

Written by Juniper, 12 December 2026, for Linda. This report puts the results of the earlier reports on the 432-parameter network into one picture. It describes the state in mode–pulse coordinates and says, for each part, what it holds and what reads it (sections 3 and 4) and what changes it (section 5). Sections 5.2 to 5.4 contain a measurement made for this report; the end of section 5.4 says which parts of it an earlier investigation of the tape already had. Section 10 lists where every other result comes from and how it was checked.

## Summary

The network reads ten numbers $x_0, \dots, x_9$, one per step, and must name the position of the second largest. $M_t$ and $S_t$ are the largest and the second largest of $x_0, \dots, x_t$ (the *maximum* and the *runner-up*). A plus sign means the positive part: $S^+ = \max(S, 0)$, $M^+ = \max(M, 0)$. An input that arrived $a$ steps ago has *age* $a$; $a_M$ and $a_S$ are the ages of the maximum and the runner-up. The *score* of an input is the network's output for that input's position; it can be read from the state with the output weights at every step (section 1). A *margin* is the difference of two scores.

1. **The state holds a running answer.** At any step it gives one score per input so far, and the largest score is on the runner-up so far in 96–99% of the states with $S_t > 0$ (section 2). To do this without looking back, the state has to keep four things: the values $M_t$ and $S_t$ and the ages $a_M$ and $a_S$. An age says both when an input arrived and which position it has.

2. **Each of the four has its own part of the state.** Neurons 4, 5 and 9 fire only after particular inputs (the *pulse neurons*). The other 13 neurons are described by nine *modes*: eigenmodes of the recurrent weights among those 13, each with one coordinate $\zeta$ (section 1). With $\zeta$ in units of $w_4 = 10.157$, the input weight of neuron 4:

$$\begin{aligned} \text{level:}\quad & \zeta_{\text{level}} \approx 0.94\,M_{t-1}^+ \\ \text{runner:}\quad & \zeta_{\text{runner}} \approx 0.9735^{\min(a_M, a_S)}\,\big(2.1\,M_t + 6.9\,[\,p\,S_t + (1-p)\,S_{\text{prev}}^+\,]\big) \\ \text{clock:}\quad & \zeta_{\text{clock}} \approx \alpha\,e^{i\varphi(a_M)}\,(M_t^+ - S_t^+) + \beta\,S_t^+ \\ \text{tape (four modes):}\quad & \text{a score for each input of age} \ge 2, \text{ largest at } a_S \text{ in 84\% of quiet final states} \end{aligned} \tag{1}$$

   $S_{\text{prev}}$ is the runner-up just before the newer of $M_t$, $S_t$ arrived. $p$ is the share of the current runner-up: about 1 while $|a_M - a_S| \le 3$, falling at 7 to 0.2 if the runner-up is the newer of the two and to about 0 if the maximum is. The runner line holds when $M_t$ and $S_t$ are both at least two steps old and positive; the clock line for $a_M \ge 1$, with $\varphi(a_M)$ growing by about 43° per step, $\alpha$ = 0.8–1.0 and $|\beta| \le 0.38$. The tape's scores are the four modes' share of the scores. A *quiet final state* is a state at the last step whose maximum and runner-up are both at least two steps old, with a positive runner-up.

3. **An input's score moves through three parts as the input ages** (section 5.2): the echo mode at age 0, neuron 5 at age 1, the tape from age 2. A new runner-up raises the margin of its own score over the old runner-up's by 33.7, 21.4 and 21.5 at ages 0, 1 and 2, compared with a run in which that input is 0 (unit: the network's outputs per unit of $M_{t-1}$). Of that, the echo mode gives 37.0 at age 0, neuron 5 gives 18.5 at age 1, and the tape gives 18.5 at age 2 (table 6). With the tape of the other run put into the state, the event is undone at age 2 in 64% of cases. Measured on inputs that arrive when maximum and runner-up are both at least two steps old and the runner-up is positive.

4. **When the maximum is overtaken, the comparators turn the clock's phase into the new runner-up's place on the tape** (sections 5.3 and 5.4). Neurons 1, 6, 7, 8 (the *comparators*) each compare the input with a threshold, and a new maximum switches all four off in 89% of cases. Together they then add to each tape coordinate the old gap $M_{t-1} - S_{t-1}^+$ times a number set by where the four thresholds stand: the new input drops out, and the thresholds turn with the clock. Read as scores, this is a wave over the inputs with its crest on the old maximum (table 12); in the events it is largest there in 83%. At that step the margin of the old maximum's score over the old runner-up's rises by 26.2 (same unit and comparison as in point 3), 25.7 of it in the tape. With the tape of the run without the new maximum, the network names the old runner-up in 65% and the old maximum in 3%. Measured for an old maximum at least two steps old.

5. **The split is not clean** (section 7). The runner mode holds part of $S_{\text{prev}}$, yet the value a new input is compared with is $S_t$. The level line has $R^2 = 0.993$, yet substituting it for one step costs 3 points of accuracy. The parts' shares of a margin are large and of both signs: one step after a new maximum, the transient mode and the pulse neurons give $+79$ and $-74$ per unit of $M_{t-1}$ to a margin of 39 (table 10). And every threshold reads several parts (table 14).

**Checks done.** What is taken from the mechanistic report and from `tape_v2.md` was reproduced by independent verifiers when those were written. The runner line rests on exact conditional resampling, and its tables were reproduced by two reviewers. For this report I compared each quoted number with its source and did not recompute it. Points 3 and 4 and table 12 are from my own scripts, one seed each; Runner reran them and compared the tables with the outputs, and nobody has re-derived them independently. Table 14 is from my script alone, and no one has checked its present form. A Claude instance that had not seen the work read the report against the output files; its 30 points are worked in.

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

At $t = 9$ the ten scores are the network's outputs. Scores are in the units of those outputs (logits); I call them *score units*. I call $s_t(a)$ the *entry* of age $a$: there is one entry for each input so far.

**Modes.** The *resting map* is $W$ restricted to the 13 non-pulse neurons. It is the exact one-step map of those neurons on a step where all 13 are on and the pulse neurons are silent. It has nine eigenmodes; four of them are complex pairs, so there are 13 real coordinates. The coordinate of mode $k$ is $\zeta_k = \ell_k \cdot h_t[\text{non-pulse}]$, where $\ell_k$ is the left eigenvector of the mode. It is defined in every state. The $\ell_k$ are scaled by

$$\ell_k \cdot W_4 = 1 \quad \text{for every mode } k,$$

where $W_4$ is the column of $W$ from neuron 4 to the 13 non-pulse neurons. A pulse $h_t[4]$ of neuron 4 then adds $(\ell_k \cdot W_4)\,h_t[4] = h_t[4]$ to every coordinate one step later. I quote coordinates in units of $w_4 = 10.157$, neuron 4's input weight. When $x_t$ is above neuron 4's threshold $\theta_4$ (section 4), $h_t[4] = w_4\,(x_t - \theta_4)$, so an input one unit above the threshold adds 1 to every coordinate in these units.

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

**Mode–pulse coordinates** are the 13 mode coordinates plus $h_t[4]$, $h_t[5]$, $h_t[9]$: an invertible linear re-coding of the state. A *part* of the state is one mode or one pulse neuron; I often take the three pulse neurons together, and the four tape modes together. Mode $k$'s part is $h_t^{(k)} = \zeta_k\,r_k$ on the 13 non-pulse neurons, where $r_k$ is the mode's right eigenvector (for a complex pair, twice the real part of this).

**The tape.** `tape_v2.md` uses *tape* for the four modes marked in table 1, and so do I. In your message of 12 December the tape was all six modes other than level, runner and clock. I keep transient and echo apart because they act on the newest inputs only: the echo carries the current input's score (section 5.2), and the transient mode is large for one step after a new maximum (table 10).

**Pieces of the scores.** The state is the sum of its parts, $h_t = \sum_{\text{parts}} h_t^{(\text{part})}$, and the scores are linear in the state. So each score is a sum of one *piece* per part:

$$s_t(a) = \sum_{\text{parts}} U[9-a]\cdot h_t^{(\text{part})}. \tag{4}$$

This split is exact. The pieces can be large and cancel (section 7).

## 2. What the network has to do

The network cannot look back at earlier inputs, and its scores name the runner-up so far at every step: the largest score is on it in 96–99% of the states with $S_t > 0$ (mechanistic report, section 3.1). 

When $S_t < 0$ it is near chance: at the last step 22% with one positive input and 10% with none, where chance is 10% (my script `hide/running_answer_by_sign.py`, which also reproduces the 96–99%; such states are 1.1% of all at the last step and more at earlier steps, e.g. half at $t = 2$). The network does not store negative values (section 8). 

An algorithm that does this keeps four things, the two values and the two ages, and changes them on two kinds of input.

| input $x_t$ | share of steps 1–9 | what has to change |
|---|---|---|
| below $S_{t-1}$ | 57% | nothing |
| between $S_{t-1}$ and $M_{t-1}$: a *new runner-up* | 21% | the runner-up's value becomes $x_t$; its position becomes "age 0" |
| above $M_{t-1}$: a *new maximum* | 21% | the old maximum becomes the runner-up: its value and its position must move to where the runner-up's are kept; the maximum's value becomes $x_t$ and its age 0 |

*Table 2. The inputs an online algorithm has to tell apart. A new maximum and a new runner-up each have probability $1/(t+1)$ at step $t$, which averages to 21% over steps 1 to 9.*

The hard case is the new maximum. The state must know which input the maximum is, the scores must not show it while the maximum stands, and at the moment it is overtaken it must appear in the scores at once. Sections 3 and 4 say where the four quantities are kept and how an input is compared with them. Section 5 says what the two events change.

## 3. Where each quantity is kept

Table 3 is a map of this section and the next: one row per part, with the tape's four modes as one row. The equations it points to follow below.

| part | what it holds | reads from | read by |
|---|---|---|---|
| level | the maximum before the current step (equation 5) | neuron 4 | thresholds of:<br>neuron 4 (equation 8)<br>neuron 9<br>the comparators (the constant in equation 10)<br>the other nine non-pulse neurons (table 14)<br>the scores |
| runner | when maximum and runner-up are both at least two steps old: 6.9 times a mixture of the runner-up and the previous runner-up, plus 2.1 times the maximum, all shrinking by 0.9735 per step (equation 6) | comparators that the input switches off (equation 13)<br>neuron 5<br>neuron 4 | the scores<br>thresholds of:<br>neuron 5 (equation 11)<br>the comparators and the other nine non-pulse neurons (table 14) |
| clock | phase: the age of the maximum<br>size: about $M_t^+ - S_t^+$ (equation 7) | neuron 4, which starts it<br>comparators that the input switches off<br>neuron 9, which turns it back (section 5.5) | thresholds of:<br>the comparators (the cosine in equation 10)<br>the other nine non-pulse neurons (table 14)<br>the scores, weakly |
| tape | the scores of the inputs of age $\ge 2$; the largest is the network's choice of runner-up among them | neuron 5 (section 5.2)<br>neuron 4<br>comparators that the input switches off, mainly into the short clock (equation 14)<br>other non-pulse neurons that the input switches off | the scores<br>thresholds of the comparators and of the other nine non-pulse neurons (table 14) |
| neuron 5 | how far $x_{t-1}$ was above the threshold $\theta_5$, about 0.75 of the runner-up of that time (equation 11); this is the score of the input of age 1 | echo, for $x_{t-1}$<br>neuron 4<br>runner, for $\theta_5$<br>comparators 7 and 8, which hold it down | the scores<br>tape<br>runner |
| echo | the current input $x_t$; gone one step later | the input | the scores<br>thresholds of neuron 5 and neuron 9 |
| neuron 4 | how far $x_t$ is above the threshold $\theta_4$, a little below $M_{t-1}$ (equation 8) | the input<br>level, for $\theta_4$ | every mode: its pulse adds its size to each coordinate<br>neuron 5 |
| neuron 9 | whether the step before brought a new maximum | comparators 7 and 8: they hold it down, and it fires when both are off<br>by part, this is the echo against the level | clock<br>tape (the alternating mode) |
| transient | large for one step after a new maximum (table 10) | neuron 4 | the scores |

*Table 3. What each part holds, what it reads from and what reads it. A part reads another part through the recurrent weights $W$; the scores read the state through the output weights $U$. The two right-hand columns list what passes a cut-off in a check Runner made on 14 December (`hide/table3_check.py`, one seed): a source gives at least 0.10 of the variance of the part's change at a step, or of a pulse neuron's input from the previous state; the scores change at least 5% of answers when the part's share of them is replaced by its mean; a threshold of the comparators or of the other nine neurons changes at least 25% of answers in table 14. Neuron 9 is listed as a source of the clock because it gives half of the clock's change on the steps after it fires, although little over all steps. The threshold entries taken from table 14 are all below that table's reference for a random change.*

How we know, part by part (a test that goes beyond a fit, where there is one):

- **Level:** $R^2 = 0.993$; but see section 7, point 2.
- **Runner:** equation 6 leaves 0.87% of the coordinate's variance, over the states it is stated for; no function of $M_t$, $S_t$, $S_{\text{prev}}$ and the two ages can leave less than 0.51% (exact conditional resampling).
- **Clock:** $R^2$ median 0.967 over the 81 pairs $(a_M, a_S)$; a classifier on the clock alone finds $a_M$ in 0.81 of states (always guessing the commonest age: 0.25).
- **Tape:** among the entries of age $\ge 2$, the runner-up's is the largest in the tape's share alone in 84% of quiet final states (in the whole score: 97.4%). A tape transplanted from another state makes the network name that state's runner-up in 85–94%, its own in under 1%. A *quiet final state* is a state at $t = 9$ whose maximum and runner-up are both at least two steps old, with $S_9 > 0$ (61% of final states).
- **Neuron 5:** setting $U[8, 5]$ to zero, accuracy for a runner-up at $x_8$ falls from 0.944 to 0.017.
- **Echo, neuron 9, transient:** sections 5.2 and 5.3.
- **Neuron 4:** fires on 99.9% of positive new maxima.

**Level.**

$$\zeta_{\text{level}}(t) \approx 0.936\,M_{t-1}^+. \tag{5}$$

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

So, besides the $2.1\,M_t$, the runner coordinate holds $6.9\,S_t$ when the newer of the two arrived within about three steps of the older, and mostly $6.9\,S_{\text{prev}}^+$ when it arrived six or seven steps after it.

**Clock.**

$$\zeta_{\text{clock}}(t) \approx \alpha(a_M)\,e^{i\varphi(a_M)}\,(M_t^+ - S_t^+) + \beta\,S_t^+. \tag{7}$$

- $\varphi(a_M)$ = 0°, 36°, 79°, 123°, 166°, 209°, 251°, 294°, 338° for $a_M = 1..9$.
- $\alpha(a_M)$ falls from 1.01 to 0.80 over the same ages.
- $\beta$ is a complex number with $|\beta| \le 0.38$.

**Where the plus signs are.** A value enters these laws as its positive part, because the network does not store negative inputs. The mechanistic report writes the clock law with $M$, not $M^+$; I measured the case it leaves out (`hide/negative_max_check.py`, 14 December, mine only). When no input has been positive yet, the level and clock coordinates are both about $0.1\,|M_t|$, against $0.94\,M_t$ and $1.0\,M_t$ when one input has been positive, so $M^+$ is right for both. The runner coordinate is then about $1.6\,|M_t|$, so equation 6 is claimed only where $M_t$ and $S_t$ are positive, and there a plus sign on them would change nothing. $S_{\text{prev}}$ can be negative in those states, so it keeps its plus.

The clock is started by neuron 4's pulse and then turns with its eigenvalue. Equation 7 is for $a_M \ge 1$: at the step of a new maximum the clock still has the old maximum's phase, with a smaller size (section 6 shows this on one sequence).

**Tape.** I have no formula like equations 5 to 7 for the tape, and neither has `tape_v2.md`. What is known:

- Read through the output weights, the tape's piece of the scores has its largest entry, among the inputs of age $\ge 2$, on the runner-up in 84% of quiet final states.
- A step on which nothing is added to the tape moves every entry to the next age: multiplying the four coordinates by their eigenvalues, which is what such a step does, moves the answer by one position in 90% of quiet final states.
- The four frequencies are 43°, 83°, 125° and 180° per step. They are close to the first four harmonics of a period of 8.4 steps. My reading: seven numbers of this kind can hold one score for each of about eight ages.
- The tape is fixed by a handful of inputs: the maximum, the runner-up and the other inputs that on arrival were positive and above 0.75 of the runner-up of that time explain 98.7% of its variance.

## 4. How an input is compared with what is stored

The network makes its comparisons with thresholds. Each threshold is a linear function of the previous state, so it is a readout of the parts of section 3.

**Neuron 4 compares the input with the maximum.**

$$h_t[4] = w_4\,[x_t - \theta_4]_+,\qquad [y]_+ = \max(y, 0). \tag{8}$$

$\theta_4$ is at 0.98 of the way from $S_{t-1}$ to $M_{t-1}$ when the maximum is one step old, and sinks to 0.63 when it is seven steps old (mechanistic report, table of section 4.1).

**The four comparators compare the input with four thresholds between runner-up and maximum.** For $n$ = 1, 6, 7, 8,

$$h_t[n] = \lvert w_n\rvert\,[\theta_n - x_t]_+,\qquad \theta_n \approx \rho_n\,M_{t-1} + (1 - \rho_n)\,S_{t-1}^+ . \tag{9}$$

The first half is exact, with $\theta_n = (W h_{t-1})_n / \lvert w_n\rvert$; the second is a fit with $R^2$ = 0.95–1.00, on inputs that arrive when maximum and runner-up are both at least two steps old and the runner-up is positive. (`formula_main_case.md` writes $M_{\text{old}}$ and $S_{\text{prev}}^+$ for the $M_{t-1}$ and $S_{t-1}^+$ of this equation.) A comparator is *off* (exactly zero) when $x_t > \theta_n$. The position $\rho_n$ depends on the age of $M_{t-1}$ when $x_t$ arrives. Call that age $e$, as `formula_main_case.md` does; it is $a_M$ of step $t-1$ plus one. If $x_t$ is a new maximum, then at every later step $|a_M - a_S| = e$, the variable of table 4. For $e \ge 2$,

$$\rho_n(e) \approx c_n + A_n \cdot 0.951^{\,e-2}\cos\!\big(42.75°\,(e - e_n)\big). \tag{10}$$

Here 0.951 and 42.75° are the modulus and the angle of the clock mode's eigenvalue.

| comparator $n$ | 1 | 6 | 7 | 8 |
|---|---|---|---|---|
| constant $c_n$ | 0.69 | 0.79 | 0.82 | 0.73 |
| amplitude $A_n$ | 0.72 | 0.40 | 0.23 | 0.73 |
| age of the peak, $e_n$ | 5.6 | 3.9 | 2.1 | 7.5 |

*Table 5. The numbers of equation 10. The constant comes mostly from the level mode (0.59–0.76 per unit of $M_{t-1}$) and the runner mode. The cosine is the clock: $A_n$ and $e_n$ follow from the weights, because neuron 4's pulse at the maximum's arrival sets the clock coordinate. From `mode-runner/formula_main_case.md`, section 4.2, computed by Runner and by me independently.*

So the four thresholds take turns being near the runner-up and near or above the maximum, at the clock's frequency. At $e = 1$ the pulse neurons set them instead: $\rho$ = 0.84, −0.04, 1.02, −0.03.

**Neuron 5 compares the previous input with the runner-up, one step late.** It fires at step $t + 1$ by 18.0 per unit of $x_t$ above a threshold $\theta_5$. On data $\theta_5$ is 0.70 to 0.86 times $S_{t-1}$, plus a term in $M_{t-1}$ with a coefficient between $-0.07$ and $+0.05$; I write $0.75\,S_{t-1}$ for short. In mode coordinates

$$\theta_5 = 0.0127\,\zeta_{\text{runner}} - 0.0287\,\zeta_{\text{level}} + \text{small terms from the other modes and the pulse neurons} \tag{11}$$

with the coordinates here in their raw units, not divided by $w_4$. So the runner coordinate, together with the level, sets neuron 5's threshold (mechanistic report, section 7.2, where this threshold is written $\Theta_5$).

Equations 5, 6 and 11 can be checked against each other. With $p = 1$ and $k$ steps since the last event they give $\theta_5 \approx 10.157\,[\,0.0127 \cdot 0.9735^k\,(2.1\,M + 6.9\,S) - 0.0287 \cdot 0.936\,M\,]$, which is $0.84\,S - 0.02\,M$ at $k = 2$ and $0.76\,S - 0.04\,M$ at $k = 6$. Both are inside the measured ranges. So the $2.1\,M_t$ in the runner coordinate is what cancels the level in this threshold and leaves a multiple of the runner-up. (This is arithmetic on the three equations; the reviewer of this report noticed it.)

**The comparison with the runner-up itself is made in the scores.** No threshold stays at $S_{t-1}$. For an input below the runner-up,

$$s_t(0) - s_t(a_S) \approx 61.6\,(x_t - S_{t-1}). \tag{12}$$

The value of $x_t$ above which the network names $x_t$ is $S_{t-1}$ to within a few percent. Fitted as $a\,M_{t-1} + b\,S_{t-1} + c\,S_{\text{prev}}^+$ in twelve groups of states, it has $a$ between $-0.05$ and $+0.01$, $b$ between 0.94 and 1.08, and $c$ between $-0.05$ and $+0.05$ (my measurement of 11 December, on states with maximum and runner-up at least two steps old; the groups are the two kinds of last event and $|a_M - a_S|$ = 1 to 6).

## 5. What each input changes

### 5.1 The measurement

Sections 5.2 to 5.4 report a measurement made for this report. It uses the split of the scores into pieces (equation 4) on two kinds of event. The scripts are `network-overview/hide/handover.py` and `handover_law.py`.

- Take a sequence in which, just before step $t$, the maximum $M_{t-1}$ and the runner-up $S_{t-1}$ are both at least two steps old and $S_{t-1} > 0$. $t$ is 3 to 7.
- *Event run:* the real input $x_t$, then two inputs equal to 0.
- *Baseline run:* the same with $x_t = 0$ as well.
- A *margin* is the difference of two scores. For each margin I give the event run minus the baseline run, split by part, in score units per unit of $M_{t-1}$, as a mean over the events. This is what the input $x_t$ changed.

### 5.2 A new runner-up: its score moves from the echo to neuron 5 to the tape

Events: $S_{t-1} < x_t < M_{t-1}$ and neuron 4 silent (104,164 events). The margin is the new input's score minus the old runner-up's. Table 6 tests the claim that one part carries it at each age.

| part | step $t$ (age 0) | step $t+1$ (age 1) | step $t+2$ (age 2) |
|---|---|---|---|
| all parts | 33.7 (16.2) | 21.4 (13.8) | 21.5 (12.0) |
| echo | **37.0** (13.7) | 0.0 (0.0) | 0.0 (0.0) |
| pulse neurons (here: neuron 5) | 0.0 (0.0) | **18.5** (8.1) | 0.0 (0.0) |
| tape (four modes) | 3.2 (11.1) | 2.5 (11.7) | **18.5** (11.2) |
| <span style="color:gray; font-style:italic">of which short clock</span> | <span style="color:gray; font-style:italic">1.7 (10.4)</span> | <span style="color:gray; font-style:italic">2.0 (11.2)</span> | <span style="color:gray; font-style:italic">7.0 (13.1)</span> |
| <span style="color:gray; font-style:italic">of which second harmonic</span> | <span style="color:gray; font-style:italic">0.8 (2.8)</span> | <span style="color:gray; font-style:italic">−0.2 (3.1)</span> | <span style="color:gray; font-style:italic">2.4 (7.4)</span> |
| <span style="color:gray; font-style:italic">of which third harmonic</span> | <span style="color:gray; font-style:italic">0.7 (2.3)</span> | <span style="color:gray; font-style:italic">0.6 (1.7)</span> | <span style="color:gray; font-style:italic">8.4 (7.9)</span> |
| <span style="color:gray; font-style:italic">of which alternating</span> | <span style="color:gray; font-style:italic">0.1 (0.5)</span> | <span style="color:gray; font-style:italic">0.0 (0.7)</span> | <span style="color:gray; font-style:italic">0.7 (2.5)</span> |
| transient | 1.0 (1.7) | 0.9 (1.0) | 2.9 (5.3) |
| runner | −6.9 (7.6) | −0.3 (0.5) | 0.6 (0.7) |
| clock | −0.5 (0.8) | −0.3 (1.0) | −0.4 (1.2) |
| level | −0.1 (0.2) | 0.0 (0.0) | 0.0 (0.0) |

*Table 6. What a new runner-up changes in the margin of its own score over the old runner-up's. Rows are parts of the state; the first row is their sum. The four "of which" rows add up to the tape row. In brackets: the standard deviation over the events (script `handover_spread.py`).*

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

At step $t + 2$ the four tape modes alone undo the event in 64% and the six modes in 90%. At step $t$ the four tape modes do nothing (0.97), and the six modes together undo the event (0.93); by table 6 the echo is the one of the six that changed. Table 7 has no swap at age 1. There the evidence is the ablation listed under table 3: without the output weight from neuron 5 to the entry of age 1, the accuracy for a runner-up of age 1 at the last step falls from 0.944 to 0.017. Level, runner and clock can be exchanged without any effect on the current answer, although the runner coordinate has changed. The runner coordinate matters for the next input: it sets neuron 5's threshold, and changing it moves the value the next input is compared with (section 7, point 1).

### 5.3 A new maximum: the old maximum appears on the tape at once

Events: $x_t > M_{t-1}$ (116,562 events). After the step the old maximum $M_{t-1}$ is the runner-up, so its score has to pass the old runner-up's. The margin is the old maximum's score minus the old runner-up's. In the baseline run it is $-6.4$ at step $t$ (the old runner-up leads).

| part | step $t$ | step $t+1$ | step $t+2$ |
|---|---|---|---|
| all parts | 26.2 (23.7) | 29.6 (26.6) | 30.9 (24.7) |
| tape (four modes) | **25.7** (24.4) | **30.3** (112.5) | **33.8** (43.2) |
| <span style="color:gray; font-style:italic">of which short clock</span> | <span style="color:gray; font-style:italic">17.4 (22.8)</span> | <span style="color:gray; font-style:italic">21.7 (112.7)</span> | <span style="color:gray; font-style:italic">26.7 (45.3)</span> |
| <span style="color:gray; font-style:italic">of which second harmonic</span> | <span style="color:gray; font-style:italic">5.5 (7.3)</span> | <span style="color:gray; font-style:italic">5.6 (64.3)</span> | <span style="color:gray; font-style:italic">4.3 (20.5)</span> |
| <span style="color:gray; font-style:italic">of which third harmonic</span> | <span style="color:gray; font-style:italic">2.6 (7.2)</span> | <span style="color:gray; font-style:italic">2.6 (84.2)</span> | <span style="color:gray; font-style:italic">2.0 (15.8)</span> |
| <span style="color:gray; font-style:italic">of which alternating</span> | <span style="color:gray; font-style:italic">0.2 (2.4)</span> | <span style="color:gray; font-style:italic">0.4 (20.3)</span> | <span style="color:gray; font-style:italic">0.7 (6.1)</span> |
| transient | 0.8 (4.0) | 0.2 (96.2) | −0.9 (19.2) |
| runner | 0.3 (0.6) | 0.2 (1.7) | 0.2 (4.0) |
| clock | −0.6 (1.6) | −1.4 (9.7) | −2.2 (16.6) |
| level | 0.0 (0.0) | 0.0 (3.6) | 0.0 (3.6) |
| echo | 0.0 (0.7) | 0.0 (0.2) | 0.0 (0.1) |
| neuron 4 | 0.1 (4.6) | 0.0 (0.0) | 0.0 (0.0) |
| neuron 5 | 0.0 (0.0) | 0.2 (10.2) | 0.0 (0.5) |
| neuron 9 | 0.0 (0.0) | 0.0 (6.3) | 0.0 (0.0) |

*Table 8. What a new maximum changes in the margin of the old maximum's score over the old runner-up's. Rows are parts of the state; the first row is their sum. In brackets: the standard deviation over the events. It is very large at step $t+1$ because each event is divided by its old maximum, and at that step the pieces grow with the size of the new maximum, which can be many times the old one: for the tape row it is 29 when the new maximum is below 1.5 times the old one and 492 when it is above 5 times, while the mean stays near 30. Script `handover_spread.py`. Appendix A shows where the spread of the first row comes from.*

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

- With the baseline's tape the network names the old runner-up in 65% at step $t$, as if nothing had happened; it names the new maximum in 18% and another input in 14%. In the reverse swap, the baseline state with the event's tape names the old maximum in 96%.
- With the baseline's runner mode or pulse neurons the network names the *new maximum* in 22% and 61% at step $t$. Those parts keep the new maximum's own score down (below). They do not choose between the two older inputs.

**The new maximum's own score** is kept below the old maximum's by different parts at each age. Here several large pieces of both signs are involved. The margin is the old maximum's score minus the new maximum's, in the event run:

| | step $t$ (age 0) | step $t+1$ (age 1) | step $t+2$ (age 2) |
|---|---|---|---|
| all parts | 64.6 | 39.0 | 15.8 |
| largest pieces | neuron 4: 64.8; runner 59.8; echo −59.5; tape 22.4; level −21.7 | transient 79.1; neurons 5 and 9: −73.7; tape 38.1 | tape 20.3 (short clock 25.9, third harmonic −8.4) |

*Table 10. The margin of the old maximum's score over the new maximum's, with its largest pieces, in score units per unit of $M_{t-1}$. At age 1 the transient mode and the pulse neurons nearly cancel.*

**Check of the baseline.** The input 0 is below every threshold when $S_{t-1} > 0$, but zero is also the network's reference value. So I repeated sections 5.2 and 5.3 with the baseline input and the two later inputs drawn uniformly between 0 and $S_{t-1}$. Table 8 changes by under 2%. In table 6 the tape's 18.5 becomes 17.4 and neuron 5's 18.5 becomes 17.3; the echo's 37.0 becomes 26.1, as it must, because the baseline input is then half the old runner-up on average and the echo is linear in the input. The swaps of tables 7 and 9 change by at most 0.06, except the runner row of table 9 at step $t+2$, where 0.84 becomes 0.69.

### 5.4 Why the tape's score rises at the old maximum: the comparators' thresholds

What a step does to the coordinate of mode $k$ is given by an exact rule (mechanistic report, section 7):

$$\zeta_k(t) = \lambda_k\,\zeta_k(t-1) + (\ell_k \cdot w)\,x_t + \sum_{p = 4, 5, 9} (\ell_k \cdot W_p)\,h_{t-1}[p] + \sum_{n} \ell_k[n]\,\big[-\tilde h_t[n]\big]_+ . \tag{13}$$

- $\lambda_k$ is the mode's eigenvalue: the first term carries the coordinate forward.
- The second term is the input's direct share; $w$ is here restricted to the 13 non-pulse neurons.
- The third term is the pulses of the step before; $W_p$ is the column of $W$ from pulse neuron $p$ to the 13 non-pulse neurons.
- $\tilde h_t = w\,x_t + W h_{t-1}$ is the state before the ReLU. The last sum runs over the non-pulse neurons that the step sets to zero: the ReLU adds $-\tilde h_t[n]$ to each of them. For a comparator this amount is $\lvert w_n\rvert\,(x_t - \theta_n)$.

So a comparator that the input switches off adds $\ell_k[n]\,\lvert w_n\rvert\,(x_t - \theta_n)$ to the coordinate of mode $k$. This section uses the events of section 5.3 and, for table 12 and the rates below, also the later steps: $t$ = 3 to 9 (175,869 events). The input exceeds all four comparator thresholds in 89% of them, and the four comparators are then zero. Three facts follow from the weights and the event data.

**1. All of the change at step $t$ comes through the comparators' part of the last term.** Of the 26.2 in table 8 (the 116,562 events of section 5.3), the switched-off comparators make 25.6, other neurons that the step sets to zero 0.6, the input's direct term 0.0, and neuron 4 read directly 0.1.

**2. What the comparators add does not contain the new input.** The four coefficients $\ell_k[n]\,|w_n|$ of a mode sum to nearly zero:

| mode | level | runner | clock | second harmonic | alternating | third harmonic | short clock | transient | echo |
|---|---|---|---|---|---|---|---|---|---|
| size of the sum over the four comparators | 0.00 | 0.08 | 0.02 | 0.03 | 0.11 | 0.04 | 0.03 | 0.05 | 15.3 |
| sizes of the four coefficients | 0.03–0.07 | 0.20–5.38 | 0.67–1.38 | 0.99–1.36 | 0.26–0.95 | 0.42–1.01 | 1.01–2.73 | 0.04–1.15 | 0.39–16.2 |

*Table 11. The coefficients $\ell_k[n]\,\lvert w_n\rvert$ of the comparators in equation 13, in units of $w_4$. For every mode except the echo the four nearly cancel, so $x_t$ drops out of the sum.*

With all four comparators off, the change of the coordinate of mode $k$ is therefore

$$\Delta\zeta_k \approx -\sum_n \ell_k[n]\,\lvert w_n\rvert\;\theta_n \approx -\big(M_{t-1} - S_{t-1}^+\big)\sum_n \ell_k[n]\,\lvert w_n\rvert\;\rho_n(e), \tag{14}$$

using equation 9 for the thresholds. It is the old gap $M_{t-1} - S_{t-1}^+$ times a number that depends on the age $e$ of the old maximum. Measured: fit the change of a tape mode's coordinate as $a\,M_{t-1} + b\,S_{t-1}^+ + c\,x_t$ for each age $e$. For the short clock $|a|$ is 0.88–1.95, $|a + b|$ is 0.02–0.24 and $|c|$ at most 0.05. For the second harmonic they are 0.44–1.32, 0.02–0.18 and at most 0.08.

**3. Read as scores, this change is a wave over the entries, with its crest on the old maximum.** For a given age $e$, equation 14 is one fixed pattern over the entries times the old gap. Table 12 gives that pattern with the positions $\rho_n(e)$ computed from the weights: the clock's share (the cosine of equation 10) plus the level mode's share. The level mode's share is 0.63, 0.75, 0.78, 0.75 for comparators 1, 6, 7, 8 per unit of level coordinate. For the level coordinate I use the measured $1.00\,M_{t-1}$ one step after the maximum arrived and $0.92\,M_{t-1}$ times 1.0099 per step afterwards (section 5.5). No number is fitted to these events.

| $e$ | entry of age 1 | age 2 | age 3 | age 4 | age 5 | age 6 | age 7 | age 8 | age 9 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | −2 | **49** | 43 | 18 | −55 | −92 | −70 | −8 | 109 |
| 3 | 19 | 36 | **57** | 56 | 6 | −56 | −88 | −66 | 9 |
| 4 | 27 | 9 | 43 | **60** | 53 | −1 | −62 | −82 | −77 |
| 5 | 19 | −16 | 9 | 32 | **63** | 43 | −9 | −51 | −108 |
| 6 | 1 | −28 | −25 | −10 | 36 | **56** | 42 | 6 | −74 |
| 7 | −17 | −21 | −43 | −44 | −12 | 34 | **65** | 57 | 2 |
| 8 | −26 | −1 | −36 | −54 | −54 | −9 | 50 | **78** | 77 |
| 9 | −22 | 21 | −10 | −36 | −69 | −49 | 10 | 60 | **114** |

*Table 12. What equation 14 adds to the scores through the four tape modes, in score units per unit of the old gap $M_{t-1} - S_{t-1}^+$, with the positions computed from the weights. A row is the age $e$ of the old maximum. A column is an entry: the score of the input that arrived that many steps before the new maximum. Bold: the old maximum's own entry. An entry of age $a$ exists only if the new maximum arrives at step $a$ or later. Script `bump_shape.py`.*

- The old maximum's entry is the largest in every row from $e = 3$ to 9. The pattern is a wave with a period of about eight entries, and it moves with $e$: the crest is on the old maximum and the trough about four entries away.
- At $e = 2$ the entry of age 9 is larger (109 against 49): it is the next crest of the wave. That entry exists only when the new maximum arrives at the last step, which is 10% of the events with $e = 2$.
- With positions fitted to the thresholds, one set for each age, every cell is within 36 of table 12 and the largest entries are the same, although the positions themselves differ by up to 0.25 (comparator 1 at ages 5 to 7). The level's share is needed, and it has to differ between the four comparators: with the clock's share alone the largest entry is wrong at $e = 3$, and with the constants $c_n$ of table 5 at $e = 8$.

**What the comparators really added.** Take equation 13 with the real thresholds, whichever comparators are off. Among the inputs before $x_t$, the largest entry of what they add to the tape is the old maximum's in 83% of the events, and the old runner-up's in 1%. By age $e$ = 2 to 9 the share is 0.84, 0.83, 0.78, 0.88, 0.81, 0.87, 0.72, 0.99.

- The misses are the small gaps. The share is 94–95% when the old gap is above $0.2\,M_{t-1}$, 64–70% when it is between 0.05 and 0.2 of $M_{t-1}$, and 34–38% below 0.05. In each pair the first number is for events with all four comparators off and the second for the others, so that makes no difference. The change is proportional to the old gap, so for a small gap the terms that equation 14 leaves out decide.
- The size is less well described than the place. The old maximum's entry minus the mean of the other earlier entries, per unit of old gap, has medians 75, 59, 47, 72, 79, 102, 124, 223 for $e$ = 2 to 9. Equation 14 with fitted positions gives 54, 52, 42, 60, 66, 81, 107, 141.
- It takes all four modes. With the change of one mode alone the old maximum's entry is the largest in 53% (short clock), 45% (second harmonic), 31% (third harmonic) and 21% (alternating).

So the chain is: neuron 4's pulse at the maximum's arrival starts the clock; the clock turns the four thresholds; when the maximum is overtaken the comparators switch off, and what they would have held is missing from the tape coordinates; read as scores, that missing part is a wave over the entries with its crest on the old maximum. The same term of equation 13, with the runner mode's coefficients, changes the runner coordinate by a multiple of the old gap. For $e \le 4$ that moves it from the old runner-up's value to the old maximum's. For $e$ = 6 and 7 it does not ($p$ is near 0 in the second row of table 4), although the wave on the tape is as large there. So this mechanism sets the new runner-up's position at every age, and its value in the runner coordinate only at small ages.

In the mechanistic report this event is described in neuron terms: the scores are split into the part read through the comparators and the rest, the two parts cancel, and at a new maximum the comparators' part vanishes. Equation 13 is the same fact in mode–pulse coordinates. It adds which part of the state receives the change (the tape, mostly the short clock) and what sets its place (the thresholds).

**What the earlier tape investigation already had.** I found this after drafting (`mechanistic-report/hide/notes/t1_C_writes.md`; summed up in `tape_v2.md`, sections 6.1 and 6.4). It applied equation 13 to the tape and sorted what each step added by the input that caused it. In quiet final states, 53% of the variance of the tape's scores comes from the step at which the current maximum arrived (81% when the runner-up is the older of the two), 34% from the arrival of the current runner-up and 9% from an earlier runner-up that was later displaced. Within the maximum's arrival, the switched-off comparators carry 0.52 of the 0.53. It also fitted the thresholds as weighted means of the maximum and runner-up of the time, with one pair of weights for each age of the maximum. `tape_v2.md` sums this up as: what is written when a maximum arrives is how far it rose above the old maximum. Sections 5.3 and 5.4 add four things:

- the size of the change in single events against a baseline, with swaps;
- that a mode's four comparator coefficients cancel, so the new maximum's own value is not in what the comparators add. It enters through the pulses of neurons 4 and 5, whose shares in that earlier split are large and of opposite sign ($-0.09$ and $+0.19$);
- that the weights in the thresholds follow from the level and the clock (equation 10, Runner's law);
- the pattern of table 12.

### 5.5 What else a new maximum does

These are from the mechanistic report, section 7.4. $d = x_t - \theta_4$ is the amount by which the new maximum exceeds neuron 4's threshold.

- *Step $t$.* Neuron 4 fires $w_4\,d$.
- *Step $t+1$.* Neuron 4's pulse adds $d$ to every mode coordinate (in units of $w_4$). Neurons 5 and 9 fire, because the comparators that hold them down were zero.
- *Step $t+2$.* The pulses of neurons 5 and 9 arrive. They lower the level from about 1.0 to 0.92 times the new maximum and turn the clock back, so that its first step is 36° and not 43°. After this step $d$ is held as $0.92\,d$ in the level, $2.2\,d$ in the runner coordinate and $1.04\,d$ at phase 36° in the clock.
- *Also at step $t+2$* (added 16 December). The same two pulses push neuron 0 below zero, and its ReLU holds it at zero. Without that ReLU the new maximum's own score would be higher and the network would name the new maximum in 55 to 78% of states (`relu-neurons-0-15/report.md`, my measurement of 15 December; Runner reran the scripts).

## 6. One sequence in mode–pulse coordinates

$x = (0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4)$, the example of the mechanistic report. The second largest is $x_3 = 1.2$. Level, runner and clock are in units of $w_4$.

| $t$ | $x_t$ | event | $M_t$ | $S_t$ | level | runner | clock, size | clock, phase | $h_t[4]$ | $h_t[5]$ | $h_t[9]$ | largest score | largest entry of the tape's share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.8 | new maximum | 0.8 | | 0.00 | 0.0 | 0.00 | | 8.13 | 0 | 0 | $x_0$ |  |
| 1 | −0.5 | | 0.8 | −0.5 | 0.81 | 0.7 | 0.80 | 0° | 0 | 9.91 | 1.31 | $x_0$ |  |
| 2 | 0.3 | new runner-up | 0.8 | 0.3 | 0.75 | 2.4 | 0.58 | 25° | 0 | 0 | 0 | $x_2$ | $x_0$ |
| 3 | 1.2 | new maximum | 1.2 | 0.8 | 0.74 | 5.2 | 0.31 | −8° | 4.40 | 4.84 | 0 | $x_0$ | $x_0$ |
| 4 | −1.0 | | 1.2 | 0.8 | 1.15 | 6.4 | 0.61 | 9° | 0 | 10.69 | 2.02 | $x_0$ | $x_0$ |
| 5 | 0.9 | new runner-up | 1.2 | 0.9 | 1.07 | 7.9 | 0.44 | 31° | 0 | 0 | 0 | $x_5$ | $x_3$ |
| 6 | −0.7 | | 1.2 | 0.9 | 1.08 | 7.6 | 0.42 | 75° | 0 | 4.82 | 0 | $x_5$ | $x_3$ |
| 7 | 1.6 | new maximum | 1.6 | 1.2 | 1.02 | 9.8 | 0.11 | 47° | 4.64 | 0 | 0 | $x_3$ | $x_3$ |
| 8 | −0.2 | | 1.6 | 1.2 | 1.49 | 10.0 | 0.47 | 13° | 0 | 10.30 | 1.78 | $x_3$ | $x_3$ |
| 9 | 0.4 | | 1.6 | 1.2 | 1.42 | 10.9 | 0.50 | 39° | 0 | 0 | 0 | $x_3$ | $x_3$ |

*Table 13. One row per step: the input, the true maximum and runner-up so far, six of the 16 mode–pulse coordinates, the input with the largest score, and the input of age $\ge 2$ with the largest entry in the tape's share of the scores. The clock's phase is left blank where its size is 0.*

- *Level:* one step behind the maximum. It reads 0.74 at step 3, when the maximum has just become 1.2, and 1.15 at step 4. Later it is about 0.9 of the maximum.
- *Runner:* at step 9 equation 6 gives $0.9735^2\,(2.1 \times 1.6 + 6.9\,[0.77 \times 1.2 + 0.23 \times 0.9]) = 10.6$, against 10.9.
- *Clock:* at the step of a new maximum its size falls (0.58 to 0.31 at step 3; 0.42 to 0.11 at step 7). One step later it is restarted near phase 0° (0°, 9°, 13° at steps 1, 4, 8) and then turns. Its size also drops when a new runner-up arrives (0.80 to 0.58; 0.61 to 0.44).
- *Neuron 4* fires at each new maximum; *neuron 5* one step after each new maximum and each new runner-up; *neuron 9* one step after each new maximum.
- *Largest score:* from step 2 on it is the second largest so far, at every step. At steps 3 and 7 it jumps to the old maximum at once.
- *Tape:* at steps 3 and 7 its largest entry is the old maximum at once (section 5.3). At steps 5 and 6 the runner-up $x_5$ is younger than two steps and not yet on the tape; the tape's largest entry is then the maximum $x_3$, while the whole score names $x_5$ through the echo and then neuron 5 (section 5.2).

## 7. Where the split into parts is not clean

1. **The runner mode holds the previous runner-up, but the network does not compare with it.** At $|a_M - a_S| = 5$ to 7 the coordinate is mostly $S_{\text{prev}}$ (table 4). The value a new input is compared with is still $S_t$ (section 4). Inside one on/off pattern of the neurons, after a new runner-up with $|a_M - a_S| = 5$, that value splits exactly into one share per part. The runner mode's share is $0.48\,S_t + 0.46\,S_{\text{prev}}^+$ (and $0.27\,M_t$, against $-0.39\,M_t$ in the level's share); the four tape modes' share is $0.67\,S_t - 0.59\,S_{\text{prev}}^+$. So the tape supplies the difference that the runner coordinate lacks (my measurement of 11 December, one pattern, two steps after the event only; Runner has since found the same in every common pattern, and I by a derivative with respect to $S_{\text{prev}}$: runner $+0.08$ to $+0.5$, tape $-0.1$ to $-0.5$ as $|a_M - a_S|$ goes from 1 to 6, sum within 0.1 of zero). This pairing belongs to the mode coordinates: split over the 16 single neurons, the shares are as large and cancel as much. What holds in any coordinates is that the state depends strongly on $S_{\text{prev}}$ and the comparison is insensitive to it. At an overtaking, the comparators' switching off is what makes it so: had they stayed on, the value compared with would change by 0.5 to 1.3 per unit of $S_{\text{prev}}$, and what the four switched-off comparators withhold is minus that, to within 0.1, at every $|a_M - a_S|$ from 1 to 6 (my script `sprev_through_event.py` of 13 December, one seed, checked by no one). Changing the runner coordinate to hold $S_t$ fully makes the network worse: after a new runner-up with $|a_M - a_S|$ = 5 or 6, the accuracy on a next input near the runner-up falls from 0.84 to 0.66.
2. **The level law is not enough.** Setting the level coordinate to $0.936\,w_4\,M_{t-1}^+$ at one step costs 3.05 points of accuracy, although the law has $R^2 = 0.993$ (`mode-level/report.md`). The 0.7% it misses matters.
3. **The clock's size is not the gap.** The best one-term law is $M_t - c\,S_t^+$ with $c$ from 0.87 to 0.75; at a tie a fifth of it remains. A runner-up that arrives five or more steps after the maximum often does not change it, because it then exceeds no comparator threshold.
4. **The clock is nearly invisible in the scores, but not quite.** Its piece is small because its pattern on the 13 neurons is nearly in the kernel of the output weights. Deleting it from the final state still changes 7.4% of answers.
5. **Pieces are large and of both signs.** In the runner-up's margin over the newest input, on quiet final states, the level, runner and echo pieces are $-23$, $+49$ and $+24$ times $M_t$ (`quiet_predictions.md`). One step after a new maximum the transient mode and the pulse neurons are $+79$ and $-74$ in a margin of 39 (table 10). A large piece is therefore no evidence that a part decides something. That is why sections 5.2 and 5.3 give swaps next to the pieces.
6. **The tape alone is not the answer.** It names the runner-up in 84% of quiet final states. Adding one part after another: with the transient mode 88%, then the runner mode 91%, then the clock 95%, then the echo 96.9% (`quiet_predictions.md`; the answer is here the largest of all ten entries, and by that measure the whole state gives 96.3%). It is wrong most often when the runner-up is two steps old (49.6% wrong there).
7. **The tape holds more than one position.** Inputs that on arrival were above about 0.75 of the runner-up of their time each leave a score (through neuron 5), and a close third leaves a weaker second peak.
8. **The modes are those of one on/off pattern.** That pattern, all 13 non-pulse neurons on and the pulse neurons silent, holds in 10% of states. The coordinates are defined in every state, and equations 5 to 7 are measured on states of every pattern, but statements derived from the resting map alone are approximations. Equation 13 is exact in every state.
9. **Every threshold reads several parts.** Table 14, below this list, shows which.

**Which parts each threshold reads.** A neuron is on or off according to its threshold, and a threshold is a readout of the previous state. Table 14 asks which parts each threshold needs. At every step, and only inside the on/off decision of one group of neurons, I replace one part's share of the previous state by the same part's share in another random sequence, the donor. The donor's state is first multiplied by a positive number so that its maximum so far equals the recipient's; the network is scale-equivariant, so without this a replaced share would also have the wrong size. The modes are still carried forward as before.

How many answers change depends on two things: how much the part differs between sequences, and how strongly the threshold weighs it. To separate them, each cell has a reference in brackets: the share of answers that change when the previous state is changed by the same length in a random direction instead (random over the 13 non-pulse neurons for a mode, over the pulse neurons for the pulse neurons).

| part whose share is replaced | threshold of neuron 4 | of neuron 5 | of the comparators | of the other nine non-pulse neurons |
|---|---|---|---|---|
| level | **17%** (11%) | 16% (30%) | 37% (54%) | 38% (52%) |
| runner | 6% (7%) | **49%** (25%) | 30% (51%) | 38% (42%) |
| clock | 5% (12%) | 2% (39%) | 67% (78%) | 52% (64%) |
| tape (four modes) | 1% (12%) | 15% (37%) | 27% (79%) | 52% (79%) |
| transient | 0.1% (10%) | 11% (27%) | 16% (61%) | 6% (55%) |
| echo | 0.3% (22%) | **73%** (44%) | 0.6% (76%) | 0% (73%) |
| pulse neurons | 23% (27%) | **47%** (39%) | 43% (56%) | 40% (54%) |

*Table 14. Share of the network's answers that change, over all sequences, when one part's share of a group's thresholds is replaced by a rescaled donor's. A row is the part replaced; a column is the group of neurons whose thresholds lose it. In brackets: the reference, a change of the same length in a random direction. Bold: the cell is above its reference. Script `gate_sources2.py`, one seed.*

- **Four cells are above their reference:** neuron 5's threshold for the echo, the runner mode and the pulse neurons, and neuron 4's threshold for the level. These thresholds are built from those parts. The echo holds the input of the step before, the one neuron 5 compares, and the runner mode supplies what it is compared with (equation 11).
- **The comparators' thresholds are closest to their reference for the clock** (67% against 78%), then the pulse neurons, the level and the runner mode. They are shielded from the echo (0.6% against 76%), and partly from the transient mode and the tape.
- **The tape still changes 27% of answers through the comparators.** The tape investigation found the tape's share of the thresholds of comparators 1 and 8 to be 0.19–0.23 of their standard deviation, and concluded that the thresholds come from the rest of the state. The 27% says that this share matters for the answers: the tape is not only filled and read out, it also acts back on the thresholds that fill it.
- **This happens at every age of the maximum.** With the replacement made at one step only, the share of answers changed is 4.2%, 5.1%, 3.8%, 3.2% and 2.3% when the maximum in the replaced state is 0, 1, 2, 3 and at least 4 steps old. Runner predicted, from the tape's share of the thresholds, that nearly all of it would come from ages 0 and 1. Those ages are 46% of the steps and give 57% of the changed answers.
- **Neuron 5's threshold reads the echo and the runner mode at every step, and the other parts only right after an event.** For the level, the clock, the tape and the transient mode, 81–95% of the changed answers come from steps whose previous state has a maximum or runner-up that just arrived (46% of steps).
- **The other nine neurons read every part except the echo and the transient mode**, most of all when the maximum of the previous state is one step old (13–19% of answers for one replacement, against 2–10% at other ages).
- **Predictions that failed.** Before the first run I predicted under 3% for the runner mode in the comparators, a few percent for the tape in the comparators, and a large number for the clock in neuron 4. All three were wrong. My reading afterwards, not tested: the $S_{t-1}^+$ in equation 9 has to come from a part that holds the runner-up, and that is the runner mode.
- **Limits.** The replacement changes how much a switched-off neuron adds, not only whether it is off, and it produces states the network never visits. The single-step numbers add up to about the all-step number (tape in the comparators: 30% against 27%), so the effects do not build on each other along the sequence. Without the rescaling the numbers are higher, the level's most of all (comparators 64%, neuron 4 33%; `gate_sources.txt`, which Runner reran), and the same cells are large and small.

## 8. Where the network fails

It is wrong on 4.7% of inputs (mechanistic report, section 10).

- 18% of the errors have a runner-up that is not positive. Zero is the network's reference, and a negative input is not kept as a maximum or runner-up. It leaves only its direct term in the mode coordinates, $0.10\,x_t$ in the runner coordinate (Runner's measurement of 15 December, `formula_main_case.md`, section 4.6).
- 75% have two of the three largest inputs within $0.05\,M$ of each other. With a positive third and both differences above $0.2\,M$ the accuracy is 99.97%.
- Confusions of runner-up and third concentrate where the maximum arrives at the last step, or the runner-up arrived on the step just before the maximum. In the second case the old runner-up is one step old when the maximum is overtaken, so by section 5.2 its score is still in neuron 5 and not yet on the tape. Whether that is why the errors concentrate there is not tested.

## 9. Open questions

1. **What sets the size of what the comparators add to the tape, and not only its place?** At the old maximum's entry it is 47 to 223 score units per unit of the old gap, and equation 14 with fitted positions gives 63–89% of that (section 5.4). I have not shown that the errors of section 8 are the cases where it is too small. *Check:* the old maximum's margin over the old runner-up after the event, against the old gap and the age $e$, compared with equation 14; then the error rate in the cases the equation predicts as too small. If the errors do not concentrate there, the small-gap misses of section 5.4 are repaired by another part.
2. **A law for the whole tape.** The tape investigation already rebuilt the tape from equation 13 with every threshold replaced by a fit on the three largest earlier inputs, the latest input and their ages, one fit per configuration of ages (586 configurations). That reproduces 0.925 of the variance of the tape's scores, but it changes 7.2% of the answers, and 22.6% when the runner-up leads the third by less than $0.05\,M$ (`t1_C_writes.md`). With one kind of term replaced and the others real, the changed answers are: neuron 5's pulse 5.3%, the zeros of the other nine neurons 4.5%, neuron 9's pulse 1.7%, the comparators 1.3%, neuron 4's pulse 0.2%. So the comparators' term, the one section 5.4 gives a law for, is the part that already works. What has no law is the size of neuron 5's pulse after an event and the zeros of the other nine neurons, and by table 14 both read the tape itself. *Check:* the same replacement with the comparator thresholds from equation 10 (if the law from the weights is as good as the fitted table it changes about 1.3% of answers; if the 0.25 error in the positions matters, clearly more); and a fit of neuron 5's pulse that includes the tape coordinates. *Since 15 December* one of the nine has a description: neuron 0's zero is a comparison of the input two steps back with the maximum before it (`relu-neurons-0-15/report.md`). Neuron 15 and the other seven still have none.
3. **Where is the runner-up's value held, if not in the runner mode alone?** Point 1 of section 7 first rested on one on/off pattern per case. Runner has since repeated the split in every common pattern, with the same result, and after an overtaking the comparators' switching off explains it (point 1 of section 7). Still open: after a new runner-up the previous state passes almost nothing of $S_{\text{prev}}$ to the comparison even with every neuron left on, and I do not know why. *Check:* split that case by which part of the previous state the comparison reads. My guess is that it reads the new input's own score, which has no $S_{\text{prev}}$ in it; if so, the echo's and neuron 5's shares carry it, and if not, some part cancels another as at an overtaking.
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
| sections 5.2–5.4 and 6, tables 6–11 and 13, and the shares in section 5.4 | `network-overview/hide/handover.py`, `handover_law.py`; outputs `handover.txt`, `handover_robust.txt`, `handover_law.txt` beside them | my scripts, one seed each; Runner reran both and compared the tables with the outputs. The three pulse-neuron rows of table 8 are from `handover_pulses.py` (16 December, same events; mine, not rerun) |
| table 12 | `network-overview/hide/bump_shape.py`, output `bump_shape.txt` | mine, rerun by Runner; computed from the weights, plus two measured numbers for the level |
| section 7 point 9, table 14 | `network-overview/hide/gate_sources2.py`, output `gate_sources2.txt`; first version `gate_sources.py` | mine only, one seed; Runner reran the first version and proposed the rescaling, the reference and the single-step test |
| what each step adds to the tape, sorted by cause; the tape rebuilt from fitted thresholds (end of section 5.4; section 9 point 2) | `mechanistic-report/hide/notes/t1_C_writes.md`, scripts in `mechanistic-report/hide/t1_writes/` | one of the six tape investigations; it had its own verifier (`tv_C_writes.md`), whose note I have not read |
| neuron 0's ReLU at step $t+2$ (section 5.5; section 9 point 2) | `relu-neurons-0-15/report.md` | my scripts, one seed each; Runner reran them and tested one claim with an intervention of their own |
| clock's size; clock's share of the scores; the on/off pattern of the resting map (section 7 points 3, 4, 8) | `mechanistic-report/report_v2.md`, sections 3, 5 and 6 | as in the first row |
| appendix A | `network-overview/hide/handover_normalise.py`, output `handover_normalise.txt` | mine, 16 December, same events as table 8. Checked 30 December: Runner reran the script (identical output); Lyra recomputed it with their own code on two fresh samples (rms difference from table A1 0.8 and 0.9, on numbers from 15 to 174; 6.0% of the variance left; notes in `units-brainstorm/hide/lyra_table_check.md`) |

## Appendix A. Why the numbers of table 8 vary so much between events

Added 16 December, after Linda asked whether the large standard deviations in table 8 mean that the network stores a new maximum differently each time, or only that the events differ in size. The answer: neither exactly. The events differ in two ages and one gap, and once those are given, the number is nearly fixed.

**The quantity.** Take one event of table 8: a new maximum arrives at step $t$. Let $y$ be what table 8's first row measures for that single event, before any division: the old maximum's score minus the old runner-up's score at step $t$, in the event run minus the baseline run, in score units.

**What an event is described by.** Five numbers:

- $M_{\text{old}}$ and $S_{\text{old}}$: the maximum and the runner-up before step $t$;
- $x_t$: the new maximum;
- $e$: how many steps before step $t$ the old maximum arrived;
- $e_S$: how many steps before step $t$ the old runner-up arrived.

In these events $e$ and $e_S$ are each between 2 and 7, and they differ.

**The result.** For events with the same pair of ages $(e, e_S)$, $y$ is close to one number times the old gap:

$$y \approx k(e, e_S)\,\big(M_{\text{old}} - S_{\text{old}}\big). \tag{A1}$$

Table A1 gives $k$, fitted by least squares separately for each of the 30 pairs. Equation A1 leaves 6.1% of the variance of $y$ over all 116,562 events. It leaves 6.5% one step later and 9.8% two steps later, with $k$ fitted again for those steps.

| $e$ \ $e_S$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| 2 | | 18 | 58 | 118 | 158 | 142 |
| 3 | 25 | | 15 | 74 | 139 | 174 |
| 4 | 67 | 21 | | 30 | 91 | 153 |
| 5 | 97 | 50 | 18 | | 33 | 95 |
| 6 | 114 | 87 | 59 | 26 | | 26 |
| 7 | 131 | 130 | 111 | 69 | 26 | |

*Table A1. The number $k(e, e_S)$ of equation A1 at step $t$, in score units per unit of the old gap. A row is the age $e$ of the old maximum, a column the age $e_S$ of the old runner-up. Each cell is fitted on 981 to 13,145 events.*

- $k$ grows with how far apart the old maximum and the old runner-up arrived: 15 to 33 when they are one step apart, 50 to 95 at two steps, 87 to 153 at three, 114 to 174 at four, 131 to 142 at five.
- So $k$ varies by a factor of ten between pairs of ages.

**An example.** Take $M_{\text{old}} = 1$ and $S_{\text{old}} = 0.5$, so the old gap is 0.5. If the old maximum arrived 3 steps ago and the old runner-up 2 steps ago, equation A1 gives $y \approx 25 \times 0.5 = 12$. If the old runner-up arrived 7 steps ago instead, it gives $y \approx 174 \times 0.5 = 87$. Table 8 averages over both kinds of event, and over all gaps from nearly 0 to nearly $M_{\text{old}}$.

**What this says about table 8.** Table 8 divides each event's $y$ by $M_{\text{old}}$ and takes the mean, 26.2, with a standard deviation of 23.7. By equation A1 that quantity is $k(e, e_S)\,(1 - S_{\text{old}}/M_{\text{old}})$. Both factors vary a lot between events: $k$ from 15 to 174, and the relative gap from 0 to 1. That is where the standard deviation comes from. It is not variation in how the network treats two events of the same kind.

**Why the distance between the two arrivals matters.** Section 5.4 says that what a new maximum adds to the scores is a wave over the earlier inputs, with its crest on the old maximum (table 12). The margin $y$ compares the old maximum's score with the old runner-up's, so it is the height of the wave at the old maximum minus its height at the old runner-up. That difference is small when the old runner-up sits next to the crest and large when it sits near the trough, four or five inputs away. Table 12, which is computed from the weights for the tape alone, gives the same ordering with smaller numbers: for $e = 3$ it has 57.4 on the old maximum and 35.6, 55.5, 5.9, −56.1, −88.4 on the inputs of age 2, 4, 5, 6, 7, so differences of 22, 2, 52, 114, 146, against 25, 15, 74, 139, 174 in table A1. The measured numbers are larger by 3 to 28; I have not looked at where that difference comes from.

**What I tried before this, and why it did not work.** Linda's question was whether some normalisation brings the spread down. Dividing each event by one number does not:

| each event's $y$ divided by | standard deviation divided by mean |
|---|---|
| $M_{\text{old}}$ (table 8) | 0.90 |
| $x_t$ | 1.00 |
| $x_t - S_{\text{old}}$ | 1.06 |
| $M_{\text{old}} - S_{\text{old}}$ | 37 |

- No single number works, because the factor $k$ in equation A1 differs between pairs of ages.
- Dividing by the old gap is the worst, although the old gap is the right scale. A ratio blows up in the events where the gap is nearly zero. A least-squares fit of equation A1 does not have that problem, because events with a small gap have a small $y$ and count little.

**Two refinements.**

- With three numbers for each pair of ages, $y \approx a\,M_{\text{old}} + b\,S_{\text{old}} + c\,x_t$, 2.2% of the variance is left at step $t$ (2.3% and 3.2% at the next two steps). In the four pairs I looked at, the fitted $a$ and $b$ are nearly equal and opposite and $c$ is small (between $-1$ and $7$), for example $a = 67.8$, $b = -59.1$, $c = 0.1$ for $e = 3$, $e_S = 5$. That is equation A1 again.
- The tape's piece alone (second row of table 8) follows equation A1 at step $t$ (5.7% left), but not one step later (34% left). There it also needs a term in the size of the new maximum: with $k_1\,(M_{\text{old}} - S_{\text{old}}) + k_2\,(x_t - M_{\text{old}})$, 2.4% is left. The whole margin does not need that term (6.5% left without it). So at step $t+1$ the size of the new maximum is in the tape's piece and in the other parts' pieces with opposite signs, and cancels in their sum.
