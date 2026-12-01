# A formula for the runner coordinate from $M_{t-1}$, $S_t$ and their ages

2026-11-25. Follows `report.md` (same folder), which defines the runner coordinate and measured how much of it these four quantities fix. Scripts and outputs are in `hide/formula/`, the reports of the search agents and of the reviewers in `hide/notes/` (section 9).

## 1. Result

**Notation used in this section** (section 2 has the details).

- $M_{t-1}$ is the largest of $x_0..x_{t-1}$, and $S_t$ the second largest of $x_0..x_t$, the *runner-up*.
- $\zeta_{\text{runner}}$ is the runner coordinate of `report.md`: the coordinate of the *runner mode*, a mode of the network with eigenvalue 0.9735. It is in units of $w_4 = 10.157$, the input weight of neuron 4.
- An input that arrived $a$ steps before the current step $t$ has *age* $a$. $a_M$ is the age of $M_{t-1}$ and $a_S$ that of $S_t$. (In `report_v2.md`, $a_M$ is the age of $M_t$, the largest of $x_0..x_t$; it differs from this $a_M$ only when $x_t$ is a new maximum, where it is 0.)
- $M_{t-1}^+ = \max(M_{t-1}, 0)$ and $S_t^+ = \max(S_t, 0)$. $\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise.
- The *clock* is the mode of the network whose coordinate turns by about 43° per step while a maximum stands.
- The *comparators* are neurons 1, 6, 7, 8. An input above a comparator's threshold switches it off; the change of $\zeta_{\text{runner}}$ that this causes is the comparators' *write*.
- The *event* is the arrival of the newer of the two inputs that hold $M_{t-1}$ and $S_t$. When $S_t = M_{t-1}$, $x_t$ is a new maximum that overtook the old maximum, the two values are held by the same input, and $a_S = a_M$; then the event is the arrival of $x_t$.
- $e$ is the age of the older input at the event: $e = |a_S - a_M|$, and $e = a_M$ when $a_S = a_M$.
- Off the diagonal ($a_S \neq a_M$), $a_{\text{new}} = \min(a_S, a_M)$ is the age of the newer input: the number of steps since the event.

**Question.** Estimate $\zeta_{\text{runner}}$ from four quantities only: $M_{t-1}$, $S_t$, $a_M$ and $a_S$. First from the two values, then with a correction from the two ages, where you expected a term like $\cos(42.75°\,(a - a_M))$, with $a$ the age of the runner-up and $a_M$ that of the maximum.

**1. From the two values alone** (3 fitted numbers):

$$\zeta_{\text{runner}} \approx 1.63\,M_{t-1}^+ + 5.67\,S_t^+ \quad (S_t < M_{t-1}), \qquad \zeta_{\text{runner}} \approx 6.17\,M_{t-1}^+ \quad (S_t = M_{t-1}). \tag{1}$$

This leaves 9.9% of the variance of $\zeta_{\text{runner}}$; the best possible function of the two values leaves 9.8%.

Without the special case $S_t = M_{t-1}$ (where $x_t$ is a new maximum), the best formula of this form is

$$\zeta_{\text{runner}} \approx 1.77\,M_{t-1}^+ + 5.31\,S_t^+ , \tag{1'}$$

which leaves 10.6%.

**2. With the two ages** (5 fitted numbers: 1.93, 5.04, 5.65, 1.59 and 1.17, of which 1.59 and 1.17 appear twice; 42.75°, 2.84 and 0.9735 are not fitted, section 5.2). If $x_t$ is a new maximum ($a_S = a_M$):

$$\zeta_{\text{runner}} \approx \big(5.65 + 1.59\cos(42.75°\,(a_M - 2.84))\big)\,M_{t-1}^+ . \tag{2}$$

Otherwise:

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& 0.9735^{\max(a_{\text{new}} - 2,\,0)}\Big(1.93\,M_{t-1}^+ + \big(5.04 + 1.59\cos(42.75°\,(e - 2.84)) + 1.17\,\mathbf 1[e = 1]\big)\,S_t^+\Big) \\ &- 1.17\,\big(\mathbf 1[a_M = 1]\,M_{t-1}^+ + \mathbf 1[a_S \le 1]\,S_t^+\big).\end{aligned} \tag{3}$$

This leaves 4.0% of the variance; the best possible function of the four quantities leaves 3.5%. Scale-free, that is for the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_t > 0.2$ (section 3), it leaves 22.0% of the ratio's variance, against 46.2% for the formula of the two values and 18.4% for the best possible function.

**3. Your guess has the right frequency and, up to the sign, the right variable, but it lacks a phase.**

- The frequency is the clock's. Inside the formula above a free frequency comes out at 42.5° (any value from 40° to 45° costs at most 0.02 points). The search agents' formulas that treat $e = 1$ separately give 42.15° to 43.13°; formulas that do not prefer 33° to 38° (section 5.1).
- The variable. The cosine is even, so off the diagonal $\cos(42.75°\,(a_S - a_M)) = \cos(42.75°\,e)$. With $a_M$ read as the age of $M_t$, as in `report_v2.md`, this holds on the diagonal too.
- The phase is missing. As written, the term peaks at $e = 0$ and explains almost nothing: 9.90% left against 9.93%, and inside the formula above, with its cosine replaced by yours, 6.90% against 7.12% with no cosine at all. The coefficient of $S_t^+$ is largest when the older input was about 2.8 steps old at the event.
- Once there is a phase, the sign has to go. Inside the formula, a free phase on $a_S - a_M$ leaves 6.72%, a free phase on $e$ 4.02%. A runner-up that arrived after the maximum and an old maximum that was overtaken depend on $e$ in the same way: their fitted peaks are at $e = 2.82$ and $2.74$ (on the diagonal 2.83).
- It fits best on the coefficient of $S_t^+$: $5.04 + 1.59\cos(\dots) = 5.04\,\big(1 + 0.32\cos(\dots)\big)$. As a factor on the whole formula it leaves 4.22% instead of 4.03%.

**4. What the cosine stands for.** It says whether the event replaced the *old runner-up*, the runner-up just before the event, in the coordinate. With the old runner-up added to the fit (it is not one of the four quantities), for pairs whose inputs are both at least two steps old: the coefficient of $S_t^+$ is 5.7–6.4 and that of the old runner-up 0.3–0.6 when the older input was 1–3 steps old at the event, but 0.6–1.9 and 3.8–5.2 when it was 6–7 steps old. The coordinate holds a mixture of the new and the old runner-up, and the clock phase at the event sets the share of the new one (section 7). A formula in $M_{t-1}$ and $S_t$ alone sees this as a clock factor on $S_t$.

**5. The other three age terms are timing.**

- Neuron 5 writes an input into the coordinate two steps after it arrives, so the coefficient of an input that is at most one step old is about 1.17 lower.
- Two steps after the event the writes for the pair are complete; after that nothing more is written, and the coordinate decays by the eigenvalue of the runner mode, 0.9735 per step.
- When the two inputs arrived on consecutive steps ($e = 1$), neuron 4's pulse, not the clock, sets the comparators' thresholds at the second arrival, and the write is close to the cosine's peak.

Both formulas were scored on 200,000 test states that no fit used, and on a second set of 200,000 that no fit or choice of a formula used: the formula with the ages leaves 4.03% and 3.97%, the formula of the two values 9.93% and 9.85%. Four searches with different methods, which started from my definition of $e$, arrived at nearly the same structure (section 8).

## 2. Definitions

- The network, $\zeta_{\text{runner}}$ and the population are those of `report.md`, section 2. In short: a *state* is an input sequence together with a step $t$; inputs are iid $\mathcal N(0,1)$; $t$ is uniform on $2..9$. $h_t$ is the state of the 16 neurons after step $t$ and $W = W_{hh}$ the recurrent weights. $\zeta_{\text{runner}} = \ell_{\text{runner}}^\top h_t[\bar{\mathrm P}]$, where $\bar{\mathrm P}$ is the set of the 13 neurons other than the pulse neurons 4, 5, 9 and $\ell_{\text{runner}}$ is the left eigenvector of the runner mode (eigenvalue 0.9735) of the resting map $W[\bar{\mathrm P}, \bar{\mathrm P}]$. Its variance over the population is 16.48. $C = \{1, 6, 7, 8\}$ is the set of the comparators.
- $M_{t-1}$, $S_t$, $a_M$ ($1..t$) and $a_S$ ($0..t$) are as in section 1.
- The three configurations, all fixed by the two ages (shares in the population):

  | configuration | ages | what happened | share of states |
  |---|---|---|---|
  | $x_t$ a new maximum | $a_S = a_M$ | $x_t$ overtook $M_{t-1}$, which is now $S_t$ | 17.9% |
  | runner-up after the maximum | $a_S < a_M$ | $S_t$ arrived after $M_{t-1}$; with $a_S = 0$, $x_t$ is a new runner-up | 50.0% (17.9% of all states with $a_S = 0$) |
  | runner-up before the maximum | $a_S > a_M$ | $S_t$ is the old maximum, which $M_{t-1}$ overtook | 32.1% |

- The event, $e$ and $a_{\text{new}}$ are as in section 1. Put differently, $e$ is the age that the maximum of the time had when the current pair was formed: the age of $M_{t-1}$ when the runner-up arrived, or the age of the old maximum when it was overtaken. With the age of $M_t$ in place of $a_M$ (0 at a new maximum), $e$ is the absolute difference of the two ages in all three configurations.
- The *clock* is the mode of the resting map with eigenvalue $0.951\exp(i\,42.75°)$ (`report_v2.md`, section 2.4). Its coordinate $z$ is a complex number. At age 1, 2, 3 of the maximum its phase is 0°, 36°, 79°, and it grows by about 43° per step after that (`report_v2.md`, section 5).

## 3. How a formula is scored

The best possible prediction of $\zeta_{\text{runner}}$ from the four quantities $q$ is $\mathrm E[\zeta_{\text{runner}} \mid q]$. For each of 200,000 test states (seed 2), 32 fresh states were drawn exactly from the population given its $q$ (the method of `report.md`, section 3). Their mean estimates $\mathrm E[\zeta_{\text{runner}} \mid q]$, and their variance the part that no formula can explain. For a formula $f$:

- the *lack of fit* is the mean of $(\text{group mean} - f(q))^2 - (\text{group variance})/32$, an unbiased estimate of $\mathrm E\big[(\mathrm E[\zeta_{\text{runner}} \mid q] - f(q))^2\big]$;
- the *variance left* is (mean group variance + lack of fit) divided by 16.48. For the best possible function it is 3.49%.

The *scale-free* measure does the same for the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_t > 0.2$ (then $M_{t-1} \ge 0.2$), with the formula's prediction divided by $M_{t-1}$. For smaller values the ratio has heavy tails, because $\zeta_{\text{runner}}$ does not go to 0 with $M_{t-1}$. The best possible function leaves 18.4% of the ratio's variance.

All fits used other states (seeds 1, 3, 4, 6, 11 and others). A second test set (seed 5) was built before the searches started; none of them used it for fitting or for choosing a formula, and two of them scored their final formulas on it. On it every variance left is 0.04 to 0.09 points lower (best possible 3.45%) and every scale-free number 0.3 to 0.7 points lower (best possible 18.1%); the order of the formulas is the same.

## 4. The formula of the two values

$$\zeta_{\text{runner}} \approx 1.63\,M_{t-1}^+ + 5.67\,S_t^+ \quad (S_t < M_{t-1}), \qquad \zeta_{\text{runner}} \approx 6.17\,M_{t-1}^+ \quad (S_t = M_{t-1}). \tag{1}$$

- $S_t = M_{t-1}$ exactly when $x_t$ is a new maximum ($a_S = a_M$), so the two cases are visible from the values.
- It leaves 9.93% (second test set 9.85%). The best possible function of the two values leaves 9.78% (`hide/formula/rev_numbers/r1_bench.txt`).
- Negative parts and a constant lower it to 9.85%. Almost all of that comes from the constant (the negative parts alone give 0.03 points), and a constant breaks the scaling of the network (section 6). (A reviewer's refit, `hide/formula/rev_numbers/r2_fits.txt`.)
- One formula for all states, $1.77\,M_{t-1}^+ + 5.31\,S_t^+$, leaves 10.6%.

## 5. The formula with the ages

### 5.1 Your form, step by step

In the first six rows, $\zeta_{\text{runner}}$ is a constant times $M_{t-1}^+$ plus $B\,S_t^+$ off the diagonal, with $B$ as listed, and a constant times $M_{t-1}^+$ on the diagonal unless the row says otherwise. They were fitted on seed 1 and scored on the test set. The last row is the formula of section 1 with its numbers as printed.

| model | $B$ | fitted numbers | variance left | scale-free |
|---|---|---|---|---|
| the two values | $b$ | 3 | 9.93% | 46.2% |
| your form as written, which off the diagonal is $\cos(42.75°\,e)$ | $b + k\cos(42.75°\,(a_S - a_M))$ | 4 | 9.90% | 46.1% |
| the signed difference with a phase | $b + k_1\cos(42.75°\,(a_S - a_M)) + k_2\sin(42.75°\,(a_S - a_M))$ | 5 | 9.90% | 46.1% |
| $e$ with a phase | $b + k_1\cos(42.75°\,e) + k_2\sin(42.75°\,e)$ | 5 | 7.57% | 38.2% |
| the same, and the diagonal's coefficient with cos and sin of $42.75°\,a_M$ | as above | 7 | 6.63% | 30.3% |
| for comparison: the signed difference with a phase, and the diagonal's coefficient with cos and sin of $42.75°\,a_M$ | as in row 3 | 7 | 8.96% | 38.2% |
| the formula of section 1 | | 5 | 4.03% | 22.0% |

Rows 4 and 6 are from the sceptical reviewer's script (`hide/formula/rev_sceptic/sc_literal.txt`), the others from `hide/formula/user_form.txt` and `formula_final.txt`.

- Once there is a phase, $e$ in place of the signed difference gains 2.3 points, and the diagonal's cosine another 0.9.
- Inside the formula of section 1, with its other terms kept and all numbers refitted (the reviewer's `sc_literal.txt`): with no cosine it leaves 7.12%, with your cosine as written 6.90%, with a free phase on $a_S - a_M$ 6.72%, with a free phase on $e$ 4.02% (peak at $e = 2.79$), and with the formula's cosine off the diagonal only and a constant on it 4.92%.
- The cosine as a factor on the whole formula instead of on the coefficient of $S_t^+$ leaves 4.22% against 4.03% (a reviewer's refit, `rev_numbers/r2_fits.txt`). Three of the search agents found the same on their own validation sets: 4.21% against 3.93% at 7 fitted numbers (`search_factor.md`; on the test set 4.23% against 3.97%, `factor/f18_factor_vs_term.txt`), 4.66% against 4.53% (`search_harm.md`), 7.32% against 7.22% (`search_sparse.md`).
- The frequency and the peak depend on the case $e = 1$. Where $e = 1$ is treated separately (a term on the coefficient of $S_t^+$, or a plateau), the fitted frequency is 42.15° to 43.13° and the peak 2.8. Where it is not, a free frequency comes out at 33° to 38° and the peak near $e = 2.1$ to 2.3: the states with $e = 1$ lie above the cosine and pull it towards them (the reviewer's `sc_phase.txt`: adding only the bump moves the peak of row 5 from 2.34 to 2.81). Exceptions: the harmonic agent's H7, whose $e = 1$ term is on $M_{t-1}^+$ only, 40.7°; and the sparse search's readable sets, which have no $e = 1$ term, 40.0° to 41.5° with 8 to 12 terms and 42.0°, 42.5° with 16, 20 terms (the agents' notes).

### 5.2 The terms and where they come from

The five fitted numbers are the mechanistic agent's (fitted on seed 3); a reviewer's refit on seed 1 gives 1.933, 5.032, 5.645, 1.594 and 1.171. 0.9735 is the eigenvalue of the runner mode and 42.75° the angle of the clock's eigenvalue $0.951\exp(i\,42.75°)$. 2.84 follows from the weights together with the clock's measured phase at age 2 (36°).

- **The stored pair**, $1.93\,M_{t-1}^+ + 5.04\,S_t^+$, is the coordinate once the writes of the event are complete (fitted).
- **The cosine: derived at an overtaking, measured at a new runner-up.**
  - At the event the input switches off the comparators whose thresholds lie below it, and the coordinate receives minus their pre-activations (the update rule, `report_v2.md`, section 7).
  - At an overtaking (the configuration "before" and the diagonal) all four comparators are off in 70% to 98% of the events. The clock's share of their pre-activations then gives the write $-2\,\mathrm{Re}(\lambda_{\text{clock}}\,z\,\kappa_C)$, where $z$ is the clock coordinate before the step, $\lambda_{\text{clock}}$ its eigenvalue, $r_{\text{clock}}$ its mode pattern, and $\kappa_C = \sum_{n \in C} \ell_{\text{runner}}[n]\,r_{\text{clock}}[n] = 2.34\exp(i\,108.2°)$, summed over the comparators.
  - This write is largest when the phase of $\lambda_{\text{clock}} z$ is $180° - 108.2° = 71.8°$. That phase is 42.8° when the older input is 2 steps old at the event and 78.8° when it is 3 steps old (the clock's first step is 36°). A cosine that turns by 42.75° per step and has the right phase at $e = 3$ peaks at $e = 3 - (78.8° - 71.8°)/42.75° = 2.84$. A free phase in the formula puts the peak at 2.79 to 2.80 (4.02% instead of 4.03%).
  - The sceptical reviewer measured the exact write at overtakings (`rev_sceptic/sc_events.txt`, `sc_phase.txt`): per unit of the gap at the event it is $0.57 + 4.44\cos(42.75°\,(e - 2.80))$ for $e = 2..8$.
  - At a new runner-up (the configuration "after", half of all states) the derivation does not apply. The four comparators are never off together: on average 0.5 to 1.4 of them are, and neuron 7 never is while the maximum is at most 3 steps old. The write is partial. Regressed for each $e$ on $M_{t-1}^+$, $S_{t-1}^+$ and $x_t^+$ (here $x_t = S_t$), its coefficient on $x_t^+$ is $1.55 + 3.23\cos(42.75°\,(e - 2.75))$ for $e = 2..8$ (the same reviewer). Its peak is at nearly the same $e$, but that is measured, not derived from $\kappa_C$.
- **The size of the cosine**, 1.59, is fitted. The exact write at the event is close to a multiple of $S_t^+$ minus the old runner-up (the reviewer's regressions in `sc_events.txt`):
  - at $e = 1$–3: 4.3–5.0 times at an overtaking and 3.9–4.9 times at a new runner-up (the coefficient of $S_t^+$; that of the old runner-up is −4.2 to −4.8 and −3.6 to −4.4);
  - at $e = 6$–7: −2 to −3 times at an overtaking, and $-1.4\,S_t^+ + 0.9$ times the old runner-up at a new runner-up;
  - $M_{t-1}$ at a new runner-up and the new maximum's own value at an overtaking enter with only −0.4 to +0.4.

  So the cosine belongs on $S_t^+$. Its other half, on the old runner-up, cannot be written with the four quantities (section 7).
- **The step for young inputs**, 1.17.
  - Neuron 5 fires one step after a new maximum, a new runner-up or an input just below the runner-up, and its pulse enters the coordinate one step later (coefficient 1.72 in the update rule). So an input at most one step old is not yet completely written.
  - Fitted separately, the step is 1.1 for the maximum ($a_M = 1$) and 1.25 for a runner-up that arrived after it ($a_S \le 1$); sharing one number costs 0.01 points (`rev_numbers/r2_fits.txt`).
  - The mechanistic agent's split by source (`mech/m12_sources.txt`) gives 1.25 for the maximum (neuron 5: +2.11; the clipped wave neurons: −0.78; neuron 9 and the input: −0.09) and 1.23 for the runner-up (neuron 5: +1.10; the clipped wave neurons: +0.10; the rest: +0.03). The parts differ, and the agent calls the equal totals a coincidence. I did not check this split.
- **$e = 1$.**
  - When the two inputs arrived on consecutive steps, the comparator thresholds at the second arrival are set by neuron 4's pulse (the *launch*, `report_v2.md`, section 4.3), not by the clock.
  - From the weights, the launch writes $-\ell_{\text{runner}}[C]^\top W[C,4] = 4.42$ per unit of neuron 4's pulse, against $2\,\lvert\lambda_{\text{clock}}\kappa_C\rvert = 4.45$ per unit of clock radius for the clock's write at its best phase (the agent; recomputed by a reviewer).
  - Measured at overtakings with $e = 1$, the write is 4.27 per unit of gap, 0.86 of its value at $e = 3$. So at $e = 1$ the write is near the cosine's peak, where the cosine alone gives $\cos(42.75°\,(1 - 2.84)) = 0.20$.
  - The bump $1.17\,\mathbf 1[e = 1]$ makes up most of the difference ($1.59\,(1 - 0.197) = 1.28$ would make up all of it). Fitted freely it is 1.22 to 1.24, so the formula uses one number for the bump and the young step.
- **The decay.**
  - Two steps after the event the writes for the pair are complete; after that nothing more is written, and the coordinate decays by the runner eigenvalue: $0.9735^{\max(a_{\text{new}} - 2,\,0)}$.
  - The best rate inside the formula is 0.975; without any decay the formula leaves 4.28% instead of 4.03% (`rev_numbers/r2_fits.txt`).
  - On pairs unchanged for three steps or more, $\zeta_{\text{runner}}(t) - 0.9735\,\zeta_{\text{runner}}(t-1)$ has mean −0.015 and standard deviation 0.165, against a mean $\zeta_{\text{runner}}$ of 7.7 (`rev_sceptic/sc_misc.txt`).
- **A new maximum** ($a_S = a_M$).
  - Before the step the coordinate holds the old pair: $M_{t-1}$, which is now $S_t$, and the old runner-up $S_{t-1}$. The comparators' write of the overtaking moves weight between the two, with the same cosine and $e = a_M$.
  - With $S_{t-1}$ in the fit, the coefficients are 7.0 on $M_{t-1}^+$ and 1.0 on $S_{t-1}^+$ at $a_M = 3$, but −1.6 and 8.4 at $a_M = 7$ (section 7).
  - The new maximum's own value does not enter (`report.md`, section 5: $M_t$ is not needed). The level 5.65 has to be fitted separately, because $S_{t-1}$ is not among the four quantities.
  - The diagonal formula has neither the young step nor the $e = 1$ bump. According to the agent's split by source, at $a_M = 1$ the two cancel: neuron 5 writes 1.18 there, against 2.8 for older maxima, while the comparators' write is already near its peak (`search_mech.md`, part C).

The mechanistic agent built the formula up step by step on its validation set (`mech/m11_variants.txt`); a reviewer refitted each step on seed 1 and scored it on the test set (`rev_numbers/r2_fits.txt`):

| model | validation (agent) | test set (reviewer's refit) |
|---|---|---|
| the two values | 9.85% | 9.93% |
| with the cosine, no decay | 7.19% | 7.23% |
| with the decay and the young step (the same step also at $e = 1$), no cosine | 7.06% | 7.12% |
| with the cosine, the decay and the young step, no $e = 1$ bump | 5.07% | 5.12% |
| the formula of section 1 | 3.99% | 4.03% |
| the same without the decay | 4.24% | 4.28% |

### 5.3 How well it fits

Variance left on the test set, as a share of the total variance, per configuration; the four entries add up to the total (`formula_final.txt`).

| | all states | $x_t$ a new maximum | $x_t$ a new runner-up ($a_S = 0$) | runner-up after ($0 < a_S < a_M$) | runner-up before ($a_S > a_M$) |
|---|---|---|---|---|---|
| best possible | 3.49% | 1.06% | 0.89% | 0.73% | 0.81% |
| the formula with the ages | 4.03% | 1.14% | 1.02% | 0.92% | 0.94% |
| the formula of the two values | 9.93% | 2.05% | 2.27% | 2.33% | 3.28% |

On the second test set the formula leaves 3.97% (best possible 3.45%). Scale-free: 22.0% (second set 21.6%), best possible 18.4% (18.1%). The formula closes 92% of the gap between the formula of the two values and the best possible function, and 87% in the scale-free measure.

### 5.4 The coefficient of $S_t^+$ by $e$: free fits against the formula

For each value of $e$ a free coefficient of $S_t^+$ was fitted on states of seed 11, with the formula's coefficient of $M_{t-1}^+$ and its young step kept; on the diagonal the coefficient is that of $M_{t-1}^+$. For each group, the row "free" gives these coefficients and the row "formula" those of the formula.

| group | fit | $e$ = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| runner-up after, $a_{\text{new}} \ge 2$ | free | 6.58 | 6.50 | 6.40 | 5.98 | 5.06 | 4.52 | 4.33 | | |
| | formula | 6.52 | 6.33 | 6.62 | 6.07 | 4.98 | 3.91 | 3.45 | | |
| runner-up before, $a_{\text{new}} \ge 2$ | free | 6.45 | 6.55 | 6.52 | 5.81 | 4.56 | 3.58 | 3.45 | | |
| | formula | 6.52 | 6.33 | 6.62 | 6.07 | 4.98 | 3.91 | 3.45 | | |
| $x_t$ a new runner-up ($a_S = 0$) | free | 5.20 | 4.75 | 5.31 | 4.99 | 3.72 | 2.98 | 2.89 | 3.04 | 3.42 |
| | formula | 5.35 | 5.16 | 5.45 | 4.90 | 3.81 | 2.74 | 2.28 | 2.66 | 3.69 |
| runner-up after, $a_S = 1$ | free | 5.50 | 4.73 | 5.41 | 4.97 | 3.68 | 2.92 | 2.85 | 3.02 | |
| | formula | 5.35 | 5.16 | 5.45 | 4.90 | 3.81 | 2.74 | 2.28 | 2.66 | |
| runner-up before, $a_M = 1$ | free | 6.88 | 6.42 | 6.91 | 6.30 | 4.90 | 3.47 | 3.03 | 3.53 | |
| | formula | 6.52 | 6.33 | 6.62 | 6.07 | 4.98 | 3.91 | 3.45 | 3.83 | |
| $x_t$ a new maximum | free | 5.98 | 7.07 | 7.46 | 6.83 | 5.42 | 4.05 | 3.58 | 4.05 | 5.06 |
| | formula | 5.96 | 6.94 | 7.23 | 6.68 | 5.59 | 4.52 | 4.06 | 4.44 | 5.47 |

- The free values have the shape of the formula in every group: high at $e = 1..4$, lowest at $e = 6..7$, and rising again at $e = 8, 9$, where the clock comes round (its period is $360°/42.75° = 8.4$ steps).
- The formula's cosine is too deep for a runner-up that arrived after the maximum (3.45 against 4.33 at $e = 7$) and too shallow for a new maximum (4.06 against 3.58). With its own amplitude and phase per configuration the cosine is $1.39\cos(42.75°\,(e - 2.82))$ after the maximum, $1.68\cos(42.75°\,(e - 2.74))$ before it and $1.95\cos(42.75°\,(e - 2.83))$ on the diagonal, against the shared $1.59\cos(42.75°\,(e - 2.84))$, and the variance left falls to 3.93% (`rev_sceptic/sc_phase.txt`).
- The free values depend on holding the coefficient of $M_{t-1}^+$ at 1.93. With it free as well (`check_mech5.txt`), the rows for $a_{\text{new}} \ge 2$ are 6.23, 6.76, 6.95, 6.33, 5.29, 4.15, 3.99 (after) and 6.27, 6.41, 6.40, 5.78, 4.54, 3.63, 3.63 (before): a peak at $e = 3$, and at $e = 7$ the formula is then 0.5 too deep after the maximum.
- Empty cells: no state has that $e$ in that group (then $t$ would exceed 9).

## 6. More accurate formulas

The four searches (section 8) gave formulas of many sizes. The table lists every formula that leaves less than all formulas with fewer fitted numbers (H11, with 11 numbers and 3.82%, is left out: clock10 leaves less with 10), and clock5, a formula of the same size as that of section 1 with the cosine written as a factor. "Fitted numbers" does not count 42.75° and 0.9735.

| formula | fitted numbers | variance left (seed 2) | (seed 5) | scale-free | how it differs from the formula of section 1 |
|---|---|---|---|---|---|
| best possible | – | 3.49% | 3.45% | 18.4% | |
| free coefficients of $M_{t-1}^+$ and $S_t^+$ in every cell of the two ages | about 170 | 3.71% | 3.67% | 20.7% | |
| sparse_16 | 16 | 3.73% | 3.69% | 19.9% | second and third harmonics of the clock angle; own phases before and after the maximum; a constant; no $e = 1$ term |
| H14 | 14 | 3.76% | 3.71% | 20.9% | own amplitudes and phases per configuration and for young inputs; a share of the cosine and an $e = 1$ term on $M_{t-1}^+$; a lower level before the maximum; a second harmonic for young runners-up |
| clock10 | 10 | 3.81% | 3.76% | 19.9% | the cosine as a factor on the coefficient of $S_t^+$; own amplitude after the maximum; its own number (0.98) for the $e = 1$ term; a lower level before the maximum once it is two steps old; $-0.066\,\max(a_S, a_M)$; no decay on the term in $M_{t-1}^+$ |
| mech9 | 9 | 3.87% | 3.82% | 21.3% | a share of the cosine on $M_{t-1}^+$ after the maximum; own level and phase before the maximum; own young step for the runner-up |
| clock7 | 7 | 3.88% | 3.83% | 20.1% | the cosine as a factor, with a plateau at $e \le 2.9$ in place of the $e = 1$ term; $-0.065\,\max(a_S, a_M)$; no decay on the term in $M_{t-1}^+$ |
| mech6 | 6 | 3.93% | 3.88% | 21.5% | a share of the cosine on $M_{t-1}^+$ after the maximum |
| **the formula of section 1** (mech5) | 5 | 4.03% | 3.97% | 22.0% | |
| clock5 | 5 | 4.19% | 4.14% | 22.3% | the cosine as a factor $5.31\,(1 + 0.29\cos(\dots))$ with a plateau at $e \le 2.8$ in place of the $e = 1$ term; one level on and off the diagonal; no decay on the term in $M_{t-1}^+$ |
| sparse_3 | 3 | 6.84% | 6.78% | 36.9% | $\big(1.38\,\mathbf 1[a_M \ge 2] + 0.82\sin(42.75°\,e)\big)\,M_{t-1}^+ + 6.25 \cdot 0.9735^{a_M}\,S_t^+$ |
| the formula of the two values | 3 | 9.93% | 9.85% | 46.2% | no ages |

- The written-out forms are in `hide/notes/search_mech.md` (mech), `search_factor.md` (clock), `search_harm.md` (H) and `search_sparse.md` (sparse); the code is in `hide/formula/cand_*.py`; all numbers of this table are from `hide/formula/eval_candidates.txt`.
- No formula that is linear in $M_{t-1}^+$ and $S_t^+$ with coefficients depending on the ages goes below 3.71%. The rest of the gap to 3.49% needs terms that are not linear in the values; the agents found mainly a constant.
- The term in $\max(a_S, a_M)$, like a constant, breaks the scaling of the network (a law must be of degree 1 in the inputs). It helps because the inputs that are not among the four quantities, such as the negative ones, come from a fixed distribution, so their mean contribution does not shrink with $M_{t-1}$ and $S_t$. This is why clock7, clock10 and sparse_16 do well in the scale-free measure.

## 7. What the cosine stands for

The *old runner-up* is the runner-up just before the event: $S_{t-a_{\text{new}}-1}$ off the diagonal and $S_{t-1}$ on it. It is not one of the four quantities. As a diagnosis, the free fit in every cell of the two ages was repeated with it added (fitted on seed 12, scored on the natural $\zeta_{\text{runner}}$ of seed 13; `hide/formula/check_R.txt`). The variance left falls from 3.69% to 1.03%. The coefficients, averaged over the cells of each group:

| group | coefficient of | $e$ = 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| runner-up after, $a_{\text{new}} \ge 2$ | $S_t^+$ | 5.73 | 6.24 | 6.40 | 5.61 | 3.79 | 1.92 | 1.37 |
| | the old runner-up | 0.38 | 0.43 | 0.56 | 1.00 | 2.57 | 3.81 | 4.24 |
| | share of $S_t^+$ in the sum | 0.94 | 0.94 | 0.92 | 0.85 | 0.60 | 0.34 | 0.24 |
| runner-up before, $a_{\text{new}} \ge 2$ | $S_t^+$ | 5.80 | 5.90 | 5.94 | 4.96 | 2.90 | 0.93 | 0.62 |
| | the old runner-up | 0.30 | 0.46 | 0.47 | 1.25 | 2.93 | 4.58 | 5.19 |
| | share of $S_t^+$ in the sum | 0.95 | 0.93 | 0.93 | 0.80 | 0.50 | 0.17 | 0.11 |
| $x_t$ a new runner-up | $S_t^+$ | 4.14 | 3.97 | 4.98 | 3.92 | 1.22 | −1.31 | −1.37 |
| | the old runner-up ($S_{t-1}$) | 1.84 | 1.99 | 1.12 | 2.50 | 5.07 | 6.74 | 6.42 |
| $x_t$ a new maximum | $M_{t-1}^+$ | 5.29 | 6.44 | 6.98 | 5.35 | 2.26 | −0.67 | −1.64 |
| | the old runner-up ($S_{t-1}$) | 1.62 | 1.48 | 1.00 | 2.78 | 5.50 | 7.81 | 8.37 |
| for comparison | $\tfrac12\big(1 + \cos(42.75°\,(e - 2.84))\big)$ | 0.60 | 0.90 | 1.00 | 0.82 | 0.48 | 0.15 | 0.00 |

- When the older input was 1–3 steps old at the event, the coordinate holds the new runner-up and little of the old one. When it was 6–7 steps old, it keeps the old runner-up and little of the new one; at the event itself it holds a negative amount of the new one, and at the step of a late overtaking also a negative amount of the overtaken maximum.
- For pairs at least two steps old, the sum of the two coefficients is 5.5 to 7.0 at every $e$. So the coordinate holds a mixture of the new and the old runner-up. The share of the new one follows the clock phase at the event, roughly as $\tfrac12\big(1 + \cos(42.75°\,(e - 2.84))\big)$, except at $e = 1$ (the launch) and at $e = 6$–7 after the maximum, where it stays at 0.24–0.34.
- The write at the event shows the same directly (the sceptical reviewer's `rev_sceptic/sc_events.txt`). Regressed on the values just before the event, the comparators' write is 4 to 5 times $S_t^+$ minus the old runner-up when the older input was 1–3 steps old ($R^2$ 0.94 to 1.00). When it was 6–7 steps old, the write is −2 to −3 times that difference at an overtaking, and $-1.4\,S_t^+ + 0.9$ times the old runner-up at a new runner-up.
- The split is not an artefact of collinearity. Within a cell, $S_t^+$ and the third largest input have correlation 0.70 to 0.75 (variance inflation 2.6 to 3.0) at every $e$, and fits with the third largest input on three independent sets of states agree to within 0.1, except in the single cells at $e = 7$ (up to 0.3). The exact derivative of $\zeta_{\text{runner}}$ with respect to the input that holds $S_t$, with the gates held fixed, shows the same drop: 5.5 to 6.1 at $e = 1..3$; at $e = 6, 7$ it is 1.1–1.2 after the maximum and −0.02 to 0.4 before it (`rev_sceptic/sc_T.txt`).
- With the third largest input $T_t$ in place of the old runner-up the variance left is 1.24% (`check_T.txt`; the factor agent found 1.25%). $T_t$ is the old runner-up only if no later input fell between the two: for pairs at least two steps old that holds in 25% of the states at $e = 1$ and 75% at $e = 7$ (`check_R.txt`).
- This matches `report.md`, section 8: after a late overtaking or a late runner-up the coordinate keeps the old runner-up.

## 8. Checks

- **Four searches.** Four agents searched for a formula from different angles: from the mechanism, from harmonics of the clock angle, by sparse selection from 14,510 candidate terms, and as a base formula times a correction, as you suggested. They started from my definitions of $e$, of the steps since the event and of the three configurations, so their agreement on $e$ is not independent evidence; their comparisons with the signed difference are (section 5.1). Within that frame they found the same structure: a cosine at the clock frequency on the coefficient of $S_t^+$ with its peak at $e \approx 2.4$ to 3.0 (at 2.1 in the smallest formulas, which have no $e = 1$ term; in sparse_3 the clock term is on $M_{t-1}^+$), a decay with the runner eigenvalue, and a step of about 1.0 to 1.6 for inputs at most one step old. Three also found the special case $e = 1$. The sparse search's first dictionary of 14,510 terms had indicators of single values of $e$, and its greedy path took $\mathbf 1[e = 2]$ and $\mathbf 1[e = 1]$; its final, readable vocabulary had none, so its formulas use harmonics instead. Each fitted and selected on its own states.
- **One scoring script for all formulas** (`hide/formula/eval_candidates.py`), on both test sets.
- **The phase from the weights** recomputed: $\kappa_C = 2.340\exp(i\,108.2°)$, peak at $e = 2.84$ (`hide/formula/check_mech5.txt`). The exact writes at the event were measured by a reviewer (section 5.2).
- **The formula as printed in section 1**, implemented from its equation with the rounded numbers (`hide/formula/formula_final.py`): 4.03% and 3.97%. Its predictions differ from the agent's code, which has the unrounded numbers, by at most 0.022 (mean 0.002) on the 400,000 test states, and its variance left by 0.001 points.
- **Section 7** with the old runner-up and with $T_t$ computed by my scripts (`check_R.txt`, `check_T.txt`); the reviewer's numbers for the old runner-up are the same.
- **Review of this report.** Three agents checked the numbers, the conclusions and the readability (`hide/notes/review_formula_*.md`, scripts in `hide/formula/rev_numbers/`, `rev_sceptic/`, `rev_reader/`). Their corrections are in the text; the main ones concern your form (item 3 of section 1), the derivation of the phase, the size of the cosine, and section 7. A fourth agent then checked that every finding was applied and every number matches its source (`hide/notes/recheck_formula.md`, `hide/formula/rev_recheck/`); its remaining corrections are in the text too.
- **Not checked:** the mechanistic agent's split of the young step by source.
- **Inputs.** Everything is for inputs iid $\mathcal N(0,1)$; the formula was not refitted or tested for uniform inputs.

## 9. Files

All in `hide/formula/`:

- `fdata.py`: the data, the test set with its resampled groups (`bench_normal.npz`), the scoring.
- `formula_final.py` → `formula_final.txt`: the two formulas of section 1 as printed; sections 5.3 and 5.4.
- `eval_candidates.py` → `eval_candidates.txt`: all candidate formulas on both test sets (section 6). The second test set is `bench_normal_seed5.npz`.
- `user_form.py` → `user_form.txt`: section 5.1.
- `check_mech5.py` → `check_mech5.txt`: the phase from the weights.
- `check_R.py` → `check_R.txt` and `check_T.py` → `check_T.txt`: section 7.
- `cand_mech.py`, `cand_factor.py`, `cand_harm.py`, `cand_sparse.py`: the agents' formulas; `cand_lead.py` with `lead_models.py`: the reference models. The agents' scripts are in `mech/`, `factor/`, `harm/`, `sparse/`, their reports in `../notes/search_*.md`.
- `rev_numbers/`, `rev_sceptic/`, `rev_reader/`, `rev_recheck/`: the reviewers' scripts and outputs; their reports in `../notes/review_formula_*.md` and `../notes/recheck_formula.md`.
- `explore_*.py`: my first explorations (cell tables, harmonic models, a compact model with one shared phase).
