# A formula for the runner coordinate from $M_t$, $M_{t-1}$, $S_t$, $S_{t-1}$ and the ages of $M_{t-1}$, $S_{t-1}$

2026-11-30. Follows `formula_M_(t-1)_S_t.md` (same folder), whose notation and scoring it uses. Scripts and outputs are in `hide/formula_all/` (section 7).

## 1. Result

**Notation used in this section.**

- $M_t$, $S_t$ are the largest and second largest of $x_0..x_t$; $M_{t-1}$, $S_{t-1}$ the same for $x_0..x_{t-1}$. $S$ is called the *runner-up*.
- $\zeta_{\text{runner}}$ is the runner coordinate of `report.md`, in units of $w_4 = 10.157$.
- An input that arrived $a$ steps before the current step $t$ has *age* $a$. $a_M$ and $a_S$ are the ages of $M_{t-1}$ and $S_{t-1}$, both in $1..t$.
- $v^+ = \max(v, 0)$. $\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise.
- $g$ is the clock cosine of `formula_M_(t-1)_S_t.md`, which peaks at $u = 2.84$:

$$g(u) = \cos\big(42.75°\,(u - 2.84)\big). \tag{0}$$

- The *case* says where $x_t$ falls: *below* $S_{t-1}$, a *new runner-up* ($S_{t-1} < x_t < M_{t-1}$), or a *new maximum* ($x_t > M_{t-1}$). The four values fix it, so special cases for it are allowed; they are the same as the special cases "age of $S_t$ is 0" and "age of $M_t$ is 0".

**Question.** The best formula for $\zeta_{\text{runner}}$ from $M_t$, $M_{t-1}$, $S_t$, $S_{t-1}$, $a_M$ and $a_S$, with special cases for a new maximum and a new runner-up allowed.

**1. What these six quantities can do.** The best possible function of them leaves 1.77% of the variance of $\zeta_{\text{runner}}$ (second test set 1.74%), against 3.49% for $M_{t-1}$, $S_t$ and their ages. Almost all of the gain is at a new runner-up or a new maximum: there the best possible leaves 0.12% of the total variance in each case, against 0.89% and 1.06%. The reason: at such a step the *old runner-up*, the runner-up just before the event, is $S_{t-1}$, which is now known. `formula_M_(t-1)_S_t.md`, section 7, showed that the coordinate holds a mixture of the new and the old runner-up. When $x_t$ is below $S_{t-1}$, the six quantities say no more than $M_t$, $S_t$ and their ages ($M_t = M_{t-1}$, $S_t = S_{t-1}$, same ages), so nothing can be gained there.

**2. The formula.** If $x_t$ is below $S_{t-1}$, it is equation (3) of `formula_M_(t-1)_S_t.md`, with $e = |a_S - a_M|$ and $a_{\text{new}} = \min(a_S, a_M)$:

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& 0.9735^{\max(a_{\text{new}} - 2,\,0)}\Big(1.93\,M_{t-1}^+ + \big(5.04 + 1.59\,g(e) + 1.17\,\mathbf 1[e = 1]\big)\,S_{t-1}^+\Big) \\ &- 1.17\,\big(\mathbf 1[a_M = 1]\,M_{t-1}^+ + \mathbf 1[a_S = 1]\,S_{t-1}^+\big).\end{aligned} \tag{1}$$

Equation (3) there has $\mathbf 1[a_S \le 1]$, where $a_S$ is the age of $S_t$ and can be 0. Here equation (1) is used only when $x_t$ is below $S_{t-1}$. Then $S_t = S_{t-1}$, and its age is at least 1, so $\mathbf 1[a_S \le 1] = \mathbf 1[a_S = 1]$ and the two equations agree on these states. The states with $a_S = 0$ in equation (3) there are those where $x_t$ is a new runner-up; here they are covered by equation (2).

If $x_t$ is not below $S_{t-1}$, there are two cases. In both, the *new runner-up* is the input that has just become the runner-up, and the *old runner-up* $S_{t-1}$ is the runner-up just before $x_t$ arrived.

**Case A: $x_t$ is a new runner-up** ($S_{t-1} < x_t < M_{t-1}$; then $M_t = M_{t-1}$ and $S_t = x_t$, the new runner-up):

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& \big(1.84 - 0.91\,\mathbf 1[a_M = 1]\big)\,M_{t-1}^+ \\ &+ \big(1.51 + 3.25\,g(a_M) + 1.98\,\mathbf 1[a_M = 1]\big)\,x_t^+ \\ &+ \big(3.61 - 3.04\,g(a_M) - 2.01\,\mathbf 1[a_M = 1] \\ &\qquad + 1.32\,g(|a_S - a_M|) + 0.86\,\mathbf 1[|a_S - a_M| = 1] \\ &\qquad - 1.03\,\mathbf 1[a_S = 1] + 0.33\,\mathbf 1[a_S = 2]\big)\,S_{t-1}^+ .\end{aligned} \tag{2}$$

**Case B: $x_t$ is a new maximum** ($x_t > M_{t-1}$; then $M_t = x_t$ and $S_t = M_{t-1}$, the new runner-up):

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& \big(2.61 + 4.52\,g(a_M) + 1.77\,\mathbf 1[a_M = 1]\big)\,M_{t-1}^+ \\ &+ \big(4.15 - 4.02\,g(a_M) - 2.59\,\mathbf 1[a_M = 1] \\ &\qquad + 1.32\,g(|a_S - a_M|) + 0.86\,\mathbf 1[|a_S - a_M| = 1] \\ &\qquad - 1.03\,\mathbf 1[a_S = 1] + 0.33\,\mathbf 1[a_S = 2]\big)\,S_{t-1}^+ .\end{aligned} \tag{3}$$

The last four terms in the coefficient of $S_{t-1}^+$ are the same in both cases (one shared set of fitted numbers). The new maximum $M_t$ itself does not appear in case B: fitted, its coefficient is $-0.06$.

It leaves **2.25%** of the variance (second test set 2.21%), against 4.02% for the formula of `formula_M_(t-1)_S_t.md`, 1.97% for free coefficients of the values in every cell of case and ages, and 1.77% for the best possible function. Scale-free, for the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_t > 0.2$: 9.4%, against 22.1%, 8.4% and 7.2%. Equations (2) and (3) have 18 fitted numbers; equation (1) has the 5 of `formula_M_(t-1)_S_t.md`. A shorter version with 13 numbers for the event cases leaves 2.60% (section 3).

**3. What it says.**

- **At an event the coordinate mixes the new and the old runner-up,** and the clock phase at the event sets the mix. Here the event is the arrival of $x_t$, and the age of the maximum at the event is $a_M$. Where $g(a_M)$ is near 1 (maximum 2–4 steps old) the new runner-up gets up to 4.8 (at a new runner-up) or 7.1 (at a new maximum) and the old one 0.6 or 0.1, plus the terms of its history. Where $g(a_M)$ is near $-1$ (maximum 6–7 steps old) the new one gets down to $-1.7$ or $-1.9$ and the old one 6.7 or 8.2. The sum of the two case-specific parts changes little: $5.1 + 0.2\,g(a_M)$ and $6.8 + 0.5\,g(a_M)$. This is the mixture of `formula_M_(t-1)_S_t.md`, section 7, now with the old runner-up known.
- **The old runner-up carries its own history.** The four shared terms in the coefficient of $S_{t-1}^+$ in equations (2) and (3) are the terms of $S_t$ in equation (1), one step earlier: when $S_{t-1}$ arrived, the maximum was $|a_S - a_M|$ steps old ($g$ and the $e = 1$ term), and an $S_{t-1}$ that arrived at step $t - 1$ was not yet completely written ($-1.03$). Their sizes are 1.32, 0.86 and 1.03, against 1.59, 1.17 and 1.17 in equation (1).
- **The terms in $\mathbf 1[a_M = 1]$** are the event at $e = 1$ of `formula_M_(t-1)_S_t.md` (neuron 4's pulse sets the comparator thresholds, so the write is near the cosine's peak), and, at a new runner-up, the young step of a maximum that arrived at step $t - 1$ ($-0.91$, against $-1.17$ in equation (1)).

## 2. Definitions and scoring

- The network, $\zeta_{\text{runner}}$ and the population are those of `report.md`, section 2: a *state* is an input sequence together with a step $t$; inputs are iid $\mathcal N(0,1)$; $t$ is uniform on $2..9$. Variance of $\zeta_{\text{runner}}$: 16.48.
- Ages are counted back from the current step $t$: the input $x_{t-a}$ has age $a$, so $a_M$ and $a_S$ are in $1..t$. The ages of $M_t$ and $S_t$ follow from them and the case: below, both unchanged; new runner-up, $a_M$ and 0; new maximum, 0 and $a_M$.
- Four configurations (shares of states): $x_t$ below $S_{t-1}$ with $S_{t-1}$ younger than $M_{t-1}$ (32.2%), the same with $S_{t-1}$ older (32.2%), new runner-up (17.7%), new maximum (18.0%).
- Scoring as in `formula_M_(t-1)_S_t.md`, section 3. For each of 200,000 test states (seed 2), 32 fresh states were drawn exactly from the population given its six quantities: $M_{t-1}$, $S_{t-1}$ at their ages, the other $t - 2$ earlier inputs iid below $S_{t-1}$, $P(t) \propto F(S_{t-1})^{t-2}$ on $t \ge \max(a_M, a_S)$ ($F$ = cdf of one input), and $x_t$ the state's own at a new runner-up or maximum, otherwise a fresh input below $S_{t-1}$. The *variance left* is (mean variance within groups + lack of fit) divided by 16.48. The *scale-free* measure does the same for the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_t > 0.2$, as in `formula_M_(t-1)_S_t.md`, so the two reports' scale-free numbers are comparable. A second test set (seed 5) was built the same way. All fits are on 2,000,000 natural states of seed 1, and the scored formulas use the rounded numbers as printed.
- The best possible values agree with `report.md`, section 6: four values with both ages leave 1.7–1.8% there.

## 3. The formulas, from simple to full

Except in the last two rows, the states with $x_t$ below $S_{t-1}$ use equation (1), and the rows differ only in the event cases. "Fitted numbers" counts the numbers fitted for the event cases; equation (1) adds its 5.

| formula | fitted numbers | variance left (seed 2) | (seed 5) | scale-free |
|---|---|---|---|---|
| best possible function of the six quantities | – | 1.77% | 1.74% | 7.2% |
| free linear coefficients of the values in every cell of case and ages | about 600 | 1.97% | 1.94% | 8.4% |
| **equations (1)–(3)** | 18 | **2.25%** | 2.21% | 9.4% |
| the same without the term $-0.91\,\mathbf 1[a_M = 1]\,M_{t-1}^+$ | 17 | 2.34% | 2.30% | 9.5% |
| the same without the four terms of the old runner-up's history | 13 | 2.60% | 2.57% | 11.1% |
| no ages: linear in the known values in each case (first note below) | 8 in all | 8.46% | 8.35% | 39.3% |
| `formula_M_(t-1)_S_t.md`, equations (2) and (3) | 0 (5 there) | 4.02% | 3.99% | 22.1% |

- No ages (8 numbers): below, $1.68\,M_{t-1}^+ + 5.82\,S_{t-1}^+$; new runner-up, $1.60\,M_{t-1}^+ + 3.54\,x_t^+ + 2.27\,S_{t-1}^+$; new maximum, $5.30\,M_{t-1}^+ + 1.92\,S_{t-1}^+ - 0.06\,M_t^+$. This is better than the best function of the values $M_{t-1}$, $S_t$ alone (9.8%), because at an event the old runner-up's value is known.
- The 13-number version: equations (2) and (3) without the four shared terms and without $-0.91\,\mathbf 1[a_M = 1]$, refitted, with $g = g(a_M)$. Case A: $1.56\,M_{t-1}^+ + (1.94 + 3.27\,g + 0.53\,\mathbf 1[a_M = 1])\,x_t^+ + (4.30 - 2.95\,g - 1.74\,\mathbf 1[a_M = 1])\,S_{t-1}^+$. Case B: $(2.61 + 4.51\,g + 1.79\,\mathbf 1[a_M = 1])\,M_{t-1}^+ + (4.89 - 3.91\,g - 2.52\,\mathbf 1[a_M = 1])\,S_{t-1}^+$.

## 4. How well it fits

Variance left on the test set (seed 2), as a share of the total variance, per configuration; the four entries add up to the total (`formula_final_all.txt`).

| | all states | below, $S_{t-1}$ younger | below, $S_{t-1}$ older | new runner-up | new maximum |
|---|---|---|---|---|---|
| best possible | 1.77% | 0.73% | 0.81% | 0.12% | 0.12% |
| free coefficients in every cell | 1.97% | 0.79% | 0.86% | 0.18% | 0.14% |
| equations (1)–(3) | 2.25% | 0.92% | 0.95% | 0.21% | 0.17% |
| `formula_M_(t-1)_S_t.md` | 4.02% | 0.92% | 0.95% | 1.00% | 1.16% |

- In the event cases the formula leaves 0.38% against 0.24% best possible; it has 93% of the gain over `formula_M_(t-1)_S_t.md` (2.16%) that the six quantities allow there.
- The states with $x_t$ below $S_{t-1}$ now hold 1.87 of the 2.25 points. Their best possible is 1.54 and free coefficients per cell reach 1.65; they are the gap of `formula_M_(t-1)_S_t.md` between its formula and the best possible. Refits of equation (1) on these states with an own level and cosine before and after the maximum, an own young step for $S_{t-1}$, cosine terms on $M_{t-1}^+$ and a free phase (6 more numbers) reach only 1.76% there (`explore5_all.txt`), so I kept equation (1) as printed.

## 5. How the form was found

All fitted on seed 1 and scored on the test set (seed 2); outputs in `hide/formula_all/`.

- **Harmonic fits** (`explore_all.txt`). In each event case, each known value with free $\cos$, $\sin$ of $42.75°\,a_M$ and an $a_M = 1$ term (24 numbers): 2.49%. The fitted cosines put the peak of the new runner-up's coefficient at $a_M \approx 2.8$–2.9 and the trough of the old runner-up's at $a_M \approx 2.6$–2.7, so one shared phase, 2.84 as in `formula_M_(t-1)_S_t.md`, serves both. With fixed phase 2.84 instead of free phases the result changes by 0.01 points (`explore4_all.txt`).
- **A recursive form** (`explore2_all.txt`): a mixture of the new runner-up and the formula of `formula_M_(t-1)_S_t.md` evaluated at step $t - 1$ as an estimate of the previous coordinate. It is worse (2.42% with 24 numbers) than using $S_{t-1}^+$ directly with terms for its history.
- **The age of the old runner-up** (`explore3_all.txt`): terms in $g(|a_S - a_M|)$ and $\mathbf 1[|a_S - a_M| = 1]$ on $R$ lower the event cases from 0.62 to 0.45 points; terms in $\mathbf 1[a_S = 1]$, $\mathbf 1[a_S = 2]$ to 0.37; products of the two cosines and separate terms for an $S_{t-1}$ older than $M_{t-1}$ add nothing.
- The four history terms are shared by the two event cases: fitted per case they are 1.26 and 1.38, 0.84 and 0.88, $-1.01$ and $-1.04$, 0.41 and 0.26 (`explore4_all.txt`).

## 6. Checks and limits

- **Test sets.** The sampler holds the six quantities fixed exactly in every drawn state (checked in every group), and the means of the drawn states agree with the natural states for the quantities that are not fixed ($t$, $x_t$, $\zeta_{\text{runner}}$; $|z| \le 1.8$, `fdata_all.txt`). The best possible value (1.77%) agrees with `report.md`.
- **Not done:** no independent search, re-implementation or review by agents; the numbers are from my scripts alone. The form of equations (2) and (3) was chosen by me from a few alternatives, with the test set used to compare them; the second test set (seed 5) was not used for any choice and gives the same order (2.21% for the final formula).
- **Inputs.** Everything is for inputs iid $\mathcal N(0,1)$.

## 7. Files

All in `hide/formula_all/`:

- `fdata_all.py` → `fdata_all.txt`: the sampler, the two test sets (`bench_all_seed2.npz`, `bench_all_seed5.npz`, about 10 minutes to build), the scoring, the best possible values.
- `formula_final_all.py` → `formula_final_all.txt`: equations (1)–(3) and the rows of sections 3 and 4.
- `explore_all.py` to `explore5_all.py` → `.txt`: the explorations of sections 4 and 5 (harmonic fits and free cells; the recursive form; the old runner-up's age; the fixed-phase forms; refits for $x_t$ below $S_{t-1}$).
