# A formula for the runner coordinate from $M_{t-1}$, $S_{t-1}$ and their ages

2026-11-30. The companion of `formula_M_(t-1)_S_t.md` (same folder), with $S_{t-1}$ in place of $S_t$. Sections that would repeat that report are left out; where a term works the same way, this report refers to it. Scripts and outputs are in `hide/formula_Sp/` (section 9).

## 1. Result

**Notation used in this section.** As in `formula_M_(t-1)_S_t.md`, section 1, with two changes.

- $S_{t-1}$ is the second largest of $x_0..x_{t-1}$, and $a_S$ is now the age of $S_{t-1}$. Both $a_M$ (the age of $M_{t-1}$) and $a_S$ lie in $1..t$, and they always differ, because $M_{t-1}$ and $S_{t-1}$ are two different inputs.
- The *event* is the arrival of the newer of the two inputs that hold $M_{t-1}$ and $S_{t-1}$. $e = |a_S - a_M|$ is the age of the older input at the event, and $a_{\text{new}} = \min(a_S, a_M)$ the number of steps since the event ($\ge 1$).
- $\Phi$ is the cumulative distribution function of one input ($\mathcal N(0,1)$).

**Question.** The formula of `formula_M_(t-1)_S_t.md`, but from $M_{t-1}$, $S_{t-1}$ and their ages. What these four quantities do not know is the current input $x_t$.

**1. From the two values alone** (2 fitted numbers):

$$\zeta_{\text{runner}} \approx 2.31\,M_{t-1}^+ + 5.02\,S_{t-1}^+ . \tag{1}$$

This leaves 12.5% of the variance of $\zeta_{\text{runner}}$; the best possible function of the two values leaves 12.1%.

**2. With the two ages** (6 fitted numbers: 2.33, 4.39, 1.60, 1.25, 0.92, 0.54; 42.75°, 2.84 and 0.9735 are the numbers of `formula_M_(t-1)_S_t.md`, not refitted):

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& 0.9735^{\max(a_{\text{new}} - 2,\,0)}\Big(2.33\,M_{t-1}^+ + \big(4.39 + 1.60\cos(42.75°\,(e - 2.84)) + 1.25\,\mathbf 1[e = 1]\big)\,S_{t-1}^+\Big) \\ &- 0.92\,\big(\mathbf 1[a_M = 1]\,M_{t-1}^+ + \mathbf 1[a_S = 1]\,S_{t-1}^+\big) + 0.54\,\big(M_{t-1}^+ - S_{t-1}^+\big)\cos(42.75°\,(a_M - 2.84)).\end{aligned} \tag{2}$$

This leaves 8.0% of the variance; the best possible function of the four quantities leaves 7.2%, a free coefficient of $M_{t-1}^+$ and of $S_{t-1}^+$ in every cell of the two ages 7.6%. Scale-free (the ratio $\zeta_{\text{runner}}/M_{t-1}$ on the states with $S_{t-1} > 0.2$) it leaves 24.3%, against 43.1% for the formula of the two values and 21.8% for the best possible function.

**3. The first line is the formula of `formula_M_(t-1)_S_t.md`,** with the same structure: the stored pair, the cosine in $e$ with its peak at 2.84 on the coefficient of $S^+$, the bump at $e = 1$, the decay with the runner eigenvalue, and the step for inputs at most one step old. Refitted, its numbers differ a little (section 5.2). With $S_{t-1}$ there is no diagonal: $M_{t-1}$ and $S_{t-1}$ are never the same input.

**4. The new term is the write of the unknown input $x_t$.** At step $t$ the clock's phase is set by $a_M$, the age of the maximum. If $x_t$ overtakes $M_{t-1}$, the comparators write $(M_{t-1} - S_{t-1})$ times a cosine in $a_M$; this is the diagonal of `formula_M_(t-1)_S_t.md`, where $e = a_M$. Fitted separately by what $x_t$ was, the term has amplitude 4.10 when $x_t$ is a new maximum, 0.93 when it is a new runner-up and 0.11 when it stays below $S_{t-1}$ (section 5.2). The formula, which does not know $x_t$, holds the average, 0.54.

**5. Your form.** As in `formula_M_(t-1)_S_t.md`: $\cos(42.75°\,(a_S - a_M))$ is $\cos(42.75°\,e)$, has the right frequency and lacks a phase. As written it gains 0.2 points (12.30% against 12.50%).

The formulas were scored on 200,000 test states that no fit used and on a second set of 200,000 (seeds 2 and 5): the formula with the ages leaves 7.99% and 7.97%. Unlike for `formula_M_(t-1)_S_t.md`, no independent agent checked these numbers (section 8).

## 2. Definitions

What is not here is as in `formula_M_(t-1)_S_t.md`, section 2.

The four groups of states, all fixed by the two ages (shares in the population; with $a_S = 1$ or $a_M = 1$ the newer input arrived at step $t - 1$):

| group | ages | share of states |
|---|---|---|
| runner-up after the maximum, one step old | $a_S = 1$ | 22.9% |
| runner-up after the maximum, older | $1 < a_S < a_M$ | 27.1% |
| runner-up before the maximum, maximum one step old | $a_M = 1$ | 22.9% |
| runner-up before the maximum, older | $1 < a_M < a_S$ | 27.1% |

"Before the maximum" means that $S_{t-1}$ was the maximum until $M_{t-1}$ overtook it. Each half is exactly 50%; the one-step-old shares are the mean of $1/t$ over $t = 2..9$.

## 3. How a formula is scored

As in `formula_M_(t-1)_S_t.md`, section 3, with fresh states drawn given $(M_{t-1}, S_{t-1}, a_M, a_S)$ instead (the sampler of `runner_pairs_ages.py`, checked blind and by an adversarial review in `report.md`, section 6), and the scale-free measure on the states with $S_{t-1} > 0.2$.

| | test set (seed 2) | second test set (seed 5) |
|---|---|---|
| best possible function of the four quantities | 7.16% | 7.16% |
| the same, scale-free | 21.8% | 21.5% |
| best possible function of the two values | 12.14% | 12.17% |

The 7.16% agrees with the pair $(M_{t-1}, S_{t-1})$ with both ages in `report.md`, section 6 (7.2%).

## 4. The formula of the two values

$$\zeta_{\text{runner}} \approx 2.31\,M_{t-1}^+ + 5.02\,S_{t-1}^+ \tag{1}$$

- It leaves 12.50% (second test set 12.42%), against 12.14% for the best possible function of the two values. Negative parts and a constant gain 0.08 points (12.42%).
- Compared with $1.63\,M_{t-1}^+ + 5.67\,S_t^+$ of `formula_M_(t-1)_S_t.md`, the weight moves from the runner-up to the maximum. A plausible reading, not tested: the unknown $x_t$ is a new runner-up between $S_{t-1}$ and $M_{t-1}$ in 17.9% of the states, and its value then enters the coordinate.

## 5. The formula with the ages

### 5.1 Your form, step by step

Fitted on seed 1, scored on the test set (`formula_final_sp.txt`). In the first four rows $\zeta_{\text{runner}}$ is a constant times $M_{t-1}^+$ plus $B\,S_{t-1}^+$, with $B$ as listed.

| model | $B$ | fitted numbers | variance left | scale-free |
|---|---|---|---|---|
| the two values | $b$ | 2 | 12.50% | 43.1% |
| your form as written, which is $\cos(42.75°\,e)$ | $b + k\cos(42.75°\,(a_S - a_M))$ | 3 | 12.30% | 42.1% |
| the signed difference with a phase | $b + k_1\cos(42.75°\,(a_S - a_M)) + k_2\sin(42.75°\,(a_S - a_M))$ | 4 | 12.30% | 42.0% |
| $e$ with a phase | $b + k_1\cos(42.75°\,e) + k_2\sin(42.75°\,e)$ | 4 | 10.27% | 32.8% |
| the structure of `formula_M_(t-1)_S_t.md` (F5) | | 5 | 8.35% | 25.4% |
| the formula of section 1 (F6) | | 6 | 7.99% | 24.3% |

The structure of `formula_M_(t-1)_S_t.md` needs all its parts here too: without the young step the variance left rises from 8.35% to 10.0%, without the $e = 1$ bump to 9.5%, without the decay to 8.8%, and without the cosine to 10.3% (`explore_sp.txt`). Its peak fits best at $e = 2.6$ to 2.8 (8.32% to 8.33%, against 8.35% at 2.84).

### 5.2 The terms and where they come from

**The terms shared with `formula_M_(t-1)_S_t.md`** have the same origin (`formula_M_(t-1)_S_t.md`, section 5.2). Refitted here:

| term | `formula_M_(t-1)_S_t.md` | this report |
|---|---|---|
| coefficient of $M_{t-1}^+$ | 1.93 | 2.33 |
| coefficient of the runner-up | 5.04 | 4.39 |
| amplitude of $\cos(42.75°\,(e - 2.84))$ | 1.59 | 1.60 |
| bump at $e = 1$ | 1.17 (shared with the step) | 1.25 |
| step for inputs at most one step old | 1.17 | 0.92 |

- The young step now applies to $a_M = 1$ and $a_S = 1$. The ages are at least 1, so the runner-up of age 0 of `formula_M_(t-1)_S_t.md` (a new runner-up $x_t$) does not occur; that case is part of what the formula does not know about $x_t$.
- The step is smaller (0.92 against 1.17). I have not looked into why.

**The new term, $0.54\,(M_{t-1}^+ - S_{t-1}^+)\cos(42.75°\,(a_M - 2.84))$**, is what $x_t$ writes, averaged over $x_t$.

- At step $t$ the maximum is $a_M$ steps old, so the clock's phase is that of age $a_M$. If $x_t$ is a new maximum, the comparators write the overtaking of $M_{t-1}$, which in `formula_M_(t-1)_S_t.md` is the diagonal term with $e = a_M$, proportional to the old gap.
- A clock term in $a_M$, fitted with free amplitude and phase separately by what $x_t$ was (seed 1, `formula_final_sp.txt`):

  | $x_t$ | share | fitted term |
  |---|---|---|
  | below $S_{t-1}$ | 64.2% | $0.11\,(M_{t-1}^+ - S_{t-1}^+)\cos(42.75°\,(a_M - 1.13))$ |
  | a new runner-up | 17.9% | $0.93\,(M_{t-1}^+ - S_{t-1}^+)\cos(42.75°\,(a_M - 2.80))$ |
  | a new maximum | 17.9% | $4.10\,(M_{t-1}^+ - S_{t-1}^+)\cos(42.75°\,(a_M - 2.55))$ |

  When $x_t$ stays below the runner-up it switches no comparator off and the term nearly vanishes. When it is a new maximum the term is large and peaks near the 2.84 of the overtaking write.
- With a free phase the term is $0.55\cos(42.75°\,(a_M - 2.21))$ (7.90% left instead of 7.99%). The section-1 formula keeps the phase 2.84 of the overtaking, so that its two cosines share one phase; this costs 0.09 points.
- Fitted as two separate terms on $M_{t-1}^+$ and $S_{t-1}^+$ (cos and sin of $42.75°\,a_M$ on each, 9 numbers) it leaves 7.83% (`explore3_sp.txt`): the two terms are nearly the same term on the gap.

### 5.3 How well it fits

Variance left on the test set, as a share of the total variance, per group; the four entries add up to the total (`formula_final_sp.txt`).

| | all states | after, $a_S = 1$ | after, $1 < a_S < a_M$ | before, $a_M = 1$ | before, $1 < a_M < a_S$ |
|---|---|---|---|---|---|
| best possible | 7.16% | 2.11% | 1.07% | 2.28% | 1.70% |
| free coefficients in every cell of the two ages | 7.60% | 2.26% | 1.16% | 2.38% | 1.79% |
| the formula with the ages | 7.99% | 2.38% | 1.29% | 2.46% | 1.85% |
| the formula of the two values | 12.50% | 3.43% | 2.12% | 4.08% | 2.86% |

On the second test set the formula leaves 7.97% (best possible 7.16%); scale-free 24.3% on the test set and 23.9% on the second, against 21.8% and 21.5% best. It closes 84% of the gap between the formula of the two values and the best possible function, and 88% in the scale-free measure.

Most of the variance left is in the groups with a one-step-old input. There the best possible already leaves 4.4 of the 7.2 points, because the write of $x_t$ and the outstanding pulse of neuron 5 are both unknown.

## 6. More accurate formulas

| formula | fitted numbers | variance left (seed 2) | (seed 5) | scale-free | how it differs from the formula of section 1 |
|---|---|---|---|---|---|
| best possible | – | 7.16% | 7.16% | 21.8% | |
| free coefficients in every cell of the two ages | 144 | 7.60% | | 23.2% | |
| F7p | 7 | 7.68% | 7.67% | 23.8% | the new term weighted by the chance that $x_t$ is a new maximum and a second one weighted by the chance that it is a new runner-up: $5.08\,(1 - \Phi(M_{t-1})) \cdot G + 0.93\,(\Phi(M_{t-1}) - \Phi(S_{t-1})) \cdot G$, with $G = (M_{t-1}^+ - S_{t-1}^+)\cos(42.75°\,(a_M - 2.84))$ |
| F6p | 6 | 7.80% | 7.79% | 24.1% | the new term weighted by the chance that $x_t$ is a new maximum: $6.49\,(1 - \Phi(M_{t-1}))\,G$ |
| F7 | 7 | 7.90% | 7.89% | 24.1% | a free phase for the new term: $0.55\cos(42.75°\,(a_M - 2.21))$ |
| **the formula of section 1** (F6) | 6 | 7.99% | 7.97% | 24.3% | |
| F5 | 5 | 8.35% | 8.33% | 25.4% | no term for $x_t$: the structure of `formula_M_(t-1)_S_t.md` |
| the formula of the two values | 2 | 12.50% | 12.42% | 43.1% | no ages |

- Since $x_t$ is independent of the four quantities, the average of its write is the write for each kind of $x_t$ times its probability. That is why the weights $1 - \Phi(M_{t-1})$ and $\Phi(M_{t-1}) - \Phi(S_{t-1})$ help. They tie the formula to the input distribution ($\mathcal N(0,1)$ here); the formula of section 1 does not have them.
- The other numbers of F6p and F7p are within 0.3 of those of F6 (`formula_final_sp.txt`).
- F7p is close to the free table (7.68% against 7.60%), and it is not linear in the values, so it could in principle go below it.

## 7. What the cosine in $e$ stands for

As in `formula_M_(t-1)_S_t.md`, section 7: whether the event replaced the old runner-up in the coordinate. Not repeated here.

## 8. Checks

- **Two test sets.** All formulas were fitted on seed 1 and scored on seeds 2 and 5, with constants rounded to two decimals as printed. The two sets agree within 0.08 points (scale-free 0.4 points).
- **The best possible function** agrees with `report.md`, section 6, where the same conditioning was checked by a blind re-derivation and an adversarial review (7.16% against 7.2%).
- **The term for $x_t$**: its origin was checked by fitting it separately for each kind of $x_t$ (section 5.2).
- **Not done:** unlike for `formula_M_(t-1)_S_t.md`, no independent search, re-implementation or review by other agents. The formula's structure was taken over from `formula_M_(t-1)_S_t.md` and refitted, not searched anew; a search might find a better formula. Everything is for inputs iid $\mathcal N(0,1)$.

## 9. Files

All in `hide/formula_Sp/`:

- `fdata_sp.py`: the data, the test sets with their resampled groups (`bench_sp_seed2.npz`, `bench_sp_seed5.npz`), the scoring.
- `formula_final_sp.py` → `formula_final_sp.txt`: every formula of this report, fitted, rounded and scored on both test sets; section 5.1; the split by what $x_t$ was.
- `explore_sp.py` → `explore_sp.txt`: the two values, the free table per cell, the structure of `formula_M_(t-1)_S_t.md` with its parts removed and its peak scanned.
- `explore2_sp.py` → `explore2_sp.txt`: separate coefficients per group (they gain little).
- `explore3_sp.py` → `explore3_sp.txt`: the clock term in $a_M$.
- `explore4_sp.py` → `explore4_sp.txt`: the clock term weighted by the chance of each kind of $x_t$.
