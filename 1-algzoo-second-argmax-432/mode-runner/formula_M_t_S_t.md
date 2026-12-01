# A formula for the runner coordinate from $M_t$, $S_t$ and their ages

2026-11-30. The companion of `formula_M_(t-1)_S_t.md` (same folder), with $M_t$ in place of $M_{t-1}$. It has the same structure but leaves out what would only repeat that report. Scripts and outputs are in `hide/formula_MtSt/` (section 6).

## 1. Result

**Notation used in this section.** As in `formula_M_(t-1)_S_t.md`, section 1, with these changes.

- $M_t$ is the largest of $x_0..x_t$, and $a_M$ is its age, in $0..t$. $S_t$ and its age $a_S$ ($0..t$) are unchanged. Ages are counted back from the current step $t$: the input $x_{t-a}$ has age $a$.
- $M_t^+ = \max(M_t, 0)$, $S_t^+ = \max(S_t, 0)$.
- $e = |a_S - a_M|$ in every configuration, and $a_{\text{new}} = \min(a_S, a_M)$. At a new maximum ($a_M = 0$) this gives $e = a_S$, the age of the overtaken maximum, and $a_{\text{new}} = 0$.

**Question.** The formula of `formula_M_(t-1)_S_t.md`, but from $M_t$, $S_t$ and their ages.

**1. From the two values alone** (2 fitted numbers):

$$\zeta_{\text{runner}} \approx 1.28\,M_t^+ + 5.90\,S_t^+ . \tag{1}$$

This leaves 13.4% of the variance of $\zeta_{\text{runner}}$; the best possible function of the two values leaves 13.2%, against 9.8% for $(M_{t-1}, S_t)$. The difference is whether $x_t$ is a new maximum. The values $(M_{t-1}, S_t)$ show it ($S_t = M_{t-1}$); the values $(M_t, S_t)$ do not. With that case fitted separately, which uses the age $a_M$, the formula is equation (1) of `formula_M_(t-1)_S_t.md` again (section 4).

**2. With the two ages** (5 fitted numbers, the same as in `formula_M_(t-1)_S_t.md`). If $x_t$ is a new maximum ($a_M = 0$):

$$\zeta_{\text{runner}} \approx \big(5.65 + 1.59\cos(42.75°\,(e - 2.84))\big)\,S_t^+ . \tag{2}$$

Otherwise:

$$\begin{aligned}\zeta_{\text{runner}} \approx{}& 0.9735^{\max(a_{\text{new}} - 2,\,0)}\Big(1.93\,M_t^+ + \big(5.04 + 1.59\cos(42.75°\,(e - 2.84)) + 1.17\,\mathbf 1[e = 1]\big)\,S_t^+\Big) \\ &- 1.17\,\big(\mathbf 1[a_M = 1]\,M_t^+ + \mathbf 1[a_S \le 1]\,S_t^+\big).\end{aligned} \tag{3}$$

This leaves 4.0% of the variance (second test set 4.0%); the best possible function of the four quantities leaves 3.5%. Refitted on these quantities, the five numbers come out at 1.93, 5.03, 1.59, 1.17 and 5.65.

**3. It is the same formula.** The four quantities fix the same information as $(M_{t-1}, S_t)$ with their ages, except the size of a new maximum.

- If $x_t$ is not a new maximum, $M_t = M_{t-1}$ with the same age, so the two sets of four quantities are identical.
- If $x_t$ is a new maximum, $S_t = M_{t-1}$, and the age of $S_t$ is the age that $M_{t-1}$ has; the new maximum's age is 0. So the diagonal of `formula_M_(t-1)_S_t.md` ($a_S = a_M$, where $e = a_M$) becomes $a_M = 0$ here, where $e = a_S$. Equation (2) is the same expression as equation (2) of `formula_M_(t-1)_S_t.md`, since $M_{t-1} = S_t$ there.
- With $M_t$, the definition $e = |a_S - a_M|$ holds in every configuration with no special case.
- The only quantity added is $M_t$ at a new maximum. A term $c\,M_t^+$ at $a_M = 0$ gets $c = -0.15$ and lowers the variance left by 0.01 points (section 5.2).

So the best possible values agree too: 3.48% here against 3.49% there.

**4. Your guess is now the exact variable, up to the sign, in every configuration.** $\cos(42.75°\,(a_S - a_M)) = \cos(42.75°\,e)$, since the cosine is even. As in `formula_M_(t-1)_S_t.md`, it needs a phase (the peak is at $e = 2.84$, not 0): as written it explains nothing (13.36% against 13.37% for equation (1)), and with a free phase on $e$ and the new-maximum case separate it leaves 6.77% (section 4).

What the terms mean, and what the cosine stands for, is as in `formula_M_(t-1)_S_t.md`, sections 5.2 and 7.

## 2. Definitions

As in `formula_M_(t-1)_S_t.md`, section 2, with $M_t$ and its age $a_M \in 0..t$ in place of $M_{t-1}$ and its age. The four configurations, all fixed by the two ages:

| configuration | ages | share of states |
|---|---|---|
| $x_t$ a new maximum | $a_M = 0$ | 18.0% |
| $x_t$ a new runner-up | $a_S = 0$ | 17.7% |
| runner-up after the maximum | $0 < a_S < a_M$ | 32.2% |
| runner-up before the maximum | $a_S > a_M > 0$ | 32.2% |

## 3. How a formula is scored

As in `formula_M_(t-1)_S_t.md`, section 3, with fresh states drawn given $(M_t, S_t, a_M, a_S)$ (the sampler of `runner_pairs_ages.py`). The best possible function leaves 3.48% (second test set 3.45%).

The scale-free measure is the variance left of the ratio $\zeta_{\text{runner}}/M_t$ on the states with $S_t > 0.2$. Its best possible value is 12.4% (second test set 12.2%). It is not comparable with the scale-free numbers of the other two reports, which divide by $M_{t-1}$: here the ratio also varies with the size of a new maximum, which $\zeta_{\text{runner}}$ does not depend on.

## 4. The formula of the two values, and your form

Fitted on seed 1, scored on the test set (seed 2) and the second test set (seed 5) (`formula_final_mt.txt`, `extra_rows_mt.txt`).

| model | fitted numbers | variance left (seed 2) | (seed 5) | scale-free |
|---|---|---|---|---|
| best possible function of the two values | – | 13.21% | 13.17% | |
| the two values, equation (1) | 2 | 13.37% | 13.27% | 41.0% |
| your form as written: $(b + k\cos(42.75°\,(a_S - a_M)))\,S_t^+$ | 3 | 13.36% | 13.26% | 41.0% |
| the same with a phase on $a_S - a_M$ | 4 | 13.36% | 13.26% | 41.0% |
| the two values, with $x_t$ a new maximum ($a_M = 0$) separate: $1.63\,M_t^+ + 5.67\,S_t^+$, or $6.17\,S_t^+$ | 3 | 9.94% | 9.84% | 33.2% |
| the same plus $S_t^+$ times a cosine in $e$ with a free phase ($1.49\cos(42.75°\,(e - 2.43))$) | 5 | 6.77% | 6.73% | 23.0% |
| the formula of section 1 | 5 | 4.02% | 3.98% | 14.6% |

- Your form helps only once the new-maximum case is separate and the cosine has a phase; then it does about as much as in `formula_M_(t-1)_S_t.md`, section 5.1 (6.77% here with 5 fitted numbers and one cosine for all configurations; there 7.57% with 5 numbers and no cosine at a new maximum, 6.63% with 7 numbers and its own cosine there).
- The third-to-last row is equation (1) of `formula_M_(t-1)_S_t.md` with the same numbers, since $S_t = M_{t-1}$ at a new maximum.

## 5. The formula with the ages

### 5.1 How well it fits

Variance left on the test set, as a share of the total variance, per configuration; the four entries add up to the total (`formula_final_mt.txt`).

| | all states | $x_t$ a new maximum | $x_t$ a new runner-up | runner-up after | runner-up before |
|---|---|---|---|---|---|
| best possible | 3.48% | 1.06% | 0.89% | 0.73% | 0.81% |
| free coefficients of $M_t^+$ and $S_t^+$ in every cell of the two ages | 3.69% | 1.09% | 0.95% | 0.79% | 0.86% |
| the formula of section 1 | 4.02% | 1.14% | 1.01% | 0.92% | 0.94% |
| the formula of the two values, equation (1) | 13.37% | 4.91% | 1.95% | 2.99% | 3.52% |

The formula of the two values loses most at a new maximum (4.91% against 1.06%), where it cannot tell that $S_t$ is the overtaken maximum.

### 5.2 Variants

| model | fitted numbers | variance left (seed 2) | (seed 5) | scale-free |
|---|---|---|---|---|
| the formula of section 1, refitted | 5 | 4.02% | 3.98% | 14.6% |
| plus $c\,M_t^+$ at a new maximum ($c = -0.15$) | 6 | 4.01% | 3.97% | 14.6% |
| own cosine at a new maximum ($5.53 + 1.95\cos$), own young step (1.16) and $e = 1$ term (1.20) | 7 | 3.98% | 3.94% | 14.5% |
| one level for all configurations: no separate number for a new maximum | 4 | 4.15% | 4.11% | 14.9% |

- **The size of a new maximum.** At $a_M = 0$, the residual of the formula against $M_t^+ - S_t^+$ (the new maximum's excess over the overtaken one) has slope −0.01 to −0.07 per unit when the overtaken maximum was 1–6 or 9 steps old, and −0.22 and −0.28 when it was 7 or 8 steps old. This is the exception noted in `report.md`, section 5 (a fall of 0.1 to 0.4 per unit of $x_t$ when the overtaken maximum was 6 to 8 steps old): when the overtaken maximum is old, not all comparators switch off, and the new maximum's size enters a little.
- **The cosine at a new maximum** is a little deeper than elsewhere (1.95 against 1.52 when both are free), as in `formula_M_(t-1)_S_t.md`, section 5.4.

## 6. Checks and limits

- **Not done:** no independent search, re-implementation or review by agents; the numbers are from my scripts alone. The formula itself was searched, implemented and reviewed for `formula_M_(t-1)_S_t.md`, and section 1, item 3 says why it carries over.
- **Inputs.** Everything is for inputs iid $\mathcal N(0,1)$.

## 7. Files

All in `hide/formula_MtSt/`:

- `fdata_mt.py` → `fdata_mt.txt`: the data, the two test sets with their resampled groups (`bench_mt_seed2.npz`, `bench_mt_seed5.npz`, about 10 minutes to build), the scoring, the best possible values.
- `formula_final_mt.py` → `formula_final_mt.txt`: the formula of section 1 with the printed numbers, the free coefficients per cell, the refits and variants of sections 4 and 5, the slopes on $M_t^+ - S_t^+$.
- `extra_rows_mt.py` → `extra_rows_mt.txt`: two rows of section 4 (the new-maximum case separate, and $e$ with a free phase).
