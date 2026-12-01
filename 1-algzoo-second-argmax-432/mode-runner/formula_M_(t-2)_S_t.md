# A formula for the runner coordinate from $M_{t-2}$, $S_t$ and their ages

2026-11-30. The companion of `formula_M_(t-1)_S_t.md` (same folder), with $M_{t-2}$ in place of $M_{t-1}$. It uses that report's formula wherever it applies and refers to it instead of repeating it. Scripts and outputs are in `hide/formula_Mpp/` (section 7).

## 1. Result

**Notation used in this section.** As in `formula_M_(t-1)_S_t.md`, section 1, with these changes.

- $M_{t-2}$ is the largest of $x_0..x_{t-2}$, and $a_M$ is its age, in $2..t$. $S_t$, the second largest of $x_0..x_t$, and its age $a_S$ ($0..t$) are unchanged. Ages are counted back from the current step $t$: the input $x_{t-a}$ has age $a$.
- $M_{t-2}^+ = \max(M_{t-2}, 0)$, $S_t^+ = \max(S_t, 0)$; $\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise.
- The two newest inputs are $x_{t-1}$ and $x_t$. Since $M_{t-2}$ is older than both, the two values split the states into three *configurations*:
  - **below**: $S_t < M_{t-2}$. Both newest inputs are below $M_{t-2}$, so $M_t = M_{t-1} = M_{t-2}$.
  - **one over**: $S_t = M_{t-2}$ (the same input, so $a_S = a_M$). Exactly one of $x_{t-1}$, $x_t$ is above $M_{t-2}$ and is the new maximum; which one is not fixed.
  - **two over**: $S_t > M_{t-2}$. Both newest inputs are above $M_{t-2}$; $S_t$ is the smaller of the two ($a_S \le 1$) and the larger one, $M_t$, is not fixed.
- $g(e) = \cos(42.75°\,(e - 2.84))$ is the cosine of `formula_M_(t-1)_S_t.md`, with $e$ the age of the older input when the newer one arrived.

**Question.** The formula of `formula_M_(t-1)_S_t.md`, but from $M_{t-2}$, $S_t$ and their ages.

**1. From the two values alone** (5 fitted numbers, one formula per configuration):

$$\zeta_{\text{runner}} \approx \begin{cases} 1.90\,M_{t-2}^+ + 5.51\,S_t^+ & \text{below,} \\ 6.71\,S_t^+ & \text{one over,} \\ 1.60\,M_{t-2}^+ + 5.49\,S_t^+ & \text{two over.} \end{cases} \tag{1}$$

This leaves 9.0% of the variance of $\zeta_{\text{runner}}$; the best possible function of the two values leaves 8.9%, against 9.8% for $(M_{t-1}, S_t)$. The configuration is a function of the two values, so the values alone already tell whether a new maximum arrived in the last two steps.

**2. With the two ages** (7 fitted numbers and one fitted phase). In the configuration below, equation (3) of `formula_M_(t-1)_S_t.md` unchanged, with $M_{t-2}$ in place of $M_{t-1}$ (here $a_M \ge 2$, so its term $\mathbf 1[a_M = 1]$ is 0):

$$\zeta_{\text{runner}} \approx 0.9735^{\max(\min(a_S, a_M) - 2,\,0)}\Big(1.93\,M_{t-2}^+ + \big(5.04 + 1.59\,g(|a_S - a_M|) + 1.17\,\mathbf 1[|a_S - a_M| = 1]\big)\,S_t^+\Big) - 1.17\,\mathbf 1[a_S \le 1]\,S_t^+ . \tag{2}$$

One over:

$$\zeta_{\text{runner}} \approx \big(5.79 + 1.82\cos(42.75°\,(a_M - 3.34)) + 0.78\,\mathbf 1[a_M = 2]\big)\,S_t^+ . \tag{3}$$

Two over:

$$\zeta_{\text{runner}} \approx \big(5.67 - 0.40\,\mathbf 1[a_S = 1]\big)\,S_t^+ + \big(1.05 + 1.34\cos(42.75°\,(a_M - 3.25))\big)\,M_{t-2}^+ . \tag{4}$$

This leaves 4.53% of the variance (second test set 4.53%); the best possible function of the four quantities leaves 4.06%, against 3.49% for $(M_{t-1}, S_t)$ with their ages. Scale-free (section 3) it leaves 18.8%, against 17.3% for the best possible function.

**3. Where the terms come from.** Every term follows from the formula of `formula_M_(t-1)_S_t.md`; only the numbers of equations (3) and (4) are refitted. With no fitted number at all (section 5.2) the formula leaves 4.81%.

- *Below.* The four quantities are exactly those of `formula_M_(t-1)_S_t.md`, since $M_{t-1} = M_{t-2}$ with the same age. Refitting the five numbers of equation (2) on these states lowers the variance left by only 0.03 points.
- *One over.* The new maximum is $x_t$ or $x_{t-1}$, each in half of the states (50.04%). If it is $x_t$, `formula_M_(t-1)_S_t.md` gives its diagonal, $(5.65 + 1.59\,g(a_M))\,S_t^+$. If it is $x_{t-1}$, it gives its off-diagonal formula with the new maximum one step old and $e = a_M - 1$: $0.76\,M_t^+ + (5.04 + 1.59\,g(a_M - 1) + 1.17\,\mathbf 1[a_M = 2])\,S_t^+$. The average of the two cosines is one cosine with half a step more phase and $\cos(21.4°) = 0.93$ of the amplitude: $\tfrac12(g(a_M) + g(a_M - 1)) = 0.93\cos(42.75°\,(a_M - 3.34))$. With $M_t$ replaced by $S_t$, the average is $(5.73 + 1.48\cos(42.75°\,(a_M - 3.34)) + 0.59\,\mathbf 1[a_M = 2])\,S_t^+$. The fit raises the level by 0.06, the amplitude to 1.82 and the step term to 0.78. Part of the rise is the size of the new maximum, which is not fixed: it is on average 0.66 $S_t$ above $S_t$, and it enters with 0.76 in half of the states.
- *Two over.* If $a_S = 1$, $x_t$ overtook the maximum $x_{t-1}$, and the diagonal of `formula_M_(t-1)_S_t.md` gives $(5.65 + 1.59\,g(1))\,S_t^+ = 5.96\,S_t^+$. If $a_S = 0$, $x_t$ is a new runner-up behind $x_{t-1}$, and the off-diagonal formula gives $0.76\,M_t^+ + 5.35\,S_t^+$, about $6.11\,S_t^+$. In both cases $M_{t-2}$ is the *old runner-up*, the runner-up just before the event, which the earlier formula could not see. As in `formula_M_(t-1)_S_t.md`, section 7, the coordinate holds a mixture of the new and the old runner-up. Equation (4) moves part of the weight from $S_t$ (5.67 and 5.27 instead of 6.11 and 5.96) to $M_{t-2}$, with a share that follows the clock phase of $M_{t-2}$'s age. The fitted phase, 3.25, is close to the 3.34 of the configuration one over; it is fitted, not derived.

**4. What is lost against $(M_{t-1}, S_t)$** (4.06% against 3.49% for the best possible functions) is almost all in the configuration one over: there the best possible function leaves 2.16% of the total, and with the true $M_t$ and the knowledge which of the two newest inputs is the new maximum, the formula of `formula_M_(t-1)_S_t.md` leaves 1.64% (section 5.1). The step on which the new maximum arrived sets the clock phase of the write.

## 2. Definitions

As in `formula_M_(t-1)_S_t.md`, section 2, with $M_{t-2}$ and its age $a_M \in 2..t$ in place of $M_{t-1}$ and its age. Population: (sequence, $t$) with inputs iid $\mathcal N(0,1)$ and $t$ uniform on $2..9$. At $t = 2$, $M_{t-2} = x_0$.

| configuration | condition | share of states |
|---|---|---|
| below | $S_t < M_{t-2}$ | 64.3% |
| one over | $S_t = M_{t-2}$ ($a_S = a_M$) | 25.7% |
| two over | $S_t > M_{t-2}$ ($a_S \le 1$) | 10.0% |

## 3. How a formula is scored

There is no exact conditional sampler for this pair, so the test sets of the other two formula reports cannot be built. Instead:

- **Variance left** of a formula $f$ is $\mathrm E[(\zeta_{\text{runner}} - f)^2]/\mathrm{Var}(\zeta_{\text{runner}})$ on 5,000,000 natural test states (seed 2; second test set seed 5). The formulas were fitted on 2,000,000 other states (seed 1). The standard error of a variance left is about 0.01 points.
- **Best possible** is $\mathrm E[\mathrm{Var}(\zeta_{\text{runner}} \mid M_{t-2}, S_t, a_M, a_S)]/\mathrm{Var}$, estimated by nearest neighbours as for Table 12 of `report.md`: each test state is matched with its $k$-th nearest test state ($k = 1, 2, 4, 8$) in the plane of the two values that has the same two ages and configuration, and the half mean squared difference is extrapolated to distance 0. It gives 4.06% (second test set 4.05%), and 4.05% on the 20,000,000 states of `report.md`, Table 12.
- **Scale-free**: the same for the ratio $\zeta_{\text{runner}}/M_{t-2}$, on the states with $M_{t-2} > 0.2$ and $S_t > 0.2$ (both conditions, since $M_{t-2}$ can be below $S_t$ here). It is not comparable with the scale-free numbers of the other formula reports, which divide by $M_{t-1}$ or $M_t$ on other sets of states.

## 4. The formula of the two values

| model | fitted numbers | variance left (seed 2) | (seed 5) | scale-free |
|---|---|---|---|---|
| best possible function of the two values | – | 8.87% | 8.85% | |
| equation (1) | 5 | 8.99% | 8.97% | 32.1% |

By configuration, as a share of the total variance: below 4.91%, one over 3.77%, two over 0.31%.

## 5. The formula with the ages

### 5.1 How well it fits

Variance left on the test set (seed 2), as a share of the total variance, per configuration; the three entries add up to the total (`formula_final_mpp.txt`, `explore_mpp.txt`).

| | all states | below | one over | two over |
|---|---|---|---|---|
| best possible | 4.06% | 1.73% | 2.16% | 0.17% |
| free coefficients of $M_{t-2}^+$ and $S_t^+$ in every cell of configuration and the two ages | 4.29% | 1.87% | 2.18% | 0.23% |
| the formula of section 1, equations (2)–(4) | 4.53% | 2.10% | 2.18% | 0.25% |
| the same with no fitted number (section 5.2) | 4.81% | 2.10% | 2.31% | 0.39% |
| the formula of the two values, equation (1) | 8.99% | 4.91% | 3.77% | 0.31% |
| for comparison: the formula of `formula_M_(t-1)_S_t.md` with the true $M_{t-1}$ and its age (not available from these four quantities) | 4.00% | 2.10% | 1.64% | 0.26% |

- In the configuration one over the formula is as good as possible (2.18% against 2.16%).
- Most of what is left above the best possible is in the configuration below, where equation (2) is that of `formula_M_(t-1)_S_t.md`; that report has the same gap (4.02% against 3.49%, section 5.3 there).

The coefficient of $S_t^+$ in the configuration one over, by the age $a_M$ of the overtaken maximum: free fit (seed 1), equation (3), and the average of section 1, item 3, with no fitted number:

| $a_M$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| free | 7.56 | 7.52 | 7.44 | 6.42 | 5.04 | 4.11 | 4.10 | 4.80 |
| equation (3) | 7.55 | 7.55 | 7.39 | 6.38 | 5.06 | 4.12 | 4.07 | 4.93 |
| average, no fitted number | 7.11 | 7.16 | 7.03 | 6.21 | 5.13 | 4.37 | 4.33 | 5.03 |

### 5.2 Variants

Equation (2) unchanged in all rows; the numbers of the other two configurations fitted on seed 1 (`candidates_mpp.txt`).

| model | fitted numbers | variance left (seed 2) | (seed 5) | scale-free |
|---|---|---|---|---|
| no fitted number: one over the average of section 1, item 3, two over $5.96\,S_t^+$ ($a_S = 1$) or $6.11\,S_t^+$ ($a_S = 0$) | 0 | 4.81% | 4.80% | 20.9% |
| one over: level fitted, amplitude and step term from the average; two over: $S_t^+$ per $a_S$ | 3 | 4.73% | 4.73% | 20.3% |
| one over: level, cosine and $\mathbf 1[a_M = 2]$ fitted; two over as before | 5 | 4.67% | 4.66% | 19.8% |
| plus a constant coefficient of $M_{t-2}^+$ in two over (1.60) | 6 | 4.59% | 4.58% | 19.3% |
| plus its cosine in $a_M$: equations (3) and (4) | 7 + phase | 4.53% | 4.53% | 18.8% |
| the same with the phase in two over fitted by least squares (a sine term) instead of on a grid | 8 | 4.53% | 4.53% | 18.8% |

Refitting the five numbers of equation (2) on the configuration below gives 1.91, 5.18, 1.40, 1.14, 1.24 (printed: 1.93, 5.04, 1.59, 1.17, 1.17) and lowers its variance left from 2.10% to 2.07% of the total (`refit_below_mpp.txt`).

## 6. Checks and limits

- **Not done:** no independent search, re-implementation or review by agents; the numbers are from my scripts alone.
- **The best possible values are estimates.** They come from nearest neighbours, not from exact resampling. The same estimator reproduced the exact values of the four pairs of `report.md`, Table 12, to within 0.05 points.
- **Inputs.** Everything is for inputs iid $\mathcal N(0,1)$.

## 7. Files

All in `hide/formula_Mpp/`:

- `fdata_mpp.py` → `fdata_mpp.txt`: the data ($M_{t-2}$, $S_t$, their ages, the configuration, and for checks $M_t$, $M_{t-1}$, $S_{t-1}$ and their ages), the scoring, and the nearest-neighbour estimate of the best possible values (about 1 minute).
- `explore_mpp.py` → `explore_mpp.txt`: the formula of `formula_M_(t-1)_S_t.md` with the true $M_{t-1}$ (the comparison row of section 5.1), the version with no fitted number, free coefficients per cell, and the free coefficients by age in the configurations one over and two over.
- `candidates_mpp.py` → `candidates_mpp.txt`: the variants of section 5.2.
- `refit_below_mpp.py` → `refit_below_mpp.txt`: equation (2) refitted on the configuration below.
- `formula_final_mpp.py` → `formula_final_mpp.txt`: equations (1)–(4) with the printed numbers on both test sets, the table of section 5.1 by $a_M$, the share of $x_t$ among the new maxima in one over, and the new maximum's mean excess over $S_t$.
