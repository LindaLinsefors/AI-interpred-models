# What the runner mode stores. Step 1: how much of it do $M_{t-1}$, $S_{t-1}$, $M_t$, $S_t$ fix?

2026-11-25. Terms are defined in section 2. Scripts, their printed outputs and the notes of the checking agents are in `hide/` (section 9).

## 1. Result

**Questions.** Is the runner coordinate $\zeta_{\text{runner}}(t)$ a function of the four values $M_{t-1}$, $S_{t-1}$, $M_t$, $S_t$ (the largest and second largest of $x_0..x_{t-1}$, and of $x_0..x_t$)? Which of the four does it need? What is left when only $M_{t-1}$ and $S_{t-1}$ are fixed?

**Test.** A *state* is an input sequence together with a step $t$. Groups of states were built that share chosen values exactly, while everything else about the input is drawn anew from its exact conditional distribution. The variance of $\zeta_{\text{runner}}$ within a group, averaged over the groups, is what the chosen values leave open. The *variance left* is this average as a share of the variance of $\zeta_{\text{runner}}$ over all states (16.5). Below, $\zeta_{\text{runner}}$ is in units of $w_4 = 10.157$ (the input weight of neuron 4), the inputs are iid $\mathcal N(0,1)$ unless uniform inputs (iid on $(-1,1)$) are named, and the steps are $t = 2..9$.

1. **$\zeta_{\text{runner}}$ is not a function of the four values. How much they fix depends on the measure.**
   - With all four fixed, 8.2% of the variance is left (8.8% for uniform inputs). So no function of the four values can have $R^2$ above 0.918.
   - Much of that variance is the size of the inputs. For the ratio $\zeta_{\text{runner}}/M_t$, on the states with $S_{t-1} > 0$, the four values leave 25% of the variance.
   - For one set of four values, the standard deviation of $\zeta_{\text{runner}}$ is typically 16% of its mean (median over the states with $S_{t-1} > 0$).
2. **$M_t$ is not needed. The other three are.** A value is called needed if the variance left rises when it alone is no longer fixed. The rise is in percentage points of the total variance.

   | fixed | variance left | rise over all four |
   |---|---|---|
   | all four | 8.18% | |
   | all but $M_t$ | 8.20% | $+0.02 \pm 0.02$; at most 0.006 by a direct test (section 5) |
   | all but $M_{t-1}$ | 9.16% | $+0.98 \pm 0.02$ |
   | all but $S_{t-1}$ | 9.75% | $+1.56 \pm 0.02$ |
   | all but $S_t$ | 10.25% | $+2.06 \pm 0.02$ |

   **Table 1.** Variance left when one value is not fixed.

   Without $M_{t-1}$ the only thing left open is which of $M_t$ and $S_t$ is the current input. So $M_{t-1}$ is needed as information about what arrived at step $t$, and not as a value.
3. **Only $M_{t-1}$ and $S_{t-1}$ fixed: 12.1% left** (12.2% in the larger independent run). Only $M_t$ and $S_t$: 13.2%. For uniform inputs these are 13.7% and 13.3%, so which of the two pairs fixes more depends on the input distribution. The best pair is $M_{t-1}$ with $S_t$: 9.75%, the same as "all but $S_{t-1}$" above, as it must be if $M_t$ adds nothing.
4. **A linear combination comes close to the best possible function.** With $M^+ = \max(M, 0)$ and likewise for $S$, the fit $\zeta_{\text{runner}} \approx 1.67\,M_{t-1}^+ + 2.42\,S_{t-1}^+ + 3.39\,S_t^+$ has $R^2 = 0.916$, where the best function of the four values has $R^2 = 0.918$.
5. **Most of what the four values leave open is when the values arrived.** With the step $t$ and the ages of $M_{t-1}$ and $S_{t-1}$ fixed as well, 1.7% is left (6% for the ratio $\zeta_{\text{runner}}/M_t$). With the three largest inputs and their ages fixed 0.5% is left, with the four largest 0.07%.
6. **The four values fix early states better than late ones.** The variance left, as a share of the variance at that step, is 2.7% at $t = 2$ and 17.7% at $t = 9$. At $t = 2$ this is by construction: the four values are then nearly the whole input.
7. **Scale.** The network has no biases, so multiplying all inputs by a positive factor multiplies $\zeta_{\text{runner}}$ by the same factor. A law for it has to be homogeneous of degree 1 in the inputs. The form $c\,(M_{t-1} - S_{t-1})/M_{t-1}$ of your message is of degree 0, so it could only describe a ratio such as $\zeta_{\text{runner}}/M_t$.

The numbers of items 1 to 3 for normal inputs were reproduced by agents that did not see my scripts, and the 8.8% for uniform inputs by a reviewer's own resampling (section 7). The 25% of item 1 was measured by a reviewer and then by my script.

## 2. Definitions

The network is $h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1})$, $h_{-1} = 0$, $t = 0..9$, with $w = W_{ih}$ and $W = W_{hh}$. The notation is that of `mechanistic-report/report_v2.md`.

- $\bar{\mathrm P}$ is the set of the 13 neurons other than the pulse neurons 4, 5, 9.
- The *resting map* is $A = W[\bar{\mathrm P},\bar{\mathrm P}]$. The *runner mode* is its eigenvector with the eigenvalue 0.9735, and $\ell_{\text{runner}}$ is the matching left eigenvector, scaled so that $\ell_{\text{runner}}^\top W[\bar{\mathrm P},4] = 1$.
- The *runner coordinate* is $\zeta_{\text{runner}}(t) = \ell_{\text{runner}}^\top h_t[\bar{\mathrm P}]$. Every number given for it below is in units of $w_4 = 10.157$, the input weight of neuron 4.
- $M_t \ge S_t$ are the largest and the second largest of $x_0..x_t$, the *maximum* and the *runner-up*. *The four values* are $M_{t-1}$, $S_{t-1}$, $M_t$, $S_t$; they exist for $t \ge 2$.
- $[y]_+ = \max(y, 0)$ is the positive part, and $M^+$, $S^+$ are short for $[M]_+$, $[S]_+$.
- A *state* is an input sequence together with a step $t$. The population is: inputs iid $\mathcal N(0,1)$, and the steps $t = 2..9$ of every sequence with equal weight. Results for inputs iid uniform on $(-1, 1)$ are marked as such.
- The *case* of a state says where the current input $x_t$ falls. The four values determine it.

  | case | condition | consequence | share of states |
  |---|---|---|---|
  | below | $x_t < S_{t-1}$ | $M_t = M_{t-1}$, $S_t = S_{t-1}$ | 64.3% |
  | new runner-up | $S_{t-1} < x_t < M_{t-1}$ | $M_t = M_{t-1}$, $S_t = x_t$ | 17.9% |
  | new maximum | $x_t > M_{t-1}$ | $M_t = x_t$, $S_t = M_{t-1}$ | 17.9% |

  **Table 2.** The three cases.

- The *age* of an input at step $t$ is the number of steps since it arrived: $x_{t-a}$ has age $a$. "The age of $M_{t-1}$" is the age, at step $t$, of the input that holds this value.
- Neuron groups, as in `report_v2.md`: the *comparators* are neurons 1, 6, 7, 8, each of which is zero when $x_t$ exceeds its threshold $\theta_n(t)$. The *pulse neurons* are 4, 5, 9. Neuron 4 fires at the step of a new maximum, neurons 5 and 9 one step after it, and neuron 5 also one step after a new runner-up or an input just below the runner-up. The other nine neurons are the *wave neurons*.

Over the population, $\zeta_{\text{runner}}$ has mean 5.60 and variance 16.48 (standard deviation 4.06). For uniform inputs the mean is 3.56 and the variance 5.12.

## 3. Method

**Variance left.** For a list $q$ of quantities of a state, let

$$V(q) = \mathrm E\big[\mathrm{Var}(\zeta_{\text{runner}} \mid q)\big]$$

be the variance of $\zeta_{\text{runner}}$ among states that share the values in $q$, averaged over the population. If $\zeta_{\text{runner}}$ were a function of $q$, $V(q)$ would be 0. By the law of total variance

$$\mathrm{Var}(\zeta_{\text{runner}}) = \mathrm{Var}\big(\mathrm E[\zeta_{\text{runner}} \mid q]\big) + V(q),$$

so the best function of $q$, which is $\mathrm E[\zeta_{\text{runner}} \mid q]$, has $R^2 = 1 - V(q)/\mathrm{Var}(\zeta_{\text{runner}})$. The *variance left* is $V(q)/\mathrm{Var}(\zeta_{\text{runner}})$. Such a function may use exact equalities between the values, for example $S_t = S_{t-1}$, to read off the case.

**Exact resampling.** No two sampled states share their four values, so the states are constructed. Take $q$ from a sampled state. Draw 32 fresh states from the population conditional on $q$. Take the unbiased variance of $\zeta_{\text{runner}}$ within this group. Average over 200,000 groups.

With $q$ = the four values, the fresh states are drawn as follows. $F$ is the cumulative distribution function of one input.

1. The step: $P(t \mid q) \propto t\,(t-1)\,F(S_{t-1})^{t-2}$ on $t = 2..9$. There are $t\,(t-1)$ ways to place $M_{t-1}$ and $S_{t-1}$ among the $t$ earlier inputs, and the other $t - 2$ have to be below $S_{t-1}$. The current input contributes the same factor at every $t$.
2. The steps at which $M_{t-1}$ and $S_{t-1}$ arrived: two different steps among $0..t-1$, all choices equally likely.
3. The other $t - 2$ earlier inputs: iid from the input distribution cut off above at $S_{t-1}$.
4. The current input: $x_t = S_t$ in the case new runner-up, $x_t = M_t$ in the case new maximum, and one more input below $S_{t-1}$ in the case below.

For every other $q$ the construction is of the same kind; it is written out in the docstrings of `hide/runner_given_four.py` and `hide/runner_subsets.py`. Where $q$ leaves the case open, the case is drawn with its conditional probability.

A state with fewer than ten inputs is run with zeros in front, because $h_t(x_0, \dots, x_t) = h_9(0, \dots, 0, x_0, \dots, x_t)$.

**Tests of the sampler.**

- The fixed values, recomputed from every fresh state, equal the given ones exactly.
- A sampled state and a fresh state drawn from its $q$ must have the same distribution. For twelve quantities ($\zeta_{\text{runner}}$, the four values, $x_t$, $t$, the two ages, the three cases) the mean of (fresh − own), divided by its standard error, is called $z$. It was computed for all 15 subsets of the four values on 2,000,000 states (`hide/check_exactness.py`). 44 of the 180 combinations are fixed or determined by $q$, which leaves 136 values: 9 have $|z| > 2$ and none $|z| > 3$ for normal inputs (7 and none for uniform inputs; 6 and 0.4 are expected by chance).
- The main run for normal inputs, with 200,000 groups, has 18 values with $|z| > 2$, 14 of them for the age of $M_{t-1}$, in 14 of the 15 subsets. These share the sampled states and so are one fluctuation; with 2,000,000 states that column is at most 1.7.
- The variance between the group means plus $V(q)$ equals the total variance.

## 4. All four values fixed

$V = 1.346 \pm 0.004$, which is 8.2% of 16.48. $\sqrt V = 1.16$ is the root-mean-square standard deviation of $\zeta_{\text{runner}}$ at fixed four values; over all states the standard deviation is 4.06.

- **Relative spread.** For one set of four values, divide the standard deviation of $\zeta_{\text{runner}}$ by its mean. Over the states with $S_{t-1} > 0$ this ratio has median 0.16 and quartiles 0.15 and 0.18.
- **The spread is unequal.** The standard deviation at fixed four values, estimated from the 32 states of each group, has quartiles 0.50, 0.86, 1.29 over the groups, and exceeds 1.80 in a tenth of them.
- **Size of the inputs.** Much of the variance of $\zeta_{\text{runner}}$ is the size of the inputs: the best function of $M_t$ alone explains 54.6% of it (section 5). The 8.2% that the four values leave is 18% of the 45.4% that $M_t$ leaves.
- **Without the size of the inputs.** Take the ratio $\zeta_{\text{runner}}/M_t$ on the states with $S_{t-1} > 0$ (75% of the states). It has mean 4.94 and variance 3.14. The four values leave a variance of 0.79, which is 25%; $M_t$ and $S_t$ alone leave 38%. So no function of the four values has $R^2$ above 0.75 for the ratio. A reviewer's run gives 25%, 30%, 38% left on the states with $S_{t-1} > 0$, $> 0.2$, $> 0.5$ (`hide/rev_sceptic/sc_scale.txt`). For uniform inputs the 25% is 26%.
- **States with a positive $S_{t-1}$**, for $\zeta_{\text{runner}}$ itself: $V = 1.66$, which is 12.6% of their variance of 13.17.

**By step.** Here $t$ is fixed in addition to the four values, and the variance left is relative to the variance of $\zeta_{\text{runner}}$ at that step. The last three rows split $V$(four values, $t$) by the case.

| $t$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| variance of $\zeta_{\text{runner}}$ at this step | 7.45 | 11.13 | 13.57 | 14.74 | 15.22 | 15.15 | 14.66 | 13.81 |
| $V$(four values, $t$) | 0.20 | 0.44 | 0.47 | 0.69 | 1.30 | 1.99 | 2.38 | 2.45 |
| variance left | 2.7% | 4.0% | 3.4% | 4.7% | 8.6% | 13.1% | 16.2% | 17.7% |
| $V$(four values, $t$), case below | 0.28 | 0.59 | 0.57 | 0.63 | 1.05 | 1.70 | 2.18 | 2.36 |
| $V$(four values, $t$), case new runner-up | 0.26 | 0.41 | 0.40 | 0.75 | 1.52 | 2.05 | 2.30 | 2.14 |
| $V$(four values, $t$), case new maximum | 0.05 | 0.17 | 0.22 | 0.89 | 2.33 | 3.62 | 3.90 | 3.44 |

**Table 3.**

- The cells of one step rest on about 25,000 groups, so their last digit is uncertain. At $t = 2$ and $t = 6$ my run gives 2.64% and 8.54%; the table has the last digit of the larger independent runs of section 7 (2.71% and 8.6%).
- Averaged over the steps, $V(\text{four values}, t) = 1.239$, which is 7.5% of the variance over all states.
- For uniform inputs the variance left by step is 2.2%, 3.7%, 3.5%, 5.2%, 10.2%, 16.2%, 20.7%, 22.7%.

**By case.** Here the variance left is relative to the variance of $\zeta_{\text{runner}}$ in the case.

| case | variance of $\zeta_{\text{runner}}$ in the case | $V$(four values) | variance left | relative spread (median, $S_{t-1} > 0$) |
|---|---|---|---|---|
| below | 16.47 | 1.36 | 8.2% | 0.15 |
| new runner-up | 12.33 | 1.07 | 8.7% | 0.16 |
| new maximum | 12.54 | 1.58 | 12.6% | 0.25 |

**Table 4.**

The independent runs give 1.08 and 8.8% in the row new runner-up.

**Three examples.** 400,000 states with exactly these four values each. The last two columns are the fit of result 4 and the earlier law $1.9\,M_t + 5.5\,S_t^+$ of `report_v2.md` (quoted in section 8 below).

| $M_{t-1}$ | $S_{t-1}$ | $M_t$ | $S_t$ | case | mean of $\zeta_{\text{runner}}$ | standard deviation | 5% to 95% | $1.67\,M_{t-1} + 2.42\,S_{t-1} + 3.39\,S_t$ | $1.9\,M_t + 5.5\,S_t$ |
|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 0.5 | 1.5 | 0.5 | below | 5.362 | 0.893 | 3.92 to 6.39 | 5.41 | 5.60 |
| 1.5 | 0.5 | 1.5 | 1.0 | new runner-up | 6.917 | 1.135 | 5.06 to 8.42 | 7.10 | 8.35 |
| 1.0 | 0.5 | 1.5 | 1.0 | new maximum | 5.901 | 1.775 | 2.47 to 7.71 | 6.27 | 8.35 |

**Table 5.**

The fit of result 4 is within 0.4 of the mean in all three. The earlier law is 1.4 and 2.4 too high in the two states where $S_t$ has just changed.

## 5. Which of the four values are needed

**All 15 subsets.** $V$ and the variance left when exactly the listed values are fixed. "Best function" is $1 - V/\mathrm{Var}(\zeta_{\text{runner}})$, the largest $R^2$ that a function of the listed values can have. "Linear" is the $R^2$ of the least-squares combination of their positive parts, without intercept, fitted on 4,000,000 states.

| fixed | $V$ | variance left | $R^2$, best function | $R^2$, linear | variance left, uniform inputs |
|---|---|---|---|---|---|
| $M_{t-1}$, $S_{t-1}$, $M_t$, $S_t$ | 1.348 | 8.18% | 0.918 | 0.916 | 8.79% |
| $M_{t-1}$, $S_{t-1}$, $S_t$ | 1.351 | 8.20% | 0.918 | 0.916 | 8.76% |
| $S_{t-1}$, $M_t$, $S_t$ | 1.510 | 9.16% | 0.908 | 0.900 | 9.48% |
| $M_{t-1}$, $M_t$, $S_t$ | 1.606 | 9.75% | 0.9025 | 0.897 | 10.70% |
| $M_{t-1}$, $S_{t-1}$, $M_t$ | 1.688 | 10.25% | 0.898 | 0.879 | 11.48% |
| $M_{t-1}$, $S_t$ | 1.607 | 9.75% | 0.9025 | 0.895 | 10.75% |
| $M_{t-1}$, $S_{t-1}$ | 1.999 | 12.14% | 0.879 | 0.876 | 13.71% |
| $S_{t-1}$, $S_t$ | 2.096 | 12.72% | 0.873 | 0.853 | 10.94% |
| $M_t$, $S_t$ | 2.169 | 13.17% | 0.868 | 0.867 | 13.26% |
| $S_{t-1}$, $M_t$ | 2.196 | 13.33% | 0.867 | 0.865 | 14.78% |
| $M_{t-1}$, $M_t$ | 5.591 | 33.93% | 0.661 | 0.638 | 37.58% |
| $S_t$ | 2.690 | 16.33% | 0.837 | 0.824 | 14.56% |
| $S_{t-1}$ | 3.395 | 20.61% | 0.794 | 0.719 | 19.96% |
| $M_{t-1}$ | 5.797 | 35.19% | 0.648 | 0.635 | 39.01% |
| $M_t$ | 7.476 | 45.38% | 0.546 | 0.532 | 49.75% |

**Table 6.**

- The standard errors of $V$ are 0.004 to 0.005, except 0.010 to 0.013 for the three rows with 30% or more left.
- This table is from `hide/runner_subsets.py`, and sections 4 and 6 are from `hide/runner_given_four.py`. The two start from the same 200,000 sampled states and differ in the fresh draws, so the same quantity can differ in the last digit between sections (1.346 and 1.348 for the four values).
- "$M_t$ is not needed" holds once $M_{t-1}$ is fixed. Added to $S_{t-1}$, $S_t$ alone, $M_t$ lowers $V$ from 2.10 to 1.51, because it then stands in for $M_{t-1}$.

**Leaving one value out.** The rise is $V(\text{three values}) - V(\text{four values})$, with its standard error from the differences group by group. It is given as a difference of $V$ and in percentage points of the variance of $\zeta_{\text{runner}}$ over all states (16.48 for normal, 5.12 for uniform inputs).

| left out | $V$ | rise of $V$ | rise in points | rise of $V$, uniform | rise in points, uniform |
|---|---|---|---|---|---|
| $M_t$ | 1.351 | $+0.003 \pm 0.003$ | $+0.02 \pm 0.02$ | $-0.001 \pm 0.001$ | $-0.02 \pm 0.02$ |
| $M_{t-1}$ | 1.510 | $+0.162 \pm 0.003$ | $+0.98 \pm 0.02$ | $+0.035 \pm 0.001$ | $+0.69 \pm 0.02$ |
| $S_{t-1}$ | 1.606 | $+0.258 \pm 0.004$ | $+1.56 \pm 0.02$ | $+0.098 \pm 0.001$ | $+1.91 \pm 0.02$ |
| $S_t$ | 1.688 | $+0.340 \pm 0.004$ | $+2.06 \pm 0.02$ | $+0.138 \pm 0.001$ | $+2.70 \pm 0.02$ |

**Table 7.**

The rises are 12%, 19% and 25% of $V$(four values) for $M_{t-1}$, $S_{t-1}$ and $S_t$. A true rise cannot be negative; the $-0.001$ is noise.

What becomes free when a value is left out:

- $M_t$: the size of a new maximum, $x_t$ anywhere above $M_{t-1}$.
- $M_{t-1}$: where $S_t > S_{t-1}$, which of the two is the current input. Either $x_t = S_t$ (new runner-up, $M_{t-1} = M_t$) or $x_t = M_t$ (new maximum, $M_{t-1} = S_t$). The two are equally likely.
- $S_{t-1}$: at a new maximum, the old runner-up, anywhere below $M_{t-1}$. Otherwise, whether $S_t$ has just arrived, and if so the old runner-up, anywhere below $S_t$.
- $S_t$: where $M_t = M_{t-1}$, $x_t$ anywhere below $M_{t-1}$, so whether there is a new runner-up and how large it is.

The same $V$, split by the case of the state that the group was made from:

| fixed | below | new runner-up | new maximum |
|---|---|---|---|
| all four | 1.36 | 1.07 | 1.58 |
| all but $M_t$ | 1.37 | 1.07 | 1.58 |
| all but $M_{t-1}$ | 1.36 | 1.77 | 1.80 |
| all but $S_{t-1}$ | 1.63 | 1.28 | 1.85 |
| all but $S_t$ | 1.72 | 1.71 | 1.58 |

**Table 8.**

Where the other three values determine the one left out, a cell repeats the first row, up to the sampling error of about 0.01. In the row "all but $M_{t-1}$" the cells new runner-up and new maximum estimate the same number, because the two cases are then equally likely.

**Why $M_t$ is not needed.** $M_t$ differs from $M_{t-1}$ only when $x_t$ is a new maximum, and $\zeta_{\text{runner}}(t)$ hardly depends on how large that new maximum is.

- Direct test: in states with a new maximum, redraw only $x_t$ (anywhere above $M_{t-1}$) and keep every other input. $x_t$ then has variance 0.29, and $\zeta_{\text{runner}}$ has variance 0.0052. Leaving $M_t$ out can therefore raise $V$ by at most $0.179 \times 0.0052 = 0.0009$, which is 0.006% of the variance. This is an upper bound because the mean over the earlier inputs varies with $x_t$ no more than $\zeta_{\text{runner}}$ does on average at fixed earlier inputs. (Uniform inputs: 0.0002.)
- This agrees with the update rule of `report_v2.md`, section 7 (quoted in section 8 below). A new maximum enters $\zeta_{\text{runner}}$ through neuron 4's pulse, one step later. At its own step it acts through the input term ($+0.101$ per unit of $x_t$) and through the comparators it switches off, whose coefficients sum to $-0.08$, so the two nearly cancel when all four comparators are off.
- An exception found by a reviewer (`hide/rev_sceptic/sc_checks.txt`, one run): when the overtaken maximum was 6 to 8 steps old (9% of new maxima), not all comparators are switched off, and $\zeta_{\text{runner}}$ falls by 0.1 to 0.4 per unit of $x_t$ on average. The variance from redrawing $x_t$ is then 0.01 to 0.09, against 0.0003 to 0.0008 when the overtaken maximum was 1 to 4 steps old.

**Linear combinations.** For all four values, for the three needed ones and for the pairs $M_{t-1}, S_{t-1}$ and $M_t, S_t$, the linear combination is within 0.003 of the best function. So the dependence on these values is nearly linear, and what a linear fit misses is almost all outside the four values.

- For the three needed values the coefficients are $1.67$, $2.42$, $3.39$ for $M_{t-1}^+$, $S_{t-1}^+$, $S_t^+$ (uniform inputs: $1.54$, $2.40$, $3.66$, with $R^2 = 0.910$ of a possible 0.912). With all four values the coefficient of $M_t^+$ is $-0.09$.
- In a state where nothing changes ($S_t = S_{t-1}$) the three-value fit reads $1.67\,M^+ + 5.81\,S^+$, close to the earlier $1.9\,M + 5.5\,S^+$ (section 8).
- A reviewer measured how far the fit is from the best function (`hide/rev_sceptic/sc_checks.txt`): 0.10 in the case below, 0.24 at a new runner-up and 0.30 at a new maximum (root mean square), against the spread of 1.16 at fixed four values. For the ratio $\zeta_{\text{runner}}/M_t$ on the states with $S_{t-1} > 0$ the linear fit has $R^2$ 0.725 of a possible 0.748.

## 6. What the four values leave open

Further quantities are fixed in addition to the four values. The last two rows fix other sets, which determine the four values.

| fixed | $V$ | variance left | variance left, uniform inputs |
|---|---|---|---|
| the four values | 1.346 | 8.2% | 8.8% |
| and the step $t$ | 1.239 | 7.5% | 8.0% |
| and $t$, and the age of $M_{t-1}$ | 0.676 | 4.1% | 4.7% |
| and $t$, and the age of $S_{t-1}$ | 1.032 | 6.3% | 6.7% |
| and $t$, and both ages | 0.281 | 1.7% | 2.3% |
| and $t$, both ages, and $x_t$ | 0.277 | 1.7% | 2.3% |
| the three largest of $x_0..x_t$, their ages, and $t$ | 0.076 | 0.46% | 0.67% |
| the four largest of $x_0..x_t$, their ages, and $t$ | 0.011 | 0.07% | 0.08% |

**Table 9.**

- In the cases new runner-up and new maximum, the four values with both ages and $t$ are the three largest inputs with their ages. What is left there is $V = 0.10$, against 0.38 in the case below, where the third largest input is still free.
- $x_t$ itself adds almost nothing once the rest is fixed.
- For the ratio $\zeta_{\text{runner}}/M_t$ on the states with $S_{t-1} > 0$, the row with $t$ and both ages leaves 6.1% (four values alone: 25%).
- The two ages together remove more than the sum of what each removes alone (5.8 points against 3.4 + 1.3), so they interact.

A reviewer split the interaction of the two ages further with an implementation of its own (`hide/rev_sceptic/sc_ages.txt`, 150,000 groups of 16; it reproduces the rows of Table 9). Points removed from the row "and the step $t$", each $\pm 0.03$:

| also fixed | points removed |
|---|---|
| the age of $M_{t-1}$ | 3.41 |
| the age of $S_{t-1}$ | 1.22 |
| both ages | 5.82 |
| only the difference of the two ages | 3.86 |
| only which of the two is older | 0.73 |
| only whether $M_{t-1}$ is one step old | 1.55 |

**Table 10.**

- The interaction is in the case below: there the age of $M_{t-1}$ alone lowers $V$ from 1.32 to 0.93, the difference of the two ages alone to 0.63, and both ages to 0.39.
- In the cases new runner-up and new maximum the age of $M_{t-1}$ alone does nearly everything: $0.93 \to 0.21$ and $1.27 \to 0.24$, against 0.10 with both ages.
- The step itself is not needed: with both ages fixed and $t$ free, 1.80% is left, against 1.73% with $t$ fixed.

### Pairs with the ages of their two inputs

Your later follow-ups: fix one maximum and one runner-up, and also when each arrived, or when only one of them arrived.

**The ages.** All four are counted back from the current step $t$: the input $x_{t-a}$ has age $a$, and $x_t$ has age 0.

| age of | definition | range |
|---|---|---|
| $M_t$ | the $a$ with $x_{t-a} = M_t$ | $0..t$; 0 exactly when $x_t$ is a new maximum |
| $S_t$ | the $a$ with $x_{t-a} = S_t$ | $0..t$; 0 exactly when $x_t$ is a new runner-up |
| $M_{t-1}$ | the $a$ with $x_{t-a} = M_{t-1}$ | $1..t$ |
| $S_{t-1}$ | the $a$ with $x_{t-a} = S_{t-1}$ | $1..t$ |

**Table 11.**

- So the ages of $M_{t-1}$ and $S_{t-1}$ are one larger than they were at step $t - 1$. Counting them from $t - 1$ instead would fix the same information.
- The step $t$ itself is free unless it is named. Fixing an age then only says that $t$ is at least that age.
- When $x_t$ is a new maximum, $S_t$ and $M_{t-1}$ are the same input and have the same age. When $x_t$ is below $S_{t-1}$, the ages of $M_t$ and $M_{t-1}$ are equal, and so are those of $S_t$ and $S_{t-1}$.
- Tables 12 and 13 also use older values: $M_{t-k}$ and $S_{t-k}$ are the largest and second largest of $x_0..x_{t-k}$, for $k = 2, 3$. Their ages are also counted back from $t$, so they lie in $k..t$. When $t - k < 0$ (for $M$) or $t - k < 1$ (for $S$) the value does not exist; "does not exist" is then treated as a value of its own. This affects only $t = 2$ ($M_{t-3}$, $S_{t-2}$) and $t = 2, 3$ ($S_{t-3}$), and keeps the population the same as for the other tables.
- "When it arrived" could also be read as the step $t - a$ at which the input arrived. With $t$ fixed the two readings fix the same thing. With $t$ free they do not, and the arrival steps fix less: a reviewer's nearest-neighbour estimates with both arrival steps fixed and $t$ free are $V = 1.24$, $1.05$, $1.48$, $1.69$ for the four pairs in the order of the tables below, against $0.57$, $0.57$, $1.19$, $1.41$ with both ages (`hide/v7_pairs_ages_review/v7_positions_normal.txt`). The ages are the natural choice, because the state does not know the step (`report_v2.md`, section 2.3).

**Variance left.** The first four rows are from exact resampling (scripts `hide/runner_pairs_ages.py` and `hide/runner_pairs_one_age.py`, 200,000 groups of 32; the standard errors are 0.02 to 0.04 points). The other twelve rows, which use $M_{t-2}$, $M_{t-3}$, $S_{t-2}$ or $S_{t-3}$, are from nearest neighbours among 20,000,000 natural states (`hide/runner_pairs_lags.py`, output `hide/runner_pairs_lags_normal.txt`): each state is paired with its $k$-th nearest state in the plane of the two values that has the same fixed ages (and $t$), half the mean of $(y_i - y_j)^2$ is taken for $k = 1, 2, 4, 8$ and extrapolated to distance 0. This is the estimator a reviewer used to check the first four rows (section "Checks of the columns with both ages" below). The same script gives the first four rows to within 0.05 points of the values shown; standard errors are 0.003 to 0.013 points, and $k = 1$ and the extrapolation differ by at most 0.02 points.

| pair | pair alone | with the age of its maximum | with the age of its runner-up | with both ages | with both ages and $t$ |
|---|---|---|---|---|---|
| $M_t$, $S_t$ | 13.1% | 7.9% | 11.4% | 3.5% | 3.3% |
| $M_{t-1}$, $S_t$ | 9.7% | 7.0% | 6.9% | 3.5% | 3.3% |
| $M_{t-1}$, $S_{t-1}$ | 12.2% | 9.7% | 11.0% | 7.2% | 7.1% |
| $M_t$, $S_{t-1}$ | 13.3% | 11.1% | 12.2% | 8.6% | 8.2% |
| $M_t$, $S_{t-2}$ | 16.9% | 14.8% | 16.4% | 13.9% | 13.4% |
| $M_t$, $S_{t-3}$ | 26.8% | 22.5% | 26.6% | 22.2% | 21.5% |
| $M_{t-1}$, $S_{t-2}$ | 14.1% | 12.3% | 13.6% | 11.4% | 11.2% |
| $M_{t-1}$, $S_{t-3}$ | 22.0% | 18.8% | 21.8% | 18.5% | 18.0% |
| $M_{t-2}$, $S_t$ | 8.9% | 6.7% | 5.6% | 4.1% | 3.9% |
| $M_{t-2}$, $S_{t-1}$ | 12.1% | 10.1% | 10.3% | 8.4% | 8.3% |
| $M_{t-2}$, $S_{t-2}$ | 17.0% | 14.7% | 16.5% | 13.9% | 13.9% |
| $M_{t-2}$, $S_{t-3}$ | 23.5% | 20.2% | 23.3% | 19.9% | 19.7% |
| $M_{t-3}$, $S_t$ | 12.2% | 10.2% | 9.2% | 7.9% | 7.9% |
| $M_{t-3}$, $S_{t-1}$ | 16.0% | 13.9% | 13.9% | 12.4% | 12.4% |
| $M_{t-3}$, $S_{t-2}$ | 23.4% | 21.1% | 22.7% | 20.7% | 20.7% |
| $M_{t-3}$, $S_{t-3}$ | 36.6% | 34.4% | 36.4% | 34.1% | 34.1% |

**Table 12.**

- **The newest runner-up matters most.** For every $M_{t-k}$, the variance left grows with the lag of $S$: with both ages, from 3.3–7.9% with $S_t$ to 18–34% with $S_{t-3}$.
- **The maximum may be older.** With $S_t$, the maxima $M_t$, $M_{t-1}$, $M_{t-2}$ leave 3.5%, 3.5%, 4.1% with both ages; only $M_{t-3}$ leaves clearly more (7.9%). Without ages, $M_{t-2}, S_t$ is the best pair of all (8.9%, against 9.7% for $M_{t-1}, S_t$).

The same as $V$:

| pair | pair alone | with the age of its maximum | with the age of its runner-up | with both ages | with both ages and $t$ |
|---|---|---|---|---|---|
| $M_t$, $S_t$ | 2.166 | 1.302 | 1.878 | 0.573 | 0.547 |
| $M_{t-1}$, $S_t$ | 1.604 | 1.148 | 1.143 | 0.572 | 0.547 |
| $M_{t-1}$, $S_{t-1}$ | 2.004 | 1.604 | 1.808 | 1.179 | 1.167 |
| $M_t$, $S_{t-1}$ | 2.192 | 1.826 | 2.005 | 1.411 | 1.356 |
| $M_t$, $S_{t-2}$ | 2.776 | 2.435 | 2.694 | 2.296 | 2.209 |
| $M_t$, $S_{t-3}$ | 4.415 | 3.704 | 4.381 | 3.650 | 3.536 |
| $M_{t-1}$, $S_{t-2}$ | 2.317 | 2.018 | 2.235 | 1.881 | 1.840 |
| $M_{t-1}$, $S_{t-3}$ | 3.618 | 3.091 | 3.586 | 3.039 | 2.971 |
| $M_{t-2}$, $S_t$ | 1.459 | 1.111 | 0.920 | 0.667 | 0.646 |
| $M_{t-2}$, $S_{t-1}$ | 1.998 | 1.669 | 1.697 | 1.376 | 1.367 |
| $M_{t-2}$, $S_{t-2}$ | 2.795 | 2.428 | 2.713 | 2.292 | 2.289 |
| $M_{t-2}$, $S_{t-3}$ | 3.877 | 3.328 | 3.845 | 3.278 | 3.250 |
| $M_{t-3}$, $S_t$ | 2.016 | 1.677 | 1.512 | 1.307 | 1.293 |
| $M_{t-3}$, $S_{t-1}$ | 2.626 | 2.291 | 2.291 | 2.041 | 2.035 |
| $M_{t-3}$, $S_{t-2}$ | 3.852 | 3.476 | 3.736 | 3.404 | 3.402 |
| $M_{t-3}$, $S_{t-3}$ | 6.029 | 5.666 | 5.994 | 5.617 | 5.618 |

**Table 13.**

For uniform inputs (first four pairs only; the twelve new rows exist only for normal inputs) the variance left is, in the order of the columns: 13.2%, 9.1%, 11.4%, 4.7%, 4.5% for $M_t, S_t$; 10.7%, 8.2%, 7.8%, 4.7%, 4.5% for $M_{t-1}, S_t$; 13.7%, 11.4%, 12.5%, 8.8%, 8.7% for $M_{t-1}, S_{t-1}$; 14.8%, 13.0%, 13.6%, 10.4%, 10.0% for $M_t, S_{t-1}$. With one age and $t$ fixed the numbers for normal inputs are 0.2 to 0.5 points below those with one age alone (`hide/runner_pairs_one_age_normal.txt`).

- **One age alone removes less than half of what both remove.** For $M_t, S_t$ the age of the maximum removes 5.2 points, the age of the runner-up 1.7, and both together 9.7. The two ages interact for each of the first four pairs, as in the table of section 6. For the pairs with older values the interaction is weaker; for $M_{t-2}, S_t$ the two ages together remove less than the sum of what each removes alone (4.8 points against 2.2 + 3.3).
- **Among the first four pairs, the age of the maximum matters more than the age of the runner-up**, except for $M_{t-1}, S_t$, where the two remove the same (2.8 points each). With $S_t$ and an older maximum ($M_{t-2}$, $M_{t-3}$) the age of the runner-up matters more.

$V$ with the two ages, split by the case of the state that the group was made from:

| pair, with the two ages | below | new runner-up | new maximum |
|---|---|---|---|
| $M_t$, $S_t$ | 0.39 | 0.82 | 0.98 |
| $M_{t-1}$, $S_t$ | 0.39 | 0.82 | 0.98 |
| $M_{t-1}$, $S_{t-1}$ | 1.11 | 1.95 | 0.65 |
| $M_t$, $S_{t-1}$ | 0.76 | 1.17 | 4.00 |
| for comparison: the four values, both ages of $M_{t-1}$, $S_{t-1}$, and $t$ | 0.38 | 0.10 | 0.10 |

**Table 14.**

A cell of this table is the variance within the case only where the fixed quantities reveal the case: all cells of the first two rows and of the last row, and the cell new maximum of the fourth row. In the other cells the groups mix cases, because $x_t$ is redrawn.

- **The ages help the pairs with $S_t$ most.** With their ages, $M_t, S_t$ and $M_{t-1}, S_t$ leave 3.5%, against 7.2% and 8.6% for the pairs with $S_{t-1}$. Fixing $t$ as well changes little.
- **$M_t, S_t$ and $M_{t-1}, S_t$ become the same set.** The ages say whether $x_t$ is a new maximum: $M_t$ then has age 0, and $S_t$ and $M_{t-1}$ are the same input. So each pair determines the other, except for the size of a new maximum, which does not matter (section 5).
- **What these two pairs still miss is $S_{t-1}$ at a new runner-up or new maximum.** In the case below they leave the same as the full set of section 6 (0.39 against 0.38). In the other two cases they leave 0.82 and 0.98 against 0.10, because the old runner-up is then the third largest input and is not fixed.
- **The pairs with $S_{t-1}$ miss what arrives at step $t$.** With $M_{t-1}, S_{t-1}$ and their ages, $x_t$ is free, and most is left where it is a new runner-up (1.95). With $M_t, S_{t-1}$ and their ages, the old maximum is free when $x_t$ is a new maximum (4.00).
- **Without the size of the inputs.** For the ratio $\zeta_{\text{runner}}/M_t$, on the states where the pair's runner-up value is positive, $M_t, S_t$ leave about 33% alone and 10% with their ages; $M_t, S_{t-1}$ leave about 32% and 18%. I give this only for the pairs that fix $M_t$, because otherwise the ratio varies with $M_t$ itself. The ratio has heavy tails for small $M_t$, so these numbers are good to two digits at most, and the two pairs use different sets of states ($S_t > 0$ and $S_{t-1} > 0$).
- **Checks of the columns with both ages.** An agent that did not see my script derived the sampling anew, with the same definition of the ages, and measured on 1,200,000 groups: $V = 0.569$, $0.570$, $1.182$, $1.406$ with both ages and $0.548$, $0.547$, $1.168$, $1.356$ with $t$ as well, in the order of the table ($\pm 0.002$; `hide/notes/measure_pairs-ages-exact.md`). A second agent tried to refute `hide/runner_pairs_ages.py` and confirmed all eight variants (`hide/notes/review_pairs-ages-script.md`): its own derivation, brute-force comparisons at 20 targets, nearest-neighbour estimates without any sampler ($0.570$, $0.570$, $1.182$, $1.406$), and a comparison cell by cell over all combinations of ages. 
- **Checks of the columns with one age.** An agent that did not see my script measured, on 400,000 groups, $V = 1.307$, $1.145$, $1.609$, $1.828$ with the age of the maximum and $1.879$, $1.142$, $1.811$, $2.010$ with the age of the runner-up, in the order of the table ($\pm 0.004$; `hide/notes/measure_pairs-one-age-exact.md`; a second run with other seeds agrees). A second agent tried to refute `hide/runner_pairs_one_age.py` and confirmed all eight combinations, with $t$ free and fixed (`hide/notes/review_pairs-one-age-script.md`): its own derivation against the code, brute-force comparisons, a test inside strata of the fixed quantities that rejects eleven deliberately broken copies of the sampler, and the same 16 values of $V$ from its own estimator (largest difference 1.9 standard errors for normal inputs, 1.5 for uniform).

## 7. Independent checks

Every checking agent worked from a written specification of the network, of $\zeta_{\text{runner}}$ and of the population, and did not see my scripts or the other agents' files. The exceptions are the agent whose task was to attack my script, and the reviewers of this report.

**All four values, and $M_t$, $S_t$ alone.**

| quantity | my script | exact resampling, derived anew | sampled states only: nearest neighbours | sampled states only: regression (upper bound) |
|---|---|---|---|---|
| variance of $\zeta_{\text{runner}}$ | 16.475 | $16.469 \pm 0.011$ | $16.467 \pm 0.003$ | |
| $V$(four values) | $1.346 \pm 0.004$ | $1.350 \pm 0.002$ | $1.352 \pm 0.001$ | $1.351 \pm 0.002$ |
| $V$(four values) by case: below, new runner-up, new maximum | 1.358, 1.068, 1.580 | 1.359, 1.083, 1.587 | 1.363, 1.080, 1.586 | 1.363, 1.080, 1.578 |
| $V$(four values, $t$) | $1.239 \pm 0.004$ | $1.235 \pm 0.002$ | $1.238 \pm 0.001$ | $1.237 \pm 0.002$ |
| $V$(four values, $t$) at $t = 2$ and at $t = 9$ | $0.197 \pm 0.002$, $2.448 \pm 0.015$ | 0.201, 2.437 | 0.201, 2.444 | 0.202, 2.446 |
| $V(M_t, S_t)$ | $2.170 \pm 0.005$ | $2.167 \pm 0.003$ | $2.170 \pm 0.001$ | $2.167 \pm 0.003$ |
| $V$(four values, $t$, both ages) | $0.281 \pm 0.002$ | $0.281 \pm 0.001$ | | |
| relative spread, median | 0.159 | 0.156 | 0.156 | |

**Table 15.**

- "Exact resampling, derived anew": 1,000,000 groups of 16 states. The agent derived the same conditional distribution as section 3.
- "Nearest neighbours": no resampling. For every sampled state the nearest other state in the four values is found, and half the mean squared difference of $\zeta_{\text{runner}}$ estimates $V$ (four samples of 16,000,000 states).
- "Regression": a linear fit per case plus gradient-boosted trees on its residual; the mean squared residual on held-out states cannot be below $V$.
- The median of the relative spread depends on how many states estimate each standard deviation. The value 0.156 is the converged one, and the quartiles 0.15 and 0.18 quoted in section 4 are from the same agents.
- Uniform inputs: a reviewer's own resampling gives $V$(four values) $= 0.449 \pm 0.001$, 8.78% (`hide/rev_numbers/check_four_uniform.txt`); my scripts give 0.450 and 0.4495.
- A reviewer's own implementation reproduces the rows of section 6 with one or both ages fixed: 4.1%, 6.3%, 1.7% (`hide/rev_sceptic/sc_ages.txt`).

**Subsets of the four values.**

| fixed | my script | exact resampling, derived anew | nearest neighbours | regression (upper bound) |
|---|---|---|---|---|
| all four | $1.348 \pm 0.004$ | $1.351 \pm 0.003$ and $1.353 \pm 0.003$ | 1.348 | 1.355 |
| all but $M_t$ | 1.351; rise $+0.003 \pm 0.003$ | rise $+0.0003 \pm 0.0002$ | 1.349 | 1.355 |
| all but $M_{t-1}$ | 1.510; rise $+0.162 \pm 0.003$ | rise $+0.166 \pm 0.001$ | 1.515 | 1.521 |
| all but $S_{t-1}$ | 1.606; rise $+0.258 \pm 0.004$ | rise $+0.258 \pm 0.002$ | 1.606 | 1.612 |
| all but $S_t$ | 1.688; rise $+0.340 \pm 0.004$ | rise $+0.342 \pm 0.002$ | 1.689 | 1.698 |
| $M_{t-1}$, $S_t$ | $1.607 \pm 0.005$ | $1.608 \pm 0.003$ | 1.607 | 1.612 |
| $M_{t-1}$, $S_{t-1}$ | $1.999 \pm 0.004$ | $2.006 \pm 0.003$ | 1.999 | 2.004 |
| $S_{t-1}$, $S_t$ | $2.096 \pm 0.004$ | $2.100 \pm 0.003$ | 2.096 | 2.103 |
| $M_t$, $S_t$ | $2.169 \pm 0.005$ | $2.167 \pm 0.004$ | 2.165 | 2.172 |
| $S_{t-1}$, $M_t$ | $2.196 \pm 0.005$ | $2.197 \pm 0.003$ | 2.197 | 2.199 |
| $M_{t-1}$, $M_t$ | $5.591 \pm 0.011$ | $5.596 \pm 0.006$ | 5.591 | 5.605 |
| $S_t$ | $2.690 \pm 0.005$ | $2.695 \pm 0.003$ | 2.687 | 2.697 |
| $S_{t-1}$ | $3.395 \pm 0.004$ | $3.390 \pm 0.003$ | 3.392 | 3.396 |
| $M_{t-1}$ | $5.797 \pm 0.010$ | $5.798 \pm 0.006$ | 5.794 | 5.806 |
| $M_t$ | $7.476 \pm 0.013$ | $7.483 \pm 0.008$ | 7.486 | 7.492 |

**Table 16.**

- "Exact resampling, derived anew": two agents, one for the subsets of three and one for the pairs and single values; each also measured the full set. Their bound for the rise without $M_t$, from the same direct test as in section 5, is 0.0009.
- "Nearest neighbours" and "regression" are from a fourth agent, on 8,000,000 sampled states (`hide/v4_subsets_natural/read_cache.txt`). This agent stopped before writing its report, and I read the numbers from the stored results of its first run. Its own checks of these numbers are therefore missing, and the nearest-neighbour column has no error estimate. The regression errors are about 0.003 (0.007 in the rows above 5).

**An attempt to refute the sampler for the subsets** (`hide/notes/review_lead-script.md`). A fifth agent was given `hide/runner_subsets.py` with the task of finding an error in it. It confirmed all 15 subsets and found no bug that changes a number.

- It derived the 15 conditional distributions again and compared them with the code line by line.
- Brute force without any derivation: of 200,000,000 sampled states it kept those whose fixed values lie within a small tolerance of a target (30 targets, covering every subset), and compared them with the states that the sampler draws for the target. Means and standard deviations of $\zeta_{\text{runner}}$, the distribution of $t$ and the shares of the cases agree. Three deviations of 2.4 to 2.9 standard errors disappeared in repeats with up to 1,000,000,000 states.
- Seven deliberately wrong samplers (for example odds of 0.53 to 0.47 where the two cases are equally likely) are all rejected, by its tests and by the tests of section 3.

**Review of this report.** Four agents reviewed a draft: every number against its source, the conclusions, the readability, and section 8 against the cited files (`hide/notes/review_*.md`). No number was off by more than its last digit. Their corrections are in the text; the main ones are the scale-free measure in result 1, the wording of section 6, and the conditions of the earlier results in section 8.

## 8. Earlier statements about the runner mode

Seven agents read the earlier material for statements about the mode: what it holds, how it is written, what reads it, and what happens without it. Their lists (183 entries with source, basis and status) are in `mode-runner/hide/notes/read_*.md`. I checked the entries quoted with numbers against their sources, and a reviewer checked this section against the cited files. Paths in this section are relative to the case-study folder `1-algzoo-second-argmax-432/`, and `report_v2.md` is `mechanistic-report/report_v2.md`. $T$ is the third largest input.

**What it holds.**

- `mechanistic-report/report.md` (section 4.1) and `report_v2.md` (section 5), also this project's `CLAUDE.md`: "Runner $\approx w_4\,(1.9\,M + 5.5\,S^+)$, roughly ($R^2$ 0.89). It sets neuron 5's threshold", with $M = M_t$ and $S = S_t$. The fit comes from two reviewers' scripts and covers only states whose maximum is at least two steps old (`mechanistic-report/hide/rev2_N2/n2_sampled.py`: $1.86\,M + 5.57\,S^+$, $R^2$ 0.89, for runners-up above 0.05; `mechanistic-report/hide/rev2_S/s2_checks.py`: $1.89\,M + 5.52\,S^+$ without that condition, and for $\zeta_{\text{runner}}/M$ an $R^2$ of 0.72 with it and 0.79 without it).
- `mechanistic-report/hide/e02_mode_meaning.py`, all states with $t \ge 1$: $1.13\,M^+ + 6.09\,S^+$, $R^2$ 0.88. With $x_t$ added: coefficient $-0.55$, $R^2$ 0.90. The same script gives the median of $\zeta_{\text{runner}}/M_t$ by the age of the maximum: 1.33, 3.08, 4.68 at ages 0, 1, 2 and 5.0 to 5.3 from age 3 on. The coordinate fills up over two steps after a new maximum.
- By the age of the maximum (`mechanistic-report/hide/r1_C_clock/c4_thresholds_out.txt`; states with $M_t > 0$ and $t \le 8$; two other sub-investigations agree on the coefficients of $M$ and $S^+$): $-0.06\,M + 5.44\,S^+ + 1.88\,T^+$ at the step of a new maximum, $0.91\,M + 4.90\,S^+ + 1.73\,T^+$ one step later, and $(1.7\text{–}2.0)\,M + (3.1\text{–}5.3)\,S^+ + (1.2\text{–}2.7)\,T^+$ at ages 2 to 8. At a new maximum $S = M_{t-1}$ and $T = S_{t-1}$, so this already says that the coordinate then holds the old pair and not the new maximum.
- `mechanistic-report/hide/e31_level_runner_plane.py` is the only earlier comparison of the two steps for this coordinate (all states $t = 1..9$; a regression of the value on the coordinate, so a readout and not a law): read from the runner coordinate alone, $S_t^+$ has $R^2$ 0.853 and $S_{t-1}^+$ 0.796. (The level coordinate, which belongs to the eigenvalue 1.0099 of $A$, reads $M_{t-1}^+$ with 0.993 and $M_t^+$ with 0.708.)
- The colleague's papers call the mode the "runner-up level"; his working notes call its coordinate the "runner mixture". His fit of it (`code/accounts_working_notes.md` in his folder `reverse-engineered-networks/1-algzoo-second-argmax-432/`) is $3.81\,M + 8.52\,S + 0.82\,x_t$ in his normalisation, which is $2.27\,M + 5.08\,S + 0.49\,x_t$ in units of $w_4$. It explains 91.5% of the variance over all ten steps of 4,000 sequences, with $M$, $S$ the largest and second largest of $x_0..x_{t-1}$, floored at zero. He notes that a combination of this coordinate with the level coordinate is close to the runner-up, and that the coordinate itself is not.

**The nearest earlier results to the present test.** No earlier file fits $\zeta_{\text{runner}}$ on $M$ and $S$ of both steps, and none measures its spread at fixed values over all states. Three results come close.

- The colleague's fit above uses $M_{t-1}$, $S_{t-1}$ and $x_t$, which together determine the four values, but only as a linear combination.
- The colleague's second paper (`original-papers/agent-program-route_second-argmax-paper-v3.pdf` in his folder, Table 2): within each pair of ages of maximum and runner-up, a linear function of the three largest earlier values explains 98.6% of the variance of this coordinate (756,592 steps from step 3 on; no coefficients are given).
- `mechanistic-report/hide/notes/tv_B_sufficiency.md` (a verification of the tape work; one script, one seed): the same kind of resampling on *quiet states* only, that is, states whose maximum and runner-up are both at least two steps old, with a positive runner-up, at steps 3 to 9. There $M_{t-1} = M_t$ and $S_{t-1} = S_t$. With the step, the ages of maximum and runner-up and $S_t/M_t$ fixed, 4.2% of the variance of $\zeta_{\text{runner}}/M_t$ is left; with the three largest inputs and their ages fixed, 1.1%. The nearest rows of section 6 (all states, $\zeta_{\text{runner}}$ itself) are 1.7% and 0.46%, and 6.1% for the ratio.

**How it is written.** The exact update rule of `report_v2.md`, section 7, in units of $w_4$:

$$\begin{aligned}\zeta_{\text{runner}}(t) ={}& 0.9735\,\zeta_{\text{runner}}(t-1) + 0.101\,x_t + \frac{h_{t-1}[4] + 1.72\,h_{t-1}[5] - 0.44\,h_{t-1}[9]}{w_4} \\ &+ \sum_{n \in \{1, 6, 7, 8\}} c_n\,[x_t - \theta_n(t)]_+ + \frac{1}{w_4}\sum_{n \in \text{wave}} \ell_{\text{runner}}[n]\,[-\tilde h_t[n]]_+ ,\end{aligned}$$

with $c_n = +1.41, -0.20, -5.38, +4.10$ for the comparators $n = 1, 6, 7, 8$ (sum $-0.08$ before rounding), and $\tilde h_t = w\,x_t + W h_{t-1}$ the pre-activation. The last term is non-zero for wave neurons that are clipped at zero.

- A new runner-up is written in two stages: at its own step by the comparators it switches off, and two steps later by neuron 5's pulse. Two steps after its arrival the coordinate is higher than in the same sequence with $x_t = 0$ by $(5.7\text{–}6.5)\,(x_t - S_{t-1})$ when the maximum is 1 to 4 steps old, and by only $(2.6\text{–}3.8)\,(x_t - S_{t-1})$ when it is 5 to 7 steps old, because then only neuron 5 acts (`report_v2.md`, section 7.3; events at $t \le 7$ followed by two negative inputs; one sub-investigation, not replicated).
- On controlled inputs from the same sub-investigation (`mechanistic-report/hide/r1_H_runnerup_events/h5d_out.txt`: a maximum, a runner-up of half its size, all other inputs $-0.3$), the write per unit of the new runner-up is 4.25, 4.79, 6.26 at 0, 1, 2 steps after its arrival if the maximum was then 1 step old, and 0.45, 0.44, 3.61 if it was 5 steps old. So for two steps after a late runner-up the coordinate still holds the old one.
- A new maximum $x_t$ over an old maximum $M_{t-1}$ with old runner-up $S_{t-1}$ (`mechanistic-report/hide/r1_F_record_event/s07b_out.txt`; new maxima at $t = 2..6$ followed by three inputs below $M_{t-1}$; one sub-investigation, not replicated). At step $t$ the comparators it switches off add about $+4.1\,M_{t-1} - 4.2\,S_{t-1}^+$ if the old maximum was 1 to 3 steps old, $+0.5\,M_{t-1} - 0.9\,S_{t-1}^+$ at 5 steps and $-2.1\,M_{t-1} + 1.4\,S_{t-1}^+$ at 6 steps, and between $-0.06$ and $-0.18$ per unit of $x_t - M_{t-1}$. Two steps later the coordinate is $2.1\,(x_t - M_{t-1}) + 8.2\,M_{t-1} + 0.4\,S_{t-1}^+$ in the first case and $1.9\,(x_t - M_{t-1}) + 2.7\,M_{t-1} + 4.9\,S_{t-1}^+$ at 6 steps: after a late overtaking it still holds the old runner-up. The "$2.2\,d$" of `report_v2.md`, section 7.4, is the pooled first coefficient.

**What reads it.**

- Neuron 5's threshold for the input $x_t$: $\Theta_5(t) = 0.01265\,\zeta_{\text{runner}}(t-1) - 0.02872\,\zeta_{\text{level}}(t-1) + \dots$, with the two coordinates not divided by $w_4$ here, and $\zeta_{\text{level}}$ the coordinate of the eigenvalue 1.0099 (an exact identity, `report_v2.md`, section 7.2). With the two fitted laws the level term cancels the part in $M$ and leaves about $0.71\,S - 0.03\,M$. Measured, $\Theta_5$ is $(0.70\text{–}0.86)\,S$ plus a term in $M$ with a coefficient between $-0.07$ and $+0.05$.
- The five thresholds that the input meets at once (comparators 1, 6, 7, 8 and neuron 4): they rise by $0.050$, $0.040$, $0.038$, $0.034$ and $0.035$ per unit of $\zeta_{\text{runner}}$ (`mechanistic-report/hide/r1_C_clock/c4_thresholds_out.txt`, first table; exact, from the weights). With the law above that is $+0.19$ to $+0.28\,S^+$ and $+0.07$ to $+0.10\,M$ per threshold. The part of this that passes through the eight wave neurons other than neuron 2 has the opposite sign, about $-0.01\,M - 0.04\,S^+$ per comparator threshold, and accuracy is 71.2% when that part is removed at every step (`mechanistic-report/hide/e29_satellite_feedback.py`; the accuracy was reproduced in the figure checks, the fit was not).
- The scores $U h_t$, with $U = W_{out}$: $U[:,\bar{\mathrm P}]\,r_{\text{runner}}$ is $-0.78$ on the entry of the newest input and $+0.01$ to $+0.12$ on the others. Here $r_{\text{runner}}$ is the mode's right eigenvector, scaled so that $\ell_{\text{runner}}^\top r_{\text{runner}} = 1$.

**Without it.**

- Zeroing its part of $h_9$ changes 44.5% of answers (`report_v2.md`, section 8.2). On quiet final states accuracy falls from 96.3% to 48.8%, in 93% of the wrong answers by naming $x_9$. With the level mode, the runner mode and the echo mode (eigenvalue 0.001) zeroed together it is 90% (`mechanistic-report/quiet_predictions.md`).
- Removing it one step before a maximum is overtaken leaves the old maximum answered in 22% of cases (99% unperturbed). With neuron 5 put back to its unperturbed value at the next two steps this is 72%, with the nine wave neurons put back at the next step 73%, and with the comparators and neuron 4 put back 17% (`mechanistic-report/hide/rev2_S/s4_runner_out.txt`).
- Replacing the runner part of a quiet state at step 5, 7 or 8 by that of another quiet state of the same step, rescaled to the same maximum, changes 31%, 21%, 15% of the final answers when the two largest inputs stay the two largest, and 29%, 38%, 42% when a later input becomes the runner-up (`mechanistic-report/hide/tv_F_unit/v3_deletion.txt`; one script, one seed).

**How the new results fit.**

- The earlier $R^2$ of 0.89 for $M_t$, $S_t$ is for maxima at least two steps old and runners-up above 0.05. A reviewer recomputed the populations (`hide/rev_sceptic/sc_checks.txt`): without the second condition the same fit has $R^2$ 0.921 on states whose maximum is at least two steps old, where no function of $M_t$, $S_t$ can exceed 0.922. So on those states the earlier law is already the best function of $M_t$, $S_t$. On states whose maximum is 0 or 1 steps old the best two-term fit has 0.855. Over all states with $t \ge 2$ no function of $M_t$, $S_t$ can exceed 0.868. The 0.88 of `e02_mode_meaning.py` is higher only because it includes $t = 1$.
- "$M_t$ is not needed" matches the earlier coefficients of a new maximum at its own step ($-0.06$ pooled, $-0.06$ to $-0.18$ by the age of the old maximum) and the update rule: neuron 4's pulse enters one step late.
- The dependence on the ages (section 6) has two earlier counterparts. A new runner-up is written at its own step only under a young maximum, and neuron 5 adds the rest two steps later. And a maximum is written late: its coefficient is $-0.06$ at its own step, 0.91 one step later and 1.7 to 2.0 after that. In section 6, whether $M_{t-1}$ is one step old accounts for 1.5 of the 5.8 points. The reviewer's fit in the case new runner-up gives a coefficient of $x_t - S_{t-1}$ in $\zeta_{\text{runner}}(t)$ of 4.0 to 5.1 when the maximum is 1 to 4 steps old, and between $-1.5$ and $+1.3$ when it is older.
- That $S_{t-1}$ is needed beside $S_t$ fits the two-stage write of a runner-up. I have not tested this reading.

## 9. Files

- `report.md`: this file.
- `hide/runner_given_four.py`, output `hide/runner_given_four.txt`: sections 4 and 6, and the helpers (states by age, the conditional draws, the group statistics). About 4 min.
- `hide/runner_subsets.py`, outputs `hide/runner_subsets_normal.txt` and `hide/runner_subsets_uniform.txt`: section 5. About 5 min each.
- `hide/runner_pairs_ages.py` and `hide/runner_pairs_one_age.py`, outputs `hide/runner_pairs_ages_<normal or uniform>.txt` and `hide/runner_pairs_one_age_<normal or uniform>.txt`: the pairs with both ages and with one age, end of section 6. Their checking agents are in `hide/v6_pairs_ages_exact/` to `hide/v9_pairs_one_age_review/`.
- `hide/check_exactness.py`, output `hide/check_exactness.txt`: the test of the sampler on 2,000,000 states per subset.
- `hide/v1_exact_resampling/`, `hide/v2_natural_samples/`, `hide/v3_triples_exact/`, `hide/v3_pairs_exact/`, `hide/v4_subsets_natural/`, `hide/v5_subsets_review/`: the checking agents' scripts and outputs.
- `hide/rev_numbers/`, `hide/rev_sceptic/`: the scripts and outputs of two reviewers of this report.
- `hide/notes/`: the agents' reports (`measure_*.md`, `read_*.md`, `review_*.md`), written from the workflow journals by `hide/dump_workflow_results.py`.
