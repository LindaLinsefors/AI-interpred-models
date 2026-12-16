# Which runner-up does the network remember?

*The runner coordinate in the main case · Lyra*

When a new maximum arrives, the old maximum becomes the runner-up. What happens to the **previous** runner-up? One coordinate of the network still depends on its value. When the two maxima arrived six steps apart, the previous runner-up can have more influence on that coordinate than the current one. Yet the network usually compares the next input with almost the right value.

## The result in brief

Let $M_t$ and $S_t$ be the largest and second-largest inputs seen by step $t$. Here both are positive and both arrived at least two steps ago. Call the later arrival the **event**. If the later input came second, the event was a **new runner-up**. If it came first, the event was an **overtaking**.

Let $a_{\rm new}$ count steps since the event and $e$ count steps between the two arrivals. Let $S_{\rm prev}$ be the runner-up immediately before the event, or zero if there was none. For any value $v$, write $v^+=\max(v,0)$.

The **runner coordinate** $\zeta_{\rm runner}$ is a particular linear combination of neuron activities, defined in §1. A useful approximation starts with the previous runner-up and adds a fraction $p$ of the change to the current one.

$$\begin{aligned} \zeta_{\rm runner}(t)\ \approx\ 0.9735^{a_{\rm new}}\big[& 2.09\,M_t\\ &+6.93\big(S_{\rm prev}^+ + p\,(S_t-S_{\rm prev}^+)\big)\big]. \end{aligned}\tag{1}$$

| Steps between arrivals $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $p$ after a new runner-up | 0.98 | 0.96 | 0.93 | 0.81 | 0.52 | 0.31 | 0.20 |
| $p$ after an overtaking | 0.96 | 0.97 | 0.96 | 0.77 | 0.39 | 0.04 | −0.07 |
| Share of the main case | 39% | 26% | 16% | 10% | 5.4% | 2.5% | 0.8% |

1. **Timing determines how much of the change appears in this coordinate.** At $e=2$ an overtaking puts almost the whole change into the fit. At $e=6$ it puts in just 4%. At $e=7$ the fit puts a small negative coefficient on the change.
2. **The previous runner-up improves the prediction.** Equation 1 has 16 fitted numbers and leaves 0.87% of the coordinate's variance unexplained. Given just the two current values and their ages, the estimated minimum for *any* function is 1.48%. Adding $S_{\rm prev}^+$ lowers it to 0.51%.
3. **The comparison still follows $S_t$.** After an overtaking at $e=6$, the fit puts just 4% of the change into the runner-up term. Yet in states where we could locate the boundary for accepting the next input, the median boundary was 83% of the way from $S_{\rm prev}^+$ to $S_t$. Other parts of the state largely cancel the previous value in the comparison. After a new runner-up, we can see this cancellation directly in the two competing scores. Changing the previous value usually moves both scores in the same direction (§3, table 7a).
4. **The event has an immediate effect and a delayed one.** Four neurons compare the arriving input with thresholds that move as the old maximum ages. Their combined contribution can reverse sign. Two steps later neuron 5 changes the coefficients again. After an overtaking it supplies most of the coefficient on the new maximum.
5. **A constant and four changes of slope close 87% of the gap to the estimated minimum.** Within each pair of ages, adding a constant and allowing the slope to change at the four thresholds reduces the variance left from 0.637% to 0.529%. Much of the constant comes from negative inputs after the event.

**Checks.** The evidence includes held-out predictions, conditional resampling, changes to the hidden state and calculations directly from the weights. I repeated the fits comparing three ways to use $S_{\rm prev}$ and ran the two examples below. The raw-value result differs from the original report. §7 separates these checks from the earlier work.

## 1. Two sequences with the same three values

Take the following nine inputs, numbered from 0 to 8. In both rows the 1.6 at step 6 overtakes the 1. Only the position of the 1 changes.

| $e$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 0.4 | 0 | 0 | **1** | 0 | **1.6** | 0 | 0 |
| 6 | **1** | 0.4 | 0 | 0 | 0 | 0 | **1.6** | 0 | 0 |

In both rows $M_8=1.6$, $S_8=1$, $S_{\rm prev}=0.4$ and $a_{\rm new}=2$. For the first row the value multiplied by 6.93 in equation 1 is $0.4+0.97(1-0.4)=0.982$. For the second it is just $0.424$.

| $e$ | Equation 1 | Actual runner coordinate | Smallest tested tenth input the network names as runner-up |
|---:|---:|---:|---:|
| 2 | 9.62 | 9.64 | 0.9940 |
| 6 | 5.95 | 5.87 | 0.8873 |

These are two chosen examples, evaluated with the trained weights. The last column uses a grid from $-0.2$ to $1.3$ in steps of $0.0001$. Each row had one crossing on this grid. The correct boundary is 1 in both rows. Moving the 1 changes the coordinate considerably, while the second boundary stays much closer to 1 than to 0.4.

### Which states the measurements cover

The network's task is to name the **position** of the second-largest of ten inputs. For shorter sequences the experiments put zeros before the first input. These leave the initial state unchanged. Output position 9 then names the latest input and position $9-a$ names the input of age $a$.

Except in the examples and explicit interventions, inputs are independent standard normal draws. The observation step $t$ is uniform on $2,\ldots,9$ before selection. The age of $x_{t-a}$ is $a$. The **main case** requires $S_t>0$, $a(M_t)\ge2$ and $a(S_t)\ge2$. It accounts for 36% of the sampled states and 42% of those with $S_t>0$.

Write $t_e$ for the event step, $x$ for the input at that step and $M_{\rm old}$ for the maximum just before it.

$$\begin{aligned} a_{\rm new}&=\min(a(M_t),a(S_t))=t-t_e,\\ e&=\lvert a(M_t)-a(S_t)\rvert. \end{aligned}\tag{2}$$

| Event | Which arrived later? | $x$ | $M_{\rm old}$ | $e$ |
|---|---|---|---|---|
| New runner-up | $S_t$ | $S_t$ | $M_t$ | $a(M_t)-a(S_t)$ |
| Overtaking | $M_t$ | $M_t$ | $S_t$ | $a(S_t)-a(M_t)$ |

The two kinds are equally frequent in the main case. At $e=6$ only $a_{\rm new}=2,3$ are possible. At $e=7$ only $a_{\rm new}=2$ is possible. An experiment that needs one further input therefore stops at $e=6$.

### Which coordinate the formulas predict

Write $h_t$ for the 16 neuron activities, $w$ for the input weights, $W$ for the recurrent weights and $U$ for the output weights. The rectified linear function (ReLU) takes the positive part separately for each neuron. A neuron is on when its activity is positive and off when it is zero.

$$h_{-1}=0,\qquad h_t=(w x_t+Wh_{t-1})^+,\qquad \text{scores}=Uh_t.\tag{3}$$

Neurons 4, 5 and 9 are the **pulse neurons**. Let $N$ contain the other 13. If the previous pulses are silent and every neuron in $N$ is on at the current step, the recurrent part of their update is the **resting map** $W[N,N]$. Its eigenvectors give the **modes**. The network can depart from this map even between events.

Let $\ell$ be the left eigenvector for the runner eigenvalue $\lambda\simeq0.9735$. Fix its scale using the column from neuron 4, whose input weight is $w_4=10.157$.

$$\ell W[N,N]=\lambda\ell,\qquad \ell W[N,4]=1,\qquad \zeta_{\rm runner}(t)=\frac{\ell h_t[N]}{w_4}.\tag{4}$$

The code normalises each mode so a unit of neuron 4 contributes 1 to its unscaled coordinate on the next step. All runner formulas here include the division by $w_4$. A unit of neuron 4 therefore contributes $1/w_4\simeq0.098$ in these formulas. The sizes of coordinates across modes depend on this choice of scale.

| Mode | Factor per resting step | Rotation per step | Role in this report |
|---|---:|---:|---|
| Level | 1.0099 | — | Tracks the maximum |
| Runner | 0.9735 | — | Quantity being predicted |
| Clock | 0.951 | 42.75° | Tracks the age of the maximum |
| Short clock | 0.735 | 43.00° | Tape |
| Second harmonic | 0.937 | 83.28° | Tape |
| Third harmonic | 0.837 | 124.78° | Tape |
| Alternating | −0.928 | — | Tape, with a sign change each step |
| Transient | 0.231 | — | Fast decay |
| Echo | 0.001 | — | Latest input, fast decay |

A rotating mode represents a complex conjugate pair. The four modes labelled **tape** together carry information about the position of the runner-up. Their role in the comparison is easiest to see when the runner coordinate depends strongly on $S_{\rm prev}$.

## 2. How much information does the previous runner-up add?

**Variance left** is the squared prediction error averaged over the test states, divided by the variance of the measured coordinate in those states. A percentage in this section measures a coordinate error. Accuracy at naming a position is a separate measurement in §3.

There are two useful benchmarks. For a list of known quantities $q$, the best mean-square prediction is the conditional mean. With $\widehat\zeta$ denoting a prediction of $\zeta_{\rm runner}(t)$,

$$\begin{aligned} \text{variance left}&=\frac{\mathrm E[(\zeta_{\rm runner}(t)-\widehat\zeta)^2]}{\mathrm{Var}(\zeta_{\rm runner}(t))},\\ \text{minimum given }q&=\frac{\mathrm E[\mathrm{Var}(\zeta_{\rm runner}(t)\mid q)]}{\mathrm{Var}(\zeta_{\rm runner}(t))}. \end{aligned}\tag{5}$$

To estimate the second line, sample $q$ from a natural state. Draw 32 sequences conditional on that $q$, including a fresh $t$ when possible. Measure the variance within the group and average over 100,000 groups. For example, given the two values, their ages and $S_{\rm prev}^+$, inputs after the event must lie below $S_t$. Before the event, apart from $M_{\rm old}$, the largest input must equal $S_{\rm prev}$ if positive. If $S_{\rm prev}^+=0$, all those earlier inputs must be nonpositive. The scripts sample the sequence length with these constraints included.

The second benchmark allows a different **linear fit for each pair of ages**. Call one pair a cell. For example, $(a(M_t),a(S_t))=(3,5)$ is an overtaking with $e=2$ and $a_{\rm new}=3$. Fit three numbers in that cell alone, then repeat for each of the other 55 cells.

$$\widehat\zeta=c_M M_t+c_S S_t+c_{\rm prev}S_{\rm prev}^+.\tag{6}$$

Inside a cell every function of the two ages is constant. Any sum of age functions times these three values therefore reduces to equation 6. This gives a benchmark for that whole family of formulas. Adding an intercept, using negative values separately or changing slopes at thresholds enlarges the family.

| Information or fit | Fitted numbers | Variance left |
|---|---:|---:|
| Minimum given $M_t,S_t$ and their ages | — | 1.483% |
| Linear per cell, same information | 112 | 1.600% |
| Minimum given those four quantities and $S_{\rm prev}^+$ | — | 0.513% |
| Linear per cell, equation 6 | 168 | 0.637% |
| Three coefficients for each $e$ and kind, equation 7 | 42 | 0.659% |
| One fraction for each $e$ and kind, equation 1 | 16 | 0.874% |
| Minimum also given the age of a positive $S_{\rm prev}$ | — | 0.385% |

*Table 1. All main-case states. The estimated minimum drops from 1.293% to 0.446% after a new runner-up and from 1.676% to 0.580% after an overtaking when $S_{\rm prev}^+$ is added. The earlier estimate of 1.49% in [the preceding report](formula_pareto_2.md) agrees with 1.483% within sampling error.*

### Why one fraction works

Factor out the decay since the event. Allow all three coefficients to vary with $e$ and the kind of event. This leaves only 14 sets of coefficients.

$$\widehat\zeta=0.9735^{a_{\rm new}}\big(c_M M_t+c_S S_t+c_{\rm prev}S_{\rm prev}^+\big).\tag{7}$$

| Event and coefficient | $e=1$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| New runner-up, $c_M$ | 2.35 | 1.85 | 1.63 | 1.80 | 1.90 | 2.37 | 2.39 |
| New runner-up, $c_S$ | 6.35 | 6.98 | 7.10 | 6.13 | 4.04 | 1.98 | 1.45 |
| New runner-up, $c_{\rm prev}$ | 0.51 | 0.47 | 0.58 | 1.09 | 2.83 | 4.13 | 4.40 |
| Overtaking, $c_M$ | 2.19 | 2.16 | 2.14 | 2.09 | 2.08 | 2.05 | 1.87 |
| Overtaking, $c_S$ | 6.49 | 6.57 | 6.53 | 5.38 | 3.05 | 1.00 | 0.60 |
| Overtaking, $c_{\rm prev}$ | 0.37 | 0.46 | 0.47 | 1.40 | 3.25 | 4.96 | 5.53 |

*Table 2. Fits to the runner coordinate at least two steps after the event. Each column pools all possible times since that event.*

As $e$ grows beyond 3, one runner-up coefficient falls while the other rises. Their sum stays between 5.85 and 7.68. Fixing that sum at 6.93 and $c_M$ at 2.09 costs 0.215 percentage points. Equation 1 refits the fractions under those constraints. At $e=6$ after an overtaking this gives $p=0.04$, whereas dividing table 2's $1.00$ by 6.93 gives 0.14.

The decay factor accounts for most of the subsequent change. There is still drift. After an overtaking at $e=5$, dividing the cell coefficients by $0.9735^{a_{\rm new}}$ gives $c_S=2.88,3.13,3.49$ and $c_{\rm prev}=3.44,3.16,2.75$ at ages 2, 3, 4. At $e=2,3$ the previous value's coefficient instead rises slowly, from about 0.37 to 0.65.

### Does the sign matter?

| How the fit uses the previous value | All | New runner-up | Overtaking |
|---|---:|---:|---:|
| Positive part only | 0.637% | 0.590% | 0.685% |
| Raw value, one coefficient | 0.714% | 0.663% | 0.765% |
| Separate coefficients for positive and negative parts | 0.630% | 0.584% | 0.676% |

*Table 2a. Variance left with independent linear fits per cell. I recomputed the three rows on the same sequences, with 2,865,724 main-case test states.*

There is a small gain from giving negative values a coefficient of their own. Forcing both signs to share one fitted coefficient makes predictions worse. The difference matters when comparing a formula with a benchmark. The 0.513% minimum conditions only on the positive part.

## 3. Which value does the next input have to beat?

The network can name the right position even if it remembers the wrong value. In the main case it names $S_t$ in 91–98% of states at $e=1,\ldots,6$. At $e=7$ accuracy is 85% after a new runner-up and 93% after an overtaking. At $e=7$ after a new runner-up it names $S_{\rm prev}$ in 8% of states.

To test the **value**, give the network another input between $S_{\rm prev}^+$ and $S_t$. If it compares against the previous runner-up, even a value near the bottom of that interval should often win. If it compares against the current one, most errors should occur near the top.

### Where the answer changes

For $t\le8$, let $x^*$ be the crossing where the network begins to name the new input. Juniper looked for a change of answer between $2S_{\rm prev}^+-S_t$ and $(M_t+S_t)/2$. The endpoints bracketed a crossing in 93.8% of 1,405,421 states. Bisection locates a crossing in those states. It does not establish that the crossing is globally unique.

Put the next input and the crossing on the same scale. Zero corresponds to $S_{\rm prev}^+$ and one to $S_t$.

$$u=\frac{x_{t+1}-S_{\rm prev}^+}{S_t-S_{\rm prev}^+},\qquad u^*=\frac{x^*-S_{\rm prev}^+}{S_t-S_{\rm prev}^+}.\tag{8}$$

| Event and statistic | $e=1$ | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| New runner-up, median $u^*$ | 0.97 | 0.98 | 0.95 | 0.98 | 0.99 | 1.00 |
| New runner-up, fraction with $u^*<0.9$ | 0.24 | 0.22 | 0.32 | 0.23 | 0.18 | 0.30 |
| Overtaking, median $u^*$ | 0.94 | 0.97 | 1.00 | 1.00 | 0.90 | 0.83 |
| Overtaking, fraction with $u^*<0.9$ | 0.36 | 0.24 | 0.17 | 0.12 | 0.54 | 0.62 |

*Table 3. Only states with a bracketed crossing. For overtakings at $e=6$ the middle half of $u^*$ runs from 0.72 to 0.97.*

Regress $x^*$ on the three values separately in each of these twelve groups. The coefficient on $S_t$ ranges from 0.94 to 1.08. Those on $M_t$ and $S_{\rm prev}^+$ range from −0.05 to 0.01 and −0.05 to 0.05 respectively. In the **same states**, fitting the runner coordinate gives coefficients from 0.54 to 4.91 on $S_{\rm prev}^+$.

The clearest discrepancy is an overtaking at $e=6$. For those states the two regressions give

$$\begin{aligned} \widehat\zeta &\simeq 1.93\,M_t+0.78\,S_t+4.91\,S_{\rm prev}^+,\\ \widehat{x^*}&\simeq -0.05\,M_t+1.01\,S_t+0.05\,S_{\rm prev}^+. \end{aligned}\tag{9}$$

The first row includes the decay since the event. The second shows why a boundary that tracks $S_t$ can still be too low. In the rounded fit, the effect of the maximum and previous value together is $-0.05(M_t-S_{\rm prev}^+)$. That can be appreciable relative to $S_t-S_{\rm prev}^+$.

### How often does an input below the correct boundary win?

A second experiment drew $u$ uniformly between 0 and 1 in 1,687,205 states. The correct answer remains the position of $S_t$ throughout. This test includes states where bisection might fail.

| Event | $e$ | 0–.25 | 0.25–.5 | 0.5–.75 | 0.75–.9 | 0.9–1 |
|---|---:|---:|---:|---:|---:|---:|
| New runner-up | 1 | 0.95 | 0.94 | 0.91 | 0.83 | 0.58 |
| New runner-up | 2–3 | 0.93 | 0.92 | 0.88 | 0.80 | 0.58 |
| New runner-up | 4 | 0.94 | 0.92 | 0.89 | 0.82 | 0.62 |
| New runner-up | 5–6 | 0.92 | 0.90 | 0.87 | 0.80 | 0.58 |
| Overtaking | 1 | 0.91 | 0.90 | 0.86 | 0.74 | 0.40 |
| Overtaking | 2–3 | 0.94 | 0.93 | 0.90 | 0.83 | 0.62 |
| Overtaking | 4 | 0.95 | 0.95 | 0.92 | 0.90 | 0.76 |
| Overtaking | 5–6 | 0.94 | 0.93 | 0.87 | 0.69 | **0.22** |

*Table 4. Fraction of answers correct after one more input. The column headings give the range of $u$. In a control interval of the same width immediately below $S_{\rm prev}^+$, accuracy was 92–96%.*

Near the previous value, accuracy looks much like the control. Near the current value, the error depends strongly on timing. In the bottom right cell the new input itself wins 77.1% of the time. Overtakings at $e=1$ also cause trouble and account for about a fifth of the whole main case.

### What happens when we change the runner coordinate?

Juniper added $0.9735^{a_{\rm new}}c_{\rm prev}(S_t-S_{\rm prev}^+)$ along the runner mode, using table 2. This replaces the fitted contribution of the previous runner-up by the same coefficient times the current one. For this test $u$ was uniform from 0.4 to 1.6, discarding inputs above $M_t$. The new input should win above 1 and lose below 1.

| Event | Accuracy | $e=1$ | 2–3 | 4 | 5–6 |
|---|---|---:|---:|---:|---:|
| New runner-up | Original | 0.900 | 0.884 | 0.888 | 0.839 |
| New runner-up | Half the change | 0.904 | 0.886 | 0.874 | 0.758 |
| New runner-up | Full replacement | 0.897 | 0.875 | 0.839 | 0.663 |
| Overtaking | Original | 0.857 | 0.895 | 0.904 | 0.832 |
| Overtaking | Half the change | 0.873 | 0.898 | 0.884 | 0.843 |
| Overtaking | Full replacement | 0.879 | 0.894 | 0.839 | 0.819 |

*Table 5. The full replacement improves accuracy only after an overtaking at $e=1$. At $e=5,6$ after a new runner-up, it pushes the point where the new input wins half the time from $u=1.00$ to $1.40$.*

**Why can half a change work better than the whole change?** Take the 39,640 overtakings at $e=5,6$. With no change, half the change and the full replacement, the point where the new input wins half the time moves from 0.88 to 0.95 to 1.00. These estimates come from the fraction of wins in bins of width 0.1. Table 3 instead finds a crossing in each state.

The full replacement puts this point at the correct boundary to two decimal places. Yet accuracy falls from 83.2% to 81.9%. Just below the boundary ($0.9<u<1$), the new input wins less often, from 77% down to 32%. That helps. Just above it ($1<u<1.1$), wins also fall, from 93% to 66%. Here the network should accept the new input. Across the whole range tested, **half the change gives the best accuracy of the three**, 84.3%.

The converse test reduced $c_S$ to 1 and transferred the difference to $c_{\rm prev}$. The network then accepted many inputs well below $S_t$. After a new runner-up at $e=2,3$, for example, it named the new input in 93% of trials with $0.5<u<0.75$.

The coordinate matters to the decision. A precise causal interpretation is harder. Negative neuron activities created by the intervention were clipped to zero. In the replacement test at $e=2,\ldots,6$ this happened in 44–83% of states, so other mode coordinates could change too.

### How the previous value cancels

At a crossing, let $j$ be the highest-scoring alternative to the new input. Let $D$ be diagonal with a 1 for each neuron on at the crossing and 0 elsewhere. For fixed $j$ and $D$, equating the two scores makes the crossing a linear function of $h_t$.

$$\begin{aligned} 0&=(U[9,:]-U[j,:])D(w x^*+Wh_t),\\ x^*&=-\frac{(U[9,:]-U[j,:])DWh_t}{(U[9,:]-U[j,:])Dw}. \end{aligned}\tag{10}$$

Substitute the part of $h_t$ belonging to one mode in the numerator to get its contribution. The contributions sum exactly to the boundary. Fit each contribution on the three values within groups sharing the two ages, $D$ and $j$. Keep groups with at least 400 states and weight them by their sizes.

| Coefficient on $S_{\rm prev}^+$ | $e=1$ | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| New runner-up, runner mode | +0.08 | +0.07 | +0.09 | +0.15 | +0.37 | +0.65 |
| New runner-up, four tape modes | −0.09 | −0.09 | −0.09 | −0.20 | −0.40 | −0.69 |
| **New runner-up, whole state** | **−0.01** | **−0.03** | **0.00** | **−0.05** | **−0.01** | **0.00** |
| Overtaking, runner mode | +0.08 | +0.06 | +0.05 | +0.11 | +0.25 | +0.55 |
| Overtaking, four tape modes | −0.05 | −0.08 | −0.08 | −0.14 | −0.20 | −0.40 |
| **Overtaking, whole state** | **+0.04** | **0.00** | **−0.01** | **−0.01** | **+0.05** | **+0.10** |

*Table 6. Weighted mean coefficients. Groups cover 89–99% of bracketed states depending on the column and event. The standard deviation of the tape coefficient across groups ranges from 0.03 to 0.18. Totals also include level, clock, fast modes and pulse neurons.*

At $e=6$ after a new runner-up, the runner mode contributes $+0.65$ and the tape contributes $-0.69$. After an overtaking the cancellation is less complete. The last column then includes clock $-0.18$, level $+0.07$, fast modes $+0.07$ and pulses $-0.01$. The total is $+0.10$. Equation 9 gives $+0.05$ because it fits all the states together. Averaging fits within groups gives a different estimate.

The same division of labour appears for the current values. After a new runner-up the runner mode contributes 0.74–0.93 of the coefficient on $S_t$ at $e\le4$, falling to 0.50 and 0.23 at $e=5,6$. The tape contributes 0.42 and 0.85 there. After an overtaking at $e\ge4$, the clock contributes 0.43–0.65 on $S_t$ and a negative term on $M_t$. The level mode usually offsets part of the dependence on $M_t$ (−0.12 to −0.43). After an overtaking at $e=4,5$ its coefficient is instead +0.11 and +0.13. The clock contributes −0.46 and −0.51 in those two groups.

### At what step does the comparison lose its dependence on the previous value?

Perturb the input that became $S_{\rm prev}$ by $0.0001$ and follow the change in the boundary. These derivative tests require $S_{\rm prev}>0$. With the same neurons on and the same scores tied, equation 10 gives the local derivative exactly.

**Just before the event**, the boundary tracks small changes in the runner-up almost one for one. The mean derivatives range from 0.92 to 1.06 across groups. **At step $t$**, the mean derivatives through the runner and tape modes range from +0.04 to +0.53 and −0.05 to −0.50. The total stays within about ±0.09. Splitting by neuron also gives large terms that cancel. For the third-largest positive input before the event, the corresponding ranges are +0.01 to +0.16 and −0.03 to −0.18, with a total within ±0.04.

To isolate the event, Juniper propagated the perturbation through the actual sequence of active neurons. At the event alone, first let every non-pulse neuron pass the perturbation. Keep the pulse neurons as they were. Then subtract the contributions that the ReLUs actually cut off. This splits a derivative along the observed trajectory. Running the whole network with different ReLUs could change later activity as well.

| Mean derivative after an overtaking | $e=1$ | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| All non-pulse neurons passing the change | 1.184 | 0.899 | 0.633 | 0.481 | 1.235 | 1.286 |
| Correction from comparators 1, 6, 7, 8 | −1.162 | −0.994 | −0.660 | −0.534 | −1.160 | −1.196 |
| Correction from other non-pulse neurons | −0.004 | 0.092 | −0.006 | 0.011 | −0.030 | 0.002 |
| **Total** | **0.018** | **−0.003** | **−0.033** | **−0.042** | **0.045** | **0.091** |

*Table 7. Juniper's calculation retained 92.3% of 419,149 states across both kinds, requiring crossings, stable activity patterns and agreement with a fresh bisection. A separate comparison before and after the event retained 90.3% of 559,972 states.*

After an overtaking, neurons 1, 6, 7 and 8, called the **comparators**, account for most of the cancellation. For $e\ge2$, breaking down the state *before* the event by mode shows a large negative contribution through the clock opposing positive runner and tape contributions. Table 6 breaks down the state *after* the event. These are two different places to ask where the same dependence went.

### Do the two competing scores move together?

After a new runner-up at $e=2,\ldots,6$, Juniper found that the first row of the analogous calculation was already small, −0.10 to −0.14. One possible explanation is that the score for the next input barely responds to $S_{\rm prev}$. Another is that the two scores move together. The decision depends on their difference.

An earlier test split the derivative of the **actual network** between the two scores. In 90.3% of 559,211 eligible states, the next input tied with the current runner-up at the crossing. In these states the mean contributions to the boundary were +0.04 to +0.59 through the next input's score and −0.08 to −0.66 through the runner-up's score. Even after a new runner-up the first contribution was +0.08 to +0.59. But this includes the corrections in table 7.

I repeated the split for **the first row of table 7 alone**, letting all non-pulse neurons pass the change at the event. Hold the next input fixed at $x^*$ and increase $S_{\rm prev}$ slightly. If the next input's score falls, it needs a larger input to win. If the runner-up's score falls, a smaller input suffices. So two scores that fall together make contributions of opposite sign to the boundary.

For the calculation, let $v$ be the change in $h_t$ per unit increase in $S_{\rm prev}$ along this route. Let $d$ be the denominator in equation 10, the slope of the score difference as we vary the next input. Write $A$ for the contribution through the next input's score and $B$ for the contribution through the current runner-up's score.

$$A=-\frac{U[9,:]DWv}{d},\qquad B=\frac{U[j,:]DWv}{d}.\tag{10a}$$

| Event and quantity | $e=1$ | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| New runner-up, mean $A$ | +0.446 | +0.339 | +0.425 | +0.424 | +0.410 | +0.559 |
| New runner-up, mean $B$ | −0.515 | −0.468 | −0.562 | −0.582 | −0.575 | −0.690 |
| **Mean sum** | **−0.069** | **−0.129** | **−0.137** | **−0.157** | **−0.165** | **−0.131** |
| Scores move together | 92.7% | 98.7% | 99.5% | 97.3% | 96.6% | 98.4% |
| Overtaking, mean $A$ | +0.926 | +0.502 | +0.471 | +0.422 | +0.520 | +0.937 |
| Overtaking, mean $B$ | +0.268 | +0.396 | +0.167 | +0.071 | +0.728 | +0.350 |
| **Mean sum** | **+1.194** | **+0.898** | **+0.638** | **+0.493** | **+1.248** | **+1.287** |
| Scores move together | 11.0% | 4.6% | 32.0% | 27.5% | 4.0% | 39.8% |

*Table 7a. New calculation. I kept the 253,303 of 280,145 eligible states where the crossing was bracketed and the other winner was the current runner-up. Table 7 allows any other winner. “Scores move together” counts states where $A$ and $B$ have opposite signs. Sums use unrounded values.*

**At $e=3$ the difference between events lies mostly in the runner-up's score.** The next input contributes about +0.45 either way. After a new runner-up the other contribution is −0.562. After an overtaking it is +0.167. Once we include the corrections for neurons that were off, the mean sums fall in magnitude from −0.137 to −0.010 and from +0.638 to −0.038 respectively.

How much cancellation occurs *within a state*? Add the magnitudes of the two contributions over all states in a group. Then let them cancel within each state and add the magnitudes of what remains. After a new runner-up at $e=2,\ldots,6$, this removes 78–85% of the original total. After an overtaking it removes 1–35%. So the small effect after a new runner-up comes largely from the scores moving together even before the corrections.

The split uses the trained output weights. Adding the same function of the state to every score could change $A$ and $B$ while leaving their sum and every decision unchanged. As a check, I subtracted the mean of the ten scores from each score. The corresponding ranges were 78–84% and 1–32%.

## 4. Why the coefficients change with the time between arrivals

The coefficients in table 2 follow a curve with the frequency of the clock. From $e=2$ to 7, fitting a constant plus a cosine to each row for $c_S$ and $c_{\rm prev}$ gives opposite signs and nearly the same phase. With a separate baseline $L$ and amplitude $A$ for each row, the shape is $L\pm A\cos(42.75^\circ(e-\varphi))$ with $\varphi$ near 2.6–2.7 steps. The largest error is 0.21. Extending the curves back to $e=1$ misses by 1.1–1.7.

To see why the phase also comes out close to the fitted one, follow the old maximum from the step when it arrives to the step when it is overtaken.

### 4.1 What a comparator contributes

Let $\tilde h_t=w x_t+Wh_{t-1}$ be the input to the ReLU, $P=\{4,5,9\}$ the pulse neurons and $C=\{1,6,7,8\}$ the comparators. Each comparator has $w_n<0$. At the event its threshold $\theta_n$ is the input that makes $\tilde h_{t_e}[n]$ zero.

$$\theta_n=\frac{W[n,:]h_{t_e-1}}{|w_n|},\qquad h_{t_e}[n]=|w_n|(\theta_n-x)^+,\quad n\in C.\tag{11}$$

Below threshold the neuron is on. Above threshold its activity is zero. The resting map would have given it a negative activity. **The difference between zero and that negative activity** is the term that appears in the runner coordinate.

Define $\kappa_n=\ell_n|w_n|/w_4$, with $\ell_n$ indexed by neuron, and $d=\ell w[N]/w_4\simeq0.10105$. Applying $z^+=z+(-z)^+$ gives the following exact identity.

$$\begin{aligned} \zeta_{\rm runner}(t_e)={}&\lambda\,\zeta_{\rm runner}(t_e-1)\\ &+\ell W[N,P]h_{t_e-1}[P]/w_4+d\,x\\ &+\sum_{n\in C}\kappa_n(x-\theta_n)^+\\ &+\sum_{n\in N\setminus C}\ell_n(-\tilde h_{t_e}[n])^+/w_4 . \end{aligned}\tag{12}$$

| Comparator $n$ | 1 | 6 | 7 | 8 | Sum |
|---|---:|---:|---:|---:|---:|
| $\kappa_n$ | +1.409 | −0.202 | −5.385 | +4.098 | −0.080 |

Equation 12 applies at any step with the corresponding input and thresholds. If all 13 non-pulse neurons are on and the previous pulses are silent, only $\lambda\zeta_{\rm runner}(t-1)+d\,x_t$ remains. An unchanged activity pattern alone would be insufficient if some neurons stayed off.

For $e\ge3$ the first line carries roughly $2M_{\rm old}+(5\text{ to }6)S_{\rm prev}^+$. The last line contributes fitted coefficients of at most about 0.17 in magnitude. The striking change of sign with $e$ comes from the third line.

At $e=1,2$ the old maximum itself has had little time to enter the runner coordinate. Its carried coefficient is about 0 and 0.9. The pulses supply about 1 and 2 respectively. At $e=2$ the final line contributes coefficients as large as 0.76.

### 4.2 How the old maximum moves the thresholds

Regress each threshold on $M_{\rm old}$ and $S_{\rm prev}^+$ separately for each $e$. Call the coefficient on $M_{\rm old}$ $\rho_n(e)$. The two coefficients sum to roughly one, which motivates a simpler description.

$$\theta_n\ \approx\ S_{\rm prev}^++\rho_n(e)(M_{\rm old}-S_{\rm prev}^+).\tag{13}$$

Thus 0 places the threshold near the previous runner-up and 1 near the old maximum. A coefficient above 1 puts the predicted threshold above the old maximum.

| $\rho_n(e)$ | $e=1$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neuron 1 | 0.84 | −0.01 | 0.30 | 0.84 | 1.26 | 1.36 | 1.11 |
| Neuron 6 | −0.04 | 0.69 | 1.05 | 1.17 | 1.07 | 0.83 | 0.58 |
| Neuron 7 | 1.02 | 1.01 | 1.00 | 0.87 | 0.71 | 0.61 | 0.61 |
| Neuron 8 | −0.03 | 0.31 | 0.05 | 0.06 | 0.43 | 0.95 | 1.34 |

*Table 8. Old-maximum coefficients for overtakings. After a new runner-up they agree within 0.03. The two-coefficient regressions have $R^2=0.95$–$1.00$. Equation 13 imposes an additional approximation. In the pooled fits the coefficient sums range from 0.88 to 1.12.*

The large multipliers in equation 12 belong to neurons 7 and 8. At $e=3$ their thresholds are at opposite ends of the interval. At $e=6$ they have exchanged order. This observation already explains the sign change. The clock explains the timing.

The [earlier study of the tape](../mechanistic-report/hide/notes/t1_C_writes.md) found the moving thresholds. Since equation 11 is linear in the previous state, we can now measure how much of each $\rho_n$ comes from each mode. In 894,914 states pooled across event kinds, the level mode contributes 0.64–0.79 at $e=2$ and 0.59–0.76 thereafter. The runner mode adds about 0.07 from $e=3$ onwards. The clock contributes most of the variation with $e$. The tape, fast modes and pulses matter especially at $e=1,2$.

**Why the exponent is $e-2$.** Neuron 4 responds to the old maximum by $w_4(M_{\rm old}-\theta_4)^+$, where $\theta_4$ is its threshold at that arrival. One step later the clock has received that pulse. The state just before the event is another $e-2$ steps later. Each resting step rotates the clock by 42.75° and multiplies its length by 0.951.

In the unscaled clock coordinate one step after the old maximum arrived, the measured coefficient on $M_{\rm old}$ has magnitude 10.11 and phase 0.1°. The three pulses together supply 10.22 at 0°. Every other individual contribution has magnitude at most 0.24. Approximating that initial coefficient by $w_4=10.157$ attributes it to neuron 4. The measurement combines all three pulses.

For comparator $n$, let $L_n$ be the mean contribution of everything except the clock over $e=3,\ldots,7$. Let $A_n$ and $e_n$ be the amplitude and phase in steps obtained by projecting the rotating clock onto the threshold in equation 11.

$$\rho_n(e)\approx L_n+A_n\,0.951^{e-2}\cos\!\big(42.75^\circ(e-e_n)\big),\qquad e\ge2.\tag{14}$$

| Quantity | Neuron 1 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|
| Measured $L_n$ | 0.69 | 0.79 | 0.82 | 0.73 |
| $A_n$ from weights | 0.72 | 0.40 | 0.23 | 0.73 |
| $e_n$ from weights | 5.61 | 3.86 | 2.09 | 7.50 |
| Largest absolute error in $\rho_n$, $e=3,\ldots,7$ | 0.13 | 0.05 | 0.03 | 0.10 |

*Table 9. Only the baseline is fitted to states. The predicted clock contribution alone is within about 0.09 of the measured one. At $e=2$ the full prediction misses by up to 0.17 for neuron 6. At $e=1$ the old maximum is still in the pulses and fast modes, so use the first column of table 8.*

By $e=7$ the measured clock contribution is about 10% larger overall than propagation by the resting map predicts. A decay factor near 0.97 is more consistent with the fall from 1.01 to 0.80 over ages 1–9 in [the clock analysis](../mechanistic-report/report_v2.md).

### 4.3 When the maximum is overtaken

Here $x=M_t$ and $M_{\rm old}=S_t$. If all four comparators are off, their combined contribution is exactly $(\sum_n\kappa_n)x-\sum_n\kappa_n\theta_n$. The direct dependence on $x$ is weak because the four coefficients sum to −0.080. The input term $+0.101x$ in equation 12 offsets most of it.

Call the coefficient of the old maximum in the threshold sum $c(e)$. Substituting equation 13 gives

$$\begin{aligned} c(e)&=-\sum_{n\in C}\kappa_n\rho_n(e)\\ &\simeq 5.38\rho_7-4.10\rho_8-1.41\rho_1+0.20\rho_6,\\ \sum_{n\in C}\kappa_n(x-\theta_n) &\approx c(e)(S_t-S_{\rm prev}^+)-0.08(x-S_{\rm prev}^+). \end{aligned}\tag{15}$$

| Overtakings | $e=1$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fraction with all four off | 0.98 | 0.98 | 0.95 | 0.86 | 0.78 | 0.72 | 0.72 |
| $c(e)$ from fitted thresholds | 4.42 | 4.35 | 5.01 | 3.50 | 0.50 | −2.35 | −3.63 |
| Coefficient on $S_{\rm prev}^+$ in $-\sum_n\kappa_n\theta_n$ | −4.48 | −4.29 | −4.82 | −3.44 | −0.80 | 1.68 | 2.94 |
| Actual comparator contribution, coefficient on $S_t$ | 4.42 | 4.33 | 4.98 | 3.47 | 0.68 | −2.03 | −2.71 |

*Table 10. The middle rows use all overtaking states to fit the thresholds and evaluate the expression for four inactive comparators. The last row uses the actual ReLUs, from a separate sample. These are contributions at the event. Table 2 includes the carried state and later steps.*

The approximation by a multiple of the difference works best at small $e$. At $e=7$ the two middle coefficients differ in magnitude by 0.69, and 28% of states have at least one comparator on. Both effects matter.

The four cosines in equation 14 have one frequency. Adding them with the weights in equation 15 gives

$$c(e)\approx0.61+4.45\cdot0.951^{e-2}\cos\!\big(42.75^\circ(e-2.68)\big),\qquad e\ge2.\tag{16}$$

This predicts $4.50,4.72,2.83,0.00,-2.25,-2.84$ for $e=2,\ldots,7$. Errors are within about 0.65 using pooled threshold fits and 0.85 for overtakings alone. The measured baselines supply 0.61. The weights supply the phase and amplitude. Using the measured initial clock coordinate changes 4.45 to 4.43.

The phase of 2.68 steps is close to the phases fitted to table 2. In the [earlier derivation](formula_M_%28t-1%29_S_t.md), the measured first rotation from age 1 to 2 was about 36° for large gaps. Allowing for that delay gives $2.68+(42.75-36)/42.75=2.84$ steps. Neither approximation covers $e=1$, where the measured coefficient 4.42 comes chiefly through the pulses.

### 4.4 When the new input comes second

Here $x=S_t$ lies between $S_{\rm prev}^+$ and $M_{\rm old}$. Read table 8 from left to right.

- **At $e=2,3$**, neuron 7's threshold is near the old maximum. Neurons 8 and 1 have low thresholds. When only those two are off, the contribution is $4.10(x-\theta_8)+1.41(x-\theta_1)$. If both thresholds were at the previous runner-up, this would be $5.51(x-S_{\rm prev}^+)$. The measured coefficients on $x$ are 4.54 and 5.18. At $e=3$, about 74% have neurons 6 and 7 on and the others off. At $e=2$, three patterns are common.
- **At $e=5$**, the input can fall on either side of both $\theta_7$ and $\theta_8$. Which slopes apply now depends on the input value itself.
- **At $e=6,7$**, a high runner-up often passes $\theta_7$ while staying below $\theta_8$. The dominant term is then $-5.38(x-\theta_7)$. The measured comparator coefficients on $x$ are −1.66 and −1.70.

If the calculation ended here, increasing a late runner-up could *decrease* the runner coordinate. Table 2 shows positive coefficients throughout. The next two steps explain the difference.

### 4.5 Two steps later, neuron 5 changes the sign back

At $e=6$ after a new runner-up, the coefficient on $S_t$ at the event is −1.61. Propagation by the resting map would leave −1.53 two steps later. Neuron 5 adds 3.12. The remaining terms add 0.19. The measured total before rounding the individual terms is **+1.79**.

| Coefficient on $S_t$ after a new runner-up | $e=1$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| At the event, for reference | 4.06 | 4.44 | 5.21 | 3.97 | 1.31 | −1.61 | −1.67 |
| Carried for two steps | 3.85 | 4.21 | 4.94 | 3.76 | 1.24 | −1.53 | −1.58 |
| Through neuron 5 from the event state | 1.32 | 1.80 | 1.32 | 1.38 | 2.18 | 3.12 | 3.15 |
| Remaining contributions | 0.67 | 0.53 | 0.42 | 0.61 | 0.33 | 0.19 | −0.19 |
| **Total two steps later** | **5.84** | **6.54** | **6.68** | **5.75** | **3.74** | **1.79** | **1.38** |
| Within neuron 5, from runner | −1.64 | −1.79 | −2.10 | −1.60 | −0.53 | +0.65 | +0.67 |
| Within neuron 5, from transient and echo | 2.61 | 2.91 | 2.97 | 2.94 | 2.65 | 2.32 | 2.22 |

*Table 11. Fits on $M_t,S_t,S_{\rm prev}^+$ with $a_{\rm new}=2$. The three rows immediately above the total add to it up to rounding. The last two rows describe parts of the neuron 5 row. Dividing the total by $0.9735^2$ gives the scale used in table 2.*

Neuron 5 was on one step after the event in 99.9957% of 561,034 states across both kinds. When on, it reads $W[5,:]h_{t_e}+w_5x_{t_e+1}$. Its effect on the runner coordinate at $t_e+2$ is this quantity times $\ell W[N,5]/w_4\simeq0.170$. Table 11 puts the term from $x_{t_e+1}$ among the remaining contributions, together with the other inputs, pulses and ReLU corrections over the two steps.

Three parts of this calculation explain the coefficients in equation 1.

1. **Feedback from the runner mode.** Neuron 5 subtracts 0.4031 times the runner coordinate at the event. The resting map carries $0.9735^2\simeq0.948$, so these two routes together carry about 0.545. After a new runner-up, the net contribution through neuron 5 to the coefficient on $S_{\rm prev}^+$ is about −0.6 to −2.5.
2. **The current runner-up.** The transient and echo modes contribute +2.22 to +2.97 on $S_t$ after a new runner-up and +1.98 to +3.11 after an overtaking. For a new runner-up at $e\ge5$, neuron 5's total contribution on $S_t$ exceeds the magnitude of the comparators' contribution at the event.
3. **The maximum.** After a new runner-up, the level mode contributes +0.82 to +0.89 on $M_t$ through neuron 5. After an overtaking, the level still represents the old maximum. The new maximum reaches neuron 5 through neuron 4 instead. That path contributes +2.04 to +2.05 on $M_t$ and −1.39 to −2.02 on $S_t$. The level adds about +0.8 on $S_t$. The remaining terms outside the carried state and the neuron 5 readout add −0.01 to +0.10 on $M_t$.

This explains why the new maximum's coefficient is near 2 after two steps even though it is small at the event. The event coefficient is closest to zero at $e\le4$ and reaches about −0.43 at $e=7$ in this sample.

## 5. What a linear fit misses

Recall the two benchmarks with $S_{\rm prev}^+$ in table 1. The linear fit leaves 0.637% and the estimated minimum is 0.513%. What accounts for the remaining 0.124 percentage points?

Equation 12 suggests one test. The function $(x-\theta_n)^+$ has a **kink** at the threshold, where its slope changes from zero to one. Estimate each threshold on a separate sample by regressing it on $M_{\rm old}$ and $S_{\rm prev}^+$ at fixed $e$. Add the four resulting kinks to equation 6, fitting their coefficients separately in each cell.

A second test adds one constant per cell. A third adds the six quadratic terms, the squares of the three values and all three pairwise products.

| Terms added to equation 6 | All | New runner-up | Overtaking |
|---|---:|---:|---:|
| Estimated minimum for any function of the same information | 0.513% | 0.446% | 0.580% |
| None | 0.637% | 0.590% | 0.685% |
| Four kinks | 0.583% | 0.508% | 0.660% |
| Constant | 0.585% | 0.546% | 0.624% |
| **Constant and four kinks** | **0.529%** | **0.460%** | **0.598%** |
| Constant and six quadratics | 0.541% | 0.482% | 0.601% |
| Constant, quadratics and kinks | 0.520% | 0.452% | 0.588% |

*Table 12. Test variance left in each population. The minimum comes from conditional resampling. All other rows use separate fit and test samples of eight million states each before selection.*

**Where the kinks help.** They account for 57% of the difference between linear and best possible after a new runner-up, compared with 24% after an overtaking. In an overtaking the input often exceeds every threshold, so the four terms are then linear. After the constant and quadratics, the kinks still remove 75% of the remaining difference overall, 83% after a new runner-up and 62% after an overtaking.

**Where they fail.** About 32% of the overtaking discrepancy comes from $e=1$ and 59% from $e=1,2,3$ together. At those three ages the kinks close just 1–5% of the discrepancy, compared with 45–64% at $e=4,\ldots,7$. After a new runner-up they close 38% at $e=1$, 31% at $e=4$ and 59–85% elsewhere.

The discrepancy at small $e$ extends beyond consecutive arrivals. For overtakings at $e=1,2,3$ it is 0.09, 0.07 and 0.06 points. A delay specific to $e=1$ cannot explain all of it.

Knowing the age of the previous runner-up improves both benchmarks almost equally. The difference moves from 0.105 to 0.110 points after an overtaking and from 0.144 to 0.147 after a new runner-up. For overtakings at $e=1,2,3$ it remains 0.09, 0.07 and 0.07 points. The extra information appears largely usable by a linear fit.

Using **actual thresholds** in place of estimated thresholds leaves 0.483% overall, 0.439% after a new runner-up and 0.529% after an overtaking. Those numbers can beat the first row because actual thresholds reveal more of the history.

### How can a network with no biases need a constant?

Doubling every input doubles every activity. But a formula given only three values averages over the remaining inputs. Their distribution has its own scale. Doubling the three observed values does not double the possible histories in that average.

At $a_{\rm new}=2$, fitted constants are about −0.12 to −0.30, compared with coordinates typically around 6–8. Adding a constant closes 42% of the discrepancy by itself and 87% together with the kinks.

Runner tested the source by changing inputs that the fit cannot see and running the network again. The numbers below measure how much a constant helps after each change. All use the variance of the **original** coordinate in the denominator.

| Change to the inputs | Gain from a constant, percentage points |
|---|---:|
| None | 0.052 |
| Set only positive values after the event to zero | 0.054 |
| Set only positive values below $S_{\rm prev}$ before the event to zero | 0.050 |
| Both changes above | 0.053 |
| Set all inputs after the event to zero | **0.001** |
| Set all earlier inputs below $S_{\rm prev}$ to zero where $S_{\rm prev}>0$ | 0.047 |

*Table 13. One fit sample of 1,432,952 main-case states and one test sample of 1,433,346. The restriction in the last row keeps the previous runner-up unchanged.*

The decisive difference is whether the negative inputs after the event survive. To quantify it, compare retaining only the negative parts after the event with zeroing those inputs entirely. Equation 12 predicts the following contribution from the direct input term.

$$d\sum_{s=t_e+1}^{t}\lambda^{t-s}\min(x_s,0).\tag{17}$$

The measured mean effect was −0.160 and the prediction was −0.165. Regressing the measured effect on the prediction gives slope 0.99 and $R^2=0.96$.

There is a useful qualification. For a standard normal draw the mean of the negative part is $-1/\sqrt{2\pi}\simeq-0.40$. Later inputs here are **conditioned to be below $S_t$**. With $\Phi$ the standard normal cumulative distribution function and $S_t>0$,

$$\mathrm E[\min(x_s,0)\mid x_s<S_t]=-\frac{1}{\sqrt{2\pi}\,\Phi(S_t)}.\tag{18}$$

A constant captures much of the effect on these data even though the conditional mean varies with $S_t$.

Two other explanations were tested. Terms based on later inputs activating neuron 5 helped little once its threshold varied with age. Terms built from the normal density and distribution function at $S_t$ did about as well as a constant and $S_t^2$. Similar terms in $S_{\rm prev}^+$ worked too. Those fits alone could not identify which inputs mattered. Table 13 distinguishes the two sets.

**Choice for future searches.** Requiring every term to contain a value excludes an age-dependent constant. Allowing one could improve the formulas here and in [the first](formula_pareto.md) and [second](formula_pareto_2.md) searches. The cost is dependence on the input distribution.

## 6. How short can the formula be?

### 6.1 Starting from the network

Use the predicted thresholds from equations 13 and 14, with the measured positions at $e=1$. Denote these thresholds by $\widehat\theta_n$. One way to combine the event and the delayed contribution is to fit a coefficient for each slope change, together with three linear coefficients and an optional constant $b$.

$$\begin{aligned} \widehat\zeta=0.9735^{a_{\rm new}}\Big[& \alpha_M M_{\rm old}+\alpha_{\rm prev}S_{\rm prev}^+\\ &+\gamma x+b\\ &+\sum_{n\in C}\beta_n(x-\widehat\theta_n)^+\Big]. \end{aligned}\tag{19}$$

| Fit | Fitted numbers | Variance left |
|---|---:|---:|
| Minimum with the two current values, their ages and $S_{\rm prev}^+$ | — | 0.513% |
| Equation 19, separate coefficients by event | 16 | 0.769% |
| Equation 19, shared coefficients | 8 | 0.913% |
| Equation 19, shared and $b=0$ | 7 | 0.953% |
| Equation 1, fitted fractions | 16 | 0.874% |
| Four terms from the search, equation 21 | 5 | 1.042% |

*Table 14. Equation 19 uses four additional measured baselines and four measured positions at $e=1$, omitted from the count. The fit and test samples each started with four million states. Using a special value at $e=1$ also goes beyond the rules of the main search.*

The shared fit gives $\alpha_M=2.46$, $\alpha_{\rm prev}=3.75$, $\gamma=2.95$ and $b=-0.23$. With separate fits the constants are −0.22 and −0.25. The errors grow at large $e$. Within each kind and age difference, the variance of the residual divided by the variance of the coordinate is 0.48–0.87% for $e\le4$ and 1.54–5.45% for $e=5,6,7$. This particular diagnostic centres the residual within each group.

**Why just one slope change per comparator?** An inactive comparator contributes immediately through equation 12. An active comparator can contribute through neuron 5 two steps later. For neurons 7 and 8 the latter terms are $-1.33(\theta_7-x)^+$ and $-1.78(\theta_8-x)^+$. The two sides of a threshold are related by

$$(\theta-x)^+=(x-\theta)^+-(x-\theta).\tag{20}$$

For fixed $e$, fitting a separate slope on each side is redundant once the linear terms are present. Across $e$, the linear part in equation 20 can itself vary with the threshold coefficients. The shared fit in equation 19 therefore makes an additional approximation. In the earlier fit with both sides free, coefficients as large as −33 and +9 appeared.

To compare with equation 19, divide the delayed terms by $0.9735^2$. This changes −1.33 and −1.78 to about −1.40 and −1.88. Combining them with the immediate terms predicts −6.78 for neuron 7 and +2.22 for neuron 8, ignoring other routes and the small delayed terms from 1 and 6.

| Slope change $\beta_n$ | Neuron 1 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|
| Prediction from these routes | +1.41 | −0.20 | −6.78 | +2.22 |
| Estimated thresholds, both kinds | +1.51 | +0.10 | −5.46 | +3.06 |
| Estimated thresholds, new runner-up | +2.01 | +0.44 | −4.16 | +2.93 |
| Actual thresholds, both kinds | +1.54 | +0.53 | −5.59 | +2.43 |
| Actual thresholds, new runner-up | +1.87 | +0.83 | −5.48 | +2.36 |

*Table 15. Actual thresholds bring neuron 8 close to the prediction. Neuron 6 has the opposite sign. For neuron 7, restricting to new runner-ups at $e\ge4$ with actual thresholds gives −4.33.*

With overtakings alone, the input usually exceeds every threshold. The coefficients are poorly determined. For example, $\alpha_M=17.38$ and $\gamma=-16.70$ occur together with slopes $4.20,1.05,7.35,6.39$. A small prediction error here gives little reason to interpret individual coefficients.

### 6.2 What else changes when neuron 7 switches off?

Neuron 4 can signal a new maximum even when the new input only comes second. Its threshold drops as the old maximum ages. Compare it to neuron 7's threshold.

| Both kinds pooled | $e=1$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old-maximum coefficient for $\theta_4$ | 0.99 | 0.98 | 0.96 | 0.88 | 0.77 | 0.69 | 0.69 |
| Old-maximum coefficient for $\theta_7$ | 1.02 | 1.01 | 1.01 | 0.87 | 0.72 | 0.62 | 0.63 |
| Fraction within $0.05M_{\rm old}$ of each other | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | 0.64 | 0.72 |

*Table 16. Fits on 894,914 states. For new runner-ups observed two steps later, the median signed difference $(\theta_7-\theta_4)/M_{\rm old}$ at $e=4,5,6,7$ is $+0.003,-0.033,-0.046,-0.040$.*

Compare the slope of the coordinate two steps later with respect to the event input, holding fixed which of comparators 1, 6 and 8 are on. At $e\ge4$ the direct change from switching off neuron 7 is $0.9735^2\kappa_7\simeq-5.10$. Losing its later contribution through neuron 5 gives another −1.33, for **−6.43** in total.

Across the three patterns compared, neuron 4 fired in 70–99% of states with 7 off and 0.2–20% with 7 on. The route from 4 through 5 contributed +1.43 to +1.75 to the slope difference. The remaining routes contributed +0.47 to +1.95. The observed difference was only −4.53 to −2.85.

Juniper repeated the comparison holding neuron 4 silent. The difference was then **−6.40 to −6.22**. With neuron 7 off, firing neuron 4 added +2.0 to +2.7. This explains why improving the threshold estimate alone did so little for neuron 7 in table 15. One fitted slope was picking up both changes.

### 6.3 Starting from the search

A term in the search is a fitted number times a function of ages times a value. The values are $M_t$, $S_t$ and, when allowed, the positive or negative part of $S_{\rm prev}$ separately. A cosine with a fitted phase counts as one term and two numbers.

The standard search uses either age, their minimum, their maximum, their signed difference or their absolute difference. Candidate functions include constants, first and second powers of an age argument, exponential factors from the modes, those factors times the argument, and oscillations with or without decay. A term may also carry a runner decay factor. The main search excludes indicators.

Every subset up to three terms was searched. Above three, the search kept 2,000 candidates at each size, tried extending them and refined the choices by swapping terms. These are the best formulas found within the candidate sets. For larger sizes the search can miss better combinations.

The best four-term formula found for both kinds together uses five fitted numbers.

$$\begin{aligned} \widehat\zeta={}&2.35\cdot0.9735^{a_{\rm new}+2e}\,M_t\\ &+6.18\cdot0.9735^{a_{\rm new}+2e}\,S_t\\ &+1.42\cdot0.9735^{a(M_t)}\cos\!\big(42.75^\circ(e-2.49)\big)\,S_t\\ &+0.0907\cdot0.9735^{a(S_t)}e^2\,S_{\rm prev}^+ . \end{aligned}\tag{21}$$

The rising $e^2$ term approximates the growing coefficient in table 2. Several curves can do this. The particular powers chosen by the search are weak evidence for how the network computes the coefficients.

With 7, 9 and 16 fitted numbers the search leaves 0.818%, 0.747% and 0.674%. The last of these uses the negative part too. Equation 19 costs more at comparable accuracy. Its advantage is that the individual contributions can be tested against the weights.

### 6.4 Do separate formulas help?

| Total terms | Shared | Split by event | Shared, with $S_{\rm prev}$ | Split, with $S_{\rm prev}$ |
|---:|---:|---:|---:|---:|
| 2 | 2.54% | 11.91% | 2.54% | 11.91% |
| 4 | 1.68% | 2.43% | 1.04% | 2.43% |
| 6 | 1.62% | 1.69% | 0.75% | 1.59% |
| 8 | 1.61% | 1.61% | 0.70% | 0.85% |
| 10 | 1.61% | 1.60% | 0.67% | 0.72% |
| 12 | 1.60% | 1.60% | 0.65% | 0.68% |

*Table 17. Percentage of variance left across the main case. Splitting assigns half the terms to each kind. For orientation, the conditional minima are 1.48% without the previous value and 0.51% with its positive part. Allowing the negative part adds information beyond that second benchmark.*

With four terms **in total**, sharing wins by a wide margin. With four terms **per formula**, splitting gives 0.85% against 1.04% for a single formula. At ten terms without the previous value, the split is marginally better at the precision shown. The advantage of sharing is clearest for short formulas.

Here are the best three-term formulas using only the two current values. Written in the two ages, they make it possible to see where a difference of ages enters.

**New runner-up**, $a(S_t)<a(M_t)$, 1.57% left.

$$\begin{aligned} \widehat\zeta={}&2.46\cdot0.9735^{2a(M_t)} M_t\\ &+6.60\cdot0.9735^{a(M_t)}1.0099^{a(S_t)} S_t\\ &+0.54\cos\!\big(42.75^\circ(a(M_t)-a(S_t)-2.83)\big) S_t . \end{aligned}\tag{22}$$

**Overtaking**, $a(M_t)<a(S_t)$, 1.82% left.

$$\begin{aligned} \widehat\zeta={}&2.46\cdot0.9735^{a(M_t)+a(S_t)} M_t\\ &+5.96\cdot(0.9735\cdot1.0099)^{a(M_t)} S_t\\ &+0.33\cdot0.735^{a(M_t)-a(S_t)}\\ &\qquad{}\cdot\cos\!\big(43.00^\circ(a(M_t)-a(S_t)+1.86)\big) S_t . \end{aligned}\tag{23}$$

The power of 0.735 grows here because its exponent is negative. At a separation of seven steps the factor is about 8.6.

### 6.5 Does the difference of ages still help within one kind?

A formula containing $a(M_t)-a(S_t)$ only shows that the search chose it. To measure the benefit, repeat the search with different allowed arguments.

- **Standard** uses the choices in §6.3.
- **Signed sums** allows coefficients $-1,0,1$ on the two ages in each argument. The same bound applies to the combined exponent of 0.9735 in a product. Different bases may reuse an age. This includes sums and negated ages absent from the standard set.
- **No minus** permits either age and their sum. No argument contains a negative coefficient.
- **Single ages** allows products of a function of one age and a function of the other. Each individual argument uses just one age.

| Event | Previous value allowed? | Terms | Standard | Signed sums | No minus | Single ages |
|---|---|---:|---:|---:|---:|---:|
| New runner-up | No | 3 | 1.57% | 1.56% | 1.86% | 1.81% |
| New runner-up | No | 4 | 1.42% | 1.43% | 1.70% | 1.65% |
| Overtaking | No | 3 | 1.82% | 1.81% | 2.69% | 2.41% |
| Overtaking | No | 4 | 1.80% | 1.80% | 2.07% | 1.97% |
| New runner-up | Yes | 4 | 0.90% | 0.83% | 1.34% | 1.25% |
| New runner-up | Yes | 6 | 0.63% | 0.62% | 1.09% | 1.02% |
| Overtaking | Yes | 4 | 0.80% | 0.80% | 2.11% | 1.91% |
| Overtaking | Yes | 6 | 0.72% | 0.71% | 1.37% | 1.15% |

*Table 18. Test variance left within the indicated kind. The candidate sets overlap without being nested. In particular, a signed-sum formula can beat the standard search.*

The clearest comparison is the four-term overtaking formula with the previous value. Letting arguments contain differences cuts the error from 2.11% to 0.80%. Products of single-age functions can reconstruct relative phase through the cosine subtraction identity. That generally costs extra terms. The evidence concerns how economically a formula represents the dependence.

For a **new runner-up**, the signed-sum search found this four-term fit, leaving 0.83%.

$$\begin{aligned} \widehat\zeta={}&2.28\cdot0.9735^{a(M_t)}1.0099^{-a(M_t)} M_t\\ &+6.47\cdot0.9735^{a(M_t)-a(S_t)}1.0099^{-(a(M_t)+a(S_t))} S_t\\ &+0.31\cdot0.9735^{a(S_t)}0.735^{a(S_t)-a(M_t)}\\ &\qquad{}\cdot\cos\!\big(43.00^\circ(a(S_t)-a(M_t)+1.97)\big)S_t\\ &+0.164\,(a(M_t)-a(S_t))\,0.8373^{a(S_t)-a(M_t)} S_{\rm prev}^+ . \end{aligned}\tag{24}$$

The first term illustrates the convention about different bases. A rule allowing each age to occur only once per term would require a separate search.

### 6.6 Which extra terms were worth including?

**A special case for consecutive arrivals.** In the simple fit using a constant $c_M$ and a baseline plus a clock cosine for each runner-up, seven numbers leave 1.27%. Giving each runner-up a separate adjustment at $e=1$ reduces that to 0.90% with nine numbers. In the broader search, neither the $e=1$ indicator nor the $a_{\rm new}=2$ indicator entered the ten leading formulas at any tested size through twelve terms.

**The negative part of the previous runner-up.** Among the winning formulas it first enters at eight terms for overtakings, nine for new runner-ups and ten for the shared fit. Table 2a shows how little it adds when coefficients are free in every cell.

**The age of the previous runner-up.** The estimated minimum falls from 0.513% to 0.385%. In the shared search the first gain is at seven terms, 0.713% to 0.699%. At twelve terms the change is 0.648% to 0.598%. This search uses age zero when $S_{\rm prev}\le0$. It allows functions of that age and its differences from the two current ages, with no extra multiplicative runner decay on those functions.

## 7. What remains uncertain and what was checked

The timing of the two arrivals explains much of the variation in the coefficients on the two runner-ups. The boundary for the next input depends on how the network combines many coordinates. The most informative cases are the ones where those two descriptions diverge, especially overtakings five or six steps apart.

**Two unresolved mechanisms.** Table 7a shows that after a new runner-up the two scores usually move together even when every non-pulse neuron passes the change at the event. Which weights and subsequent changes in neuron activity make the runner-up's score respond so differently after an overtaking? The second question is how much of the baseline $L_n$ in equation 14 can be derived from the weights.

[Table 12 of the network overview](../network-overview/report.md) combines the level and clock contributions using the weights and two measured level amplitudes. The threshold positions still differ from the fitted ones by up to 0.25 at $e=5,6,7$. The runner contribution of about 0.07 accounts for part of the discrepancy. Despite that error, the resulting contribution to the scores through the tape peaks at the old maximum's position for every $e=3,\ldots,9$ in that wider experiment. At $e=2$, the position of age 9 scores higher when it exists, which requires the event to be at the final step.

**A modelling decision.** An age-dependent intercept would let the searches capture some effects of unobserved inputs. Equation 18 gives a reason to check how such a formula transfers to another input distribution before treating it as a general law.

### Differences from the original account

- **Two tests of the comparison.** Table 5 includes Juniper's half replacement. Table 7a combines the split by score with the split at the event. The two scores already move together in most states after a new runner-up. After an overtaking, most of the cancellation requires the corrections in table 7.

- **Raw previous value.** The row labelled “raw” in `free_cells_main.py` uses independent columns for $\max(S_{\rm prev},0)$ and $\min(S_{\rm prev},0)$. I refitted with a single column for $S_{\rm prev}$ on the same draws. The sign of the comparison changes, as shown in table 2a.
- **Negative inputs.** The unconditional −0.40 in the original explanation changes under the selection of later inputs. Equation 18 follows by integrating the normal density up to zero and dividing by $\Phi(S_t)$. The measured intervention results are unchanged.
- **Scope of the comparison.** Table 6 shows group averages. The cancellation varies across activity patterns. The level contribution on $M_t$ is positive for overtakings at $e=4,5$. The bisection test brackets a crossing, and the intervention that reduces the current runner-up's coefficient leaves it at 1. These distinctions limit how literally to read “the network compares with $S_t$”.
- **Accounting for the fits.** The percentages use the fitted coefficients before rounding. Equation 1 displays 2.09 and 6.93 where the original rounded them to 2.1 and 6.9. I separated the threshold prediction from the measured comparator contribution in table 10 and the two event kinds in the ranges for the fast modes in §4.5.

### Evidence and reproducibility

I used [Runner's report](formula_main_case.md) and the experiments by Runner, Juniper and the earlier reviewers. The scripts and saved results are in [the experiment folder](hide/formula_search/). Names below refer to the `.py` scripts and, where present, the `.txt` outputs of the same name.

| Question | Where to look |
|---|---|
| State, weights and mode normalisation | [common.py](../mechanistic-report/hide/common.py), [modes.py](../mechanistic-report/hide/modes.py), [runner_given_four.py](hide/runner_given_four.py) |
| Conditional minima and linear fits | `best_possible_split`, `best_possible_sv` with and without `age`, `free_cells_main`, `free_cells_age`, `formula_sprev`, `formula_sprev_share`, `formula_sprev_tables`, `formula_sprev_e1`, `v_juniper/table2_checks` |
| Answers and crossings | `answers_by_gap`, `answers_between`, `v_juniper/comparison_value`, `v_juniper/repair_runner`, `v_juniper/repair_runner_u50` |
| Mode contributions and derivatives | `v_juniper/comparison_value_by_mode`, `comparison_value_patterns`, `v_juniper/comparison_value_sprev_by_neuron`, `comparison_value_bystander`, `comparison_value_through_event`, `v_juniper/sprev_through_event`, `sprev_two_scores` |
| Event and clock | `v_fable_review/rev_write`, `comparators_at_event`, `comparator_thresholds`, `threshold_law`, `clock_footprint`, `v_juniper/thresholds_at_event`, `v_juniper/threshold_law_check` |
| Delayed update | `neuron5_route_state`, `v_juniper/neuron5_channel`, `v_juniper/neuron5_feedback` |
| Constants and curvature | `kink_cells`, `constant_sources`, `v_juniper/generic_terms_check`, `free_cells_contender`, `free_cells_contender_k`, `free_cells_generic2` |
| Predicted and actual thresholds | `mech_formula`, `mech_formula_true`, `comparator7_routes`, `v_juniper/kink7_neuron4`, `threshold4_vs_7` |
| Search space and results | `fs_common`, `fs_main`, `make_spec_main`, `fs_modal_main`, `fs_search`, `show_main`, [fronts_main.txt](hide/formula_search/fronts_main.txt) and `resultsM_*.json` |

**Earlier checks.** The resampling scripts checked that the fixed quantities were preserved and compared mean $t$ and mean coordinate with natural samples. The search used 20 million draws for fitting and two independent sets of 20 million for testing, before selection. The shared fit used 7,161,886 main-case states. The two test scores for equation 21 were 1.042% and 1.043%.

Runner recorded unchanged results on rerunning 21 local scripts on 12 December. This excluded the remote searches, Juniper's scripts and later additions. Fable and Juniper independently recomputed selected quantities. A further reviewer compared the earlier tables with the outputs. Five substantive issues in earlier drafts were corrected. Juniper separately checked the clock calculation, constant and quadratic fits, comparison derivatives, and the interaction of neurons 4 and 7.

The earlier reviews did not cover every result. The detailed neuron 5 split, the per-age kink results, the origin of the constant, the fit using actual thresholds, the bystander and two-score tests, and Juniper's split by route through the event have less independent replication. The original report records no human verification.

**My checks.** I read the experiment code and saved results, reconstructed the runner eigenvector from the trained weights, checked its input and comparator coefficients, and recomputed table 2a and the two examples with [this script](hide/lyra_main_case_check.py). I also recombined the two event types using their test-set sums of squares to check table 17. I used the saved searches and conditional resampling estimates. I did not repeat those searches, the full resampling study or every intervention.

For [table 7a](hide/lyra_comparison.txt) I drew two independent samples of a million sequences each with [this script](hide/lyra_comparison.py). I required $t\le8$ and $S_{\rm prev}>0$ in the main case. To check equation 10a I added $10^{-8}$ to the earlier input. At the event I added each non-pulse neuron's change in pre-activation to its original activity. I then ran the remaining steps normally. In all 253,303 retained states the two contributions estimated from the changes in scores and their sum estimated by fresh bisection agreed with the derivatives to within $10^{-4}$. This calculation has had no independent review.
