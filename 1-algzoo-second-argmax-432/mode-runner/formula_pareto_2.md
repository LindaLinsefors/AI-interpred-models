# The runner coordinate: the coefficients set at an event, and the decay after it

## Summary

All results are for states where at least two inputs so far are positive ($S_t > 0$, your choice; 85% of states). An **event** is the arrival of a new maximum or a new runner-up. In the **main case**, where both the maximum $M_t$ and the runner-up $S_t$ are at least two steps old (42% of these states),

$$\zeta_{\text{runner}} \approx 0.9735^{\,a_{\text{new}}}\,\big(c_M(e, \text{kind})\,M_t + c_S(e, \text{kind})\,S_t\big), \tag{S1}$$

where $a_{\text{new}}$ is the number of steps since the newer of $M_t$, $S_t$ arrived, $e = |a(M_t) - a(S_t)|$ is how old the older one was when the newer one arrived, the **kind** of event is new runner-up or overtaking, and $c_M$, $c_S$ are numbers fixed at the event. The other six **cases** (an event 0 or 1 steps ago) are the special cases, defined in section 1.

1. **In the main case, after the event the coordinate mostly just decays, at about the runner eigenvalue 0.9735.** Equation S1, with one $c_M$ and one $c_S$ for each $(e, \text{kind})$ (28 numbers), leaves 1.60% of the variance. Free coefficients for every pair of ages leave 1.59%, and no function of $M_t$, $S_t$ and their ages can leave less than 1.49%. The best single decay factor on a grid of 0.0025 is 0.9725; separate factors for $M_t$ and $S_t$ fit slightly better (0.960 and 0.980). Small drifts remain (table 4), and a third value, the previous runner-up, fades faster than 0.9735 (table 8).
2. **The coefficients set at the event depend on $e$.** $c_M$ is 1.6–2.4. $c_S$ is 6.5–7.4 when the two inputs arrived 1–3 steps apart, and about 4 when they arrived 6–7 steps apart (table 5). This is where the factor $0.9735^e$ of the earlier formula `formula_M_(t-1)_S_t.md` comes from (section 3).
3. **At the event step itself the coordinate holds three values:** the maximum, the current runner-up and the previous runner-up $S_{\text{prev}}$. After a new runner-up,

$$\zeta_{\text{runner}} \approx c_M\,M_t + c(e)\,S_t + \big(K - c(e)\big)\,S_{\text{prev}}^+, \tag{S2}$$

with $c_M$ = 1.5–2.2, $K$ a total that varies by about ±10% (5.4–6.6), and $c(e) \approx 1.7 + 3.5\cos\!\big(42.75^\circ (e - 2.85)\big)$. After an overtaking the same holds for $S_t$ and $S_{\text{prev}}$ ($K$ = 7.0–8.4, $c(e) \approx 2.8 + 4.3\cos(42.75^\circ (e - 2.77))$), but the new maximum's own coefficient is about 0 at that step. When the older input was about 3 steps old the current runner-up gets most of $K$; when it was about 7 steps old the previous runner-up gets all of it (table 7). Most coefficients settle within two steps; the previous runner-up's keeps fading by about 8% per step (table 8).
4. **This is why the special cases need more terms than the main case.** Given only $M_t$, $S_t$ and their ages, no function leaves less than 6.3–12.7% of a special case's variance (main case 1.49%): the third value $S_{\text{prev}}$ is missing. With it allowed, most of the difference goes; in (0,1) and (1,0), where two events came within two steps, still more values are needed. Each value then needs a constant and a cosine, because the cosine is as large as the constant. One step after an event the case $e = 1$ is an exception (section 4).
5. **The freely fitted decay rates and frequencies are not needed at the event step.** A constant plus a clock cosine at the network's own frequency (3 numbers) fits better than a cosine with a fitted decay and frequency (4 numbers) in the two cases at the event step. One step after the event it does so only once $e = 1$ gets its own number (table 9).
6. **Unresolved: why $e = 1$ is an exception one step after the event.** Why the constant and the cosine take the values they do has since been explained by the comparator thresholds (`formula_main_case.md`, section 4; summary in section 6 here).

**Checks done.**
- The search code, the scoring and the "best possible" method were reproduced blind by independent agents on 2026-12-02, on all states. These runs use the same code with the $S_t > 0$ filter added.
- Juniper, a second Claude (Fable 5.2) that you set up on 12-10, checked every table of this report against the outputs in two passes, reran tables 3 and 9, produced table 7, and found the constant + cosine form of result 3; I reproduced their numbers for table 9 and the $S_t$ rows of table 7. Juniper also proposed the form of result 1 and the like-for-like comparison of result 4.
- Every "best possible" value passed its built-in checks: the fixed quantities are unchanged in all resampled states, and the resampled states' mean of $t$ and of $\zeta_{\text{runner}}$ agree with the natural states. These checks caught one bug in my new variant of the method, which I fixed.
- On 12-12 I rewrote the text after your reading comments, then corrected it after a cold reading by a fresh agent (organised by Juniper), which checked every table against the outputs; no numbers changed.
- No person has checked any of this.

## 1. Definitions

**The network.** The state after step $t$ is $h_t = \mathrm{ReLU}(W_{ih}\,x_t + W_{hh}\,h_{t-1})$, 16 neurons. Neurons 4, 5 and 9 are the pulse neurons; the other 13 are written $N$. The **resting map** $A = W_{hh}[N, N]$ is the exact one-step map of $h_t[N]$ on a step with $x_t = 0$, the pulse neurons silent and no neuron of $N$ clipped by the ReLU; real steps depart from it, which is why the formulas are fitted rather than derived.

**Eigenvalues of $A$ used here.** Each eigenvector of $A$ defines a mode, and the state's coordinate along it changes from step to step by the eigenvalue. A real eigenvalue $\lambda$ multiplies the coordinate by $\lambda$ each step. A complex pair $|\lambda|\,e^{\pm i\omega}$ turns it by $\omega$ per step and multiplies its size by $|\lambda|$, the decay factor per step.

| mode | decay factor per step | turn per step |
|---|---|---|
| runner | 0.9735 | – |
| level | 1.0099 | – |
| clock | 0.951 | 42.75° |
| short clock | 0.735 | 43.00° |
| second harmonic | 0.937 | 83.28° |
| third harmonic | 0.837 | 124.78° |
| alternating | −0.928 (sign flips each step) | – |

*Table 1. Eigenvalues of the resting map that the formulas may use.*

**The runner coordinate.** $\zeta_{\text{runner}}(t) = \ell_{\text{runner}} \cdot h_t[N]$, with $\ell_{\text{runner}}$ the left eigenvector of $A$ for 0.9735. It is scaled so that $\ell_{\text{runner}} \cdot W_{hh}[N, 4] = 1$: one unit of neuron 4's activity writes exactly 1 into the coordinate on the next step. All values of $\zeta_{\text{runner}}$ are then divided by $w_4 = 10.157$, neuron 4's input weight. So a new maximum $x$ that makes neuron 4 fire at $w_4\,(x - \theta_4)$ adds $x - \theta_4$ to $\zeta_{\text{runner}}$, where $\theta_4$ is neuron 4's threshold. (This scaling matters only where coefficients are compared with earlier reports or with neuron 4's write; percentages, phases and decay factors do not depend on it.)

**States.** A state is a sequence $x_0, \dots, x_t$ of independent $\mathcal N(0,1)$ inputs, with $t$ uniform on $2..9$.

**Values and ages.**
- A **step** is one input. The **age** of an input is the number of steps since it arrived: $x_{t-a}$ has age $a$.
- $M_t$ and $S_t$ are the largest and second-largest of $x_0..x_t$, and $a(M_t)$, $a(S_t)$ their ages. $M_{t-1}, S_{t-1}$ and $M_{t-2}, S_{t-2}$ are the same for the inputs up to one and two steps earlier.
- Only states with $S_t > 0$ are used, so $M_t$ and $S_t$ are positive. For a value $v$ that can be negative, $v^+ = \max(v, 0)$.

**Cases**, by $(a(M_t), a(S_t))$, each 0, 1 or "$>1$":
- (0,1), (0,>1): $x_t$ is a new maximum.
- (1,0), (>1,0): $x_t$ is a new runner-up.
- (1,>1), (>1,1): the event was one step ago.
- (>1,>1): the **main case**; the last event was at least two steps ago.

**Formulas.** A formula is a sum of **terms**. A term is a number, times a function of the ages, times $v^+$ of one allowed value $v$. No indicator functions $\mathbf 1[\cdot]$ (your rule). (The search could also use negative parts $\min(v, 0)$; no formula with up to five terms on any front uses one.)
- **Allowed values.** In the main case only $M_t$ and $S_t$, with their two ages. In the special cases $M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}$, $x_t$, $x_{t-1}$ and the ages of the first six. Several of these coincide within a case; in (0,1), for example, $M_{t-1} = S_t$.
- **Functions of the ages.** In what follows, $u$ stands for an age, or for the difference, absolute difference, minimum or maximum of two ages. The functions are:
  - powers $\lambda^u$ of the three real eigenvalues;
  - cosines $\cos(\omega\,(u - \varphi))$ at the four turning frequencies, undamped or multiplied by their decay factor $|\lambda|^u$;
  - $u$, $u^2$ and, new in this search, $u\,|\lambda|^u$ for each decay factor;
  - products of a runner power $0.9735^{u'}$ with any of these.
- A cosine has a fitted phase $\varphi$, in steps. It counts as one term and two fitted numbers.

**Scores.**
- **Variance left**: mean squared error divided by the variance of $\zeta_{\text{runner}}$ within the case (or over all states, where said). The fronts (table 2) are fitted on 20 million states and scored on 20 million others; the fits of tables 3–8 use 8 million states and are scored on the same states (with 2–112 numbers that makes no visible difference).
- **Best possible**: $\mathrm E\big[\mathrm{Var}(\zeta_{\text{runner}} \mid \text{allowed quantities})\big]$ as a share of the same variance. It is the variance left by the best function of the allowed quantities, found by exact conditional resampling: fix the allowed quantities of a state, redraw everything else from its distribution given them, and measure how much $\zeta_{\text{runner}}$ still varies.
- **Front**: for each number of terms $k$, the best formula with $k$ terms. For $k \le 3$ every subset of the candidate functions was tried. Beyond that, a beam search: the 2000 best formulas with $k$ terms were kept and each extended by one term, then improved by swapping terms.

## 2. How much each case leaves

<!-- markdownlint-disable MD033 -->
<table>
<tr><th>case</th><th>share of states</th><th>k = 1</th><th>2</th><th>3</th><th>4</th><th>5</th><th>best possible</th></tr>
<tr><td>(0,1)</td><td>4.1%</td><td style="background:rgb(250,120,150);color:#111">6.13%</td><td style="background:rgb(250,165,150);color:#111">2.86%</td><td style="background:rgb(250,207,150);color:#111">1.42%</td><td style="background:rgb(226,230,150);color:#111">0.63%</td><td style="background:rgb(209,230,150);color:#111">0.46%</td><td style="background:rgb(150,230,150);color:#111">0.15%</td></tr>
<tr><td>(0,&gt;1)</td><td>12.4%</td><td style="background:rgb(250,120,150);color:#111">17.76%</td><td style="background:rgb(250,163,150);color:#111">8.68%</td><td style="background:rgb(249,230,150);color:#111">2.86%</td><td style="background:rgb(213,230,150);color:#111">1.46%</td><td style="background:rgb(200,230,150);color:#111">1.16%</td><td style="background:rgb(150,230,150);color:#111">0.46%</td></tr>
<tr><td>(1,0)</td><td>4.1%</td><td style="background:rgb(250,120,150);color:#111">12.21%</td><td style="background:rgb(250,148,150);color:#111">7.03%</td><td style="background:rgb(250,192,150);color:#111">2.97%</td><td style="background:rgb(250,225,150);color:#111">1.55%</td><td style="background:rgb(209,230,150);color:#111">0.60%</td><td style="background:rgb(150,230,150);color:#111">0.17%</td></tr>
<tr><td>(1,&gt;1)</td><td>12.4%</td><td style="background:rgb(250,120,150);color:#111">11.98%</td><td style="background:rgb(250,135,150);color:#111">9.47%</td><td style="background:rgb(250,177,150);color:#111">5.04%</td><td style="background:rgb(250,228,150);color:#111">2.32%</td><td style="background:rgb(220,230,150);color:#111">1.39%</td><td style="background:rgb(150,230,150);color:#111">0.43%</td></tr>
<tr><td>(&gt;1,0)</td><td>12.3%</td><td style="background:rgb(250,120,150);color:#111">24.30%</td><td style="background:rgb(250,154,150);color:#111">13.15%</td><td style="background:rgb(250,217,150);color:#111">4.28%</td><td style="background:rgb(228,230,150);color:#111">2.27%</td><td style="background:rgb(221,230,150);color:#111">1.97%</td><td style="background:rgb(150,230,150);color:#111">0.49%</td></tr>
<tr><td>(&gt;1,1)</td><td>12.4%</td><td style="background:rgb(250,120,150);color:#111">22.32%</td><td style="background:rgb(250,167,150);color:#111">9.60%</td><td style="background:rgb(250,195,150);color:#111">5.89%</td><td style="background:rgb(250,218,150);color:#111">3.89%</td><td style="background:rgb(226,230,150);color:#111">2.01%</td><td style="background:rgb(150,230,150);color:#111">0.45%</td></tr>
<tr><td>(&gt;1,&gt;1)</td><td>42.4%</td><td style="background:rgb(250,120,150);color:#111">11.95%</td><td style="background:rgb(201,230,150);color:#111">2.54%</td><td style="background:rgb(165,230,150);color:#111">1.76%</td><td style="background:rgb(161,230,150);color:#111">1.68%</td><td style="background:rgb(158,230,150);color:#111">1.64%</td><td style="background:rgb(150,230,150);color:#111">1.49%</td></tr>
<tr><td><b>all states</b></td><td>100%</td><td style="background:rgb(250,120,150);color:#111"><b>9.35%</b></td><td style="background:rgb(250,199,150);color:#111"><b>3.87%</b></td><td style="background:rgb(219,230,150);color:#111"><b>1.90%</b></td><td style="background:rgb(184,230,150);color:#111"><b>1.25%</b></td><td style="background:rgb(164,230,150);color:#111"><b>0.98%</b></td><td style="background:rgb(150,230,150);color:#111"><b>0.82%</b></td></tr>
</table>
<!-- markdownlint-enable MD033 -->

*Table 2. Variance left within each case by the best formula with $k$ terms. Colour runs, on a log scale within each row, from the best possible value (green) to the 1-term value (red). The last row is the variance left over all states with $S_t > 0$, each case using its own $k$-term formula.*

The main case comes within 1.2 times its best possible value at $k = 3$; at $k = 5$ the special cases are still 3–4 times theirs. Section 4 says why.

## 3. The main case

**The last event.** Of $M_t$ and $S_t$, call the one that arrived later the **newer input** and the other the **older input**.
- $a_{\text{new}} = \min(a(M_t), a(S_t))$ is the number of steps since the newer input arrived.
- $e = |a(M_t) - a(S_t)|$, the **gap**, is how old the older input was when the newer one arrived. Then $a(\text{older input}) = a_{\text{new}} + e$.
- There are two **kinds** of event. A **new runner-up**: $S_t$ is newer; it pushed the previous runner-up out. An **overtaking**: $M_t$ is newer; the previous maximum became $S_t$.
- $S_{\text{prev}}$ is the **previous runner-up**: the runner-up just before the newer input arrived (0 if there was none). In the special cases below, $S_{t-2}$ is $S_{\text{prev}}$, except in the few states where $x_{t-1}$ also entered the top two.

**Free per cell.** A **cell** is one pair of ages, for example $a(M_t) = 3$, $a(S_t) = 5$. Within each cell, fit
$$\zeta_{\text{runner}} \approx c_M\,M_t + c_S\,S_t$$
by least squares on that cell's states only, so each cell gets its own two numbers (56 cells, 112 numbers). Inside one cell the ages are fixed, so every formula of the allowed kind collapses to (a number) $\cdot M_t$ + (a number) $\cdot S_t$; the free per-cell fit picks the best two numbers in every cell, so no allowed formula can leave less. Best possible can leave less, because it also allows functions that are not linear in $M_t$, $S_t$ (such as a kink at some value). In table 6 the special cases use the same two-age cells unless the column says otherwise; in the last two columns a cell is a combination of all six ages.

**The claim tested in table 3.** After the last event the coordinate does nothing but shrink by the runner eigenvalue, 0.9735 per step; the ages enter otherwise only through the gap $e$ and the kind of event:

$$\zeta_{\text{runner}} \approx r^{\,a_{\text{new}}}\,\big(c_M(e, \text{kind})\,M_t + c_S(e, \text{kind})\,S_t\big), \tag{1}$$

with $r = 0.9735$ and $c_M$, $c_S$ one free number for each pair $(e, \text{kind})$: 28 numbers. $c_M$ and $c_S$ are then the coefficients set at the event. The first two rows of table 3 are benchmarks; the others test the claim: other decay factors (is it really the eigenvalue?), and dropping the kind or $e$ (are both needed?).

| model | fitted numbers | variance left |
|---|---|---|
| best possible (any function of $M_t$, $S_t$ and the two ages) | – | 1.493% |
| free per cell | 112 | 1.591% |
| equation 1 with $r = 0.9735$ (the runner eigenvalue) | 28 | 1.602% |
| equation 1, best $r$ on a grid of step 0.0025: 0.9725 | 29 | 1.603% |
| equation 1 with $r = 0.97$, or $r = 0.98$ | 28 | 1.615%, 1.648% |
| equation 1 with $r = 0.95$, or $r = 1.00$ | 28 | 2.20%, 2.37% |
| equation 1, separate $r$ for $M_t$ (0.960) and for $S_t$ (0.980), same grid | 30 | 1.597% |
| equation 1 with $r = 0.9735$, $c$ not split by kind | 14 | 1.752% |
| equation 1 with $r = 0.9735$, $c_M$ and $c_S$ constants (no dependence on $e$) | 2 | 4.515% |

*Table 3. The main case. Equation 1 loses 0.011 points against free cells. Moving the decay factor to 0.97 or 0.98 costs 0.013 and 0.046 points. Telling the two kinds of event apart is worth 0.15 points; the dependence on the gap $e$ is worth 2.9 points.*

So equation 1 comes within 0.011 points of the free per-cell fit. An alternative the table does not rule out: $M_t$ and $S_t$ each fade at slightly different rates (0.960 and 0.980 fit a little better), and 0.9735 is a compromise between them and the faster fading of $S_{\text{prev}}$ (table 8), which this fit cannot see. What it leaves out, and what costs more, is the previous runner-up (section 4: allowing $S_{\text{prev}}$ would take the main case from 1.59% to 0.63%).

**What still moves after the event.** Divide each cell's free coefficients by $0.9735^{a_{\text{new}}}$. If equation 1 held exactly, every row of table 4 would be constant:

| $e$ | $a_{\text{new}}$ = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| 1 | 6.36 | 6.46 | 6.61 | 6.66 | 6.68 | 6.69 | 6.73 |
| 2 | 7.11 | 7.14 | 7.20 | 7.24 | 7.27 | 7.30 | – |
| 3 | 7.31 | 7.37 | 7.41 | 7.45 | 7.45 | – | – |
| 4 | 6.68 | 6.67 | 6.68 | 6.68 | – | – | – |
| 5 | 5.58 | 5.60 | 5.62 | – | – | – | – |
| 6 | 4.32 | 4.27 | – | – | – | – | – |
| 7 | 4.12 | – | – | – | – | – | – |

*Table 4. After a new runner-up: the free coefficient of $S_t$ in each cell, divided by $0.9735^{a_{\text{new}}}$. Every input is at most 9 steps old, so large $e$ come only with small $a_{\text{new}}$.*

The rows are nearly constant, but not exactly: over the first three steps $S_t$'s coefficient rises about 5% more than the decay allows at $e = 1$ (6.36 to 6.66), 2% at $e = 2$–3 and not at all at $e = 4$; $M_t$'s falls 6–7% more for $e \le 3$ (2.41 to 2.24 at $e = 1$) and not at all at $e = 4$. The same small drifts appear after an overtaking (`mode-runner/hide/formula_search/cells_pos.txt`).

**The coefficients set at the event.** With $r = 0.9735$:

| $e$ | new runner-up: $c_M$ | $c_S$ | overtaking: $c_M$ | $c_S$ |
|---|---|---|---|---|
| 1 | 2.34 | 6.49 | 2.18 | 6.59 |
| 2 | 1.84 | 7.16 | 2.15 | 6.74 |
| 3 | 1.62 | 7.36 | 2.13 | 6.74 |
| 4 | 1.78 | 6.68 | 2.06 | 6.09 |
| 5 | 1.86 | 5.59 | 2.03 | 4.83 |
| 6 | 2.36 | 4.31 | 2.00 | 3.86 |
| 7 | 2.34 | 4.12 | 1.84 | 3.93 |

*Table 5. Coefficients of equation 1 in the main case. Rows $e = 6$ and 7 come only from $a_{\text{new}} = 2$ or 3.*

- **The runner-up's coefficient $c_S$ is about 6.5–7.4 when the two inputs arrived 1–3 steps apart, and about 4 when they arrived 6–7 steps apart,** for both kinds of event.
- **The maximum's coefficient $c_M$ is about 2 throughout,** with a dip to 1.6 at $e = 3$ after a new runner-up.
- **Where $c_S$ is low, the previous runner-up $S_{\text{prev}}$ makes up the difference** (section 4).

**Short formulas** approximate table 5 with the functions they are allowed. The best three-term formula (1.76%) is

$$\begin{aligned} \zeta_{\text{runner}} \approx\; & 2.28 \cdot 0.9735^{\,e}\, 0.9735^{\,a(M_t)}\, M_t \\ +\; & 6.71 \cdot 0.9735^{\,e}\, 0.9735^{\,a(S_t)}\, S_t \\ +\; & 0.88 \cdot 0.9735^{\,a(M_t)}\cos\!\big(42.75^\circ\,(e - 2.835)\big)\,S_t. \end{aligned} \tag{2}$$

With $a(\text{older input}) = a_{\text{new}} + e$, it has exactly the form of equation 1.

* After a new runner-up:

$$c_M = 2.28 \cdot 0.9735^{2e}, \tag{3}$$

$$c_S = 6.71 \cdot 0.9735^{e} + 0.88 \cdot 0.9735^{e}\cos\!\big(42.75^\circ(e - 2.835)\big). \tag{4}$$

* After an overtaking:

$$c_M = 2.28 \cdot 0.9735^{e}, \tag{5}$$

$$c_S = 6.71 \cdot 0.9735^{2e} + 0.88\cos\!\big(42.75^\circ(e - 2.835)\big). \tag{6}$$

**Where the factor $0.9735^e$ comes from.** The earlier report had a factor $0.9735^e$ and neither of us could say why the gap should appear as a decay. Take the case after an overtaking, where $S_t$ is the older input, so $a(S_t) = a_{\text{new}} + e$. The $S_t$ term of equation 2 is then

$$6.71 \cdot 0.9735^{\,e}\,0.9735^{\,a(S_t)} = 0.9735^{\,a_{\text{new}}} \cdot 6.71 \cdot 0.9735^{\,2e}.$$

The first factor is the decay since the event, which is all that equation 1 allows after the event. The second, $6.71 \cdot 0.9735^{2e}$, is the coefficient $S_t$ got at the event; it is smaller when $e$ is larger. The measured $c_S$ does fall with $e$ (6.6 at $e = 1$ to about 3.9 at $e = 6$–7, table 5), so $0.9735^e$ is the formula's cheap way of making the coefficient set at the event fall with the gap. Nothing decays during the gap, and the eigenvalue in this factor need not mean anything (Juniper's point): a free number for each $e$ and kind (equation 1, 1.60%) fits better than equation 2 (1.76%). For example, after an overtaking equation 2 gives $c_S$ = 6.54, 6.58, 4.24, 3.73 at $e$ = 1, 3, 6, 7, against 6.59, 6.74, 3.86, 3.93 in table 5.

The gap is needed: all eight best two-term formulas (2.54–2.61%) have a factor in $e$ on $S_t$. The cosine's phase, 2.835 steps, is the same as on all states in the earlier search (2.834) and in the derivation from the weights in `mode-runner/formula_M_(t-1)_S_t.md` (2.84).

## 4. At the event, and why the special cases need more terms

You noticed that at two and three terms most special cases leave more of their variance than the main case, although each covers a narrower range of ages. There are three reasons.

**First, a third value.** Table 6 compares the cases on the same information.

| case | best possible given only $M_t$, $S_t$, ages | free per cell: $M_t$, $S_t$ | free per cell: $M_t$, $S_t$, $S_{\text{prev}}^+$ | free per cell of all six ages: all allowed values | best possible, all allowed |
|---|---|---|---|---|---|
| (0,1) | 6.33% | 6.53% | 4.26% | 0.20% | 0.15% |
| (0,>1) | 12.66% | 12.93% | 2.84% | 0.63% | 0.46% |
| (1,0) | 7.68% | 7.91% | 4.64% | 0.22% | 0.17% |
| (1,>1) | 7.49% | 7.61% | 1.15% | 0.53% | 0.43% |
| (>1,0) | 11.05% | 11.67% | 3.23% | 1.07% | 0.49% |
| (>1,1) | 7.21% | 7.59% | 1.43% | 0.80% | 0.45% |
| (>1,>1) | 1.49% | 1.59% | 0.63% | – | 1.49% |

*Table 6. Variance left within each case.*

- **Given the same values as the main case, every special case leaves 6–13%, the main case 1.5%.**
- **Adding the previous runner-up $S_{\text{prev}}$ removes most of the difference.** In (0,1) and (1,0), where two events happened within two steps, further values are still needed.
- **Within a cell the coordinate is close to linear in the values,** except in (>1,0) and (>1,1), the new-runner-up cases: there, free linear coefficients leave 1.07% and 0.80% against a best possible of 0.49% and 0.45%.
- **The previous runner-up matters in the main case too:** with $S_{\text{prev}}$ allowed, the main case would drop from 1.59% to 0.63%. The rules for the main case leave it out, so this part counts towards the main case's best possible value instead of costing it terms.

**Second, at the event the coefficients swing as much as their size.** In the cases at the event step, the free coefficient of each value against the older input's age $u$ (the coefficients of all other values also free per age):

| $u$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| (0,>1), overtaking now: old maximum $S_t$ | 6.51 | 6.95 | 5.48 | 2.52 | −0.45 | −1.55 | −0.62 | 1.29 |
| (0,>1): previous runner-up $S_{t-2}$ | 1.39 | 1.43 | 2.62 | 5.21 | 7.85 | 8.63 | 7.61 | 5.98 |
| (>1,0), new runner-up now: new runner-up $S_t$ | 4.49 | 4.98 | 4.17 | 1.63 | −1.24 | −1.43 | −0.51 | 0.85 |
| (>1,0): previous runner-up $S_{t-2}$ | 1.82 | 1.59 | 2.39 | 4.81 | 6.90 | 6.79 | 6.01 | 4.98 |
| (>1,0): maximum $M_t$ | 1.71 | 1.71 | 1.73 | 1.65 | 2.17 | 2.16 | 1.87 | 1.53 |

*Table 7. Coefficients at the event step. $u$ is the age of the older input, which at the event step equals $e$: $a(S_t)$ in (0,>1), $a(M_t)$ in (>1,0). At the event step the previous runner-up is $S_{t-1}$; the allowed values of these cases include $S_{t-2}$, which equals it except where $x_{t-1}$ also entered the top two, so the rows use $S_{t-2}$. Table 8 uses the true $S_{\text{prev}}^+$ and different cells, so the same coefficient differs between the two tables (for $S_t$ in (>1,0) at $u = 5$: 1.63 here, 1.23 in table 8). The rows for $S_{t-2}$ and $M_t$ are from Juniper's script; I reproduced the $S_t$ rows.*

The coordinate mostly takes the current runner-up $S_t$ (young $u$) or keeps the previous one (old $u$). The two coefficients add up to a nearly constant total $K$: 7.0–8.4 in (0,>1) and 5.4–6.6 in (>1,0). So, with $c(u)$ the coefficient of $S_t$,

$$\zeta_{\text{runner}} \approx c_M\,M_t + c(u)\,S_t + \big(K - c(u)\big)\,S_{\text{prev}},$$

with $c_M$ about 1.5–2.2 in (>1,0) (last row of table 7). Each row is close to a constant plus a clock cosine (Juniper's fit, 9 numbers per case):

- (0,>1): old maximum $2.81 + 4.33\cos(42.75^\circ(u - 2.77))$; previous runner-up $4.76 - 3.74\cos(42.75^\circ(u - 2.64))$; the coefficient of the third value, $x_{t-1}$, is small (constant 0.46). Leaves 1.565% (free per age: 1.349%).
- (>1,0): new runner-up $1.69 + 3.45\cos(42.75^\circ(u - 2.85))$; previous runner-up $4.30 - 2.91\cos(42.75^\circ(u - 2.71))$; maximum 1.86, flat. Leaves 2.181% (free per age: 1.997%).

The phases are 2.6–2.9 steps. In the main case, $c_S$ of table 5 fitted the same way has a constant of 5.8 and an amplitude of 1.6 after a new runner-up, and 5.6 and 1.4 after an overtaking (`fshape_pos.txt`), so one term per value nearly suffices there. Here the amplitude is 3–4 on a constant of 2–5: the current runner-up's coefficient changes sign, the previous runner-up's swings between 1.4 and 8.6, and each needs two terms.

In (0,>1) the search finds this form by itself once it has enough terms (in (>1,0) its four- and five-term formulas use damped short-clock cosines instead). The (0,>1) front at $k = 4$ (1.46%):

$$\begin{aligned} \zeta_{\text{runner}} \approx\; & \Big(3.29 \cdot 0.9735^{\,\max(a(S_t), a(S_{t-1}))} + 4.13\cos\!\big(42.75^\circ(a(S_t) - 2.79)\big)\Big)\, S_t \\ +\; & \Big(5.22 \cdot 0.9735^{\,|a(S_t) - a(S_{t-2})|} - 3.70\cos\!\big(42.75^\circ(a(S_t) - 2.72)\big)\Big)\, S_{t-2}^+. \end{aligned}$$

(I have written its fourth term, $3.70\cos(42.75^\circ(a(S_t) + 1.49))$, as $-3.70\cos(42.75^\circ(a(S_t) - 2.72))$; the two are equal.)

**Third, one step after the event, $e = 1$ is an exception.** In (1,>1) and (>1,1) the older input's age is $u = e + 1$, so $u = 2$ means the older input was only one step old when the event happened. A constant + cosine on every value leaves 4.19% and 4.22%. With one free number at $u = 2$ on each value it leaves 1.17% and 1.56%, against 1.15% and 1.42% free per age. Your no-indicator rule forbids that number, so the search builds the exception from large cosines that nearly cancel: in (1,>1) at $k = 5$, three cosines on $S_t$ with amplitudes 48, 80 and 46. The same exception at $e = 1$ appeared in `mode-runner/formula_M_(t-1)_S_t.md`.

*Juniper's explanation (not tested):* with $e = 1$ the older input's own coefficients, which take two steps to settle (table 8), were still settling when the event hit. The exception would then follow from table 8 rather than being a separate fact.

**How the coefficients settle.** Coefficients of the free per-cell fit with $M_t$, $S_t$, $S_{\text{prev}}$, against the time since the event:

| $e$ | event | $S_{\text{prev}}$ at $a_{\text{new}}$ = 0 | 1 | 2 | 3 | 4 | newer input at $a_{\text{new}}$ = 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | new runner-up | 1.85 | 1.04 | 0.54 | 0.57 | 0.43 | 4.03 | 4.67 | 5.84 | 5.77 | 5.82 |
| 3 | new runner-up | 1.12 | 1.51 | 0.52 | 0.53 | 0.56 | 5.12 | 5.14 | 6.68 | 6.55 | 6.40 |
| 5 | new runner-up | 5.06 | 4.96 | 2.80 | 2.58 | 2.36 | 1.23 | 1.50 | 3.74 | 3.75 | 3.81 |
| 7 | new runner-up | 6.42 | 6.42 | 4.17 | – | – | −1.45 | −1.31 | 1.39 | – | – |
| 1 | overtaking | 1.60 | 0.86 | 0.39 | 0.43 | 0.32 | −0.05 | 0.89 | 2.13 | 2.07 | 1.94 |
| 3 | overtaking | 0.98 | 1.34 | 0.41 | 0.42 | 0.44 | −0.06 | 0.89 | 2.06 | 1.99 | 1.90 |
| 5 | overtaking | 5.49 | 4.97 | 3.25 | 2.90 | 2.55 | −0.13 | 0.81 | 1.97 | 1.93 | 1.85 |
| 7 | overtaking | 8.38 | 7.98 | 5.24 | – | – | −0.38 | 0.62 | 1.81 | – | – |

*Table 8. Coefficients on $S_{\text{prev}}^+$ and on the newer input ($S_t$ after a new runner-up, $M_t$ after an overtaking). The full table, $e = 1..7$, is in `mode-runner/hide/formula_search/old_runner_up.txt`.*

- **Most of the handover happens at the event step itself, and $e$ decides it.** At small $e$, $S_{\text{prev}}$'s coefficient is already only 1–2 at $a_{\text{new}} = 0$; at large $e$ it is 5–8.
- **The coefficients jump once more between one and two steps after the event, then change slowly.** A new maximum's own value enters with about 0 at its own step, 0.9 one step later and 2.0 from the second step on.
- **After the jump, $S_{\text{prev}}$'s coefficient still fades faster than the runner decay:** at $e = 5$ after a new runner-up it falls by about 8% per step, against 2.7% for the decay, while the new runner-up's coefficient rises.

**Why there is a jump two steps after the event (an explanation, partly tested).** Neuron 4 fires at a new maximum's own step and writes into the coordinate one step later; neurons 5 and 9 fire one step after the event and write one step after that. By the scaling of section 1, neuron 4 alone predicts a coefficient of +1 on a new maximum one step after it arrived. Measured in (1,>1): 0.89, 0.92, 0.89, 0.86, 0.81, 0.79, 0.63, 0.59 for old-maximum ages 2 to 9. That is roughly right when the old maximum was young, and low when it was old. Juniper also predicted that $S_{\text{prev}}$'s coefficient at the event step would be near 5 at small $e$; it is 1–2 (table 8), so that part of the reading was wrong. (`formula_main_case.md`, section 4.5, has since found the second update: neuron 5, from the comparators that stayed on.)

## 5. Freely fitted rates

The independent checks of the earlier search found that letting decay rates and frequencies be fitted freely beat every front. The fitted values were far from the eigenvalues: decays 0.70–0.93, frequencies 11–38°. To see what they add, I took the coefficient of $S_t$ in three special cases as a function of the age it depends on, and fitted it in several ways. In each, the other values' coefficients were free per age.

| case (age) | free per age, 8 numbers | damped cosine, decay and frequency fitted, 4 numbers | clock + short clock cosines, fixed, 4 numbers | constant + clock cosine, 3 numbers | constant + clock cosine + free value at $u = 2$, 4 numbers |
|---|---|---|---|---|---|
| (>1,0) ($a(M_t)$) | 2.00% | 2.13% (0.78, 38°) | 2.16% | 2.03% | 2.03% |
| (0,>1) ($a(S_t)$) | 1.35% | 1.61% (0.74, 34°) | 1.79% | 1.39% | 1.36% |
| (1,>1) ($a(S_t)$) | 1.15% | 1.50% (0.98, 20°) | 1.60% | 1.98% | 1.15% |

*Table 9. Variance left within the case. The fitted decay and frequency are in brackets. "Clock cosine" here is undamped, at 42.75° per step.*

- **A constant plus a clock cosine at the network's frequency beats the freely fitted damped cosine,** with one number fewer, in the two cases at the event step. One step after the event it does so once $u = 2$ (the older input was one step old at the event) gets its own number.
- So the free rates were making up for a missing constant. They are no evidence for rates other than the network's.

## 6. Open questions

- **Why the constant and the cosine take the values they do (answered since, in `formula_main_case.md`, section 4).** The draft of this report offered two explanations: all four comparators switch off together at the event, or only some do. They turned out to be one mechanism. The comparators are neurons 1, 6, 7 and 8; each is on while the input is below a threshold set by the previous state. At the event, each comparator that is off writes into the coordinate an amount proportional to the input minus its threshold. Each threshold sits at $\theta_n \approx \rho_n(e)\,M_{\text{old}} + (1 - \rho_n(e))\,S_{\text{prev}}^+$, a fraction $\rho_n(e)$ of the way from $S_{\text{prev}}$ to the old maximum $M_{\text{old}}$; for a given $e$ the fraction is fixed, and as $e$ grows it turns with the clock. So the coefficients come out as a constant plus a clock cosine in $e$. That report checks this in the main case only.
- **Why $e = 1$ is an exception one step after the event.** Juniper's explanation (section 4) is untested. A check: compare the older input's coefficients at the event step when it was one step old with the settled values of table 8; if they are the unsettled values (0.9 instead of 2.0 for a maximum), the reading holds.
- **Should the main case be allowed the previous runner-up $S_{\text{prev}}$?** It would take the main case from 1.59% to 0.63% (table 6). The earlier rule allowed only $M_t$, $S_t$ and their ages there. Your call. (`formula_main_case.md` does allow it.)
- **Should the special cases be allowed a term for $e = 1$?** One indicator per value would replace the large cancelling cosines of the cases one step after the event (section 4). Your call.

## 7. Without the positive filter

The earlier report (`mode-runner/formula_pareto.md`) used all states. With $S_t > 0$, the shares within each case are higher: main case at $k = 2$ 2.54% against 2.09%, best possible 1.49% against 1.20%. Summed over the seven cases the formulas leave less (at $k = 5$ 0.98% against 1.04%), but the best possible value is higher (0.82% against 0.59%). I have not checked why. The formulas themselves change little: equation 2's cosine phase is 2.835 here and 2.834 there.

## 8. Files

All in `mode-runner/hide/formula_search/`:
- `fs_common.py`, `make_spec.py` (candidate set; `make_spec.py pos` writes `spec_pos.json`), `fs_search.py`, `fs_modal.py` (`--tag _pos` for the positive filter), `show_results.py _pos` (fronts, output `fronts_pos.txt`).
- `best_possible.py pos` → `best_possible_pos.txt`; `best_possible.py pos two` → `best_possible_pos_two.txt` (table 6, first column).
- `cells_pos.py` (table 4), `factor_pos.py` (tables 3 and 5; table 3's rows for r = 0.95–1.00 from `v_juniper/check_draft_numbers.txt`, its last row from `fshape_pos.txt`), `fshape_pos.py` (short forms of $c_M$, $c_S$), `cells_special_pos.py`, `old_runner_up.py` (tables 6 and 8), `reading_c.py` (table 9). Each writes a `.txt` of the same name.
- Juniper's checks and the constant + cosine fits (table 7): `v_juniper/`.
- The version you read on 12-11, before this rewrite: `formula_pareto_2_before_1212.md`.
