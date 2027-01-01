# The runner coordinate in the main case: formulas with the previous runner-up, and how the comparators set them

## Summary

Main case only: the maximum $M_t$ and the runner-up $S_t$ are both at least two steps old, and both positive. The arrival of the newer of $M_t$, $S_t$ is the **event**; $a_{\text{new}}$ is the number of steps since it, $e$ is how old the older of the two was at the event, the **kind** of event says which of the two is newer, $S_{\text{prev}}$ is the runner-up just before the event, $S_{\text{prev}}^+ = \max(S_{\text{prev}}, 0)$, and the **old maximum** $M_{\text{old}}$ is the maximum just before the event. Section 1 defines them in full, together with the modes of the network (level, clock, tape) used below.

$$\zeta_{\text{runner}} \approx 0.9735^{\,a_{\text{new}}}\Big(2.1\,M_t + 6.9\,\big[\,p\,S_t + (1 - p)\,S_{\text{prev}}^+\,\big]\Big), \qquad p = p(e, \text{kind}). \tag{1}$$

The coordinate holds 2.1 times the maximum plus 6.9 times a mixture of the current and the previous runner-up. The share $p$ of the current runner-up depends on $e$ and the kind of event:

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $p$ after a new runner-up | 0.98 | 0.96 | 0.93 | 0.81 | 0.52 | 0.31 | 0.20 |
| $p$ after an overtaking | 0.96 | 0.97 | 0.96 | 0.77 | 0.39 | 0.04 | −0.07 |

1. **Equation 1 leaves 0.87% of the variance with 16 numbers.** No function of $M_t$, $S_t$ and their ages can leave less than 1.48%; with $S_{\text{prev}}^+$ allowed, no function can leave less than 0.51%.
2. **Why $e$ belongs: the comparator neurons set the coefficients at the event.** Comparator $n$ ($n = 1, 6, 7, 8$) is on while the new input $x$ is below its threshold $\theta_n$, which is set by the state before the event; when off it adds $\kappa_n (x - \theta_n)$ to the coordinate, $\kappa_n$ being a fixed number from the weights ($+1.41$, $-0.20$, $-5.38$, $+4.10$). To a good approximation each threshold sits at a fraction $\rho_n(e)$ of the way from $S_{\text{prev}}^+$ to the old maximum, and the fraction follows a law (equation 5):

$$\theta_n \approx \rho_n(e)\,M_{\text{old}} + \big(1 - \rho_n(e)\big)\,S_{\text{prev}}^+, \qquad \rho_n(e) \approx L_n + A_n\,0.951^{\,e - 2}\cos\!\big(42.75^\circ(e - e_n)\big) \quad (e \ge 3).$$

   - $L_n$ is measured, mostly the level mode's share. $A_n$ and $e_n$ follow from the weights alone: they are the clock's share, which starts as what neuron 4 writes at the old maximum and turns with the clock as the old maximum ages. At $e = 2$ this is off by up to 0.17; at $e = 1$ (39% of the main case) the pulse neurons set the thresholds instead.
   - At $e = 1$–3, $\theta_7$ sits at the old maximum and $\theta_8$ near $S_{\text{prev}}^+$ ($\rho_8 = 0.31$ at $e = 2$, 0.05 at $e = 3$), and the comparators add about $4$–$5\,(S_t - S_{\text{prev}}^+)$; at $e = 5$ this fails and at $e = 6$–7 it reverses. After an overtaking ($e \ge 2$) they add about $c(e)\,(S_t - S_{\text{prev}}^+)$ (at $e = 5$–7 the two coefficients are only roughly equal and opposite, and some comparator stays on in 22–28% of states) with $c(e) \approx 0.61 + 4.45 \cdot 0.951^{\,e-2}\cos\!\big(42.75^\circ(e - 2.68)\big)$, within 0.85 of the measured value (equation 7).
   - Two steps after the event neuron 5 adds a second update, larger than the first at $e \ge 5$; after an overtaking it is what puts the maximum's coefficient of about 2 into the coordinate (section 4.5).
3. **The network does not compare new inputs with $S_{\text{prev}}$.** The comparison value, the smallest value of the next input at which the network names that input as the new runner-up, is about $1.0\,S_t$ with no $S_{\text{prev}}$ term, even where the coordinate holds mostly $S_{\text{prev}}$ (fitted for $t \le 8$, $e \le 6$). In the common on/off patterns (89–99% of states) the four tape modes cancel the runner mode's share of $S_{\text{prev}}$, except after an overtaking at $e = 6$, where 0.10 is left (table 5b). After an overtaking this is the comparators switching off at the event (section 5; Juniper's split, not checked by anyone else); after a new runner-up, $S_{\text{prev}}$ moves the next input's score and the runner-up's score together, so their difference barely sees it (Lyra's split, table 5c). The median comparison value lies 0–5% of the band from $S_{\text{prev}}^+$ to $S_t$ below $S_t$ (6–17% after an overtaking at $e = 1$, 5, 6); in 12–36% of states it lies more than 10% below, and in 54–62% after an overtaking at $e = 5$–6 (section 5).
4. **What linear formulas miss is mostly one constant per age cell and the comparators' kinks.** Free coefficients for $M_t$, $S_t$, $S_{\text{prev}}^+$ in each pair of ages leave 0.64%; adding a constant and the four kinks $(x - \theta_n)^+$ in each cell leaves 0.53%, against 0.51% best possible (section 4.6). The constant is the direct input term $0.101\,x$ of the negative inputs after the event, which the network does not clip out of the runner coordinate. Under your rules no searched formula can have a constant term; whether to allow one is your decision (section 8).

**Checks done.**
- Every "best possible" value passed its built-in checks: fixed quantities unchanged in all resampled states; resampled and natural states agree in mean $t$ and mean $\zeta_{\text{runner}}$.
- The searched formulas are fitted on 20 million states and scored on two other sets of 20 million, which agree to 0.01 points; other fits use 8 million fit and 8 million test states, or 3–4 million where said. On the evening of 12-12, 21 of my local scripts behind the tables were rerun (not the Modal searches, Juniper's scripts or the scripts added later), and every output came out unchanged.
- Reviews. A one-off Fable 5.2 instance and Juniper recomputed numbers with their own scripts; a fresh agent organised by Juniper compared every table with the saved outputs and redid the arithmetic. They found five claims wrong or overstated in earlier drafts and many smaller slips, all corrected here. Analyses they contributed are credited where they appear (sections 4.1, 4.2, 4.5, 5, 6 and 8). I reran the reviewer's scripts and Juniper's `thresholds_at_event`, `neuron5_channel`, `neuron5_feedback`, `comparison_value`, `comparison_value_by_mode` and `generic_terms_check`, but not `kink7_neuron4`, `comparison_value_sprev_by_neuron` or `sprev_through_event`.
- Juniper reproduced with separate scripts: equations 5 and 7 and table 3b; the constant and quadratic columns of table 4b; table 5b (as exact derivatives); the neuron-4 explanation of kink 7 (section 6); the "after the event" numbers of section 5.
- Lyra (Codex, gpt-6.3-astra) rewrote this report independently on 12-16 (`formula_main_case_lyra.md`, its checks in `hide/lyra_review.md`): rebuilt the runner coordinate from the weights, refitted free per cell with plain $S_{\text{prev}}$, reran the examples, and compared ranges with the outputs. It found two errors (the plain-$S_{\text{prev}}$ label of section 7 and the −0.40 of section 4.6) and two ranges stated too narrowly (sections 4.5 and 5); I checked each against the outputs and corrected them here, and added Lyra's split of table 5c.
- Checked by no one but me: table 4; table 6b and equation 9's fits; the kink split by $(\text{kind}, e)$ and the per-$e$ best possible of section 4.6; the age of $S_{\text{prev}}$ test; the true-threshold fit and the threshold comparison of neurons 4 and 7 in section 6; in section 5 the "before the event" numbers and the "another old input" result; in section 4.6 where the constant comes from (12-15) and the $1/\Phi(S_t)$ test (12-16). Juniper's split of section 5 by route (comparators switching off) is checked by no one but Juniper.
- No person has checked any of this.

## 1. Quantities

- **The network.** $h_t = \mathrm{ReLU}(W_{ih}\,x_t + W_{hh}\,h_{t-1})$, 16 neurons. Neurons 4, 5 and 9 are the pulse neurons; the other 13, written $N$, follow a fixed linear map between events. Among them, neurons 1, 6, 7 and 8 are the **comparators**.
- **The runner coordinate**: $\zeta_{\text{runner}}(t) = \ell \cdot h_t[N]$, where $\ell$ is the left eigenvector, with eigenvalue 0.9735, of the map $W_{hh}[N, N]$, scaled so that $\ell \cdot W_{hh}[N, 4] = 1$, and then divided by $w_4 = 10.157$ (neuron 4's input weight). On a step where no neuron switches on or off and the pulse neurons are silent, $\zeta_{\text{runner}}(t) = 0.9735\,\zeta_{\text{runner}}(t-1) + 0.10\,x_t$ exactly; equation 3 gives every step.
- **Modes.** The map $W_{hh}[N, N]$ is the **resting map**: how $h_t[N]$ changes between events, when no neuron switches on or off. Each of its eigenvectors is a **mode**, with a coordinate defined like the runner coordinate and scaled the same way (one unit of neuron 4 writes 1 into each). They are listed in table 0: the runner mode, the **level** mode, the **clock**, the four **tape** modes, which together hold where the runner-up is, and two fast modes that die out within a step or two. A complex pair of eigenvalues $|\lambda|\,e^{\pm i\omega}$ turns its coordinate by $\omega$ and shrinks it by $|\lambda|$ per step.
- **States**: sequences $x_0, \dots, x_t$ of independent $\mathcal N(0,1)$ inputs, $t$ uniform on $2..9$. **Ages** count back from step $t$: $x_{t-a}$ has age $a$.
- $M_t$, $S_t$: the largest and second-largest of $x_0..x_t$; $a(M_t)$, $a(S_t)$ their ages.
- **The main case**: $a(M_t) \ge 2$, $a(S_t) \ge 2$, and $S_t > 0$ (so $M_t > 0$ too). 36% of all states, 42% of the states with $S_t > 0$.
- Of $M_t$ and $S_t$, the one that arrived later is the **newer input**; its arrival is the **event**, at the **event step** $t_e$. The other is the **older input**.

$$a_{\text{new}} = \min\big(a(M_t), a(S_t)\big) = t - t_e, \qquad e = |a(M_t) - a(S_t)|.$$

  So $e$ is how many steps old the older input was at the event.
- **Kind of event**: **new runner-up** if $S_t$ is the newer input ($a(S_t) < a(M_t)$); **overtaking** if $M_t$ is the newer input, so the previous maximum became $S_t$. Each is half of the main case.
- $S_{\text{prev}}$: **the previous runner-up**, the runner-up just before the event (0 if there was none). $S_{\text{prev}}^+ = \max(S_{\text{prev}}, 0)$.

Share of main-case states by $e$: 39% at $e = 1$, 26% at 2, 16% at 3, 10% at 4, 5.4% at 5, 2.5% at 6, 0.8% at 7.

The modes, with the eigenvalue each multiplies its coordinate by per step:

| mode | shrink per step | turn per step | what it holds |
|---|---|---|---|
| level | 1.0099 | – | the maximum |
| runner | 0.9735 | – | this report |
| clock | 0.951 | 42.75° | the age of the maximum |
| short clock (tape) | 0.735 | 43.00° | |
| second harmonic, h2 (tape) | 0.937 | 83.28° | |
| third harmonic, h3 (tape) | 0.837 | 124.78° | |
| alternating (tape) | −0.928 (the sign flips each step) | – | |
| trans (fast) | 0.231 | – | |
| echo (fast) | 0.001 | – | the newest input |

*Table 0. Modes of the resting map. The four tape modes together hold where the runner-up is.*

## 2. How much can be explained

Results are given as the **variance left**: mean squared error divided by the variance of $\zeta_{\text{runner}}$ within the set of states. Two benchmarks:

- **Best possible**: $\mathrm E[\mathrm{Var}(\zeta_{\text{runner}} \mid \text{allowed quantities})]$, the variance left by the best function of the allowed quantities, found by exact conditional resampling (fix them, redraw everything else from its distribution given them, measure how much $\zeta_{\text{runner}}$ still varies).
- **Free per cell**: the best that any formula linear in the values can do. A **cell** is one pair of ages, for example $a(M_t) = 3$, $a(S_t) = 5$. In each cell, separately,

$$\zeta_{\text{runner}} \approx (\text{number})\,M_t + (\text{number})\,S_t\;\big(+\,(\text{number})\,S_{\text{prev}}^+\big),$$

  with its own numbers (56 cells, so 112 or 168 numbers). Every formula of our kind (a sum of terms, each a number times a function of the ages times a value) collapses inside one cell to such a linear form, so none can do better.

Table 1 compares the formulas of this report with these two bounds.

| formula or bound | numbers | variance left |
|---|---|---|
| best possible, given $M_t$, $S_t$, ages | – | 1.48% |
| free per cell, $M_t$, $S_t$ | 112 | 1.60% |
| best possible, given also $S_{\text{prev}}^+$ | – | 0.51% |
| best possible, given also $S_{\text{prev}}^+$ and its age | – | 0.39% |
| free per cell, $M_t$, $S_t$, $S_{\text{prev}}^+$ | 168 | 0.64% |
| equation 2 of section 3 (three free coefficients per $(e, \text{kind})$) | 42 | 0.66% |
| equation 1 (share form, $p$ free per $(e, \text{kind})$) | 16 | 0.87% |

*Table 1. All main-case states. Best possible by kind of event, without $S_{\text{prev}}$: 1.29% after a new runner-up, 1.68% after an overtaking; with $S_{\text{prev}}^+$: 0.45% and 0.58%. The 1.48% is a new estimate of the 1.49% in `formula_pareto_2.md`; they agree within their standard errors.*

## 3. What the coefficients look like

The general form behind equation 1 has three coefficients, each a free number for every $(e, \text{kind})$:

$$\zeta_{\text{runner}} \approx 0.9735^{\,a_{\text{new}}}\Big(c_M(e, \text{kind})\,M_t + c_S(e, \text{kind})\,S_t + c_{\text{prev}}(e, \text{kind})\,S_{\text{prev}}^+\Big). \tag{2}$$

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| new runner-up: $c_S$ | 6.35 | 6.98 | 7.10 | 6.13 | 4.04 | 1.98 | 1.45 |
| $c_{\text{prev}}$ | 0.51 | 0.47 | 0.58 | 1.09 | 2.83 | 4.13 | 4.40 |
| $c_M$ | 2.35 | 1.85 | 1.63 | 1.80 | 1.90 | 2.37 | 2.39 |
| overtaking: $c_S$ | 6.49 | 6.57 | 6.53 | 5.38 | 3.05 | 1.00 | 0.60 |
| $c_{\text{prev}}$ | 0.37 | 0.46 | 0.47 | 1.40 | 3.25 | 4.96 | 5.53 |
| $c_M$ | 2.19 | 2.16 | 2.14 | 2.09 | 2.08 | 2.05 | 1.87 |

*Table 2. Coefficients of equation 2. Every input is at most 9 steps old, so $e = 6$ occurs only with $a_{\text{new}} = 2$ or 3, and $e = 7$ only with $a_{\text{new}} = 2$.*

- **$c_S + c_{\text{prev}}$ stays between 5.8 and 7.7**, which is why the share form, equation 1, with one total of 6.9 for the two runner-ups and one share $p$ per $(e, \text{kind})$, loses only 0.2 points. Equation 1 is fitted on its own, so its $p$ is not exactly $c_S / 6.9$ from table 2 (after an overtaking at $e = 6$: 0.04 against 0.14).
- **Level plus cosine.** For $e = 2..7$, each row of $c_S$ and $c_{\text{prev}}$ is fitted by a level $L$ plus a clock cosine with amplitude $A$ and phase $\varphi$ (in steps), $L \pm A\cos(42.75^\circ(e - \varphi))$, to within 0.21, with $\varphi = 2.6$–2.7 and opposite signs for $c_S$ and $c_{\text{prev}}$. At $e = 1$ it is off by 1.1–1.7. As a formula over all states: level plus cosine on $S_t$ and on $S_{\text{prev}}^+$ with a constant $c_M$ leaves 1.27% (7 numbers); with one extra number for $e = 1$ on each, 0.90% (9 numbers). `formula_pareto_2.md` (section 4, table 7) found the same pattern at the event step; table 2 shows it two or more steps later.
- **What changes after the event.** Dividing each cell's free coefficients by $0.9735^{a_{\text{new}}}$ shows drifts of up to 21% over three steps: after an overtaking at $e = 5$, $c_S$ goes 2.88, 3.13, 3.49 and $c_{\text{prev}}$ 3.44, 3.16, 2.75 at $a_{\text{new}} = 2, 3, 4$; at $e = 2$–3 $c_{\text{prev}}$ instead rises slowly (0.37 to 0.65).

## 4. How the comparators set the update

### 4.1 An exact split of the event step

Because $\ell$ is a left eigenvector of $W_{hh}[N, N]$, and $\mathrm{ReLU}(z) = z - \min(z, 0)$, the coordinate at the event step splits exactly:

$$\zeta_{\text{runner}}(t_e) = 0.9735\,\zeta_{\text{runner}}(t_e - 1) + (\text{pulse neurons' input}) + 0.10\,x_{t_e} + \sum_{\text{comparators}} (\text{comparator piece}) + \sum_{\text{other } n \text{ off}} (-\ell_n \tilde h_n), \tag{3}$$

where $\tilde h_n$ is neuron $n$'s input before the ReLU. Comparator $n$ has a negative input weight $w_n$, so $\tilde h_n = |w_n|\,(\theta_n - x_{t_e})$ with the **threshold** $\theta_n = W_{hh}[n, :]\,h_{t_e - 1} / |w_n|$: it is on if the new input is below its threshold. When it is off it contributes

$$\kappa_n\,(x_{t_e} - \theta_n), \qquad \kappa_n = \ell_n |w_n|: \quad \kappa_1 = +1.41,\; \kappa_6 = -0.20,\; \kappa_7 = -5.38,\; \kappa_8 = +4.10 \;(\text{sum } -0.08). \tag{4}$$

The **update** at the event is $\zeta_{\text{runner}}(t_e) - 0.9735\,\zeta_{\text{runner}}(t_e - 1)$: everything in equation 3 but the carried part. The carried part is the same for every $e \ge 3$ (about 2 on the previous maximum and 5–6 on $S_{\text{prev}}$); at $e = 1$ and 2 its coefficient on the previous maximum is 0 and 0.9, because the previous maximum arrived only one or two steps before the event and its own coefficient takes two steps to be written (section 4.5). The other non-pulse neurons contribute at most 0.17, except ±0.75 at $e = 2$. The pulse neurons contribute mainly at $e = 1$–2. So the dependence on $e$ comes through the comparators.

### 4.2 Where the thresholds sit

At the event step each threshold is, to a good approximation ($R^2$ 0.95–1.00 for every $e$ and comparator), a fixed fraction $\rho_n(e)$ of the way from $S_{\text{prev}}^+$ (fraction 0) to the old maximum (fraction 1): $\theta_n \approx \rho_n(e)\,M_{\text{old}} + (1 - \rho_n(e))\,S_{\text{prev}}^+$. Here $M_{\text{old}}$ is the maximum before the event ($S_t$ after an overtaking, $M_t$ after a new runner-up).

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $\rho_1$ | 0.84 | −0.01 | 0.30 | 0.84 | 1.26 | 1.36 | 1.11 |
| $\rho_6$ | −0.04 | 0.69 | 1.05 | 1.17 | 1.07 | 0.83 | 0.58 |
| $\rho_7$ | 1.02 | 1.01 | 1.00 | 0.87 | 0.71 | 0.61 | 0.61 |
| $\rho_8$ | −0.03 | 0.31 | 0.05 | 0.06 | 0.43 | 0.95 | 1.34 |

*Table 3. Threshold positions at the event step, after an overtaking (after a new runner-up they agree within 0.03: they depend only on the state before the event). Computed independently by Juniper and by me.*

Up to $e = 3$, $\theta_7$ sits at the old maximum and $\theta_8$ near $S_{\text{prev}}^+$ ($\rho_8 = 0.31$ at $e = 2$, 0.05 at $e = 3$). From $e = 4$ on the thresholds move with the clock: $\theta_7$ drops towards the middle and $\theta_8$ rises to the old maximum and beyond.

That the thresholds are weighted means of the maximum and the runner-up, with weights set by the maximum's age, was already found on 11-23 by the "writes" investigation of the tape work (`mechanistic-report/hide/notes/t1_C_writes.md`, claim 5). It noted that the weights "look like a level plus a rotating term, the clock" and left a closed form untested. Equation 5 below is that closed form.

**A law for the positions.** The threshold is exactly linear in the state before the event, $\theta_n = W_{hh}[n, :]\,h_{t_e - 1} / |w_n|$, so it splits exactly into one piece per mode (and per pulse neuron). Regressing each piece on $(M_{\text{old}}, S_{\text{prev}}^+)$ for each $e$ (`threshold_law.py`, 0.9M states, both kinds pooled) gives each mode's share of $\rho_n(e)$:
- the level mode: nearly constant, 0.64–0.79 depending on $n$ at $e = 2$ and 0.59–0.76 from $e = 3$ on;
- the runner mode: about 0.07;
- the clock: all the dependence on $e$;
- the other modes and the pulse neurons: only at $e \le 2$ (at $e = 1$ the old maximum arrived one step before the event, and the pulse neurons carry it).

The clock's share follows from the weights alone. At the old maximum's own step, neuron 4 fires $w_4\,(M_{\text{old}} - \theta_4)$. One step later that is in the clock: with the modes scaled as in section 1, one unit of neuron 4 writes exactly 1 into every mode coordinate. An exact split of the clock coordinate one step after the old maximum arrived (`clock_footprint.py`, states with $e = 2$) confirms it: its coefficient on $M_{\text{old}}$ is 10.11, of which the pulse neurons' input gives 10.22 (the split does not separate the three; neuron 4 is the one that fires at a new maximum's own step) and every other piece at most 0.24 ($w_4 = 10.157$). From there the clock turns by 42.75° and shrinks by 0.951 per step, as the resting map alone would do, and comparator $n$ reads it through its row $W_{hh}[n, :]$. (Not exactly: by $e = 7$ the measured clock share is about 10% larger than this, an effective shrink near 0.97 per step, as in the clock law of `mechanistic-report/report_v2.md`, section 5, whose amplitude falls from 1.01 to 0.80 over ages 1–9.)

$$\rho_n(e) \approx L_n + A_n\, 0.951^{\,e - 2} \cos\!\big(42.75^\circ\,(e - e_n)\big), \qquad e \ge 2, \tag{5}$$

| $n$ | 1 | 6 | 7 | 8 |
|---|---|---|---|---|
| $L_n$ (everything but the clock; mostly the level mode) | 0.69 | 0.79 | 0.82 | 0.73 |
| $A_n$ (from the weights) | 0.72 | 0.40 | 0.23 | 0.73 |
| $e_n$, where the cosine peaks (from the weights) | 5.6 | 3.9 | 2.1 | 7.5 |
| largest error against measured $\rho_n$, $e = 3..7$ | 0.13 | 0.05 | 0.03 | 0.10 |

*Table 3b. Equation 5. $A_n$ and $e_n$ come from $w_4$, the clock eigenvalue and the comparator's row $W_{hh}[n, :]$, with no fitted number; the clock's share they predict is within 0.09 of its measured share at every $e = 2..7$. $L_n$ is measured: the mean over $e = 3..7$ of everything but the clock (level 0.59–0.76 plus runner 0.06–0.10). At $e = 2$ the formula is off by up to 0.17 ($n = 6$), because the tape modes and pulse neurons still contribute there.*

So the thresholds move because the clock turns: $\theta_7$ peaks near $e = 2$ and $\theta_8$ near $e = 7.5$, which is why they sit at the old maximum and at $S_{\text{prev}}$ for small $e$ and swap for large $e$. That the clock's share follows the resting map to within about 10% between one step after the old maximum and the event means that what switches on and off in between moves it only a little.

### 4.3 After an overtaking

The new maximum is above all four thresholds, so all comparators are off (in 98% of states at $e = 1$–2, falling to 72% at $e = 6$–7), and then by equation 4 the comparator piece is

$$\sum_n \kappa_n\,(x_{t_e} - \theta_n) = -0.08\,x_{t_e} - \sum_n \kappa_n \theta_n \approx c(e)\,(S_t - S_{\text{prev}}^+), \qquad c(e) = 5.38\rho_7 - 4.10\rho_8 - 1.41\rho_1 + 0.20\rho_6. \tag{6}$$

- The new maximum's own value drops out (its weight is $-0.08$). This is why the size of a new maximum does not enter the coordinate at its own step, a finding of the very first runner-mode report (`mode-runner/report.md`).
- $c(e) = 4.4, 4.3, 5.0, 3.5, 0.5, -2.3, -3.6$ for $e = 1..7$ (over all overtakings, from the measured $\rho_n$; at $e = 5$–7, 22–28% of states have some comparator on, which this ignores): the update adds about 5 times (new runner-up − previous runner-up) while $\theta_7$ and $\theta_8$ sit at the old maximum and at $S_{\text{prev}}$, nothing at $e = 5$, and the reverse at $e = 6$–7. At large $e$ the two coefficients are only roughly equal and opposite: fitted separately, those on $S_t$ and $S_{\text{prev}}^+$ are $(+0.50, -0.80)$, $(-2.35, +1.68)$, $(-3.63, +2.94)$ at $e = 5, 6, 7$. $c(e)$ is an update, not a total: table 2 holds the coefficients two or more steps later, which are the carried part plus the update at the event, then reduced and added to by neuron 5 (section 4.5).
- Putting equation 5 into equation 6 gives $c(e)$ in closed form:

$$c(e) \approx 0.61 + 4.45 \cdot 0.951^{\,e - 2}\cos\!\big(42.75^\circ\,(e - 2.68)\big), \qquad e \ge 2, \tag{7}$$

  that is 4.5, 4.7, 2.8, 0.0, −2.2, −2.8 for $e = 2..7$: within 0.65 of the values computed from the measured $\rho_n$ of both kinds pooled, and within 0.85 of the overtaking-only values in the line above (worst at $e = 7$, then $e = 4$). Its amplitude and phase come from the weights (section 4.2; with the measured footprint instead, the amplitude is 4.43); only the constant 0.61 is measured. The constant is small because the comparator weights $\kappa_n$ sum to almost 0, so the level mode's share nearly cancels; for $e \ge 2$ the update is essentially the clock. At $e = 1$ it is not: there the pulse neurons set the thresholds, and $c(1) = 4.4$ comes from them.
- The phase. The cosine peaks at $e = 2.68$ steps. The clock's first step after a new maximum is in fact 36°, not 42.75° (`mechanistic-report/report_v2.md`, section 5); with that first step the peak moves to $2.68 + (42.75 - 36)/42.75 = 2.84$, the phase that `formula_M_(t-1)_S_t.md` derived from the weights and the measured first step. So equation 7 and that derivation are the same statement, and the phases that the formula fits of section 3 found (2.61–2.71 steps, `v_juniper/table2_checks.txt`) are close to 2.68.

### 4.4 After a new runner-up

The new runner-up $x$ lands between $S_{\text{prev}}$ and the maximum, so some thresholds are above it (those comparators stay on and write nothing) and some below.

- At $e = 2$–3, $\theta_8$ and $\theta_1$ are near $S_{\text{prev}}^+$ ($\rho \le 0.31$) and $\theta_7$ at the maximum, so the update is about $4.1\,(x - \theta_8) + 1.4\,(x - \theta_1) \approx 5.5\,(x - S_{\text{prev}}^+)$: the same update as after an overtaking. (At $e = 3$ the pattern "6 and 7 on" covers 74% of states; at $e = 2$ the states are split between three patterns.)
- At $e = 5$, $\theta_7$ and $\theta_8$ both lie inside the band, so the update depends on where $x$ falls, which makes the coordinate non-linear in the values here (one reason free per cell stays above best possible).
- At $e = 6$–7, $\theta_8$ is at the maximum and $\theta_7$ in the middle: the update is $-5.4\,(x - \theta_7)$ for a large new runner-up, negative.

### 4.5 A second update, two steps later, through neuron 5

Neuron 5 is on one step after the event in 99.996% of main-case states. There its activity is a fixed linear readout of the state at the event step plus $w_5\,x_{t_e+1}$, and one step later it writes into the runner coordinate. So the coordinate two steps after the event splits exactly into what the resting map carries ($0.9735^2 = 0.948$ times its value at the event), neuron 5's readout of each mode at the event, and the rest (the inputs after the event, neurons switching on or off, neurons 4 and 9) (`neuron5_route_state.py`). After a new runner-up the coefficient of $S_t$ splits as:

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| at the event step | 4.06 | 4.44 | 5.21 | 3.97 | 1.31 | −1.61 | −1.67 |
| carried two steps by the resting map | 3.85 | 4.21 | 4.94 | 3.76 | 1.24 | −1.53 | −1.58 |
| neuron 5, total | 1.32 | 1.80 | 1.32 | 1.38 | 2.18 | 3.12 | 3.15 |
| of which from the runner coordinate | −1.64 | −1.79 | −2.10 | −1.60 | −0.53 | +0.65 | +0.67 |
| of which from the two fast modes | +2.61 | +2.91 | +2.97 | +2.94 | +2.65 | +2.32 | +2.22 |
| everything else in the two steps | 0.67 | 0.53 | 0.42 | 0.61 | 0.33 | 0.19 | −0.19 |
| two steps after the event | 5.84 | 6.54 | 6.68 | 5.75 | 3.74 | 1.79 | 1.38 |

*Table 4. After a new runner-up, coefficients on $S_t$ of each part, fitted on $(M_t, S_t, S_{\text{prev}}^+)$ in states two steps after the event ($a_{\text{new}} = 2$; 0.56M states, one seed). Rows 2, 3 and 6 add up to row 7. Row 7 divided by $0.9735^2$ is table 2's $c_S$ within 0.1 (table 2 pools all $a_{\text{new}}$).*

- **Neuron 5 takes back 0.403 of the runner coordinate itself** (from the weights, Juniper; measured −0.4031). So what the coordinate held at the event is carried at $0.948 - 0.403 = 0.545$ over two steps, not 0.948. This takes 0.6–2.5 off $S_{\text{prev}}^+$'s coefficient (neuron 5's total on $S_{\text{prev}}^+$ is −0.6 to −2.5).
- **It adds what the two fast modes held at the event step:** +2.2 to +3.0 on $S_t$ after a new runner-up (table 4), +2.0 to +3.1 after an overtaking. Because of this its update is larger than the comparators' at $e \ge 5$.
- **It writes the maximum's coefficient.** After a new runner-up it reads the level mode (+0.82 to +0.89 on $M_t$). After an overtaking, where the maximum's coefficient at the event step is about 0 (section 4.3), it reads neuron 4's pulse from the event step: +2.04 on $M_t$ and −1.4 to −2.0 on $S_t$ (the level mode, which then still holds the old maximum $S_t$, adds +0.8 on $S_t$). Everything else in the two steps adds only −0.01 to +0.10 to $M_t$. That is the 2.1 of equation 1.
- **Through the comparators that stayed on** at the event step, the readout contains $-1.33\,(\theta_7 - x)$ and $-1.78\,(\theta_8 - x)$, that is $+1.33$ and $+1.78$ on $x$ (Juniper). So a comparator that is off writes at once, and one that is on writes, in part, two steps later. Section 6 tests this: it holds for comparator 8 but not for comparator 7.

### 4.6 How much of the non-linearity the comparators explain

Free per cell (linear in $M_t$, $S_t$, $S_{\text{prev}}^+$ in each cell) leaves 0.64%, the best possible 0.51%. The comparators write $\kappa_n (x - \theta_n)$ only when the new input $x$ is above $\theta_n$, a kink in the values. To test whether that kink is the missing part, I added to the free fit, in each cell, the four terms $(x - \theta_n^{\text{fit}})^+$, with $\theta_n^{\text{fit}}$ the regression of the true threshold on $M_{\text{old}}$ and $S_{\text{prev}}^+$ for each $e$ (fitted on a separate sample) (`kink_cells.py`; 8M states fit, 8M test):

| | free per cell | + the four kinks | + a constant | + constant and kinks | + constant and six quadratics | + constant, six quadratics and kinks | best possible |
|---|---|---|---|---|---|---|---|
| all main-case states | 0.637% | 0.583% | 0.585% | 0.529% | 0.541% | 0.520% | 0.513% |
| after a new runner-up | 0.590% | 0.508% | 0.546% | 0.460% | 0.482% | 0.452% | 0.446% |
| after an overtaking | 0.685% | 0.660% | 0.624% | 0.598% | 0.601% | 0.588% | 0.580% |

*Table 4b. Variance left on the test set; every added term has its own number in each cell. The constant is explained at the end of this section; the six quadratics are $M_t^2$, $S_t^2$, $(S_{\text{prev}}^+)^2$ and their three products.*

- **After a new runner-up the kinks close 57% of the gap,** as section 4.4 predicted: there the new input lands among the thresholds.
- **After an overtaking they close only 24%.** There the new maximum is above all thresholds in most states, so the kink is mostly linear; the rest of the gap comes from somewhere else.
- **Where by $e$.** Split by $e$ (best possible per $e$ from `best_possible_sv_bye.txt`), the overtaking gap sits mostly at small $e$: 32% of it at $e = 1$ and 59% at $e = 1$–3, where the kinks close almost nothing (1–5%); at $e = 4$–7 they close 45–64%. After a new runner-up the kinks close 38% of the gap at $e = 1$, 31% at $e = 4$ and 59–85% at the other $e$. So at small $e$ after an overtaking, where all four comparators are off and the update at the event is exactly linear in the state before it, the missing part is not a kink at the event step.
- **Two guesses tested, both ruled out** (`free_cells_age.py`; best possible per $e$ with the age of $S_{\text{prev}}$ in `best_possible_sv_age_bye.txt`). Juniper guessed the old maximum's own update was still in progress ($e = 1$ only); I guessed the state before the event depends on when $S_{\text{prev}}$ arrived. But the gap is about the same size at $e = 1$, 2 and 3 after an overtaking (0.09, 0.07, 0.06 points), and allowing the age of $S_{\text{prev}}$ lowers free per cell and best possible by the same amount, so the gap stays (overtaking 0.105 → 0.110 points, new runner-up 0.144 → 0.147; at $e = 1$–3 after an overtaking 0.09, 0.07, 0.07). What the age of $S_{\text{prev}}$ adds is linear in the values.
- **Most of the rest is one constant per cell** (Juniper's finding, `v_juniper/generic_terms_check.py`, which I reran). Free per cell has no constant: every term is a number times a value. But the best possible is the average of $\zeta_{\text{runner}}$ over the inputs the formula cannot see (those after the event, and the older ones below the runner-up), and those inputs have a fixed scale, the $\mathcal N(0,1)$ distribution. So the average need not be proportional to the allowed values, even though the network itself is. One number per cell closes 42% of the gap on its own (0.637% → 0.585%), and with the kinks 87% (0.529%). The fitted constants, in the cells with $a_{\text{new}} = 2$, are small and negative, −0.12 to −0.30, against typical coordinates of 6–8.
- **The constant is the negative inputs after the event, through the input term of equation 3** (`constant_sources.py`, 12-15; recomputed by Juniper with separate code and other seeds, `v_juniper/constant_sources_check.py`, 12-31). Each input $x$ adds $0.101\,x$ to the coordinate directly, which then shrinks by 0.9735 per step, and this term acts on negative inputs as on positive ones. The inputs after the event are all below $S_t$, and the negative part of an $\mathcal N(0,1)$ input below $S_t > 0$ averages
$$\mathrm E\big[\min(x, 0) \mid x < S_t\big] = -\frac{\varphi(0)}{\Phi(S_t)},$$
with $\varphi$ and $\Phi$ the normal density and distribution function: $-0.40$ for large $S_t$, down to $-0.80$ as $S_t \to 0$. (An earlier version of this report said "−0.40 whatever the allowed values are"; Lyra corrected it.) So they add a negative amount that is not proportional to $M_t$, $S_t$, $S_{\text{prev}}$. Strictly, the term per cell is then a number times $1/\Phi(S_t)$ rather than a constant, but on the fit it makes no difference: 0.584% against 0.585% with a constant, 0.582% with both (`runner_phi_constant.py`). The test: rerun the network with some unseen inputs changed, keeping $M_t$, $S_t$, $S_{\text{prev}}$ and the ages, and see whether the constant still helps the free per-cell fit (it gains 0.052 points on the original coordinate).
  - Setting the positive parts of the inputs after the event, or of the older inputs below $S_{\text{prev}}$, or of both, to 0: the constant gains 0.050–0.054 points, unchanged.
  - Setting the inputs after the event to 0, negative ones too: the gain falls to 0.001 points. Doing the same for the older inputs below $S_{\text{prev}}$ (where $S_{\text{prev}} > 0$): 0.047, unchanged.
  - The negative parts of the inputs after the event change the coordinate by −0.160 on average; the input term $0.101\,x$ carried by 0.9735 per step predicts −0.165, and per state it explains the change with slope 0.99 and $R^2 = 0.96$.

  So the network is not quite blind to negative inputs: their direct term stays in the runner coordinate, and that is the constant.
- **The kinks are specific, not just curvature.** Six quadratic terms per cell, on top of the constant, would capture any smooth curvature in the values; the kinks still close 75% of what is left after them (83% after a new runner-up, 62% after an overtaking; table 4b, the two columns with quadratics). All together come within 0.007 points of the best possible.
- **What I had first.** I first read the rest as later inputs that make neuron 5 fire (`free_cells_contender.py`), then as a smooth function of $S_t$ shaped like the input distribution, the normal density $f_{\mathcal N}(S_t)$ and $S_t$ times the normal distribution function, $S_t\,F_{\mathcal N}(S_t)$ (`free_cells_generic2.py`). Neither is shown. With Juniper's age-dependent threshold of neuron 5 the first closes almost nothing (`free_cells_contender_k.py`), and the second pair does the same as a constant plus $S_t^2$, to three digits. Terms in $S_{\text{prev}}^+$ do as well as terms in $S_t$, so this also does not tell which unseen inputs matter.
- **Consequence for all the searched formulas** (here, `formula_pareto.md` and `formula_pareto_2.md`). Every term is a number times a function of the ages times a value, so no formula can have a constant term. Adding "a number times a function of the ages", with no value, to the candidates would let the fronts use it.
- With the true thresholds instead of $\theta_n^{\text{fit}}$ the fit leaves 0.483%, 0.439% and 0.529%, below best possible, because the true thresholds also depend on things the allowed values don't fix.

## 5. Does the network compare new inputs with $S_{\text{prev}}$?

Your hypothesis: where the coordinate holds mostly $S_{\text{prev}}$, the network might know where the runner-up is but compare new inputs with $S_{\text{prev}}$'s value. Then a new input between $S_{\text{prev}}$ and $S_t$ would be taken for a new runner-up.

**The comparison value** (Juniper, `v_juniper/comparison_value.py`): for each main-case state at $t \le 8$, the smallest next input $x^*$ at which the network's answer names the new input (found by bisection in 94% of states). Fitted per kind and $e = 1..6$ as a linear function of $M_t$, $S_t$ and $S_{\text{prev}}^+$, its coefficients are −0.05 to +0.01 on $M_t$, 0.94 to 1.08 on $S_t$ and −0.05 to +0.05 on $S_{\text{prev}}^+$ in all twelve combinations of kind and $e$; in the same combinations the coordinate has 0.5 to 4.9 on $S_{\text{prev}}^+$. So **the network compares with $S_t$, not $S_{\text{prev}}$.** As a position in the band from $S_{\text{prev}}^+$ (0) to $S_t$ (1), the median $x^*$ is 0.95–1.00, except after an overtaking at $e = 1$ (0.94), $e = 5$ (0.90) and $e = 6$ (0.83). The medians hide a spread: in 12–36% of states $x^*$ lies more than 10% of the band below $S_t$, and in 54–62% after an overtaking at $e = 5$–6.

**Errors for a new input inside the band** (`answers_between.py`): add one input $x = S_{\text{prev}}^+ + u\,(S_t - S_{\text{prev}}^+)$ and check whether the answer still names $S_t$. Share of right answers:

| | $u$ 0–0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–0.9 | 0.9–1 |
|---|---|---|---|---|---|
| new runner-up, $e = 1$ | 0.95 | 0.94 | 0.91 | 0.83 | 0.58 |
| new runner-up, $e = 2$–3 | 0.93 | 0.92 | 0.88 | 0.80 | 0.58 |
| new runner-up, $e = 4$ | 0.94 | 0.92 | 0.89 | 0.82 | 0.62 |
| new runner-up, $e = 5$–6 | 0.92 | 0.90 | 0.87 | 0.80 | 0.58 |
| overtaking, $e = 1$ | 0.91 | 0.90 | 0.86 | 0.74 | 0.40 |
| overtaking, $e = 2$–3 | 0.94 | 0.93 | 0.90 | 0.83 | 0.62 |
| overtaking, $e = 4$ | 0.95 | 0.95 | 0.92 | 0.90 | 0.76 |
| overtaking, $e = 5$–6 | 0.94 | 0.93 | 0.87 | 0.69 | 0.22 |

*Table 5. Inputs near $S_{\text{prev}}$ cause no extra errors at any $e$: the shares right there are about those for an input just below $S_{\text{prev}}$ (0.92–0.96, in `answers_between.txt`). Inputs just below $S_t$ are often taken for a new runner-up everywhere (the wrong answer then names the new input), most of all after an overtaking at $e = 5$–6 and at $e = 1$ (the latter is 20% of main-case states).*

**What happens if the coordinate is changed** (Juniper, `v_juniper/repair_runner.py` and `repair_runner_u50.py`, a rough test: the change switches some neuron off in 44–83% of states, `repair_runner.txt`). Taking $S_t$'s share out of the coordinate makes the network take almost any input above the middle of the band for a new runner-up, so the coordinate is part of the comparison. Putting in what it would hold had $S_{\text{prev}}$ been fully replaced makes the network worse after a new runner-up at $e = 4$–6 and after an overtaking at $e = 4$ (0.904 → 0.839) and $e = 5$–6 (0.832 → 0.819), and helps only after an overtaking at $e = 1$ (accuracy +0.02).

**Which modes cancel the coordinate's $S_{\text{prev}}$ share.** Within one on/off pattern of the neurons at $x^*$, the comparison value is exactly a linear readout of the state, so it splits into one contribution per mode (Juniper's construction, `v_juniper/comparison_value_by_mode.py`). Regressing each contribution on $(M_t, S_t, S_{\text{prev}}^+)$ inside every group of states with the same kind, $e$, $a_{\text{new}}$ and on/off pattern (groups of at least 400 states, covering 89–99% of the states) and averaging over groups (`comparison_value_patterns.py`), the coefficients on $S_{\text{prev}}^+$ are:

| $e$ | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| new runner-up: runner mode's part | +0.08 | +0.07 | +0.09 | +0.15 | +0.37 | +0.65 |
| the four tape modes' part | −0.09 | −0.09 | −0.09 | −0.20 | −0.40 | −0.69 |
| the comparison value $x^*$ | −0.01 | −0.03 | −0.00 | −0.05 | −0.01 | +0.00 |
| overtaking: runner mode's part | +0.08 | +0.06 | +0.05 | +0.11 | +0.25 | +0.55 |
| the four tape modes' part | −0.05 | −0.08 | −0.08 | −0.14 | −0.20 | −0.40 |
| the comparison value $x^*$ | +0.04 | −0.00 | −0.01 | −0.01 | +0.05 | +0.10 |

*Table 5b. Mean over on/off patterns, weighted by their number of states. The other parts (level, clock, fast modes, pulse neurons) are within ±0.02, except after an overtaking at $e = 6$ (clock −0.18, level +0.07, fast modes +0.07).*

- **The tape modes cancel the runner mode's share of $S_{\text{prev}}$ in every pattern and at every $e$,** so the comparison value has no $S_{\text{prev}}$ in it (within ±0.05) although the runner part's share grows from 0.07 to 0.65. The spread of the tape's coefficient over patterns is 0.03–0.18. This generalises the two patterns Juniper first looked at; the prediction I wrote in the script before running it held.
- **After an overtaking at $e = 6$ the cancellation is short by 0.10,** which matches the lowered comparison value there (section 5 above).
- **The runner part never carries all of $S_t$:** 0.74–0.93 after a new runner-up at $e \le 4$ and 0.23–0.50 at $e = 5$–6; the tape adds the rest of $S_t$, and after an overtaking at $e \ge 4$ the clock carries a large share ($+0.43$ to $+0.65$ on $S_t$, with the opposite sign on $M_t$). The level mode removes the runner part's $M_t$ share (−0.12 to −0.43), except after an overtaking at $e = 4$ and 5, where it adds +0.11 and +0.13.

**Why the comparison value has no $S_{\text{prev}}$.** Four checks, each of the derivative $\partial x^* / \partial S_{\text{prev}}$ in each state (finite differences of the forward pass; exact while no neuron switches):
- *It reproduces table 5b* (Juniper, `v_juniper/comparison_value_sprev_by_neuron.py`): runner part +0.04 to +0.53, tape part −0.05 to −0.50, $x^*$ within ±0.09. It is not an effect of the mode basis: split by single neurons the parts are just as large and cancel just as well. The state holds $S_{\text{prev}}$ strongly; what is small is the comparison's reading of it.
- *It is not specific to $S_{\text{prev}}$* (`comparison_value_bystander.py`; not checked by anyone): for the third-largest input before the event the same pattern appears at about a third of the size (runner part +0.01 to +0.16, tape part −0.03 to −0.18, $x^*$ within ±0.04).
- *Through the event* (`comparison_value_through_event.py`, 90% of states usable; the "after" numbers reproduced by Juniper with `v_juniper/sprev_through_event.py`). Just before the event the comparison reads $S_{\text{prev}}$ with a total of 0.92–1.06, as it should, since $S_{\text{prev}}$ is then the runner-up. Carry that reading through the event to step $t$:
  - after an overtaking, had every non-pulse neuron stayed on at the event (the pulse neurons as they really were), +0.48 to +1.29 of $S_{\text{prev}}$ would still reach the comparison value; the four comparators, by switching off, hold back −0.53 to −1.20, equal and opposite to within 0.1 at every $e$, $e = 1$ included (Juniper's split by route; checked by no one else). Their thresholds read $S_{\text{prev}}$ mostly through the clock, so cut by mode it looks as if the clock part cancels the runner and tape parts. The same switching-off that puts the old maximum on top at an overtaking (`mechanistic-report/report_v2.md`) thus also removes $S_{\text{prev}}$ from the value the next input is compared with;
  - after a new runner-up at $e \ge 2$, every mode part of $S_{\text{prev}}$'s footprint contributes less than 0.1 in size, and even the part carried without any cancelling is only about −0.1. The next item says why.
- *Through the two scores* (`sprev_two_scores.py`; reproduced within 0.02 by Lyra's separate script `hide/lyra_comparison.py`). At $x^*$ the new input's score equals the runner-up's, so the derivative splits exactly into a part through each score. $S_{\text{prev}}$ lowers both by nearly the same amount: the parts are +0.04 to +0.59 and −0.08 to −0.66, growing with $e$ like the runner coordinate's share of $S_{\text{prev}}$, and their sum is within ±0.09, after both kinds of event. The comparison, a difference of the two scores, does not see it. (The other entries' scores were not checked.)
- *Both splits at once* (Lyra, 12-16, `hide/lyra_comparison.py`, two seeds of a million sequences; I reran it, byte-identical output). Lyra split the carried part of the "through the event" check (every non-pulse neuron passing the change at the event) by score, in units of the change of the two scores' difference per unit of the next input:

| $e$ | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| new runner-up: through the next input's score | +0.34 | +0.43 | +0.42 | +0.41 | +0.56 |
| through the runner-up's score | −0.47 | −0.56 | −0.58 | −0.58 | −0.69 |
| share of $\lvert\cdot\rvert + \lvert\cdot\rvert$ that cancels within states | 81% | 84% | 82% | 78% | 85% |
| overtaking: share that cancels within states | 2% | 21% | 30% | 1% | 34% |

*Table 5c. Carried part of $\partial x^* / \partial S_{\text{prev}}$ split by score (Lyra's table 7a). Measuring each score from the mean of all ten changes these shares by under 0.02, so they are not a common shift of all scores.*

  So after a new runner-up the carried part is small because $S_{\text{prev}}$ moves the next input's score and the runner-up's score together, not because the next input's score lacks $S_{\text{prev}}$. After an overtaking the two scores do not move together, and it is the comparators switching off that cancels (the item above).

So "the coordinate holds $S_{\text{prev}}$" describes one coordinate of a code spread over many; the network reads $S_t$ from the state as a whole.

## 6. The best short formulas

A **term** is a number, times a function of the ages built from the network's eigenvalues, times $v^+$ for a value $v$ ($M_t$, $S_t$, or $S_{\text{prev}}$); a cosine with a fitted phase counts as one term and two fitted numbers. No indicator terms (your rule). For each number of terms $k$ the search finds the best formula: every subset of the candidate functions for $k \le 3$; beyond that a **beam search**, which keeps the 2000 best formulas of each size and tries adding every candidate to each.

Table 6 compares one formula for both kinds of event with separate formulas for each, at equal total terms.

| total terms | one formula | split by kind | one formula, with $S_{\text{prev}}$ | split by kind, with $S_{\text{prev}}$ |
|---|---|---|---|---|
| 2 | 2.54% | 11.91% | 2.54% | 11.91% |
| 4 | 1.68% | 2.43% | 1.04% | 2.43% |
| 6 | 1.62% | 1.69% | 0.75% | 1.59% |
| 8 | 1.61% | 1.61% | 0.70% | 0.85% |
| 10 | 1.61% | 1.60% | 0.67% | 0.72% |
| 12 | 1.60% | 1.60% | 0.65% | 0.68% |
| best possible | 1.48% | 1.48% | 0.51% | 0.51% |

*Table 6. Variance left over all main-case states, on a test set, at equal total numbers of terms. The split columns use half the terms for each kind of event (so the first row is one term per kind).*

With $S_{\text{prev}}$, four terms (five fitted numbers) leave 1.04%:

$$\begin{aligned} \zeta_{\text{runner}} \approx\; & 2.35 \cdot 0.9735^{\,a_{\text{new}} + 2e}\; M_t \\ +\; & 6.18 \cdot 0.9735^{\,a_{\text{new}} + 2e}\; S_t \\ +\; & 1.42 \cdot 0.9735^{\,a(M_t)} \cos\!\big(42.75^\circ (e - 2.49)\big)\, S_t \\ +\; & 0.0907 \cdot 0.9735^{\,a(S_t)}\, e^2\, S_{\text{prev}}^+. \end{aligned} \tag{8}$$

The first three terms are similar to equation 2 of `formula_pareto_2.md`. The fourth gives $S_{\text{prev}}$ a coefficient rising with $e$; the search uses $e^2$ as the cheapest rising curve. In equation 8 and in all the short formulas, the particular functions ($e^2$, an age times 0.735 to the power of that age, powers of 1.0099, pairs of cosines) are the search's choice of curve for the shapes in table 2, not separate findings. All fronts up to twelve terms are in `hide/formula_search/fronts_main.txt`.

**A formula built from the mechanism** (Juniper's suggestion; `mech_formula.py`, fit on 4M states, scored on 4M others). Instead of searching, write down what section 4 found, with $x$ the newer input and $\theta_n^{\text{law}} = \rho_n(e)\,M_{\text{old}} + (1 - \rho_n(e))\,S_{\text{prev}}^+$ the thresholds of equation 5:

$$\begin{aligned} \zeta_{\text{runner}} \approx 0.9735^{\,a_{\text{new}}}\Big[\; & \alpha_M\,M_{\text{old}} + \alpha_P\,S_{\text{prev}}^+ && \text{(carried from before the event)} \\ +\; & \textstyle\sum_n \beta_n\,(x - \theta_n^{\text{law}})^+ && \text{(one kink per comparator)} \\ +\; & \gamma\,x + \text{const} \;\Big] && \text{(the newer input through neurons 4 and 5; a constant)} \end{aligned} \tag{9}$$

Each comparator acts twice: when it is off at the event it writes $\kappa_n (x - \theta_n)$ at once, and when comparator 7 or 8 stays on, neuron 5 writes $-1.33\,(\theta_7 - x)$ or $-1.78\,(\theta_8 - x)$ two steps later. Since $(\theta - x)^+ = (x - \theta)^+ - (x - \theta)$, both are one kink per comparator plus terms linear in $M_{\text{old}}$, $S_{\text{prev}}^+$ and $x$, so only one coefficient per kink can be fitted (Juniper's point; my first version fitted both and got unstable numbers). From the weights, $\beta_n$ should be $+1.41$, $-0.20$, $-5.38 - 1.40 = -6.78$, $+4.10 - 1.88 = +2.22$ for $n = 1, 6, 7, 8$ (neuron 5 writes two steps after the event, so in units of $0.9735^{a_{\text{new}}}$ its $1.33$ and $1.78$ become $1.33 / 0.9735^2 = 1.40$ and $1.78 / 0.9735^2 = 1.88$).

| version | fitted numbers | variance left |
|---|---|---|
| best possible, given $M_t$, $S_t$, ages, $S_{\text{prev}}^+$ | – | 0.51% |
| equation 9, separate numbers for each kind of event | 16 | 0.77% |
| equation 9, one set for both kinds | 8 | 0.91% |
| equation 9 without the constant, one set | 7 | 0.95% |
| for comparison: share form, equation 1 | 16 | 0.87% |
| for comparison: best searched formula with four terms, equation 8 | 5 | 1.04% |

*Table 6b. Main case. $\rho_n(e)$ comes from equation 5 for $e \ge 2$ and from the measured positions at $e = 1$. Not counted above: the four measured constants $L_n$ of equation 5 and the four measured positions at $e = 1$.*

- **It does not beat the searched formulas at equal numbers.** The searched fronts with $S_{\text{prev}}$ (`fronts_main.txt`) leave 0.82% with 7 numbers, 0.75% with 9 and 0.67% with 16, against 0.91% with 8 and 0.77% with 16 here, and equation 9 uses eight measured numbers that are not counted. What it has is fewer arbitrary choices: every term is one of the network's writes.
- **The kink coefficients only partly match the weights.** With one set for both kinds: $\beta_n = +1.51, +0.10, -5.46, +3.06$, against $+1.41, -0.20, -6.78, +2.22$ from the weights; after a new runner-up alone $+2.01, +0.44, -4.16, +2.93$. $\beta_6$ has the wrong sign (it is small either way). $\beta_7$ is $\kappa_7 = -5.38$ alone, with no sign of neuron 5's $-1.40$, and $\beta_8$ lies between $\kappa_8 = +4.10$ and the prediction. Juniper's check (`mech_formula_true.py`) separates two explanations for $\beta_7$. If errors in the law's $\theta_7$ shrink the coefficient, fitting with the true thresholds should move it to about −6.8; if something else in the two steps cancels neuron 5's part, it should stay near −5.4. With the true thresholds $\beta_7 = -5.59$ pooled and $-5.48$ after a new runner-up ($-4.33$ at $e \ge 4$ after a new runner-up, where kink 7 is active), so the second; $\beta_8$ moves to $+2.43$ and $+2.36$, close to the predicted $+2.22$. What cancels neuron 5's part for comparator 7 is neuron 4 (`comparator7_routes.py`: slopes of each exact part of the coordinate two steps after a new runner-up at $e \ge 4$, in states where comparator 7 is off against states where it is on, with the other comparators fixed). The carried part and neuron 5's readout of neuron 7 differ exactly as the weights predict ($-5.10$ and $-1.33$). But a new runner-up above $\theta_7$ is, at these $e$, also above neuron 4's threshold, which has sagged below the old maximum: neuron 4 fires (a false new-maximum firing) in 70–99% of the states with comparator 7 off and in 0.2–20% of those with it on. Its pulse adds $+1.4$ to $+2.0$ to the slope through neuron 5 and $+0.5$ to $+1.9$ through the rest of the two steps, so the slope jumps by only $-2.9$ to $-4.5$ where the weights alone predict $-6.43$. Because $\theta_4$ and $\theta_7$ lie close together there (median difference 0.003 to 0.046 times the old maximum at $e = 4$–7), the fit gives both effects to kink 7. Juniper reproduced this from the other side with a separate script (`v_juniper/kink7_neuron4.py`): with neuron 4 silent, the slope jumps by −6.22 to −6.40 when comparator 7 switches off, as the weights predict, and neuron 4 firing adds +2.0 to +2.7. Juniper then suggested that the two thresholds track each other at every $e$, and they do (`threshold4_vs_7.py`): as fractions of the way from $S_{\text{prev}}^+$ to the old maximum, $\theta_4$ sits at 0.99, 0.98, 0.96, 0.88, 0.77, 0.69, 0.69 and $\theta_7$ at 1.02, 1.01, 1.01, 0.87, 0.72, 0.62, 0.63 for $e = 1..7$, within 0.05 of the old maximum of each other in every state at $e \le 4$ and in 64–90% at $e = 5$–7. So "kink 7" is mostly one event: the new input passes the sagging threshold of the maximum, comparator 7 switches off and neuron 4 fires together. This is why a large new runner-up at $e \ge 4$ is partly handled like a new maximum. After an overtaking alone the coefficients are not identified ($\alpha_M = +17.4$ and $\gamma = -16.7$ trade off, and the kinks take $+4.20, +1.05, +7.35, +6.39$): the new maximum is above all thresholds in most states, so the kinks are linear there.
- **The constant** is $-0.22$ to $-0.25$ (against typical coordinates of 6–8); see section 4.6 for why a constant belongs.
- **It still misses at large $e$:** the variance left within one $(e, \text{kind})$ is 0.5–0.9% for $e \le 4$ and 1.5–5.5% for $e = 5$–7.
- It uses the measured threshold positions at $e = 1$, which your no-indicator rule would not allow in a searched formula.

## 7. Your questions

- **Does splitting by kind of event give simpler formulas?** It depends on the count. At equal total terms, one formula for both kinds leaves less (table 6), with or without $S_{\text{prev}}$, up to twelve terms. At equal terms per formula the split wins (four terms each with $S_{\text{prev}}$: 0.85% against 1.04%). Within one kind, $e$ is just $a(M_t) - a(S_t)$ or its negative. The best formulas for each kind, in the two ages:
  - After a new runner-up ($a(S_t) < a(M_t)$), three terms, 1.57%:

$$\zeta_{\text{runner}} \approx 2.46 \cdot 0.9735^{\,2a(M_t)}\,M_t + 6.60 \cdot 0.9735^{\,a(M_t)}\,1.0099^{\,a(S_t)}\,S_t + 0.54\cos\!\big(42.75^\circ(a(M_t) - a(S_t) - 2.83)\big)\,S_t. \tag{10}$$

  - After an overtaking ($a(M_t) < a(S_t)$), three terms, 1.82%:

$$\zeta_{\text{runner}} \approx 2.46 \cdot 0.9735^{\,a(M_t) + a(S_t)}\,M_t + 5.96 \cdot (0.9735 \cdot 1.0099)^{a(M_t)}\,S_t + 0.33 \cdot 0.735^{\,a(M_t) - a(S_t)}\cos\!\big(43.00^\circ(a(M_t) - a(S_t) + 1.86)\big)\,S_t. \tag{11}$$

    Here $a(M_t) - a(S_t) < 0$, so $0.735^{\,a(M_t) - a(S_t)}$ grows with the gap ($0.735^{-7} = 8.6$).
  - With $S_{\text{prev}}$, four terms each: 0.90% after a new runner-up and 0.80% after an overtaking (`fronts_main.txt`).
  - In equations 10 and 11 the two large terms use single ages and $a(M_t) - a(S_t)$ appears in the cosine; the evidence that the difference is needed is table 7, not these formulas.
  - **Formulas without the age difference.** A search allowed only functions of one age at a time, or products $f(a(M_t))\,g(a(S_t))$ of such functions (no argument combining the two ages), does worse at the same number of terms: three terms leave 1.81% instead of 1.57% after a new runner-up and 2.41% instead of 1.82% after an overtaking; with $S_{\text{prev}}$, four terms leave 1.25% instead of 0.90% and 1.91% instead of 0.80%. Its best formulas rebuild the relative phase from products such as $\cos(42.75^\circ a(M_t))\,\sin(42.75^\circ a(S_t))$, which costs terms (`fronts_main.txt`, variants ending in `_1age`).
  - **Your restricted exponents.** As I implemented your rule, each exponent or argument is a combination of $a(M_t)$ and $a(S_t)$ with coefficients −1, 0 or +1, and where a term multiplies a power of 0.9735 by another function, the two powers of 0.9735 together also keep each coefficient to −1, 0 or +1. An age can still appear in two exponents with different bases: equation 12's first term has $0.9735^{\,a(M_t)}\,1.0099^{-a(M_t)}$. If your rule meant to forbid that too, I'll rerun it. Variance left at $k$ terms, compared with the unrestricted search, the single-age search above, and a version with no minus sign anywhere (only $a(M_t)$, $a(S_t)$, $a(M_t) + a(S_t)$):

| | $k$ | unrestricted | $-1, 0, +1$ | no minus | single ages |
|---|---|---|---|---|---|
| new runner-up | 3 | 1.57% | 1.56% | 1.86% | 1.81% |
| | 4 | 1.42% | 1.43% | 1.70% | 1.65% |
| overtaking | 3 | 1.82% | 1.81% | 2.69% | 2.41% |
| | 4 | 1.80% | 1.80% | 2.07% | 1.97% |
| new runner-up, with $S_{\text{prev}}$ | 4 | 0.90% | 0.83% | 1.34% | 1.25% |
| | 6 | 0.63% | 0.62% | 1.09% | 1.02% |
| overtaking, with $S_{\text{prev}}$ | 4 | 0.80% | 0.80% | 2.11% | 1.91% |
| | 6 | 0.72% | 0.71% | 1.37% | 1.15% |

*Table 7. The $-1, 0, +1$ rule costs nothing. With $S_{\text{prev}}$ after a new runner-up it even finds a better four-term formula (0.83% against 0.90%); that is possible because its candidate set has functions the "unrestricted" one lacks: the sum $a(M_t) + a(S_t)$ and negated ages as arguments. Without minus signs the formulas are as poor as the single-age ones: the difference $a(M_t) - a(S_t)$ is what they need. Formulas in `fronts_main.txt` (variants ending in `_lin1`, `_lin1p`).*

  With the $-1, 0, +1$ rule and $S_{\text{prev}}$, four terms after a new runner-up (0.83%):

$$\begin{aligned} \zeta_{\text{runner}} \approx\; & 2.28 \cdot 0.9735^{\,a(M_t)}\,1.0099^{-a(M_t)}\,M_t + 6.47 \cdot 0.9735^{\,a(M_t) - a(S_t)}\,1.0099^{-(a(M_t) + a(S_t))}\,S_t \\ +\; & 0.31 \cdot 0.9735^{\,a(S_t)}\,0.735^{\,a(S_t) - a(M_t)}\cos\!\big(43.00^\circ(a(S_t) - a(M_t) + 1.97)\big)\,S_t + 0.164\,\big(a(M_t) - a(S_t)\big)\,0.8373^{\,a(S_t) - a(M_t)}\,S_{\text{prev}}^+. \end{aligned} \tag{12}$$
- **An indicator for $e = 1$?** Allowed as a side test, the search never puts one in its ten best formulas, with or without $S_{\text{prev}}$, up to twelve terms. In a formula built only from a level and a clock cosine it matters: 1.27% to 0.90% (section 3).
- **$S_{\text{prev}}^+$ or plain $S_{\text{prev}}$?** $S_{\text{prev}}^+$ is clearly better. Free per cell leaves:

| | $S_{\text{prev}}^+$ | plain $S_{\text{prev}}$ (one term) | $S_{\text{prev}}^+$ and its negative part $\min(S_{\text{prev}}, 0)$ (two terms) |
|---|---|---|---|
| all main-case states | 0.637% | 0.714% | 0.630% |
| after a new runner-up | 0.590% | 0.663% | 0.584% |
| after an overtaking | 0.685% | 0.765% | 0.676% |

  An earlier version of this report called the last column "plain $S_{\text{prev}}$" and drew the opposite conclusion; Lyra found the wrong label (`runner_check_raw_sprev.py` has all three on the same samples). The negative part adds only 0.007 points; the search first uses it as a separate term at eight or more terms.
- **The age of $S_{\text{prev}}$?** It lowers the best possible from 0.51% to 0.39%. In short formulas it enters only from seven terms (0.70% instead of 0.71%; twelve terms 0.60% instead of 0.65%). Its candidate terms did not include products with decay factors.
- **Is the coordinate holding $S_{\text{prev}}$ an error?** The network's answer is right in 91–98% of main-case states for $e = 1..6$, and 85–93% at $e = 7$ (0.8% of main-case states; after a new runner-up it then names $S_{\text{prev}}$ in 8%). Section 5 shows that it does not compare with $S_{\text{prev}}$.

## 8. Open questions

- **Which weights make the two scores move together after a new runner-up** (section 5, table 5c). Even before the comparators switch at the event, $S_{\text{prev}}$ moves the next input's score and the runner-up's score by nearly equal amounts after a new runner-up (78–85% cancels), but not after an overtaking (1–34%). The guess that the comparison reads only the new input's own score is ruled out by table 5c; what makes the two kinds of event differ is open.
- **The constants $L_n$ from the weights.** Equation 5's cosine is derived from the weights; its constants $L_n$ (mostly the level mode's share, which nearly cancels in $c(e)$ because the $\kappa_n$ sum to almost 0) are measured. Juniper has since computed the level mode's share of each threshold from the weights (`network-overview/report.md`, table 12): with it and the clock's share, the positions are off by up to 0.25 at $e = 5$–7, more than with the measured $L_n$, but the output score (logit) that the comparators add still peaks at the old maximum's position at every $e = 3..9$ (at $e = 2$ an entry of age 9, which exists only at the last step, is larger). What the remaining 0.25 is (the runner mode's share, about 0.07, is one part) is open.
- **Should the searches allow a constant term?** (section 4.6). Your rules so far had every term proportional to a value. A term "number times a function of the ages", with no value, would let the fronts in all three reports use the part found in section 4.6. One thing to weigh: that part is the average direct term of the negative inputs after the event, so its size depends on the input distribution (for $\mathcal N(0,1)$ inputs below $S_t$ the negative part averages $-\varphi(0)/\Phi(S_t)$, between −0.40 and −0.80), unlike the rest of the formulas. Your call.

## 9. Files

All in `hide/formula_search/`: `fs_main.py`, `make_spec_main.py`, `fs_modal_main.py` (searches on Modal), `show_main.py` (writes `fronts_main.txt`), `best_possible_sv.py` (`best_possible_sv.txt`, per-$e$ values in `best_possible_sv_bye.txt`; with argument `age`, `best_possible_sv_age.txt` and `best_possible_sv_age_bye.txt`), `best_possible_split.py`, `free_cells_main.py`, `runner_check_raw_sprev.py` (plain $S_{\text{prev}}$, section 7), `runner_phi_constant.py` (section 4.6), `formula_sprev*.py` (tables 1–2, equation 1, the level-plus-cosine fits), `comparator_thresholds.py` (table 3), `threshold_law.py` (table 3b, equations 5 and 7), `clock_footprint.py` (the clock's share of equation 5 from the weights), `kink_cells.py` (table 4b, and by e), `constant_sources.py` (where the constant comes from), `mech_formula.py` (table 6b), `mech_formula_true.py` (the true-threshold fit of section 6), `comparator7_routes.py` (what cancels neuron 5's part of kink 7), `threshold4_vs_7.py` (neuron 4 and comparator 7 thresholds), `neuron5_route_state.py` (table 4), `free_cells_age.py`, `free_cells_contender.py`, `free_cells_contender_k.py`, `free_cells_generic2.py` (section 4.6), `v_juniper/generic_terms_check.py` (the constant), `answers_by_gap.py`, `answers_between.py` (table 5), `comparison_value_patterns.py` (table 5b), `comparison_value_bystander.py`, `comparison_value_through_event.py`, `sprev_two_scores.py` (section 5), `comparators_at_event.py`; `v_fable_review/rev_write.py` (section 4.1); `v_juniper/` (`thresholds_at_event.py`, `neuron5_channel.py`, `comparison_value.py`, `comparison_value_by_mode.py`, `repair_runner.py`, `repair_runner_u50.py`, `table2_checks.py`); `mode_split_event.py` and `gates_at_event.py` (a first split by mode, superseded). Each writes a `.txt` of the same name. Lyra's scripts are one folder up, in `hide/`: `lyra_comparison.py` (table 5c), `lyra_main_case_check.py`, and the list of checks `lyra_review.md`.
