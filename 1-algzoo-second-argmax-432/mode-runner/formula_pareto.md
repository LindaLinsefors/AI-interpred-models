# Short formulas for the runner coordinate, case by case

## Summary

1. **With the right split into cases, short formulas describe the runner coordinate almost as well as anything can.** The split is by the ages of the maximum and the runner-up: each is 0 steps old, 1 step old, or older. Over all states:
   - five terms per case leave 1.04% of the variance unexplained;
   - two terms per case leave 4.2%;
   - no function of the same quantities can leave less than 0.59%.
2. **In the main case, where both the maximum and the runner-up are at least two steps old (39% of states), two terms do almost all the work.** They leave 2.09% (equation 2). More terms barely help: five terms leave 1.36%, and no formula of the allowed form can go below 1.30%.
3. **The third term in the main case is a clock cosine with a phase of 2.83 steps.** The search found that phase on its own, without being given it. An earlier report derived 2.84 for the same cosine from the weights (`formula_M_(t-1)_S_t.md`). This is the strongest sign so far that the cosine term reflects the network, not the fit.
4. **What limits the formulas is which functions they may use, not the search.** Independent checks found only two search misses, both under 0.03 percentage points. In contrast, letting the decay rates and frequencies be fitted instead of fixed at the network's eigenvalues beats every formula on the fronts. The fitted rates are far from the eigenvalues: decays 0.70–0.93, frequencies 11–38°.
5. **Unresolved: whether those freely fitted rates mean anything about the network.** They could be real effective rates, or just flexible curve fitting. No check so far separates the two (section 6).

**Checks done.**
- Two independent agents re-implemented the scoring from the definitions alone, without opening my code. Every formula on the fronts reproduces within 1.5% (relative) on fresh states.
- The "best possible" values were re-derived blind by exact conditional resampling. All seven cases agree within two standard errors.
- Three agents tried to beat the fronts in two ways: by searching the same candidate set harder, and by searching beyond it (section 5).

None of this has been checked by a person.

## 1. What is being described

The network's state after step $t$ is $h_t$. Its 13 non-pulse neurons $\bar{\mathrm P}$ evolve, between events, under the resting map $A = W_{hh}[\bar{\mathrm P}, \bar{\mathrm P}]$. The **runner mode** is the eigenmode of $A$ with real eigenvalue $0.9735$. Its coordinate is

$$\zeta_{\text{runner}}(t) = \ell_{\text{runner}} \cdot h_t[\bar{\mathrm P}], \tag{1}$$

where $\ell_{\text{runner}}$ is the left eigenvector. It is normalised as in `mechanistic-report/report_v2.md` and measured in units of $w_4 = 10.157$, the input weight of neuron 4. Earlier reports in this folder showed that $\zeta_{\text{runner}}$ holds mainly the runner-up's value, plus a share of the maximum's (`report.md`, `formula_M_(t-1)_S_t.md`).

**States.** A state is a sequence $x_0, \dots, x_t$ of iid $\mathcal N(0,1)$ inputs, with $t$ uniform on $2..9$.

**Values and ages.**
- $M_t$ and $S_t$ are the largest and second-largest of $x_0..x_t$.
- $M_{t-1}, S_{t-1}$ and $M_{t-2}, S_{t-2}$ are the same for the windows ending one and two steps earlier.
- The **age** of an input is counted back from the current step: $x_{t-a}$ has age $a$. We write $a(M_t)$ for the age of $M_t$, and so on.
- At $t = 2$, $S_{t-2}$ does not exist; it is set to 0 with age 2.

**Cases**, by the pair $(a(M_t), a(S_t))$, each 0, 1 or "$>1$":
- (0,1), (0,>1): $x_t$ is a new maximum.
- (1,0), (>1,0): $x_t$ is a new runner-up.
- (1,>1), (>1,1): something happened one step ago.
- (>1,>1): the main case; neither the maximum nor the runner-up has changed for two steps.

(0,0) and (1,1) cannot occur.

**Allowed quantities.**
- In the main case: only $M_t$, $S_t$ and their two ages.
- In the other cases: $M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}$, $x_t$, $x_{t-1}$ and the ages of the first six. Within a case several of these are equal. In (0,1), for example, $M_{t-1} = S_t$.

**Terms.** A formula is a sum of terms. Each term is a number, times a function of the ages, times $v^+ = \max(v, 0)$ or $v^- = \min(v, 0)$ of one allowed value $v$. No indicator functions $\mathbf 1[\cdot]$ are allowed (your rule for this search).

The functions of the ages are built from the network's own eigenvalues:
- powers $0.9735^u$ (runner), $1.0099^u$ (level), $(-0.9283)^u$ (alt);
- the damped and undamped cosines of the clock ($42.75°$, modulus $0.951$), of the two harmonics ($83.28°$, $0.937$; $124.78°$, $0.837$), and of the short clock ($43.00°$, $0.735$);
- $u$ and $u^2$;
- products of a runner power with one of these.

Here $u$ is an age, or the difference, absolute difference, minimum or maximum of two ages.

A cosine $A\cos(\omega(u - \varphi))$ has a fitted phase $\varphi$ (in steps). It counts as **one term and two fitted numbers**, by your rule that a cosine with a fixed phase gets no discount.

**Scores.**
- The **variance left** by a formula is its mean squared error divided by the variance of $\zeta_{\text{runner}}$ within the case. Coefficients are fitted on 20 million states (seed 1) and scored on two other sets of 20 million (seeds 2 and 5). The two test sets never differ by more than 0.05 percentage points, so only seed 2 is quoted.
- The **best possible** value is $\mathrm E[\mathrm{Var}(\zeta_{\text{runner}} \mid \text{allowed quantities})]$, the same measure for the best function of the allowed quantities, found by exact conditional resampling (as in `report.md`).
- The **front** for a case is, for each number of terms $k$, the best formula with $k$ terms.
  - For $k \le 3$ the search tried every subset of the candidate set, so these are exact.
  - For $k \ge 4$ it was a beam search: the 5000 best partial formulas were kept at each step, then improved by swapping terms.

## 2. How much each case leaves

Variance left within each case by the best formula with $k$ terms, on test seed 2:

| case | share of states | $k = 1$ | 2 | 3 | 4 | 5 | best possible |
|---|---|---|---|---|---|---|---|
| (0,1) | 5.0% | 3.89% | 2.07% | 1.03% | 0.54% | 0.40% | 0.10% |
| (0,>1) | 12.9% | 15.28% | 6.30% | 2.18% | 1.14% | 0.93% | 0.33% |
| (1,0) | 5.0% | 9.36% | 4.47% | 2.17% | 1.10% | 0.51% | 0.10% |
| (1,>1) | 12.9% | 11.51% | 6.90% | 4.29% | 1.69% | 1.07% | 0.30% |
| (>1,0) | 12.8% | 22.38% | 10.34% | 3.28% | 1.68% | 1.46% | 0.35% |
| (>1,1) | 12.9% | 19.74% | 7.19% | 5.19% | 2.26% | 1.43% | 0.31% |
| (>1,>1) | 38.6% | 10.98% | 2.09% | 1.45% | 1.39% | 1.36% | 1.20% |
| **all states** | 100% | **11.6%** | **4.16%** | **2.20%** | **1.27%** | **1.04%** | **0.59%** |

*Table 1. The last row is the variance left over all states, as a share of the total variance of $\zeta_{\text{runner}}$, with each case using its own $k$-term formula.*

The special cases have tiny best possible values (0.10–0.35%) because their allowed quantities pin down almost the whole state. They fix $x_t$, $x_{t-1}$, the top two of $x_0..x_{t-2}$ and their ages; at $t = 2$ that is every input. What is left comes only from $t$ and the inputs below $S_{t-2}$.

All formulas, up to 30 terms per case, are in `pareto_fronts.md`; the first five per case are in `pareto_fronts_5.md`.

## 3. The main case

Two terms leave 2.09%:

$$\zeta_{\text{runner}} \approx 0.9735^{\,|a(M_t) - a(S_t)|}\,\Big(2.27 \cdot 0.9735^{\,a(M_t)}\, M_t^+ \;+\; 7.18 \cdot 0.9735^{\,a(S_t)}\, S_t^+\Big). \tag{2}$$

**My reading (a hunch, not tested).** Each value decays at the runner eigenvalue from its own arrival. Both decay by an extra factor for the gap between the two ages. At the typical ages of this case ($a \approx 4$–$8$), equation 2 gives about $1.8\,M_t^+ + 5.8\,S_t^+$. That is close to the law $1.9\,M + 5.5\,S^+$ of `report_v2.md`. I have no account of why the extra factor uses the gap $|a(M_t) - a(S_t)|$.

The third term adds a clock cosine in the gap. It brings the case from 2.09% to 1.45%:

$$+\;0.88 \cdot 0.9735^{\,a(M_t)} \cos\!\big(42.75^\circ\,(|a(M_t) - a(S_t)| - 2.834)\big)\, S_t^+. \tag{3}$$

The phase 2.834 was fitted freely here. In `formula_M_(t-1)_S_t.md` the same cosine, in $e = |a_S - a_M|$, has phase 2.84. That value came from the weights (the comparators' share of the clock) plus the clock's measured first step of $36°$. The two numbers come from different routes and agree to 0.01 steps.

**Beyond three terms almost nothing is gained.** Five terms leave 1.36%. An independent check found a floor for every formula the rules allow. Any such formula is linear in $M_t^\pm, S_t^\pm$, with coefficients that depend only on the two ages. Fitting those coefficients freely, in each of the 56 age cells (224 numbers), leaves 1.295%. So no formula of this kind can go below 1.30%. The remaining 0.1 points, down to the best possible 1.20%, need functions that are not linear in $M_t$ and $S_t$.

## 4. The special cases

These matter less in total. At $k = 5$, the six special cases together leave 0.53% of the total variance and the main case 0.50%. Two patterns recur in their formulas:
- **A runner-power term on $S_t^+$ carries most of the variance.** It is present in every case's first term.
- **The other large terms are pairs of clock cosines on $S_{t-1}^+$ with large, nearly cancelling amplitudes,** for example 20.85 and 24.50 in (0,1) at $k = 4$. Their phases must be printed to four decimals. An independent check found that rounding them to two decimals made some printed formulas much worse than their fitted versions: 0.249% against 0.142% in (0,1) at $k = 21$. Large cancelling pairs like this are a warning sign that a term is fitting rather than describing (section 6).

## 5. What beats the fronts

Three independent agents tried to beat the fronts. They used fresh states, refitted my formulas on their own data, and compared on the same test set.

| attempt | result |
|---|---|
| Harder search in the same candidate set, $k = 4, 5$ | Two misses. (1,0) at $k = 4$: 1.07% instead of 1.10%. (>1,0) at $k = 5$: 1.451% instead of 1.458%. Same number of fitted numbers. Elsewhere my best formula was found again. |
| Products of eigenvalue powers of two ages, no extra fitted numbers | Small gains in (0,1) at $k = 2$–5 (up to 0.19 points at $k = 2$) and in (1,0) at $k = 1$ and 3. |
| Decay rates or frequencies fitted freely (one or two more numbers per term) | Beats every front entry tested. The largest gains are at small $k$: (1,>1) at $k = 1$ goes from 11.5% to 8.2%, and (>1,0) at $k = 3$ from 3.28% to 1.95%. Fitted decays are 0.70–0.93 (or growth 1.06–1.25), and frequencies 11–38°. |
| Main case, rates and frequencies fitted freely | Small gains: 0.003–0.08 points. With all of them free, still 1.30% at $k = 6$. |
| Terms $u \cdot r^u$ | They appeared repeatedly, disguised as cosines whose frequency went to 0 with a very large amplitude. They are not in my candidate set and should be. |

*Table 2. Attempts to beat the fronts. Full reports: `hide/formula_search/notes/verify_beat-*.md`.*

Counted by fitted numbers instead of terms, the fronts mostly hold. In the main case, only three formulas with a freed rate beat the front at the same number of fitted numbers or fewer. The largest is at $k = 3$: the cosine's decay $0.9735^{a(M_t)}$ freed to $0.916^{a(M_t)}$ gives 1.43% instead of 1.45%.

## 6. Readings still live

Each reading below fits the numbers so far. Each comes with the check that would decide it.

- **The freely fitted rates (decays 0.70–0.93, frequencies 11–38°).**
  - *Reading A:* they are real effective rates. The ReLU switches neurons on and off between events, so the coordinate does not follow a single eigenmode, and averaged over typical gate patterns it decays and turns at other rates.
  - *Reading B:* they are flexible fitting. A free rate and frequency can bend a curve to fit residuals of any origin.
  - *Check that would decide it:* take the rates fitted in one case and test them, unchanged, in another case, or on uniform inputs. Real effective rates should carry over; fitted flexibility should not. Not done.
- **The extra decay factor $0.9735^{|a(M_t) - a(S_t)|}$ in equation 2.**
  - *Reading A:* it stands for the size of the write at the later of the two events (the newer input's arrival), which depends on how old the older input was then.
  - *Reading B:* it is a convenient shape that happens to fit.
  - *Check:* fit free coefficients per gap $|a(M_t) - a(S_t)|$ and compare their shape with $0.9735^{\text{gap}}$ and with the event writes measured in `formula_M_(t-1)_S_t.md` (its "Meaning" part). Not done.
- **The large cancelling cosine pairs in the special cases.**
  - *Reading A:* two modes really do write large opposing amounts into $\zeta_{\text{runner}}$ at an event.
  - *Reading B:* the pair fits a narrow shape, and the cancellation is an artefact.
  - *Check:* compare each pair's amplitudes with the coefficients of the exact update rule (`mechanistic-report/report.md`, section 5). Not done.

## 7. Files

- **Code:** all in `hide/formula_search/`.
  - `fs_common.py`: definitions and the candidate set.
  - `fs_search.py`: exact best subsets up to 3 terms, then beam search with swaps.
  - `fs_modal.py`: Gram matrices of 20 million states per seed, on Modal volume `runner-pareto`.
  - `best_possible.py`, output `best_possible.txt`.
  - `show_results.py`: writes `pareto_fronts.md`. Use `--kmax=5` for the short version.
- **Checks:** `hide/formula_search/notes/verify_*.md`, with the checking agents' scripts in `hide/formula_search/v_*/`.
