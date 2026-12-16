REPORT: trying to beat the lead's Pareto fronts in the main case (>1,>1), k = 1..6

Note: the user request relayed with this run asked for a version of pareto_fronts.md showing only the first 5 formulas of each case. This task (beating the fronts) does not produce that file. I did only the search task assigned here.

SETUP (folder 1-algzoo-second-argmax-432/mode-runner/hide/formula_search/v_beat_main)
- Every formula within the rules is linear in V = (M_t+, M_t−, S_t+, S_t−), with coefficients that depend only on the age cell (a(M_t), a(S_t)). There are 56 cells. So the exact RSS of any formula follows from per-cell sufficient statistics: a 4×4 Gram matrix of V, V'y, y'y, Σy and n for each cell (cells.py).
- Fit set: seed 41, 20M natural states, 7,710,544 main-case states. Test set: seed 42, 6M natural states, 2,314,128 main-case states. All test numbers below come from this test set, with coefficients fitted on the fit set.
- **Floor within the rules.** With free coefficients on the four value parts in every cell (224 numbers), the variance left is 1.2957% (fit) and 1.2951% (test, in-sample). No rule-abiding formula can go below about 1.295%. The 1.201% "best possible" needs functions that are nonlinear in M_t and S_t. So the remaining room is about 0.15 pp at k=3, 0.09 pp at k=4, 0.06 pp at k=5 and 0.035 pp at k=6.
- Reproduction (repro.py): the lead's front formulas, refit on seed 41, leave on seed 42 for k = 1..8:
  - k=1..4: 11.004, 2.085, 1.447, 1.385%
  - k=5..8: 1.354, 1.330, 1.314, 1.312%
  - The lead's seed-2 values are 10.980, 2.088, 1.449, 1.387, 1.355, 1.332, 1.316 and 1.314%, so they reproduce within 0.003 pp.
  - The beats below compare against these refit lead values on my test set.

DIRECTION 1: search failures inside the lead's candidate set
- Not completed. I ran search1.py on my fit Gram: the lead's 962 groups (1509 columns), 600 random restarts with 1-swap moves, then 2-swap refinement (replace any two terms by the best pair) of the 30 best subsets and the lead's top-10 subsets.
- It did not finish k=4 within 14 min and I stopped it for the time budget. There is no result: I neither found nor ruled out search failures for k ≥ 4.

DIRECTION 2: gaps in the candidate set (gen.py, one_param.py, one_param_print.py)
Optimisation uses variable projection on the fit statistics (L-BFGS-B or Nelder-Mead), started from the lead's top-10 subsets for each k. In every run fit and test agree within 0.0005 pp, so there is no overfitting.

(a) Free one constant of the lead's front formula; everything else stays as the lead's. This is the cheapest kind of beat: +1 fitted number.
  - k=1: 10.59·0.9735^max(a(M_t), a(S_t))·0.983^|a(M_t) − a(S_t)|·S_t⁺. Test 10.924% against 11.004%. 2 numbers.
  - k=2: 2.26·0.9735^a(M_t)·0.9735^|d|·M_t⁺ + 7.09·0.9766^a(S_t)·0.9735^|d|·S_t⁺. Here d = a(M_t) − a(S_t). Test 2.0773% against 2.0853%. 3 numbers.
  - k=3: the lead's formula with the cosine term's decay 0.9735^a(M_t) replaced by 0.916^a(M_t): 2.25·0.9735^a(M_t)·0.9735^|d|·M_t⁺ + 1.15·0.916^a(M_t)·cos(42.75°·(|d| − 2.84))·S_t⁺ + 6.74·0.9735^a(S_t)·0.9735^|d|·S_t⁺. Test 1.4275% against 1.4471%. 5 numbers.
  - k=4: the lead's front formula with its first term's 0.9735^max(a(M_t), a(S_t)) replaced by 0.9799^max(a(M_t), a(S_t)), so term 1 becomes 2.36·0.9735^a(M_t)·0.9799^max·M_t⁺. The other terms are unchanged in form and refit. Test 1.3808% against 1.3848%. 7 numbers.
  - k=5: the lead's front formula with the frequency of its last term (the clock cosine of |d|) freed from 42.75° to 46.72°. That term becomes 1.02·0.9735^min(a(M_t), a(S_t))·cos(46.72°·(|d| − 2.82))·S_t⁺. Test 1.3508% against 1.3537%. 9 numbers.
  - k=6: the best single freed constant (the clock frequency 42.75° → 40.8°) gives 1.3290% against 1.3302%. That is 0.0012 pp, below the 0.002 pp threshold, so it does not count. Freeing two constants (the h2 frequency 83.28° → 87.5° and the clock 42.75° → 38.8°) gives 1.3274%, a 0.003 pp beat with 11 numbers.
  - Two freed constants give, on test: k=1 10.914%, k=2 2.0690% (term 1 decay 0.9667, term 2 decay 0.9769), k=3 1.4237%, k=4 1.3778% (term 1 decay 0.9795, clock frequency 45.9°), k=5 1.3482% (decay 0.954, frequency 53.6°).

(b) Free all constants of the lead's top-10 subsets: every decay rate and every frequency, with the same arguments ("relax").

| k | test % | lead's test % | numbers (linear + nonlinear) |
|---|---|---|---|
| 1 | 10.914 | 11.004 | 1 + 2 |
| 2 | 2.0652 | 2.0853 | 2 + 4 |
| 3 | 1.3844 | 1.4471 | 4 + 7 |
| 4 | 1.3658 | 1.3848 | 6 + 8 |
| 5 | 1.3350 | 1.3537 | 8 + 11 |
| 6 | 1.3108 | 1.3302 | 9 + 12 |

(c) Generic terms ("generic"). Each term is c·exp(α·a)·[cos(ω·a − φ)]·v, with a = (a(M_t), a(S_t), |d|) and α, ω free in R³. This covers free decays and free frequencies on any linear combination of the ages: sums, a(S_t) − 2a(M_t), the signed difference, min and max.

| k | test % | numbers (linear + nonlinear) |
|---|---|---|
| 1 | 10.887 | 1 + 3 |
| 2 | 2.0651 | 2 + 6 |
| 3 | 1.3755 | 4 + 12 |
| 4 | 1.3309 | 6 + 18 |
| 5 | 1.3276 | 8 + 24 |
| 6 | 1.3030 | 9 + 27 |

The parameters are in gen.json. They are not readable formulas.

VERDICT
- Per number of terms, the front is beaten at every k = 1..6 once decay rates or frequencies are fitted freely instead of fixed at the network's eigenvalues. Freeing a single constant already beats it at k = 1..5. The gains are 0.003–0.08 pp with one freed constant, and up to 0.06–0.07 pp at k = 3–4 with all constants free.
- Per number of fitted numbers, only three beat the lead's front at the same or a lower count:
  - k=2 with one freed decay: 3 numbers, 2.0773% against 2.085% (−0.008 pp).
  - k=3 with the cosine term's decay freed to 0.916: 5 numbers, 1.4275% against 1.447% (−0.020 pp). This is the largest and most readable gain.
  - k=4 with one freed decay: 7 numbers, 1.3808% against 1.3848% (−0.004 pp).
- Everything else costs more numbers than the lead's front needs for the same accuracy. For example:
  - Relaxed k=3 has 11 numbers and leaves 1.384%; the lead's k=7 has 11 numbers and leaves 1.314%.
  - Generic k=4 has 24 numbers and leaves 1.331%, about the lead's k=6 with 9 numbers.

RULED OUT / NOT TRIED
- Freeing constants does not get below about 1.30% at k=6. The rule-imposed floor is 1.295%.
- Not tried for lack of time:
  - products of two non-decay functions (cos·cos)
  - 1/(1+u), log(1+u)
  - extra polynomial factors
  - search failures for k ≥ 4 (direction 1 stopped unfinished)

FILES (all in 1-algzoo-second-argmax-432/mode-runner/hide/formula_search/v_beat_main)
- cells.py, cells_fit_s41.npz, cells_test_s42.npz: per-cell statistics.
- vcommon.py: Gram, fit and score from cells, and the lead's columns on the cells.
- repro.py: reproduction of the lead's front.
- gen.py, gen.json: relax and generic optimisation.
- one_param.py, one_param_print.py: one or two constants freed.
- search1.py, search1.log: direction 1, stopped unfinished.