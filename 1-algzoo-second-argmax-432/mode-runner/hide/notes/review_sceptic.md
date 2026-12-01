SCEPTIC REVIEW of 1-algzoo-second-argmax-432/mode-runner/report.md

No headline number is wrong. Six interpretive sentences say more than the evidence supports, and one is contradicted by a direct test.

My scripts and outputs are in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\rev_sceptic\ :
- sc_lib.py: my own network, ℓ_runner and sampler; it imports none of the lead's code.
- sc_ages.py / sc_ages.txt: 150,000 groups of 16.
- sc_checks.py / sc_checks.txt: 4,000,000 natural states, 200,000 groups of 16.
- sc_scale.py / sc_scale.txt.

Notation: y = ζ_runner/w_4. M', S' = M_(t−1), S_(t−1). aM, aS = ages of M' and S' counted back from step t (1..t). V(q) = E[Var(y | q)]. "Points" = V as a percentage of Var(y) = 16.48.

FINDINGS, most serious first

1. Section 6, first bullet: "So what matters is how the two arrivals lie relative to each other, not each on its own." Not supported.
   - What is wrong: more-than-additive only shows that the two ages interact. aM on its own removes 3.4 of the 5.8 points, so "not each on its own" is false for M'.
   - Evidence (sc_ages.txt), points removed from V(four values, t), each ± 0.03:

     | also fixed | points removed |
     |---|---|
     | aM | 3.41 |
     | aS | 1.22 |
     | aM and aS | 5.82 |
     | aM − aS only | 3.86 |
     | order only (which of the two is older) | 0.73 |
     | only "is aM = 1" | 1.55 |

   - By case, V:

     | case | four values, t | + aM | + aS | + aM − aS only | + both |
     |---|---|---|---|---|---|
     | below | 1.320 | 0.931 | 1.077 | 0.634 | 0.385 |
     | new runner-up | 0.934 | 0.214 | 0.797 | 0.481 | 0.102 |
     | new maximum | 1.269 | 0.242 | 1.155 | 0.635 | 0.104 |

     The interaction is all in the case below, where the difference removes 73% of what both ages remove. In the other two cases aM alone removes 87–88%.
   - Confound with t (lens c): none. With both ages fixed and t free, 1.80% is left, against 1.73% with t fixed. So the ages matter, not the step.
   - Replacement: "The two arrival steps together remove more than the sum of what each removes alone (5.8 points against 3.4 + 1.3), so they interact. The interaction is in the case below: there the age of M_{t−1} alone lowers V from 1.32 to 0.93, the difference of the two ages alone to 0.63, and both ages to 0.39. In the cases new runner-up and new maximum the age of M_{t−1} alone does nearly everything (0.93 → 0.21 and 1.27 → 0.24, against 0.10 with both ages). Pooled, the difference of the ages alone removes 3.9 points and their order alone 0.7. The step itself is not needed: with both ages fixed and t free, 1.80% is left."

2. Section 8, "How the new results fit", first bullet, and "What it holds", first bullet: the population of the earlier R² of 0.89 is misdescribed.
   - What is wrong: n2_sampled.py line 83 uses a1 ≥ 2 and S > 0.05. The second filter is what lowers R² to 0.89.
   - Evidence (sc_checks.txt, section (f)):

     | population | fit | R² | bound for any function of (M_t, S_t) |
     |---|---|---|---|
     | maximum ≥ 2 steps old, S_t > 0.05 | 1.86 M⁺ + 5.56 S⁺ | 0.890 | not computed |
     | maximum ≥ 2 steps old (64% of states) | 1.90 M⁺ + 5.51 S⁺ | 0.921 | 0.922 (V = 1.243 ± 0.005 of Var 16.00, own sampler, checks pass) |
     | maximum 0 or 1 steps old (36%) | 0.38 M⁺ + 6.02 S⁺ | 0.855 | not computed |
     | all states, t ≥ 2 | 1.28 M⁺ + 5.91 S⁺ | 0.867 | 0.868 |

     So the old law is already the best possible function of (M_t, S_t) on old maxima. The pooled 0.868 is low because of the states with a young maximum.
   - Replacement for the bullet: "The earlier R² of 0.89 for M_t, S_t is for maxima at least two steps old with S_t > 0.05. Without the second condition the same fit has R² 0.921 on those states, where no function of M_t, S_t can exceed 0.922. On states whose maximum is 0 or 1 steps old the best two-term fit has 0.855. Over all states with t ≥ 2 no function of M_t, S_t can exceed 0.868."
   - In "What it holds": change "covers only states whose maximum is at least two steps old" to "covers only states whose maximum is at least two steps old (and, for the R² of 0.89, S_t > 0.05)".

3. Section 1 item 1 ("fix most", "R² above 0.918") and section 4, bullet "Size of the inputs": the variance measure is lenient, and the report quantifies only half of that.
   - What is right: V/Var is the correct bound for the stated population, and "not a function" holds everywhere.
   - What is doubtful: the 8.2% depends strongly on how much input scale the population contains, while V barely moves (sc_scale.txt, sc_checks.txt):

     | population | V | variance left | left for the ratio y/M_t |
     |---|---|---|---|
     | all states | 1.35 | 8.2% | not computed |
     | S' > 0 | 1.65 | 12.6% | 25.0% (25.2% on a second seed) |
     | S' > 0.2 | 1.75 | 15.0% | 30% |
     | S' > 0.5 | 2.00 | 20.7% | 38% |

   - For the ratio on S' > 0: mean 4.94, variance 3.13, E[Var(y/M_t | four values)] = 0.78. So no function of the four values has R² above 0.75 for ζ/M_t.
   - Item 5 survives in this form: with t and both ages also fixed, 6.0% of the ratio's variance is left.
   - Replacement, to add to the bullet "Size of the inputs": "Scale-free: for the ratio ζ_runner/M_t on the states with S_{t−1} > 0 (mean 4.9, variance 3.13) the four values leave a variance of 0.78, which is 25% (30% for S_{t−1} > 0.2, 38% for S_{t−1} > 0.5). With t and both arrival steps fixed as well, 6% is left."
   - Replacement, to add to item 1: "Much of this is the size of the inputs: of the variance of ζ_runner/M_t the four values leave 25% (states with S_{t−1} > 0)."

4. Section 8, "How the new results fit", third bullet: "matches the sizes of the writes" is asserted without a test, and it names only one of two causes.
   - Test (sc_checks.txt, last section): case new runner-up, S' > 0, fit y ≈ a M + b S' + c (x_t − S') separately for each aM. The same-step coefficient c is 4.0, 4.2, 5.1, 4.0 for aM = 1..4, and 1.3, −1.5, −1.5, −0.6, 0.9 for aM = 5..9. The direction therefore matches.
   - The quoted 5.7–6.5 and 2.6–3.8 are a different quantity: they include neuron 5's pulse two steps later (report_v2.md, section 7.3).
   - Second cause, not named: the delayed write of a maximum. In the case below the coefficient of M is 0.91 at aM = 1 and 1.65–2.13 for aM ≥ 2. Fixing only "is aM = 1" removes 1.55 of the 5.82 points.
   - Replacement: "The dependence on the arrival steps (section 6) has two earlier counterparts. A new runner-up is written at its own step only under a young maximum: in the case new runner-up the coefficient of x_t − S_{t−1} in ζ_runner(t) is 4.0–5.1 when the maximum is 1 to 4 steps old, and between −1.5 and +1.3 when it is older; neuron 5 adds the rest two steps later. And a maximum is written late: its coefficient is −0.06 at its own step, 0.91 one step later and 1.7–2.0 after that; whether M_{t−1} is one step old accounts for 1.5 of the 5.8 points."

5. Section 5, "Why M_t is not needed": the conclusion holds, with one unstated step and one sub-population.
   - The inequality is valid. Given (M', S', new maximum), x_t is independent of the rest of the prefix, so by Jensen Var over x_t of E_prefix[y] ≤ E_prefix[Var over x_t of y]. The report uses this silently. My value for the right-hand side is 0.00509 ± 0.00012 (lead 0.0052, v3 0.0050), so the bound 0.0009 stands. The rise is itself a variance, so nothing can cancel inside it.
   - Sub-population (sc_checks.txt, section (b)): "hardly depends" fails mildly when the overtaken maximum was 6, 7 or 8 steps old (9% of new maxima).

     | aM | mean slope dy/dx_t | Var(y) from redrawing x_t |
     |---|---|---|
     | 1 to 4 | within ±0.02 | 0.0003–0.0008 |
     | 6 | −0.11 | 0.010 |
     | 7 | −0.33 | 0.075 |
     | 8 | −0.39 | 0.091 |

     The per-state variance has median 0.0002, 99th percentile 0.12 and maximum 1.7.
   - Mechanism sentence: all four comparators are off in 90% of the redrawn states. Where they are off for every draw, the slope is +0.004 with sd 0.025. Elsewhere the sd is 0.23.
   - Replacement for the sentence before the two bullets: "M_t differs from M_{t−1} only when x_t is a new maximum, and ζ_runner(t) hardly depends on how large that new maximum is, except when the overtaken maximum was 6 to 8 steps old (9% of new maxima; there ζ_runner falls by 0.1–0.4 per unit of x_t on average, because not all comparators are switched off)."
   - Add to the direct-test bullet: "(The mean over prefixes varies with x_t no more than ζ_runner does at a fixed prefix on average, so this is an upper bound.)"

6. Section 1 item 3: for uniform inputs the order of the two pairs reverses.
   - Evidence: section 5 table, uniform column: M', S' leaves 13.71% and M_t, S_t leaves 13.26%. For N(0,1) inputs it is 12.14% against 13.17%.
   - Replacement, to add after "Only M_t and S_t: 13.2%.": "(Uniform inputs: 13.7% and 13.3%, so which of the two pairs fixes more depends on the input distribution.)"

7. Section 5, "Linear combinations": "nearly linear" stands, but the R² gap of 0.002 is the lenient version.
   - Legitimacy (lens d): comparing the in-sample linear R² with 1 − V/Var is fine. There are 3–4 coefficients on 4,000,000 states, and the same Var(y) is used on both sides.
   - Lack of fit = mean squared residual of the fit minus V (sc_checks.txt, section (d)):

     | population | lack of fit | its root |
     |---|---|---|
     | all states | 0.034 (2.5% of V) | 0.18 |
     | below | 0.010 | 0.10 |
     | new runner-up | 0.059 | 0.24 |
     | new maximum | 0.091 | 0.30 |
     | S' ≤ 0 | 0.076 (19% of V there) | 0.28 |

   - For the ratio y/M_t on S' > 0 the fit has R² 0.725 against a bound of 0.748, a gap of 0.023 instead of 0.002.
   - An intercept (−0.17) adds 0.0005 to R². Separate fits per case reach 0.9161 against 0.9158.
   - Replacement, to add after "…almost all outside the four values.": "The fit's root-mean-square distance from the best function is 0.10 in the case below, 0.24 at a new runner-up and 0.30 at a new maximum, against a spread of 1.16 at fixed four values. For the ratio ζ_runner/M_t (S_{t−1} > 0) the linear fit has R² 0.725 of a possible 0.748."

8. Section 1 item 2, "The other three are [needed]": correct, but for M' it is not a value that is needed (lens e).
   - Without M', the values S', M_t, S_t still give the three largest inputs wherever S_t > S'. The only free thing is one bit: which of M_t, S_t arrived at step t. So the 0.98 points are arrival information of the same kind as section 6.
   - The pooled rises are 12%, 19% and 25% of V, on states of which 64% (case below) carry no information on the question.
   - Replacement, to add after the table of item 2: "Without M_{t−1} the only thing left open is which of M_t and S_t is the current input, so M_{t−1} is needed as arrival information and not as a value."
   - Small addition to the sentence under the by-case table in section 5: the cells new runner-up and new maximum of the row "all but M_{t−1}" (1.77, 1.80) estimate the same number, because the two cases are equally likely at every (S', M_t, S_t).

9. Section 1 item 6, "The four values fix early states better than late ones": true, but at early steps it is mostly counting.
   - At t = 2 the four values and the case leave only the order of x_0, x_1 free, plus x_2 in the case below. V(four values, t, aM) at t = 2 is 0.002.
   - Suggested addition: "(At t = 2 this is by construction: the four values are nearly the whole input.)"

CHECKED AND FOUND CORRECT
- Bound (lens a): "no function can exceed 1 − V/Var" is the right statement for the stated population.
- My own implementation reproduces these section 6 rows, including the two single-age rows that section 7 does not cover:

  | fixed | V (mine) | variance left |
  |---|---|---|
  | four values | 1.354 ± 0.005 | 8.2% |
  | and t | 1.242 | 7.55% |
  | and t, aM | 0.682 | 4.1% |
  | and t, aS | 1.042 | 6.3% |
  | and t, both ages | 0.285 | 1.7% |

  By case with both ages: 0.385, 0.102, 0.104.
- Item 5, "most of what the four values leave open is when the values arrived": supported (8.2% to 1.8% from the ages alone), also for the ratio (25% to 6%).
- Section 6, bullets 2 and 3: correct.
- Lens (e): the column "what becomes free" is right for all four rows, re-derived from the case definitions. The 1 : 1 odds are exact: both alternatives have density t(t−1) φ(M_t) φ(S_t) φ(S') Φ(S')^(t−2) at every t (φ, Φ = density and distribution function of one input). The by-case table agrees with the outputs and with v3.
- Update-rule numbers of section 5: input term +0.1010; comparator terms 1.409, −0.202, −5.385, 4.098, sum −0.0795.
- Section 8, second bullet: the coefficient −0.06 is −0.055 in c4_thresholds_out.txt (row a = 0). Warranted.
- e02's R² of 0.88 on t ≥ 1: I get 0.880. It does not conflict with the 0.868 bound, which is for t ≥ 2.
- The three-value fit: I get 1.67, 2.43, 3.37 with R² 0.916.
- Sampler test: runner_subsets_normal.txt shows 18 values of z above 2, all in the column aM. They share one fluctuation of the 200,000 natural states; check_exactness.txt on 2,000,000 states is clean there.
- Nothing was written outside rev_sceptic/ (.py and .txt only, no __pycache__). report.md and all existing files are untouched.