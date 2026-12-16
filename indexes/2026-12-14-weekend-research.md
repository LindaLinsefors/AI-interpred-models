# 2026-12-14: what is new to read, and in what order

Over the weekend (12-12 and 12-13) Runner and Juniper worked on the second-argmax network. Three reports are new or changed. All three were checked by the other Claude, who reran the scripts, and by a fresh agent that read each report against its output files; no person has checked them.

## Reading order

1. **`1-algzoo-second-argmax-432/network-overview/report.md`** (Juniper; the report on the whole network you asked them for). Read it first: it says what each part of the state holds, what changes it and what reads it, so the other two reports have a map to sit in. New in it beyond the older reports: where a new input's score sits at each age, and how the comparators switching off moves the old maximum into the runner-up's place on the tape (sections 5.2–5.4).
2. **`1-algzoo-second-argmax-432/mode-runner/formula_main_case.md`** (Runner; your request of 12-11 to dig into the main case). The summary is one equation and four points. Main results:
   - with the previous runner-up allowed, the best possible falls from 1.48% to 0.51% of the variance, and one equation with 16 numbers leaves 0.87%;
   - why the gap $e$ belongs: the comparator neurons set the coefficients at the event, and where their thresholds sit depends on $e$ through the clock, in a closed form from the weights;
   - the network compares new inputs with $S_t$, not with the previous runner-up;
   - what linear formulas miss is mostly one constant per age cell plus the comparators' kinks.

   It is long (about 10,000 words). If you want less: the summary, then section 4 (how the comparators set the coefficients) and section 5 (the comparison value); sections 6 and 7 answer your earlier questions about formulas and can wait.
3. **`1-algzoo-second-argmax-432/mode-runner/formula_pareto_2.md`**, rewritten from your reading comments of 12-11 (summary with the equation and every term, $c_M$, $c_S$, $S_{\text{prev}}$, no "write", free per cell explained in section 3). Optional: you read it up to section 3 already. Your version is kept as `mode-runner/hide/formula_search/formula_pareto_2_before_1212.md`.

## Decisions for you

1. **Constant terms in the formula searches.** So far every term is a number times a function of the ages times a value, so no formula can contain a constant. A constant per age cell explains most of what linear formulas miss (`formula_main_case.md`, section 4.6). Should the searches be allowed a term that is a number times a function of the ages, with no value? If you don't say, the searches stay as they are.
2. **Your exponent rule** (each age with coefficient −1, 0 or +1). As run, an age can still appear in two exponents with different bases, for example $0.9735^{a(M_t)}\,1.0099^{-a(M_t)}$ in equation 12 of `formula_main_case.md`. If the rule should forbid that too, Runner reruns the search (about 20 minutes).

## What has and hasn't been checked

The "Checks done" list near the top of `formula_main_case.md` says item by item what Juniper reproduced with separate scripts and what only one of us has computed. In short: the main formulas, the threshold law and the comparison-value results are reproduced; table 4, table 6b and a few smaller results in sections 4.6, 6 and 8 are not.

*This index stays open for additions until you start reading it.*
