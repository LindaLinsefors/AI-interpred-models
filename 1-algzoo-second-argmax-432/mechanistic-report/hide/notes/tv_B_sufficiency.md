# Tape investigation, verifier of arm B_sufficiency

## Summary

All ten claims of the investigator's numbers reproduce with my own code (own tape projector, own conditional sampler, other seeds; projector agrees with tape_common.py to 2e-15, redraws are exchangeable with the originals). Three interpretations need correcting. (1) The pooled metric FU of c/M is not a stable number: over ten samples the contender value ranged 0.012-0.238 (the investigator reported 0.012-0.036), because a few states with tiny M_t dominate; the stable values are 0.0073 on M_t > 0.5 and 0.0056 in raw units. (2) The "cancellation by the rest of the state" is real in numbers but is a property of the mode split, not a mechanism for old inputs: only the fast modes trans and echo take part, random perturbations of the state give the same anticorrelation (-0.80 to -0.85), and one fresh input write gives -1.00. Functionally, at t = 9, 3.9 of the 4.7 points of answer changes under the contender tape transplant come from non-contender inputs of age 0 and 1 and vanish when the fast modes are transplanted with the tape (1.09% against 0.93% for the whole state). (3) The unit-5 claim is an artefact of how V5 was built: at matched size (3.00 inputs) the set of inputs that fired unit 5 leaves less tape variance than the contenders (raw 0.0042 against 0.0056; 0.0042 against 0.0081 at t = 9), and the two sets are identical in 90.6% of states, with the best match exactly at c = 0.75. The contender picture also holds on Unif(-1, 1) inputs and against a random-inputs control of matched size. I did not write tape_v2.md: the workflow rules forbid .md files for this step, so the conclusions are in corrected_answer for the orchestrator to write down.

## Corrected answer

**Terms.** A state is $h_t$, reached after the inputs $x_0..x_t$. $M_t$ and $S_t$ are the largest and second largest of these inputs (maximum and runner-up). The age of $x_p$ at step $t$ is $t - p$; $a_M$ and $a_S$ are the ages of maximum and runner-up. A quiet state has $a_M \ge 2$, $a_S \ge 2$ and $S_t > 0$. The tape coordinates $c \in \mathbb{R}^7$ are the coordinates of $h_t$ on the four modes alt, short, h2, h3. The fast modes are the two modes with eigenvalues 0.231 (trans) and 0.001 (echo). A candidate $V$ is the step $t$ plus a list of inputs whose age and value are held fixed; every other input is redrawn from $N(0,1)$, conditioned so that $V$ is unchanged. The unexplained share is

$$FU(V) = \frac{\mathbb{E}[\mathrm{Var}(c/M_t \mid V)]}{\mathrm{Var}(c/M_t)}$$

summed over the seven coordinates, over quiet states at steps 3 to 9. I quote it on states with $M_t > 0.5$ (96% of them), because the pooled value is unstable between samples (0.012 to 0.238 for the set in point 2). $FU_{raw}$ is the same without the division by $M_t$. A tape transplant replaces the tape part of a state by the tape part of a redrawn state, continues the run with the original later inputs, and counts how often the final answer changes. $V_0$ is $t$, $a_M$, $a_S$ and $S_t/M_t$.

**1. Positions of maximum and runner-up.** $a_M$ and $a_S$ alone leave $FU = 0.29$; with $S_t/M_t$ ($V_0$) 0.18; all values without any ages 0.92. So the tape is mostly a record of where maximum and runner-up are. This is not what distinguishes the tape: the clock and runner modes are fixed by $V_0$ to 96-99% ($FU$ 0.009 to 0.042).

**2. The contenders.** Let $R_{j-1}$ be the second largest of $x_0..x_{j-1}$. Call $x_j$ a contender if

$$x_j > 0.75\,\max(R_{j-1}, 0).$$

Maximum and runner-up are always contenders; a state has 3.0 contenders on average out of 7.8 inputs (2, 3, 4, 5 or more in 35%, 37%, 20%, 8% of states). Fixing ages and values of all contenders leaves $FU = 0.0073$ ($FU_{raw} = 0.0056$), uniformly over steps and age configurations (0.009 to 0.036). The same number of randomly chosen inputs leaves 0.154. On Unif$(-1,1)$ inputs the contenders leave 0.0049.

A contender is, to a good approximation, an input that made unit 5 fire one step after it arrived: the two sets are identical in 90.6% of states, and the match is best at the factor 0.75. Unit 5's firing rate rises from 12% to 87% as $x_j / R_{j-1}$ goes from 0.60-0.65 to 0.80-0.85. The set of inputs that fired unit 5, at the same size, leaves $FU_{raw} = 0.0042$.

**3. What the tape does not depend on.** Recency: $V_0$ plus the two newest inputs leaves 0.173, and plus all inputs younger than both maximum and runner-up 0.156. The converse holds for the fast modes: the two newest inputs fix trans and echo completely ($FU < 0.001$), the contenders do not (0.27 and 0.53).

**4. No single further quantity suffices, and there is no floor.** The largest input that arrived before the younger of maximum and runner-up ($D$) leaves 0.045; the third largest overall 0.057, but the third largest preserves answers better (3.6% changed against 4.0%). Each further input fixed lowers $FU$ by a factor 2 to 3 (top 4: 0.019, top 5: 0.007, top 6: 0.003).

**5. Functional sufficiency.** Unswapped accuracy is 96.2%. The tape of an unrelated quiet state changes the answer in 64% of states; same $V_0$: 6.6%; same contenders: 2.2% (4.7% at $t = 9$); same positive inputs: 1.4%. Two things explain the remainder.

- Near ties. With the contenders fixed, the changes are 15.5% in the lowest tenth of the answer's logit margin and 12% where runner-up and third differ by less than $0.02\,M$.
- The newest inputs. The write of a fresh input, $w[o]\,x_t$, is divided between tape modes and fast modes, and the two shares cancel in the scores of older inputs (correlation $-1.00$ for a single write, $-0.86$ for the redraws). Redrawing only the non-contender inputs of age 0 and 1 changes 3.9% of answers at $t = 9$ when the tape alone is transplanted, 1.1% when tape and fast modes are transplanted together, 0.9% for the whole state. With the contenders fixed and tape plus fast modes transplanted, 1.65% of answers change (2.1% at $t = 9$), and above the third margin decile at most 0.14%.

The anticorrelation between tape piece and rest piece is not evidence of a compensating mechanism: random perturbations of the state give $-0.80$ to $-0.85$. It comes from the mode split.

**6. At readout the tape carries the position.** At $t = 9$, a state with its own tape and everything else from an unrelated quiet state (rescaled to the same $M_t$) keeps its answer in 75-77% of cases; with its own rest and an unrelated tape, in 13%.

**Answer from this angle.** The tape is, to 99.3% of its variance, a function of the contenders: the inputs that on arrival exceeded about three quarters of the runner-up so far, which are the inputs that fired unit 5, each with its age and its value in units of $M_t$. Two thirds of what $V_0$ leaves open is fixed by one more contender. The seven coordinates also contain a share of the newest one or two inputs that has no meaning without the fast modes, so "tape plus trans and echo" is the unit that can be transplanted between states with the same contenders.

**Limits.** This shows what the tape depends on, not that every contender can be read back from seven numbers; 28% of states have four or more contenders. Minimality holds only against the families tried (final ranks, thresholds on $S_t$, records, thresholds at arrival, segments, single ages, unit-5 firings). Spreads are ranges over five to ten samples, not bootstrap errors.

## Verdicts (10)

### [confirmed] The tape (coordinates divided by M_t) is mainly a positional record of maximum and runner-up: their two ages alone explain 69% of its variance, adding S_t/M_t gives 81-82%, values without ages explain almost nothing.

- my numbers: 114,515 quiet states (seed 22), K = 3. FU: nothing fixed (same step) 0.961; ages only 0.285; S/M only 0.917; V0 0.180; ages of all inputs by rank 0.221; all values without ages 0.917. Tape transplant, answer changed: 62.3%, 13.7%, 59.9%, 6.6%, 12.7%, 59.7%. Without any resampling, grouping 860,499 states by (t, a_M, a_S): FU 0.285 (0.272 on M_t > 0.5); with 20 bins of S/M added: 0.200. V0 on nine other samples: 0.175-0.228 pooled, 0.179-0.181 on M_t > 0.5.
- note: Not specific to the tape: under V0 the clock coordinates have FU 0.009-0.010 and the runner coordinate 0.042, so those modes are more purely a record of maximum and runner-up than the tape is. The tape differs in what it holds beyond V0. With numerator and denominator both from t = 9, V0 leaves 0.250.

### [confirmed_with_correction] The most compact sufficient set found is the contenders (inputs that on arrival exceeded 0.75 x max(runner-up of the earlier inputs, 0)): 3.0 inputs on average, about 1% of the tape's variance unexplained.

- my numbers: Seed 21, 114,831 states, K = 3: kept 3.02 of 7.81 (2, 3, 4, 5+ kept in 35.3%, 36.7%, 20.1%, 7.9%); FU per coordinate 0.011, 0.015, 0.004, 0.020, 0.015, 0.017, 0.012; sum 0.013; scores 0.019. Scan c = 1, 0.9, 0.75, 0.5, 0.25, 0: 0.030, 0.019, 0.013, 0.010, 0.009, 0.009 at 2.77, 2.87, 3.02, 3.33, 3.68, 4.07 kept. M_t > 0.5: 0.0072-0.0075 on six samples; per coordinate 0.0064, 0.0089, 0.0027, 0.0116, 0.0084, 0.0090, 0.0074. Raw units (no division by M_t): 0.0056-0.0057 on five samples. Pooled c/M value on ten samples: 0.012-0.238. Top 3: 0.057; top 4: 0.019; inputs above 0.5 S_t: 0.044 at 2.88 kept. Random other inputs, matched number (3.02 kept): 0.154. Unif(-1, 1) inputs: 0.007 pooled, 0.0049 on M_t > 0.5.
- note: The pooled figure 0.014 is one draw from a heavy-tailed quantity; the instability is larger than the investigator stated (one sample of 20,000 sequences gave 0.238, another of 40,000 gave 0.044). Quote 0.0073 (M_t > 0.5) or 0.0056 (raw). Minimality remains relative to the families tried.

### [confirmed_with_correction] The best single quantity to add to V0 is the displaced runner-up D (largest input before the last record event); both its age and its value are needed; no input of a fixed age helps.

- my numbers: Seed 51, K = 2: V0 0.184; + D 0.049 (2.86 kept); + third largest 0.057; + largest after the last record event 0.160; + input of one age 0..9: 0.148-0.175. Second step: D + largest after 0.0285, D + third largest 0.0310, two largest before 0.0297; third step 0.0103. Seed 22: age of D only 0.129, value only 0.117, both 0.049; D exists in 86.4-86.6%. On M_t > 0.5 (five samples): D 0.044-0.045, top 3 0.056-0.058.
- note: D is best in variance only. In the functional test the third largest overall is better: answer changed by the tape transplant 3.55% (top 3) against 3.96% (V0 + D); whole-state transplant 2.00% against 3.17%; at t = 9, 7.0% against 8.0%. Records above zero (2.77 kept, fewer than V0 + D) leave 0.030.

### [confirmed_with_correction] Sufficiency is partial in the functional test: transplanting the tape between states that share V changes far fewer answers than an unrelated tape but still costs accuracy, more so at the final step; changes concentrate in near ties.

- my numbers: Seed 21, K = 3, unswapped accuracy 96.20%. Answer changed / hybrid accuracy: unrelated 63.6% / 36.1%; V0 6.58% / 93.14%; V0 + D 3.96% / 94.68%; records 3.57% / 94.82%; contenders 2.22% / 95.33%; all positive 1.43% / 95.72%; top 6 0.93% / 95.92%; sham 0.00%. t = 9 (24,648 states): unrelated 87.3%, V0 11.2% (clipped 11.9%), contenders 4.66% (accuracy 93.74% against 96.39%), all positive 2.86%. Negative activation in 42-47% of hybrids over all steps, 30-33% at t = 9. Contenders by gap (S - T)/M: 11.9%, 5.5%, 1.9%, then 0.7-1.2%. By margin decile (seed 81): 15.5%, 2.4%, 1.1%, 0.8%, then at most 0.7%. Five samples of 20,000 sequences: contenders 2.19-2.40% over all steps, 4.50-4.87% at t = 9.
- note: The numbers stand. The reading 'no small V is sufficient to the precision the answer needs' is too pessimistic for the tape alone: most of the tape-only failure at t = 9 is not about old inputs. Redrawing only the non-contender inputs of age 0 and 1 changes 3.92% of answers under the tape transplant, 1.09% when trans and echo are transplanted with the tape, 0.93% for the whole state. With the contenders fixed, tape + fast modes: 1.65% over all steps and 2.11% at t = 9 (tape alone 2.24% and 4.72%; whole state 1.40% and 1.80%). Above the third margin decile, tape + fast changes at most 0.14% of answers.

### [confirmed_with_correction] The tape's residual dependence on the non-contender inputs is largely cancelled by the rest of the state, so the tape is not a self-contained store of them; a tape-only transplant breaks that cancellation.

- my numbers: 37,039 final quiet states (seed 23), one redraw, entries of age >= 2 minus the runner-up's entry, units of M. Contenders fixed: tape 3.56, rest 3.10, sum 1.81, correlation -0.86. All positive fixed: 2.70, 2.24, 1.42, -0.85. V0: 13.13, 4.45, 12.16, -0.38. All steps (seed 24): 3.85, 3.34, 1.87, -0.87. Parts of the rest (mean of the eight entries removed): trans + echo rms 1.92, correlation with the tape change -0.83; level + runner + clock rms 0.12, correlation +0.16; pulse units rms 0.13, correlation 0.00. Controls: isotropic noise on the 13 units -0.80; noise on the four comparators -0.85; one more input write w[o] dx -1.00 (tape 2.99, rest 2.83, sum 0.27); difference of two unrelated quiet states -0.31. Only non-contenders of age 0, 1 redrawn: 2.97, 2.81, sum 0.75, -0.97. Ages 0, 1 fixed as well: 2.16, 1.48, sum 1.66, -0.64.
- note: The measurement is right, the interpretation needs narrowing. The partner is the two fast modes trans (eigenvalue 0.231) and echo (0.001), nothing else. Anticorrelation of about -0.8 appears for any random perturbation of the state, so it is a property of the non-orthogonal mode split and of the readout, not evidence of a compensating mechanism. For the newest input it is exact: the write w[o] x_t is divided between tape modes and fast modes, and the two shares cancel at the entries of older inputs. The functional test confirms it (see claim 4).

### [confirmed] Inputs that arrived after both maximum and runner-up carry little of the tape's variance although they are most of the other inputs; inputs between and before them carry most of it.

- my numbers: Seed 21, K = 3. Mean inputs per state: older 1.27, between 1.27, younger 3.27. FU: V0 0.179; + all older 0.117; + all between 0.091; + all younger 0.156; older + between 0.025; older + younger 0.093; between + younger 0.066. V0 + ages 0, 1: 0.173; V0 + ages 0..3: 0.139. Only the younger redrawn: tape transplant 3.42%, whole state 2.82%. Unif(-1, 1): V0 0.200, V0 + all younger 0.176.
- note: Reproduces within 0.001. The converse also holds and makes the statement sharper: V0 plus the two newest inputs fixes the fast modes completely (FU of trans and echo below 0.001) while leaving the tape at 0.173.

### [confirmed] There is no floor: the tape holds a faint trace of every input, including negative ones, and for non-contenders this trace does not scale with M_t.

- my numbers: Seed 21: top 2 to top 6 fixed: 0.179, 0.057, 0.019, 0.007, 0.003. All positive inputs fixed: 0.009, answer changed 1.43% (0.008-0.090 over five samples; 0.0038 on M_t > 0.5; 0.0024 raw). Contenders fixed, FU within bins of M_t: 0.078 (M <= 0.5), 0.0127, 0.0067, 0.0050, 0.0043 (M > 2). Share of the numerator from the 1% of states with the largest within-V variance: 42% (contenders), 48% (all positive). Contenders + inputs of age 0, 1: raw 0.0036; + ages 0..3: raw 0.0012.
- note: The dependence on M_t is what division by M_t does to inputs drawn from N(0,1), as the investigator's caveat says; in raw units the residual is 0.0056 and stable. About a third of it belongs to the two newest inputs.

### [confirmed] By configuration, V0 fails where many inputs lie between maximum and runner-up; the contender set is uniform across configurations.

- my numbers: Seed 21, FU relative to all quiet states. V0 by step: 0.020 (t = 3), 0.047, 0.089, 0.126, 0.169, 0.236, 0.309 (t = 9). By pair of ages: 0.055-0.147 when 1-2 steps apart; 0.87-1.11 for (2, 8), (2, 9), (8, 2), (9, 2), (9, 3), (3, 9). Runner-up older than maximum 0.163, younger 0.196. Contenders: 0.011-0.015 at every step; 0.009-0.015 for a_M <= 8, 0.022 at a_M = 9; 0.009-0.014 for a_S <= 8, 0.036 at a_S = 9; 0.012 and 0.013 for the two orders. Answer changed under contenders: 1.5% (a_M = 2) to 7.5% (a_M = 9); 1.75% (a_S = 2) to 10.5% (a_S = 9).
- note: The rise of the answer-change rate with age is mostly a rise with the step t (0.6% at t = 3 to 4.7% at t = 9), because at t = 9 nothing follows that could overwrite the effect; old maxima and runners-up exist only at late steps.

### [confirmed] At the final step the tape carries most of the answer by itself: own tape plus an unrelated rest preserves the answer in 75% of states, the reverse gives chance.

- my numbers: t = 9, 24,648 states (seed 21): own tape + unrelated rest 24.9% changed; own rest + unrelated tape 87.3% changed, accuracy 12.3%. All steps: 36.2% and 63.6%. Donor of the same step (seed 81): 22.9% and 87.4% at t = 9. Piece by piece at t = 9, donor of the same step: fast modes alone 20.1%, level + runner + clock alone 15.9%, pulse units alone 2.4%.
- note: The donor is rescaled to the recipient's M_t, which keeps the level coordinate roughly right; without that rescaling the test would mean something else. Over all steps the slow modes matter more (33.6%) because the run continues.

### [confirmed_with_correction] The set of inputs that fired unit 5 one step after arriving (V5) is no better than the simple threshold on the runner-up at arrival, and costs more inputs.

- my numbers: Their construction (record history without floor + unit-5 firings), seed 51: 3.96 kept, FU 0.011, answer changed 2.39%; contenders 0.75: 3.03 kept, 0.013, 2.24%; unit 5 fired after 3.00 inputs per state, 0.21 of them not records; rejection failed for 0.008% of states. Matched construction V0 + inputs that fired unit 5 (seed 61): 3.00 kept; FU on M_t > 0.5 0.0061 against 0.0074 for the contenders; raw 0.0042 against 0.0056; raw at t = 9 0.0042 against 0.0081. Transplants: tape 2.42% against 2.26%, whole state 1.90% against 1.39%. Sets identical in 90.6% of states at c = 0.75 (77.7% at c = 1, 89.5% at 0.8, 90.0% at 0.7, 78.8% at 0.5). Unit 5 firing rate by x_j / R_(j-1): 11.6% at 0.60-0.65, 41.9% at 0.70-0.75, 64.9% at 0.75-0.80, 86.6% at 0.80-0.85, 99.4% above 0.9.
- note: The extra inputs came from building V5 on the plain record history, which includes negative early records. At equal size the unit-5 set determines the tape slightly better than the threshold rule, and twice as well at t = 9; it is slightly worse in the transplants. This answers the investigator's open question: the contender threshold is unit 5's threshold, smeared over ratios 0.6-0.85.

## Attacks (10)

### Sampler correctness (v0_check): if the redraws are exact draws from the conditional distribution given V, they must have the same marginal distribution as the original states. Compared mean and sd of the seven coordinates c/M and the accuracy at t = 9 between originals and one redraw, for six candidate V, on 40,000 sequences.

- result: Passed. Means agree within 0.01 and sds within 0.02 for every coordinate (standard error 0.006-0.013); accuracy 96.15-96.32% against 96.36% (standard error 0.12). My projector, coordinates, tape part and quiet mask agree with tape_common.py to 1e-13; 57,552 quiet states in both.
- consequence: The resampling metric measures what it says. No difference in tape definition between the investigator, tape_common.py and my code.

### Control of matched size (v5): V0 plus randomly chosen other inputs, as many per state as the contender rule keeps (3.02), instead of the contenders.

- result: FU 0.154 (contenders 0.013); tape transplant 5.88% (contenders 2.24%); at t = 9, 10.3% against 4.6%.
- consequence: The contender set works because of which inputs it names, not because it fixes one more input on average.

### Stability of the headline metric (v4, v6): five samples of 20,000 sequences (seeds 31-35), four more (62-65), and one of 40,000 (61); pooled FU of c/M, FU on M_t > 0.5, FU in raw units.

- result: Pooled contender FU: 0.013-0.238 (seeds 31-35), 0.044 (seed 61), 0.012-0.014 (seeds 62-65). On M_t > 0.5: 0.0072-0.0075 everywhere. Raw: 0.0056-0.0057. Functional numbers are stable: tape transplant 2.19-2.40%, 4.50-4.87% at t = 9.
- consequence: The pooled c/M figures in the investigator's answer (0.014, 0.049, 0.058, 0.031) are single draws of a heavy-tailed quantity and should be replaced by the M_t > 0.5 or raw values. The ordering of candidates is the same in all three metrics.

### Different population (v4): inputs iid Unif(-1, 1), the training distribution, 40,000 sequences, 114,333 quiet states.

- result: Same picture: V0 0.200; top 3 0.065; V0 + D 0.053; records 0.030; contenders 0.007 (0.0049 on M_t > 0.5); all positive 0.004; V0 + all younger 0.176. Tape transplant: V0 8.9%, contenders 2.57% (t = 9: 5.39%), all positive 1.37%. By gap: 12.1% below 0.02, about 1.2% above 0.1.
- consequence: The result is not a feature of Gaussian tails.

### Estimate without resampling (v7): group 860,499 quiet states by (t, a_M, a_S), then also by 20 bins of S/M, and take the within-group variance of c/M.

- result: Ages: 0.285 (0.272 on M_t > 0.5). With S/M bins: 0.200 (0.184).
- consequence: Independent confirmation of claim 1; the binned value is slightly above 0.180 as expected from finite bin width.

### Specificity (v1): the same FU for the six coordinates of the other five modes and for the pulse units.

- result: Under V0: clock 0.009-0.010, runner 0.042, tape 0.179, trans 0.33, echo 0.58. Contenders fixed: tape 0.013, trans 0.27, echo 0.53. V0 + inputs of age 0, 1 fixed: trans and echo below 0.001, tape 0.173.
- consequence: A double dissociation that supports the investigator's main point and sharpens it: the contenders determine the tape and not the fast modes; the two newest inputs determine the fast modes and not the tape. But 'record of maximum and runner-up' describes clock and runner better than it describes the tape.

### Is the cancellation specific to non-contender inputs? (v3) Controls: random perturbations of the state, one extra input write, and a split of the rest into slow modes, fast modes and pulse units.

- result: Correlation between tape piece and rest piece: isotropic noise -0.80, noise on comparators -0.85, one input write -1.00, contenders fixed -0.86. Only trans + echo take part (rms 1.92, correlation -0.83); slow modes and pulse units contribute rms 0.12-0.13 with no correlation.
- consequence: The cancellation is real but generic to the mode split. The claim 'cancelled by the rest of the state' should read 'cancelled by the fast modes trans and echo', and it is strongest for the newest inputs.

### Functional test of that reading (v8), which could have failed: transplant tape + fast modes together instead of the tape alone, and redraw only the non-contender inputs of age 0, 1.

- result: Contenders fixed, t = 9: tape 4.72%, fast alone 4.23%, tape + fast 2.11%, whole state 1.80%. Only ages 0, 1 redrawn, t = 9: tape 3.92%, tape + fast 1.09%, whole 0.93%. Ages 0, 1 fixed and older non-contenders redrawn, t = 9: tape 1.78%, tape + fast 1.54%, whole 1.23%. By margin decile with contenders fixed, tape + fast: 14.6%, 1.3%, 0.33%, then at most 0.14% (tape alone 15.5%, 2.4%, 1.1%, 0.8%, ... 0.3%).
- consequence: About four fifths of the tape-only failure at the final step is the newest two inputs' share of the tape coordinates, which means nothing without the fast modes. It answers the investigator's open question about the 0.9-1.4% of changes far from ties.

### Alternative rule (v6): is a contender simply an input that made unit 5 fire one step later? Overlap of the two sets, firing rate against x_j / R_(j-1), and V0 + unit-5 set at matched size.

- result: Identical sets in 90.6% of states at c = 0.75, the maximum over c. Firing rate crosses 50% between ratios 0.75 and 0.80. Matched size: raw FU 0.0042 against 0.0056 (t = 9: 0.0042 against 0.0081); transplants slightly worse (tape 2.42% against 2.26%).
- consequence: Claim 10 is corrected. The contender rule is a description of unit 5's threshold in terms of the inputs.

### D against the third largest in the functional test and at t = 9 (v1, v4), where the investigator compared variance only.

- result: Variance: D 0.047 against 0.057 (t = 9: 0.088 against 0.103). Answers: tape transplant 3.96% against 3.55%; whole state 3.17% against 2.00%; t = 9 tape 8.0% against 7.0%.
- consequence: 'Best single quantity' holds for the tape's variance and fails for the answer. Both are partial views of the contender set.

## Files

- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/vb.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v0_check.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v0_check.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v1_headline.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v1_headline.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v2_values_ages.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v2_values_ages.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v3_cancellation.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v3_cancellation.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v4_spread_uniform.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v4_spread_uniform.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v5_claims_attacks.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v5_claims_attacks.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v6_unit5_raw.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v6_unit5_raw.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v7_groupby.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v7_groupby.txt
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v8_parts_margin.py
- c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/mechanistic-report/hide/tv_B_sufficiency/v8_parts_margin.txt