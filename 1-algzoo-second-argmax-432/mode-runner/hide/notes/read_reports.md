# read_reports

## Summary

(1) All four files (paths relative to c:\Users\linda\VS Code Workspace\AI interpred models) use one definition, ζ_runner = ℓ_runnerᵀ h_t[o] with eigenvalue 0.9735 and ℓᵀW[o,4] = 1, and one set of numbers: report_v2.md repeats report.md unchanged, plots/index.md adds figure captions and one corrected digit (−5.39 → −5.38), and modes/report.md adds the length ‖r_runner‖ = 0.34 and three figures without interpreting them, so no file is silent on the mode. (2) The reports say the runner coordinate 'holds the runner-up's value and sets Θ_5' (Θ_5 = the threshold of neuron 5), with the pooled fit ζ_runner ≈ w_4 (1.9 M + 5.5 S⁺), w_4 = 10.157, called rough (R² = 0.89 over all states, N(0,1) inputs); it is the weakest of the three slow-coordinate laws, has no row in the evidence table, and comes with no fit by ages and no residual analysis. (3) What reads it: Θ_5 = 0.01265 ζ_runner − 0.02872 ζ_level + other modes + pulse terms (identity replicated to 6 × 10⁻¹⁴), measured as Θ_5 ≈ (0.70–0.86) S + ν M with ν between −0.07 and +0.05; its piece of the final logits has rms 9.5 on the entries of the older inputs and deleting it changes 44.5% of answers, and the figures in modes/ show that this piece sits mostly on the current input's entry (about −0.79 per unit of ζ against +0.01 to +0.12 on the others; median norm 61.4 with that entry and 17.6 without). (4) How it is written, by the exact update rule in units of w_4: decay 0.9735, +0.101 per unit of every input, +1 per unit of neuron 4's pulse, +1.72 for neuron 5's, −0.44 for neuron 9's, and +1.41, −0.20, −5.38, +4.10 per unit of x_t − θ_n for a switched-off comparator n = 1, 6, 7, 8, plus wave-neuron clip terms that are not tabulated; without the comparator and clip terms the one-step prediction is wrong by up to 15.17 w_4. (5) Measured writes: a new runner-up x_t raises it by (5.7–6.5) w_4 (x_t − S_{t−1}) when the maximum is 1–4 steps old and by only (2.6–3.8) w_4 (x_t − S_{t−1}) when it is older and only neuron 5 acts, and two steps after a new maximum its excess d over θ_4 is held as 2.2 w_4 d (one sub-investigation, not replicated). (6) Interventions: removing the mode one step before an overtaking leaves 22% correct (55% then answer the new maximum; restoring neuron 5 for two steps gives 72%, a single run by a text reviewer), scaling it changes the overtaking lead by only 4–7%, and removing its share of the wave neurons' feedback into the comparator thresholds (about −0.04 S⁺ per threshold) lowers accuracy to 0.712 (lead only). (7) Tension on S_t against S_{t−1}: the law is written with unsubscripted M and S, which the reports define as M_t and S_t, and no lag was tested, whereas the level law is explicitly M_{t−1} (a verifier's correction) and the update rule delivers a new maximum's excess one step late (neuron 4) and a new runner-up partly at once (comparators 8 and 1, if switched off) and partly two steps late (neuron 5). (8) Tension on the coefficients: S has 5.5 in the law but 5.7–6.5 or 2.6–3.8 in the measured rises, depending on the age of the maximum when the runner-up arrived, and M has 1.9 in the law but 2.2 two steps after a new maximum, so the residual of the law should depend on the ages of maximum and runner-up. (9) Tension on what it 'holds': the law has a sizeable M term, so the runner-up's value is what the combination read by Θ_5 holds rather than ζ_runner alone; by my arithmetic from the two fitted laws (ζ taken raw), 0.01265 ζ_runner − 0.02872 ζ_level ≈ 0.71 S⁺ − 0.03 M, which matches the measured Θ_5. (10) Not addressed in these files, and not in either list of remaining uncertainties: how the coordinate is rewritten when a new maximum turns the old maximum into the runner-up (my arithmetic from the coefficient table and the table of threshold positions, not run as code, gives a comparator write at that step of about +5.3 to −4.2 w_4 per unit of the old gap M_{t−1} − S_{t−1}, depending on the old maximum's age), and how much the low inputs and the pulses of neuron 5 for inputs between Θ_5 and S add.

## Statements

### 1. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/modes/report.md (report.md §2 'Mode coordinates' (lines 88–108, table row line 97) and §8(b) (line 664); report_v2.md §2.4 (lines 131–161, table row line 140) and §11(b) (line 806); modes/report.md section 'Mode coordinates' (lines 9–33, a copy of report.md §2))

A = W[o,o] is the resting map of the 13 non-pulse neurons o (their exact one-step map when all 13 are on and neurons 4, 5, 9 are off), and the runner mode is its eigenmode with the real eigenvalue 0.9735 (the colleague's 'runner-up level'). Its coordinate is ζ_runner(t) = ℓ_runnerᵀ h_t[o], with the dual vector scaled so that ℓᵀ W[o,4] = 1, so a pulse of neuron 4 adds its size to the coordinate one step later; it is defined in every state, whatever the gates. §8(b) / §11(b) note that A has two real eigenvalues near 1 (1.0099 and 0.9735), the candidates for a centre that does not rotate.

- **numbers:** λ_runner = 0.9735; coordinates are quoted in units of w_4 = 10.157; the resting gate pattern holds in 10% of all states (29% at the last step)
- **basis:** From the weights by linear algebra (hide/modes.py, lead experiment e01).
- **status:** independently verified (verifiers V5 and V8 confirmed the eigenvalues; evidence table in report.md §9 and report_v2.md §12)

### 2. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §1 (line 26), §5.2 (line 485), §11 'New here' item 6 (line 790); report_v2.md §1 (line 28), §5 intro (line 350), §7.2 (line 567), §14 item 6 (line 938))

'The runner coordinate holds the runner-up's value and sets Θ_5' (Θ_5 is the threshold that the previous input must exceed for neuron 5 to fire); it is one of 'three linear coordinates of the state that set the thresholds' (level, runner, clock). §5.2 / §7.2 repeat: 'This is the job of the runner coordinate: it holds the runner-up's value as the threshold of neuron 5.' The reports list 'the runner coordinate as the threshold of neuron 5, and the absence of a clock dedicated to the runner-up' among their new results.

- **numbers:** none of its own (see the entries on the law and on Θ_5)
- **basis:** Interpretation of the Θ_5 identity and fits of the sub-investigation 'arm H'; stated in the summaries without a separate measurement.
- **status:** independently verified for the numbers only (reviewer R4 replicated the Θ_5 identity and firing rates); the interpretation 'was not attacked the way the claims of sections 3 and 4 were' (report.md §10 item 17, report_v2.md §13 item 17)

### 3. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §4.1 'Measured laws of the three coordinates' (line 373) and §4.3 table (line 407); report_v2.md §5 (line 358) and §8.2 table (line 706))

ζ_runner ≈ w_4 (1.9 M + 5.5 S⁺), 'roughly' (R² 0.89), where S⁺ = max(S, 0); 'it sets neuron 5's threshold'. M and S carry no subscript, which the reports define as M_t and S_t; the level law beside it is written with M_{t−1} and described as lagging one step, and nothing of that kind is said about the runner. The same law is the runner row of the table of the nine modes.

- **numbers:** coefficients 1.9 (M) and 5.5 (S⁺) in units of w_4, i.e. raw ζ ≈ 19.3 M + 55.9 S⁺ (my conversion); R² = 0.89 (centred, by the reports' convention). For comparison: level law R² = 0.993 over states with t ≥ 1; clock law median R² 0.967 over the 81 cells of (age of maximum, age of runner-up), minimum 0.79.
- **basis:** Regression on sampled iid N(0,1) inputs, 'measured on all states' (report.md §2). Script, sample size and steps included are not stated in these files; no fit by ages and no residual analysis is given.
- **status:** unknown (the law has no row in the evidence table of report.md §9 / report_v2.md §12, which lists the level, phase and radius laws only)

### 4. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §8 'The centre is set by the maximum, with a second term in M and S that is smaller in norm' (lines 645–652); report_v2.md §11, same heading (lines 787–794))

In mode coordinates the part of the state that does not rotate is w_4 [0.936 max(M_{t−1}, 0) r_level + (1.9 M + 5.5 S⁺) r_runner]. Because |r_runner| = 0.076 |r_level|, the runner term has about 0.15 of the norm of the level term at S = 0 and 0.6 at S = M. On random inputs the centre (mean state at a given age of the maximum, averaged over the ages) keeps 41–60% of its norm after the level pattern is subtracted and 16–28% after the runner pattern as well, and 'the rest is mostly the direct effect of the current input'.

- **numbers:** 0.936; 1.9; 5.5; |r_runner| / |r_level| = 0.076; norm ratio 0.15 (S = 0) to 0.6 (S = M); cosine between centre and level eigenvector 0.85–0.91; norm left 41–60% after the level pattern, 16–28% after the runner pattern too
- **basis:** Sub-investigation 'arm D' (geometry of the orbit): mean states on random N(0,1) inputs, combined with the two fitted laws.
- **status:** unknown (the evidence table lists only the level removal and scaling of this section as replicated, by reviewer R4; the split of the centre into level and runner patterns is not listed)

### 5. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md; 1-algzoo-second-argmax-432/modes/report.md (report.md §8 (line 649); report_v2.md §11 (line 791); plots/index.md §7, caption of mode_patterns.png (line 119) and the figure's panel b; modes/report.md 'Distribution of the mode coordinates at the last step' (line 68))

'r_runner has mixed signs: per unit of S it lowers neurons 0, 10, 11, 12, 14 by 5–10 (neuron 15 by 2–5) and raises neuron 2, the comparators and neurons 3 and 13.' The figure's panel b is titled 'Runner pattern r: six wave units against the rest'. In the normalisation ℓᵀ W[o,4] = 1 its Euclidean length is 0.34 (level 4.40, clock 1.97).

- **numbers:** ‖r_runner‖ = 0.34 = 0.076 ‖r_level‖. Figure note: on final states ζ_runner has rms 8.60 w_4 (level 1.50 w_4, clock 0.74 w_4). Entries of r_runner per unit of raw ζ, labelled in the figure: neuron 0 −0.17, neuron 11 −0.13, neuron 12 −0.15; read by eye: comparators 1, 6, 7, 8 ≈ +0.05, +0.04, +0.05, +0.04; neuron 2 ≈ +0.09; 3 ≈ +0.035; 10 ≈ −0.11; 13 ≈ +0.035; 14 ≈ −0.115; 15 ≈ −0.03.
- **basis:** From the weights (hide/plot_modes.py, hide/modes.py); the rms from final states on N(0,1) inputs. Unlabelled bar heights were read by eye from the figure.
- **status:** independently verified (figure check of mode_patterns.png: 'ok', unchanged, assertions added to the script)

### 6. 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md; 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (plots/index.md §7, mode_patterns.png (line 119) and the figure's panel e and footnote; report.md §4.3 'Where the coordinates are read from' (line 423) and §10 item 15 (line 767); report_v2.md §5 (line 371) and §13 item 15 (line 915))

The figure's panel e is titled 'Runner dual vector ℓ: unit 2 and comparators 7, 8' (ζ = Σ_n ℓ[n] h[n]); the caption in plots/index.md describes only the level and clock vectors. The report text says that ℓ_clock sits mostly on the comparators and ℓ_level on neuron 2, and that 'for the other modes the split depends on how the neurons are scaled'. The figure's footnote adds that the entries of r and ℓ depend on the scaling of each neuron's activation, while the products ℓ[n] r[n], which sum to 1, do not.

- **numbers:** ℓ_runner in raw ζ per unit of activation, labelled in the figure: neuron 2 +5.08, comparator 8 +3.38, comparator 7 −4.15; read by eye: comparator 1 ≈ +1.35, comparator 6 ≈ −0.2, neuron 0 ≈ −1.65, 3 ≈ +0.45, 11 ≈ −0.5, 12 ≈ −0.75, 14 ≈ −0.45, neurons 10, 13, 15 ≈ 0. Cross-check (my arithmetic): ℓ[n] |w_n| / w_4 gives the comparator coefficients of the update rule, −4.15 × 13.17 / 10.157 = −5.38 and 3.38 × 12.31 / 10.157 = 4.10.
- **basis:** From the weights (hide/plot_modes.py). Unlabelled bar heights were read by eye from the figure.
- **status:** independently verified (figure check 'ok'); by the reports' own caveat the split between comparators and wave neurons depends on the scaling of the neurons

### 7. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md (report.md §5 'The update rule' with its coefficient table (lines 431–454); report_v2.md §7 (lines 511–534); plots/index.md §1 (update_rule_level_runner.png line 27, update_rule_check.png line 31), 'Check status' (line 134) and 'Numbers' (line 172))

Every mode coordinate obeys exactly ζ(t) = λ ζ(t−1) + (ℓᵀ w[o]) x_t + Σ_{n∈{4,5,9}} (ℓᵀ W[o,n]) h_{t−1}[n] + Σ_{n∈{1,6,7,8}} ℓ[n] |w_n| [x_t − θ_n(t)]₊ + Σ_{n∈wave} ℓ[n] [−h̃_t[n]]₊, with h̃ the pre-activation and [y]₊ = max(y, 0). For the runner coordinate, in units of w_4: free evolution 0.9735; input +0.101 per unit of x_t; pulses of neurons 4, 5, 9: 1, +1.72, −0.44; comparator 1, 6, 7, 8 switched off: +1.41, −0.20, −5.38, +4.10 per unit of x_t − θ_n, which sum to −0.08 when all four are switched off by the same amount. The figure caption reads 'Comparators 7, 8 and 1 and unit 5 write the runner coordinate'; the coefficients ℓ_runner[n] of the wave-neuron clip terms are not tabulated.

- **numbers:** 0.9735; +0.101; 1; +1.72; −0.44 (figure: −0.443); +1.41; −0.20 (figure: −0.202); −5.38 (exact −5.3848; the report first had −5.39); +4.10; sum −0.08. update_rule_check.png (200,000 N(0,1) sequences × 10 steps): with all five terms the largest error for the runner coordinate is 5.3 × 10⁻¹⁴; with free evolution, input and pulses only it is 15.17 w_4 (level 0.16, clock 2.4–2.8), these three terms being exact only in the 23% of updates with no comparator switched off and no wave neuron clipped. In that sample the runner coordinate spans about −3 to +29 w_4 (read from the axis).
- **basis:** Follows from the weights by linear algebra; 'written in the review', coefficients recomputed by the lead and by one reviewer; tested on 2,000,000 one-step updates in the figure.
- **status:** independently verified; corrected later in one digit (the figure check changed the comparator-7 coefficient from −5.39 to −5.38)

### 8. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §5 'How to read it' (line 451), §5.1 (line 469), §4.3 second point (line 422); report_v2.md §7 (line 531), §7.1 (line 549), §8.2 (line 717))

An input below all thresholds enters through the input term only: per unit of input, −0.004 w_4 in the level and +0.10 w_4 in the runner coordinate, 'a tenth of what a new maximum writes'. One unit of input on a resting step adds −15.3 to the echo coordinate, +0.10 to the runner coordinate and at most 0.05 in size to any other (units of w_4).

- **numbers:** +0.101 w_4 per unit of x_t, at every step and for every input
- **basis:** From the weights. A related resampling test is not specific to the runner mode (replacing one input below S/2 changes the answer in 0.55% of cases).
- **status:** independently verified (V5 and V8 confirmed 'input = echo mode'; the coefficients were recomputed by one reviewer)

### 9. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §5, table of the four kinds of input (lines 458–465) and lines 452–453; report_v2.md §7 'Seven thresholds' table (lines 538–545) and lines 532–533)

Of the four kinds of input, only the row 'between S_{t−1} and M_{t−1} (new runner-up)' lists 'runner coordinate raised': the comparators with a threshold below x_t are off at step t and neuron 5 fires at t+1. 'A new runner-up writes through the comparators it switches off, and one step later through neuron 5's pulse', and 'a new maximum writes its excess d = x_t − θ_4 into every coordinate through neuron 4'.

- **numbers:** share of steps 1–9: input below Θ_5 53%, between Θ_5 and S_{t−1} 4%, new runner-up 21%, new maximum 21%; neuron 5 fires after 99.9% of positive new maxima and positive new runners-up and after 6.5% of inputs below the runner-up
- **basis:** Counts on N(0,1) inputs; coefficients from the weights. Note (mine): for an input between Θ_5 and S_{t−1} the table says only 'a score is written for it', although neuron 5's pulse has the coefficient +1.72 in the runner coordinate.
- **status:** independently verified in part (reviewer R4 replicated neuron 5's firing rates; the shares are not singled out in the evidence table)

### 10. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §5.3 point 2 'The stored runner-up value' (line 497; conditions line 493; point 3 line 501); report_v2.md §7.3 point 2 (line 580; conditions line 576; point 3 line 584))

For a new runner-up, S_{t−1} < x_t < θ_4, 'the runner coordinate is raised by two terms of the update rule': at step t comparator 8 adds 4.10 w_4 (x_t − θ_8) if it is off and comparator 1 adds 1.41 w_4 (x_t − θ_1); at step t+2 neuron 5's pulse adds 1.72 times its size, which is 3.1 w_4 per unit of x_t if no comparator was off and 1.3 w_4 if comparator 8 was. Measured, the coordinate rises by (5.7–6.5) w_4 (x_t − S_{t−1}) when the maximum is 1–4 steps old (θ_8 or θ_1 is then near S) and by (2.6–3.8) w_4 (x_t − S_{t−1}) when it is older and only neuron 5 acts. Θ_5 follows with a gain of 0.58–0.73 at ages 1–4 and only 0.36–0.41 at ages 5–6.

- **numbers:** 4.10; 1.41; 1.72; 3.1 and 1.3 w_4 per unit of x_t; measured rise 5.7–6.5 (maximum 1–4 steps old) and 2.6–3.8 (older) in w_4 per unit of x_t − S_{t−1}; gain of Θ_5 0.58–0.73 and 0.36–0.41. From point 3: a positive new runner-up switches off no comparator in 14% of cases, and in 53%, 65%, 59%, 43% when the maximum is 5, 6, 7, 8 steps old.
- **basis:** Sub-investigations 'arm H' and 'arm C' and lead experiment e19; the measured rises are for events at t ≤ 7 followed by two negative inputs, N(0,1) inputs.
- **status:** independently verified in part (V7 confirmed the sweep of this section; V4 and R4 confirmed that late runners-up switch off no comparator; the rise coefficients themselves are not singled out in the evidence table)

### 11. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §5.4 'Step t_r+1' and 'Step t_r+2' (lines 534–540); report_v2.md §7.4 'Step t+1' and 'Step t+2' (lines 617–627))

One step after a new maximum neurons 5 and 9 fire with h[5] ≈ 12.2 (M_new − M_old) + 10.4 M_old − 5.8 S_old⁺ and h[9] ≈ 1.56 (M_new − M_old) + 1.77 M_old − 0.43 S_old⁺, pooled over the age of the old maximum. Two steps after it, 'neuron 4's pulse has now entered every mode with coefficient 1: level, runner, clock, and the modes that hold the scores', and 'the excess d is held in the level (0.92 w_4 d), the runner coordinate (2.2 w_4 d), the clock (1.04 w_4 d at phase 36°) and the short clock (0.27 w_4 d)', where d = x_t − θ_4.

- **numbers:** runner coordinate 2.2 w_4 d two steps after a new maximum; neuron 5's pulse 12.2, 10.4, −5.8 (the last two range over 9–20 and −4 to −14 by the age of the old maximum); neuron 9's pulse 1.56, 1.77, −0.43; exact parts W[5,4] w_4 = 12.06 and W[9,4] w_4 = 1.48. These pulses enter the runner coordinate with the coefficients +1.72 and −0.44 per w_4 of pulse.
- **basis:** Sub-investigation 'arm F'; new maxima at steps 2..6 over a positive old maximum, followed by inputs below the old maximum; N(0,1) inputs. The walk-through follows only the excess d, not the M_old and S_old parts of the coordinate.
- **status:** lead only for the 2.2 w_4 d ('the mode coordinates after step t_r+2 rest on arm F alone'; listed as not replicated in report.md §10 item 17 / report_v2.md §13 item 17); the pulse sizes were replicated by reviewer R4

### 12. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §5.2 (lines 475–485) and evidence table (line 712); report_v2.md §7.2 (lines 555–565) and evidence table (line 860))

Whenever neuron 4 is silent at step t, neuron 5's pre-activation at t+1 is exactly 18.009 (x_t − Θ_5(t)) − 10.462 [x_t − θ_8]₊ − 7.813 [x_t − θ_7]₊ + 0.167 [x_t − θ_6]₊ − 0.005 [x_t − θ_1]₊ − 0.281 x_{t+1} + (wave neurons clipped at step t); this defines Θ_5(t), a linear function of h_{t−1}. In mode coordinates Θ_5 = 0.01265 ζ_runner − 0.02872 ζ_level + (the other seven modes) + (pulse terms). Three to six steps after a new maximum the first two terms give 91–95% of the variance of Θ_5 (85% and 78% at seven and eight steps), the other seven modes contribute at most 0.02 M each in the median, and one and two steps after a new maximum the pulses of neurons 4, 5, 9 add about 0.1 S and 0.4 S.

- **numbers:** 0.01265 (runner) and −0.02872 (level); 91–95%, 85%, 78% of the variance; ≤ 0.02 M per other mode; pulse terms 0.1 S and 0.4 S. My arithmetic, with ζ taken raw (not divided by w_4) and the two fitted laws: 0.01265 × 10.157 × (1.9 M + 5.5 S⁺) − 0.02872 × 10.157 × 0.936 M_{t−1} = 0.71 S⁺ + 0.24 M − 0.27 M_{t−1} ≈ 0.71 S⁺ − 0.03 M, which agrees with the measured Θ_5 of the next entry.
- **basis:** Identity from the weights (sub-investigation 'arm H'); variance shares measured on N(0,1) inputs.
- **status:** independently verified (reviewer R4 replicated the identity to 6 × 10⁻¹⁴); corrected later: 'the pulse terms in Θ_5 are not small just after a new maximum'

### 13. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §1 (line 20), §3.3 (line 166), §4 table (line 263), §5 (lines 456, 465), §5.1 (line 473), §5.2 (lines 485–489); report_v2.md §1 table (line 24), §3.3 (line 230), §7 (lines 536, 545), §7.1 (line 553), §7.2 (lines 566–572))

On data Θ_5 ≈ (0.70–0.86) S + ν M with ν between −0.07 and +0.05 (positive only two steps after a new maximum), quoted elsewhere as Θ_5 ≈ 0.75 S, and 'it does not see the clock (at most 0.037 of the gap)'. Neuron 5 then holds 18.0 [x_{t−1} − Θ_5]₊ (a larger pulse one step after a new maximum), and 'the network's boundary for low is Θ_5, not S'.

- **numbers:** 0.70–0.86; ν in [−0.07, +0.05]; ≤ 0.037 of the gap; neuron 5 fires after 0.1% of negative inputs, 51% of inputs with x/S in [0.7, 0.8), 89% for [0.8, 0.9), 99.5% for [0.9, 1); 18.01 per unit of input times U[8,5] = 3.398 gives 61.19 logits per unit; resampling an input within (0.7 S, S) changes 5.5% of answers
- **basis:** Fits and counts on N(0,1) inputs (sub-investigation 'arm H', also 'arm I'). For neuron 5 the threshold is 'a measured property of the previous input' (no exception in 2 × 10⁷ steps).
- **status:** independently verified (R4 replicated the firing rates; one slope corrected from 18.3 to 18.0)

### 14. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md (report.md §4.3 table (line 407) and line 417; report_v2.md §8.2 table (line 706) and line 716; plots/index.md §7, modes_spectrum.png (line 115) and the figure's panel b)

The table of the nine modes gives for the runner mode: what it holds, 'about w_4 (1.9 M + 5.5 S⁺)'; rms size of its piece of the final logits 9.5 (entries of the inputs of age 1 to 9, mean over them removed; all logits: 69.0); share of answers that change when the piece is deleted from h_9: 44.5%, second only to the short clock's 49.8%. 'The pieces cancel strongly ..., so the last column is an upper bound on what each mode contributes on its own.'

- **numbers:** 9.5 logits rms; 44.5% of answers (figure: 44.6% on 400,000 sequences); both are invariant under a rescaling of the neurons. Note (mine): the rms leaves out the current input's entry, where the figures in modes/ show the runner piece to be largest.
- **basis:** Measured on final states of N(0,1) sequences; the piece is deleted at t = 9 and nothing is re-run.
- **status:** independently verified (the figure check of modes_spectrum.png recomputed the plotted numbers and found none wrong)

### 15. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md (report.md §3.2 (line 148); report_v2.md §3.2 (line 203); plots/index.md §7 caption of modes_spectrum.png (line 115) and 'Conditions now stated' (line 182))

'The three slowest modes of A (level, runner, clock) are absent from Σ, and so is its echo mode', where Σ = U_o A U_o⁺ is the matrix that hands each older input's score on by one resting step. Σ's real eigenvalues 0.85 and 0.68 'have no counterpart in A'.

- **numbers:** eigenvalues of Σ: −0.93, 0.93 e^(±i 82.6°), 0.83 e^(±i 124.6°), 0.69 e^(±i 41.2°), 0.85, 0.68, 0.26; the figure counts a match when an eigenvalue of Σ is within 0.06
- **basis:** From the weights (lead experiment e10).
- **status:** independently verified (V1 confirmed the shift structure; figure check of modes_spectrum.png)

### 16. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md; 1-algzoo-second-argmax-432/mechanistic-report/plots/index.md (report.md §4.1, experiment e29 (lines 342–356); report_v2.md §4.4 'What is this feedback?' (lines 332–346); plots/index.md §5, feedback_by_mode.png (line 91) and the figure)

The feedback of the eight wave neurons other than neuron 2 into the four comparator thresholds is split into nine mode parts, and one part is removed at every step. The runner part contributes −0.031 M to a threshold on average, makes an rms difference of 0.029 M between the four thresholds, and accuracy without it is 0.712 (intact 0.953; all nine parts removed 0.550). 'The runner mode's share is about −0.04 S⁺ per threshold: one way in which the runner-up's value reaches the thresholds.'

- **numbers:** −0.031 M; 0.029 M; accuracy 0.712 without it; 0.558 with only the runner part kept (figure); 0.80 with the level, runner and clock parts kept; −0.04 S⁺ per threshold
- **basis:** Lead experiment e29, an intervention at every step; the figure repeats it on 1,000,000 new N(0,1) sequences (sizes over states with M > 0.3 and a maximum at least one step old).
- **status:** lead only ('done after the verification and not independently checked'; listed among the unreplicated results in report.md §10 item 17; the figure passed its check with a layout fix only)

### 17. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §3.5 intervention 2, last bullet (line 252) and §10 item 17 (line 769); report_v2.md §6.6 intervention 2, last bullet (line 505) and §13 item 17 (line 917))

One step before a maximum is overtaken, 'removing the runner mode leaves 22%' of cases in which the old maximum (now the runner-up) is answered, 'and 55% then answer the new maximum; putting neuron 5 back to its unperturbed value for two steps restores 72%, so most of this goes through Θ_5'.

- **numbers:** 22% correct against 99.1% unperturbed; 55% answer the new maximum; 72% after restoring neuron 5 for two steps. For comparison: level removed 30%, clock removed 1.9%.
- **basis:** Intervention h[o] → h[o] − ζ_runner r_runner at the step before the new maximum, on sequences in which the final maximum arrives at step 3–8, the old maximum is at least two steps old one step before and ends as the runner-up, and the old runner-up (above 0.2 and at least 0.1 below the old maximum) ends third: 10% of N(0,1) sequences.
- **status:** lead only in the sense of one unreplicated source: 'the restoration tests for the runner and level modes' were 'run by reviewers of the text and by nobody else' (item 17); who measured the 22% and 55% is not stated

### 18. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §6, last sub-bullet under 'Both arrived before the maximum' (line 609); report_v2.md §9 'The lead at an overtaking', last bullet (line 741))

The old maximum's lead over the old runner-up at an overtaking, K [1 − cos(42.75° D)] (M_old − S_old) with D the number of steps between the two, 'is carried mainly by the clock mode'. Scaling a mode one step earlier changes K by less than 3% for the second harmonic, the third harmonic or the alternating mode, by 10–18% for the short clock 'and the runner mode by 4–7%'.

- **numbers:** runner mode: K changes by 4–7% (K = 57.6 unscaled; clock scaled by 0, 0.5, 1.5 gives K = −7.8, 27.6, 73.2; level at factor 0 gives 12.7)
- **basis:** Intervention plus fit (lead experiment e14, verifier V6), overtakings in which the old maximum is at least two steps old; the factors used for the runner mode are not stated.
- **status:** independently verified (V6 'confirmed with corrections', among them 'carried by the clock mode')

### 19. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §3.5 intervention 1 (line 238); report_v2.md §6.6 intervention 1 (line 491))

While a maximum stands, removing the comparators' share of the clock pattern makes the network answer the maximum in 94–100% of sequences; 'removing their share of the level mode gives the maximum in up to 0.43, and of any other mode in at most 0.2'. The runner mode is one of the other modes; no number of its own is given.

- **numbers:** at most 0.2 for any mode other than clock and level
- **basis:** Intervention on sequences with a final runner-up above 0.2 and a final gap above 0.2 (70% of N(0,1) sequences).
- **status:** independently verified (the share tests were added by verifier V3)

### 20. 1-algzoo-second-argmax-432/modes/report.md (section 'What each mode puts on the logits' (lines 35–50) and the runner panels of mode_readouts.png and mode_readouts_no9.png)

The text defines the two plotted vectors, U[:,o] r_m (solid) and U[:,o] W_hh[o,o] r_m = λ_m U[:,o] r_m (dotted), and gives no numbers or reading. In the runner panel the vector is small and positive on the entries with index 0–8 and large and negative on index 9, the entry of the current input (index = 9 − age).

- **numbers:** read by eye, per unit of raw ζ_runner: about +0.01, +0.03, +0.06, +0.08, +0.05, +0.11, +0.12, +0.11, +0.05 for indices 0..8 and about −0.79 for index 9. My arithmetic with the fitted law: about −44 logits per unit of S⁺ and −15 per unit of M on the current input's entry.
- **basis:** From the weights only (modes/hide/plot_mode_readouts.py); values read by eye from the figures.
- **status:** lead only (modes/report.md mentions no independent check)

### 21. 1-algzoo-second-argmax-432/modes/report.md (section 'Size of each mode's piece over inputs' (lines 52–62) and the runner panel of mode_norm_hist.png)

Histogram over inputs of the Euclidean norm of U[:,o] W_hh[o,o] p_m(h_9), where p_m is the mode's part of the final state (ζ_m r_m for a real mode). For the runner mode the median norm is 61.4 over all ten indices and 17.6 with index 9 left out; the numbers are in the figure legend, the text gives none.

- **numbers:** medians 61.4 (indices 0–9) and 17.6 (indices 0–8); for the level mode 32.4 and 18.1
- **basis:** 200,000 iid N(0,1) sequences, final state (modes/hide/plot_mode_norm_hist.py).
- **status:** lead only (no independent check mentioned)

### 22. 1-algzoo-second-argmax-432/modes/report.md (section 'Distribution of the mode coordinates at the last step' (lines 64–75) and the runner panel of zeta_hist.png)

The figure shows the distribution of ζ_runner(9) ‖r_runner‖, which for a real mode is the signed length of the mode's part of the state. For the runner mode the histogram has a single peak and is almost entirely positive; the text gives the length ‖r_runner‖ = 0.34 and no reading.

- **numbers:** ‖r_runner‖ = 0.34; read by eye: peak near 25, 0.5% and 99.5% quantiles about −1 and 62, so raw ζ_runner(9) peaks near 74 ≈ 7.2 w_4 (my conversion)
- **basis:** 1,000,000 iid N(0,1) sequences (modes/hide/plot_zeta_hist.py); values read by eye from the figure.
- **status:** lead only (no independent check mentioned)

### 23. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §8 'Two things the hypothesis does not say' item 2 (line 676), §4.2 point 2 (line 396); report_v2.md §11 item 2 (line 824), §8.1 point 2 (line 695))

'A runner-up that arrived after the maximum has no circle of its own. Its position is a bump in the scores, written by neuron 5 into several modes at once (second and third harmonic, alternating, short clock).' The wave neurons carry 'a second wave, of size about S, whose phase follows the runner-up's age', which is 'the sum of the modes that carry the runner-up's written score, not a second clock'. So in these reports the runner mode stands for the runner-up's value only, and its position is assigned to other modes.

- **numbers:** fits with the modes' own eigenvalues: median R² at least 0.998; coherence with the runner-up's age 0.70 for the short clock against 0.18 for the main clock (the user's earlier check, quoted there)
- **basis:** Sub-investigation 'arm H': fits in a controlled example.
- **status:** lead only ('a late runner-up's written score turns in each mode at that mode's rate': arm H, 'not replicated')

### 24. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §7 'Unit 4's threshold sags' (line 629); report_v2.md §10 'Neuron 4's threshold sags' (line 767))

'The slow part of θ_4 is only 0.82 M + 0.16 S⁺, and its clock term (0.16 of the clock radius) is negative at those ages.' 'Slow part' is not defined; if it means the contribution of the level and runner modes (called 'the two slow modes' in §3.5 / §6.6), the 0.16 S⁺ would be the runner coordinate's share in neuron 4's threshold.

- **numbers:** 0.82 M + 0.16 S⁺; clock term 0.16 of the clock radius
- **basis:** Error analysis of sub-investigation 'arm I' (with 'arm B'); the attribution to the runner mode is my reading, not a statement of the source.
- **status:** unknown

### 25. 1-algzoo-second-argmax-432/mechanistic-report/report.md; 1-algzoo-second-argmax-432/mechanistic-report/report_v2.md (report.md §10 'Remaining uncertainties' (items 7, 14, 15, 17; lines 756–769) and §9 evidence table; report_v2.md §13 (lines 904–917) and §12)

Neither list of remaining uncertainties has an item about the runner mode itself. Left open by these files: what explains the 11% of variance outside the law 1.9 M + 5.5 S⁺; whether the coordinate follows S_t or S_{t−1} (and M_t or M_{t−1}); how it is rewritten when a new maximum turns the old maximum into the runner-up (only '2.2 w_4 d' is given); and the sizes of the wave-neuron clip terms of its update rule. General caveats that apply to it: the modes belong to a gate pattern that holds in 10% of states (item 7), editing a mode coordinate can leave the data manifold (item 14), and how much of a coordinate sits on the comparators depends on the scaling of the neurons (item 15).

- **numbers:** My arithmetic, not in the files: with the update-rule coefficients c = (+1.41, −0.20, −5.38, +4.10) for comparators 1, 6, 7, 8 and the threshold positions f of report.md §4.1 (0 = runner-up, 1 = maximum), a new maximum that switches off all four writes −Σ c_n f_n times the old gap M_{t−1} − S_{t−1} at that step: about +4.5, +4.5, +5.3, +3.7, +0.4, −2.8, −4.2, −3.1, −0.3 w_4 for an old maximum 1..9 steps old.
- **basis:** Absence of statements in the four files; the arithmetic combines two tables of report.md and was not run as code.
- **status:** open question
