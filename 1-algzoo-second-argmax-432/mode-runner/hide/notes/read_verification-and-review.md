# read_verification-and-review

## Summary

Across these files the runner coordinate (eigenvalue 0.9735) is a slow coordinate that holds a mix of maximum and runner-up, ζ_runner(t) ≈ w₄(1.9 M_t + 5.5 S_t⁺) for maxima at least two steps old (three independent recomputations: N2 1.86/5.57, sceptic 1.89/5.52, V5 raw per age 1.7–2.0 and 4.8–6.0), which replaced the first draft's unsourced "2M + 5S" and its wording "S, held in a second slow mode"; the first draft's "holds the runner-up's value" survives only for Θ₅, where the level term cancels the M part (0.72 S − 0.03 M). The fit is the main caveat for the planned experiment: uncentred R² is 0.98, but centred R² is 0.89 in raw units and 0.72–0.79 after dividing by M, per age of the maximum 0.78–0.96 (0.84 one step after a new maximum, where the M coefficient is 0.9, and 0.78–0.81 at ages 6–9), and no file says what the remaining 20–30% depends on. No file tests S_{t−1}, M_{t−1} against S_t, M_t for this coordinate: all fits use same-step values and leave out the step of a new maximum, although V5 showed the level lags one step and the exact update rule (reader R, recomputed by the figure maker and checker: λ 0.9735, input +0.101 w₄, unit 4 +1, unit 5 +1.72, unit 9 −0.44, cut comparators 1, 6, 7, 8 +1.41, −0.20, −5.38, +4.10 w₄) implies writes that arrive one step (unit 4) and two steps (units 5, 9) after the input. Statements on how it is written are in tension: arm F says comparator clipping at a new maximum rewrites it from S₀ to M₀ and that it holds 2.2 w₄ per unit of new excess two steps later (arm F only), reader R says the four comparator terms sum to −0.08 w₄ so a new maximum writes through unit 4 only (true only for equal excesses, per the figure checker), V3's raw output shows that zeroing the comparators changes the coordinate by a factor 1.83 … 0.68 depending on the maximum's age, and arm H says a new runner-up adds 5.7–6.5 w₄(x_t − S) at max ages 1–4 but only 2.6–3.8 later, which does not fit a fixed coefficient 5.5 on S. What reads it: Θ₅ = 0.01265 ζ_runner − 0.02872 ζ_level + other modes + pulse terms (exact; R4, N2), where R4 corrected "+ small": the two modes give 77% of var(Θ₅) pooled (0.22 two steps after a new maximum, 0.91–0.95 at ages 3–6, 0.85 and 0.78 at ages 7–8), the pulses add about 0.4 S at age 2, and the M coefficient is +0.05 there; also θ₄ (0.0353 per unit of ζ/w₄, arm B), the comparator thresholds through the wave units (accuracy 0.712 without that part; e29, replicated) and logit 9 (readout −0.78 per unit coordinate against at most 0.12 at positions 0–8, so "seen by the readout 0.11" holds only for positions 0–8, V5). Interventions: deleting its piece from h₉ changes 44.5% of answers (V5 warns this is an upper bound because pieces cancel), removing it one step before an overtaking leaves 22% correct with 55% answering the new maximum (V3, V8, sceptic), which V3 reads as "a second contributor to the promotion" and the sceptic as "about two thirds through unit 5's threshold" (unit 5 restored: 72%, but his own wave-unit control also restores 73%, undiscussed), and removing it while the maximum stands leaves 44–65% correct (V3 raw output only). Eigenvectors: r_runner has mixed signs (negative on wave neurons 0, 10, 11, 12, 14 and weakly 15, positive on neuron 2, the comparators, 3 and 13; |r_runner| = 0.076 |r_level|), arm D's "6–10 per unit of S" was corrected for neuron 15 (N3, R), and N3's own measured slopes for the comparators are negative although the vector is positive there (undiscussed); ℓ_runner has 51% of its squared norm on the comparators and 43% on neuron 2 in raw units, which V5 showed is scale-dependent (0.05–0.51), while on data the wave neurons alone give the coordinate with share 0.80–0.86. Further numeric disagreements: the arm digest gives the M coefficient as 2.9 → 1.55 (arm D) or no M term at all ("≈ 6KS", arm H) against 1.7–2.0; Θ₅/S is quoted as 0.75, 0.70–0.86, 0.8 (arm I) and medians 0.66–0.81 by age (R4); the comparator-7 coefficient −5.39 is a double rounding of −5.3848. Files with no statement about the mode: v_V2_scores.md, v_V4_core.md and v_V7_units.md; claims_for_verification.md mentions it only in M1, M2 and M4 (no claim on its law), and rev_N1 only repeats that Σ lacks the 0.9735 eigenvalue. Several entries come from verifiers' raw output files that their notes do not discuss (V5 per-age fit and group shares, V3 a3/a6, V6 a6), and all paths are relative to c:\Users\linda\VS Code Workspace\AI interpred models.

## Statements

### 1. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/claims_for_verification.md (Bundle V5, claim M1. Same number in v_V5_modes.md (M1 verdict), v_V8_codereview.md (modes.py verdict), v_V1_tape.md (T1), integration_round1.md line 79, report_v1_before_verification.md section 4.3 table and section 8(b), plots_check_results.md (modes_spectrum.png), hide/v_V5_modes/v5_a_exact.txt lines 4 and 16-20, hide/v_V3_interventions/i0_sanity.txt line 5)

The resting map A = W[o,o] has a second real eigenvalue near 1; modes.py names this mode 'runner'. Its coordinate is ζ_runner = ℓ_runner·h[o] with ℓ_runner·W[o,4] = 1 and ℓ_runner·r_runner = 1. The first draft uses it in the hypothesis verdict: 'A has two real eigenvalues near 1: 1.0099 and 0.9735'.

- **numbers:** λ_runner = 0.973486 (printed 0.9735); |A r − λ r| ≤ 6e−15, |ℓ A − λ ℓ| ≤ 1.4e−14
- **basis:** weights only; separate eig calls by verifiers V5, V8, V3 and by the figure maker and checker
- **status:** independently verified

### 2. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/report_v1_before_verification.md (section 1 item (2) (line 16); section 4.1 'Measured laws of the three hidden numbers' (line 167); section 4.3 table (line 185))

First draft: 'The second-largest so far, S, held in a second slow mode. It sets the threshold of unit 5, Θ₅ ≈ 0.75 S', and ζ_runner ≈ w₄ (2M + 5S). The mode table adds 'read from (left vector): unit 2 and comparators' and 'seen by the readout: 0.11'.

- **numbers:** ζ_runner ≈ 10.157 (2M + 5S); Θ₅ ≈ 0.75 S
- **basis:** lead's rounded summary of arms D and H, no script named; the law is not among the 33 claims of claims_for_verification.md (M5 is the clock, M6 the level)
- **status:** corrected later (rev_N2: 'unsourced as written; no verifier number', recomputed 1.86 M + 5.57 S⁺; rev_S: 1.9 M + 5.5 S⁺; rev_R_reader asked for 'second linear coordinate of the state'; V5 corrected 'seen by the readout')

### 3. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/report_v1_before_verification.md (section 5.2 (line 230); section 11 new item 5 (line 427); section 9 table rows (lines 376-377))

'This is the job of the runner mode: it holds the runner-up's value as the threshold of unit 5.' Listed as a new result: 'The runner mode as the threshold of unit 5, and the absence of a second clock.' The evidence table names arm H as source and arm I (θ₅ ≈ 0.8 S⁺ − 0.05 M) as the independent check.

- **numbers:** arm I: θ₅ ≈ 0.8 S⁺ − 0.05 M
- **basis:** arm H (identity from the weights plus regression), arm I (regression), N(0,1) inputs
- **status:** corrected later (rev_R4: the remainder of Θ₅ is pulse terms and is not small soon after a new maximum; rev_S: the causal reading is 'about two thirds right'; rev_N2: the coordinate itself is 1.9 M + 5.6 S⁺, and Θ₅ is close to 0.72 S only because the level term cancels the M part)

### 4. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm D, line 74 (centre) and line 82 (impulse plane); repeated in report_v1_before_verification.md section 8, 'The centre is set by M' (line 329))

centre ≈ w₄ [ℓ M r_level + (r_0 M + r_1 S) r_runner] with ℓ = 0.90–1.01, r_0 = 2.9 → 1.55 for max age 2 → 9, r_1 ≈ 5.2 (the first draft rounds to ℓ ≈ 0.93, r_0 ≈ 2, r_1 ≈ 5). For the impulse x = (1, 0, …, 0): 'the centre is the level mode (runner −8%)'.

- **numbers:** r_0 = 2.9 → 1.55; r_1 ≈ 5.2
- **basis:** arm D (geometry): mean state per age of the maximum fitted on M and S, N(0,1) inputs; impulse run
- **status:** unknown (arm D only; rev_N2 summarises the arms as '(0.9–2.0) M + (4.9–6.4) S' and its own by-age recomputation gives 1.7–2.0 for the M coefficient at ages 2–9, so r_0 = 2.9 at age 2 is not reproduced)

### 5. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm H, line 33)

'Position of a runner-up that arrived after the max is carried by h3 (largest at ages 2–4), short (ages ≥ 3), h2; the runner mode (≈ 6KS) is position-blind except −0.78 at position 9.' (K = w₄ = 10.157)

- **numbers:** ζ_runner ≈ 6 w₄ S; readout −0.78 per unit coordinate at position 9
- **basis:** arm H (runner-up events), N(0,1) inputs and controlled sequences
- **status:** unknown (arm H only; no M term is given, unlike every later fit; the −0.78 agrees with the lead's e07 output as re-run by V8)

### 6. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_N2_sections4to5.md (Summary ('Numbers with no source in the notes, computed here') and nit on section 4.1 (lines 21, 163-167); script hide/rev2_N2/n2_sampled.py lines 82-86 (no saved output))

ζ_runner/w₄ = 1.86 M + 5.57 S⁺ for maxima at least 2 steps old, 'so 2M + 5S is a little off'; by age of the maximum 2..9: (1.7–2.0) M + (4.9–6.0) S⁺, and 0.9 M + 5.6 S⁺ at age 1. With the Θ₅ formula, 2M + 5S would give Θ₅ = 0.64 S − 0.02 M, while 1.9M + 5.6S gives 0.72 S − 0.03 M, 'which is what 5.2 reports'.

- **numbers:** 1.86 M + 5.57 S⁺; centred R² 0.89 (raw coordinate, not divided by M)
- **basis:** reviewer N2's own script: 2 × 300k N(0,1) sequences (seeds 9201–9202), states with max age a₁ ≥ 2 and S_t > 0.05, least squares without intercept on (M_t, max(S_t, 0)) of the same step; by-age fits use S_t > 0.05
- **status:** independently verified (rev_S s2_checks and V5's raw per-age fits give the same coefficients)

### 7. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_S_sceptic.md (Summary, 'Checks that support the report' (line 21); hide/rev2_S/s2_checks.py section 8 and s2_checks_out.txt lines 62-64)

'The runner coordinate is about w₄(1.9 M + 5.5 S⁺)'. The printed fit also shows how much is left: the uncentred R² is 0.979, but after dividing by M the centred R² is only 0.72–0.79.

- **numbers:** S > 0.05: 1.86 M + 5.57 S⁺, uncentred R² 0.979, centred R² of ζ/(w₄M) 0.720; all S with S⁺: 1.89 M + 5.52 S⁺, 0.979, 0.792
- **basis:** sceptic's script: 1M N(0,1) sequences (seed 9201), all states with a₁ ≥ 2 and M_t > 0.05, least squares without intercept on (M_t, S_t⁺) of the same step
- **status:** independently verified (coefficients agree with rev_N2); the 21–28% of scale-free variance left over is not commented on anywhere

### 8. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V5_modes/v5_g_harmonics_margin.txt (part G1, lines 15-24 (script v5_g_harmonics_margin.py; v_V5_modes.md mentions this fit only for h2, h3, alt, short))

Per age a₁ of the maximum: ζ_runner/w₄ ≈ α(a₁)(M − S) + β(a₁) S. α = 0.889, 1.969, 1.878, 1.821, 1.683, 1.701, 1.758, 1.758, 1.728 and β = 6.514, 7.528, 7.660, 7.808, 7.587, 7.211, 6.902, 6.720, 6.572 for a₁ = 1..9.

- **numbers:** uncentred / centred R² for a₁ = 1..9: 0.956/0.835, 0.984/0.924, 0.987/0.935, 0.992/0.958, 0.982/0.902, 0.964/0.813, 0.959/0.776, 0.964/0.790, 0.970/0.814; as α M + (β − α) S the S coefficient is 5.63, 5.56, 5.78, 5.99, 5.90, 5.51, 5.14, 4.96, 4.84 (subtraction done here)
- **basis:** verifier V5's own code: 2 × 200k N(0,1) sequences (seeds 5050, 5051), states with S_t > 0.05 pooled over t and over the runner-up's age, no intercept, same-step M_t and S_t; centred R² is of the raw coordinate
- **status:** unknown (verifier's raw output, not discussed in the note; it agrees with rev_N2's by-age numbers)

### 9. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/plots_check_results.md (plot_modes.py, mode_patterns.png checks (6) and checker remark (lines 240, 260); plot_update_rule.py, update_rule_check.png (line 472). Also hide/v_V5_modes/v5_d_readout_on_data.txt line 6, v5_g_harmonics_margin.txt line 15, hide/v_V3_interventions/a4_clock_attacks.txt line 47)

Size of the coordinate: rms |ζ_runner|/w₄ over final states is 8.60 (level 1.50, clock 0.74). Over states with a₁ ≥ 1 and S > 0.05 it is 7.83; one step before an overtaking the median is 5.56 w₄ M₀; values reach 28.8 w₄.

- **numbers:** 8.593 (V5), 8.60 (figure maker and checker); 7.827; 5.556; max 28.8
- **basis:** N(0,1) samples of 400k sequences (V5, seeds 5020–5021), figure maker and checker with other seeds; the 5.556 is for V3's selection I2 (old maximum at least two steps old, S₀ > 0.2, M₀ − S₀ > 0.1)
- **status:** independently verified

### 10. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm F, line 9; first draft section 5.4 'Step s+2' (report_v1_before_verification.md line 272, where the runner's value is left out); rev_S_sceptic.md issue on section 5.4 (lines 88-92); rev_N3_sections6to12.md issue on section 9 (lines 69-73))

'Two steps after a record the new gap is held only in level (0.92 w₄), runner (2.2 w₄) and clock (1.04 w₄ at 36°)'. The sceptic adds that arm F's sentence ends '(37% in short)', i.e. the short clock also holds 0.27 w₄ per unit of new excess.

- **numbers:** ζ_runner gains 2.2 w₄ per unit of the new maximum's excess, two steps after it
- **basis:** arm F (new-maximum event), N(0,1); arm F's conditions for these steps are new maxima at steps 2..6 followed by inputs below the old maximum (as described by rev_R4)
- **status:** unknown (arm F only; rev_N3: 'the mode coordinates after s+2 rest on arm F alone', R4 did not replicate them)

### 11. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm F, line 11)

'Comparator clipping at the record erases the old clock (5–31% left) and rewrites the runner mode from S_0 to M_0.'

- **numbers:** none for the runner part
- **basis:** arm F, N(0,1); stated in the digest without the numbers behind it
- **status:** unknown (arm F only; compare the reader's 'a new maximum writes through unit 4 only' and V3's raw numbers on what zeroing the comparators does to the coordinate)

### 12. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V3_interventions/a3_wipe_vs_clock.txt (lines 37-44, 'what the wipe does to the mode coordinates')

Setting the four comparators to zero at a step where the maximum is k steps old changes ζ_runner of that state by a factor that depends on k: it rises at k = 1–4, is unchanged at k = 5 and falls at k = 6. So the comparators' own share of the coordinate changes sign with the age of the maximum.

- **numbers:** median |ζ after| / |ζ before| = 1.83, 1.56, 1.58, 1.37, 1.05, 0.68 for k = 1..6; median |change| / (w₄ (M − S)) = 5.50, 5.61, 5.92, 4.16, 0.79, 3.59
- **basis:** verifier V3's own code, seeds 5540–5541, 557,178 sequences of selection I1 (final runner-up > 0.2, final gap > 0.2), states at t₀ = p_M + k ≤ 7, N(0,1)
- **status:** unknown (verifier's raw output, not discussed in v_V3_interventions.md)

### 13. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V5_modes.md (Summary point 1 (line 9) and objection 'Level … centre of the orbit' (line 76); raw table hide/v_V5_modes/v5_f_level_centre.txt lines 51-69; rev_R_reader.md issue on section 8 (lines 140-144))

The level is the centre of the orbit only roughly on data: 'the level piece leaves 41–60% of the centre's norm, mostly runner and echo pieces'; after level and runner pieces 0.28 / 0.16 / 0.17 are left. The runner piece of the centre grows as the gap closes. The reader adds that |r_runner| = 0.076 |r_level|, so the runner term has about 0.08 (2 + 5 S/M) of the level term's norm: 0.16 at S = 0, 0.57 at S = M.

- **numbers:** impulse: runner piece 7.7 against level piece 42.7; data, relative gap > 0.6 / 0.3–0.6 / < 0.3: runner piece 8.99 / 16.10 / 21.70 per unit M against level 42.69 / 41.62 / 41.14; residual after the level piece 0.413 / 0.481 / 0.602 of |centre|
- **basis:** V5: seeds 5040–5041, 2 × 200k N(0,1) sequences, centre = mean of h[o]/M per max age 1..8 (M > 0.3) averaged over ages, split into mode pieces; reader R: weights only (hide/rev2_R/rewrite_checks.py)
- **status:** unknown (V5's own finding, consistent with the law 1.9 M + 5.5 S⁺ and with the reader's norm ratio; not re-run by anyone)

### 14. 1-algzoo-second-argmax-432/mechanistic-report/hide/rev2_N3/n3_checks_out.txt (part C, lines 39-66 (script n3_checks.py lines 86-106); discussed in rev_N3_sections6to12.md issue on section 8 (lines 45-49) and rev_R_reader.md summary and issue on section 8 (lines 5, 143); original claim in integration_round1.md line 74)

r_runner has mixed signs. Arm D: 'it lowers the centre of units 0, 10, 11, 12, 14, 15 by 6–10 per unit of S and raises unit 2 and the comparators'. N3 and R: wrong for unit 15 (predicted −1.7) and units 3 and 13 are raised too; suggested text 'units 0, 10, 11, 12, 14 by 5–10 per unit of S (unit 15 by 2–5)'.

- **numbers:** r_runner on units 0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15: −0.165, +0.054, +0.091, +0.035, +0.044, +0.051, +0.043, −0.113, −0.128, −0.149, +0.034, −0.116, −0.032; |r_runner| = 0.336 (|r_level| = 4.40); predicted shift w₄·5.2·r: −8.7, +2.9, +4.8, +1.8, +2.3, +2.7, +2.3, −6.0, −6.8, −7.9, +1.8, −6.1, −1.7; measured slope of the centre per unit S: −10.4, −6.9, +3.5, +0.6, −8.1, −9.8, −7.0, −5.3, −5.9, −8.7, −0.7, −5.6, −3.7; cos(r_level, r_runner) = 0.565 (v5_i_global_models.txt)
- **basis:** weights (modes.py gauge) plus 400k N(0,1) sequences (seed 7200): mean of h_u/M over max ages 2..9 in bins of S⁺/M (≤ 0.1, 0.45–0.55, 0.85–0.95), M > 0.3
- **status:** corrected later (by rev_N3 and rev_R_reader). Not discussed: the measured slopes of comparators 1, 6, 7, 8 are negative although the vector's entries there are positive

### 15. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V5_modes.md (M2 verdict and objection 'Gauge and per-unit scale' (lines 28-29, 53-55), Summary point 5; claims_for_verification.md M2; v_V8_codereview.md modes.py verdict (line 36); hide/v_V5_modes/v5_a_exact.txt lines 46, 56, 139 and v5_e_normalisation.txt line 23; plots_check_results.md mode_patterns.png (lines 240, 260))

ℓ_runner has 50.6% of its squared norm on the comparators and 42.7% on unit 2 (its largest entry), in raw units. V5: this fraction is 'not robust' (it depends on how the units are scaled). The figure checker: the panel title 'runner ℓ on unit 2 and comparators 7, 8' 'holds in this scaling of the units only'.

- **numbers:** comparator share 0.5055 raw (L1: 0.496); 0.438 unit-rms, 0.496 unit-std, 0.047 unit-norm readout columns, 0.321 random rescaling; V8: 0.428 rms; ℓ[k]·g_k/w₄ on comparators 1, 6, 7, 8 = +1.409, −0.202, −5.385, +4.098; eigenvalue condition number 2.6 raw, 4.0 rms
- **basis:** weights only; rescalings by V5 (seeds 5002, 5030) and V8
- **status:** independently verified (numbers); the first draft's reading 'read from unit 2 and comparators' is corrected later by V5 as scale-dependent

### 16. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V5_modes/v5_e_normalisation.txt (lines 35-39 ('scale-invariant replacement, measured on data'))

On data the wave units alone give most of ζ_runner and the comparators alone give none of it: share = 1 − Σ|ζ − ζ_G|²/Σ|ζ|² is 0.80 for the wave units, 0.25 for unit 2 alone and −0.53 for the comparators.

- **numbers:** all states: comparators −0.533, wave units 0.800, unit 2 alone 0.253; states with a₁ ≥ 2 and S > 0.05: −0.412, 0.861, 0.502
- **basis:** verifier V5, seed 5030, 200k N(0,1) sequences, all states t = 0..9; ζ_G = sum over the group G of ℓ_i h_i
- **status:** unknown (verifier's raw output; the note only says the runner's M2 fraction is not robust)

### 17. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm H, line 34; report_v1_before_verification.md section 5.1 (line 218); v_V5_modes.md M1 comment (line 24); hide/v_V5_modes/v5_a_exact.txt line 35; rev_N2_sections4to5.md minor issue on section 5.1 (lines 79-83); rev_R_reader.md line 31; plots_check_results.md line 466)

'Low inputs are not perfectly traceless: every all-on input adds 1.026 x_t to the runner coordinate (shifts Θ₅ by 0.013 x_t) and −0.0447 x_t to the level.' The first draft calls this 'a tenth of what a new maximum writes'. N2: the two leaks have opposite signs, and 1.026 and 0.10 are the same number in two units.

- **numbers:** ℓ_runner·w[o] = +1.02636 per unit of x_t = +0.1010 w₄; Θ₅ shift 0.013 x_t
- **basis:** weights only (exact on a step with all 13 non-pulse units on)
- **status:** independently verified (arm H, V5, N2, reader R, figure maker and checker)

### 18. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_R_reader.md (issue on section 5 intro / 5.3 (lines 25-32), script hide/rev2_R/rewrite_checks.py part (c); recomputed in plots_check_results.md, plot_update_rule.py: maker notes (line 436), update_rule_level_runner.png (lines 462-466, 482-486), update_rule_check.png (lines 468-472, 488-492), and plot_modes.py (lines 218, 240))

Exact one-step rule for every mode coordinate: ζ_m(t) = λ_m ζ_m(t−1) + (ℓ_m·w_o) x_t + Σ_{u∈{4,5,9}} (ℓ_m·W[o,u]) h_{t−1}[u] + Σ_{k∈{1,6,7,8}} ℓ_m[k] g_k [x_t − θ_k(t)]₊ + Σ_{u∈wave} ℓ_m[u] [−a_t[u]]₊ (a_t = pre-activation). Figure caption: 'Comparators 7, 8, 1 and unit 5 write the runner coordinate; the four comparator terms sum to −0.08.'

- **numbers:** runner row: λ = 0.9735; input +0.1010 w₄ per unit x_t; unit 4: 1 (gauge); unit 5: +1.7232 per unit activation; unit 9: −0.4428; comparators 1, 6, 7, 8 off: +1.4092, −0.2024, −5.3848, +4.0985 w₄ per unit of x_t − θ_k; their sum −0.0795. Check on 2,000,000 updates: largest error 5.3e−14 w₄; the first three terms alone are exact on 22.6% of updates and otherwise off by up to 15.2 w₄
- **basis:** weights only for the coefficients (reader R: 'nobody else has checked them'); later recomputed by the figure maker and the checker with their own code, and tested on 200k N(0,1) sequences (seed 20261120)
- **status:** independently verified; one entry corrected later (figure maker and checker: the report's −5.39 for comparator 7 is a double rounding of −5.3848, correctly −5.38)

### 19. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_R_reader.md (issue on section 5 intro / 5.3, lines 31-32; caveat in plots_check_results.md, update_rule_clock.png checker remark (line 480))

'The runner coordinate is raised by two terms. At step t a cut comparator 8 adds 4.10 w₄ (x_t − θ_8) and a cut comparator 1 adds 1.41 w₄ (x_t − θ_1). At step t+2 unit 5's pulse adds 1.72 h_{t+1}[5], which is 3.06 w₄ per unit of x_t if no comparator was cut and 1.28 w₄ if comparator 8 was.' Also: 'A cut of all four comparators sums to −0.08 w₄ (runner) …, so a new maximum writes through unit 4 only.'

- **numbers:** +4.10, +1.41 w₄ per unit excess over θ_8, θ_1; unit 5 route 3.06 or 1.28 w₄ per unit of x_t, arriving two steps after the input; sum of four comparator terms −0.08 w₄
- **basis:** reader R's reading of the weight-derived coefficients; no data
- **status:** unknown (reading by one reviewer). The figure checker states the condition for the cancellation: all four comparators off by the same x_t − θ_k, which does not hold when the thresholds differ; this is in tension with arm F's 'rewrites the runner mode from S_0 to M_0'

### 20. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm H, line 26; report_v1_before_verification.md section 5.3 point 2 'The stored runner-up value' (line 241); condition added in rev_N2_sections4to5.md moderate issue on section 5.3 (line 40))

'A new runner-up writes +5.7..6.5 K(x_t − S) into the runner mode at max ages 1–4 (2.6..3.8 later)'; 'Θ₅ follows a new runner-up with gain 0.58–0.73 at ages 1–4 and 0.36–0.41 at ages 5–6.' N2: 'The mode-runner and clock numbers … are likewise for events followed by two negative inputs.'

- **numbers:** rise of ζ_runner: (5.7–6.5) w₄ (x_t − S) at max ages 1–4, (2.6–3.8) w₄ (x_t − S) at older ages; gain of Θ₅ 0.58–0.73 and 0.36–0.41
- **basis:** arm H, N(0,1), new-runner-up events followed by two negative inputs (per rev_N2)
- **status:** unknown (arm H only; the sizes are consistent with the reader's exact coefficients, 4.10 + 1.28 with comparator 8 cut and 3.06 through unit 5 alone). It conflicts with a fixed coefficient 5.5 on S in the law

### 21. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/plots_check_results.md (plot_update_rule.py, maker notes, 'Not made, could be a fourth figure' (line 450))

Rms size of each term of the runner update on data, in units of w₄, in the order free evolution, input, pulses, comparators off, clips.

- **numbers:** runner: 5.44, 0.10, 1.19, 1.03, 0.29 (level: 1.065, 0.004, 0.419, 0.008, 0.008; clock: 0.646, 0.011, 0.424, 0.232, 0.032)
- **basis:** figure maker's cache (rms_terms) from 200k N(0,1) sequences; not plotted, not mentioned by the checker
- **status:** unknown (figure maker only)

### 22. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_R4_replicate.md (claim 2 (line 11) and nit on section 5.2 (lines 55-59); hide/rev_R4_replicate/r02_unit5_out.txt lines 1-20; original in integration_round1.md Arm H lines 23-24 and report_v1_before_verification.md section 5.2; rev_N2_sections4to5.md line 9 and minor issue on 5.2 (lines 133-137); rev_R_reader.md issue on section 5.2 (lines 84-88))

Unit 5's pre-activation: a₅(t+1) = w₅ x_{t+1} + 18.009 (x_t − Θ₅(t)) − 10.462 [x_t − θ_8]₊ − 7.813 [x_t − θ_7]₊ + 0.167 [x_t − θ_6]₊ − 0.005 [x_t − θ_1]₊ + wave-unit clips, with Θ₅ = 0.01265 ζ_runner − 0.02872 ζ_level + (other seven modes) + (pulse terms), the coordinates being those of h_{t−1}. Θ₅ does not see the clock (at most 0.037 of the gap).

- **numbers:** coefficients per unit coordinate of h_{t−1}: runner +0.01265, level −0.02872, clock 0.00365 (2|·|), h2 0.00958, alt −0.00171, h3 0.01132, short 0.00751, trans −0.00509, echo +0.00001; for the pre-input state A h_{t−1}: runner +0.01299, level −0.02844; w₅ = −0.2813; identity error 5.7e−14 on 3.6M steps
- **basis:** weights; identity checked by R4 on 3 × 400k N(0,1) sequences (seeds 7031–7033); N2 recomputed the coefficients (hide/rev2_N2/n2_weights.py)
- **status:** independently verified (arm H, R4, N2); 'exactly' corrected later (R4, N2, reader: the report's version omitted the comparator-1 and -6 terms, the other seven modes and the pulse terms)

### 23. 1-algzoo-second-argmax-432/mechanistic-report/hide/rev_R4_replicate/r02_unit5_out.txt (lines 21-50; rev_R4_replicate.md minor issue on section 5.2 (lines 49-53); earlier values in integration_round1.md Arm H line 24 and Arm A line 102; rev_N2_sections4to5.md nit on the sweep (lines 169-173))

On data Θ₅(t) ≈ b_S S_{t−1} + b_M M_{t−1}. Arm H gave (0.70–0.86) S − (0.01–0.07) M and the rule 'unit 5 on iff x_t > 0.75 S'; R4 confirms the S coefficient but finds the M coefficient 'between −0.07 and +0.05 (positive only two steps after a new maximum)'.

- **numbers:** by age of the maximum 1..8: b_S = 0.793, 0.695, 0.797, 0.815, 0.855, 0.827, 0.744, 0.695; b_M = −0.071, +0.053, −0.011, −0.035, −0.050, −0.065, −0.035, −0.013; centred R² 0.889, 0.927, 0.965, 0.972, 0.977, 0.943, 0.882, 0.804; median Θ₅/S 0.663, 0.814, 0.770, 0.751, 0.751, 0.715, 0.699, 0.683 (r08); median Θ₅/M 0.44; P(unit 5 fires) = 0.09%, 18%, 51%, 89%, 99.5% for x/S < 0, [0.6,0.7), [0.7,0.8), [0.8,0.9), [0.9,1); rule 'x_t > 0.75 S' right in 97.4% (arm H), 0.9832 (arm A), rule with the state's own Θ₅ 0.9897; controlled sweep: unit 5 switches on at v = 0.296 for S = 0.5
- **basis:** R4: 3 × 400k N(0,1) sequences, steps t = 2..8 with S_{t−1} > 0, no intercept, age counted at the step the threshold acts; state-only Θ₅ (unit 4 dropped, units 5 and 9 evaluated for x_t = 0)
- **status:** corrected later (by rev_R4: range of the M coefficient)

### 24. 1-algzoo-second-argmax-432/mechanistic-report/hide/rev_R4_replicate/r08_theta5_terms_out.txt (lines 1-17; hide/rev_R4_replicate/r07_extras_out.txt part (4); rev_R4_replicate.md minor issue on section 5.2 (lines 49-53); rev_N2_sections4to5.md moderate issue on 5.2 (lines 49-53); rev_S_sceptic.md last issue, item (d))

The runner and level terms are not all of Θ₅: they explain 77% of its variance, and 'the remainder is not small soon after a new maximum'; its source is the pulse units, mainly unit 5's pulse of the previous step. N2 and the sceptic then corrected the report's '91–95% from three steps on' to ages 3–6 only.

- **numbers:** share of var(Θ₅) from the two terms by age of the maximum 1..8: 0.82, 0.22, 0.91, 0.93, 0.95, 0.92, 0.85, 0.78; median remainder 0.13 S (age 1), 0.39 S (age 2), at most 0.09 S from age 3; mean terms in units of M: runner +0.595, level −0.251, pulses(t) +0.067, pulses(t−1) +0.028, h3 +0.013, short −0.014, clock −0.006; |remainder|/M median 0.064, 90% 0.225, 99% 0.312
- **basis:** R4, seeds 7091 and 7083, 400k N(0,1) sequences, 1.56M steps t = 2..8 with S_{t−1} > 0 and comparators 7 and 8 on; exact split of Θ₅ into mode and pulse terms (checked to 1e−10)
- **status:** corrected later (R4 replaced '+ small' by '+ pulse terms'; N2 and S corrected the age range)

### 25. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/integration_round1.md (Arm B, line 37; Arm C, line 93; report_v1_before_verification.md section 4.1 (line 158); rev_N3_sections6to12.md minor issue on section 7 (line 102))

The runner coordinate also enters the other thresholds: θ₄ = (0.7956 level + 0.0353 runner + clock term + …)/w₄ + 0.0970 h₄ + …, with slow part 0.82 M + 0.16 S⁺; θ_j = A_j M + B_j S⁺ + (M − S⁺) C_j cos(φ(a) + δ_j) + other modes. 'Level + runner + clock explain 96.4–99.6% of the variance of the five thresholds; the rest is almost entirely the short and transient modes.'

- **numbers:** coefficient of the runner in θ₄: 0.0353 per unit of ζ_runner/w₄; A_j = 0.68–0.83, B_j = 0.13–0.27
- **basis:** arms B and C: identity from the weights plus regressions on N(0,1) states
- **status:** unknown (arms B and C only; not among the verified claims)

### 26. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/plots_check_results.md (plot_interventions.py, feedback_by_mode.png: maker checks (line 119), maker note (line 85), checker remark (line 139))

Removing the runner mode's part of the wave units' feedback into the comparators lowers accuracy to 0.712 (intact 0.953). That part makes an rms difference of 0.029 M between the four thresholds and contributes −0.031 M to a threshold on average.

- **numbers:** accuracy without the part: level 0.598, transient 0.736, runner 0.712, short clock 0.709; rms difference 0.037, 0.034, 0.029, 0.021 M; mean contribution +0.125, −0.031, −0.031, −0.005 M
- **basis:** lead's e29 (400k, seed 2929) recomputed by the figure maker (1M N(0,1) sequences, seed 2103) and the checker (400k, own step-by-step code): the part is taken out of the comparators' pre-activations at every step
- **status:** independently verified (numbers; the maker notes that the mode decomposition of modes.py is reused, so it is not checked itself)

### 27. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V8_codereview/orig_e07_clock_readout_split.txt (lines 8-12 (lead's e07 re-run by V8); orig_e11_null_space.txt line 6; claims_for_verification.md M4; v_V5_modes.md M4 verdict and 'Bugs or issues' (lines 38-39, 90); hide/v_V5_modes/v5_a_exact.txt lines 80, 94, 106, 116, 126)

The readout sees the runner mode almost only at the newest position: U_o r_runner per unit coordinate is at most 0.12 in size at positions 0–8 and −0.78 at position 9. V5: the small size 0.11 of claim M4 holds 'only among positions 0–8 … position 9 sees them'. Unlike the clock there is no cancellation between comparators and wave units.

- **numbers:** total at positions 0..9: 0.01, 0.03, 0.06, 0.08, 0.05, 0.11, 0.12, 0.11, 0.05, −0.78 (via comparators … −0.23, via wave units … −0.55 at position 9); L2 size over positions 0–8 with mean removed 0.108 (×w₄: 1.10), over all ten positions 0.82; |total|/(|comp| + |wave|) = 0.864; fraction of |r|² in the null space of U_o 0.423 (raw units)
- **basis:** weights only; lead's e07 and e11, recomputed by V5 and V8
- **status:** independently verified (numbers); the first draft's 'seen by the readout: 0.11' is corrected later by V5 (holds for positions 0–8 only)

### 28. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V5_modes/v5_d_readout_on_data.txt (part D1, lines 6 and 23; v5_g_harmonics_margin.txt G2 lines 104, 119; v5_j_gap_slope_by_mode.txt line 9; v_V5_modes.md M4 comment (line 39); plots_check_results.md modes_spectrum.png (line 234))

On final states the runner piece of the logits is small among positions 0–8 and large once position 9 is included, and it contributes nothing systematic to the margin between runner-up and maximum or between runner-up and third.

- **numbers:** rms size over positions 0–8 (mean removed) 9.46, over 0–9: 71.21 (all logits 69.0 and 94.7); contribution to logit[true] − logit[strongest rival]: mean −2.38, rms 27.95, median −0.33; in logit[p₂] − logit[p₁]: coefficient of M − S −0.06, of S −0.13, centred R² 0.000; medians −0.41 to −0.22 M by gap bin; in logit[p₂] − logit[p₃]: −0.07 to +0.10 S
- **basis:** V5, seeds 5020–5021 (400k sequences) for D1; seeds 5050–5051 and 5070–5073 for the margins (a₁ ≥ 2, runner-up not the last input, S > 0.2); the 9.5 is reproduced by the figure maker and checker
- **status:** independently verified (rms size); the margin splits are verifier V5 only

### 29. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V1_tape.md (T1 verdict (line 23); rev_N1_sections1to3.md minor issue on section 3.2 (line 78); plots_check_results.md modes_spectrum.png (lines 220, 232-234, 252-254))

The shift matrix Σ of the scores has no eigenvalue near the runner's: 'the level 1.0099, runner 0.9735 and main clock 0.951 at 42.75° of A are absent'. The figure checker adds the echo and gives the criterion.

- **numbers:** eigenvalues of Σ: −0.932, 0.925∠±82.6°, 0.834∠±124.6°, 0.694∠±41.2°, 0.845, 0.676, 0.257; level, runner, clock and echo are 0.13–0.26 away from the nearest one, matched modes 0.004–0.046
- **basis:** weights only (Σ = U_o A pinv(U_o)); V1, reviewer N1, figure maker and checker
- **status:** independently verified

### 30. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V5_modes.md (objection on 'the readout does not see the clock' (line 70) and last bug note (line 94); hide/v_V5_modes/v5_d_readout_on_data.txt lines 40, 62; plots_check_results.md modes_spectrum.png (lines 234, 254))

Deleting the runner piece from h₉ only (no dynamics afterwards) changes 44.5% of answers, the second largest effect after the short clock (49.8%). V5 warns: 'The mode pieces of the final logits cancel strongly …, so single-mode deletion rates are upper bounds on how much each mode matters on its own.'

- **numbers:** delete runner: P(answer changes) 0.4453, accuracy 0.9529 → 0.5407 (subset with large gap and a₁ ≥ 2: 0.4309, 0.5493); runner × 2: 0.1647 change, accuracy 0.8259; figure maker: 44.6%
- **basis:** V5, seeds 5020–5021, 400k N(0,1) sequences, logits minus ζ_runner(9)·U_o r_runner; recomputed by the figure maker (seeds 7101–7104) and checker
- **status:** independently verified

### 31. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V3_interventions.md (Summary point 3 (line 24) and objection 'the same intervention on another mode' (line 66); raw: hide/v_V3_interventions/a4_clock_attacks.txt lines 47-50, a6_components.txt lines 64-82, a7_controls.txt line 16, a8_matched_modes.txt lines 8, 15; v_V8_codereview.md e18 verdict and objection (lines 81, 143) and c03_e18_clock_edit.txt line 28)

Removing the runner mode one step before the maximum is overtaken leaves the old maximum answered in 22% and 'also sends 55% of answers to t_r' (the new maximum). V3: 'the runner mode is a second contributor to the promotion'. V8: 'setting the level or runner coordinate to 0 also destroys the answer (0.30, 0.22)'.

- **numbers:** f = 0: P(old max) 0.218, P(new max) 0.550, P(old runner-up) 0.070 (unperturbed 0.991); f = 0.5: 0.513, 0.386; f = 2: 0.461 raw, 0.333 clipped (all states with a negative entry); wave-unit part of the pattern only: 0.214, 0.640; clock + runner removed: 0.004; size of the removal: median |Δh|/|h[o]| = 0.464 (0.445 on wave units, 0.133 on comparators); same-norm controls: ± runner direction 0.465, random direction 0.329–0.436, runner removal scaled to the clock's norm (×0.69) 0.362 with P(new max) 0.49
- **basis:** V3's own code, about 286k sequences of selection I2 (largest input at step 3–8, old maximum at least two steps old and the true answer, S₀ > 0.2, M₀ − S₀ > 0.1), h[o] −= (1 − f) ζ_runner r_runner at step t_r − 1, N(0,1); V8 on the lead's e18 sample (n = 152,690)
- **status:** independently verified (V3, V8 and the sceptic all get 0.22 and 0.55)

### 32. 1-algzoo-second-argmax-432/mechanistic-report/hide/rev2_S/s4_runner_out.txt (lines 3-12 (script s4_runner.py); rev_S_sceptic.md Summary point 3 and moderate issue on section 3.5 (lines 58-62))

The report said removing level or runner destroys the answer 'since these hold the thresholds'. The sceptic removed the runner mode at t_r − 1 and put groups of units back to their unperturbed values: 'the runner result goes through unit 5's threshold for about two thirds' ('wrong for the level and about two thirds right for the runner mode').

- **numbers:** P(old max) / P(new max) / P(old runner-up): nothing put back 0.220 / 0.550 / 0.069; comparators + unit 4 at t_r 0.165 / 0.636; unit 5 at t_r, t_r+1 0.720 / 0.010; unit 9 at t_r, t_r+1 0.180 / 0.660; units 5 and 9 0.697 / 0.026; all pulse units + comparators at t_r..t_r+2 0.610 / 0.207; wave units at t_r (control) 0.734 / 0.000 / 0.086; unperturbed 0.990
- **basis:** sceptic's script, 1.5M N(0,1) sequences (seed 9401), 153,214 selected with the I2 selection
- **status:** unknown (one reviewer's test, not re-run). Not discussed: the wave-unit control restores as much (0.734) as unit 5 (0.720), and for the level the sceptic used that same control as evidence against a threshold effect; V3 read the same removal as 'a second contributor to the promotion'

### 33. 1-algzoo-second-argmax-432/mechanistic-report/hide/v_V3_interventions/a3_wipe_vs_clock.txt (line 21 ('runner mode -> 0'), with line 4 as baseline)

With no new maximum following, setting the runner mode to zero at a step where the maximum is k steps old leaves the runner-up answered in 44–65% (unperturbed 95–97%); about a fifth of the answers go to the input of the intervention step, and the maximum is almost never answered.

- **numbers:** k = 1..7: P(runner-up) 0.650, 0.582, 0.546, 0.496, 0.461, 0.450, 0.440 (unperturbed 0.969 … 0.950); P(answer = t₀) 0.189 … 0.244 (unperturbed 0.11); P(maximum) ≤ 0.047; 23–71% of the changed states have a negative entry (not clipped)
- **basis:** V3, seeds 5540–5541, 557,178 sequences of selection I1 (final runner-up > 0.2, final gap > 0.2), intervention at t₀ = p_M + k ≤ 7, N(0,1)
- **status:** unknown (verifier's raw output, not mentioned in v_V3_interventions.md)

### 34. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V3_interventions.md (objection on the wipe, result (c) (line 51); raw: hide/v_V3_interventions/a6_components.txt lines 9, 27 and a3_wipe_vs_clock.txt line 29)

The comparators' share of the runner mode is not what hides the standing maximum: removing only that share makes the network answer the maximum in at most 6% ('Only the clock share does it … runner ≤ 0.06'). After a full wipe of the comparators, restoring the runner coordinate undoes the wipe's effect at young ages only.

- **numbers:** comparators' runner share removed at t₀ = p_M + k (k = 1..7, clipped): P(maximum) 0.013, 0.022, 0.028, 0.026, 0.059, 0.057, 0.012; P(answer = t₀) 0.15–0.18; P(runner-up) 0.80–0.88; at the last-step readout P(argmax = maximum) ≤ 0.129; wipe then restore ζ_runner: P(maximum) 0.266, 0.509, 0.639, 0.842, 0.932, 1.000, 1.000 (wipe alone ≥ 0.94), every such state has a negative entry
- **basis:** V3, seeds 5800–5801 and 5540–5541, about 557k I1-selected sequences, N(0,1)
- **status:** unknown (verifier V3's own tests; only 'runner ≤ 0.06' is in the note)

### 35. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V6_deposits.md (objection 'The (1 − cos) shape could be a regression artefact', result (a) (line 66); raw: hide/v_V6_deposits/a6_clock_scaling.txt lines 112-128; rev_N3_sections6to12.md minor issue on section 6 (lines 87-91))

Scaling the runner coordinate one step before a new maximum hardly changes the size of the old maximum's lead over the old runner-up: the cosine-law amplitude K changes by 4–7% (N3), against −7.8 … 73.2 for the clock. The raw table shows that the sign of the lead is still affected, most when the old runner-up arrived on the step before the new maximum.

- **numbers:** K at f = 0, 0.5, 1, 1.5: 61.4, 59.9, 57.6, 53.3 (offset c₂: 3.53, 3.39, 1.29, −6.13); P(lead > 0), both ages ≥ 2, separation 1..7: f = 0: 0.897, 0.937, 0.972, 0.964, 0.956, 0.864, 0.729; f = 1: 0.971 … 0.752; f = 1.5: 0.641 … 0.742; old runner-up one step old, f = 0: 0.296, 0.063, 0.206, 0.481, 0.575, 0.832, 0.635, 0.378 (f = 1: 0.915–0.996)
- **basis:** V6's own code, 820,223 new-maximum records (M₀ > 0.3, S₀ > 0.1, old maximum at least two steps old), seeds 5200–5203, one mode coordinate of h_{t−1} scaled by f, h_t recomputed and the regression refitted
- **status:** unknown for the P(lead > 0) rows (raw output only); K values are verifier V6's, quoted by rev_N3

### 36. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/rev_N2_sections4to5.md (nit on section 4.1 (line 166); together with v_V5_modes.md 'Bugs or issues' (line 92), rev_N3_sections6to12.md (lines 69-79), rev_S_sceptic.md (lines 58-62), rev_R_reader.md (lines 66-70))

Left open about the runner coordinate in these files: (1) no verified claim covers its law ('Unsourced as written; no verifier number'); (2) every fit uses M_t and S_t of the same step on states with a maximum at least one or two steps old, none covers the step of a new maximum or lagged values, although V5 found for the level that such a restriction hid a one-step lag (level follows max(M_{t−1}, 0)) and the reader notes that M and S are used with and without the current input; (3) what the mode does besides setting Θ₅ (V3: 'second contributor to the promotion'; sceptic: two thirds through unit 5); (4) the coordinates two steps after a new maximum rest on arm F alone.

- **numbers:** law at a₁ = 1: 0.9 M + 5.6 S⁺ instead of 1.7–2.0 M (N2, V5 raw); centred R² 0.78–0.81 at max ages 6–9
- **basis:** stated by the reviewers as gaps; the lag question is not raised for the runner by any file (inferred here from the absence of such a test)
- **status:** open question
