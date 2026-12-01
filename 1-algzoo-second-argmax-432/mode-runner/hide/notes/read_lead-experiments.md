# read_lead-experiments

## Summary

Read under c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mechanistic-report\hide: lead scripts e01–e31 with outputs, notes\lab_notebook.md, plot_update_rule.py, plot_modes.py, fig_mechanism.py; fig_mechanism.py and e03, e10, e12–e28 say nothing on the runner mode (their "runner" hits are the runner-up input), the lab notebook lists no open question about it, and nothing in this group scales or transplants the coordinate. What the group says ζ = ℓ_runner·h_t[o] holds: a degree-1 mix of the maximum M and runner-up S⁺ = max(S, 0) of the same step as the state, ζ ≈ w₄(1.13·M⁺ + 6.09·S⁺) over all states t ≥ 1 (e02, centred R² 0.88, w₄ = 10.157), with coefficients that depend on the ages of both values in e05; the report's w₄(1.9·M + 5.5·S⁺), R² 0.89, is in no lead script but comes from two reviewers' fits on maxima at least two steps old (hide\rev2_N2\n2_sampled.py, hide\rev2_S\s2_checks.py), which replaced an unsourced 2M + 5S, and it differs from e02 because e02 includes maxima 0–1 steps old. Timing is unresolved: e31, the only comparison of step t with t−1, has the runner coordinate read S_t⁺ slightly better than S_(t−1)⁺ (R² 0.853 against 0.796), unlike the level, which lags one step (0.993 for M_(t−1)⁺ against 0.708 for M_t⁺), while e05 shows the M term arriving one to two steps after a new maximum and e02 fits −0.55·w₄·x_t; no file fits ζ on S_t, M_t, S_(t−1), M_(t−1) together or measures its spread at fixed values. Fit quality is weaker than "0.89" suggests: that is a centred R² of a quantity that scales with the inputs, and for ζ/M the sceptic gets 0.72–0.79 and e29's equivalent fit 0.82, so 18–28% of the variance of ζ/M is not explained by S⁺/M. Existing outputs already suggest that the four values the user wants to fix will leave variation tied to the ages (my inference): in e05 the coefficient of S at fixed M − S runs from 3.8 to 8.5 across age cells, e04 shows that a new maximum feeds clock content into ζ, and in the two-pulse outputs e08/e09 (M = 1.5, S = 1.0, background −1) six arrangements give ζ ≈ 7.5–8.4 w₄ but two give about 2.7 and 4.9 w₄ (the last two back-calculated by me from printed logit pieces). Writes follow an exact rule whose coefficients were reproduced by figure maker and checker: ζ_t/w₄ = 0.9735·ζ_(t−1)/w₄ + 0.101·x_t + h_(t−1)[4]/w₄ + 1.72·h_(t−1)[5]/w₄ − 0.44·h_(t−1)[9]/w₄ + Σ_k c_k·[x_t − θ_k]₊ + clip terms of the wave neurons, with c = +1.41, −0.20, −5.38, +4.10 for comparators 1, 6, 7, 8 (sum −0.08) and rms sizes on data 5.44, 0.10, 1.19 (pulses), 1.03 (comparators), 0.29 (clips) w₄, so inputs below the runner-up that fire neuron 5 also write. Readers: the scores see the mode almost only at the newest entry (−0.78 per unit coordinate at index 9, 0.01–0.12 elsewhere; deleting its piece of h_9 changes 44.6% of answers), neuron 5's threshold (Θ₅ = 0.01265·ζ_runner(t−1) − 0.02872·ζ_level(t−1) + small terms, exact, from arm H's hide\r1_H_runnerup_events\h4_theta5.py), and the comparator thresholds through the eight wave neurons other than neuron 2 (e29, lead only: about −0.010·M − 0.042·S⁺, accuracy 71.2% without it). Removing the mode one step before a maximum is overtaken lowers "old maximum answered" from 0.990 to 0.220, and restoring neuron 5 brings back 0.720 (sceptic's script, cited in the lab notebook). Further tensions: the report's R² 0.89 is the reviewer's, not e02's 0.8805; e31's coefficients regress S on the coordinate and cannot be inverted into the forward law; the notebook's first working model listed the runner among the readout-visible "tape" modes, which e11 contradicted for indices 0–8. Because the network has no biases every existing law is homogeneous of degree 1 (e02 fits without intercept for that reason), so a form like c·(M_(t−1) − S_(t−1))/M_(t−1) can only describe a ratio such as ζ/M.

## Statements

### 1. 1-algzoo-second-argmax-432/mechanistic-report/hide/e01_resting_modes.py; hide/outputs/e01_resting_modes.txt; hide/modes.py; hide/notes/lab_notebook.md; hide/outputs/e31_level_runner_plane.txt (e01 output lines 3 and 34; modes.py docstring and lines 27-41; lab notebook, section "Established (lead's scripts)", bullet e01; e31 output line 1)

The resting map A = W_hh[o,o] (o = the 13 non-pulse neurons) has a real eigenvalue 0.9735, second in modulus after the level's 1.0099. modes.py assigns the mode names by rank of |λ| alone, so "runner" is a label, and scales the dual vector so that ℓ_runner·W_hh[o,4] = 1; the coordinate is ζ_runner = ℓ_runner·h_t[o]. Over nine steps the level mode outgrows it by (1.0099/0.9735)⁹ = 1.39.

- **numbers:** λ_runner = 0.973486; λ_level = 1.009886; ratio after 9 steps 1.39
- **basis:** Eigendecomposition of the weights (exact, no data).
- **status:** independently verified (verifier V5, claim M1: 0.973486; figure maker and checker of plot_modes.py)

### 2. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e01_resting_modes.txt; hide/plot_modes.py; hide/outputs/e11_null_space.txt; hide/notes/lab_notebook.md; hide/outputs/e31_level_runner_plane.txt (e01 output lines 34-48; plot_modes.py lines 229-238 (assertion and panel title b); e11 output line 6; lab notebook, end of section "Update rule for the mode coordinates"; e31 output line 2)

The right eigenvector r_runner is a contrast between two groups of neurons. In e01's print (largest entry scaled to +1, numpy's sign) neurons 0, 10, 11, 12, 14, 15 are positive and comparators 1, 6, 7, 8 and neurons 2, 3, 13 negative; in the modes.py scaling the sign is the opposite (plot_modes.py asserts: positive on the four comparators, negative on exactly six wave neurons; title "Runner pattern r: six wave units against the rest"). It is a short vector: |r_runner| = 0.34 against 4.40 for the level.

- **numbers:** e01 normalisation: n0 1.000, n1 −0.326, n2 −0.549, n3 −0.211, n6 −0.266, n7 −0.307, n8 −0.259, n10 0.686, n11 0.775, n12 0.902, n13 −0.205, n14 0.702, n15 0.192. |r_runner|/|r_level| = 0.076. cos(r_level, r_runner) = −0.565.
- **basis:** Weights only (exact).
- **status:** independently verified (the checker of mode_patterns.png reproduced all bars with an own eigendecomposition); the cosine is lead only

### 3. 1-algzoo-second-argmax-432/mechanistic-report/hide/e04_left_vectors.py; hide/outputs/e04_left_vectors.txt; hide/plot_modes.py; hide/outputs/e31_level_runner_plane.txt (e04 output lines 2-19; plot_modes.py line 233 and panel title e; e31 output line 2)

ζ_runner = ℓ_runner·h[o] reads mostly neuron 2 (+5.08), comparator 7 (−4.15), comparator 8 (+3.38), neuron 0 (−1.66) and comparator 1 (+1.36); 50.6% of |ℓ_runner|² is on the four comparators. ℓ_runner and ℓ_level are not orthogonal (cos +0.566).

- **numbers:** ℓ_runner (modes.py scaling): n0 −1.658, n1 +1.355, n2 +5.081, n3 +0.453, n6 −0.187, n7 −4.153, n8 +3.381, n10 −0.106, n11 −0.546, n12 −0.762, n13 −0.053, n14 −0.466, n15 −0.094. Fraction of squared norm on comparators 0.506.
- **basis:** Weights only (exact): e04 for ℓ and the fraction, e31 for the cosine.
- **status:** independently verified (V5, claim M2: 0.5055), with V5's correction that the fraction is not invariant when single neurons are rescaled (0.05 to 0.51 across normalisations) and the figure checker's remark that "unit 2 and comparators 7, 8" holds in this scaling of the neurons only

### 4. 1-algzoo-second-argmax-432/mechanistic-report/hide/e04_left_vectors.py; hide/outputs/e04_left_vectors.txt; hide/notes/lab_notebook.md (e04 output lines 28-42 (matrix P, row and column "runner"); lab notebook, section "Established", bullet e04)

Setting the four comparators to zero (what a new maximum does) leaves the runner pattern's own coordinate unchanged (factor 1.002) but feeds other modes' content into it: ζ_runner(after) = 1.002·ζ_runner + 0.406·ζ_level + 1.459·Re z_clock + 4.447·Im z_clock − 2.723·Re z_short + 5.345·ζ_trans + 0.164·Im z_h2 + smaller terms. The lab notebook words it as "zeroing comparators maps the clock mostly into h2/alt/h3/short/runner".

- **numbers:** Row runner of P: level 0.406, runner 1.002, clock.re 1.459, clock.im 4.447, h2.re −0.030, h2.im 0.164, alt −0.010, h3.re −0.020, h3.im 0.006, short.re −2.723, short.im 0.088, trans 5.345, echo −0.009. Column runner: runner 1.002, echo −0.607, all others |.| ≤ 0.019.
- **basis:** Weights only: P = L·E·R, E = identity with the comparator entries zeroed, real mode basis (complex pairs as Re z, Im z). No data.
- **status:** lead only

### 5. 1-algzoo-second-argmax-432/mechanistic-report/hide/e02_mode_meaning.py; hide/outputs/e02_mode_meaning.txt (e02 script lines 9-31; output lines 1-7. Not mentioned in the lab notebook's summary of e02.)

Over all states with t ≥ 1 and no other filter, least squares without intercept gives ζ_runner ≈ 43.2·M_t⁺ (R² 0.537), ≈ 11.5·M_t⁺ + 61.8·S_t⁺ (R² 0.8805), and ≈ 11.4·M_t⁺ + 63.2·S_t⁺ − 5.58·x_t (R² 0.898), in raw coordinate units. Divided by w₄ = 10.157 (my conversion) the two-term fit is 1.13·M_t⁺ + 6.09·S_t⁺ and the x_t coefficient is −0.55.

- **numbers:** Coefficients [43.158]; [11.506, 61.822]; [11.365, 63.182, −5.583]. R² 0.5369, 0.8805, 0.8984. For comparison the level on the same regressors: 0.764, 0.781, 0.852.
- **basis:** 200k N(0,1) sequences, seed 11. Coordinate of h_t against M_t, S_t of the same step (prefix x_0..x_t), positive parts M⁺ = max(M, 0), S⁺ = max(S, 0). R² = 1 − var(residual)/var(y), i.e. centred. The script gives the reason for no intercept: "the net is homogeneous".
- **status:** superseded (lead only; the report uses the reviewers' fit on maxima at least two steps old instead, next-but-two entry)

### 6. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e02_mode_meaning.txt (output line 68 ("real modes normalised by 10.157*M, by age of max (M > 0.3)"))

ζ_runner/(w₄·M_t) by age of the maximum: median 1.33 at age 0, 3.08 at age 1, 4.68 at age 2, then 5.0 to 5.3 at ages 3 to 9. The quartile ranges are wide (about 3.5 to 6.5 from age 3), so the ratio is not fixed by M.

- **numbers:** Ages 0..9, median [quartiles]: 1.327 [−0.035, 3.907]; 3.080 [0.961, 4.846]; 4.682 [2.946, 6.126]; 5.047 [3.463, 6.380]; 5.340 [3.912, 6.576]; 5.306 [3.866, 6.558]; 5.225 [3.755, 6.490]; 5.143 [3.767, 6.332]; 5.052 [3.800, 6.171]; 4.982 [3.864, 6.040].
- **basis:** Same e02 run (200k N(0,1) sequences), states with M_t > 0.3, all t.
- **status:** lead only

### 7. 1-algzoo-second-argmax-432/mechanistic-report/hide/e05_cell_traces.py; hide/outputs/e05_cell_traces.txt (output lines 37-70 ("mode runner"). The lab notebook's e02/e03/e05 bullet does not summarise these rows.)

Per cell of the two ages (a_M = age of the maximum, a_S = age of the runner-up), ζ_runner/w₄ ≈ α·(M_t − S_t) + β·S_t with α and β depending on both ages. α is −0.10 to −0.43 at the step of a new maximum (a_M = 0), 0.55 to 0.95 one step later and 1.33 to 2.28 from a_M ≥ 2; β ranges from 3.76 to 8.52. Within a cell the uncentred R² is 0.94 to 0.999 for a_M ≥ 2, but only 0.68 to 0.91 for a_M = 0 with a_S ≥ 5 and 0.77 to 0.94 for a_M = 1 with a_S ≥ 6.

- **numbers:** β at a_M = 0 for a_S = 1..9: 5.93, 7.12, 7.52, 6.91, 5.54, 4.22, 3.76, 4.23, 5.15 (a wave in the age of the dethroned maximum). Examples (a_M, a_S): (2,3) α 2.12, β 8.24; (3,7) 1.91, 7.52; (9,2) 2.28, 6.10; (2,9) 1.77, 5.44. Written as a·M + b·S the S coefficient is b = β − α, about 3.7 to 6.7 for both ages ≥ 2 (my subtraction).
- **basis:** 1M N(0,1) sequences, seed 13. States with S_t > 0.05, cells with at least 2000 states. Least squares without intercept on (M_t − S_t, S_t) of the same step. R² = 1 − Σres²/Σy² (uncentred, a lenient measure for quantities that scale with the input).
- **status:** lead only (verifier V5 reproduced only the clock and level rows of this table)

### 8. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md (only mention in this group); origin outside the group: hide/rev2_N2/n2_sampled.py, hide/notes/rev_N2_sections4to5.md, hide/rev2_S/s2_checks.py, hide/rev2_S/s2_checks_out.txt (lab notebook, "Report review, round 2", bullet "Numbers attached to the wrong selection or range" (last item); n2_sampled.py lines 82-86; rev_N2 note line 21 and the nit on section 4.1; s2_checks.py lines 102-111; s2_checks_out.txt lines 62-64)

The report's law ζ_runner ≈ w₄·(1.9·M + 5.5·S⁺), R² 0.89, is computed by no lead script e01–e31. The first draft had an unsourced w₄·(2M + 5S); reviewer N2 replaced it by 1.86·M + 5.57·S⁺ for maxima at least two steps old, and the sceptic S got 1.86/5.57 (S > 0.05) and 1.89/5.52 (all S, positive part used). The sceptic's fit explains 97.9% uncentred but only 72 to 79% of the variance of ζ_runner/M.

- **numbers:** N2: by age of the maximum 2..9: (1.7–2.0)·M + (4.9–6.0)·S⁺; at age 1: 0.9·M + 5.6·S⁺; centred R² 0.89. Sceptic: uncentred R² 0.979 for both selections; centred R² after dividing by M: 0.720 (S > 0.05) and 0.792 (all S).
- **basis:** N(0,1). Least squares without intercept of ζ_runner(h_t)/w₄ on M_t and S_t⁺ of the same step. N2: 600k sequences (seeds 9201, 9202); the script prints three selections (all states with M > 0 and t ≥ 1; a_M ≥ 2 and S > 0.05; a_M ≥ 2, a_S ≥ 2 and S > 0.05), there is no saved output and the note quotes only the middle one. Sceptic: 1M sequences (seed 9201), states with a_M ≥ 2 and M > 0.05. For a_M ≥ 2, M_t = M_(t−1), so these fits cannot tell M_t from M_(t−1).
- **status:** corrected later (first draft 2M + 5S → 1.9·M + 5.5·S⁺ in review round 2; two reviewers' own scripts agree, but both use seed 9201, so the samples overlap; no lead script or verifier recomputed it)

### 9. outside this group, read to locate the Θ₅ coefficient: 1-algzoo-second-argmax-432/mechanistic-report/hide/r1_H_runnerup_events/h4_theta5.py, h4_theta5_out.txt, hcommon.py (h4_theta5_out.txt line 53 ("mode coordinates at t-1 in units of K"); script lines 92-94)

The coordinate of the previous state against the previous step's values, by age of the maximum in that state: ζ_runner(h_(t−1))/w₄ ≈ 6.42·S_(t−1) − 0.10·M_(t−1) when the maximum has just arrived, 5.79·S + 0.88·M one step later, and (5.0–6.0)·S + (1.69–1.96)·M at ages 2 to 7. The centred R² peaks at 0.96 (age 4) and falls to 0.79 and 0.76 at ages 6 and 7.

- **numbers:** Age of the maximum in h_(t−1) = 0..7: (bS, bM, R²) = (6.418, −0.095, 0.848), (5.794, 0.878, 0.900), (5.663, 1.962, 0.950), (5.841, 1.871, 0.948), (6.009, 1.818, 0.961), (5.844, 1.685, 0.893), (5.400, 1.697, 0.794), (5.015, 1.746, 0.755).
- **basis:** 3 × 400k N(0,1) sequences (seeds 1007–1009), steps 2 ≤ t ≤ 8 with S_(t−1) > 0. Least squares without intercept, centred R². State and values are again of the same step (both t−1).
- **status:** unknown (arm H's script; whether a verifier rechecked this table is not recorded in the files of this group)

### 10. 1-algzoo-second-argmax-432/mechanistic-report/hide/e31_level_runner_plane.py; hide/outputs/e31_level_runner_plane.txt; hide/notes/lab_notebook.md (e31 output lines 4-9; lab notebook, section "The tape", bullet e31)

In the plane of the two slow real coordinates, pooled over states t = 1..9, the maximum is read by the level and with a one-step lag: M_(t−1)⁺ ≈ 0.985·level + 0.016·runner (R² 0.996), against R² 0.717 for M_t⁺. The runner-up is read mostly by the runner coordinate and slightly better for the current than for the previous value: S_t⁺ ≈ −0.051·level + 0.129·runner (R² 0.855, runner alone 0.853), S_(t−1)⁺ ≈ −0.129·level + 0.127·runner (R² 0.811, runner alone 0.796). The best readout of S_t⁺ from all 13 non-pulse neurons (R² 0.894) lies almost inside this plane (cosine 0.983); for S_(t−1)⁺ it does not (R² 0.882, cosine 0.778).

- **numbers:** Rows (level coef, runner coef, R² plane | R² level only, R² runner only | R² all 13 neurons | cosine): M_(t−1)⁺: 0.985, 0.016, 0.996 | 0.993, 0.558 | 0.998 | 0.981. S_(t−1)⁺: −0.129, 0.127, 0.811 | 0.404, 0.796 | 0.882 | 0.778. M_t⁺: 0.973, 0.026, 0.717 | 0.708, 0.252 | 0.739 | 0.733. S_t⁺: −0.051, 0.129, 0.855 | 0.449, 0.853 | 0.894 | 0.983. Coordinates in units of w₄.
- **basis:** 1M N(0,1) sequences, seed 3131. Least squares of the target on the coordinates of h_t (the reverse direction of the other fits, so these coefficients cannot be inverted into the forward law), no intercept, centred R². Targets are positive parts; at t = 1 the target S_0⁺ is 0.
- **status:** lead only (2026-11-23, after the verification rounds)

### 11. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e31_level_runner_plane.txt; hide/e31_level_runner_plane.py; hide/notes/lab_notebook.md (e31 output lines 11-19; script lines 33-36; lab notebook, section "The tape", bullet e31)

The best mix for S_(t−1)⁺ in that plane is not a fixed direction. Fitted separately per step, the runner coefficient stays at 0.10 to 0.13 while the level coefficient moves from −0.15…−0.20 (t = 2..5) to +0.06 (t = 9); R² rises from 0.54 (t = 2) to 0.83 (t = 5) and falls to 0.75 (t = 9). Lab notebook: "the runner-up is not a fixed direction in that plane (best mix drifts with t)".

- **numbers:** t = 2..9, (level coef, runner coef, R²): (−0.146, 0.097, 0.540), (−0.159, 0.115, 0.659), (−0.196, 0.128, 0.768), (−0.195, 0.133, 0.829), (−0.128, 0.127, 0.822), (−0.038, 0.117, 0.788), (+0.026, 0.111, 0.763), (+0.057, 0.109, 0.751). The printed "ratio" is level coef / runner coef (−1.51 … +0.53) although the header says b/a.
- **basis:** Same e31 run, one no-intercept fit per step, centred R².
- **status:** lead only

### 12. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md; hide/plot_update_rule.py; hide/e30_after_figures.py and hide/outputs/e30_after_figures.txt; hide/outputs/e31_level_runner_plane.txt; hide/plot_modes.py; hide/notes/plots_check_results.md (lab notebook, section "Update rule for the mode coordinates" and "Figures round … Numbers"; plot_update_rule.py function coefficients() and fig_bars(); e30 output block A (line 4); e31 output lines 21-28; plot_modes.py checks(); plots_check_results.md, plot_update_rule.py section (maker and checker))

Exact one-step rule: ζ(t) = λ·ζ(t−1) + (ℓ·w[o])·x_t + Σ_{n∈{4,5,9}} (ℓ·W_hh[o,n])·h_(t−1)[n] + Σ_{k∈{1,6,7,8}} ℓ[k]·|w_k|·[x_t − θ_k]₊ + Σ_{n∈wave} ℓ[n]·[−pre-activation_t[n]]₊, with θ_k(t) = (W_hh h_(t−1))_k/|w_k|. For the runner coordinate in units of w₄: λ = 0.9735; input +0.101 per unit x_t; neuron 4: 1 (by the scaling), neuron 5: +1.72, neuron 9: −0.44 per unit of h_(t−1)[n]/w₄; comparators 1, 6, 7, 8 switched off: +1.41, −0.20, −5.38, +4.10 per unit of x_t − θ_k, which sum to −0.08. So the pulses act one step late, the comparator terms at the same step as x_t, and only differences between the thresholds matter when all four are off.

- **numbers:** Exact values: input +0.1010; neuron 5 +1.7232; neuron 9 −0.4428; comparators +1.4092, −0.2024, −5.3848, +4.0985; sum −0.0795. Clip coefficients are ℓ_runner on the wave neurons (raw): n0 −1.658, n2 +5.081, n3 +0.453, n10 −0.106, n11 −0.546, n12 −0.762, n13 −0.053, n14 −0.466, n15 −0.094. e01 prints 0.3451 for the input term in numpy's unit-eigenvector scaling, which is not the modes.py scaling.
- **basis:** Weights only (exact). First computed in review (hide/rev2_R/rewrite_checks.py), recomputed by the lead (e30, e31) and by the figure maker and checker of update_rule_level_runner.png; V5 has the input term 0.1010.
- **status:** independently verified; one digit corrected later (comparator 7: −5.39 in the report and notebook was rounded twice, exact −5.3848, fixed 2026-11-20)

### 13. 1-algzoo-second-argmax-432/mechanistic-report/hide/plot_update_rule.py; hide/notes/plots_check_results.md (plot_update_rule.py functions terms() and compute(); plots_check_results.md, plot_update_rule.py section: "Not made, could be a fourth figure" and the checks of update_rule_check.png)

On data the five terms of the runner rule have rms sizes 5.44 (free evolution), 0.10 (input), 1.19 (pulses of neurons 4, 5, 9), 1.03 (comparators off) and 0.29 (clipped wave neurons), in units of w₄. The rule with all five terms reproduces ζ_runner to 5.3 × 10⁻¹⁴ w₄ (values up to 28.8 w₄); with only the first three terms it is exact on the 22.6% of updates in which all 13 non-pulse neurons are on and otherwise off by up to 15.2 w₄.

- **numbers:** rms terms, runner: 5.44, 0.10, 1.19, 1.03, 0.29 (level: 1.065, 0.004, 0.419, 0.008, 0.008; clock: 0.646, 0.011, 0.424, 0.232, 0.032). Largest five-term error 5.3 × 10⁻¹⁴; three-term error up to 15.2.
- **basis:** 200k N(0,1) sequences (2M one-step updates), seed 20261120; prediction from h_(t−1) and x_t only against ℓ·h_t[o].
- **status:** independently verified for the exactness and the 22.6% (figure checker, own loop code, other seed: 5.9 × 10⁻¹⁴); the rms sizes are from the figure maker's cache only

### 14. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md (section "Established (lead's scripts)", bullet e02/e03/e05, second line)

"After a record, every mode coordinate ≈ h4 at age 1 (kick = 1 in the gauge)": one step after a new maximum every coordinate, the runner's included, has received neuron 4's activation, h₄ = w₄·(excess of the new maximum over θ₄). The notebook does not single out the runner here; by e05 this is only the first part of what a new maximum writes into ζ_runner (M coefficient 0.55–0.95 at age 1, 1.3–2.3 from age 2).

- **numbers:** scaling: ℓ_runner·W_hh[o,4] = 1
- **basis:** Follows from the normalisation in modes.py; the second sentence is my link to e05.
- **status:** lead only

### 15. 1-algzoo-second-argmax-432/mechanistic-report/hide/e06_readout_modes.py, e07_clock_readout_split.py, e11_null_space.py and their outputs in hide/outputs/; hide/notes/lab_notebook.md (e06 output lines 2-12 (column runner); e07 output lines 8-12; e11 output lines 6 and 20-22; lab notebook, section "New results (lead, e10–e14)", bullet e11)

Per unit of ζ_runner the scores change by 0.01 to 0.12 at indices 0–8 and by −0.78 at index 9, the entry of the newest input (index = 9 − age). So among older inputs the readout barely sees the runner mode (0.11 per unit coordinate after removing the mean, against 2.6 for h2 and 24 for trans), but it pushes the newest entry down. Unlike level and clock there is no cancellation between comparators and wave neurons (ratio 0.864).

- **numbers:** U[:,o]·r_runner at indices 0..9: 0.01, 0.03, 0.06, 0.08, 0.05, 0.11, 0.12, 0.11, 0.05, −0.78. Via comparators: 0.15, 0.09, 0.02, −0.06, −0.08, −0.03, 0.02, 0.07, −0.02, −0.23. Via wave neurons: −0.14, −0.06, 0.04, 0.14, 0.13, 0.15, 0.09, 0.04, 0.07, −0.55. |total|/(|comp| + |wave|) = 0.864 (level 0.201, clock 0.058). 42.3% of |r_runner|² lies in the readout's null space; |U r| = 0.82. One null-space vector has |coordinates| runner 3.717 and echo 7.276 with all others ≤ 0.15, i.e. a runner/echo combination is invisible to the readout (my reading).
- **basis:** Weights only (exact), modes.py scaling.
- **status:** independently verified (V5: 0.108 on indices 0–8, ratio 0.864), with V5's correction that over all ten indices the size is 0.82 because index 9 sees the mode

### 16. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md (section "Working model (to be verified by round 1 and adversarial checks)", item 2; then bullet e11; then "Working model v2")

The first working model put the runner among the modes the readout sees: "Visible tape (h2, h3, alt, short, trans, runner): localized ± bumps at the positions of recorded events". e11 then grouped it with the hidden ones ("the readout barely sees level/runner/clock/echo among positions 0–8"), and working model v2 no longer names the runner mode at all: it describes neuron 5 as registering "previous input's excess over ≈ 0.7 S" without saying where 0.7·S is held.

- **numbers:** per unit coordinate on indices 0–8: level 0.33, runner 0.11, clock 0.91/0.75, echo 0.04
- **basis:** Stated without measurement (working hypotheses), then e11 from the weights.
- **status:** superseded (by e11 and by the later account in which the runner coordinate sets neuron 5's threshold)

### 17. 1-algzoo-second-argmax-432/mechanistic-report/hide/e08_two_pulse.py; hide/outputs/e08_two_pulse.txt (output lines 110-156 (function decompose))

Two controlled inputs with M = 1.5, S = 1.0 on a background of −1, read at t = 9: ζ_runner = 75.98 (7.48 w₄) with S at x_2 and M at x_6, and 80.95 (7.97 w₄) with M at x_2 and S at x_6. The runner piece of the scores is +0.8 to +9.6 at indices 0–8 and −59.5 and −63.4 at index 9; at index 9 it stands against the level piece (+27.9, +26.5) and next to the echo piece (−57.2 for x_9 = −1).

- **numbers:** Runner piece, indices 0..9: (0.8, 2.3, 4.7, 5.8, 4.0, 8.6, 9.1, 8.2, 3.9, −59.5) and (0.8, 2.5, 5.0, 6.2, 4.3, 9.2, 9.6, 8.8, 4.1, −63.4). The law 1.9·M + 5.5·S⁺ would give 8.35 w₄ (my arithmetic).
- **basis:** Two single sequences, exact decomposition of U·h_9 into nine mode pieces and three pulse neurons.
- **status:** lead only

### 18. 1-algzoo-second-argmax-432/mechanistic-report/hide/e09_trace_modes.py; hide/outputs/e09_trace_modes.txt; hide/notes/lab_notebook.md (e09 output, the "runner" row of each of the eight blocks; lab notebook, section "Established", bullet e09)

Exact split of the final scores by source input for eight arrangements of M = 1.5 and S = 1.0 (background −1): the runner piece gives a few logits at the two marked indices and −5.2 to +5.2 to the margin, with the sign set by which of the two came later. In six arrangements S's trace gives about twice M's trace; with S at x_0 and M at x_7 S's trace gives −0.0/−0.1, and with M at x_0 and S at x_7 it gives −3.5. The notebook's reading: "no single visible mode marks the runner-up".

- **numbers:** Runner row (at index of S: M trace, S trace, background | at index of M: same | margin), (pos M, pos S): (6,2): 1.8, 3.1, −0.3 | 3.6, 6.0, −0.5 | −4.4. (2,6): 3.2, 6.9, −0.4 | 1.6, 3.6, −0.2 | +4.6. (3,1): 0.8, 1.7, −0.2 | 2.1, 4.4, −0.5 | −3.7. (1,3): 1.8, 4.6, −0.4 | 0.7, 1.8, −0.2 | +3.7. (5,4): 1.6, 3.1, −0.3 | 3.5, 6.8, −0.6 | −5.2. (4,5): 3.8, 6.5, −0.6 | 1.8, 3.0, −0.3 | +5.2. (7,0): 0.3, −0.0, −0.1 | 3.7, −0.1, −0.6 | −2.7. (0,7): 9.4, −3.5, −0.5 | 0.9, −0.3, −0.0 | +4.9. Dividing the totals by the readout per unit coordinate (my back-calculation, checked against e08's two printed coordinates): ζ_runner ≈ 76–86 raw (7.5–8.4 w₄) for the first six, ≈ 28 (2.7 w₄) for (7,0) and ≈ 50 (4.9 w₄) for (0,7).
- **basis:** Eight single sequences; common.traces (gates of the input held fixed, so h_9 is an exact sum over source inputs). The coordinates for (7,0) and (0,7) are not printed; they are inferred from logit pieces rounded to 0.1.
- **status:** lead only

### 19. 1-algzoo-second-argmax-432/mechanistic-report/hide/plot_modes.py; hide/notes/plots_check_results.md (plot_modes.py compute() lines 55-74 and checks(); plots_check_results.md, plot_modes.py section, checks of modes_spectrum.png and mode_patterns.png (maker and checker))

On final states the runner coordinate has rms 8.60 w₄ (level 1.50, clock 0.74). Its piece of the final scores has rms size 9.5 over indices 0–8 (all scores together 69.0), and deleting the piece from h_9 changes 44.6% of answers, the second largest effect after the short clock's 49.8%.

- **numbers:** Piece rms, level to echo then pulse neurons: 5.0, 9.5, 12.6, 36.9, 10.7, 28.8, 87.1, 62.7, 5.6, 22.4. Answers changed: 12.5, 44.6, 7.4, 30.2, 8.1, 31.0, 49.8, 22.5, 14.3, 14.0%. The size leaves out index 9, where the piece is about −0.78 × 8.60 × 10.157 ≈ −68 logits rms (my arithmetic).
- **basis:** 400k N(0,1) sequences, seeds 7101–7104, accuracy 0.9527. Piece = ζ_m·(U[:,o]·r_m) at t = 9; size = norm over indices 0–8 with their mean removed, rms over sequences; nothing is re-run after the deletion.
- **status:** independently verified (figure checker with own code and other seeds; V5: 9.5, 44.5%, 8.593), with V5's caveat that the pieces cancel strongly, so single-mode deletion rates are upper bounds

### 20. 1-algzoo-second-argmax-432/mechanistic-report/hide/e30_after_figures.py; hide/outputs/e30_after_figures.txt; hide/plot_modes.py; hide/notes/plots_check_results.md (e30 output block L (lines 13-23); plot_modes.py fig. modes_spectrum panel a; plots_check_results.md, modes_spectrum.png)

The shift matrix Σ = U[:,o]·A·pinv(U[:,o]), the one-step map as seen in the scores, has no eigenvalue near the runner's 0.9735: the nearest is 0.845, a distance 0.128 away. Level, clock and echo are absent in the same way, while h2, alt, h3, short and trans are matched within 0.046.

- **numbers:** Eigenvalues of Σ: −0.932, 0.925∠82.5°, 0.845, 0.834∠124.6°, 0.694∠41.2°, 0.676, 0.257. Distances from A's eigenvalues: level 0.165, runner 0.128, clock 0.257, h2 0.017, alt 0.004, h3 0.004, short 0.046, trans 0.026, echo 0.256.
- **basis:** Weights only (exact).
- **status:** independently verified (figure maker and checker of modes_spectrum.png)

### 21. 1-algzoo-second-argmax-432/mechanistic-report/hide/e29_satellite_feedback.py; hide/outputs/e29_satellite_feedback.txt; hide/notes/lab_notebook.md (e29 output lines 1-25; lab notebook, section "e29 (intervention, not independently verified)". e30 has no statement on the feedback.)

The eight wave neurons other than neuron 2 add a term to each comparator's pre-activation; removing the runner mode's part of that term at every step lowers accuracy from 0.953 to 0.712 (all parts removed: 0.550; keeping only the runner's part: 0.559). In threshold units the runner part lowers all four thresholds by 0.031·M on average, ≈ −0.010·M − 0.042·S⁺ (R² 0.82), and spreads them by 0.029·M rms. That common part is exactly proportional to ζ_runner/M (my observation from the script's algebra), so the R² 0.82 is also a fit of ζ_runner/M on S⁺/M with intercept.

- **numbers:** Remove one part: level 0.598, runner 0.712, short 0.709, trans 0.736, h3 0.813, h2 0.877, clock 0.894, echo 0.930, alt 0.947. Keep two parts: runner + clock 0.584, runner + level 0.729, runner + short 0.527; keep level + runner + clock 0.803. Runner part: mean −0.031, rms 0.035, rms of differences 0.029 (level part: +0.125, 0.125, 0.037).
- **basis:** 400k N(0,1) sequences, seed 2929; h[o] split exactly into nine mode pieces, the piece's contribution through W_hh[comparators, eight wave neurons] subtracted from the comparators' pre-activations at every step. Sizes on states t = 0..8 with M_t > 0.3 and maximum at least one step old; fit of the common part on S⁺/M with intercept, centred R².
- **status:** lead only (the notebook marks e29 as not independently verified)

### 22. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md; numbers from outside the group: hide/rev2_S/s4_runner.py and s4_runner_out.txt (lab notebook, "Report review, round 2", bullet "Level and runner removal (3.5)"; s4_runner_out.txt lines 1-12)

Removing the runner piece of the state one step before a maximum is overtaken makes the network miss the old maximum: P(answer = old maximum) falls from 0.990 to 0.220 and the new maximum is named in 0.550. Putting neuron 5 back to its unperturbed values at the step of the new maximum and the next step restores 0.720, putting back the comparators and neuron 4 does not (0.165). The notebook's reading: "the runner removal goes through unit 5", not through the comparator thresholds as the first draft said.

- **numbers:** P(old maximum / new maximum / old runner-up): nothing put back 0.220 / 0.550 / 0.069; comparators + neuron 4 at t_r 0.165 / 0.636 / 0.062; neuron 5 at t_r, t_r+1 0.720 / 0.010 / 0.022; neuron 9 0.180 / 0.660 / 0.075; neurons 5 and 9 0.697; wave neurons at t_r (control) 0.734 / 0.000 / 0.086.
- **basis:** 1.5M N(0,1) sequences, seed 9401, 153,214 selected: new maximum at step t_r = 3..8, old maximum at least two steps old at t_r − 1 and the true final answer, old runner-up the final third, S_old > 0.2, M_old − S_old > 0.1. The piece ζ_runner·r_runner is subtracted from h at t_r − 1 and the run continued.
- **status:** unknown (one reviewer's script; it corrected the first draft's reading "since these hold the thresholds"; not rechecked by anyone else in the files I read)

### 23. not in any lead script of this group; origin: 1-algzoo-second-argmax-432/mechanistic-report/hide/r1_H_runnerup_events/h4_theta5.py and h4_theta5_out.txt; the lab notebook mentions only the correction of "the pulse terms of Θ₅" (h4_theta5.py lines 1-19; h4_theta5_out.txt lines 1-17 and 40-49; lab notebook, "Report review, round 1")

When all 13 non-pulse neurons are on at step t, neuron 5's pre-activation at t+1 is exactly w_5·x_(t+1) + 18.009·(x_t − Θ₅(t)), and Θ₅(t) = 0.01265·ζ_runner(t−1) − 0.02872·ζ_level(t−1) + terms of the other seven modes + pulse terms, with coordinates of h_(t−1) in raw units. So the runner coordinate of the previous state sets, together with the level, the value an input must exceed to fire neuron 5 one step later. On data the runner part of Θ₅ is (0.64–0.82)·S + (−0.01…0.25)·M by age of the maximum and the level part −(0.27–0.29)·M.

- **numbers:** Coefficients per unit coordinate: level −0.02872, runner +0.01265, clock 0.00365, h2 0.00958, alt −0.00171, h3 0.01132, short 0.00751, trans −0.00509, echo 0.00001 (pairs as 2|.|). Formula: coefficient = −λ_k·W_hh[5,o]·r_k/c5, c5 = W_hh[5,o]·w[o] = 18.0085. Pulse terms of c5·Θ₅: (−0.562, +0.284, +0.005)·h_(t−1)[4,5,9] and (−1.187, +0.421, −0.297)·h_t[4,5,9]. In units of w₄: 0.01265 × 10.157 = 0.1285 per unit of ζ_runner/w₄ (my conversion).
- **basis:** Weights only for the coefficients; the identity was checked to 4.3 × 10⁻¹⁴ on the 20.4% of steps t ≤ 8 with all 13 on (3 × 400k N(0,1) sequences, seeds 1007–1009).
- **status:** independently verified (coefficient reproduced by reviewers' scripts rev_R1_numbers/rev01_weights.py, rev2_N2/n2_weights.py, rev_R4_replicate/r02_unit5.py; reviewer R4 corrected the pulse terms)
