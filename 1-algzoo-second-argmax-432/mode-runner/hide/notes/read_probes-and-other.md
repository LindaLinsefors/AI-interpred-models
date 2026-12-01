# read_probes-and-other

## Summary

Of this group, only CLAUDE.md, rotate/clock_probes.md (one table row), one sentence of linear-probes-positive/report.md and e04 speak about the mode itself; the three archived probe reports, w-out-analasys/report.md and replica/README.md contain no statement about it (the probe reports give context only). What it holds: CLAUDE.md states ζ_runner ≈ w_4(1.9 M + 5.5 S⁺), equivalently w_4[7.4 M − 5.5 (M − S⁺)], without a time index (the level law beside it is explicitly M_(t−1)); a reviewer's recomputation, found while checking its status, gives 1.86 M + 5.57 S⁺ with centred R² 0.89 for maxima at least two steps old and 0.9 M + 5.6 S⁺ one step after a new maximum, so about a tenth of its variance was already known to lie outside (M, S⁺). How it is written: by the exact update rule (in units of w_4) it decays by 0.9735 per step and receives +0.101·x_t from every input, +1 per unit of neuron 4, +1.72 of neuron 5, −0.44 of neuron 9 and +1.41, −0.20, −5.38, +4.10 per unit of x_t − θ_k for each comparator that is off, so by construction it also depends on the current input and on the gates; e04's map for zeroed comparators leaves its own content (1.002) and moves level, clock, short-clock and transient content into it. What reads it: neuron 5's threshold ('Θ_5 ≈ 0.75S (from the runner coordinate)'), the comparator thresholds through the wave neurons (e29, lead only) and the scores, where its readout is about +0.01 to +0.12 on entries 0–8 and −0.79 on the newest entry; zeroing its part of h_9 drops quiet-state accuracy from 96.3% to 48.8% with x_9 named. Tensions in numbers: the eigenvalue is 0.9736 in CLAUDE.md line 83 (the paper's value) but 0.9735 (0.973486) wherever it is computed; 'Θ_5 ≈ 0.75 S' stands against the tape work's median 0.74 with range 0.45–0.85 ('a median, not a law') and the reviewer's 0.72 S − 0.03 M; and e04's 'half of ℓ_runner on the comparators' depends on the scale of each neuron (0.05–0.51, verifier V5). Tensions in readings: e49 (lead only) calls the large ablation cost 'a counterweight effect, not a role in choosing among old inputs', while e42–e48 and a verifier find that tape + runner repairs the cases where the runner-up came after the maximum and is 3–4 steps old (17% → 7% wrong); and the positive-only probe report ties the colleague's 'slowly leaking runner-up level' to the fading 3rd-max readout, although the law has no third value and the 2nd-max readout shows no decay. Context from the probes: the second largest value is linearly readable from h_t with R² 0.84–1.00 per step and 0.89–0.91 with one shared probe once states with a non-positive second largest are left out (0.75–0.80 with them, which had looked like drift of the direction); it gets harder to read late in the sequence even with per-step probes, and from t = 5–6 on S_(t−1) is read better from h_t than S_t (at t = 9: 0.84 against 0.81 shared, 0.88 against 0.84 per step). That probe rests on neurons 2 (+), 7 (−), 8 (+), then 5 (+) and 0 (−), the same neurons and signs as the largest entries of ℓ_runner (+5.08, −4.15, +3.38, neuron 0 −1.66); my hand cosine on the 13 non-pulse neurons is about 0.96 with the S_t probe and 0.87 with the S_(t−1) probe, a comparison that no file contains and that needs a script. Nothing in this group measures the variance of ζ_runner at fixed (M_t, S_t, M_(t−1), S_(t−1)) or says whether it follows S_t or S_(t−1), the runner coordinate is not on CLAUDE.md's list of open questions, and since the bias-free network is scale-equivariant (CLAUDE.md line 50) ζ_runner is homogeneous of degree 1 in the inputs, so a scale-free form such as c·(M − S)/M can only describe ζ_runner/M. All sources are given relative to the workspace root C:/Users/linda/VS Code Workspace/AI interpred models; the entries marked 'outside this group' were read only to settle a status or follow a pointer, and those folders were not searched completely.

## Statements

### 1. CLAUDE.md (Findings so far, bullet 'Rotation modes' (line 83) and line 92; same mode in 1-algzoo-second-argmax-432/rotate/clock_probes.md, table 'Eigenmodes of W_hh' (line 66), and in 1-algzoo-second-argmax-432/hide/rotate/clock_probes.py lines 26–28)

Among the real eigenvalues of W_hh on the 13 non-pulse neurons, 1.0098 is called 'max level' and 0.9736 'runner-up level'. The eigenvalues are 'the papers' Table 2, which I verified'; only the names 'fast decay' (0.231) and 'null' (0.001) 'are ours', so 'runner-up level' is the colleague's name.

- **numbers:** CLAUDE.md line 83: 0.9736 (max level 1.0098). clock_probes.md prints the computed value |λ| = 0.9735, arg λ = 0.00° (max level 1.0099). Exact value 0.973486 (mechanistic-report/hide/outputs/e01_resting_modes.txt line 34; verifier V5, mechanistic-report/hide/notes/v_V5_modes.md line 23).
- **basis:** numpy eigendecomposition of W_hh restricted to the 13 non-pulse neurons. 0.9736 and 1.0098 are the paper's values, hard-coded in clock_probes.py only to pick the nearest computed eigenvalue for each row label; 0.9736 is not the rounding of 0.973486.
- **status:** independently verified

### 2. 1-algzoo-second-argmax-432/rotate/clock_probes.md (Section 'Eigenmodes of W_hh': conventions (lines 54–56) and row 'runner-up level' (line 66); summarised in CLAUDE.md line 92)

Row 'runner-up level': arg λ = 0.00°, |λ| = 0.9735, 'coherence with a₁' = 1.00, which for a mode with ω = 0 'only says how consistently c_m keeps one sign' (c_m = ℓ_m† h is the mode coordinate, 'positive on average'). In its right eigenvector, with that sign, neurons 0, 12, 11, 14, 10 fall when the coordinate rises and neurons 2, 1, 7, 6, 8 rise; neurons 3, 13, 15 are below 0.25 of the row maximum.

- **numbers:** Entries relative to the largest, decoded from the cell colours and arrows; they equal mechanistic-report/hide/outputs/e01_resting_modes.txt lines 35–48 up to the overall sign: n0 −1.000, n12 −0.902, n11 −0.775, n14 −0.702, n10 −0.686, n2 +0.549, n1 +0.326, n7 +0.307, n6 +0.266, n8 +0.259, n3 +0.211, n13 +0.205, n15 −0.192. Scaled by hand to ℓ_runner·r_runner = 1 (normalisation of modes.py): r_runner = n0 −0.165, n12 −0.149, n11 −0.128, n14 −0.116, n10 −0.113, n2 +0.091, n1 +0.054, n7 +0.051, n6 +0.044, n8 +0.043, n3 +0.035, n13 +0.034, n15 −0.032; length 0.336 (modes/report.md line 68: 0.34).
- **basis:** hide/rotate/clock_probes.py, mode_rows(): numpy eig of W_hh on the 13 non-pulse neurons; coherence = |mean c| / mean |c| over the states with a₁ ≥ 1 (a₁ = steps since the maximum) of 200k N(0,1) training sequences, all t pooled, no positivity filter. The scaling to the modes.py normalisation is this reader's hand arithmetic.
- **status:** lead only

### 3. CLAUDE.md (Findings so far → 'Mechanistic account' → Laws (line 105); notation in line 100)

'Runner ≈ w_4(1.9M + 5.5S⁺)', listed next to 'Level ≈ 0.936 w_4 max(M_(t−1), 0) (lags one step)'. The runner law is written without a time index and without any statement about a lag; by the notation line, M and S are the largest and second largest of x_0..x_t.

- **numbers:** 1.9 and 5.5, in units of w_4 = 10.157; equivalent form (algebra): w_4[7.4 M − 5.5 (M − S⁺)]. Found while checking the status (outside this group): mechanistic-report/hide/notes/rev_N2_sections4to5.md line 166, a reviewer's recomputation: runner/w_4 = 1.86 M + 5.57 S⁺ for maxima at least 2 steps old; by age of the maximum 2..9: (1.7–2.0) M + (4.9–6.0) S⁺; 0.9 M + 5.6 S⁺ at age 1; centred R² 0.89; arms C, D, H had (0.9–2.0) M + (4.9–6.4) S. notes/r1_F_record_event.md line 149: at a new maximum the stored value goes 'from about 5.5 S0 to 8.2 M0 in units of w4'.
- **basis:** CLAUDE.md gives no method (it summarises mechanistic-report/report.md); inputs N(0,1). The draft had '(2M + 5S), roughly', which reviewer N2 flagged as 'Unsourced as written; no verifier number'; it was replaced in review round 2 (notes/lab_notebook.md line 194), and the sceptic reviewer supports 'about w₄(1.9 M + 5.5 S⁺)' (notes/rev_S_sceptic.md line 21). The law is not among the 33 claims of notes/claims_for_verification.md.
- **status:** independently verified

### 4. CLAUDE.md (Findings so far → 'Mechanistic account' → 'Mode coordinates and exact update rule' (line 104); coefficients in 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md line 201 (outside this group, followed from CLAUDE.md's pointer))

Exact update rule for every mode coordinate: ζ_m(t) = λ_m ζ_m(t−1) + (ℓ_mᵀ w[o]) x_t + Σ_{n∈{4,5,9}} (ℓ_mᵀ W[o,n]) h_(t−1)[n] + Σ_{k∈{1,6,7,8}} ℓ_m[k] g_k [x_t − θ_k]₊ + Σ_{n∈wave} ℓ_m[n] [−a_t[n]]₊, with θ_k the threshold of comparator k, g_k = |w_k| and a_t the pre-activation. So besides its decay, the runner coordinate is changed by every input x_t, by the pulses of neurons 4, 5, 9 one step later, by every comparator that is off and by every clipped wave neuron.

- **numbers:** Runner mode, in units of w_4 (lab notebook): λ = 0.9735; input +0.101 per unit of x_t; neuron 4: 1 (by the normalisation); neuron 5: +1.72; neuron 9: −0.44; comparators 1, 6, 7, 8 off, per unit of x_t − θ_k: +1.41, −0.20, −5.38 (exact −5.3848), +4.10, sum −0.08; |r_runner|/|r_level| = 0.076. No coefficients are listed for the clipped wave neurons.
- **basis:** Identity from the weights in the normalisation of modes.py; 'added in the review, coefficients recomputed by the lead'; the comparator-7 value was corrected on 2026-11-20 from −5.39 (e30). Verifier V5 independently gives the input coefficient 0.1010 and checks the linear part on exact-linear steps for the clock coordinate to 1.6e−14 (notes/v_V5_modes.md lines 24, 57).
- **status:** lead only

### 5. CLAUDE.md (Findings so far → 'Mechanistic account' → Units (line 103); 'What the tape stores' → terms (line 114) and Formulas (line 120))

Neuron 5 is 'a fifth comparator one step late, threshold Θ_5 ≈ 0.75S (from the runner coordinate)'; its pulse writes a score. The tape account defines a contender as an input that on arrival was positive and above 0.75 of the then runner-up, and gives u_5 (the activation of neuron 5) ≈ 18 (x_p − Θ)₊ with 'Θ ≈ 0.74 of the then runner-up in the median (0.45–0.85)'.

- **numbers:** 0.75 S; median 0.74, range 0.45–0.85; contenders are 'the inputs after which unit 5 fired, in 91% of states'; gain 18. Outside this group: notes/rev_N2_sections4to5.md line 166: the report's formula gives Θ_5 = 0.72 S − 0.03 M from 1.9M + 5.6S⁺ (0.64 S − 0.02 M from 2M + 5S). notes/tv_E_dictionary.md lines 113–116 (58,434 late inputs between 0.5 S and S in quiet final states): neuron 5 fired for 46%; by x_p/S: 6% (0.5–0.6), 13%, 33% (0.7–0.75), 58% (0.75–0.8), 89%, 100% (0.9–1); the tape formula with Θ = 0.75 S has R² 0.566, median error 57%.
- **basis:** CLAUDE.md states it without method. The spread comes from the tape investigations (N(0,1), each independently verified). In the other direction a pulse of neuron 5 adds +1.72 per unit to the runner coordinate (lab_notebook.md line 201), so the dependence runs both ways.
- **status:** corrected later (by the tape work of 2026-11-23/24: Θ_5/S has median 0.74 and range 0.45–0.85; verifier E: 'excess over three quarters of the runner-up' is a median, not a law)

### 6. CLAUDE.md (Layout → modes/ (line 24); figures 1-algzoo-second-argmax-432/modes/mode_readouts.png, mode_norm_hist.png, zeta_hist.png and modes/report.md lines 22, 68)

The runner mode's piece of the scores, U[:,o] W_hh[o,o] p_m(h_9) with p_m the mode's part of the final state, has a norm with median 61.4 over 200k N(0,1) inputs and 17.6 when index 9 (the entry of the newest input) is left out. Only level (32.4 → 18.1) and echo (0.037 → 0.0094) behave like this; the other six modes change by under 4%. zeta_hist.png shows the distribution of ζ_m(9)·‖r_m‖ over 10⁶ inputs.

- **numbers:** ‖r_runner‖ = 0.34 (level 4.40, echo 0.15). Read off the figures by eye: U[:,o] r_runner ≈ +0.01 to +0.12 on indices 0–8 and ≈ −0.79 on index 9; ζ_runner(9)·‖r_runner‖ is unimodal with its peak near 25 and its 0.5% and 99.5% quantiles near −1 and 62, i.e. ζ_runner(9) ≈ 7 w_4 at the peak and almost never negative. With the law, −0.79·w_4·5.5 ≈ −44 per unit of S⁺ on the newest entry (arithmetic).
- **basis:** modes/hide/plot_mode_norm_hist.py (200k final states), plot_zeta_hist.py (10⁶), plot_mode_readouts.py; normalisation of modes.py; figure values read by this reader. The same readout pattern in words: notes/r1_F_record_event.md line 149 ('nearly position-blind in the readout (0.0-0.1 on positions 0-8, -0.8 on 9)') and verifier V5 (size over positions 0–8 after removing the mean 0.108 per unit coordinate, 0.82 over all ten: 'position 9 sees them').
- **status:** lead only

### 7. CLAUDE.md (Findings so far → 'Zero-ablation of the parts of h_9 on quiet final states' (lines 130–134))

Zeroing the runner part of h_9 (its piece of the scores is subtracted, nothing is re-run) lowers accuracy on quiet final states from 96.3% to 48.8%, the largest single cost after short (46.1%), and the network then names x_9 (47% of states). Level, runner and echo cancel on the entry of x_9: their shares of the runner-up's margin over x_9 are runner +49 M, echo +24 M, level −23 M. 'So the runner mode's large single cost is a counterweight effect, not a role in choosing among old inputs.'

- **numbers:** 96.3% → 48.8%; zeroing runner + echo 16%, runner + level 73%, all three 90%; nested best sets to keep: short 41%, + h3 62%, + h2 79%, + alt 84%, + trans 88%, + runner 91%, + clock 95%, + echo 96.9%. For comparison, verifier V5 on all final states: deleting the runner piece changes 44.5% of answers (notes/v_V5_modes.md line 70).
- **basis:** mechanistic-report/hide/e49_quiet_ablation.py, N(0,1), quiet final states (maximum and runner-up at least two steps old, runner-up positive; 61% of final states), all 4096 subsets of twelve parts; written up in mechanistic-report/quiet_predictions.md. 'Lead's script only, not independently verified.'
- **status:** lead only

### 8. CLAUDE.md (Findings so far → 'Errors of the tape piece' → Repairs (line 127))

Adding the runner mode's piece to the tape piece of the scores repairs the tape piece's errors where the runner-up is at x_5 or x_6: 17% → 7% wrong. Tape + runner + clock + trans is wrong in 5.2% overall (full score 3.7%).

- **numbers:** 17% → 7%; 5.2% against 3.7%; for comparison tape + trans: runner-up at x_7 49.6% → 16.7%; tape + clock: runner-up at x_0..x_4 8.8% → 5.3%. Outside this group, a verifier's own run (notes/tv_F_unit.md lines 42–44, seed 9101) confirms 'runner where it arrived after the maximum and is 3-4 steps old': tape 0.829, 0.871 → + runner 0.933, 0.962; best single completing part over 56 cells (a_M, a_S): clock in 18, runner in 18, trans in 15, level in 4, pulse in 1.
- **basis:** mechanistic-report/hide/e42–e48 (lead's scripts; answer = argmax of pieces of the scores at t = 9, quiet final states, N(0,1)); written up in mechanistic-report/tape_v2_suplement.md.
- **status:** lead only

### 9. 1-algzoo-second-argmax-432/linear-probes-positive/report.md (Section 'The same probes, scored by steps since the k-th value last changed', bullet '3rd max' (line 110); CLAUDE.md line 70)

The R² of the 3rd-max probe falls with the time u_3 since the third largest value was set, and the report comments: 'This matches the paper's picture of a slowly leaking runner-up level: whatever h_t holds about the 3rd max fades as it ages.' This is the only sentence in the four probe reports that refers to the mode.

- **numbers:** 3rd max: R² 0.70–0.71 at u_3 ≤ 1 → 0.50–0.53 at u_3 = 5–7 (window x_0..x_t), 0.68 → 0.43 (window x_0..x_(t−1)); at fixed t = 9: 0.73 → 0.53; mean squared error 0.039 → 0.070. The 2nd max shows no such decay (0.84 at u_2 = 0, then 0.87–0.93).
- **basis:** hide/linear-probes-positive/by_update_age.py: the shared positive-only probes, held-out states grouped by u_k = min(a_1..a_k); N(0,1). The mode itself was not measured; the link is an analogy.
- **status:** lead only

### 10. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e04_left_vectors.txt (Lines 1–15 (column 'runner') and 17–19; script mechanistic-report/hide/e04_left_vectors.py lines 8–22; claim M2 in notes/claims_for_verification.md line 50)

The dual vector ℓ_runner (ζ_runner = ℓ_runner·h[o], scaled so that ℓ_runner·W_hh[o,4] = 1) is largest on neuron 2 (+5.08), comparator 7 (−4.15) and comparator 8 (+3.38), then neuron 0 (−1.66) and comparator 1 (+1.36). 50.6% of its squared norm is on the four comparators (level 4.1%, clock 96.6%).

- **numbers:** ℓ_runner by neuron: n0 −1.658, n1 +1.355, n2 +5.081, n3 +0.453, n6 −0.187, n7 −4.153, n8 +3.381, n10 −0.106, n11 −0.546, n12 −0.762, n13 −0.053, n14 −0.466, n15 −0.094; length 7.77 (arithmetic); share of neuron 2 alone 0.427 (rev_R1_numbers/rev01_weights_out.txt line 57).
- **basis:** Exact linear algebra on the weights (modes.py: rows of the inverse eigenvector matrix of A = W_hh[o,o], rescaled); no data.
- **status:** corrected later (by verifier V5, notes/v_V5_modes.md lines 17, 29, 55, 89: the entries and the 0.506 reproduce, but the share depends on the scale of each neuron: 0.438 with unit-rms neurons (0.428 in V8), 0.496 unit-std, 0.047 with unit-norm readout columns, 0.321 under a random rescaling; 'Not robust: runner'; 'M2 has no invariant meaning as stated')

### 11. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e04_left_vectors.txt (Lines 28–42 (matrix P), row and column 'runner'; script lines 24–46; read in notes/lab_notebook.md line 25)

P = L·E·R is the map 'set the four comparators to zero' in mode coordinates (row = coordinate after, column = coordinate before; docstring: 'as at a new maximum'). The runner coordinate keeps its own content (1.002) and receives content of other modes: runner_after = 1.002·runner + 0.406·level + 1.459·Re z_clock + 4.447·Im z_clock − 2.723·Re z_short + 5.345·trans + terms of size ≤ 0.164. The lab notebook's reading: 'Zeroing comparators maps the clock mostly into h2/alt/h3/short/runner'.

- **numbers:** Row 'runner': level 0.406, runner 1.002, clock.re 1.459, clock.im 4.447, h2.re −0.030, h2.im 0.164, alt −0.010, h3.re −0.020, h3.im 0.006, short.re −2.723, short.im 0.088, trans 5.345, echo −0.009. Column 'runner' (where one unit of runner coordinate goes): runner 1.002, echo −0.607, all others of size ≤ 0.019.
- **basis:** Exact linear algebra in real 13×13 bases (a complex pair as (Re z, Im z)); normalisation of modes.py; saved in e04_real_basis.npz. It is a linear map on a state, not the ReLU step, and only 10% of states are in the resting gate pattern. Reader's note, not in any file: since z_clock scales with the gap M − S⁺, this row is a candidate route by which a new maximum writes the old gap into the runner coordinate; untested.
- **status:** lead only

### 12. CLAUDE.md (Layout line 34 (e41); Findings so far → 'What the tape stores' (lines 115, 117, 119))

Statements about the 'rest' (the state without the tape modes alt, short, h2, h3, i.e. level, runner, clock, trans, echo and the pulse neurons), which contains the runner mode but is not it: the rest does not mark where the runner-up is, and the slope of the scores in x − S is about 0 in the rest for entries of age ≥ 4. The rest does remove two thirds of the per-entry offsets of the tape piece.

- **numbers:** Bump at the runner-up's entry: 0.1 M_t in the rest piece against 16 M_t in the tape piece; age of the runner-up decoded from the rest 0.30–0.35 (linear) and 0.55–0.74 (flexible), against 0.90 and 0.95 from the tape; the rest piece alone names the runner-up in 5.7% of quiet final states (tape piece 84.0%, full score 96.4%); with the rest added, runner-up on top 84% → 97%; the tape does not hold the scale (R² 0.45).
- **basis:** Investigations behind mechanistic-report/tape_v2.md (six, each independently verified; N(0,1), quiet final states); e41 is the lead's script.
- **status:** independently verified

### 13. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/v_V5_modes.md (Outside this group (read to settle the status of e04): lines 9, 24, 39, 70, 73, 76, 90, 94)

Verifier V5 on the runner mode: on an exact-linear step an input x_t = 1 adds 0.101 w_4 to the runner coordinate (echo 15.3 w_4, level 0.0044 w_4). Its readout is small only among positions 0–8 and 'position 9 sees' it; deleting its piece of h_9 changes 44.5% of answers, but 'The mode pieces of the final logits cancel strongly ... so single-mode deletion rates are upper bounds'. On data the runner piece is, with the echo piece, most of what the level piece leaves of the orbit's centre.

- **numbers:** Readout size per unit coordinate after removing the mean: 0.108 over positions 0–8, 0.82 over all ten (level 0.331 and 2.27); rms on final states over positions 0–8: runner 9.5, level 5.0, clock 12.6, short 87.1, total 69.0; deletion: runner 44.5%, short 49.8%, h3 31.1%, h2 30.4%, trans 22.5%, level 12.4%, clock 7.4%; ratio |total|/(|comparator part| + |wave part|) of the readout 0.864 (clock 0.0575); orbit centre on the impulse: runner piece 7.7 against level piece 42.7; on data the centre's residual after the level piece is 0.41 / 0.48 / 0.60 of its norm for relative gap > 0.6 / 0.3–0.6 / < 0.3, and 0.28 / 0.16 / 0.17 after the level and runner pieces.
- **basis:** V5's own code; weights-only numbers exact; data numbers on N(0,1), seeds 5020/5021 (400k sequences, all final states) and 5040/5041.
- **status:** independently verified

### 14. 1-algzoo-second-argmax-432/mechanistic-report/hide/notes/lab_notebook.md (Outside this group (reached through CLAUDE.md's pointers in lines 104 and 108): line 193 (review round 2) and line 205 (e29))

Review round 2: removing the runner mode during the run acts through neuron 5 ('the runner removal goes through unit 5 (restoring unit 5: 72%)'), unlike the level removal, which is the loss of the offset. e29: the wave neurons' feedback into the comparator thresholds contains a runner part; removing it at every step gives accuracy 0.712 (intact 0.953), and its common part is ≈ −0.010 − 0.042·S⁺/M in units of M (R² 0.82).

- **numbers:** e29, accuracy with one mode's part of that feedback removed: level 0.598, short 0.709, runner 0.712, transient 0.736, h3 0.813, h2 0.877, clock 0.894, echo 0.930, alt 0.947; runner part of the thresholds: mean −0.031 M, rms difference between the four thresholds 0.029 M.
- **basis:** e29_satellite_feedback.py, 400k sequences, 'intervention, not independently verified'. The conditions of the 72% figure (report section 3.5) were not read here.
- **status:** lead only

### 15. 1-algzoo-second-argmax-432/archived-probed/linear-probes-for-every-t/report.md (Summary; 'Values: R² of a linear regression' (table and bullets, lines 52–73); Checks (lines 98–103); figure probe_weights_t9.png; CLAUDE.md lines 55–60)

CONTEXT: With a separate affine probe on h_t at every step, the second largest value is 'mostly linear': from t = 3 on, R² is 0.85–0.93 for the second largest of x_0..x_t (S_t) and 0.81–0.93 for the second largest of x_0..x_(t−1) (S_(t−1)). 'The two variants move in opposite directions with t', and at t = 9 S_(t−1) is the better-read one (0.89 against 0.85).

- **numbers:** S_t, t = 1..9: 1.00, 0.88, 0.89, 0.93, 0.93, 0.91, 0.88, 0.86, 0.85; S_(t−1), t = 2..9: 0.95, 0.81, 0.84, 0.89, 0.92, 0.93, 0.92, 0.89; probe pooled over t: 0.80 and 0.75; control (second largest from the true maximum alone): 0.22–0.40. Weights at t = 9 (w_n·σ_n, σ_n = spread of neuron n; read from the figure): S_9: n7 −1.02, n2 +0.59, n6 +0.45, n8 +0.37, n0 −0.28, n5 +0.17, n1 +0.16; S_8: n7 −0.77, n2 +0.58, n6 +0.37, n0 −0.33, n8 +0.29, n5 +0.20.
- **basis:** hide/linear-probes-for-every-t/linear_probes.py: N(0,1), 200k training and 50k held-out sequences, seed 0, affine least squares, no states left out. Targets matched an independent implementation on 60,000 cells; 16 R² cells recomputed with another seed and code within 0.007; value-probe weights stable across seeds within 0.02 (CLAUDE.md line 60).
- **status:** independently verified

### 16. 1-algzoo-second-argmax-432/archived-probed/linear-probes/report.md (Summary (line 16); 'Values' table and scatter bullets (lines 58–72); 'Probe weights' (line 118) and figure probe_weights.png; 'Comparison with per-step probes'; CLAUDE.md line 62)

CONTEXT: One affine probe shared by all t (no states left out) reads the second largest value with R² 0.80 (S_t) and 0.75 (S_(t−1)) over all t; it peaks at middle t and falls to 0.67 and 0.62 at t = 9, where a separate probe reaches 0.85–0.89, 'so the readout for the 2nd max drifts over the sequence'. In the scatter the early-t predictions stay flat near −0.3 to −0.7 and the late-t band is steep but shifted from y = x.

- **numbers:** S_t, t = 1..9: 0.28, 0.75, 0.85, 0.86, 0.83, 0.78, 0.72, 0.69, 0.67; S_(t−1), t = 2..9: 0.12, 0.65, 0.78, 0.83, 0.84, 0.81, 0.75, 0.62; control from the true maximum: 0.44 over all t. Weights w_n·σ_n (report: n2 0.86–1.05, n7 −0.39 to −1.31, n8 0.58–0.70; single values read from the figure): S_t: n7 −1.31, n2 +1.05, n8 +0.70, n6 +0.34, n5 +0.20, n14 −0.18, n0 −0.14; S_(t−1): n2 +0.86, n7 −0.60, n8 +0.58, n11 −0.45, n0 −0.42, n5 +0.27.
- **basis:** hide/linear-probes/linear_probes.py, same data as the per-step analysis. Archived; its reading of the drift was revised by the positive-only variant.
- **status:** superseded

### 17. 1-algzoo-second-argmax-432/linear-probes-positive/report.md (Summary (lines 8, 17); 'Values' table (lines 43–50) with hide/linear-probes-positive/probe_r2.csv; by-update section (line 109) with by_update_age.csv; CLAUDE.md lines 65–71)

CONTEXT: Leaving out the states whose second largest value is ≤ 0 raises the shared probe's R² over all t from 0.80 to 0.89 (S_t) and from 0.75 to 0.91 (S_(t−1)): 'a large part of what looked like "drift with t" in the unfiltered shared probes was in fact negative values, which the network barely represents.' The R² still falls at late t (0.81 and 0.84 at t = 9), and from t = 5 on S_(t−1) is read better from h_t than S_t.

- **numbers:** S_t, t = 1..9: 0.949, 0.920, 0.940, 0.943, 0.919, 0.881, 0.848, 0.826, 0.809; S_(t−1), t = 2..9: 0.827, 0.864, 0.895, 0.928, 0.937, 0.928, 0.899, 0.837; control from the true maximum 0.36 and 0.35. By steps u_2 since the top two last changed: S_t 0.837 at u_2 = 0, 0.91–0.93 at 1–5, 0.87–0.88 at 6–8; S_(t−1) 0.884 at u_2 = 1 rising to 0.93–0.95 at 4–8. Kept fraction of states = P(Bin(n, ½) ≥ 2), n = window length.
- **basis:** hide/linear-probes-positive/linear_probes.py: one (w, b) per target on the kept states of all t, N(0,1), 200k/50k sequences, seed 0; the filter is applied per state to training and scoring.
- **status:** lead only

### 18. 1-algzoo-second-argmax-432/archived-probed/linear-probes-for-every-t-positive/report.md (Summary (lines 8, 11); 'Values' table and bullets (lines 27–40); 'Probe weights at t = 9' (line 77) and figure probe_weights_t9.png)

CONTEXT: With the positive-only filter and a separate probe per step, 'The 2nd max falls with t from about 0.99 to 0.84–0.88, even with a separate probe at each step. It is harder to read late in the sequence.' At t = 9 the filter changes almost nothing, because only 0–2% of the states are excluded there.

- **numbers:** S_t, t = 1..9: 1.00, 0.99, 0.99, 0.98, 0.95, 0.90, 0.87, 0.86, 0.84; S_(t−1), t = 2..9: 1.00, 0.97, 0.94, 0.94, 0.94, 0.94, 0.92, 0.88. So at t = 9 the shared positive-only probe (0.81, 0.84) is only 0.03–0.04 below the per-step probe: little of the late loss is drift of the direction. Weights at t = 9 (w_n·σ_n, read from the figure): S_9: n7 −1.00, n2 +0.57, n6 +0.44, n8 +0.36, n0 −0.27, n5 +0.17; S_8: n7 −0.76, n2 +0.56, n6 +0.36, n0 −0.32, n8 +0.29, n5 +0.20.
- **basis:** hide/linear-probes-for-every-t-positive/linear_probes.py; same data and fits as the per-step analysis, with the per-state filter.
- **status:** lead only

### 19. 1-algzoo-second-argmax-432/linear-probes-positive/report.md ('Probe weights' (lines 120–124) and figure probe_weights.png; CLAUDE.md line 60)

CONTEXT: The shared positive-only probes for the 2nd and 3rd largest value 'use unit 2 (0.050–0.062) and unit 7 with a negative sign (−0.028 to −0.070). The 2nd max also uses unit 8 (0.035–0.048), unit 5 (0.026–0.037) and unit 0 (−0.020 to −0.040)' (raw weights on h_n). Neuron 2 'is large in all three value probes, so it acts as a general level'.

- **numbers:** Read from the figure's cell labels. S_t probe: n7 −0.070, n2 +0.062, n8 +0.048, n5 +0.026, n0 −0.020, n6 +0.018, n9 +0.012, n14 −0.010, n4 +0.009, all others of size ≤ 0.007. S_(t−1) probe: n2 +0.054, n0 −0.040, n7 −0.039, n5 +0.037, n8 +0.035, n9 −0.028, n11 −0.023, n3 +0.016, n6 +0.016, all others ≤ 0.009. For comparison the maximum's probe: n4 +0.097 (only with x_t in the window), n2 +0.046, n9 −0.028.
- **basis:** hide/linear-probes-positive/probe_weights.py from value_probes.npz (raw w_n of ŷ = Σ w_n h_n + b).
- **status:** lead only

### 20. 1-algzoo-second-argmax-432/linear-probes-positive/report.md ('Did the k-th max just update?' (lines 128–183), in particular the bullet '2nd max changed, s = t' (line 182); CLAUDE.md lines 72–80)

CONTEXT: 'The value of the 2nd max changed at step t' (x_t above S_(t−1)) is linearly readable from [h_(t−1), x_t] with accuracy 0.97–1.00; the classifier weights are neuron 7 (+15), x_t (+14), neuron 2 (−12) and neuron 8 (−9): 'Together they test x_t against a runner-up threshold', and these four features alone reach 0.96 against 0.98. 'x_t is the new 2nd max' (the interval S_(t−1) < x_t < M_(t−1)) is not linear in [h_(t−1), x_t] but is linear in h_t (0.97–0.99).

- **numbers:** Weights are log-odds per standard deviation of each feature; refits with two more seeds moved every weight by less than 5% of the row's largest; a gradient-boosted tree on [h_(t−1), x_t] reaches 0.98 for the interval event.
- **basis:** hide/linear-probes-positive/update_probes.py: logistic regression (C = 10, standardised features) shared by all steps, N(0,1), states kept only if the 2nd largest of x_0..x_s is > 0.
- **status:** lead only

### 21. 1-algzoo-second-argmax-432/mechanistic-report/hide/outputs/e04_left_vectors.txt compared with 1-algzoo-second-argmax-432/linear-probes-positive/probe_weights.png (This reader's comparison; no file in this group contains it)

CONTEXT: No file compares the 2nd-max value probe with ℓ_runner. Done by hand here: on the 13 non-pulse neurons the raw weights of the shared positive-only S_t probe and ℓ_runner have the same three leading neurons with the same signs (2 +, 7 −, 8 +) and a cosine of about 0.96; the cosine is about 0.87 for the S_(t−1) probe, 0.86 for the 3rd-max probe and 0.66 for the maximum's probe (the maximum's probe against ℓ_level: about 0.98). The update-event classifier's 'runner-up threshold' has the same signs on neurons 2, 7, 8.

- **numbers:** (n2, n7, n8, n0, n1): ℓ_runner = +5.08, −4.15, +3.38, −1.66, +1.36; S_t probe = +0.062, −0.070, +0.048, −0.020, +0.006; [ℓ_runner − 2.03·ℓ_level]/(5.5·w_4), the readout of S⁺ implied by the two laws, = +0.076, −0.073, +0.062, −0.031, +0.023. The probes' weights on pulse neurons 5 and 9 have no counterpart in ℓ_runner; with them counted the cosines are 0.93 and 0.78. At t = 9 the per-step probe also has +0.44·σ on comparator 6, where ℓ_runner has −0.19.
- **basis:** Hand arithmetic by this reader from the printed e04 entries and the figure's 3-decimal cell labels; cosine in raw neuron coordinates, which depends on the scale of each neuron (V5's caveat). No script was run; the correlation between ζ_runner and the probe's output on data has never been computed.
- **status:** unknown
