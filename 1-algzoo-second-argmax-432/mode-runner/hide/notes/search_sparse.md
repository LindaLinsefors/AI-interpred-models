I wrote cand_sparse.py with four formulas. All were fitted on seeds 300–315 (16M states) and chosen on seeds 400–407 (8M states); the bench was used only for the final numbers. The best ones match the lead's much larger models: sparse_16 reaches 3.73% with 16 parameters. On your guess: 42.75° is the right frequency, but the term needs a phase, the variable e defined below, and it belongs on the S⁺ coefficient rather than as a common factor.

**Notation**
- P = max(M_{t−1}, 0), Q = max(S_t, 0).
- e = |aS − aMp| when aS ≠ aMp, and e = aMp when aS = aMp. It is the age of the older input of the pair at the event that made the pair: the maximum's age when the runner-up arrived, or the old maximum's age when it was overtaken.
- m = min(aS, aMp) when aS ≠ aMp, and m = 0 when aS = aMp: steps since that event.
- d = 0.9735^m, ω = 42.75°, and [·] is 1 if the condition holds, else 0.
- Configurations: "after" is aS < aMp, "before" is aS > aMp, the diagonal is aS = aMp (x_t is a new maximum).
- 42.75° (main clock angle) and 0.9735 (mode-runner eigenvalue) are taken from the network and not counted as parameters. If you count them, add 2 to sparse_3, sparse_5 and sparse_16, and 1 to sparse_9.

**The formulas**
1. **sparse_3** (3 parameters):
   y ≈ (1.3766·[aMp ≥ 2] + 0.8232·sin(ω·e))·P + 6.2498·0.9735^aMp·Q
2. **sparse_5** (5 parameters):
   y ≈ (1.8443 − 0.7697·d·[aMp = 1])·P + (1.1645·d·sin(ω·e) + B₀)·Q,
   with B₀ = 5.9333·d if m ≥ 2, and B₀ = 4.7901·0.9735^aMp if m ≤ 1.
3. **sparse_9** (8 amplitudes plus a fitted ω₉ = 38.3°):
   y ≈ −0.2434 + (0.9050 + 1.1451·d·[aMp ≥ 2] + 0.2137·sin(3ω₉·e))·P + (1.6085·d·sin(ω₉·e) + 1.3369·[aMp = 1 < aS] + B₀)·Q,
   with B₀ = 5.6019·d if m ≥ 2, and B₀ = 3.9967 if m ≤ 1.
4. **sparse_16** (16 parameters, ω = 42.75°): y ≈ −0.2527 + A·P + B·Q, with
   - A = 2.0814·d − 1.2975·[aMp = 1] + 0.1846·d·cos(ω·e)·[after] + 0.3560·d·sin(ω·e)·[aS ≥ aMp] + 0.1863·sin(3ω·e)·[m ≤ 1]
   - B = sin(ω·e)·(1.4672·d if aMp = 1, else 1.0516) + 0.2981·cos(2ω·e) − 0.3687·[before] + [aMp = 1 < aS]·(1.0647 + 0.4006·sin(2ω·e)) − 0.3889·[m = 0] + (6.1915·d if m ≥ 2; 4.9423·0.9735^aMp − 0.5796·d·cos(ω·e) if m ≤ 1)

**Bench results** (from report(); variance left as a share of Var(y) = 16.475, with the four configurations adding up to the total)

| | all states | new maximum (aS = aMp) | new runner-up (aS = 0) | after (0 < aS < aMp) | before (aS > aMp) |
|---|---|---|---|---|---|
| best possible | 3.49% | 1.06 | 0.89 | 0.73 | 0.81 |
| sparse_3 | 6.84% | 1.87 | 1.55 | 1.91 | 1.52 |
| sparse_5 | 4.81% | 1.33 | 1.18 | 1.02 | 1.27 |
| sparse_9 | 3.97% | 1.13 | 1.01 | 0.89 | 0.94 |
| sparse_16 | 3.73% | 1.10 | 0.96 | 0.81 | 0.86 |

The mean lack of fit is 0.552, 0.217, 0.079 and 0.039 (±0.003 or less). For comparison, the lead's free fit per cell (about 170 parameters) leaves 3.71%. The lead's grouped free-table model leaves 3.73%, and the harmonic models with 23–43 parameters leave 4.3%–3.9%.

**How the forms were chosen**
- I reduced the data to sufficient statistics per cell (aMp, aS), 90 cells. Any model of the form (value factor) × (function of the ages) can then be fitted exactly as a 432-dimensional regression.
- The dictionaries crossed the value factors P, Q, M_{t−1}, S_t and 1 with:
  - masks: after, before, diagonal, m = 0, m = 1, m ≥ 2, aMp = 1 and aMp ≥ 2;
  - shapes: 1; cos and sin of k·ω·e, of ω·aMp, of ω·aS and of ω·(aS − aMp); ρ^m, ρ^e, ρ^aMp, ρ^aS; ρ^m times cos and sin of ω·e; powers of e and m; indicators of single ages. The largest dictionary had 14,510 terms.
- I ran four searches: greedy forward selection; greedy with swaps for each single ω (36–50°) and single ρ (0.95–0.99), 72 runs; beam search with swaps; and lasso refitted on its support.
- The final sets come from the beam search with swaps in a small readable vocabulary: values P, Q, 1; 12 masks; harmonics of one ω; ρ = 0.9735.
- Validation front (parameters: variance left):

| parameters | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 14 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| variance left | 9.50% | 6.82% | 5.37% | 4.78% | 4.50% | 4.22% | 4.03% | 3.94% | 3.87% | 3.75% | 3.69% | 3.675% | 3.63% |

- References on validation: values only (P, Q) 10.54%; values with the diagonal split 9.85%; free fit per cell 3.68% with 171 parameters and 3.57% with 432.
- The knee is at about 5–9 parameters. Beyond about 12, each parameter gains less than 0.05 point.
- Lasso is clearly worse at equal sparsity: 4.78% with 10 terms against 3.87%.
- The selections are stable. Choosing the terms on the other data set gives identical sets at 3 and 5 terms (both frequencies) and at 8 and 12 terms (ω = 38°). At 16 terms, 10–11 of the 16 terms agree, with equal scores.

**What I learned about the structure**
1. **Order in which terms enter.**
   - Q alone leaves 17.6%; then P, but only once aMp ≥ 2, gives 9.5%.
   - A clock term in e brings it to 6.8%.
   - The split of the Q coefficient into m ≤ 1 and m ≥ 2, plus the correction to P at aMp = 1, gives 4.8%.
   - Q·[aMp = 1 < aS] (one step after a new maximum, Q being the old maximum) gives 4.5%.
   - The constant −0.24 and the harmonics cos(2ω·e)·Q and sin(3ω·e)·P give 3.9–4.0%.
   - Separate phases for "after" and "before" give 3.7%.
2. **Your cos(42.75°·(a − a_M)) term.**
   - With zero phase it explains almost nothing: 10.54% falls to 10.47%. It needs a phase. Values plus a phased term on Q gives y ≈ 1.717·P + Q·(4.684 + 1.538·cos(42.75°·(e − 2.42))), leaving 7.22% (4 parameters). The Q coefficient peaks when the older input of the pair was about 2.4 steps old at the event.
   - It should use e rather than aS − aMp, which is 0 on the diagonal: 7.22% against 7.56%. On the diagonal the coefficient depends strongly on how old the overtaken maximum was.
   - It works as an additive term on the Q coefficient. A common factor (a·P + b·Q)(1 + c·cos + d·sin) leaves 7.32%.
   - It decays like the rest: the searches pick d = 0.9735^m, and any ρ from 0.95 to 0.99 does about as well.
3. **Frequency.** For a fixed set of terms, the best fitted ω rises with the size of the formula:
   - 37.7° with 3 terms, 38.3° with 5 and with the sparse_9 set; 33.75° in the bare values-plus-one-sinusoid model;
   - 40.0° with 8 terms, 41.0° with 10, 41.5° with 12, 42.0° with 16 and 42.5° with 20.

   So the clock frequency is the right one. A lower fitted ω in a compact formula is a compromise: one sinusoid has to fit a profile in e that is flat for e = 1–4, dips at 6–7 and rises at 8–9. Fitting ω gains 0.2–0.3 point with 3–8 terms and 0.005 point with 16.
4. **Young cases.**
   - The coefficient of P is about 0.75–1.07 at aMp = 1, when only neuron 4's pulse has entered. From aMp ≥ 2 it is about 2.0·d, once the pulses of neurons 5 and 9 have entered.
   - In the "after" family, the Q coefficient at m ≤ 1 is about 1.2–1.6 lower than at m ≥ 2, before neuron 5's pulse arrives.
   - One step after a new maximum (aMp = 1 < aS) the old maximum's coefficient is about 1.1–1.3 higher.
   - The diagonal behaves as the m = 0 member of the "before" family, with the same profile in e. Its free coefficient is 5.97, 7.06, 7.47, 6.84, 5.41, 4.04, 3.61, 4.08, 5.05 for e = 1..9. It needs no term of its own in the compact formulas.

To rerun anything, first run `python -B stats.py > stats.txt` (about 3.5 minutes); I removed its cache so the folder holds only .py and .txt files.

Files are in `c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula`:
- `cand_sparse.py`
- `sparse\evaluate.txt` (bench numbers)
- `sparse\select_final.txt` (the front and the frequency scans)
- `sparse\fit_formulas.txt` (constants)
- `sparse\user_form.txt` (the test of your form)
- `sparse\stability.txt`
- `sparse\tables.txt` (free coefficients by family, e and m)

The other scripts and outputs (`stats`, `lib`, `select_all`, `select_focus`, `select_beam`, `select_lasso`, `select_clean`, `user_form`, `stability`, `tables`) are in the same `sparse` folder.