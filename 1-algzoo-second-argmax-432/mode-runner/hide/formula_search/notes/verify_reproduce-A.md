## Independent re-scoring of the Pareto-front formulas for cases (0,1), (0,>1), (1,0)

**Verdict.** The formulas reproduce. Refitting each formula's structure as printed gives the lead's seed-2 test value to within −1.5% … +0.9% relative, in every case and for every formula. No refit value is flagged under the 3% / 0.01 pp rule. With the printed coefficients the scores are worse for formulas that contain large, nearly cancelling cosine pairs. The cause is that the phases are printed to only 0.01 steps; it is not a misreading of the formulas and not a difference in definitions. Every formula follows the rules, and every identity the lead lists holds exactly on my states.

### Setup (my own code, none of the lead's files opened)
- **Generator** (`gen.py`): rejection sampling from the population. t is uniform on 2..9 and x_0..x_t are iid N(0,1), padded with zeros in front. A state is kept when (a(M_t), a(S_t)) is in the wanted case.
  - M, S and their ages are computed for the windows x_0..x_t, x_0..x_{t−1} and x_0..x_{t−2}. At t = 2, S_{t−2} is set to value 0 and age 2.
  - y = Re(LEFT["runner"])·h_t[ORD] / w[4].
- **Checks of the generator** (`check_gen.py`):
  - y matches modes.coords(run(x)) to 1e−14.
  - All quantities match a plain per-state loop on 4000 states with 0 mismatches.
  - The t-histograms per case follow 1/(t(t+1)) and (t−1)/(t(t+1)).
- **Data sets:** 2.2M states per case on each of two seeds. The fit set is seed 11 (44M raw states) and the test set is seed 13 (46M raw states).
- **Parsing** (`formulas.py`): terms are split at top-level ' + ' / ' − ', outside parentheses and |..|. A free-phase cosine becomes a cos column and a sin column. For all 70 front formulas of the three cases, the parsed term count and fitted-number count equal the table's, so every cosine has a free phase.
- **Scoring** (`score.py`):
  - (a) The printed formula is evaluated on seed 13.
  - (b) The coefficients are refit by least squares on seed 11 and scored on seed 13.
  - Score = E[(y−f)²] / Var(y within the case).

### Table (variance left within the case; "rel" = refit / lead − 1)

| case | k | lead test (seed 2) | mine, printed coefs | mine, refit (out of sample) | rel |
|---|---|---|---|---|---|
| (0,1) | 1 | 3.886% | 3.908% | 3.908% | +0.6% |
| (0,1) | 2 | 2.066% | 2.082% | 2.082% | +0.8% |
| (0,1) | 3 | 1.028% | 1.029% | 1.029% | +0.1% |
| (0,1) | 4 | 0.543% | 0.557% | 0.544% | +0.2% |
| (0,1) | 5 | 0.396% | 0.404% | 0.397% | +0.1% |
| (0,1) | 6 | 0.304% | 0.304% | 0.303% | −0.3% |
| (0,1) | 7 | 0.239% | 0.239% | 0.239% | −0.1% |
| (0,1) | 8 | 0.200% | **0.222%** | 0.199% | −0.5% |
| (0,1) | 21 | 0.143% | **0.249%** | 0.142% | −0.8% |
| (0,>1) | 1 | 15.275% | 15.269% | 15.269% | −0.0% |
| (0,>1) | 2 | 6.301% | 6.315% | 6.315% | +0.2% |
| (0,>1) | 3 | 2.179% | 2.184% | 2.182% | +0.1% |
| (0,>1) | 4 | 1.144% | 1.149% | 1.148% | +0.4% |
| (0,>1) | 5 | 0.931% | 0.934% | 0.934% | +0.3% |
| (0,>1) | 6 | 0.817% | 0.820% | 0.820% | +0.4% |
| (0,>1) | 7 | 0.736% | 0.740% | 0.740% | +0.6% |
| (0,>1) | 8 | 0.692% | 0.697% | 0.697% | +0.7% |
| (0,>1) | 30 | 0.499% | 0.506% | 0.503% | +0.8% |
| (1,0) | 1 | 9.362% | 9.372% | 9.372% | +0.1% |
| (1,0) | 2 | 4.471% | 4.464% | 4.464% | −0.2% |
| (1,0) | 3 | 2.169% | 2.147% | 2.147% | −1.0% |
| (1,0) | 4 | 1.101% | 1.094% | 1.094% | −0.6% |
| (1,0) | 5 | 0.509% | 0.506% | 0.505% | −0.8% |
| (1,0) | 6 | 0.387% | 0.383% | 0.383% | −1.1% |
| (1,0) | 7 | 0.301% | 0.299% | 0.296% | −1.5% |
| (1,0) | 8 | 0.255% | 0.256% | 0.253% | −0.7% |
| (1,0) | 19 | 0.156% | **0.988%** | 0.155% | −0.4% |

I scored every front row, not just these; all are in `score_all.txt`. Every refit is within ±1.5% of the lead's value.

- **Sampling noise:** the same formula scored on my two seeds differs by up to about 0.9% relative. In case (0,>1), for example, the 8-term formula gives 0.691% on seed 11 and 0.697% on seed 13. So the small systematic offsets (+0.8% in (0,>1), about −1% in (1,0)) are within noise.

### Printed-coefficient gaps (bold rows): the cause is phase rounding
These gaps appear only when two cosines with amplitudes of 20 to 400 nearly cancel each other. Other gaps with printed coefficients:
- case (0,1), k = 9–19: 0.19–0.33% against 0.14–0.18%
- case (1,0), k = 9–18: 0.17–1.15% against 0.16–0.21%

To test the cause (`round_check.py`, 700k states), I took my own refit, wrote each cosine as A·cos(ω(u − φ)) and rounded the numbers to the printed decimals:

| case, k | my refit | φ rounded to 0.01 steps | A rounded only | lead's printed coefficients |
|---|---|---|---|---|
| (0,1), 8 | 0.200% | 0.224% | 0.200% | 0.224% |
| (0,1), 21 | 0.142% | 3.22% | 0.142% | 0.249% |
| (1,0), 16 | 0.156% | 0.216% | 0.157% | 1.066% |
| (1,0), 19 | 0.154% | 0.288% | 0.154% | 0.989% |

- Rounding φ alone causes losses of the same size as the printed-coefficient gaps. Where the loss lands depends on how each rounding residual falls, so my rounded fit and the lead's printed one differ in detail.
- Rounding the amplitudes alone costs nothing.
- **Recommendation:** for any formula with cosine amplitudes above about 20, the text should print the phase φ with 3–4 decimals, or say that the printed numbers are rounded and must be refit before use.

### Rule and identity checks
- **Rules:** I checked all 70 front formulas of the three cases.
  - They use only M_t, S_t, S_{t−1}, S_{t−2} (as ⁺ or ⁻) and the ages a(S_t), a(S_{t−1}), a(S_{t−2}).
  - None uses t, an indicator, a comparison or a lookup.
  - Every term is (closed-form f of ages) × exactly one value part, with the value part as the last factor.
  - No violation found.
- **Identities:** all of the lead's listed identities hold exactly (np.array_equal) on all 4.4M states of each case:
  - (0,1): M_{t−1}=S_t, M_{t−2}=S_{t−1}, x_t=M_t, x_{t−1}=S_t, a(M_t)=0, a(S_t)=1, a(M_{t−1})=1, a(M_{t−2})=a(S_{t−1})
  - (0,>1): M_{t−1}=S_t, M_{t−2}=S_t, x_t=M_t, a(M_t)=0, a(M_{t−1})=a(S_t), a(M_{t−2})=a(S_t)
  - (1,0): M_{t−1}=M_t, M_{t−2}=S_{t−1}, x_t=S_t, x_{t−1}=M_t, a(M_t)=1, a(S_t)=0, a(M_{t−1})=1, a(M_{t−2})=a(S_{t−1})

### Files
All in `c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search\v_reproduce_A\`:
- Scripts: `gen.py`, `check_gen.py`, `formulas.py`, `score.py`, `round_check.py`
- Outputs: `score_all.txt`, `round_check.txt`
- Cached states: `states_11.npz` and `states_13.npz` take 845 MB each and can be deleted.

`score.py` took about 9.5 min to run on all rows while other jobs were running.