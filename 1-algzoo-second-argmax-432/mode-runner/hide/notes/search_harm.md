I found a nested family of four formulas (5, 7, 11 and 14 fitted numbers) that leave 4.63%, 4.06%, 3.82% and 3.76% of Var(y) on the bench (best possible 3.49%). The user's age term works only in a modified form: the age difference must be taken without sign, with the age of the current maximum, and with a phase offset of about 100°.

Every formula is a rule for the coefficients A and B in y = A·Mp⁺ + B·S⁺, where the cell is the pair of ages (aMp, aS). I fitted them from per-cell sums on 8M fit states (seeds 3, 13, 23, 33). Model choice used 8M validation states (seeds 4, 14, 24, 34). The bench was used only for the final numbers.

**Symbols** (all built from Mp = M_(t−1), S = S_t, aMp, aS; x⁺ = max(x, 0); [·] = 1 if true, else 0):
- **e** = aMp if aS = aMp, otherwise |aS − aMp|. It is the age the maximum of that moment had when the current (maximum, runner-up) pair formed:
  - x_t a new maximum: the age of the overtaken M_(t−1);
  - runner-up arrived after the maximum: the age of M_(t−1) when S arrived;
  - runner-up arrived before: S's age when it was overtaken.
- **m** = min(aS, aMp) if aS ≠ aMp, otherwise 0. Steps since that event.
- **D** = 0.9735^(m−2) if m ≥ 2, otherwise 1. Decay with the runner eigenvalue; not fitted.
- **N** = [aS ≠ aMp]: x_t is not a new maximum. When it is, S⁺ = Mp⁺.
- **J** = [aMp = 1]: M_(t−1) is one step old.
- **Y** = [aS < aMp and aS ≤ 1]: the runner-up arrived after the maximum, at this step or the last one.
- **E1** = [e = 1].
- **ω** = 42.75°, the clock's rotation per step; not fitted.

**The formulas** (bench, variance left overall; by configuration as the share-weighted "left" from report(), with best possible in brackets):

| | Formula | Overall | New max | New runner-up | After | Before |
|---|---|---|---|---|---|---|
| | best possible | 3.49% | (1.06%) | (0.89%) | (0.73%) | (0.81%) |
| H5 | y = D·[Mp⁺·N·(1.857 − 1.086·J) + S⁺·(5.622 − 1.340·Y + 1.282·sin(ω e))] | 4.63% | 1.41% | 1.10% | 1.03% | 1.10% |
| H7 | y = D·[Mp⁺·N·(1.648 − 1.137·J + 0.591·E1) + S⁺·(5.581 − 1.278·Y + 1.373·sin ωe − 0.653·cos ωe)] | 4.06% | 1.16% | 1.02% | 0.88% | 1.00% |
| H11 | y = D·[Mp⁺·N·(1.821 − 1.235·J + 0.353·E1) + S⁺·B₁₁] | 3.82% | 1.11% | 0.98% | 0.84% | 0.89% |
| H14 | y = D·[Mp⁺·N·(1.864 − 1.214·J + 0.176·E1 + 0.163·[aS<aMp]·cos ωe) + S⁺·B₁₄] | 3.76% | 1.11% | 0.96% | 0.82% | 0.87% |

- In H5, sin(ωe) = cos(42.75°(e − 2.11)). Lack of fit 0.187.
- In H7 the age term is 1.520·cos(42.75°(e − 2.70)). Lack of fit 0.093.
- H11: B₁₁ = 5.600 − 1.605·Y − 0.355·[aS>aMp] + 0.968·N·[m≤1]·E1 + (1.586 − 0.496·[aS<aMp])·sin ωe + (−0.928 + 0.627·[m≥2])·cos ωe. Lack of fit 0.053.
- H14: B₁₄ = 5.542 − 1.571·Y − 0.447·[aS>aMp] + (0.933·[m≤1] + 0.434)·N·E1 + (1.630 − 0.619·[aS<aMp])·sin ωe + (−1.031 + 0.509·[m≥2])·cos ωe − 0.255·Y·sin 2ωe. Lack of fit 0.043.
- For reference on the bench: values only (3 numbers) leaves 9.93%; a free fit in every cell (171 numbers) leaves 3.71%.
- On the lead's untouched seed-5 set the four leave 4.57%, 4.00%, 3.77%, 3.71% (best 3.45%).
- For y/M_(t−1) on states with S_t > 0.2: 25.2%, 22.0%, 21.2%, 20.9% left (best 18.4%).

H11 reads per configuration as offset + amplitude·cos(ω(e − e₀)):
- new maximum: 5.60 + 1.84·cos(ω(e − 2.81))
- runner-up after, m ≥ 2: 5.60 + 1.13·cos(ω(e − 2.47))
- runner-up before, m ≥ 2: 5.24 + 1.61·cos(ω(e − 2.36))
- new runner-up (m = 0): 3.99 + 1.43·cos(ω(e − 3.05))

**How the form was chosen**
1. **The problem is one-dimensional.** For m ≥ 2 the free cell tables factor as A(e)·ρ_A^(m−2) and B(e)·ρ_B^(m−2) at a cost of only 0.002 points. That leaves profiles in e for six groups: new max; runner-up after with m = 0, 1, ≥ 2; runner-up before with m = 1, ≥ 2.
2. **Dictionary of terms:** a value (Mp⁺ or S⁺) times a function of e (1, cos/sin ωe, cos/sin 2ωe, E1, J) times a set of states (all, off-diagonal, diagonal, Y, m ≤ 1, after, before, m ≥ 2).
3. **Search:** best subsets of each size by beam search plus swaps. Greedy search alone got stuck several times.
4. **Front on validation** (variance left by number of terms):

| Terms | 5 | 6 | 7 | 9 | 11 | 14 | 16 | 20 | free cells (171) |
|---|---|---|---|---|---|---|---|---|---|
| Left | 4.59% | 4.31% | 4.03% | 3.90% | 3.79% | 3.73% | 3.72% | 3.71% | 3.69% |

   The nested family H5 ⊂ H7 ⊂ H11 ⊂ H14 lies on this front.
5. **Decay:** fixing it at the runner eigenvalue costs nothing. A fitted shared decay comes out at 0.972–0.974, and separate decays for Mp⁺ and S⁺ gain at most 0.004 points.

**What I learned about the structure**
1. **The user's term, tested in one skeleton** y = D·[Mp⁺·N·(a − a₁J) + S⁺·(b − b₁Y + c·g)] (bench):

| Age term g | Variance left |
|---|---|
| none | 7.24% |
| cos(42.75°(aS − aMp)), literal | 7.15% |
| cos(42.75°(aS − aM)), aM = age of M_t | 7.21% |
| signed difference with a fitted offset | 7.18% |
| cos(42.75°·e − δ), e unsigned, δ = 100° | 4.53% |
| sin(42.75°·e) | 4.63% |
| cos(φ(e) − δ), φ = clock phase law, δ = 55° | 4.45% |
| ω fitted (34.6°, δ = 76°) | 4.34% |

   So three things are needed:
   - an offset of about 90–100°; cos without an offset gains nothing;
   - an unsigned difference, because runners-up that arrive after the maximum and old maxima that were overtaken have the same phase in e;
   - on the diagonal the age is aMp itself. There the literal aS − aMp is 0, while the profile is strongest: alone it is y = Mp⁺·(5.519 + 1.963·cos(42.75°(aMp − 2.83))), which leaves only 0.002 points over free cells.

   As a factor on the whole formula it is worse than as a term on S⁺ (4.66% against 4.53% on validation), and also putting it on Mp⁺ adds 0.02 points. The S⁺ gain peaks when the event happened at a maximum age of about 2.4–3.0 and is lowest at about 6.5–7.
2. **Frequency:** with one harmonic and nothing special for e = 1, the best ω is 33–38°. With e = 1 terms in, the fitted ω is 42.74° (H11) and 42.71° (H14), which is the clock's angle. The low values come from the e = 1 cells.
3. **φ(e) against 42.75°·e:** once the phase is free they are within 0.04 points of each other at every size. φ is slightly better without e = 1 terms (4.01% against 4.03% for H7's structure) and worse with them (3.87% against 3.79% for H11's). So its advantage is only its value at e = 1, the clock's short first step. φ is reproduced exactly by 0 at e = 1 and 36° + 43.1°(e − 2) after that.
4. **Young states:**
   - Y lowers the S⁺ coefficient by 1.3–1.6. This fits neuron 5's write (coefficient 1.72 in the update rule) reaching the coordinate only two steps after the runner-up arrives.
   - J lowers the Mp⁺ coefficient by 1.1–1.2, from about 1.8 to about 0.7.
   - E1, two events at consecutive steps, is special: +0.35 to +0.59 on Mp⁺ off the diagonal and about +1 on S⁺ in young states. It is worth 0.5 points from H5 to H7.
   - The young states have the same profile in e but leave the largest remaining lack (0.065 at a new runner-up in H14).
   - That comparator thresholds swinging with the clock cause the dip at e ≈ 6–7 is my reading of report_v2 sections 7.3 and 7.4. I did not test it.
5. **The ceiling of this class:** no formula of the form A(cell)·Mp⁺ + B(cell)·S⁺ goes below 3.71% on the bench. Per-cell non-linear terms in the values would reach 3.51% on validation. Most of that gap is a constant, which is a population effect and breaks degree-1 homogeneity: a global −0.19 would gain 0.06 points. I left it out.
6. **Compared with the lead's harmonic models** (23–43 parameters, 3.9–4.3%), H11 reaches 3.82% with 11. The gain comes from amplitudes shared across configurations plus a few indicator corrections, instead of a separate expansion per group.

Nothing was written under reverse-engineered-networks/. The per-cell sums are cached in the scratchpad, not in the project. Other agents' files in formula/ were not touched; I only read eval_candidates.py and the seed-5 set.

Files are in c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula\:
- cand_harm.py — the deliverable: FORMULAS for H5, H7, H11, H14 as constants; reproduces the fits to within 6·10⁻⁴.
- harm\hlib.py — the per-cell fitting library.
- harm\h16_final_fit.txt — the constants.
- harm\h17_bench.txt — the bench report.
- harm\h18_variants_bench.txt — the user-form variants and the per-configuration phases.
- harm\h12_beam_w.txt — the Pareto front.
- harm\h15_frequency.txt — the frequency fits and scan.
- harm\h20_fresh.txt — the seed-5 numbers.
- harm\h01–h20 — the remaining scripts and outputs (.py and .txt).