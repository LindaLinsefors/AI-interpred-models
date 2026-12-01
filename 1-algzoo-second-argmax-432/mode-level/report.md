# Substituting the level mode with a fitted law

## Question

The level mode of the resting map follows the law $\zeta_{\text{level}}(t) \approx 0.936\,w_4\max(M_{t-1}, 0)$, with $R^2 = 0.993$ (`mechanistic-report/report_v2.md`, section 5). Here $M_{t-1} = \max(x_0, \dots, x_{t-1})$ and $w_4 = 10.157$ is neuron 4's input weight. When the factor 0.936 is replaced by a free parameter $v$, fitted to minimise the network's loss after the substitution:

1. What is the fitted $v$?
2. How does the substitution with that $v$ change accuracy?

## Answers

1. **$v = 0.936$** on $\mathcal N(0,1)$ inputs (0.9364), and 0.940 on $\mathrm{Unif}(-1,1)$ inputs. The regression fit of the law was already the best constant factor for the loss.
2. **It hurts.** Accuracy falls by 3.05 pp on $\mathcal N(0,1)$ (95.34% → 92.29%), and the mean cross-entropy goes from 0.146 to 0.333. About 5.6 times as many answers break (3.73% of sequences) as get fixed (0.67%). These numbers are the same as for $v = 0.936$ to the last digit shown. On uniform inputs accuracy falls by 4.34 pp.

So no single factor makes the law a harmless substitute for the level coordinate. Something the law leaves out (the 0.7% of variance it does not explain) is used by the network.

## Definitions and method

- $h_t = \mathrm{ReLU}(W_{ih} x_t + W_{hh} h_{t-1})$, $h_{-1} = 0$, logits $W_{out} h_9$; the target is the position of the second-largest input.
- $\bar{\mathrm P}$ = the 13 non-pulse neurons (all except 4, 5, 9); $A = W_{hh}[\bar{\mathrm P}, \bar{\mathrm P}]$ is the resting map.
- $r_{\text{level}}$, $\ell_{\text{level}}$ = right and left eigenvectors of $A$ for the eigenvalue 1.0099, normalised as in `mechanistic-report/hide/modes.py` ($\ell_{\text{level}} \cdot W_{hh}[\bar{\mathrm P}, 4] = 1$, $\ell_{\text{level}} \cdot r_{\text{level}} = 1$). The level coordinate is $\zeta_{\text{level}}(t) = \ell_{\text{level}} \cdot h_t[\bar{\mathrm P}]$.
- **Substitution.** In each sequence one step $t$ is drawn uniformly from $0..9$. After computing $h_t$ the state is changed to
$$h_t[\bar{\mathrm P}] \leftarrow h_t[\bar{\mathrm P}] + \big(v\,w_4 \max(M_{t-1}, 0) - \zeta_{\text{level}}(t)\big)\, r_{\text{level}},$$
which sets the level coordinate to the law and leaves the other eight mode coordinates unchanged. The network then runs on to $t = 9$. ($M_{-1} = -\infty$, so at $t = 0$ the target is 0.)
- The change can make some neurons negative. Main version: leave them negative (the formula as written). Second version, "clipped": apply $\mathrm{ReLU}$ to the changed state.
- **Fit of $v$.** The mean cross-entropy over 300,000 training sequences (fixed inputs and fixed substitution steps) is minimised over $v \in [0.8, 1.1]$ by bounded scalar search (tolerance $10^{-4}$). $v$ is fitted separately for each input distribution and each version.
- **Test.** 1,000,000 fresh sequences with their own substitution steps; the same sequences and steps for every $v$ and for the baseline (no substitution).

## Results

Accuracy and mean cross-entropy (CE) on the test set; "fixed" = wrong before and right after, "broken" = the reverse, as fractions of all sequences.

**$\mathcal N(0,1)$ inputs.** Baseline: accuracy 95.34%, CE 0.1458.

| version | $v$ | accuracy | $\Delta$ accuracy | CE | $\Delta$ CE | fixed | broken |
|---|---|---|---|---|---|---|---|
| main | 0.9364 (fitted) | 92.29% | −3.05 pp | 0.3325 | +0.187 | 0.67% | 3.73% |
| main | 0.936 | 92.29% | −3.05 pp | 0.3325 | +0.187 | 0.67% | 3.73% |
| clipped | 0.9196 (fitted) | 92.91% | −2.43 pp | 0.2784 | +0.133 | 0.63% | 3.06% |
| clipped | 0.936 | 92.73% | −2.61 pp | 0.2888 | +0.143 | 0.62% | 3.23% |

**$\mathrm{Unif}(-1,1)$ inputs** (the training distribution). Baseline: accuracy 93.81%, CE 0.1881.

| version | $v$ | accuracy | $\Delta$ accuracy | CE | $\Delta$ CE | fixed | broken |
|---|---|---|---|---|---|---|---|
| main | 0.9402 (fitted) | 89.46% | −4.34 pp | 0.3586 | +0.171 | 1.03% | 5.37% |
| main | 0.936 | 89.51% | −4.30 pp | 0.3594 | +0.171 | 1.01% | 5.30% |
| clipped | 0.9244 (fitted) | 90.25% | −3.56 pp | 0.3154 | +0.127 | 0.92% | 4.48% |
| clipped | 0.936 | 90.08% | −3.73 pp | 0.3194 | +0.131 | 0.95% | 4.68% |

(On uniform inputs the fitted $v$ has a slightly lower loss than 0.936 but a slightly lower accuracy; the fit minimises loss, not error rate.)

**By substitution step** ($\Delta$ accuracy in pp, test set, fitted $v$):

| $t$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| $\mathcal N(0,1)$, main | −0.14 | −3.20 | −3.04 | −3.48 | −4.30 | −5.00 | −4.66 | −4.23 | −2.25 | −0.25 |
| $\mathcal N(0,1)$, clipped | −0.01 | −2.88 | −2.76 | −2.62 | −2.73 | −3.34 | −3.33 | −3.19 | −2.36 | −1.07 |
| uniform, main | −0.23 | −4.55 | −4.15 | −5.03 | −6.07 | −6.80 | −6.89 | −5.90 | −3.44 | −0.37 |
| uniform, clipped | 0.00 | −4.30 | −4.01 | −4.00 | −4.26 | −4.80 | −5.25 | −4.58 | −3.16 | −1.24 |

The damage is largest for substitutions in the middle of the sequence ($t = 4$–7). It is small at $t = 0$, where both the law and the true coordinate are near 0, and at $t = 9$, where only the readout is affected, not later dynamics.

## Reading

- A free factor does not help because the law's error is not a matter of scale. The true ratio $\zeta_{\text{level}} / (w_4 M)$ drifts with the age $a_M$ of the maximum: 0.98–1.01 at $a_M = 1$, 0.92–0.94 from $a_M = 2$ (report_v2, section 5). A single $v$ can only match the average.
- This is a functional test of a law with $R^2 = 0.993$, and the law fails it by 3 pp. As with earlier results in this project, a high $R^2$ for an activation is a lenient measure.
- Not tested: a separate factor $v(a_M)$ for each age of the maximum, which would show whether that drift is what the network uses.

## Files

- `hide/level_v.py`: fit and evaluation (about 2 min locally). It imports `common.py` and `modes.py` from `mechanistic-report/hide/`.
- `hide/level_v.txt`: its printed output.
