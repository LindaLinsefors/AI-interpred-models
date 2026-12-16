# Pareto fronts of formulas for the runner coordinate, by case: the first five formulas

The same as `pareto_fronts.md`, cut after 5 terms; the full fronts (up to 30 terms) are there.

Search of 2026-12-02 (scripts in `hide/formula_search/`; not yet independently checked). $\zeta_{\text{runner}}$ in units of $w_4$; states $(x_0..x_t, t)$ with $t$ uniform on $2..9$ and inputs iid $\mathcal N(0,1)$.

- **Cases** by $(a(M_t), a(S_t))$, the ages of $M_t$ and $S_t$ (each 0, 1 or $>1$). Ages are counted back from $t$: $x_{t-a}$ has age $a$. In the main case $(>1,>1)$ the formula may use only $M_t$, $S_t$ and their ages; in the other cases $M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}, x_t, x_{t-1}$ and the ages of the first six. Several of these coincide within a case (listed under each case); each formula is written in the first of the names in the order $M_t, S_t, M_{t-1}, S_{t-1}, M_{t-2}, S_{t-2}, x_t, x_{t-1}$.
- **Terms.** $v^{+} = \max(v, 0)$, $v^{-} = \min(v, 0)$. A term is a number times a function of ages times $v^{+}$ or $v^{-}$. A cosine with a fitted phase, $A\cos(\omega(u - \varphi))$, counts as one term and two fitted numbers ($\varphi$ in steps). Phases are printed to 4 decimals: where two large cosine terms nearly cancel, phases rounded to 2 decimals made the printed formula much worse than the fitted one (found by the independent checks). Frequencies and bases are the eigenvalues of the network's resting map: $42.75^\circ$, $0.951$ (clock), $83.28^\circ$, $0.937$ (h2), $124.78^\circ$, $0.837$ (h3), $43.00^\circ$, $0.735$ (short clock), $0.9735$ (runner), $1.0099$ (level), $-0.9283$ (alt), and $(-1)^u$.
- **Columns.** For each number of terms, the formula with the lowest error on the fit set (seed 1, 20 million states). *Fit*, *test*: variance left within the case, on the fit set and on two test sets (seeds 2 and 5, 20 million states each). *On the front*: it leaves less on both test sets than every formula with fewer terms. *Share of total*: the variance left in this case as a share of the variance of $\zeta_{\text{runner}}$ over all states. *Best possible*: $\mathrm E[\mathrm{Var}(\zeta_{\text{runner}} \mid \text{allowed quantities})]$, by exact conditional resampling. Terms 1–3 are exact best subsets of the candidate set; from 4 terms on, beam search.


## Case (0,1)

Best possible: 0.100% of the case's variance (0.003% of the total). 760 candidate terms; 1,000,820 fit states.

Identities in this case: $M_{t-1} = S_t$, $M_{t-2} = S_{t-1}$, $x_t = M_t$, $x_{t-1} = S_t$, $a(M_t) = 0$, $a(S_t) = 1$, $a(M_{t-1}) = 1$, $a(M_{t-2}) = a(S_{t-1})$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 3.898% | 3.886% | 3.910% | 0.1125% | 6.0 | $5.96 \cdot 0.9735^{a(S_{t-1}) - a(S_{t-2})}\,S_t^{+}$ |
| 2 | 2 | yes | 2.074% | 2.066% | 2.077% | 0.0598% | 6.1 | $6.07 \cdot 0.9735^{a(S_{t-1})}\,S_t^{+} + 3.03 \cdot 0.9735^{\max(a(S_{t-1}), a(S_{t-2}))}\,S_{t-2}^{+}$ |
| 3 | 4 | yes | 1.028% | 1.028% | 1.032% | 0.0298% | 5.8 | $5.78 \cdot 0.9735^{a(S_{t-1})}\,S_t^{+} + 1.48 \cdot 0.951^{-a(S_{t-1})}\,\cos\big(42.75^\circ\,(a(S_{t-1}) - 3.2281)\big)\,S_{t-1}^{+} + 0.540\,a(S_{t-1})\,S_{t-2}^{+}$ |
| 4 | 6 | yes | 0.541% | 0.543% | 0.544% | 0.0157% | 24.5 | $5.44 \cdot 1.0099^{-a(S_{t-2})}\,S_t^{+} + 20.85\,\cos\big(42.75^\circ\,(a(S_{t-1}) - 4.0841)\big)\,S_{t-1}^{+} + 24.50 \cdot 0.951^{a(S_{t-1})}\,\cos\big(42.75^\circ\,(a(S_{t-1}) + 0.0040)\big)\,S_{t-1}^{+} - 0.821 \cdot (1 - a(S_{t-1}))\,S_{t-2}^{+}$ |
| 5 | 7 | yes | 0.393% | 0.396% | 0.396% | 0.0115% | 25.3 | $5.52 \cdot 1.0099^{-a(S_{t-2})}\,S_t^{+} + 21.48\,\cos\big(42.75^\circ\,(a(S_{t-1}) - 4.0284)\big)\,S_{t-1}^{+} + 25.29 \cdot 0.951^{a(S_{t-1})}\,\cos\big(42.75^\circ\,(a(S_{t-1}) + 0.0661)\big)\,S_{t-1}^{+} + 0.0258\,\max(a(S_{t-1}), a(S_{t-2}))^2\,S_{t-1}^{-} - 0.815 \cdot (1 - a(S_{t-1}))\,S_{t-2}^{+}$ |

## Case (0,&gt;1)

Best possible: 0.330% of the case's variance (0.034% of the total). 1876 candidate terms; 2,572,868 fit states.

Identities in this case: $M_{t-1} = S_t$, $M_{t-2} = S_t$, $x_t = M_t$, $a(M_t) = 0$, $a(M_{t-1}) = a(S_t)$, $a(M_{t-2}) = a(S_t)$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 15.233% | 15.275% | 15.206% | 1.5898% | 7.0 | $6.96 \cdot 0.9735^{a(S_t)}\,S_t^{+}$ |
| 2 | 3 | yes | 6.286% | 6.301% | 6.270% | 0.6558% | 13.0 | $17.22 \cdot 0.735^{a(S_t)}\,\cos\big(43.00^\circ\,(a(S_t) - 3.2295)\big)\,S_t^{+} + 1.250\,a(S_t)\,S_{t-2}^{+}$ |
| 3 | 5 | yes | 2.175% | 2.179% | 2.163% | 0.2268% | 20.6 | $6.49 \cdot 0.951^{a(S_t)}\,\cos\big(42.75^\circ\,(a(S_t) + 3.2460)\big)\,S_t^{+} + 20.98 \cdot 0.735^{a(S_t)}\,\cos\big(43.00^\circ\,(a(S_t) - 2.3359)\big)\,S_t^{+} + 0.1702\,a(S_t)^2\,S_{t-2}^{+}$ |
| 4 | 6 | yes | 1.144% | 1.144% | 1.141% | 0.1191% | 5.2 | $4.13\,\cos\big(42.75^\circ\,(a(S_t) - 2.7943)\big)\,S_t^{+} + 3.29 \cdot 0.9735^{\max(a(S_t), a(S_{t-1}))}\,S_t^{+} + 3.70\,\cos\big(42.75^\circ\,(a(S_t) + 1.4919)\big)\,S_{t-2}^{+} + 5.22 \cdot 0.9735^{\lvert a(S_t) - a(S_{t-2}) \rvert}\,S_{t-2}^{+}$ |
| 5 | 8 | yes | 0.931% | 0.931% | 0.926% | 0.0969% | 4.4 | $4.11\,\cos\big(42.75^\circ\,(a(S_t) - 2.7825)\big)\,S_t^{+} + 3.18 \cdot 0.9735^{a(S_t)}\,S_t^{+} + 0.92\,\cos\big(42.75^\circ\,(\lvert a(S_t) - a(S_{t-2}) \rvert - 2.2332)\big)\,S_{t-1}^{+} + 3.66\,\cos\big(42.75^\circ\,(a(S_t) + 1.4716)\big)\,S_{t-2}^{+} + 4.38 \cdot 1.0099^{a(S_t) - a(S_{t-1})}\,S_{t-2}^{+}$ |

## Case (1,0)

Best possible: 0.104% of the case's variance (0.003% of the total). 758 candidate terms; 999,309 fit states.

Identities in this case: $M_{t-1} = M_t$, $M_{t-2} = S_{t-1}$, $x_t = S_t$, $x_{t-1} = M_t$, $a(M_t) = 1$, $a(S_t) = 0$, $a(M_{t-1}) = 1$, $a(M_{t-2}) = a(S_{t-1})$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 9.351% | 9.362% | 9.359% | 0.2571% | 6.4 | $6.36 \cdot 0.9735^{a(S_{t-1}) - a(S_{t-2})}\,S_t^{+}$ |
| 2 | 2 | yes | 4.443% | 4.471% | 4.478% | 0.1228% | 5.0 | $0.96 \cdot 0.9735^{\min(a(S_{t-1}), a(S_{t-2}))}\,M_t^{+} + 4.98 \cdot 0.9735^{a(S_{t-1}) - a(S_{t-2})}\,S_t^{+}$ |
| 3 | 3 | yes | 2.141% | 2.169% | 2.160% | 0.0596% | 4.5 | $1.00 \cdot 0.9735^{a(S_{t-1})}\,M_t^{+} + 2.30 \cdot 0.9735^{a(S_{t-1})}\,S_{t-1}^{+} + 4.46 \cdot 0.9735^{a(S_{t-1})}\,S_t^{+}$ |
| 4 | 5 | yes | 1.099% | 1.101% | 1.092% | 0.0302% | 4.6 | $0.94 \cdot 0.9735^{a(S_{t-1}) - a(S_{t-2})}\,M_t^{+} + 1.71 \cdot 0.951^{1 - a(S_{t-1})}\,\cos\big(42.75^\circ\,(1 - a(S_{t-1}) + 2.1837)\big)\,S_{t-1}^{+} + 4.64 \cdot 0.9735^{\max(a(S_{t-1}), a(S_{t-2}))}\,S_t^{+} + 0.589\,a(S_{t-1})\,S_{t-2}^{+}$ |
| 5 | 7 | yes | 0.505% | 0.509% | 0.504% | 0.0140% | 22.8 | $0.96 \cdot 0.9735^{\lvert a(S_{t-1}) - a(S_{t-2}) \rvert}\,M_t^{+} + 19.52\,\cos\big(42.75^\circ\,(a(S_{t-1}) + 4.2059)\big)\,S_{t-1}^{+} + 22.90 \cdot 0.951^{a(S_{t-1})}\,\cos\big(42.75^\circ\,(a(S_{t-1}) - 0.1416)\big)\,S_{t-1}^{+} + 4.22 \cdot 1.0099^{1 - a(S_{t-2})}\,S_t^{+} - 0.847 \cdot (1 - a(S_{t-1}))\,S_{t-2}^{+}$ |

## Case (1,&gt;1)

Best possible: 0.297% of the case's variance (0.033% of the total). 758 candidate terms; 2,573,368 fit states.

Identities in this case: $M_{t-1} = M_t$, $S_{t-1} = S_t$, $M_{t-2} = S_t$, $x_{t-1} = M_t$, $a(M_t) = 1$, $a(M_{t-1}) = 1$, $a(S_{t-1}) = a(S_t)$, $a(M_{t-2}) = a(S_t)$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 11.510% | 11.514% | 11.483% | 1.2629% | 8.1 | $8.06 \cdot 0.9735^{a(S_t)}\,S_t^{+}$ |
| 2 | 3 | yes | 6.904% | 6.902% | 6.867% | 0.7571% | 7.4 | $0.94\,\cos\big(42.75^\circ\,(a(S_t) - 3.4354)\big)\,M_t^{+} + 7.40 \cdot 0.9735^{a(S_t)}\,S_t^{+}$ |
| 3 | 3 | yes | 4.299% | 4.293% | 4.308% | 0.4709% | 8.2 | $-0.1839 \cdot (1 - a(S_t))^2\,S_t^{+} + 8.25 \cdot 1.0099^{a(S_t) - a(S_{t-2})}\,S_t^{+} + 0.1240\,a(S_t)^2\,S_{t-2}^{+}$ |
| 4 | 6 | yes | 1.695% | 1.692% | 1.692% | 0.1856% | 21.6 | $0.90 \cdot 0.9735^{1 - a(S_t)}\,M_t^{+} + 9.43 \cdot 0.951^{a(S_t)}\,\cos\big(42.75^\circ\,(a(S_t) + 3.3764)\big)\,S_t^{+} + 22.07 \cdot 0.735^{a(S_t)}\,\cos\big(43.00^\circ\,(a(S_t) - 1.8212)\big)\,S_t^{+} + 0.1483\,a(S_t)^2\,S_{t-2}^{+}$ |
| 5 | 8 | yes | 1.068% | 1.067% | 1.069% | 0.1170% | 77.0 | $0.88 \cdot 0.9735^{\lvert a(S_t) - a(S_{t-2}) \rvert}\,M_t^{+} + 47.48\,\cos\big(42.75^\circ\,(a(S_t) + 0.4553)\big)\,S_t^{+} + 79.00 \cdot 0.951^{a(S_t)}\,\cos\big(42.75^\circ\,(a(S_t) - 3.9113)\big)\,S_t^{+} + 45.04 \cdot 0.735^{a(S_t)}\,\cos\big(43.00^\circ\,(a(S_t) - 0.3848)\big)\,S_t^{+} + 0.1251\,a(S_t)^2\,S_{t-2}^{+}$ |

## Case (&gt;1,0)

Best possible: 0.348% of the case's variance (0.034% of the total). 1690 candidate terms; 2,572,949 fit states.

Identities in this case: $M_{t-1} = M_t$, $M_{t-2} = M_t$, $x_t = S_t$, $a(S_t) = 0$, $a(M_{t-1}) = a(M_t)$, $a(M_{t-2}) = a(M_t)$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 22.326% | 22.377% | 22.410% | 2.2169% | 8.1 | $8.12 \cdot 0.9735^{a(M_t)}\,S_t^{+}$ |
| 2 | 2 | yes | 10.324% | 10.342% | 10.359% | 1.0246% | 5.1 | $1.84 \cdot 0.9735^{a(M_t) - a(S_{t-1})}\,M_t^{+} + 5.09 \cdot 0.9735^{a(M_t)}\,S_t^{+}$ |
| 3 | 4 | yes | 3.271% | 3.278% | 3.270% | 0.3248% | 8.7 | $2.31 \cdot 0.9735^{\max(a(M_t), a(S_{t-1}))}\,M_t^{+} + 11.24 \cdot 0.735^{a(M_t)}\,\cos\big(43.00^\circ\,(a(M_t) - 3.2721)\big)\,S_t^{+} + 0.945\,a(M_t)\,S_{t-2}^{+}$ |
| 4 | 6 | yes | 1.676% | 1.679% | 1.679% | 0.1663% | 10.2 | $1.90 \cdot 1.0099^{a(M_t) - a(S_{t-1})}\,M_t^{+} + 13.09 \cdot 0.735^{a(M_t)}\,\cos\big(43.00^\circ\,(a(M_t) - 3.2893)\big)\,S_t^{+} + 12.62 \cdot 0.735^{a(M_t)}\,\cos\big(43.00^\circ\,(a(M_t) + 0.9647)\big)\,S_{t-2}^{+} + 7.06 \cdot 0.9735^{\max(a(M_t), a(S_{t-2}))}\,S_{t-2}^{+}$ |
| 5 | 7 | yes | 1.456% | 1.458% | 1.461% | 0.1444% | 4.8 | $1.96 \cdot 0.9735^{a(S_{t-1})}\,M_t^{+} + 3.91 \cdot 0.951^{a(M_t)}\,\cos\big(42.75^\circ\,(a(M_t) - 2.9276)\big)\,S_t^{+} + 1.54 \cdot 0.9735^{\lvert a(M_t) - a(S_{t-2}) \rvert}\,S_t^{+} + 2.83\,\cos\big(42.75^\circ\,(a(M_t) + 1.4165)\big)\,S_{t-2}^{+} + 4.85 \cdot 0.9735^{\lvert a(M_t) - a(S_{t-2}) \rvert}\,S_{t-2}^{+}$ |

## Case (&gt;1,1)

Best possible: 0.306% of the case's variance (0.032% of the total). 760 candidate terms; 2,571,374 fit states.

Identities in this case: $M_{t-1} = M_t$, $S_{t-1} = S_t$, $M_{t-2} = M_t$, $x_{t-1} = S_t$, $a(S_t) = 1$, $a(M_{t-1}) = a(M_t)$, $a(S_{t-1}) = 1$, $a(M_{t-2}) = a(M_t)$.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 19.721% | 19.743% | 19.694% | 2.0842% | 8.5 | $8.53 \cdot 0.9735^{a(M_t)}\,S_t^{+}$ |
| 2 | 2 | yes | 7.192% | 7.187% | 7.165% | 0.7587% | 5.4 | $2.08 \cdot 0.9735^{a(M_t)}\,M_t^{+} + 5.41 \cdot 0.9735^{a(M_t)}\,S_t^{+}$ |
| 3 | 4 | yes | 5.191% | 5.188% | 5.172% | 0.5477% | 4.6 | $2.12 \cdot 0.9735^{a(M_t)}\,M_t^{+} + 4.64 \cdot 0.9735^{a(M_t)}\,S_t^{+} + 4.27 \cdot 0.735^{\lvert a(M_t) - a(S_{t-2}) \rvert}\,\cos\big(43.00^\circ\,(\lvert a(M_t) - a(S_{t-2}) \rvert - 2.4021)\big)\,S_{t-2}^{+}$ |
| 4 | 4 | yes | 2.261% | 2.258% | 2.256% | 0.2383% | 5.6 | $2.10 \cdot 0.9735^{a(M_t)}\,M_t^{+} - 0.0752\,a(M_t)^2\,S_t^{+} + 5.64 \cdot 0.9735^{\max(a(M_t), a(S_{t-2}))}\,S_t^{+} + 0.689\,a(M_t)\,S_{t-2}^{+}$ |
| 5 | 6 | yes | 1.424% | 1.425% | 1.422% | 0.1504% | 7.0 | $2.10 \cdot 0.9735^{a(M_t)}\,M_t^{+} + 1.00 \cdot 0.937^{a(M_t)}\,\cos\big(83.28^\circ\,(a(M_t) - 0.3976)\big)\,S_t^{+} - 0.837 \cdot (a(M_t) - 1)\,S_t^{+} + 7.03 \cdot 0.9735^{\max(a(M_t), a(S_{t-2}))}\,S_t^{+} + 0.704\,a(M_t)\,S_{t-2}^{+}$ |

## Case (&gt;1,&gt;1)

Best possible: 1.201% of the case's variance (0.447% of the total). 962 candidate terms; 7,709,312 fit states.

| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 10.994% | 10.980% | 10.991% | 4.0874% | 10.8 | $10.82 \cdot 0.9735^{\max(a(M_t), a(S_t))}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,S_t^{+}$ |
| 2 | 2 | yes | 2.084% | 2.088% | 2.087% | 0.7774% | 7.2 | $2.27 \cdot 0.9735^{a(M_t)}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,M_t^{+} + 7.18 \cdot 0.9735^{a(S_t)}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,S_t^{+}$ |
| 3 | 4 | yes | 1.445% | 1.449% | 1.450% | 0.5395% | 6.7 | $2.26 \cdot 0.9735^{a(M_t)}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,M_t^{+} + 0.88 \cdot 0.9735^{a(M_t)}\,\cos\big(42.75^\circ\,(\lvert a(M_t) - a(S_t) \rvert - 2.8341)\big)\,S_t^{+} + 6.73 \cdot 0.9735^{a(S_t)}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,S_t^{+}$ |
| 4 | 6 | yes | 1.382% | 1.387% | 1.388% | 0.5162% | 5.9 | $2.44 \cdot 0.9735^{a(M_t)}\,0.9735^{\max(a(M_t), a(S_t))}\,M_t^{+} + 3.07 \cdot 0.9735^{a(M_t)}\,0.951^{\lvert a(M_t) - a(S_t) \rvert}\,\cos\big(42.75^\circ\,(\lvert a(M_t) - a(S_t) \rvert - 2.4682)\big)\,S_t^{+} + 4.04 \cdot 0.9735^{a(S_t)}\,0.735^{\lvert a(M_t) - a(S_t) \rvert}\,\cos\big(43.00^\circ\,(\lvert a(M_t) - a(S_t) \rvert + 1.4210)\big)\,S_t^{+} + 5.94 \cdot 0.9735^{a(S_t)}\,1.0099^{\max(a(M_t), a(S_t))}\,S_t^{+}$ |
| 5 | 8 | yes | 1.351% | 1.355% | 1.357% | 0.5046% | 6.6 | $2.08 \cdot 0.9735^{a(M_t)}\,1.0099^{\lvert a(M_t) - a(S_t) \rvert}\,M_t^{+} + 0.23 \cdot 0.9735^{\min(a(M_t), a(S_t))}\,\cos\big(42.75^\circ\,(a(M_t) - a(S_t) + 0.5577)\big)\,M_t^{+} + 0.13 \cdot 0.9735^{\max(a(M_t), a(S_t))}\,0.937^{a(M_t) - a(S_t)}\,\cos\big(83.28^\circ\,(a(M_t) - a(S_t) - 0.4707)\big)\,M_t^{+} + 6.62 \cdot 0.9735^{a(S_t)}\,0.9735^{\lvert a(M_t) - a(S_t) \rvert}\,S_t^{+} + 1.10 \cdot 0.9735^{\min(a(M_t), a(S_t))}\,\cos\big(42.75^\circ\,(\lvert a(M_t) - a(S_t) \rvert - 2.8312)\big)\,S_t^{+}$ |
