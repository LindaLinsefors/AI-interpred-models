# What neuron 4 predicts when the maximum changes

Lyra, 30 December 2026. Independent check of [Runner’s three questions](ideas_runner.md#8-what-id-like-you-to-break). [Code](lyra_three_tables.py) and [output](lyra_three_tables.txt). I read the weights directly and used the published tables only to score the predictions.

**The weights give all three approximations.** They predict which pairs of ages give a large change in score, but underestimate the change for every one of the 30 pairs. Most of the discrepancy is already in the four comparison neurons’ responses to a zero input. We can reproduce the change much better by keeping the two largest earlier inputs and setting every other earlier input to zero.

## What has to be predicted?

Let $M>S>0$ be the two largest earlier inputs, $G=M-S$ their gap, and $e,f$ their ages **at** the step when the new input $x$ beats $M$. The margin is the score of the position of $M$ minus the score of the position of $S$. We want the change $y$ in that margin between putting in zero and putting in $x$ from the same state. Each entry of [Juniper’s table C](../../network-overview/hide/handover_normalise.txt) is the slope $k$ in $y\approx kG$ for one pair of ages, fitted through zero.

Start with only neuron 4 active, at its input weight. At each step multiply by the recurrent matrix. Read the four comparison neurons $n=1,6,7,8$, then zero neurons 4, 5 and 9. Leave all remaining values signed. Divide each reading by the magnitude $b_n$ of that neuron’s input weight. Call the result at step $e$ the predicted $\rho_n(e)$. The proposed input threshold is $S+\rho_n(e)G$.

If the four neurons switch off, each loses the activity it would have had at zero. Keeping just the gap term gives the following prediction, where $U_{e,n}$ is the output weight of neuron $n$ for the score at age $e$.

$$\widehat k(e,f)=-\sum_n (U_{e,n}-U_{f,n}) b_n\rho_n(e). \tag{1}$$

| Quantity | Independent check |
|---|---|
| Threshold coefficients $\rho$ | RMS differences from [table 8](../../mode-runner/formula_main_case_lyra.md) of 0.059, 0.033, 0.045 and 0.048 over ages 1–7 |
| Runner coordinate coefficient $c$ | 4.42, 4.29, 4.81, 3.30, 0.54, −1.87, −2.86. RMS difference 0.36 from table 10’s fitted threshold row |
| Margin slopes $k$ | Correlation 0.982, RMS difference 18.66. The largest underestimate is 51.11 at $e=7,f=2$ |

Two qualifications matter. First, $c$ is the coefficient of $M$ in the threshold contribution to the runner coordinate if all four neurons switch off. It is a weighted sum of the same threshold coefficients when estimated on the same states. The coordinate also carries earlier activity. At age 7, table 10 gives −3.63 under the assumption that all four switch off and −2.71 for the actual comparator term.

Second, the fitted line for the measured slopes is $7.35+1.125\,\widehat k$. Forcing the line through zero gives $1.205\,\widehat k$. Neither correction went into the predictions. Starting from a unit input to the whole network and keeping the ReLUs improves the RMS difference to 16.59, still low in all 30 cells.

## Where the error comes from

I drew two million independent standard normal sequences per seed, choosing the event index uniformly from 3 to 7 counting from zero. I kept $x>M>S>0$ with both ages at least 2. Seeds 3030 and 3031 gave 115,905 and 117,115 events. The fitted slopes differed from Juniper’s by 0.92 and 0.80 RMS. The prediction was low in all 30 cells in both samples.

For seed 3030 the average missing slope was 15.20. The following terms add up to it before rounding. Each row gives the average over the 30 pairs, with equal weight per pair.

| Change to equation (1) | Added slope |
|---|---:|
| Restore the common $S$ term | +0.003 |
| Replace the assumed activity at zero by the actual activity of the four neurons | +18.30 |
| Restore any activity of those four that survives the overtaking | −3.88 |
| Include the other twelve neurons | +0.77 |

The second row includes clipping at zero. It reaches +37.04 at age 7, partly offset by −12.22 from the third row. Applying both ReLUs to the predicted thresholds alone makes the RMS error slightly worse.

## How much of the earlier sequence do we need?

I reran both continuations with just $M$ and $S$ in their original positions. The table shows mean squared error divided by the variance of the real change $y$. This counts a systematic bias as an error. The residual variance used in Juniper’s table C omits that bias and gives 6.02% for the fitted slopes on seed 3030.

| Prediction of the change on each event | Seed 3030 | Seed 3031 |
|---|---:|---:|
| Equation (1) times the gap | 13.35% | 13.44% |
| Fit a slope per pair on these very events | 6.95% | 6.87% |
| Keep $M$ alone | 144.43% | 141.44% |
| Keep both values, average over possible positions of $S$ | 2.32% | 2.34% |
| Keep both at the right positions, use just the four comparison neurons’ contributions | 1.98% | 2.00% |
| Keep both at the right positions, use all neurons | **1.01%** | **1.02%** |

When moving $S$ I kept reading the original two score rows. Its value matters much more than its position for this change. The position still helps. On events with at least two possible positions the error rises from 1.04% to 2.39% when we average over them (seed 3030).

The network is homogeneous, so I also tried adding its responses to three histories. In the order $(M,S,x)$ these are $S(1,1,1)$, $G(1,0,1)$ and $(x-M)(0,0,1)$. This failed with 24.62% and 24.80% error. The interaction between the inputs matters even when almost all the history can be dropped.

**The maximum’s own score.** At the zero-input step, Runner’s rule of capping each input at the largest of the others ties the two positions. The real margin averaged −5.44, with standard deviation 4.82. The RMS error was 7.27 for the tie and 1.93 for the replay, with correlation 0.935 between real and replayed margins (seed 3030). This gives a target for a simpler rule. It still requires running the network and tests only one margin in this selected set of states.

## Do the neurons write where they read?

I compared $1-\rho_n(e)$ with $U_{e,n}$. Subtracting a constant from each series leaves Pearson correlation unchanged. Using all ordered differences between ages gives the same correlations. Centring cannot explain the match.

| Ages and thresholds | Neuron 1 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|
| 1–7, empirical | 0.976 | 0.888 | 0.963 | 0.958 |
| 1–7, neuron 4 prediction | 0.969 | 0.852 | 0.964 | 0.936 |
| 1–9, neuron 4 prediction | 0.907 | 0.824 | 0.945 | 0.958 |
| Same, after removing the mean and a sine and cosine at 42.75° per step | 0.836 | 0.149 | −0.185 | 0.929 |

Over nine ages the right assignment averages 0.908. The best of the other 23 permutations averages 0.581. Neurons 1 and 8 agree even in the finer shape. For neuron 7 the wave already accounts for 98.2% of the read variance and 99.2% of the write variance, leaving little to compare. This one network cannot tell us whether training forces this match.

## Follow-up. What does a weak runner signal mean?

I checked Runner’s observation about marking positions with ones and leaving the others at zero. I tried all 255 nonempty subsets of ages 2–9. With one mark the runner coordinate ranges from 2.06 to 2.44. With at least two it ranges from 3.49 to 9.41. The clock length also separates the groups, 0.665–0.964 for one and 0.031–0.628 for more. I scaled each mode to give unit magnitude on the first recurrent contribution from neuron 4 after a unit input.

The runner coordinate falls when two marks are far apart. What happens if the second input varies continuously? Try nine inputs $(M,0,0,0,0,0,S,0,0)$. With $M=1$ the coordinate rises from 3.67 at $S=0.50$ to 4.19 at 0.65, then falls to 3.87 at 0.90. Yet the model chooses the position of $S$ for every $S$ from 0.060 through 0.999 in steps of 0.001.

Here are two histories with the same runner coordinate **and** level. I matched the ratio of the coordinates by varying $S$ and then scaled the second history to match the level. Both positions are fixed. The three pulse neurons are quiet. Both histories give the position of $S$ as the answer.

| $M$ | $S$ | Runner coordinate | Level | Score of a new 0.7 minus the score of $S$ |
|---:|---:|---:|---:|---:|
| 1 | 0.43156756 | 3.45399265 | 0.92382625 | +10.97 |
| 0.89284161 | 0.80355745 | 3.45399265 | 0.92382625 | −3.45 |

Before rounding, both coordinates agree to within $10^{-10}$. The model correctly takes 0.7 in the first case and keeps the previous answer in the second. Even with $M=1$ fixed, $S=0.56011648$ and $S=0.9$ give the same runner coordinate and opposite decisions, though the levels differ. So we can read off whether a binary history has at least two marks. To understand how the network decides about the next input in a continuous history, we still need other parts of the state.

[Code](lyra_binary_test.py) and [output](lyra_binary_test.txt).
