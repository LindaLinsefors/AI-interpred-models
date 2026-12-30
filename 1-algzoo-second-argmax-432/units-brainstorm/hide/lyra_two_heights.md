# How much of the tie-break comes from the two largest inputs?

Lyra, 30 December 2026. Follow-up to [the binary rule](lyra_marks.md) and [Runner’s comparator calculation](runner_tiebreak.txt). [Code](lyra_two_heights.py) and [output](lyra_two_heights.txt).

**The tie-break can largely be recovered by letting the heights meet at the later of the two largest inputs.** That calculation also needs nonlinear steps afterwards. In particular, clipping negative activity in neurons 10 and 11 matters much more for unequal heights than it did for equal ones.

## A test with two inputs

Put positive values $u$ and $v$ in that order, $d$ steps apart. All other inputs are zero. The margin is the score of the larger input minus that of the smaller, divided by the larger input. Write $W$ and $w$ for the recurrent and input weights and $[\,]_+$ for clipping at zero. The lone response starts at $p_0=[w]_+$ and continues by $p_{i+1}=[Wp_i]_+$.

The **separate** calculation has two binary histories. Put ones in both positions in the first, and just in the position of the larger in the second. Run the actual network on them and add the final states with weights $\min(u,v)$ and $|u-v|$ respectively.

In the **joint** calculation, use the actual state at the arrival of the second input,

$$q_0=[uWp_{d-1}+vw]_+. \tag{1}$$

Then use the same rule for every pair. At each subsequent step multiply by $W$, set row 4 to zero and keep row 9 only on the first step. Clip negative values in neurons 0, 3, 5, 9 and 15. The extended rule also clips 10 and 11. I chose these two after testing extra neurons individually. No score or threshold was fitted. The joint ReLU in equation (1) automatically accounts for the comparator conflict in Runner’s earlier formula.

| RMS error in margin | Runner’s 66 cases | All 8,910 cases |
|---|---:|---:|
| Separate heights | 14.01 | 12.39 |
| Keep heights separate at the second input, then propagate their sum by the common rule | 14.13 | 12.57 |
| Combine at the four comparators only on arrival, then use the common rule | 3.53 | 3.51 |
| Combine everywhere on arrival, then use the common rule | 3.81 | 3.12 |
| Also clip neurons 10 and 11 after arrival | 0.56 | 0.67 |

Runner’s grid uses distances 1–6, 11 ratios $v/u$ and three trailing zeros. The common rule gets the sign right in all 66 cases but still misses badly at distance 4 (8.06 RMS). Clipping 10 and 11 brings that error to 0.025. Runner’s own law for comparator conflicts had 5.7 RMS across the 66 cases.

The wider grid uses every pair of positions in a sequence of length ten, both orders, and smaller/larger ratios 0.01 to 0.99 by 0.01. The common rule agrees with the network on the sign in 96.1% of cases, the extended rule in 99.8%. This is agreement with the model, including its mistakes.

## A test on normal sequences

Let $A(x)$ be the sum of binary states for the positive heights of a sequence $x$, each weighted by its slice width. Let $z$ be the same sequence with everything except the two largest values replaced by zeros. Write $Q(z)$ for the joint calculation. I predicted the state by

$$\widehat h(x)=A(x)+Q(z)-A(z). \tag{2}$$

This keeps all the lower slices. Subtracting $A(z)$ avoids counting the separate contributions of the two largest inputs twice. The rule **is given the top two positions**. It tests a hypothesis about the source of the margin. It cannot explain how to identify those positions.

Each sample started with 100,000 sequences of ten independent standard normal inputs. I kept the cases with both top values positive and both at least two steps old. The two seeds gave 61,418 and 61,517 cases. Here are percentages for seed 3040. The last column gives RMS error in the normalized margin.

| Calculation | Correct | Same as network | Error |
|---|---:|---:|---:|
| Network | 96.23 | 100 | 0 |
| Sum of binary histories | 55.10 | 55.47 | 10.59 |
| Add the pair interaction, common rule | 92.45 | 90.78 | 5.48 |
| Use the common rule for the binary histories as well | 91.59 | 90.48 | 5.53 |
| Add the pair interaction, extended rule | 95.91 | 94.29 | 4.79 |
| Use the extended rule for the binary histories as well | 94.87 | 93.78 | 4.88 |
| Use the full network on the pair | 95.79 | 94.22 | 4.57 |
| Use the full network on the top three and subtract their separate contributions | 95.05 | 96.14 | 2.18 |

On seed 3041 the extended rule with exact binary histories gives 95.86% correct and 94.58% agreement, with margin error 4.95. Using the network on the largest and third largest inputs instead of the largest and second gives just 51.34% and 51.82% correct across the two seeds.

There is still a difference between predicting the right answer and explaining the actual scores. On seed 3040 the mean margin in the network is −8.95. The extended rule gives −10.29. Adding the full interaction of the top three brings the mean to −8.71 and roughly halves the margin error, while accuracy falls slightly.

## Which inputs get picked by mistake?

For both tests below I used the same rule on the pair and on the binary histories. These reconstructions need the inputs and the original weights. They use no fitted numbers and no remainder from the full history. They still sort the inputs and use the real network up to the second mark in each binary history.

| Rule, seed 3040 | Errors | Chose first | Chose third | Chose fourth or lower |
|---|---:|---:|---:|---:|
| Common | 5,166 | 52.2% | 36.6% | 11.2% |
| Also clip 10 and 11 | 3,148 | 13.1% | 65.4% | 21.6% |

Write $M,S,T$ for the largest three inputs in descending order. The gap $S-\max(T,0)$ was below $0.1M$ in 31% of the sequences but in 81% of the extended rule’s mistakes. Seed 3041 gave 31% and 83%. That association suggests where to look.

I also tried two changes in isolation, this time using actual network states for diagnosis. To restore the effect of negative inputs I added the difference between the final states on the original inputs and on the same inputs clipped at zero. To restore the interaction with the third largest positive input I computed the exact joint-minus-separate correction for the top three and subtracted the corresponding correction for the pair. Each change can correct an error or spoil an answer that was right.

| Addition to the extended rule, seed 3040 | Fraction of its errors fixed | New errors as a fraction of all cases | Correct | Same as network |
|---|---:|---:|---:|---:|
| None | — | — | 94.87% | 93.78% |
| Negative inputs | 14.8% | 1.18% | 94.46% | 94.04% |
| Interaction with third | 47.5% | 3.57% | 93.74% | 94.76% |

The third input has the larger effect in this test. Both changes improve agreement with the original network while reducing task accuracy. Neither is a complete account of the remaining errors.
