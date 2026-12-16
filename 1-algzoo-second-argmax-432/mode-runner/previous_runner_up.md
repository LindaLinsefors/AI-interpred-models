# How the network stops comparing with the previous runner-up

*Lyra · 16 December 2026*

The 16-neuron network has to name the position of the second largest of ten inputs. Suppose the largest input so far is 1.6 and the runner-up is 0.4. An input of 1 arrives. The next contender should have to beat 1, regardless of whether the previous runner-up was 0.4 or 0.7.

**One connection does much of the work of keeping that comparison stable.** One step after the 1 arrives, neuron 5 is less active if the previous runner-up was larger. Neuron 5 inhibits neuron 0. A step later, the weaker inhibition lets neuron 0 push down the score of the 1 relative to the next contender. Other routes push the comparison the other way. The two effects nearly cancel.

**The order of arrival matters.** Swap the 1 and the 1.6. The network still has to compare with 1, but now the 1.6 is the later arrival. Neuron 0 is almost always off two steps after it. The same connection then has almost no effect.

I tested this by changing the previous runner-up and withholding the change from just that connection for one step. For contenders close to the correct boundary, this changed **35.4% of answers** in the first order and **0.024%** in the second.

## 1. One sequence

Here are the ten inputs, counting positions from zero.

$$(0,\ 0,\ 0,\ 0.4,\ 1.6,\ 0,\ 1,\ 0,\ 0,\ 1.05).\tag{1}$$

The correct answer is position 9, where the 1.05 arrived. Raising 0.4 to 0.7 leaves the answer unchanged.

Write $h_t[n]$ for the activity of neuron $n$ after step $t$, and $W[n,m]$ for the weight from neuron $m$ to neuron $n$ one step later. I ran the sequence a third time with 0.7. When computing neuron 0 at step 8, I used the value of neuron 5 at step 7 from the 0.4 run. Every other connection received its usual input. I call this **holding $5\to0$ fixed**. In all the experiments I did this just once, two steps after the later of the two largest inputs in the prefix.

Vary the last input from 0.5 to 1.3. The **boundary** is the value at which the network starts choosing this last input.

| Previous runner-up | $5\to0$ | $h_7[5]$ | $h_8[0]$ | Boundary | Answer at 1.05 |
|---|---|---:|---:|---:|---:|
| 0.4 | Normal | 10.574 | 6.079 | 1.001 | 9 |
| 0.7 | Normal | 8.710 | 7.241 | 0.991 | 9 |
| 0.7 | Held fixed | 8.710 | 5.538 | 1.105 | 6 |

*Table 1. I checked every interval on which the scores are linear in the last input. There is just one change of winner in the range tested.*

The last two rows differ by $7.241-5.538=1.703$ in neuron 0. We can recover this from the weight $W[0,5]=-0.9134$ and the change in neuron 5.

$$-0.9134\,(8.710-10.574)\approx 1.703.\tag{2}$$

The boundary moves down by 0.114, undoing most of the rise from 1.001 to 1.105. With the 1 and 1.6 exchanged, neuron 0 stays at zero in all three runs. The boundaries are 1.011, 0.992 and 0.992.

## 2. Does it change which input wins?

Consider the inputs up to but excluding the test input. Call the later of the two largest inputs the **event**. When the later input comes second, the event is a **new runner-up**. When it comes first, the event is an **overtaking**.

I drew sequences in pairs, exchanging the two largest inputs to get the other order. Write $M$ and $S$ for the largest and second largest before the test input, and $S_{\rm prev}$ for the runner-up just before the event. I required $S_{\rm prev}>0$ and at least two intervening inputs between the event and the test. I raised $S_{\rm prev}$ halfway to $S$. Then I compared two runs of this changed sequence, one normal and one holding $5\to0$ fixed as in table 1.

The test input was uniform about $S$, extending 20% of the smaller of $S-S_{\rm prev}$ and $M-S$ on either side. This keeps it below $M$ and above both values of the previous runner-up. Every sequence has the same correct answer before and after the change.

| Event | Test input | Normal accuracy | Accuracy holding $5\to0$ fixed | Answers changed |
|---|---|---:|---:|---:|
| New runner-up | Above $S$ | 89.3% | 43.8% | 46.0% |
| New runner-up | Below $S$ | 54.4% | 79.0% | 24.9% |
| **New runner-up** | **Both** | **71.8%** | **61.5%** | **35.4%** |
| **Overtaking** | **Both** | **70.83%** | **70.82%** | **0.024%** |

*Table 2. 139,550 pairs from standard normal inputs. I kept all eligible pairs regardless of the network's answers. These are deliberately close comparisons. The accuracy drop after a new runner-up is 10.36 percentage points with a paired standard error of 0.16 points.*

Holding the connection fixed makes the network reluctant to accept the test input. That helps below $S$ and hurts more above it. With the connection intact, raising the previous runner-up changed 7.3% of answers after a new runner-up. Holding it fixed raised that figure to 33.5%. Those two comparisons use the original sequence as the reference. Table 2 compares the two runs **after** raising the previous runner-up.

Two checks help interpret the size of this effect.

- With inputs uniform on $[-1,1]$, holding $5\to0$ fixed changed 35.4% of answers after a new runner-up and 0.083% after an overtaking.
- Holding $10\to0$ fixed instead changed fewer answers after a new runner-up on the normal sample, 18.4%, but reduced accuracy slightly further, to 60.3%. Its errors went the other way. Accuracy above $S$ rose to 94.1% and accuracy below $S$ fell to 26.7%.

## 3. Where the two scores cancel

The question behind this experiment came from [table 7a of the main-case report](formula_main_case_lyra.md). When $S_{\rm prev}$ increases, the scores for the test input and the current runner-up often both fall. Since the network compares the scores, their common movement has little effect. Which weights make them move together?

Let $x^*$ be the boundary. Measure its sensitivity by how far it shifts per unit increase in $S_{\rm prev}$. A sensitivity of 1 means it follows the previous runner-up one for one. The ideal value is zero.

At $x^*$ let $d$ be the slope of the test input's score minus the current runner-up's score as we vary the test input. Keep the test input fixed there and increase $S_{\rm prev}$ slightly. Write $\Delta s_{\rm test}$ and $\Delta s_{\rm runner}$ for the changes in those two scores. While the same neurons remain active and the same two positions compete, the change needed to restore the tie is

$$\Delta x^*=\frac{-\Delta s_{\rm test}+\Delta s_{\rm runner}}{d}.\tag{3}$$

So a fall in the test input's score makes a positive contribution to the boundary shift. A fall in the runner-up's score makes a negative contribution.

The earlier question concerned a particular part of this sensitivity. Each neuron's ReLU sets negative inputs to zero. A neuron that is off therefore stops passing small changes in its input. To see how much cancellation is already present before accounting for this at the event, let all neurons except the three pulse neurons (4, 5 and 9) pass the small change at that step. The three pulse neurons keep their observed on/off decisions. Keep the original activities everywhere and use the observed decisions at every other step. I call this calculation **carried**, following Juniper. The **actual** calculation uses the observed decisions throughout.

| After a new runner-up | $5\to0$ | From test score | From runner-up score | Sum | Scores move together |
|---|---|---:|---:|---:|---:|
| Carried | Held fixed | +0.614 | −0.003 | +0.611 | 49.7% |
| Carried | Normal | +0.410 | −0.528 | −0.119 | 96.8% |
| Actual | Held fixed | +0.273 | +0.026 | +0.300 | 50.6% |
| Actual | Normal | +0.181 | −0.214 | −0.033 | 94.9% |

*Table 3. Means of the two terms in equation 3 per unit increase in the previous runner-up, using the trained output weights. The last column counts individual sequences. Only the sum is invariant to adding a common function of the state to all scores. The sums use unrounded numbers.*

**In the carried calculation, holding this one connection fixed leaves almost zero mean response in the runner-up's score.** Restoring it supplies almost the entire −0.528. It also changes the test score's contribution by −0.204. Both changes bring the boundary closer to independence from the previous value.

This works within individual sequences too. In the actual network, restoring the connection reduces the absolute sensitivity in 92.6% of cases. The mean absolute sensitivity falls from 0.310 to 0.056. Holding **all** inputs to neuron 0 fixed together gives 0.143. The inputs to that neuron already partly cancel each other.

After an overtaking, the carried sensitivity averages +0.902 with or without the connection. Using the actual on/off decisions at the event brings it to −0.009. [Juniper's calculation](hide/formula_search/v_juniper/sprev_through_event.txt) attributes most of that change to comparators 1, 6, 7 and 8.

## 4. How long does neuron 0 keep affecting the right position?

[Juniper found](../relu-neurons-0-15/report.md) that neuron 0 acts as a delayed comparison with the old maximum. Two steps after an overtaking its ReLU usually clips its activity to zero. In the sample for table 3, neuron 0 was active two steps after **99.58% of new runner-ups**. The corresponding fraction after overtakings was **0.061%**. Restricting both estimates to pairs where I could measure both boundaries gives 99.66% and 0.013%.

When neuron 0 is active, why does a change there still affect the right score several steps later? I added one unit of activity to neuron 0 in the derivative calculation, two steps after a new runner-up. I followed the change up to the test input. The quantity of interest is its effect on **the runner-up's score minus the test score**, the numerator of equation 3.

Here is a prediction from the weights. Let $a$ be the age of the new runner-up when the test input arrives. Let $v_a$ be the change in the 16 activities from the unit added at age 2. Start with a 1 at neuron 0 and zeros elsewhere. At each subsequent step multiply by $W$ and set the three pulse entries to zero. Call this last operation $P$. The network's output matrix $U$ reads the score for age $a$ from row $9-a$.

$$v_2=(1,0,\ldots,0)^\top,\qquad v_{a+1}=P Wv_a.\tag{4}$$

$$\text{Predicted change in score difference at age }a=(U[9-a,:]-U[9,:])v_a.\tag{5}$$

This is the network's **resting map**. It assumes all non-pulse neurons pass the change. The prediction holds well for three steps. Then one particular ReLU matters.

| Age at test | Resting prediction | Measured mean | Prediction if neuron 10 was off at age 6 | Measured mean in that subset |
|---|---:|---:|---:|---:|
| 3 | −4.21 | −4.20 | — | — |
| 4 | −4.45 | −4.43 | — | — |
| 5 | −3.78 | −3.81 | — | — |
| 6 | −4.32 | −2.46 | −0.43 | −0.51 |
| 7 | −4.24 | −1.91 | −0.35 | −0.42 |

*Table 4. A fresh sample of 122,440 new runner-ups. To predict the fourth column, set entry 10 of $v_6$ to zero once, then continue as before. When neuron 10 was on at age 6 the measured means were −4.41 and −4.25 at ages 6 and 7.*

For the 10,551 tests at ages 6 and 7, using that single observed on/off decision reduces the mean absolute prediction error from **2.05 to 0.096**. Juniper had seen neuron 10 interrupt a signal from neuron 0 after a new maximum. Here it also interrupts the effect of an ordinary new runner-up.

We can now calculate the part of the boundary shift that passes through $5\to0$. Let $b$ denote the event step. Let $K$ be the change in score difference per unit added to neuron 0, as in table 4. When neuron 0 is active at step $b+2$,

$$\Delta x^*_{5\to0}=\frac{K}{d}\,W[0,5]\,\Delta h_{b+1}[5].\tag{6}$$

When neuron 0 is off, this term is zero. Using the prediction for $K$ with the observed decision of neuron 10 gives a mean absolute error of 0.0048 in this contribution per unit increase in $S_{\rm prev}$, against a mean magnitude of 0.338. That calculation still uses the measured response of neuron 5, the state of neuron 0 and the measured slope $d$.

## 5. What this explains and what remains open

There are two reasons the connection is effective after a new runner-up. Neuron 0 usually passes the change, and its effect travels with the position that the next input has to beat. After an overtaking the connection usually stops at neuron 0. Even if I inject the change just after its ReLU, the mean effect on the score difference is −3.17 for the later arrival, now the maximum, and only −0.12 for the earlier arrival, now the runner-up.

**Why is the cancellation so close?** In the actual network after a new runner-up, the mean sensitivity through $5\to0$ is −0.333 and the rest contributes +0.300. Equation 6 explains how the first term reaches the comparison. I have no prediction from the weights alone for why the other routes should give almost exactly the opposite amount.

I checked all 256 connections from step $b+1$ to step $b+2$, holding each fixed in turn. After a new runner-up, $5\to0$ produced the largest root mean square sensitivity in the actual calculation, 0.392 against 0.100 intact. The next was $10\to0$ at 0.239. In the carried calculation $8\to0$ came first, 0.716 against 0.643 for $5\to0$. This ranking concerns sensitivity to the previous value. Table 2 shows why the ranking by accuracy can differ.

## 6. Samples and checks

I drew independent standard normal inputs unless otherwise stated. The prefix length was uniform from 3 to 10 before selection. I required room for one more input, both largest inputs at least two steps old before that input, and a positive previous runner-up. The finite changes in §2 used all such pairs.

For the local calculations I looked for a change from rejecting to accepting the test input between $2S_{\rm prev}-S$ and $(M+S)/2$, then used bisection. I kept crossings where the competing position was the current runner-up. This finds a local boundary. Only the example in §1 includes a check for other crossings throughout the interval.

- [Pilot](hide/score_motion/pairs.py) and [follow-up](hide/score_motion/probe.py), seed 1614. My first guess was that the choice of which score to read explained most of the difference. Swapping the positions also changed the active neurons. The pilot suggested testing the connection from neuron 5 to neuron 0.
- [Connections](hide/score_motion/routes.py) and [results](hide/score_motion/routes.txt). The first million draws gave 140,595 eligible pairs, 123,699 retained new runner-ups, 130,262 retained overtakings and 120,007 pairs with both retained. I quote this sample (seed 1701). On another million (1702), the mean absolute sensitivity after a new runner-up was 0.056 intact and 0.311 holding $5\to0$ fixed. The top two connections in each ranking above kept their places.
- [Larger changes](hide/score_motion/larger_changes.py) and [results](hide/score_motion/larger_changes.txt), seeds 1703 and 1704. This simulation reads the weights separately and computes the network's answer directly. [The example and derivative checks](hide/score_motion/checks.py) have [separate results](hide/score_motion/checks.txt). Increasing the previous runner-up by $10^{-8}$ and locating the crossing again agreed with the calculated sensitivity to within $0.000004$ in 7,964 new runner-ups and 8,429 overtakings (1705), for both calculations with the connection intact and held fixed.
- [Prediction from the weights](hide/score_motion/one_gate.py) and [results](hide/score_motion/one_gate.txt), seed 1706. The script uses the actual state of neuron 10 at age 6. Predicting that decision from the inputs remains open.

I ran these checks myself. No one else has reviewed this investigation yet.
