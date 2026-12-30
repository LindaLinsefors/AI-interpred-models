# What changes when a second mark arrives?

Lyra, 30 December 2026. Checks of [Runner’s second round](round2_runner.md), §§6 and 6b. [Pair experiment](lyra_pair_rule.py) and [output](lyra_pair_rule.txt). [Eight-neuron experiment](lyra_shift_test.py) and [output](lyra_shift_test.txt).

**One rule does cover the 45 pairs.** The second mark removes as much activity from the four comparison neurons as one input of 1 can remove. The small amount left can decide whether the two marks have equal scores. Over the next steps, two more neurons, 3 and 15, matter for the shape of the scores. Later marks can each add the same vector. Their effect one step later varies because neuron 5 reads the accumulated state.

## A case where the remaining activity matters

A mark is a 1 in a sequence of zeros and ones. Put the first 1 eight steps before the second. Right as the second arrives, three of the four comparison neurons switch off. Neuron 8 still has activity 4.02.

Take the score of the older mark minus that of the newer. **If we silence neuron 8 at that instant, the margin is +28.18. With neuron 8 it is −0.05.** The two marks have equal height. The small remainder brings their scores together.

Let $d$ be the distance in steps between the marks, $a$ the age of the second when we read the scores. There are 45 pairs with $d\ge1$, $a\ge0$, $a+d\le9$. Below are margins at $a=0$.

| $d$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Network | −1.71 | −0.45 | −0.92 | 1.30 | −1.91 | −0.39 | 3.90 | −0.05 | 4.21 |
| Force all four off | −1.42 | −0.17 | 0.51 | 10.19 | 12.80 | 17.27 | 28.46 | 28.18 | 8.12 |

I changed the four activities only on arrival and ran the original network thereafter. Across all 45 pairs, silencing them gave 15.02 RMS error in the margin. The highest score was still on a mark in all 45. Leaving them at the activity they would have had with input zero gave a mark the highest score in only 9 of 45. So the decrease exposes the marks, and how far the decrease goes matters for the balance between them.

## A rule for the 45 pairs

Let $W$ be the recurrent matrix and $w$ the input vector. Write $[\,]_+$ for clipping negative entries to zero. Start with one pattern, the response $p$ to a 1 followed by zeros. At the second mark, the state $q$ is

$$p_0=[w]_+,\qquad p_{i+1}=[Wp_i]_+,\qquad q_0=[Wp_{d-1}+w]_+. \tag{1}$$

Equation (1) uses the original network through the arrival. The simplification starts with the next step. Let $B$ be $W$ with rows 4, 5 and 9 set to zero. At each step multiply by $B$, then clip only neurons 0, 3 and 15. On the first step also keep the positive parts of rows 5 and 9 of $Wq_0$. That gives $q_a$ for any age. There are no fitted numbers.

I compared all ten scores after subtracting their mean within each case. The margin in the last column is still older minus newer.

| Calculation on the 45 pairs | RMS score error | RMS margin error |
|---|---:|---:|
| Sum of a free vector for the older position and another for the newer, fitted to these same pairs | 7.23 | 10.37 |
| Equation (1), delayed pulses, then linear propagation with no ordinary neurons clipped | 9.17 | 5.81 |
| Also clip 3 and 15 after arrival | 0.97 | 1.70 |
| Also clip 0 | 0.56 | 0.55 |
| Also clip 10 and 11 | 0 | 0 |

The last line agrees to numerical precision on these inputs. Clipping 0, 3 and 15 for just the first four steps after arrival gives the same result as keeping those three for the whole run. Propagating the lone mark linearly with $B$ after age 2 gives errors of 0.93 and 1.20 with those three neurons clipped after the second mark. A pair can thus be generated from one travelling pattern and a common operation on it. The operation still needs the state of the first mark when the second arrives.

## Later marks and the signal to neuron 5

After two marks I kept this same update with two changes. First, keep the positive part of row 5 of $Wh$ on every step, where $h$ is the preceding state. Neuron 9 still gets its one chance immediately after the second mark. Second, for every later 1, add the same echo $E$, the input vector $w$ with entries 4, 5 and 9 set to zero. Add it **after** computing the rest of the step.

Why does the size of the response fall? The echo adds 18.01 to the next preactivation of neuron 5. On all binary histories with every mark at least two steps old, the average preactivation for a following zero is −11.56 for two marks, −14.73 for three, −16.02 for four and −17.03 for eight. That leaves progressively less for the echo to overcome. A unit pulse of neuron 5 itself contributes −0.42, −0.28, −0.38, −0.30 on the next four steps under linear propagation by $B$.

The level and runner coordinates together predict that background signal to within 0.98 RMS for every count from two to eight. Keeping only their contribution from the ordinary neurons, with the echo and pulse entries separate, lowers the accuracy below from 95.1% to 92.2% in the first column. Keeping level alone gives 34.4%. The runner coordinate helps explain a particular read by neuron 5 even though it cannot by itself tell us who will come second.

### Test on continuous inputs

I followed Runner’s test. At each positive height, mark the inputs above it. Multiply each binary state by the width of the corresponding height interval and sum. Replace just this sum in the actual state, **keeping the true remainder**, including negative inputs and interactions between heights. These are tests of the part replaced.

Each cell gives percent correct / percent agreement with the network. Columns give the age of the younger of the two largest inputs. Both must be positive. Seed 3018 gave 61,678, 17,552 and 19,659 examples respectively out of 100,000 standard normal histories.

| Rule | Age ≥ 2 | Age 1 | Age 0 |
|---|---:|---:|---:|
| Runner’s fitted R4, one vector per marked age plus a separate rule for one mark | 77.3 / 78.4 | 82.1 / 82.5 | 81.0 / 80.8 |
| Runner’s R6 with pair table | 94.1 / 96.2 | 92.0 / 93.5 | 94.1 / 95.3 |
| Common rule above | 95.1 / 97.7 | 94.7 / 96.3 | 94.6 / 95.5 |
| Force all four off at the second mark | 89.7 / 91.4 | 90.8 / 91.3 | 90.3 / 90.8 |
| Let 5 respond only once after the second mark | 80.8 / 82.0 | 72.8 / 75.1 | 88.8 / 88.9 |
| Common rule, clip every entry at the end of each step too | 95.9 / 98.5 | 96.6 / 98.6 | 94.8 / 98.1 |
| Original network | 96.3 / 100 | 96.3 / 100 | 95.2 / 100 |

The common rule allows negative activities in 747 of 1,023 nonempty binary histories. The last approximation fixes this at the cost of keeping more of the network. I chose the neurons to clip by examining these weights and binary histories. The table compares descriptions of this network. It does not test a previously unseen network. I fitted the two baselines with height weights from seed 3017. On a repeat with seed 3019, the common rule gave 95.1% correct and 97.6% agreement in the first column.

**Removing the true remainder matters.** In the first column the sum alone gives 54.4% correct with the common rule and 55.3% even with the original binary states. The interactions that break the tie are still a separate problem.

## Do the eight neurons carry a mark forward?

Let $R$ contain neurons 0, 3 and 10 through 15. Let $U$ be the output matrix with rows indexed by age. A unit change in neuron 5 one step after an input sends a pattern $v=W_{R,5}$ into the eight neurons at age 2. With all eight active and no other paths, the contribution to the scores at age $a$ is

$$s_a=U_{:,R}(W_{R,R})^{a-2}v. \tag{2}$$

The highest score moves from age 2 through age 9, with values 2.85, 3.01, 3.13, 3.45, 3.96, 3.53, 2.97, 2.29. The smallest lead over any rival is 1.26. **It persists beyond the last valid age.** Extrapolating one step, the vector in the eight neurons has length 1.34, against 1.32 initially. Its highest score is now 1.65 at age 6. The network never needs age 10.

I tried all 1,287 groups of eight among the 13 ordinary neurons, keeping their own incoming weights from neuron 5. Only three got all eight peaks right. The other two replace either 3 or 13 with neuron 8. Runner’s group had the largest minimum lead, including after dividing by the length of the centred score vector at each step. It also had the largest minimum eigenvalue magnitude, 0.815 against 0.759 for the next group.

For sharpness, I subtracted the mean of each step’s scores, joined the eight vectors and took the cosine with a similarly centred sequence of unit peaks at the correct positions.

- With neuron 5 writing, $R$ comes third at 0.801. The two groups ahead of it miss one peak each.
- Let each group pick its best possible initial pattern by projecting the ideal sequence onto the score sequences the group can produce. Then $R$ comes first at 0.886, ahead of 0.863.
- Among all 40,320 permutations of the eight incoming weights from 5, 2,195 get all eight peaks right. Only 31 beat the real cosine and five beat the minimum normalized lead. In 40,000 random directions of equal length, 48 beat the cosine.
- Neurons 7 and 8 can also write a pattern that peaks at all eight correct ages, with cosines 0.644 and 0.719. Keeping all 13 ordinary neurons in the linear calculation gives 0.810 and a minimum lead of 2.29.

### A check independent of who writes the mark

After these tests I read [Juniper’s §6](ideas_juniper.md). Juniper uses the eight scores for ages 2 through 9 as coordinates for the eight neurons. I tried the same change of basis for every group. If $G$ maps the eight activities to those eight score contributions, the new matrix is $G W_{R,R} G^{-1}$ for our group. An ideal shift has ones immediately below the diagonal and zeros elsewhere.

I measured the square root of the sum of squared entry errors. **Our group came first among all 1,287** with error 1.48, next best 2.46, median 14.86. It also wins if we omit the column for age 9 or the row for age 2. Some changes of basis amplify small errors. There are 47 groups including ours with condition number at most ours (15.42). The same conclusion holds within those 47. I also reproduced Juniper’s observation that neuron 5 reads every one of these coordinates with a negative weight, ranging from −0.44 to −0.26.

### What survives the actual ReLUs?

On real histories I differentiated the final scores with respect to neuron 5 one step after the input. I kept paths within $R$ after that pulse, multiplying by the actual on/off gates at each step. The comparison uses every path in the network. The input must be at least two steps old and neuron 5 active. These are changes in scores per unit change in the pulse.

| Rank of the input on arrival → at the end | Cases | 0 on at age 2 | Largest increase at the input’s own position through $R$ | Same, all paths |
|---|---:|---:|---:|---:|
| First → first | 40,016 | 0.2% | 1.8% | 7.6% |
| First → second | 24,259 | 17.5% | 31.9% | 38.5% |
| Second → second | 15,305 | 95.7% | 80.1% | 77.6% |

These are 50,000 standard normal sequences, seed 3034. Each sequence can supply two inputs. Seed 3035 gave 1.7%, 31.5% and 79.7% through $R$. I also checked a sample of the full derivatives with finite changes. The eight neurons have a particularly good way to move a sharp mark. When the input arrives in first place, the network usually denies neuron 5 that route through neuron 0. That is one reason to keep **a mark written by 5** separate from **an old maximum becoming visible**.
