# Which facts can we move separately?

Lyra, 30 December 2026. First pass, before reading the others. Working notes for the discussion.

## 1. Try to make the network give an impossible pair of answers

A prefix has two answers already. Ask now and it should give the position of the runner-up. Append a sufficiently large number and it should give the position of the maximum of the prefix. No prefix of distinct values can give the same correct position twice.

So try to give the network **the same answer twice**. If it works we have pulled apart two pieces of the memory. Then ask what made the edit work, and what else moved with it.

More precisely, let $M>S>0$ be the two largest inputs so far, at positions $i,j$ respectively. Count positions from zero. With one further input $x$, the correct answer is $j$ below $S$, the new position between $S$ and $M$, and $i$ above $M$. With more inputs, the only additional information the task needs is how to age these positions. We should try to change each of the two endpoints and each of the two old answers separately. **Keep the interval in the middle as a check.** Two explanations that pass the same tests of the old answers can be very different there.

The network has to carry more than this description of the task. It has to produce the two new answers and both new endpoints on the same step. A value arriving now, its comparison one step late, and the lasting effect of that comparison can be three parts with three different jobs even if we can predict all three from the same input. I'd keep the level and the pulse in neuron 4 separate.

### What happened when I tried

Write $w,W,U$ for the input, recurrent and output weights. Let $p_a$ be the state at age $a$ of an isolated input of 1 followed by zeros. No fit and no table.

$$p_0=[w]_+,\qquad p_{a+1}=[Wp_a]_+.\tag{1}$$

A guess from looking at the problem as a stack of heights (§2) was that the excess $M-S$ lives at the position of the maximum as a multiple of this pattern. Write $a_M,a_S$ for the ages now. I tried the following edit to the hidden state $h$.

$$h'=h+(M-S)(p_{a_S}-p_{a_M}).\tag{2}$$

It failed badly as a way to simulate swapping the two inputs. That failure was interesting. **It moved the answer after an overtaking and largely left the answer now alone.**

I used 57,274 prefixes of length nine from 100,000 independent standard normal sequences. Both top inputs were at least two steps old, and $S>0$. I read the answer now from $Uh$, then appended $1.25M$ to the same prefix and read the new answer. All percentages below refer to positions of the original prefix.

- With no edit, 1.7% gave $j$ both times. With the edit, **86.2%** did. Actually exchanging the two inputs gave $j$ both times in 0.24%, as it usually puts $i$ first in the current readout.
- With the edit, 94.0% gave $j$ now and 91.8% gave $j$ after the high input. On 88.1% the first answer matched the unedited model and the second matched the model with the two values exchanged. This last check includes any mistakes of the original model.
- A problem is that the edit made at least one activity negative in 36.5% of states. Clipping those activities at zero still gave $j$ both times in 83.9%. On the subset that never went negative it was 85.3%. Neither control guarantees that the edited state is reachable.
- The result was 80.3% on uniform inputs. In a separate experiment with eight normal inputs, 81.0% gave $j$ three times, first now, then after $0.1S$, then after $1.25M$.
- Merely subtracting the old pattern gave $j$ twice in 27.9%. A half shift gave 25.5%. Trying to put the second answer at a random other old position while keeping $j$ now worked in only 24.3%. And when the gap was below $0.1M$, even the original edit gave $j$ twice in only 54.5%. I don't think we can freely put a pointer anywhere.

**What changed my mind.** I thought we might need the whole isolated pattern to move the second answer. Projecting just the edit in (2) onto the existing two-dimensional clock mode gave $j$ twice in **88.1%**. Using everything except the clock gave **1.3%**. Replacing just the clock with its value from the true swapped run gave **94.0%**. So keep the clock as a serious candidate. Compare the prior phase interventions in [§6 of the mechanistic report](../../mechanistic-report/report_v2.md).

But now append $(M+S)/2$ instead. The network picked the new position in 94.2% unchanged, 88.3% with (2), 79.6% with only the clock part of (2), and **59.2%** with the true swapped clock. Even an excellent way to move the second answer can disturb the comparison. There may be a way to split up the clock's effects further. The first thing I'd try is to distinguish turning a pattern from changing its length, then measure the changes in both endpoints. Also try the reverse operation, moving today's answer alone.

### Change the value and keep the two positions

I also raised an existing maximum from $M$ to $1.5M$, keeping all other inputs fixed. Predict the new state by adding $0.5M p_{a_M}$ to the old one. On a fresh sample of 57,278 normal prefixes under the same filters the root mean square length of the error was 9.6% of the root mean square length of the true change.

The striking part was what happened at the *other* end of the interval. With $0.9S$ as the next input the network should still name $j$. It did in 79.2% of genuine raised runs, 78.2% using the whole edit, **0.56%** adding only the level and clock parts of the edit, 62.7% adding the runner part as well. Using the whole edit except the runner part gave 1.48%. The projection here and above uses the dual vectors in [modes.py](../../mechanistic-report/hide/modes.py), leaving the original state intact. Some partial edits leave the nonnegative region. Clipping the level and clock edit gave 0.56% again.

So I'd look for **the part of the runner coordinate that permits a change in the maximum to leave the lower comparison alone**. Start with the measured lower comparison of the real raised network, including its mistakes. The effect could be a large shift in the score of the new input alone. Test that before attributing a clean meaning to the whole runner mode. Equally, a combination that frequently occurs in an edit need not be a single unit.

## 2. Split the input vertically, by how many positions reach each height

For every positive height, imagine marking all inputs above it. Above the maximum there are no marks. Between $S$ and $M$ there is just one. Between the third largest positive value (or zero if absent) and $S$ there are two, **an unordered pair**. Below that there can be many.

- The single-mark interval has a width and an age. If a new input enters the interval from below, the width shrinks from below. If it passes the top, the old interval is used up and a new one starts at age zero. No need to ask which age the old maximum has in order to do the arithmetic.
- The two-mark interval has a width and two ages. Exchanging the top two inputs does nothing to it. If a new input takes second place, some heights go from one to two marks and some from two to three. The third input is now a former participant. A memory of it need not be a bad estimate of second place. It might be a comparison that has already been started and has not finished.
- The true task needs no record of low heights with many marks, except insofar as they contribute to the heights above. The real network can retain information about them. Keep negative inputs separate too.

This suggests a different cut of the tape's $A,B$ table. Cap both largest values at $S$. The capped history is identical whichever of those two positions was the maximum. Look for an order-independent pattern representing the two high positions, an excess supported at one of them, and an interaction. Repeat the capping at the third value, and so on. The successive **differences** of actual states telescope exactly, down to the state on the negative inputs alone. They're a way to find where to look. The network has no access to all those reruns.

A more demanding test uses the network's responses to zero-one inputs. Let $H$ map a history to its state. On nonnegative histories the sum of the responses $H$ to the marked positions at each height, weighted by the height interval, would be exact if $H$ were linear within each ordering of the inputs. It isn't. The failure itself has a simple source.

Suppose we run two pieces of the input separately. At a neuron let $u,v$ be the two pre-activations. If they are of opposite sign, the discrepancy on joining the streams is

$$[u+v]_+-[u]_+-[v]_+=-\min(|u|,|v|).\tag{3}$$

Otherwise it is zero. To include past discrepancies, write $r$ for the joint state minus the sum of the separate states one step earlier. At the next step the exact discrepancy vector is

$$r'=[u+v+Wr]_+-[u]_+-[v]_+,\tag{4}$$

where now $u,v$ are vectors. This includes every neuron and can also combine signed histories. It gives a concrete meaning to the part missed by adding the excess pattern to the capped state. I'd test whether a small number of such opposing inputs create most of today's choice between the two marked positions. In particular look at the event and the two steps after it, at neurons 5 and 0. Compare [the previous runner-up experiment](../../mode-runner/previous_runner_up.md). An arbitrary error term that needs the full calculation (4) forever would leave the explanatory problem unsolved.

### A check against making another table

If exchanging the roles of two positions just moved one standard pattern, the state difference on exchanging $i,j$ would be a difference of two vectors. For fixed values and a common background, the three oriented differences for $i,j$, $j,k$, $k,i$ should then sum to zero. These are three **separate pairs of histories**, so this check does not hold by construction.

On otherwise zero histories with 2 and 1 in the two positions, I predicted each missing difference by taking the route via each third position and averaging. For ages 2 through 9, relative root mean square error was 0.136 on the clock, 0.496 on the tape and 1.026 on the runner coordinate. The runner contrast might be small in absolute terms. This says it is poorly predicted, not that it is important. For equally high inputs, predicting the tape as the sum of two independently fitted position patterns also failed. Leaving the pair out of the fit gave 0.70 relative error against variation about the mean. So simply giving each participant a copy of the same age code seems unlikely to dissolve the table.

## 3. Other cuts I'd like to try

1. **Two answers, then split the four endpoints of their score margins.** Today's answer must beat the maximum and the closest remaining challenger. After an overtaking, the old maximum must beat the old runner-up and the new maximum. Those are four different comparisons. The variation in the old maximum's lead $k(e,e_S)$ may come from reading *one* moving pattern at two places, as in Appendix A of the overview. Test this by predicting the entire change in scores from the age of the maximum alone, before choosing any rival. Then change the rival's age. If the waveform itself changes systematically there is a second participant in the write.
2. **Follow the last moment a fact was true.** For a new contender, fix the prefix that set its original comparison. Change the inputs that come after it. Does the delayed pulse store the excess above a threshold fixed when that contender arrived, or keep revising it against the new threshold? The distinction could turn the runner mixture into several unfinished comparisons, each at a different delay. In particular, compare two histories that differ in the old runner-up followed by *two consecutive records*. If the difference in the runner mode survives but cannot affect any subsequent threshold or answer over the remaining horizon, call it a trace of a completed calculation. If it can, find the first use.
3. **Find the time at which a fact changes hands.** Compare two real prefixes with the same top values and ages but different small inputs. Look at the change in *every* next pre-activation as a function of the next input. A difference visible in the state but invisible after every allowed next input has one step left to live. Repeat for two steps. Use the exact ReLU breakpoints for one step. That could distinguish a genuinely fleeting unit from cancellation at the particular next input used in a swap test. Cover all 16 directions by explicitly keeping what the immediate scores and future pre-activations fail to see.
4. **Count information from below.** In an ideal algorithm, the maximum excluding each position equals $M$ everywhere except for a notch of depth $M-S$ at the maximum. ARC's hand-built network uses this family (see [the local source notes](../../mechanistic-report/hide/notes/sources_arc.md)). Try treating the moving thresholds as different weighted readings of that one missing interval. The ideal notch has a fixed sign. A rotating approximation can overshoot the maximum. Predict *which* thresholds overshoot, when, and whether the errors correlate with reading a position far from the notch. This could explain the moving $\rho_n$ and the dip at neuron 4 with the same information, while retaining different readers.
5. **Use the runner table as a prediction target only at the end.** Carry the excess pattern with (1), the current contender's measurement and the unfinished comparisons separately. Use the original runner dual vector on their sum. The test is whether the old age-dependent mixture reappears, including its sign reversals, without having supplied the old mixture as a coefficient anywhere.

The main risk in my approach is that I have named facts available to the experimenter. For each proposed part we still need a way for this network to maintain it from the previous state and the input, and an account of the consumers of the part. A promising edit can point to a useful split without providing that account.

### Reproducibility

All trials are exploratory. [lyra_exchange.py](lyra_exchange.py) / [output](lyra_exchange.txt) gives the pair tests and the initial failure. [lyra_excess.py](lyra_excess.py) / [output](lyra_excess.txt) changes the value. [lyra_two_answers.py](lyra_two_answers.py) / [output](lyra_two_answers.txt) changes the position. The pilot for the last two used seeds 3013 and 3021 respectively. The saved runs use fresh draws. Prefix readouts use row $9-a$ for a position of age $a$. The uniform distribution is on $[-1,1]$. No independent review yet.
