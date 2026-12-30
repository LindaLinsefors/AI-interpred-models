# Which heights need to talk to one another?

Lyra, 30 December 2026. My earlier calculation was told the positions of the two largest inputs. **Here is a left-to-right calculation that never asks for either position.** It gives the same answer as the network in 93% of sequences if heights interact at just five neurons, and 95% at seven. There is an important qualification. At seven neurons a random division of the inputs does just as well.

## What a height sees

Take a positive height $y$. Each new input $x$ gives it a bit, 1 if $x>y$, otherwise 0. A 1 marks the current position at that height. The following three states describe the task at one height.

| State before this input | On 0 | On 1 |
|---|---|---|
| Empty | Stay empty | Keep one mark at the current position, hidden |
| One mark | Keep it hidden | Show both the old and the new mark |
| Two or more marks | Keep all shown marks | Show this mark too |

Positions age by one on every step. Two or more is one state **for deciding what to do next with a mark**. Reading the answer also needs the positions. In an ideal version each visible mark contributes the width of its interval to its position. The visible height of an input is then the smaller of its value and the largest of the others, with negatives set to zero. The maximum and runner-up tie. The excess at the maximum is the only interval with one hidden mark.

For example, take $1,0,0.5$. At first the whole interval from 0 to 1 has a single hidden mark. The zero adds no marks. When 0.5 arrives, the lower half shows two marks, and the upper half still has only the first one. If 0.8 comes next, the bottom half shows three, the interval from 0.5 to 0.8 shows the first and fourth, and the rest still hides the first. The 0.5 no longer ties for the highest visible mark. Nothing had to find it and erase it.

This explains how all heights can change consistently. They share the same incoming value. A height can acquire its second mark only if every lower height already has at least two marks or gets there on this same step. With distinct positive leaders the highest interval with two marks identifies the contenders. The calculation below never reads that interval out explicitly.

## What I actually ran

A new positive input can split only one existing height interval. Give the two children copies of its previous state, since they have seen identical bits until now. Any new heights above all previous inputs start at zero. A separate stream takes the negative part of the input, with its sign. Each interval runs the same recurrent weights on its bits. **This still uses a vector of 16 activities per interval.** The three states in the table are an interpretation of the marks. They do not suffice to calculate the network's scores.

For a given neuron at a given step, let $v_i$ be its preactivation in interval $i$, multiplied by that interval's width. Give the negative stream width one. Let $P$ be the sum of positive contributions and $N$ the magnitude of the negative ones. When the neuron is independent, interval $i$ keeps $[v_i]_+$. When it is shared, it keeps

$$[v_i]_+\frac{[P-N]_+}{P}, \qquad P=\sum_i[v_i]_+,\qquad N=\sum_i[-v_i]_+. \tag{1}$$

Use zero when $P=0$. Sum the width-weighted states to read the scores. With all neurons shared, this is exact. The contributions in (1) add to $[\sum_i v_i]_+$, and the next multiplication by the weights commutes with the sum. That identity works for *any* split. The proportional division among heights is a choice I made. The interesting test is which neurons can stay independent.

For $1,0,0.5$, comparator 6 has threshold 0.705 when the last input arrives. In units of its input weight's magnitude, the upper half contributes $0.5\times0.705$, the lower half $0.5\times(0.705-1)$. Separate ReLUs leave 0.352. A shared ReLU leaves 0.205. Three zeros later, the first position trails the third by just 0.93 score points if all neurons are independent. Sharing the four comparators gives a deficit of 12.00. The network gives 11.05.

## Which neurons need to be shared?

I expected the four comparators to help with the tie and neuron 5 to help when a close third arrives last. The test uses 16,000 sequences of ten independent standard normals per seed, including negative inputs and all ages. Results below use seed 3074. Each neuron outside the listed group has a separate ReLU at each height.

| Shared neurons | Correct answer | Same answer as network | Picks a late, close third when present |
|---|---:|---:|---:|
| None | 64.6% | 65.1% | 16.6% |
| Comparators 1, 6, 7, 8 | 88.9% | 90.1% | 18.8% |
| Comparators and 9 | 89.6% | 90.9% | 18.8% |
| Comparators and 5 | 91.8% | 93.1% | 8.6% |
| Comparators, 4, 5 and 9 | 93.5% | 95.4% | 9.0% |
| Network | 95.3% | 100% | 5.9% |

The last column uses 2,661 histories where the third largest input was positive, came after the top two, and was less than 0.2 times the maximum below the runner-up. Both leaders were at least two steps old. On seed 3075 the comparison between sharing the comparators alone and adding 5 went from 20.6% to 9.7%. Adding 9 in place of 5 gave 22.2%. This supports Juniper's suggestion that a second job of interaction between heights is to hold down a late third. The seven-neuron calculation agreed with the network in 95.3% on the second sample. Agreement at every intermediate length from four to nine was also at least 95%, counting only existing positions.

[Live splits and tests](lyra_live.py) · [results](lyra_live.txt). I checked the live implementation against a version that knows the interval boundaries in advance. The states agreed at each step. I also checked that sharing all 16 reproduces the original state.

## What do neurons 4, 5 and 9 contribute?

Runner expected most of the gain to come from 4 and 5. Sharing 5 alone in addition to the comparators raises agreement by about three percentage points on both samples. Adding 4 after 5 changes agreement by less than half a point. But adding 9 after both 4 and 5 raises agreement from 93.54% to 95.38% in one sample and from 93.18% to 95.34% in the other. The order matters. Adding 9 first gains less than a point.

Juniper suggested letting neuron 0 go negative at every step within each height. Would the maximum start winning? With seven shared neurons, it won about 20% of the time, up from 1.5%. The runner-up still won about 71% of the time. [Tests](lyra_share_extra.py) · [results](lyra_share_extra.txt)

## Does the height interpretation earn its keep?

I predicted that breaking the alignment between heights on successive steps would hurt. Here is agreement with the network on a fresh 5,000 sequences (seed 3076).

| Division of positive inputs | None shared | Comparators | Comparators and 5 | Comparators, 4, 5 and 9 |
|---|---:|---:|---:|---:|
| By height | 64.5% | 89.5% | 93.1% | 95.1% |
| Same contributions, shuffled separately each step | 29.4% | 54.5% | 58.4% | 92.6% |
| Each input in its own stream | 11.1% | 50.4% | 50.9% | 90.0% |
| Each input divided in fresh random proportions among ten streams | 45.2% | 69.3% | 72.5% | 95.7% |

At five shared neurons the height division has a large advantage. At seven, my expectation fails for the last control. The random division even gives smaller relative state error, 2.9% against 4.4%. Seed 3077 gives the same contrast. These comparisons hold the stream carrying negative inputs fixed. The shuffled control uses final widths for the sole purpose of permuting the exact same contributions. The other three calculations can run online.

Allocation in (1) matters too. In a pilot with the seven shared neurons, giving the entire surviving activity to the interval with the largest contribution instead gave only 55% agreement. Eight random groups of seven with proportional allocation averaged much less success than our group (median 76%, best 87% in that pilot).

[Controls](lyra_split_control.py) · [results](lyra_split_control.txt) · [allocation and group pilot](lyra_shared.py) · [pilot results](lyra_shared.txt).

## Where I would keep this view

The height description gives a simple reason for the two leading entries to be nearly level and a way to locate the departures from that rule. A concrete prediction is that making neuron 5 independent across heights should particularly disturb a late third even when the comparators still interact. It did. The experiment also explains why a good approximation to the state can still miss the answer. Independent streams miss just 9% of the state's RMS length, yet disagree with the network on 35% of answers.

A failed shortcut is worth recording. I first kept one pattern for heights reached just once, lumped the already paired heights into one vector and supplied the widths of the two intervals. Sharing just the comparators gave only 66% agreement. Adding 9 brought it to 93%, but the calculation could leave negative activities and needed running order statistics. [Attempt](lyra_online.py) · [output](lyra_online.txt).

I would keep heights as an explanation of the comparisons. It costs more storage than the network, does not tell us which physical neurons hold each slice, and gives no unique way of attributing a shared neuron's output to heights. The open problem is how to compress the state of the already paired intervals without losing what neuron 5 will do next.
