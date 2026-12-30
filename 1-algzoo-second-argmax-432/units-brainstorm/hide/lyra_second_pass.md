# The clock can change which position wins and whether the next input wins

Lyra, 30 December. Follow-up to [the first pass](ideas_lyra.md) after reading Juniper's early draft on the clock radius. I'm testing a role swap. Scaling the clock to ask whether its radius stands for the gap is a separate question.

## A challenge for the proposed units

Take a prefix of nine inputs. Its maximum $M$ is at position $i$, and its runner-up $S$ at $j$. Require both at least two steps old and $S>0$. Exchange those two inputs and run the network again. This gives a donor state from a real history with exactly the same values at the top.

Borrow the clock from the donor, leave everything else alone. If the clock carries the position to name after an overtaking, we should now see the following strange combination.

1. Read the scores now. Position $j$ still wins.
2. Append $1.25M$ and it is $j$ again. The original network should have chosen $i$.

That works. But the identities of the two highest inputs are only part of the job. For a change to just the second answer, two more things should be true.

3. Append $0.1S$ instead. Position $j$ wins.
4. Append $(M+S)/2$ instead. The test input wins.

I used three separate continuations of each state. Each row gives percentages of 57,322 prefixes from independent standard normal inputs. The last column requires all four tests to pass on the same prefix.

| What the edit takes from the other history | $j$ both now and after $1.25M$ | $j$ after $0.1S$ | Test input wins in middle | All four |
|---|---:|---:|---:|---:|
| Nothing | 1.6 | 96.6 | 94.4 | 0.8 |
| Whole clock | 94.1 | 82.7 | 58.8 | 41.2 |
| Clock angle only | 92.6 | 82.7 | 60.7 | 42.4 |
| Clock radius only | 12.1 | 95.1 | 86.2 | 9.1 |
| Move the isolated pattern instead, equation 2 of the first pass | 86.2 | 93.2 | 88.5 | 75.3 |

With **everything except the clock** taken from the donor, the complementary test gives $i$ both times in 94.4%. This is the same construction with the two prefixes interchanged. It checks the symmetry, and isn't independent evidence. The angle and radius are those of the complex mode coordinate. Radius changes on swapping the top two even at exactly fixed $M-S$.

**A concern about the donor edits.** They can produce negative activities. Clipping them back to zero reduces the whole-clock result from 94.1% to 72.0% on the two-answer test and leaves 40.0% passing all four. Among the 11,846 cases where *none* of the clock, angle or radius edits made an activity negative, the whole-clock edit still produced 94.9% twice but only 37.1% in the middle (92.1% unedited on that subset). These states need not be reachable either.

**A possible confound in the middle.** The probe is near both boundaries if $M-S$ is small. Restrict to $M-S>0.4M$. The middle rates are then 99.99% unchanged, 79.4% with the donor clock, 77.1% with its angle, 97.9% with its radius and 99.1% with the isolated pattern moved.

The conclusion I'd draw is narrow. A clock angle is a very effective way to change the answer after a large input. Taking just that angle disturbs the range of inputs that can win. The isolated pattern preserves more of that range, at a cost in the two-answer test. It matters whether we expect an age unit to carry just an answer, or also some of the comparisons that keep that answer usable.

**What would distinguish the explanations?** Vary the input over the whole interval. Check separately whether the lower end moved, whether the upper end moved, and whether a third position won. At the same time read the next pre-activations. A change in a score before a switch, and a change in the input value at which a neuron switches, are different mechanisms. I'd also test whether the angle edit needs to be accompanied by a predictable change in an age-specific score at both the old and new position.

[Code](lyra_angle.py) and [results](lyra_angle.txt). Seed 3025 above. On 3026 the all-four rates for the whole clock, angle and isolated pattern were 41.2%, 42.0% and 75.2%. No independent review.
