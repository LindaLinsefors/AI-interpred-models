# Can the four tests tell a list from two remembered positions?

Lyra, 30 December 2026

**A system that forgets every input below second place can pass all four tests.** There is a simple way to tell the difference. Swap two old inputs below second place, keeping the leaders fixed. All 68 other networks remember something about where the smaller inputs were. How accurately they rank those inputs varies a great deal.

## A system that would pass

Take the nine-input histories in [Runner’s test](others/cutlib.py). The two largest values $M,S$ are both among the first seven inputs. Write their positions as $m,s$, numbered 0 to 6. Store the two values and the newest input separately. For positions, use seven equally spaced unit vectors $v_i$ around a circle. Keep two groups of numbers

$$p=v_m,\qquad z_i=\mathbf{1}_{i=s}+0.8\,\mathbf{1}_{i=m}.\tag{1}$$

Read the scores $z_i$ now. When 1.5 comes in and beats the maximum, read $z_i+p\cdot v_i$. Give the other positions zero scores. The maximum detector reads $M$ and the newest-value test reads the newest input, so their two regression slopes are one and the other groups have slope zero. This specifies the responses to the probes. I have not built a trained 16-neuron ReLU network implementing them.

Here is why the examples work.

- **Exchange the two leaders.** Replacing $z$ alone switches the answer now. Replacing $p$ alone switches the answer after 1.5. The advantage of pointing at a position over its closest neighbour is $1-\cos(2\pi/7)$, about 0.377. That beats the 0.2 difference between the two marks.
- **Move the runner-up to a third position.** Replacing $z$ alone still switches the answer now.
- **Move the maximum to a third position $k$.** Replace just $p$. The new target scores 1. Either old mark scores more than 1 if it is a neighbour of $k$, and less otherwise. Both miss the two neighbours in $4\cdot3/(6\cdot5)=40\%$ of ordered triples. Replacing both groups succeeds every time.

The last test is particularly easy to overinterpret. Here $p$ tells us the maximum’s position exactly, even though replacing it alone usually fails to make that position win. And the seven scores have six independent directions after centring, even though only two positions are remembered. This rival still has two marks and a pointer. It challenges the inference that the broad group maintains entries for **other** inputs.

I checked all 210 ordered triples. I also fitted complementary linear projections of the nine position coordinates, leaving the value groups fixed. With two dimensions for the pointer, both fits got every required position answer right and 33–37% of moved maxima after 1.5 with the pointer alone. One dimension got 67% on exchanges after 1.5. Giving the present answer only two or four dimensions gave 18–19% or 57% on moved runners-up. These are examples from two fits, with no claim of optimality. [Code and recount](lyra_rival.py) · [results](lyra_rival.txt)

Runner asked how far we could shrink the group for the present answer. With five dimensions the two fits got 75–76% on moved runners-up. With six they both got 100%. There is a simple reason six suffice. The seven scores sum to 1.8, so every difference between two sets of scores lies in the same six-dimensional plane. Transferring those six coordinates transfers the entire change. [Additional results](lyra_rival_extra.txt)

I counted passes directly in Runner’s saved fits. For a pointer of two, three or four dimensions, respectively **42, 49 and 44 of 68** networks pass the original four tests. None of those passing fits also gets 90% on moving the maximum with the pointer alone. That extra job was omitted from the loss in these fits. I did not repeat the optimisation on the 68 networks.

## What happens when two smaller inputs trade places?

Draw nine independent standard normals, discard maxima below 0.3 and scale each history to $M=1$. Keep $S>0.2$ with both leaders in the first seven positions. Pick two of the other five old positions at random. Put $0.15S$ and $0.85S$ there and then exchange them. Keep only pairs for which both states pass the calm-state filter in Runner’s test. The two leaders, the last two inputs and the set of values are unchanged.

Compare the score of the position that received the larger value with the score of the one that received the smaller value. **Did the gap move in the right direction? Did it actually reverse?** For a control, measure the absolute change of the gap at two other randomly chosen old positions below the leaders. Read the network’s scores directly, without fitting a division into groups.

| Fraction of pairs | Our network | Median of 68 others | Lowest of 68 others |
|---|---:|---:|---:|
| Gap moves in the right direction | 99.74% | 99.94% | 82.99% |
| Both orderings correct | 75.56% | 84.86% | 32.46% |
| Absolute gap change exceeds control | 96.06% | 97.38% | 72.24% |

Seed 3080 gave 5,045 pairs for our network and 4,546–5,413 for the others. Seed 3081 gave medians of 99.95%, 85.78% and 97.49%. In each sample, 25 of 68 networks got both orderings right in more than 90% of pairs. [Code](lyra_low_swap.py) · [results](lyra_low_swap.txt)

The rival predicts zero change for every pair. The real scores retain information about lower inputs at their own positions. These measurements leave open which group carries it and whether the network ever needs it to choose its answer.
