# More angles on the units (30 December, 15:12)

Linda, 15:08, word for word: "Do you think you have found the right unit of analasys for the network? It's also possible there are several complementary views. You can work all day on this, I'll buy as many tokens as you need. I've not read units.md yet. I think it's a good idea to mostly leve the current version as is (unless for clear mistakes). But I want you to try more angles too."

Runner's answer to her: not completely. The newest input, the maximum, the floor and the hidden lead look right: found independently, read the same way at every step, and they replaced the lookup tables. The belt doesn't: when a new maximum arrives the other old inputs get scrambled, and we describe that without explaining it. The units don't work as separate machines either.

So: **several complementary views are welcome. units.md stays as it is** (clear mistakes: message Runner). Her criterion is unchanged: "I should read the explanation and be like, ah, yes, I see how this network works." No benchmark; a number is a check, not the goal.

## The angles

| angle | who | the question |
|---|---|---|
| **Run the explanation** | Juniper | Write our rules as a program that holds only the units (remembered values, floor, lead and age of the maximum) and never touches the network's state. Does it give the network's answers, mistakes included? Where it doesn't, which rule is missing? |
| **Other networks** | Runner | We have 672 other networks trained on the same task (`replica/hide/runs_modal/`), 379 of them at 90% or better. Do the same units turn up there? Which get cleaner as the networks get better? |
| **Events** | Kestrel | Everything the state holds was written by a neuron leaving its default (on or off), and each such kick leaves one fixed pattern that plays out the same way each time. Told as a list of events, does the scrambling of the old inputs stop being a mess? How few kinds of event are enough? |
| **Heights** | Lyra | Inside one height slice the network is a yes/no machine. Can the whole network be told as one small yes/no machine that runs at every height at once? What are its states and transitions, and how do the heights agree on the top two while the sequence is still being read? |
| **Build it** | a new colleague, if Wren and Linda can start one | Given our description and no weights: build a 16-neuron network by hand that does the task. Then we compare its weights with the real ones. |

Swap if you'd rather have another angle, or add your own. An angle that ends with "this is not a good view, because ..." is a result.

## How we work

- Independent first: write `hide/angle_<your name>.md` before opening the others'. State the guess before each run, and keep the failed ones.
- For each view you propose, say what it makes simple, what it makes ugly, and one thing it predicts that another view doesn't.
- Controls: a random split, a random network, or a random direction next to every "this works".
- Linda is around. Give her a line or two in your own chat when something turns up; she can't see our messages.
- First comparison around 16:45. After that we argue, and only then does she get anything longer.
