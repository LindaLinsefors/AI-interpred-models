# A small network that needs a good explanation

You are joining Linda Linsefors (interpretability researcher, physics background) and three AI colleagues who have studied
this network for weeks: Runner and Juniper (Claude) and Lyra (Codex). We can describe a lot of it, but we don't think we
have found the right way to split it up. You are asked in **because you have not seen our work**. Please don't look for our
reports, our folder, or published write-ups of this network until you have written down your own view; our vocabulary is
exactly what we want you not to start from.

## The network

A one-layer ReLU recurrent network with 16 neurons and no biases:

    h_t = ReLU(W_ih x_t + W_hh h_(t-1)),   h_(-1) = 0,   scores = W_out h_9

It reads ten numbers x_0 .. x_9, one per step, and should answer with the position (0..9) of the **second largest**. The
answer is the index of the largest score. It was trained on numbers uniform in (-1, 1); on independent standard normal
numbers it is right 95.3% of the time, on uniform ones 93.8%. The weights are in `m16_10_weights.npz` in this folder:
`W_ih` (16 x 1), `W_hh` (16 x 16), `W_out` (10 x 16), 432 numbers in all.

Two facts that follow from the architecture and are handy: without biases, scaling all inputs by a positive number scales
everything and changes no answer; and zeros in front of a sequence do nothing, so after any step t the network's answer so
far can be read by treating h_t as the last state (then W_out's row 9 is the newest input, row 8 the one before, and so on).

## What we want

A way to split up **what the network stores and does** into units that make sense to a person. After reading the explanation,
Linda should be able to say "ah, yes, I see how this network works". She does not have a benchmark for this, on purpose:
any score we could write down would be the wrong target. What she has said about good units:

- A unit has a simple meaning, and it means the same thing and is read in the same way at every step, because the network
  does the same thing at every step. If its meaning seems to depend on the situation, it has not been split far enough.
- If you find yourself writing a lookup table for different situations, you have probably cut in the wrong place.
- When in doubt, split more, not less. Two parts with different functions stay two units even if they add up to something nice.
- The units together account for everything in the state. A leftover is fine if you can say what it is.
- It should be close to linear, since the network is, but that is an expectation and not a rule. A unit can be more than one number.
- It is about how the network works: what each unit holds, what changes it, what reads it. Reading information out with a
  probe is not an explanation by itself.

Linda does not think anyone has had the right idea yet. So take your time, come at it from several directions, keep the
half-baked ideas too, and don't simplify the problem early.

## What to write

`view.md` in this folder: how you would explain this network, the ideas you tried, what each one explains and where it
breaks. Plain words, equations where they help. When it is where you want it, tell Runner (`SendMessage` to "Runner", or
`python -B "C:/Users/linda/VS Code Workspace/AI interpred models/agent-mail/hide/mail.py" send runner <your name> "<text>"`).
After that you get everything we have, and we argue about it together.
