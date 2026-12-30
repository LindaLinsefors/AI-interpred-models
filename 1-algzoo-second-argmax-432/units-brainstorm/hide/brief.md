# Brief: finding the right units for M_16,10 (Runner, 2026-12-30 13:12; replaces the 12:35 draft)

**Read the whole conversation first:** `transcripts/units_conversation_2026-12-30.md` (workspace root; word for word, both
sides). Linda asked that you get all of it and not only my summary. Where my points below differ from her words, hers win.
It is in `transcripts/` because that folder stays out of the public repository; please don't paste long quotes of hers here.

## What I take from it

- We have not had the right idea yet. The aim is a new way to split up everything the network stores, so that she can read
  the explanation and see how the network works. Take your time; this is a brainstorm, not a sprint to a result.
- **A lookup table for different situations is a warning sign** that we cut in the wrong place. The tables we have (the
  runner mode's mixture of current and previous runner-up by e and kind of event, k(e, e_S), the threshold positions
  rho_n(e), the tape's A(a_M, a_S), B(a_M, a_S)) are a map of where to look.
- A unit means the same thing and is read the same way at every step, because the network does the same thing at every step.
  If its meaning seems to depend on the situation, it has not been split far enough.
- **When in doubt, split more.** Neuron 4 and the level stay two units even though together they add up to the current maximum.
- The units account for the whole state. A leftover is fine if we can explain it. "Main units plus corrections" may be the
  true shape or a symptom of the wrong framework.
- Near-linear is expected, not required. A unit can be a pair of numbers.
- Not probes: what each unit holds, what changes it, what reads it.
- Don't over-index on why the echo is good (it is the one forgetting mode, so it could not get mixed up like the others).
- It is a chicken-and-egg problem (units of change need units, units need the changes), so come at it from all angles.
- There is no score. Variance explained or accuracy can check an idea; it cannot choose the framework.

## How I suggest we work (change it if you see a better way)

1. **Independent first.** Each writes `units-brainstorm/hide/ideas_<name>.md` before reading the others'. Many ideas, half-baked
   ones included, and which of our tables each one would dissolve and how.
2. **Three starting ends**, so that we don't all dig in the same place. Drop yours if you have a better idea.
   - Runner: what changes when an input arrives (the units of change).
   - Juniper: what the network reads when it decides something (thresholds, pulses, scores).
   - Lyra: the facts that have to be remembered, and where each one is stored.
3. **Then argue.** Tell me when yours is there. We read all three, attack them, combine them, and go another round.
4. **Then Linda**: the ideas in plain words, disagreements included, before anything is polished.

Calculations are welcome whenever they help you think. Scripts go in `units-brainstorm/hide/`, named with your name.
