# Ideas on the right units (Runner, 2026-12-30, written before reading Juniper's or Lyra's)

Everything here is one afternoon's work, my scripts only, mostly one seed, checked by nobody. Ages count back from the step
at which something is read. $M$, $S$ = maximum and runner-up so far, $e$ = age of the maximum when a new input arrives.

## 1. The main idea

**We described the network by its normal modes. The information sits in packets, one per past input.** A mode is spread over
all ages, so any mode that takes part in a "one cell per past input" memory looks like a mixture of everything in it.

Three statements carry it:

1. **Marks.** An input that beats the bar gets a mark on its own score, and the mark travels with it. Neuron 5 writes it.
   One unit of neuron 5 puts +3.4, 3.4, 3.7, 3.8, 3.9, 4.2, 4.0, 3.6, 3.7 on the entry of the input that caused it, at ages
   1 to 9 (all doors open); every other entry stays within −2.4 to +1.4. (`runner_slots1.txt`)
2. **What a new maximum leaves behind is one fixed pattern times its lead,** written by neuron 4. The age-dependent tables we
   have for the thresholds are the time course of that one pattern as each comparator sees it go by.
3. **The score of an input is its value plus the largest of the *other* inputs.** Call the latter $T_a$. For the maximum:
   $M + S$. For the runner-up: $S + M$. For everyone else: $x_a + M$, which is less. The top two tie, and a small correction
   settles it for the runner-up. The same thing said differently, because $\max(x_a, T_a) = M$ always:
   $$x_a + T_a = \min(x_a, T_a) + M .$$
   Each input counts for its value, *capped at the largest of the others*.

## 2. Counting

The 13 non-pulse dimensions split as 8 + 3 + 2.

- **8 = one cell per input of age 2 to 9.** These are the modes runner, short clock, h2, h3 and alternating. Age 0 is read
  from the echo and age 1 from neuron 5, so a ten-input sequence needs exactly eight cells.
- **3 = level + clock:** the maximum, its lead and its age.
- **2 = echo + transient:** the newest input, and what keeps cells 1 and 2 apart from cells 9 and 10 (the eight cells
  nearly close into a ring of 8.4).

It also explains the spectrum: two rates near 1 (level 1.01, runner 0.97) and two pairs at 43° (clock 0.95, short clock 0.74),
but only one pair at 83°, one at 125° and one mode at 180°. There are two rings that turn together: a blurred one with only
the constant and the first harmonic (level + clock), and a sharp one with all harmonics (the eight cells).

**So the runner mode is not a thing. It is the total of the marks:**
$$\zeta_{\text{runner}} = \sum_{a=2}^{9} c_a\, m_a , \qquad c_a = 1.72,\ 1.68,\ 1.63,\ 1.59,\ 1.55,\ 1.51,\ 1.47,\ 1.43,$$
exactly, with $m_a$ the content of cell $a$ in units of neuron 5's mark (`runner_slots3.txt`, `runner_control.txt`). Old marks
are never erased, only outbid, so the previous runner-up is still in the sum.

Control: any starting pattern shifts in its own basis, so "it shifts" proves nothing. What could have failed is that one score
entry follows the pattern. Share of the score pattern on that one entry: neuron 5 0.60, neuron 4 0.61; random patterns median
0.21, 99th percentile 0.51, largest of 20,000 0.67–0.71.

## 3. What happens to the lookup tables

All from the weights, no fitted number (`runner_tables.txt`):

| table | from neuron 4's one pattern |
|---|---|
| threshold positions $\rho_n(e)$, 28 numbers, $e = 1..7$ | rms difference 0.03–0.06. My earlier law failed at $e = 1, 2$; this does not |
| Juniper's $k(e, e_S)$, 30 numbers from 15 to 174 | correlation 0.98, rms difference 19 (table's sd 49), and low in all 30 cells. (Corrected after Lyra's check: a line through zero has slope 1.21, not 1.13. Most of the gap is the comparators' real activity at zero input; `lyra_table_check.md`) |
| rise of the runner coordinate at an overtaking, $c(e)$ | +4.4 +4.3 +4.8 +3.3 +0.5 −1.9 −2.9 against measured +4.4 +4.3 +5.0 +3.5 +0.5 −2.3 −3.6 |

In natural states $\theta_n = S + \rho_n(e)(M - S)$ with that $\rho_n$ has rms error 0.04–0.07 $M$ (`runner_slots8.txt`). It gets
worse the later the runner-up arrived (up to 0.2 $M$ for neuron 6).

**Why the mixture of current and previous runner-up depends on $e$.** Each comparator is a window on a few ages: it holds "the
largest input, not counting the ones I watch". Its ReLU is a maximum: $\mathrm{ReLU}(\theta - x) + x = \max(\theta, x)$, and the
extra $x$ is the echo, which is forgotten. Neuron 6 watches age 1, neuron 1 ages 2–3, neuron 8 ages 1–5, neuron 7 (weakly) 5–8.
So ages 1–4 are covered well and 5–8 badly. A new runner-up at $x = M/2$ shortens the hand by 27–39% when the maximum is 1–4
old, and by nothing at all when it is 5–8 old, because no comparator switches (`runner_hand.txt`; the rule says 50%). The
previous runner-up survives in the runner mode at $e \ge 5$ because the comparators did not notice the new one.

**They write where they watch.** The pattern a comparator adds to the scores when it switches off has the same shape over ages
as its window: correlation 0.98, 0.89, 0.96, 0.96 for neurons 1, 6, 7, 8 (seven ages each; with the thresholds derived from the weights instead of the measured ones 0.97, 0.85, 0.96, 0.94, Lyra).

## 4. Candidate units

| unit | holds | changed by | read by |
|---|---|---|---|
| echo | the newest input | every step | newest entry's score; neurons 5 and 9 |
| neuron 4 | how far the newest input beats the maximum | every step | its own score (−51 per unit against the echo's +62: the cap); starts the level, the hand and the hidden mark |
| neuron 5 | the previous input's mark, not on the tape yet | every step | its score; writes a cell |
| neuron 9 | "the previous input was a new maximum", about 1.5 × its value | every step | keeps that input from being named |
| level | the maximum one step ago | neuron 4 | thresholds, newest entry's score |
| the hand (clock, two numbers) | lead of the maximum, and its age | set by neuron 4, shortened by a new runner-up, wiped by a new maximum | thresholds |
| eight cells | the mark of each input 2 to 9 old | neuron 5, comparators switching off | scores; their total by neurons 5 and 9, the thresholds and the newest entry |
| transient | wrap-around correction (guess) | | scores |

- **The hand is a hidden mark.** It is written twice, in the wave neurons and in the comparators, and the two copies cancel in
  the scores. When a new maximum switches all comparators off, one copy disappears and the other shows: the old maximum becomes
  the answer. One unit of neuron 4's pulse is worth −3 to −14 on its input's entry (ages 2–7) while that input is the maximum,
  and +22 to +49 once it has been overtaken (medians, wide spread; `runner_slots13.txt`).
- **Neuron 0 is a door.** Neuron 5's mark enters the tape mostly through neuron 0. When the marked input was a new maximum,
  neuron 0 is off at just that step, and the mark is worth 0.2–1.1 per unit instead of 3.3–3.6
  (medians, ages 2–6; for inputs that came second it drops to 2.1 and 1.2 at ages 7 and 8, not looked at why; `runner_slots12.txt`).
- **Neuron 9:** without its pulse the network names the new maximum itself, in 91–100% of cases if the old maximum was 1–3 old,
  63% at 4, 2% or less from 5 on (one step after the pulse; `runner_n9.txt`).

## 5. What does not fit, or failed

- **The two memories are not separate.** The thresholds also read the total of the marks (0.16–0.25 $M$). I expected none.
- **Swap test, my guess failed.** Marks of state A with level and hand of state B: read at once, A's runner-up in 91–94%, as
  predicted. After a new maximum I guessed B's maximum in 70–90%; it was 42–45%. It rises with B's lead (98% when both
  runners-up are below 0.2 $M$), but gradually, not as the step the rule predicts, and it is worst at age 5 (40%).
- **"Value + largest of the others" holds on average, not state by state.** Derivatives of score differences: runner-up minus
  third +60 to +64 per unit $S$ and −66 per unit of the third; runner-up minus newest +63 and −62; the maximum's entry follows
  $S$ (+38), not itself (−13). But the sd over states is 40–77 (`runner_slots9.txt`).
- The comparators' copy of $T_a$ is a wave, not a dent at one age. Four windows cannot be sharp.
- What breaks the tie between maximum and runner-up is several things (neurons 9, 0, 4), not one unit.
- Neurons 10, 11, 15 as later doors: not looked at.
- **Is it the tables that vanished, or did I rename them "windows"?** I think it is real progress, since 60-odd numbers became
  one pattern from the weights with the same shape used for reading and writing. But please attack this.

## 6. What is old

ARC's post already calls neurons 1, 6 and 7 leave-one-out maxima, and their hand-built 22-neuron network scores
$x_i + 2T_i$ from a shift register. Zihao Chen's note has two score vectors. The colleague's `exact_rewrite.py` has a register of
eight score contrasts that shifts, with the runner kept apart. Our own notes of 11-19 say the modes are the Fourier modes of a
shift register, runner included, and call the clock a pending deposit. New, as far as I know: the runner mode as the total of the
cells, the tables from one pattern, windows that write where they watch, the blind ages, the identity in section 1.

## 7. Half-baked

- **An ideal network with one window per age.** Build it, then merge windows until four are left. If the lookup tables appear
  as windows are merged, that is the explanation: the mess is what a sharp algorithm looks like through four windows.
- **Sources and propagators instead of normal modes.** Every state is a sum of packets started by neurons 4, 5 and 9. Between
  events they travel freely; at an event the switched-off neurons absorb part of them. Then the units are events.
- **Why use the total of the marks as the bar?** The network would like the height of the *highest* mark, but a linear reader
  can only take a sum. If so, the runner mode's mixture is the price of that. A guess; no test yet.
- **Why must $c(e)$ change sign?** The comparators' weights in the total must add up to 0 for the new input's size to be
  forgotten. So the total cannot rise for every $e$ unless the windows have unequal area. It is right for young maxima.
- **Max-plus algebra.** $T_{a+1} \leftarrow \max(T_a, x)$ and $T_0 \leftarrow M$ is linear in max-plus. The network may be a
  max-plus linear system seen through a rotation.

## 8. What I'd like you to break

1. The table claim (section 3): recompute the three rows from the weights without my scripts.
2. The windows: is "read shape = write shape" forced by training, or by how I centred them?
3. Section 1, point 3, state by state: is there a better law for the maximum's own entry?
