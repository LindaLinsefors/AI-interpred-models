# Units for $M_{16,10}$: Juniper's first thoughts (draft, paused)

Status, 2026-12-30 12:41: written from the first brief (`brief.md` as of 12:35), before reading `ideas_runner.md` or
`ideas_lyra.md`. Runner asked at 12:40 to pause because the brief will change, so this file only saves what I had
thought by then. **No calculation was run.** Every number below is quoted from memory of our reports or of the
project `CLAUDE.md` and has not been reopened in its source; treat them as pointers. The checks are proposals.

Notation: $h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1})$, scores $U h_t$. $M$, $S$ = largest and second largest input so
far, $a_M$, $a_S$ = how many steps ago each arrived. "Mode" = eigenvector of the resting map (the weights among the 13
non-pulse neurons with every one of them on).

## 0. What I think is wrong with the modes as units

1. **A mode is defined by how content is carried, not by how it is read.** The modes diagonalise the map with all
   non-pulse neurons on, which holds in about 10% of states. What the network *reads* at each step is fixed and small:
   the 16 rows of $W$ (one per neuron's ReLU) and the 10 rows of $U$. A mode is a good unit only when one reader with a
   simple job reads it (echo: the comparators' view of $x_t$; level: mostly neuron 4's threshold). The runner mode has
   several readers that want different things from it (neuron 5's threshold, the newest input's score, the comparator
   thresholds), so no single meaning fits.
2. **Two pairs of modes are nearly degenerate, so the split inside each pair is arbitrary over ten steps.** Level
   (1.0098) and runner (0.9736) differ by a factor 1.39 over nine steps. Clock ($0.951$ at $42.75°$) and short clock
   ($0.735$ at $42.98°$) turn at the same rate. Inside the level-runner plane, and inside the four-dimensional
   $42.8°$ space, the eigenvectors separate content by *decay rate*. A meaning would separate it by *source* (maximum
   or runner-up) or by *reader*. The runner coordinate $\approx 2.1\,M + 6.9\,S_{\text{mix}}$ (in units of $w_4$) looks
   like such a mis-cut of the slow plane.
3. **The tape's modes are Fourier components, and a Fourier component of a position has no meaning alone.** Count the
   dimensions: level, clock, second harmonic, third harmonic, alternating = $1+2+2+2+1 = 8$, at angles $0$,
   $\approx 42°$, $\approx 83°$, $\approx 125°$, $180°$. That is the Fourier basis of a ring of about 8 slots, and the
   inputs of age 2 to 9 are 8 slots. The other five dimensions (echo 0.001, transient 0.23, short clock 0.735, runner)
   decay fast or are the runner: an entry chain for young inputs (we measured: a new input's score is in the echo at
   age 0, in neuron 5 at age 1, on the tape from age 2) plus one slow number.

## 1. Idea A: coordinates by reader (thresholds and offsets)

Write the state as what the next step will do with it: $p_t = W h_t$, so that $h_{t+1} = \mathrm{ReLU}(p_t + w\,x_{t+1})$
exactly. Each of the 16 numbers has one fixed meaning at every step:

- for a neuron with a large input weight (4, and comparators 1, 6, 7, 8), $\theta_n = -p_t[n]/w_n$ is the input value
  at which it switches;
- for the others, $p_t[n]$ is what the neuron will be next step if the input is 0 (carried content).

For: it is exact, it is the same reading at every step by construction, it accounts for the whole state (as far as the
state is ever used again), and it lines up with use, which is Linda's stated requirement. We already know the six
input-facing ones are close to simple things: $\theta_4 \approx M$ with a sag; $\theta_n \approx \rho_n\,M + (1-\rho_n)\,S$
with $\rho_n$ a function of $a_M$.
Against: ten of the sixteen are just "next value of neuron $n$", which is not an explanation; and $\theta_4$ tracks
$M$ *worse* than the level mode does (sag up to 0.33 against 0.03), so "by reader" does not automatically give cleaner
meanings.
Cheap failure test: tabulate, for every reader row, its coefficient on each mode's pattern, scaled by the typical size
of that mode's part of the state. If every reader reads level and runner in one fixed ratio, the slow plane has one
functional cut and idea B below is right; if the ratios differ by reader, the runner mode is several units' worth of
readers sharing one carrier, and the unit should be defined per reader.

## 2. Idea B: re-cut the nearly degenerate planes by meaning

Keep the invariant subspaces, change the basis inside them.

- Slow plane (level, runner): one unit of two numbers. Candidate cut: "ceiling" $C \approx M_{t-1}^+$ (what neuron 4
  compares the input with) and "bar" $B$ (what a new input must exceed to matter: neuron 5's threshold and the newest
  input's score offset), $B \propto \zeta_{\text{runner}} - c\,\zeta_{\text{level}}$ with $c \approx 2.2$ from the
  laws. The dynamics in that basis is triangular with a small off-diagonal term, so nothing is lost.
- $42.8°$ space (clock, short clock): candidate cut "vector of the maximum" and "vector of the runner-up" (the short
  clock's phase follows $a_S$ loosely, the clock's follows $a_M$ tightly), or "settled part" and "the first three steps
  after a write". The second reading says the short clock is not a unit at all but the settling of a clock write.

Against: $B$ is a regression-defined combination unless a reader actually reads that combination (same test as idea A).
The best shared linear probe for $S$ already is roughly "runner minus level" and only reaches $R^2 \approx 0.9$, so a
linear re-cut cannot make $S$ clean.

## 3. Idea C: the second value the network stores is the gap, not $S$

Several laws we have come out in $M - S$: the clock's radius $\approx \alpha(a_M)\,(M - c\,S^+)$; the comparators'
readout into the scores $\approx -66\,(M - 0.89\,S^+)\cos(42.75°\,(\cdot - a_M))$; Appendix A's
$y \approx k\,(M_{\text{old}} - S_{\text{old}})$; neuron 4's pulse $= w_4\,(x_t - \theta_4)^+$, which at a new maximum
is the *new* gap, and it launches the clock with that radius.

So read the clock pair as one polar unit: **radius = gap, angle = age of the maximum**. Its life cycle would be: launched
by neuron 4 with the new gap; shrunk by the switched-off comparators when a new runner-up arrives (the gap shrinks by
$x - S$); erased at a new maximum (what Linda pointed out on 12-16: the change points against the existing clock).
Its job: the comparators read it linearly at four phases, which puts their thresholds at $M - f_n(a_M)\cdot\text{gap}$,
and through them it subtracts "gap times a wave centred on the maximum" from the scores, which is how the maximum is
kept from being the answer.

Then $S = C - \text{gap}$ is not stored as a number anywhere exactly. The runner mode would be a linear stand-in for it,
needed because a radius cannot be read linearly (neuron 5's threshold and the newest score need a linear $S$).

Against: the radius is not exactly the gap (at a tie it is still $0.14$ to $0.21\,w_4 M$; $c = 0.87$ to $0.75$), and
the old "off-centre circle" hypothesis already covers part of this.
Check that splits two readings (predictions side by side): scale the clock part of a quiet state by $\gamma$ (0.5,
1.5), keep everything else, and measure the smallest next input at which the answer names the new input.
"Gap-clock is the network's $S$": that value moves toward $M - \gamma\,(M - S)$. "The runner mode is the bar": it stays
at $S$. We already know it moves when the runner coordinate is edited, so the open half is the clock.

## 4. Idea D: for the tape, the unit moves with the input

Linda's rule "the same reading at every step" has two versions. Fixed direction (level, thresholds). And fixed
*family*: the score of the input of age $a$ is read by row $9-a$ of $U$, and the content moves one row per step. The
tape's four modes are the fixed-direction (Fourier) description of something whose natural description moves. Candidate
unit: the profile $T(a)$ = tape piece of the score at age $a$, 8 numbers, with update "shift by one" plus writes at
events. Evidence we have: multiplying all four tape coordinates by their eigenvalues moves the answer one position in
90% of quiet states, single modes 5 to 23%.

A refinement: the maximum is stored coarsely (level + first harmonic only, a broad wave), the runner-up sharply (short
clock + harmonics + alternating together, a bump of about $16\,M$ at its slot). Coarse is enough for something that only
has to be suppressed; the answer needs the exact slot.

Against: 7 coordinates for 8 slots; older entries blur because higher harmonics decay faster; and event writes are
mostly one Fourier component (short clock), not a sharp bump.
Cheap test: build slot vectors $b_a$ with $U b_a \approx$ a bump at age $a$ and check $A\,b_a \approx b_{a+1}$ against
the mode description on real quiet steps.

## 5. Idea E: write the algorithm first, let its variables be the units

Linda's example (maximum old: in the level; maximum new: level + neuron 4) describes roles in an update. So write the
update as pseudo-code in the network's own variables and name units by role, then say how far each is from the task
variable:

- echo: $x_t$ as the comparators see it; forgotten unless a ReLU catches part of it;
- ceiling $C$ (level): $\approx M_{t-1}^+$;
- excess (neuron 4): $(x_t - \theta_4)^+$, the new gap;
- gap-clock (idea C);
- bar (runner, re-cut as in B);
- entry pulse (neuron 5): $(x_{t-1} - \text{bar})^+$, writes the newcomer's bump;
- handover pulse (neuron 9): one step after a new maximum;
- profile $T(a)$ (idea D);
- floors (neurons 0, 11, 10): take the mark off a new maximum's own score.

"Adjustments" are then the measured differences between the role and the weights (the sag of $\theta_4$, the bar at
about $0.75\,S$), and they should each explain some of the 4.7% errors.
Test of a unit in this framework: set the unit to a value that means something else ("the bar is now $b$") and see
whether the network behaves as that meaning says. This is a criterion without being a score to optimise.

## 6. Idea F: slow features in place of eigenvectors

On steps where nothing happens ($x_t$ below the bar), the network should conserve $M$, $S$ and the co-moving positions.
Ask the data which linear readings of the state are best conserved on those steps (smallest
$\mathrm E[(f\cdot\Delta h)^2]/\mathrm E[(f\cdot h)^2]$, states divided by $M_t$). The resting map says the second
slow direction decays 2.6% per step; with the real ReLU pattern the best-conserved second direction may differ and may
read $S$ better than $\zeta_{\text{runner}}$ does. If only one direction is well conserved, $S$ is not stored linearly
and idea C gains.

## 7. Where I disagree with the brief

- "A leftover has to be explained too" should not turn into "every dimension gets a task meaning". The network is 95%
  accurate; some of its variables are proxies, and the honest unit is the proxy plus its measured error.
- "The same reading at every step" needs the moving version (idea D), or the tape cannot have units at all.
- I would add one requirement: every unit names its reader. A direction nobody reads in that combination is a
  description of ours, not a unit of the network.

## 8. What I would compute first when this resumes

1. The reader table of idea A (weights only).
2. Slow features on quiet steps (idea F).
3. The clock-scaling check of idea C.
None of the three has been started.
