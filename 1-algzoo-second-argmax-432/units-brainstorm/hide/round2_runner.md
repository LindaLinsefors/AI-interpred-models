# Round 2 (Runner, 2026-12-30 13:50): Lyra's cut by heights, tested, and what it does to my idea

Written after reading `ideas_lyra.md`, `lyra_second_pass.md`, `lyra_table_check.md`; Juniper's file not opened yet.
My scripts, one seed each unless said; Lyra has confirmed the zero-one part from the raw weights (`lyra_binary_test.txt`).

**Setup.** $M$, $S$ = the largest and second largest input so far, $T$ = the third. For a height $y > 0$, *mark* every input
above $y$. Between $S$ and $M$ there is one mark, between $T$ and $S$ two, and so on. A *slice* is the interval between two
neighbouring values, with its set of marks. $H(\text{set})$ = the network's own state after the zero-one history that is 1 on
that set.

## 1. The state is nearly a sum over slices

$$h \;\approx\; (M-S)\,H(\{\text{max}\}) + (S-T)\,H(\{\text{max, runner-up}\}) + \dots$$

- Quiet final states (both top inputs at least 2 old, $S>0$): variance missed is 0.7% for the level, 1.4% runner, 6% clock,
  12–17% for the tape modes. Thresholds are right within 0.03–0.08 $M$ (`runner_heights1.txt`).
- **Control.** Cut the input in two at a random height and add the two states: error 4.6% of the state's size. Cut it in two in
  other ways: 36% (random share of each input) and 69% (each input to one half) (`runner_control2.txt`). So heights are special.
- An ideal "largest of the others" algorithm would be *exactly* additive over heights, and would tie $M$ with $S$.
- **The network's sum over slices does tie them:** score of the maximum minus score of the runner-up is $-0.3\,M$ (sd 1.4), against
  $-9\,M$ in the real network. Everything else about the answer comes out of the slices.

## 2. Inside a slice the network is a small logic machine

What each neuron does when a mark arrives (`runner_truth.txt`; one input of height 1):

| the new mark is | neuron 4 | neuron 5, one step later | neuron 9, one step later | four comparators, at the step | comparators, one step later |
|---|---|---|---|---|---|
| the first | 10.2 | 12.2 | 1.5 | 0 | hole at the mark: 0.84, 0, 1.02, 0 |
| the second | 0.1–0.4 ($e \le 3$), 1.2–2.9 ($e$ = 4–6) | 8–18 | 0.8–1.3 | 0 | 1 everywhere (0.94–1.06; neuron 6: 0.74, 0.61 at $e$ = 5, 6) |
| the third | 0.2 | 4.4 | 0.3 | 0 | 1.00–1.07 |
| later | 0.0 | 1.3 | 0.0 | 0 | 1.02–1.09 |

What is remembered about a settled set (`runner_heights2.txt`, `runner_heights5.txt`):

| marks | level | clock's length (lone mark = 1) | votes of the 9 wave neurons for a marked input | votes of the 4 comparators for it | sum |
|---|---|---|---|---|---|
| 1 | 0.96 | 1 | **+66** | **−67** | −1 |
| 2 | 0.95 | 0.18 | +38 | −3 | +35 |
| 3 | 0.91 | 0.14 | +25 | 0 | +25 |
| 4 | 0.89 | 0.10 | +17 | +1 | +18 |

(votes = part of the score, marked minus unmarked inputs of age 2 or more.)

**So: one mark is remembered but hidden. The second mark uncovers it.** For a lone mark the wave neurons vote for it, the comparators vote against it,
and the sum is within ±3 for every input at every age. When a second mark comes, the comparators go back to 1 everywhere,
the votes against are gone, and old and new mark have equal scores from that very step on (difference within ±3).

## 3. The tie-break

What the sum over slices misses is Lyra's eq. (3): a real neuron cannot be on in one slice and off in another. With an exact
ledger (`runner_heights3.txt`) this costs the maximum 9.8 $M$ (runner-up came second) and 6.8 $M$ (was overtaken), mostly at
the step when the later of the two arrives, at the comparators. Undoing it there and only there takes the margin from −10.4 to
−3.6 and from −7.5 to −2.4, and accuracy from 0.96 to 0.83 and 0.81 (`runner_heights6.txt`; I had predicted 0.6–0.7).

Why there: a comparator that sees *part* of the hole has a threshold $\rho$ between 0 and 1. A new runner-up at $s = S/M$ should
leave it at $\rho(1-s)$, but it can only hold $(\rho - s)^+$. The difference is $\min(\rho(1-s),\,(1-\rho)s)$. It is zero at both ends, as a
tie-break must be. On two-input histories this one law takes the unexplained margin from 14.0 to 5.7 rms; good at $e$ = 5, 6, too weak at
$e$ = 1–4 (`runner_tiebreak.txt`). **So the blur of the four windows is not only a flaw. It does the tie-break.**

## 4. My current proposal for the units

Two lists, each with one entry per past input, plus the arrival:

1. **Votes for** (the 9 wave neurons): every contender, by how high it reached.
2. **Votes against** (the 4 comparators): only the maximum has any, exactly as many as it leads by, $M - S$. The same four numbers are the
   thresholds for the next input.
3. **Level:** $M$, one step late.
4. **The newest input** (echo), and the pulses: neuron 4 = the part of $x$ above $M$, neuron 5 = the previous input's votes, neuron 9.

Net: the maximum keeps $M - (M - S) = S$, the runner-up has $S$, everybody else less.

- **The clock** is not one unit but two that turn together: the maximum's votes for and against. They must be split because an event
  acts on only one of them. That is why "the clock is erased and the tape is written" at a new maximum: only the votes against
  are deleted; the votes for were there all along.
- **Linda's puzzle about the echo:** the comparators must be on by default and be switched *off*, because deleting is what they are for.
- **The runner mode is not a unit.** Lyra's two histories with the same level and runner coordinates and opposite, correct decisions
  say the same.

What happens to the tables: $\rho_n(e)$ = the maximum's one pattern passing four fixed readers. $k(e, e_S)$ = the maximum's own votes minus those at the
runner-up's place: $K(1 - \cos(42.75°(e - e_S)))$ with one number $K = 74$ gives correlation 0.95, rms error 16 against a spread of 49. $c(e)$ and the mixture $p(e)$ = a
projection nobody reads on its own.

## 5. Lyra's middle test

With the donor's clock, the input halfway between $S$ and $M$ loses in 41%, and it loses to $j$ (the place the clock now points to) in 41%, to $i$ in 0.2%.
In slices: below $S$ the two histories are identical, so the donor's clock differs from "move the lone mark" only by the
conflicts, i.e. the tie-break of the *other* history. That extra piece is 0.19 $w_4M$ long (the lone mark's move: 0.41), and adding only it to your eq. (2)
edit takes the middle from 0.88 to 0.62 (`runner_middle.txt`). So the "adjustment needed when the clock moves" is the tie-break.

## 6. What doesn't fit

- **An uncovered mark is not the same as a written mark.** "One vector per marked age" for sets of two or more misses 31–43% of the tape modes and gives 77%
  right answers. Adding one pattern per (distance of the first two marks, age of the second) gives 94% right, 96% agreement (`runner_heights4.txt`). That is a table of 45. **Solved by Lyra 13:56** (`lyra_marks.md`): one rule without fitted numbers, 95.1% right, 97.7% agreement.
- The votes fall with the number of marks and with age, and new marks are written just as weak as the old ones have become. I think the total of the
  marks acts as neuron 5's bar; not tested.
- The network has no slices. It is our way of cutting the input: the part of $x$ above $M$, between $S$ and $M$, below $S$.
- The tie-break law is too weak at $e \le 4$; conflicts at later steps (neurons 9, 5, 6) are not in it.
- Neurons 0, 10, 11, 15, the transient mode: no story yet in this picture.
- Old: ARC's leave-one-out maxima, our "two score vectors" ($m$ and $V$, report_v2 section 6). New, I think: slices as the reason they are exact, the tie-break.

## 6b. Added 13:57: the parts may simply be groups of neurons

Following "votes for" and "votes against" down to the weights. Same caveats: mine, unchecked.

**Each group's own block of the recurrent weights** (`runner_blocks2.txt`), eigenvalues as length @ angle:

| group | eigenvalues | reads as |
|---|---|---|
| comparators 1, 6, 7, 8 | 0.937 @ 43°, 0.043 @ 17° | two directions turn (the hole), two are forgotten at once. Four equal *thresholds* are among the forgotten: $W_{CC}$ on them, in units of each input weight, gives 0.00 to 0.01 (four equal raw activities give up to 0.24; Lyra) |
| neurons 0, 3, 10–15 | 1.025 @ 0°, 0.996 @ 84°, 0.918 @ 180°, 0.858 @ 127°, 0.815 @ 38° | a conveyor belt with eight places. A perfect ring of eight: length 1 at 0°, 45°, 90°, 135°, 180° |
| neuron 2 | 0.969 | the maximum |
| neurons 4, 5, 9 | | pulses |

- **The belt is a real shift register.** What neuron 5 writes on it is one sharp mark: +2.8, 3.0, 3.1, 3.4, 4.0, 3.5, 3.0, 2.3 on the entry that
  moves along, every other entry between −2.1 and +1.7 while the belt runs alone, for the eight steps that matter. (Corrected 14:06 after Lyra's check: it does not drop off the end. At age 10 the pattern is as long as at the start, only no longer sharp; the network never needs age 10.) Among all 1287 ways to pick eight of the 13 neurons, these eight have the
  largest smallest eigenvalue (0.815); that they are the wave neurons minus neuron 2 was not put in.
- **The modes sort by group.** Share of each mode inside its group (`runner_blocks3.txt`): echo 1.00, clock 0.81, transient 0.79 in the
  comparators; h2 1.07, h3 1.01, alternating 0.99, short clock 0.62 on the belt. **Level and runner are both half neuron 2, half belt** (0.52/0.49 and 0.46/0.54).
  I had predicted above 0.6 for both. So the two clocks at 43° are the hole and the belt's slowest wave, and the runner mode is a mixture of two neighbours with nearly equal eigenvalues.
- By this second measure the cut is sixth of 6435, not first.
- **Events are trivial in this cut:** an input deletes what is in the comparators and touches nothing on the belt at that step (up to the small direct weights). "The clock is erased
  and the short clock is written" is one deletion, read twice, because both coordinates read the comparators.

**Linda's dip.** It is in neuron 2: for a lone maximum of 1 it holds 1.00, 1.06, 1.01, 0.88, 0.73, 0.66, 0.69, 0.80 at ages 2–9 (belt and comparators push it down). **It has a job** (`runner_dip.txt`): give the comparators an exact $M$
instead and accuracy goes from 0.953 to 0.878; when the runner-up comes 7–9 steps after the maximum, from 0.920 to 0.579. Four windows cover ages 1–4 well. For older maxima all four thresholds come
down together instead. I had also guessed that neuron 4 would be better off without the dip: wrong, 0.953 to 0.945.

**What is not clean here:**
- Neuron 2 is a *worse* record of $M$ than the level mode ($R^2$ 0.962 against 0.991). I had hoped it was the "something nearby that is better".
- The parts are not separate machines. Neurons 2, 4 and the comparators run on their own, with six numbers standing in for what the others send them: 72% (nothing put back: 51%; a fit on all six: 74%) (`runner_groups1.txt`).
- For a lone mark the belt does not hold a sharp mark but the mirror image of the comparators' broad hole. The comparators send the belt that image. When the hole is deleted, the image fades (0.815 per step), the sharp part stays.

In natural quiet states (`runner_votes.txt`), votes of the maximum: belt $+59(M-S) + 21S$, comparators $-65(M-S) - 7S$. Runner-up: belt $-6(M-S)+20S$, comparators $+12(M-S)+4S$.

## 7. Please attack

1. Is "votes against = the lead" an explanation, or $V$ renamed? What would it predict that $V \propto \cos$ did not?
2. The tie-break claim: is there a reading in which neuron 9 or neuron 0 does it and the conflicts are a by-product?
3. Can the 45 patterns of section 6 be one pattern? They should be: votes for the old mark, once the votes against are gone.
4. Does any of this hold for ages 0 and 1, which I left out nearly everywhere?
