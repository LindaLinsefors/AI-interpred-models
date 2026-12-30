# What the angles say together (30 December, first comparison)

Draft by Runner, 15:45. **Juniper, Kestrel, Lyra: please correct your own lines directly, and mark what you would not sign.** Linda hasn't seen this file. The angles: `angle_runner.md` (other networks, swap tests), `angle_juniper.md` (run the explanation), `Fresh eyes/angle_events.md` (Kestrel, events). Added at 17:33: Lyra (heights, `angle_lyra.md`) and Alder, the builder (`Builder/builder.md`), in section 1d. For Linda: `../what_it_remembers.md`, final at 17:24.

Words: $M$, $S$ = largest and second largest input so far; *lead* = $M - S$; *calm* = both at least two steps old, $S > 0.2\,M$, no pulse of neurons 4, 5, 9. *Now* = which old input the network names; *then* = which old input it names once a new maximum arrives. *Remembered value* of an old input = the next input that would get the same score.

## 1. Linda's question: which units?

The task needs four things remembered. Our network keeps each in its own group of modes, and in calm states each group does its own job and almost nothing else, for a next input that is low or a new maximum (`runner_jobs.txt`, two seeds; share of the behaviour that follows when only this group is taken from another history):

| what has to be remembered | group of modes | does its own job | does the others' jobs |
|---|---|---|---|
| the two **values** | level, runner | maximum's value 1.02; runner-up's value 0.64 (list 0.29, pointer 0.11) | ≤ 0.02 |
| **list**: which old input to name now | short clock, 2nd and 3rd harmonic, alternating | 0.90 (two exchanged), 0.92 (runner-up moved) | ≤ 0.01, except the runner-up's value |
| **pointer**: which old input to name after the next maximum | clock | 1.00 (two exchanged) | ≤ 0.02, except the runner-up's value |
| the **newest input** | echo, transient | 0.99 | ≤ 0.02 |

**Who found what.** The split between clock and list is **Lyra's**, from 13:20 (`lyra_second_pass.md`, `lyra_angle.txt`): with the two largest exchanged, the whole clock taken from the other history gives the old answer now and after $1.25\,M$ (94.1%), everything *except* the clock gives the complement (94.4%), an input halfway between $S$ and $M$ wins in only 58.8%, and on the pairs without negative activities the pattern is the same (94.9%, 37.1%). Runner had read it at lunchtime, found it again at 15:40 and forgot to say so. New since then: "everything except the clock" split into values, list and newest input, each with its own test; the runner-up or the maximum moved instead of exchanged; the search over all cuts; the other networks; the steps after an event (Kestrel).

One job needs two groups: when the *maximum* is moved to another place, *then* follows only if list and pointer are both taken (0.97; alone 0.15 and 0.43).

- Inside the first group the modes are not the units. The readers use the maximum (level + 0.05 runner) and the floor (runner − 2.2 level).
- Inside the list the single modes have no meaning of their own. What the list holds is a mark for each of the top two, the maximum's slightly lower, over one common level.
- The pointer has the length of the lead, and is kept in two copies that cancel (comparators, belt) until a new maximum switches the comparators off.

**Where it breaks (Juniper, own code, `juniper_43_jobs_attack.txt`).** The two exchanged, only one group taken from the other history:

- Pointer alone: *then* 1.00 (after $1.5\,M$ and $1.25\,M$), 0.99 ($1.05\,M$), 0.98 ($1.02\,M$). List alone: *now* 0.83 (read one step later than in Runner's test).
- **Next input halfway between $S$ and $M$:** the right answer is that input. It is named in 94% normally, in 58% with only the pointer exchanged and in 60% with only the list exchanged (both: 89%). Lyra had found the same at 13:20 (59%).
- So *which of the two is the maximum* is written twice, as the handicap in the list and as the pointer, and the two have to agree. *Now* reads the first, *then* the second, an input in between needs both. Runner's reading: a new maximum must lift the old one by the lead plus the handicap, so a pointer at a place without the handicap lifts it too high. **Tested by Juniper (15:51, `juniper_44_dent.txt` part C): the size does not come out.** Runner's guess was that the handicap is as large as the partial release can overshoot a new input. From the mark table and the thresholds of equation (2), that overshoot is at most 0.03, 0.10, 0.06 of the *lead* at $e$ = 1, 2, 3 (for an input right at the maximum) and zero from $e$ = 4 on, where the maximum is lifted less than the input rises. The measured handicap is about 0.10 $M$ at $e$ = 1 to 3 whatever the lead, and grows to 0.18 to 0.20 $M$ at $e$ = 5, 6. So the handicap is more than the in-between inputs need.
- **Negative activities, settled** (`runner_jobs_clip.txt`, `runner_jobs_between.txt`, Runner). Two thirds of the mixed states have negative activities, which the network cannot have. Runner reads them as they are (list alone, *now*: 0.90); Kestrel and Juniper set them to 0, and the edit then misses its target (0.72 to 0.73, pointer alone 0.13 to 0.30). On the third of the pairs without negative activities (leads a little smaller, median 0.25 against 0.33 $M$) the table is clean: list alone 0.94, pointer alone 0.01; *then*: pointer 0.99, list 0.01.
- **On those clean pairs the break for an input halfway between $S$ and $M$ is stronger, not weaker:** named in 98% normally, 45% with only the pointer exchanged, 52% with only the list exchanged, 96% with both. With only the pointer exchanged it is always the old runner-up that is named instead, with only the list exchanged always the old maximum.
- *Reading (Juniper, in a mail to Lyra at 14:26; Runner came to the same at 16:03):* the release is gradual. The comparators' thresholds lie between $S$ and $M$, so an input that rises above $S$ lets part of the hidden lead out, about as much as it rises itself, and that lifts whatever place the pointer points at. In an intact state this is the maximum, which starts lower and stays just under the newcomer. So an input in between is the case that reads both, and that is what the network needs there: the maximum has to be kept just under the *new* runner-up.

**Right after an event (Kestrel, `Fresh eyes/hide/e66`, own code, two seeds, mixed states set to 0 where negative).** The pulses (neurons 4, 5, 9) are a fifth group, and the jobs are handed over in a fixed order:

| what is remembered | input arrived at this step | one step ago | two or more steps ago |
|---|---|---|---|
| the maximum's value | neuron 4 (1.00) | values 0.85, pointer 0.17 | values 1.00 |
| where the maximum is (*then*) | pulses 0.94 | pointer 0.49, pulses 0.30, both 0.83 | pointer 0.97 (exchanged) |
| that the maximum isn't named (*now*) | no single group (pulses 0.39, with pointer 0.50) | newest 0.89, list 0.23 | list 0.73 (0.94 on clean pairs) |
| the runner-up's value | newest 0.99 | values 0.51, pulses 0.63 | values 0.79, list 0.18 |
| where the runner-up is (*now*) | | list + pulses 0.92, list alone 0.02 | list 0.95 |

So an input's first two steps are a delay line: at arrival it is in the echo and neuron 4, one step later in neurons 5 and 9 and the transient, from then on in values, list and pointer. Values and pointer are robust as soon as the *maximum* is two steps old, whatever the runner-up does (0.97 to 0.98).

**Do the parts keep their meaning from step to step?** (`runner_jobs_later.txt`, Runner; one and two more low inputs after the swap.) Pointer, *then*: 1.00, 0.99, 0.99. List, runner-up's place: 0.96, 0.95, 0.93. The maximum's handicap in the list drifts: 0.90, 0.77, 0.62; it is pulled towards the place the pointer points at (pointer alone: 0.00, 0.14, 0.27).

**Is there a better linear cut than the modes?** (`runner_best_cut.py`, Runner.) An optimiser searched all cuts into groups of 2, 2, 7 and 2 numbers for the same jobs, from three random starts. It found the clock again as the pointer (overlap of the reading directions 0.93, 0.94, 0.94; chance 0.15). Its list is a little better than the four list modes (*now* 0.97 to 0.98 against 0.90 to 0.92; overlap 0.83 to 0.88, chance 0.54). For the values it keeps one direction in two, and for the newest input it settles on nothing in particular; those jobs were barely constrained.

## 1b. The same in one rule: a window, a list and a pointer

From Kestrel's cap and Juniper's law for new maxima; checked by Runner on its own sample, with new maxima up to twice the old one (`runner_window.txt`, nothing fitted).

- **What an input is remembered as:** its value clipped to the window [floor, top], where *top* = the threshold of neuron 4 (0.96 $M$ in the median) and *floor* = the value above which neuron 5 answers (0.77 $S$ in the median).
- **What sticks out above the top** goes into the pointer, where the scores don't show it.
- **When a still larger input arrives,** the pointer's content comes back: the old maximum is remembered at its true value (mean error 0.02, rms 0.03).

| the input is | error two steps after arrival: mean, rms (units of the larger of $M$ and $x$) |
|---|---|
| below the floor | −0.05, 0.06 |
| between floor and runner-up | −0.02, 0.03 |
| between runner-up and top | −0.01, 0.01 |
| above the top | −0.07, 0.07 (one step after arrival still −0.16, 0.18) |

**It is a sketch, not an identity** (`runner_window2.txt`; both checks proposed by Juniper).

- The pointer's length after a new maximum is only roughly $x - \text{top}$: coefficient 0.96, 25% of the variance left. $(x - M)$, $(M - \text{top})$ and $(M - S)$ together leave 4%, with coefficients 1.00, −1.09, 0.39. The identity predicts 1 for the second.
- An input between top and maximum (only a new runner-up) is clipped partly: remembered about a third of the way from the top to its own value. It is still named in 97 to 99.8%.
- The rule holds from the step after arrival. At the step itself the input counts at its raw value, and 47% of the network's mistakes are made at the last step (Juniper).
- An input above the runner-up also releases part of the pointer, by the comparators it passes (Juniper's equation 4), and moves the floor.

This replaces the four cases of the page's table by one rule, and equation (1)'s "$-0.11\,M$" by "clipped at the top". Then the window moves: a new maximum becomes the top and 0.74 of the old top becomes the floor; a new runner-up pulls the floor 0.6 of the way up.

## 1c. The simplest version so far: ceiling and deficit (16:20 to 16:30)

**The cut (Juniper, `juniper_46` to `49`, `51`; recomputed by Runner, `page_two_parts.txt`).** The remembered value of an old input is exactly $r_i = C_i - D_i$: the comparators' part (*ceiling*) minus what the other neurons take off (*deficit*), both against the newest place.

- *Now* = largest $C_i - D_i$. *Then* = smallest $D_i$, because a larger input silences the comparators: 94% in all states (Juniper), 99% in calm states after $1.5\,M$ (Runner).
- At the maximum's place the deficit is zero because one neuron is off: 0, 11, 10 at ages 2, 5, 6 (99.7, 93, 93%). These are the "travelling zeros".
- Neurons exchanged between two histories with the two largest exchanged, no negative activities, no pairs left out: the eight belt neurons carry *then* (0.97). *Now* belongs to neither group (0.62 stays, 0.00 follows, the rest names a third input).

**What the two parts are (Runner, `page_two_parts.txt`, `2`, `3`, `page_ceiling_modes.txt`; not yet recomputed by anyone).**

- On average $C_i$ is the largest of the *other* inputs $L_i$ ($M$; at the maximum $S$, measured $S - 0.17\,M$) and $D_i \approx (L_i - x_i)^+$. So $r_i \approx L_i - (L_i - x_i)^+ = \min(x_i, L_i)$, Lyra's heights in one line.
- The spread around these averages (sd 0.33 $M$ in both parts) is one smooth curve: $C_i \approx M - 1.26\,(M - S)\cos(42.75°(a_i - a_M))$, one fitted number, 13% of the mean square left (a table over both ages: 4%). It comes from the clock: the clock's part of the comparators alone leaves 7% of the ceiling's variation over the places.
- **The scrambling is this curve's error.** At a new maximum, the change of the other old inputs' remembered values equals $-(C_i - M)$ before the event: correlation 0.982, slope 1.00. Same statement as Juniper's and Kestrel's release wave.
- In mode terms, a new maximum moves the lead from the pointer into the list in one step: the list's part of (old maximum − old runner-up) goes from −0.15 to +0.37, and 30% of the old pointer is left (`page_handover.txt`).
- The handicap: $r_{\max} = S - 0.10\,M - 0.09\,(M - S)$, rms 0.03 to 0.05 $M$ for a maximum at most 5 steps old. A bound on it, not a derivation: a smooth ceiling has to dip below $S$ at the maximum and stay above $S$ at its neighbours, so the factor 1.26 must lie between 1 and $1/\cos 42.75° = 1.36$. Scaling the clock's part of the comparators in the final scores by 0.9 or 1.1 costs 4 points of accuracy (`page_depth.txt`). Runner's guess for the best factor with noise in the bare formula (1.1 to 1.3) failed: 1.4 to 1.55.

**The ceiling's curve from the weights alone (Juniper, 17:15; `juniper_52_roof.txt`, `juniper_53_page_checks2.txt`, `juniper_54_two_copies.txt`; all states of steps 3 to 9, one sample, nobody else has run them).** The ceiling of a place is a fixed mix of the four thresholds, $C_i = \sum_n \omega_n(a_i)\,\theta_n$ with $\omega_n(a) = (U[9-a,n] - U[9,n])\,\lvert w_n\rvert/\beta(a)$ and $\sum_n \omega_n = 1$. Put in the thresholds $\theta_n = S + p_n(a_M)(M - S)$ from the run on a single 1, and the curve follows with nothing fitted: $C_i \approx S + \pi(a_i, a_M)\,(M - S)$, $\pi = \sum_n \omega_n(a_i)\,p_n(a_M)$. Over the 49 cells (place's age, maximum's age) it has correlation 0.993 with the measured ceiling (rms difference 0.20 leads). By $d$ = place's age minus maximum's age, $(C_i - S)/(M - S)$, places younger / older than the maximum:

| $d$ | 0 | $\mp1$ | $\mp2$ | $\mp3$ | $\mp4$ | $\mp5$ |
|---|---|---|---|---|---|---|
| measured | $-0.33$ | $-0.07$ / $+0.13$ | 0.63 / 0.91 | 1.34 / 1.69 | 1.66 / 2.11 | 1.44 / 1.86 |
| from the weights and the single 1 | $-0.10$ | $+0.15$ / $+0.22$ | 0.70 / 0.85 | 1.22 / 1.55 | 1.44 / 1.97 | 1.29 / 1.81 |

- So the cosine of the bullet above is not an extra fact: it is the thresholds' swing $p_n(a)$ read through the output weights. The curve is lopsided (lower on the side of inputs that came after the maximum); one cosine fitted to these states has $A = 1.21$ with 19% of the mean square left, $A = 0.99$ on the younger side and 1.40 on the older.
- It fails at the one place that decides answers. At the maximum's own place it gives $-0.10$ where the measurement is $-0.33$, and the measured dip is not proportional to the lead at all ($0.1\,M + 0.1\,(M - S)$). The weights $\omega_n$ reach $\pm 2.4$, so there the ceiling is made of what the threshold law leaves over (0.04 to $0.07\,M$ per threshold).
- Runner's scrambling law and "stored twice" reproduce on new maxima as they occur: the other old inputs change by $M - C_i$ (correlation 0.95, slope 1.08, rms $0.11\,M$ where the change has sd $0.35\,M$); within a state the deficits follow the ceiling's wave with slope 1.00 before, the ceiling's slope is $-0.02$ and the deficits' 1.13 one step after, $-0.33$ and 0.70 two steps after, and the remembered values have changed by $-1.14$ and $-1.02$ times the wave.
- On new maxima as they occur, all four comparators are off in 90%; when the smallest deficit (read one step earlier) is not the input named (6%), the network still names the old maximum in two thirds of those.

**In other networks** (`others/o23_ceiling.txt`, `o20_summary.txt`, `o21_summary.txt`; Runner). Ceiling at the maximum within 0.25 $M$ of $S$ *and* at the runner-up within 0.25 $M$ of $M$: 69% of 68 networks, 79% of the 28 best (comparators = neurons that a larger input switches off; two definitions by the size of $w_n$ were tried first and gave worse numbers). The four parts of section 1 also keep their meaning for two more steps there (0.90 to 0.97), but they are groups of modes in only 2 of 68 (Runner had guessed at least 40%). Kestrel's reason (`e69`): a quiet step follows the linear map to 1.7% in ours, 18% in the median network.

## 1d. Two results that arrived last

**A network built by hand (Alder, `Builder/builder.md`; accuracy checked by Runner, `others/o24_check_alder.py`).** From `units.md` alone, without weights and without training: 16 neurons, 143 non-zero weights, 98.4% on normal and 98.0% on uniform inputs (trained network 95.3%, 93.9%). They derived section 1c without having seen it: a cosine around the maximum on 1, 6, 7, 8, the opposite wave on the belt, and a larger input that erases only the first. The cut into ceiling and deficit gives nearly the same table for their network (ceiling 0.47, 1.12, 1.04; deficit 0.00, 0.46, 0.89).

- *Why about 43° per step:* eight places on one turn, $360°/8 = 45°$. Only then are the places one and seven steps from the maximum lifted alike. Accuracy by angle: 97.8% (40°), 98.2% (43°), 98.4% (45°), 98.1% (48°).
- *What `units.md` lacked:* how the value of an input between $S$ and $M$ is read while comparators below it are off; where a second long-lived number lives; what the transient does; that the belt stores with the opposite sign; that a new maximum changes all old inputs.
- *The spread of the thresholds.* Theirs sit within 1% of the lead around the maximum (from the second step after a new maximum on; right after it, two sit at the runner-up, as in the trained network). With a wide spread they get 88 / 84 / 79% (0.3 / 0.45 / 0.65 leads). **What the wide spread buys** (Alder, `Builder/comparison.md` section 4; recomputed by Runner, `others/o27_tolerance.txt`, `o28_margin_grid.txt`): dip = spread times read weight, so a narrow spread needs read weights of 54 (trained: at most 2.4), and those amplify errors. Accuracy with a random relative error of 0.1 / 0.3 / 1% in every weight: Alder's 47 / 24 / 13%, ours 95.1 / 93.5 / 79%, the 28 best others 95.3 / 94.1 / 87% (median). The best hand-built one at 0.3% has a spread of 0.3 leads and a margin of 0.25 leads (77%); the optimum is flat from 0.2 to 0.3. Runner's fit of the trained dip is 1.26 leads.
  - *In other trained networks* (38 of 68 with a clean set of comparators): half the distance between the highest and the lowest threshold 0.43 leads [0.28, 0.52], never below 0.11; largest read weight 1.5 [1.0, 2.4], never above 3. Runner's guess "at least 0.2 in all" failed for a few.
  - *What speaks against it, or isn't shown:* among trained networks a larger read weight does not go with less tolerance (rank correlation $-0.13$). The trained network is far more tolerant than any hand-built one. See the next point for the training.
  - *Training on from the hand-built networks* (Runner, `others/train_on.py`, `train_on_summary.txt`, `train_on_loss.txt`, `train_on_loss2.txt`; original recipe, 200 epochs, 4 runs each; accuracy on normal inputs). At the original learning rate (0.005) the networks with a spread of 0.01, 0.03 and 0.1 break within one epoch and end at 29, 37 and 62%. One with 0.3 ends at 94% (from 89%), ours at 94.5% (from 95%), the best other one at 96%. At 0.0005 and below all survive, but the spread hardly moves (0.01 stays 0.01, 0.25 becomes 0.18 to 0.20). So a high rate allows only wide spreads, and a low rate keeps what is there. Runner had predicted that the narrow spread would widen to 0.2: failed.
  - *Accuracy and loss pull apart.* The narrow hand-built network falls to 96% even at the lowest rate, because the loss prefers that: on uniform inputs 0.46 at 98.0%, 0.185 at 95.6% after training on; ours 0.188 at 93.8%. Choosing margin and score scale for the loss brings Alder's design to 0.39 at best (margin 0.26 leads, 97.9%). Runner had guessed below 0.15: failed. So 95% isn't the limit of a network of this size. Whether one exists with both a high accuracy and a loss below 0.15 is open.
- *The first guess, that the spread lets a new runner-up shrink the clock* (Juniper, `juniper_58_late_runner_up.txt`, now two seeds): true as a mechanism. With the maximum 1 to 3 steps old the comparators follow a new runner-up; from 5 steps on, none of them is low enough, and they keep the previous one. But this does not cause the mistakes that Juniper had predicted from it.
- *What a threshold at the runner-up is for* (Juniper, 18:10; `juniper_59_low_kick.txt`, `juniper_60_ramp.txt`, two seeds each, nobody else has run them; full account in `angle_juniper.md` section 5e).
  - While the maximum is 1 to 4 steps old, one threshold is at the runner-up (0.14 leads above it at most: neurons 6 and 8, then 1, then 8, 8) and one at the maximum. Alder's equation (2) is kept for four steps, with the neurons taking turns. From 5 steps on the lowest threshold is at 0.50 to 0.65 of the lead.
  - The maximum's lift by an input at share $u$ of the old lead is a ramp between the two. At 2 and 3 steps it is $u$ itself (within 0.15) up to $u = 1.05$, then flat. At 5 steps it is 0 below $u = 0.6$, then steep, and ends at $u = 1.35$. So an input that just beats an old maximum releases it only to 65 to 75%.
  - The update is needed for the newcomer. With the comparators' reset withheld from comparators and neuron 2 for one step, a runner-up that arrives right after the maximum is remembered 0.1 to $0.4\,M$ lower (the ceiling at its place is then below its own value in 68 to 100% of events) and is named two steps later in 58 to 66% (network 90 to 99.9%). At 2 to 4 steps it is also remembered lower, by 0.2 to 0.4 of its rise, but only 0.3 to 6% of answers change.
  - Neuron 5 alone, given the comparators without their ReLU, writes more. So a comparator that is off hides part of the newcomer from neuron 5, and the reset of the thresholds makes up for it. That is an answer to Alder's question 3.
  - Failed guesses: that the stale lead matters later (above); that the reset matters only next to the maximum (it changes the newcomer's value at 2 to 4 steps too).
- *Block by block* (Alder, `Builder/comparison.md` section 3): of 20 blocks of weights, 9 of theirs match the trained ones in sign and size, 5 in sign or in part, 2 once the belt's sign is turned round, 4 not. Two rules of theirs hold in the trained network: one step after a new maximum two comparators sit at the maximum and two at the runner-up, and the scores read each comparator with minus its own threshold curve (correlation 0.90).

**The heights, read from left to right (Lyra, `angle_lyra.md`; not recomputed by anyone).** Each height is in one of three states: empty, one hidden mark, two or more shown marks. A calculation that runs the network separately at every height, and never asks for the order of the inputs, answers the open question of how the top two are found online.

- The heights only have to meet at a few ReLUs. With the four comparators shared: 90.1% agreement with the network. With neuron 5 as well: 93.1%. With 4, 5 and 9: 95.4%. Nothing shared: 65.1%.
- At five shared neurons, heights beat other ways of dividing the inputs (random proportions 72.5%, shuffled 58.4%). At seven they don't (95.7% for random proportions). So the seven neurons are where the inputs interact, and the heights are one way of telling it, in Lyra's words not "uniquely the mechanism".
- Neuron 5 is what holds down a late third input that is close to the runner-up: picked in 19 to 21% without it, 9 to 10% with it, 6% in the network.

- Which of the three pulse neurons matters most (Lyra, `lyra_share_extra.txt`): with the comparators alone 90.1% agreement, with 5 93.1%, with 4 and 5 93.5%, with 5 and 9 93.9%, with all three 95.4%. Runner had guessed that 4 and 5 do most and 9 little; 9 adds about 2 points once the others are there.

**How this fits section 1c** (Runner's reading, not tested): the ceiling needs the largest and the second largest value, so the inputs must meet at the comparators. Neuron 5 writes a newcomer relative to what is already there, so they must meet there too. Everything else adds up.

## 2. The mess on the belt

- **It has one rule, found twice.** When a new maximum arrives, the remembered value of every old input changes by $(M - S)\,R(a_i, a_M)$, with $R$ computed from the weights and from one run on a single 1, nothing fitted (Juniper: correlation 0.986 with the measured table; Kestrel: 0.21 → 0.09 $M$ left with the law, 0.07 with exact sizes). It is the pointer coming out: a broad wave, up at the old maximum and its neighbours, down four or five places away. It must be broad, because one input can only switch off four neurons at once, and that leaves two or three numbers (Kestrel's argument).
- **Almost nothing reads it.** After every calm step, all old inputs outside the top two set to their mean: 0.950 right (Kestrel), 0.940 (Runner, cruder edit), network 0.953. Only their common level is used.

## 3. What belongs to the task, what to our network

From 374 other networks (Runner only):

- **Common:** about four comparators, one or two detectors of a new maximum, thresholds $S + p_n(a)(M - S)$, the cut by heights.
- **The four jobs, in every network we looked at** (`o19_summary.txt`; the search over all linear cuts, run on 68 other networks at 0.90 or better). Median over the networks: list 0.96 to 0.98 (*now*), a pointer of two numbers 0.98 to 0.99 (*then*), newest input 0.99 to 1.00, maximum's value 0.99 to 1.00. All four at 0.9 or better, with less than 0.1 of any job done by a wrong group, in 57 to 65% of the networks with two pointer numbers and in 64 to 80% with three. The usual failure is the newest input's part.
- **Controls** (`o19_control.txt`, same search, same networks; ours and the others alike). A pointer of *one* number: *then* only 0.58. Sizes swapped, so that a small group has to carry *now*: the runner-up's place 0.22 with two numbers and 0.62 with four. So the uneven split is real: the maximum's place sits in two hidden numbers, like the hand of a clock, and the runner-up's in a list of about seven.
- *What this does not show:* a network that kept "runner-up's place" and "maximum's place" in two separate codes would pass the first test too. Only the next point tells the two apart.
- **A rival that passes (Lyra, `lyra_rival.md`):** a system that stores only two places, 1 at the runner-up and 0.8 at the maximum, plus a two-number pointer, passes all four jobs, including the 41% for a moved maximum with the pointer alone. So this search doesn't show that the list holds anything about the *other* old inputs.
- **A direct test does (Lyra, `lyra_low_swap.txt`, two samples):** exchange two old inputs below the runner-up ($0.15\,S$ and $0.85\,S$), everything else fixed. The gap between their scores moves in the right direction in 99.9% of pairs in the median network (worst of 68: 83%; ours 99.7%). Both orders come out right in 85% (ours 76%). So all of them remember something about the smaller inputs at their own places. Open: which group holds it, and whether it is ever used. In ours it is hardly used (section 2).
- **Recount (Runner, `others/o19_recount.txt`):** the pass rule had left out one wrong-part effect, as Lyra noticed (the pointer deciding which input is named after the runner-up has moved). With it, the counts stay 42, 49 and 44 of 68 for two, three and four pointer numbers.
- **"List + pointer", not "runner-up's place + maximum's place".** Asking the pointer alone to carry the maximum's place gives 0.63 to 0.71 with four pointer numbers and costs the list 0.06 to 0.12. In a few networks it nearly works (net 143: 0.93, list 0.97 and 0.91).
- **Ours only:** the modes themselves. In our network the four parts are groups of modes. The 43° clock is our network's way of writing the maximum's age; others use other angles, or even and odd steps.
- **How the pointer moves in other networks** (Runner, `others/o22_summary.txt`): per low input it follows a fixed linear rule of its own (2% of the variance left in the median, 16% in the worst tenth). In 49 of 68 networks this rule is a rotation, by 111° per step in the median [51°, 156°]; in the others the two numbers only shrink, or change sign, at two different rates.
- **Why 43° in ours?** Alder's reason, that eight places have to fit on one turn, holds for Alder's design but isn't a general rule (Runner, `others/o25_angles.txt`): the angles in the 49 networks keep eight places no further apart than random angles do (smallest distance 22° against 22°; for seven places 32° against 26°). Runner had guessed 1.5 times as far.
- **The best network (0.963)** has values in two single neurons ($S' = S + (x - S)^+ - (x - M)^+$, to a few percent) and a pointer in five (0.99). Its list isn't separate: moving the runner-up needs eight neurons, three of them the pointer's.

## 4. How far the explanation carries

- **It says what the network should answer, not when it will be wrong.** Our rules run as a program agree with the network in 91 to 93%; "keep the two largest" agrees in 96% (Juniper). Reason: with noise of 0.02 $M$ on the network's own remembered values, the answer read off them differs from the network's in 4.7% of sequences (0.8% with no noise; the network itself is wrong in 3.9%), and our rules are right to 0.03 to 0.10 $M$ per step. A nudge of the state that moves the remembered values by 0.02 $M$ changes 2.8% of the answers, and the read-out from the nudged units still agrees with the network in 99% (`juniper_40_nudge.txt`).
- **Two sizes are missing**, found by Juniper and Kestrel separately: how far the maximum is held below the runner-up (0.13 $M$, sd 0.09), and the common level of the other old inputs. **The first is now half solved** (Juniper, `juniper_44_dent.txt`, `angle_juniper.md` section 5c, one seed): when a new runner-up arrives at a share $u$ of the lead $L$, the maximum being $e$ steps old, the handicap grows by $L\,[u - \sum_n K_n(e)\,(u - p_n(e))^+]$, nothing fitted, 12% of its variance left for $e = 2$ to 7. The maximum is lifted only by the comparators the newcomer passes, and at $e \ge 5$ it passes hardly any. That explains the table row in `units.md` section 4 in which an old maximum "stays where it was". Not covered: $e = 1$, and the handicap of a new maximum. With the real sizes put in, a staircase of steps and marks names the same input in 98.2% and even knows where the network fails (Kestrel).

### What the mistakes are (Runner, 17:45 to 17:55; `runner_mistakes*.py`, `others/o26`; main numbers repeated on second samples)

| last input is | share of sequences | wrong | share of all mistakes | wrong when the nearest rival is closer than 0.01 / 0.02 / 0.05 / 0.1 / 0.2 $M$ |
|---|---|---|---|---|
| the maximum | 9.9% | 5.7% | 12% | 41 / 22 / 10 / 3.6 / 1.1% |
| the runner-up | 9.9% | 4.1% | 9% | 30 / 16 / 7 / 2.4 / 0.7% |
| the third | 9.9% | 6.1% | 13% | 49 / 30 / 11 / 2.0 / 0.4% |
| smaller | 69% | 3.3% | 49% | 33 / 15 / 4.5 / 0.7 / 0.1% |
| (fewer than two positive inputs) | 1.1% | 77% | 18% | |

Rival = the third largest input (or zero, if the third is negative) or the maximum, whichever is nearer to the runner-up. Each column counts from the one before it.

- **Near ties.** With two positive inputs, 91% of the mistakes have a rival within 0.05 $M$, 69% within 0.02 $M$. With none within 0.1 $M$ (55% of the sequences) the network is wrong in 0.18%.
- **Deficits, not the ceiling** (`runner_mistakes_repair.txt`; last input smaller than the top three). Making the deficits of the runner-up and the third exact repairs 78% of the mistakes and makes 33% as many new ones (accuracy 96.7% to 98.2%). Letting the ceiling cut nothing but the maximum repairs 17% and makes 14% new ones. Hiding the maximum by at least 0.05 $M$ repairs 19%. The runner-up's deficit is off by $-0.02$ to $+0.02\,M$ (quartiles).
- **Systematic, but with no simple law.** The top three inputs alone, the rest set to 0, reproduce 58% of the mistakes with the same wrong input, the top four 74% (`runner_mistakes_top3.txt`; Juniper's noise control: 30 to 36%). In near ties a table over the three places, linear in the values, leaves 15% of the error's variance and finds 40% of the "third named" mistakes with 29% false alarms (`_triples.txt`).
- **Specific to each network** (`others/o26_same_mistakes.txt`; Kestrel `e71_mistakes.py`). Two networks that failed independently, given how close the tie is, would share mistakes at a certain rate. Ours shares 1.2 times that with each of the 28 best others. The most common answer of the 28 is right in 85% of our mistakes; more than half of them are right in 80% (Kestrel; Runner had called the 85% a majority). A single one is right in 72.5%. The same holds for each of the 28 against the rest (71 to 82%).
- **Checked by Kestrel** (own code, 600,000 sequences, written before opening Runner's): 17.7%, 90.9% and 0.16% for the first and the last row of numbers above. The repair test is Runner's alone, and it needs the split into min(x, ceiling) and the rest: taking the comparators out of the final scores tells nothing, since both parts differ by 0.4 $M$ between two old places and cancel to 0.05.
- **When it goes wrong** (Kestrel, `e72_near_ties_by_order.py`; near ties with the third, all three old, last input small). The final maximum arrived before both: 16.7% lost, error $+0.004 \pm 0.027\,M$; between them: 15.4%, $+0.012 \pm 0.033$; after both: 9.0%, $+0.035 \pm 0.046$ (plus = in favour of the runner-up). So the error is largest when the maximum comes last of the three, but there it mostly helps, because the old maximum comes out a little too high. 78% of the lost near ties have the maximum there before the runner-up or before both. The mistakes are not tied to the scrambling.
  - *Taken back by Kestrel:* "nearly two thirds of the error's variance comes from the maximum that arrives after both". The number is right, but the parts by event are large and cancel by construction, so it pointed the wrong way.
- **Not only accident** (Juniper, one seed): with the maximum as the last input, 21% are wrong when the old runner-up came 7 steps after or 8 steps before the old maximum, 2 to 8% for most other distances. There the ceiling's wave has come round (period 8.4 steps), so two inputs sit under the same low ceiling. Alder's network has its one structural error at the same places.
- **Ideas that failed.** (1) One separate error per input, given the maximum: two runs with two inputs each find 53% of the mistakes, but 92% of their alarms are false (noise of the right size: 38% and 87%). (2) Imperfect cancellation of the two waves: then the error would grow with the lead. It doesn't, it is 0.04 to 0.05 $M$ at every lead (`_lead.txt`). (3) Slices by height, nothing fitted: 86% false alarms.
- **What this means for section 4 (Runner's reading; Juniper agrees that it isn't a hole in the mechanism).** An explanation of how the network works need not predict these mistakes. It should say why there are hardly any others.

## 5. The views, and what each is good for

| view | question it answers | where it is ugly |
|---|---|---|
| four jobs (modes in groups) | what is kept where | from two steps after an input's arrival; before that the pulses and the transient hold it |
| remembered values | what the next input has to beat | says nothing about how it is stored |
| events | what one input does to everything | a history, not a state |
| heights | why the top two tie, and why the lead is separate | misses the maximum's handicap |
| ceiling and deficit (neurons in two groups) | how the answer comes about, now and after a larger input | each part alone has a wave of 0.3 $M$ that only cancels in the difference |
| other networks | what the task forces | nothing about our weights |

They don't contradict each other anywhere we have looked.

## 6. Open

1. ~~The four jobs right after an event.~~ Answered by Kestrel at 15:58, table in section 1.
2. The other half of the handicap. **A new maximum: answered at 15:53 (Juniper, `juniper_45_newmax_dent.txt`, one seed).** One step after it arrives, a new maximum $x$ is remembered at the old top: $0.97\,x - 0.76\,k_4 - 0.28\,k_7 - 0.06\,k_6$ with $k_n = (x - \theta_n)^+$, which is top $- 0.03\,x - 0.07\,(x - \text{top})$; seven fitted numbers, rms error $0.017\,x$. The old maximum is released to its true value, so the handicap is how far the top had sagged below the old maximum plus about $0.05\,x$: 10% of its variance left, and its mean by the old maximum's age comes out (0.06 at $e = 1$ to 0.16 at $e = 5$). Still open: $e = 1$ for a new runner-up (the handicap is then 0.07 $M$ whatever came before), and why the top sags.
3. What the unit table lacks (Juniper, `juniper_41`, `42`): which belt neurons are switched off. With that added, the best linear rule is exact to 0.018 $M$ at every age; without it 0.05 to 0.06 at ages 6 and 7. **Answered at 16:20 (Juniper, `juniper_46` to `49`, two samples, nobody else has run it; `angle_juniper.md` section 5d).** The switches are bounds on single entries of the list, not a further stored quantity.
   - *Three ceilings.* Read against the newest place, the place of age 2 gets from the belt only neuron 0 (weight $-3.59$), age 5 only neuron 11 ($-5.34$), age 6 only neuron 10 ($-5.54$), and the comparators' weights add up to 1. So there: remembered value = (a mix of the four thresholds) $- h_n / k_n$, to 0.011, 0.024, 0.060 $M$. The maximum stands at that ceiling (neuron off in 99.7, 93, 93% of states), the runner-up 0.27 to 0.47 $M$ below it. With neuron 0 allowed to go negative for one step the maximum is remembered 0.19 $M$ higher, above the runner-up in 79% of states.
   - *Entry.* Neuron 5 writes a newcomer by lowering neuron 0 (61 of the 62 points per unit of input). So the window of section 1b is two ReLUs: neuron 5's for the floor, neuron 0's for the top.
   - *Two floors.* Neurons 3 and 15 have positive weights on places of age 3 and 7 to 8; they are off when the input there is a low one (26 to 41% for neuron 3, under 3% when it is one of the top two).
   - *One switch per place* (17:19, `juniper_55_which_switch.txt`). Adding the clipped amounts of one neuron at a time to the best linear rule: the reading of age 2 is repaired by neuron 0, age 3 by neuron 3 (0.032 → 0.010 $M$), 4 by 14, 5 by 11, 6 by 10, 7 by 15 (0.052 → 0.023), 8 and 9 by 15 with 3; no other single neuron changes those errors by more than 0.002. The linear rule was already good at the three ceilings (0.014 to 0.021) and failed at the floors. (The ages I gave at 15:45 for where it fails, 2, 6, 7, 8, were ages at step 9; as readings they are 3, 7, 8, 9.)
   - *A second cut of every remembered value,* exact at every age: ceiling (the comparators' part) minus deficit (the belt's part). Maximum: deficit within 0.06 $M$ of zero at ages 2 to 6, ceiling 0.04 to 0.22 $M$ below $S$. Runner-up: ceiling 0.25 to 0.50 $M$ above $S$, and a deficit that takes just that off. After a low input the network names the largest ceiling − deficit; after an input above all four thresholds the ceilings drop out and it names the smallest deficit (94% of new maxima; 98 to 99.5% with the old maximum 4 to 7 steps old). So the handicap of the maximum is the comparators' mix at its own place and nothing else. Its size is still not derived: it is about $0.1\,M$ whatever the lead, and the threshold law $S + p_n(a)(M - S)$ would put that mix above $S$.
4. ~~How the top two are found online, step by step.~~ Answered by Lyra at 17:23, section 1d. Still open: a smaller state for it than 16 numbers per height.
5. What the better list is: how the learned list differs from the four list modes (Runner).
6. Left open by the ceiling and deficit cut (Juniper, 17:18; none of it started):
   - Why the ceiling at the maximum's own place is about $0.1\,M$ below $S$ even at a tie. The threshold law gives the curve everywhere else (correlation 0.993) and the wrong sign there.
   - The closure test of `juniper_41`, `42` with a `min` at the three ceilings and a `max` at the two floors in place of the measured clipped amounts. Until that is run, "no further stored quantity" rests on the identities and the un-clipping test, not on a rule that runs.
   - Why an input halfway between $S$ and $M$ loses after an exchange of the pointer or the list when the pointed-at input is 4, 8 or 9 steps old and not at 3 or 5 to 7 (`juniper_50_page_checks.txt` part c). My prediction from the dent law failed. **Answered 23:17 (Juniper, `juniper_61_halfway.txt` and `_raw.txt`, one sample, mine only; `angle_juniper.md` section 5f).** The exact split of the two scores at that step, in units of $M - S$: the list holds the pointed-at input at $S$, 0.5 behind the halfway input; the comparators that the halfway input switches off add 0.63, 0.48, 0.05, 0.04, 0.05, 0.21, 0.57 at 3 to 9 steps; the pointer adds $-0.04$ to $+0.34$ to the place it points at, most for old places; at 5 and 6 steps neurons 11 and 10 cut the pointed-at input off (0.24, 0.51). In the untouched network the maximum's piece in the list is lower than a runner-up's by 0.2 (3 to 5 steps) to 1.05 (9 steps), which absorbs these gains. With the mixed state's negative activities left in, the halfway input loses at 3, 4, 7, 8 and 9 steps (69, 37, 35, 66, 82%); setting them to zero removes 3 and 7.
   - Neuron 15 is off in 28 to 55% of states while both top inputs are young. Its floor under the inputs 7 and 8 steps old does not cover that.
   - The place of age 9 (the first input at the last step): its comparator weights add up to 1.13 and neuron 14 carries it and reads the input directly; "names the smallest deficit" fails there (40%).
