# What the tape stores

2026-11-24. Six independent investigations, each checked by a second agent who recomputed its numbers and tried to refute its reading. The text was then reviewed by three more agents, and their corrections are in. Section 9 lists the sources and what the checks changed. Section 8 lists what is not established.

## 1. Words used

**Network.** $h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1})$ is the state after step $t$: sixteen numbers, one per unit. The inputs are $x_0, \dots, x_9$. $U$ is the $10 \times 16$ readout matrix. All experiments use independent $\mathcal N(0,1)$ inputs unless stated.

**Maximum, runner-up, third.** $M_t \ge S_t \ge T_t$ are the three largest of the inputs so far, $x_0, \dots, x_t$.

**Age.** At step $t$ the input $x_p$ has age $t - p$. The ages of the maximum, the runner-up and the third are $a_M$, $a_S$, $a_T$. An input is *old* if its age is at least 2.

**Quiet state.** A state in which the maximum and the runner-up are both old and the runner-up is positive:

$$a_M \ge 2, \qquad a_S \ge 2, \qquad S_t > 0 . \tag{1}$$

These are your three filters. 61% of final states ($t = 9$) are quiet.

**Modes.** Units 4, 5 and 9 are zero at most steps; call the other 13 units $o$, and let $A = W[o,o]$ be the weights among them. $A$ has nine eigenmodes: five with a real eigenvalue and four complex pairs. With right and left eigenvectors $r_m$, $\ell_m$ and eigenvalues $\lambda_m$, the state of the 13 units is exactly

$$h_t[o] = \sum_{m\ \text{real}} \zeta_m\, r_m + \sum_{m\ \text{pairs}} 2\,\mathrm{Re}(z_m\, r_m), \qquad \zeta_m \text{ or } z_m = \ell_m^\top h_t[o] . \tag{2}$$

$\zeta_m$ (real) and $z_m$ (complex) are the *coordinates* of the state. The eigenvectors are scaled so that $\ell_m^\top W[o,4] = 1$ for every mode.

**The tape.** Four of the nine modes: the alternating mode (eigenvalue $-0.928$), the short clock ($0.735$ at $42.99°$), the second harmonic ($0.937$ at $83.28°$) and the third harmonic ($0.837$ at $124.78°$). Its coordinates are

$$c = \big(\zeta_{\text{alt}},\ z_{\text{short}},\ z_{\text{h2}},\ z_{\text{h3}}\big), \tag{3}$$

seven real numbers. The *tape part* of the state is the four terms of (2) that belong to these modes. *The rest* is the state minus its tape part: the other five modes (level, runner, clock, transient, echo) and units 4, 5, 9. The transient and echo modes have eigenvalues 0.231 and 0.001, so what enters them is gone after a step or two; I call them the *fast modes*.

**Scores, entries, answer.** The scores at step $t$ are $s_t = U h_t$, ten numbers. The state at step $t$ is exactly the state at the end of a sequence that starts with $9 - t$ zeros, so at every step $s_t[9 - a]$ belongs to the input of age $a$; I call it that input's *entry*. An *old entry* is the entry of an old input. The network's *answer* is the input with the largest entry; "the network names an input" means the same. Entries are measured in *score units*.

The *tape piece* of the scores is what $U$ reads from the tape part of the state. The tape part is zero on units 4, 5 and 9, so only the 13 columns $U[:, o]$ of $U$ enter:

$$s^{\text{tape}}_t = U[:, o]\,\Big(\zeta_{\text{alt}}\, r_{\text{alt}} + 2\,\mathrm{Re}(z_{\text{short}}\, r_{\text{short}}) + 2\,\mathrm{Re}(z_{\text{h2}}\, r_{\text{h2}}) + 2\,\mathrm{Re}(z_{\text{h3}}\, r_{\text{h3}})\Big) , \tag{3a}$$

with the coordinates of (3) taken at step $t$. It has ten entries, like $s_t$, and $s^{\text{tape}}_t[9 - a]$ is the tape piece of the entry of the input of age $a$. The *rest piece* is what $U$ reads from the rest of the state:

$$s^{\text{rest}}_t = s_t - s^{\text{tape}}_t . \tag{3b}$$

**Unit 5 and contenders.** Unit 5 becomes positive ("fires") for one step, one step after an input that was high enough. An input $x_p$ is a *contender* if, when it arrived, it was positive and above three quarters of the runner-up of the inputs before it:

$$x_p > 0.75\,\max(S_{p-1},\ 0) , \tag{4}$$

with $S_{p-1}$ counted as 0 if fewer than two inputs came before. In 91% of quiet states the contenders are exactly the inputs after which unit 5 fired. In a quiet state the maximum and the runner-up are always contenders. A quiet final state has 3.6 contenders on average among its 10 inputs.

**Displaced runner-up.** Let $q$ be the step at which the younger of maximum and runner-up arrived. The displaced runner-up is $S_{q-1}$: the input that was the runner-up until step $q$.

**Transplant.** Take two states at the same step, a *recipient* A and a *donor* B. If their maxima differ, B's state is first multiplied by $M_A / M_B$. The *hybrid* is the rest of A plus the tape part of B. Its answer is read out at once, or after the run is continued with A's remaining inputs; each number below says which. *Answers changed* is the share of states whose answer differs from A's own.

## 2. The answer

All of this is for quiet states.

1. **The tape holds where the runner-up is.** More exactly, it holds the network's current choice of the runner-up among the old inputs (section 5: where the network's choice is wrong, a transplanted tape carries the wrong choice). That choice is made by the whole state, tape and rest together, and is the true runner-up in 97.4% of quiet final states. The tape alone gives the true runner-up less often: read through $U$, the runner-up's entry is the largest old entry of the tape piece in 84% of quiet final states, and a flexible decoder recovers its position from the seven tape coordinates in 95%. In the tape piece of the scores this is a bump: the runner-up's entry stands $16\,M_t$ above the average old entry (in the rest piece, $0.1\,M_t$). One linear decoder reads the runner-up's age from the seven tape numbers in 90% of states. After a transplant the network names the donor's runner-up in 85–94% of states and the recipient's in under 1%.
2. **A weaker second bump where the third is,** if the third is within about $0.1\,M_t$ of the runner-up.
3. **The whole pattern also depends on the age of the maximum and on $S_t/M_t$.** They shape the pattern, but the rest of the state holds both better.
4. **The tape depends on three to four inputs per state:** the maximum, the runner-up and the next one or two that competed for second place. With the contenders and the two newest inputs fixed, 99% of the tape's variance is fixed.
5. **It does not hold** the old inputs that never competed, the value of the maximum, or the overall scale of the inputs.
6. **The encoding is one pattern over all four modes.** If all four coordinates are multiplied by their eigenvalues, the answer moves by exactly one position in 90% of states. No single mode holds the position.
7. **Of your comparison idea the slope survives and the level does not.** You proposed that an old entry, relative to the runner-up's, is a function of its own input, about $-\min(k\,\lvert x_{t-a} - S_t\rvert,\ \text{floor})$. Within $0.1\,M_t$ below the runner-up the tape entry does rise by about 72 score units per unit of $x_{t-a} - S_t$ on average, as the full score does. But it also carries an offset that does not come from its own input, with a spread as large as the whole range. That offset is why single entries looked so noisy.
8. **No closed formula was found for the main part,** the part due to the maximum and the runner-up. The best description is a fitted table over their two ages (section 6.4). Only a contender that arrives late and below the runner-up is stored by a simple rule (section 6.3).

## 3. Which inputs the tape depends on

This is your test, extended: hold some quantities fixed, redraw everything else, and see how much the tape still varies.

**How to read the table.** Each row is one set of quantities held fixed, for 37,000 quiet final states. Each state is redrawn four times.

- Rows 4 to 9: the inputs in the set keep their values and positions. Every other input is redrawn from $\mathcal N(0,1)$, restricted so that the set stays what it was (for instance, below the runner-up).
- Row 1: nothing is kept; the donor is another quiet final state. Row 2: the same ten values in a random order. Row 3: ten new values, with the largest put at the maximum's position and the second largest at the runner-up's. In rows 2 and 3 a draw is repeated until the state is quiet.
- *Inputs kept* is the average number of inputs held fixed per state (a dash where values or positions alone are kept).
- *Tape variance explained* is $1 - V_{\text{within}} / V_{\text{all}}$. $V_{\text{within}}$ is the variance of the seven tape coordinates, each divided by the state's maximum, across the four redraws of one state, summed over the seven and averaged over the states. $V_{\text{all}}$ is the same variance across all quiet final states. If the tape were a function of the set alone, this would be 100%.
- *Answers changed* is from the transplant of a redrawn state's tape into the original state, read out at once. It is given twice: with every other input redrawn, and with the two newest inputs $x_8$, $x_9$ also left as they are.

| | held fixed | inputs kept | tape variance explained | answers changed | answers changed, $x_8$ and $x_9$ also kept |
|---|---|---|---|---|---|
| 1 | nothing | 0 | 0% | 87% | |
| 2 | all ten values, not where they sit | — | 1% | 87% | |
| 3 | the positions of maximum and runner-up, not their values | — | 68% | 17% | |
| 4 | maximum and runner-up, values and positions | 2 | 75% | 11% | 9.2% |
| 5 | the same, and the displaced runner-up | 3.0 | 93% | 8.1% | 5.3% |
| 6 | the three largest inputs | 3 | 92% | 7.2% | 4.9% |
| 7 | the four largest inputs | 4 | 97% | 4.7% | 2.6% |
| 8 | the contenders | 3.6 | 98.7% | 4.7% | 1.8% |
| 9 | all positive inputs | 5.0 | 99.4% | 2.9% | 1.2% |

What this shows:

- **Positions come first.** Where the maximum and the runner-up sit explains 68% of the tape. All ten values without the positions explain 1%.
- **A handful of inputs fixes the tape.** The contenders give 98.7%, and 99.0% with the two newest inputs kept. The four largest inputs do nearly as well in variance and somewhat worse in answers, so the exact rule that picks the handful is not critical.
- **The two newest inputs are in the tape too.** Redrawing them accounts for about 3 of the 4.7 points in row 8. What a new input writes is divided between the tape modes and the two fast modes, and in the entries of older inputs the two shares cancel. So this part of the tape means nothing without the fast modes.
- **What then remains are mostly near ties.** In row 8 with $x_8$, $x_9$ kept, the answer changes in 10.5% of the states in which the runner-up leads the third by less than $0.02\,M_t$, and in 0.7% of those in which it leads by more than $0.1\,M_t$. Of the changed answers, 63% have a lead below $0.05\,M_t$.
- **The line at three quarters is not sharp.** An input at 0.74 of the runner-up of its time still makes unit 5 fire in 48% of cases, and one at 0.5 in 10%.

Over all quiet states of steps 3 to 9 the contenders explain 99.3% of the tape's variance. (This is on the 96% of those states with $M_t > 0.5$; without that restriction the figure is unstable, because a few states with a very small maximum dominate.) The same number of inputs picked at random explains 85%.

## 4. What can be read back from the tape

A *decoder* is a function fitted to predict a quantity from the tape coordinates and tested on states it was not fitted on. The decoder sees $c / \lvert c\rvert$, the tape coordinates divided by their own length, so that the overall scale of the inputs is removed. Where a decoder reads from the rest of the state or from the whole state instead, those numbers are divided by their own length in the same way. A *linear* decoder is a logistic or least-squares regression. A *flexible* decoder is gradient boosting, nearest neighbours or a small neural network; what it reaches is a lower bound on what is present. Data: 246,000 quiet final states, a quarter held out.

### 4.1 The runner-up's age

**How to read the table.** Each row is a source that the decoder reads from. The entries are the share of held-out states in which the decoder names the right age of the runner-up. Always guessing the most common age gives 0.13. A range is the spread over two or three independent computations or kinds of flexible decoder.

| read from | one linear decoder | flexible decoder |
|---|---|---|
| the seven tape coordinates | 0.90 | 0.95 |
| the rest of the state (nine numbers) | 0.30–0.35 | 0.55–0.74 |
| seven random combinations of the 13 units $o$ (twenty trials) | 0.39–0.50 | 0.72–0.81 |
| the whole state | 0.94–0.98 | 0.94–0.98 |

- **The tape is where the runner-up's age is laid out for a linear reader.** The rest of the state is not empty of it. From the rest, a flexible decoder is right in 95% of states when the runner-up is two steps old and in 41–70% when it is older. The network does not use that copy (section 5).
- **The code is linear only once the age of the maximum is known.** With one linear decoder for each age of the maximum the accuracy is 0.97. The single decoder fails in one corner: when the maximum is 2 steps old and the runner-up 9, it is right in 9% of states and gives the maximum's age in 76%.
- **Near ties blur it.** When the third is within $0.02\,M_t$ of the runner-up the linear accuracy is 0.64.
- **A young runner-up is not yet in the tape.** For a runner-up of age 0 or 1 (states that are not quiet) the linear decoder is right in 7% of states, where always guessing the more common of the two ages would be right in 51%.

### 4.2 Other quantities

**How to read the table.** Each row is a quantity. For the two ages the entry is the share of held-out states in which the decoder is right (guessing gives 0.12). For the two values it is $R^2$, the share of the quantity's variance that the decoder explains. The row for $M_t$ uses the tape coordinates as they are, not divided by their length.

| quantity | from the tape, linear | from the tape, flexible | from the rest, flexible |
|---|---|---|---|
| age of the maximum $a_M$ | 0.35 | 0.88–0.89 | 0.91 |
| age of the third $a_T$ | 0.12 | 0.53–0.54 | 0.34 |
| $S_t / M_t$ ($R^2$) | 0.00 | 0.52–0.57 | 0.94–0.95 |
| $M_t$ ($R^2$) | — | 0.45 | 1.00 |

- **The maximum's age is in both parts,** in the tape only in a form that a linear decoder cannot read.
- **$S_t/M_t$ is in the tape, but not linearly.** The flexible decoder is a loose lower bound here: a linear fit made separately for each pair of ages recovers it with $R^2 = 0.70$ at the last step.
- **The scale is not in the tape.** A decoder recovers $M_t$ from the rest ($R^2 = 1.00$), not from the tape (0.45).
- **The third's age is partly there,** and better than in the rest when the third is at least three steps old (0.49–0.68 against 0.11–0.24).
- **How far a single old input lies below the runner-up is there only roughly.** For positive old inputs a flexible decoder on the tape gives $R^2$ of 0.50–0.70. For comparison, a decoder that is given the true ages and values of the top three, and no part of the state, gives 0.69–0.70, and one that is given both gives 0.72–0.87. So the tape adds something beyond the top three, but not much.

## 5. What the network reads from the tape

These are transplants (section 1) between a recipient and a donor that differ in one thing only.

- **The runner-up's position.** Let the donor be the recipient with the runner-up exchanged with an old input that is more than $0.4\,M_t$ below it. Read out at once, the hybrid names the donor's runner-up in 85% of states at $t = 9$ and in 92–94% at $t = 5$ to 8. It names the recipient's in under 1%. (For comparison, the donor network with its whole state names its runner-up in 96% of states at $t = 9$.) If the run is continued with one to five further inputs below the runner-up, the donor's is named in 91–95%. In the entries, the exchange changes the difference between the two entries concerned by $40\,M_t$ (median), of which $39\,M_t$ is in the tape piece and $0.2\,M_t$ in the rest piece.
- **It is the network's choice that travels.** Where the donor network itself is wrong and names another old input, the hybrid names that wrong input in 77% of states and the donor's true runner-up in 14%.
- **The rate depends on how close the third is.** The donor's runner-up is named in 58% of states when it leads the third by less than $0.02\,M_t$, and in 90% when it leads by more than $0.1\,M_t$.
- **The exception.** A donor's runner-up that is only two steps old is named in 74% of cases while the maximum is at most 7 steps old, in 22% when it is 8 steps old and in 4% when it is 9. In that last case the rest holds it.
- **A third close to the runner-up.** Let the donor be the recipient with its old third raised to $0.02\,M_t$ above the runner-up, so that in the donor this input is the new runner-up. The hybrid names it in 75% of states. The donor network itself, with its whole state, names it in 86%.
- **A quarter of the runner-up's value.** Let the donor differ from the recipient only in the runner-up's value, $S_B$ in place of $S_A$, and let a further input $z$ follow the transplant. Let $\theta$ be the value of $z$ above which the hybrid names $z$ in more than half of the cases. Then

$$\theta = S_A + f\,\big(S_B - S_A\big), \qquad f = 0.24 \ \text{pooled}, \quad 0.14 \text{ to } 0.33 \text{ depending on the two ages} . \tag{5}$$

For the maximum's value the same measurement gives $f = 0.03$.
- **Without the tape** (tape part set to zero) the network names the runner-up in 6% of quiet final states.

So the network takes the runner-up's position from the tape. It takes most of the runner-up's value and nearly all of the maximum's value from the rest.

## 6. How it is encoded

### 6.1 The runner-up's position: one pattern over four modes

The tape coordinates obey, exactly and for each mode $m$,

$$c_m(t+1) = \lambda_m\, c_m(t) + w_m(t+1) , \tag{6}$$

where $w_m(t+1)$ is what step $t + 1$ *writes*: the new input's direct share, the share of units 4, 5, 9 from the step before, and the share of every unit that the new input switches off.

**Ageing without a write.** Take a quiet final state and multiply each tape coordinate by its eigenvalue, $c_m \to \lambda_m c_m$. In the 87% of quiet final states in which the position one step older than the runner-up exists, the network then names that position in 90% of states, and the runner-up in 0.6%. Doing it to one mode alone moves the answer by one position in 5% of states (short clock), 13% (second harmonic), 23% (third harmonic) and 9% (alternating). (These four numbers leave out the states in which the older position is the maximum's.)

So the readout sees the tape as one pattern, which shifts by one entry when all four coordinates turn together.

**A real quiet step is close to this, with a tail.** For sequences that are quiet at step 8 and stay quiet at step 9, the real tape at step 9 differs from $\lambda_m c_m(8)$ by 7% of its length in the median, 19% at the upper quartile and 41% at the top tenth. Putting the aged tape in place of the real one changes 4.9% of final answers.

**The phases have a reading, but none is sharp.** Let $\phi = \arg z_{\text{short}} - 42.99° \cdot a_S$. Over the states with a given age of the runner-up, the circular mean of $\phi$ goes from 145° (age 2) to 168° (age 9), and the resultant length $R = \lvert\langle e^{i\phi}\rangle\rvert$ is 0.81–0.86. That corresponds to a spread of about 36°, nearly one step, so this phase alone gives the runner-up's age in 51–53% of states. The phases of the third and second harmonic and the sign of the alternating coordinate follow the smaller of $a_M$ and $a_S$, the number of steps since the top two last changed.

### 6.2 The comparison with the runner-up, and why single entries looked noisy

Take an old input of age $a$ that is not the maximum and lies within $0.1\,M_t$ below the runner-up, and let

$$y = s^{\text{tape}}_t[9 - a] - s^{\text{tape}}_t[9 - a_S] . \tag{7}$$

**The slope is in the tape.** A least-squares line of $y$ against $x_{t-a} - S_t$ over all such entries of quiet final states has slope 71–73 score units per unit. For the full score the slope is 74. For the rest piece it is between $-2$ and $+3$ for entries of age 4 or more, $+4$ at age 3 and $+16$ at age 2.

**The slope is an average, not a law.** If one old input of a single state is moved and its entry watched, the slope $dy/dx$ has median 76 and quartiles 48 and 99. It falls to a median of 45 for inputs 0.1 to $0.2\,M_t$ below the runner-up. The full score has the same slope state by state (correlation 0.95), so this scatter is the network's own, and the tape carries it.

**The offset.** Call $r = y - 72\,(x_{t-a} - S_t)$ the offset. Its standard deviation over states is 9 score units times $M_t$, which as an error in the input is $0.12\,M_t$: larger than the range $0.1\,M_t$ over which the comparison is made. Of the offset's variance,

- the three ages $a$, $a_M$, $a_S$ explain 69–71%,
- with $S_t/M_t$ added, 83–87%,
- with the two newest inputs $x_t$, $x_{t-1}$ added, 94%.

**The rest piece removes two thirds of it.** With the rest piece added, the error falls from $0.12\,M_t$ to $0.039\,M_t$, and the runner-up's entry is the largest old entry in 97% of quiet final states instead of 84%. No single mode of the rest does this.

This is what we ran into in `tape.md`. There the left side of (7), for all old entries, was fitted by one curve in $(S_t - x_{t-a})/M_t$, which explained 10% of the variance of single entries. One curve for each triple of ages explained 64%, and 77% with $S_t/M_t$ as a second argument.

### 6.3 The one simple rule: a late contender

Take a contender $x_p$ that arrives after both the maximum and the runner-up and is below the runner-up. Let $u_5 = h_{p+1}[5]$ be the value of unit 5 one step later, and let $\Delta c$ be the change of the tape coordinates, at age $a$ of the input, when $x_p$ takes the place of an input far below the runner-up. Then for $a \ge 2$

$$\Delta c_m \approx u_5\,k_m\,\lambda_m^{\,a-2}, \qquad k_m = \ell_m^\top W[o,5] \propto \big(1,\ 0.55\,e^{-i146°},\ 0.80\,e^{-i85°},\ 0.85\,e^{-i53°}\big) \tag{8}$$

for $m$ = (alternating, short clock, second harmonic, third harmonic). At $a = 2$ this is equation (6) for the share of unit 5. What was measured is that this share is nearly all that such an input leaves (97.5% in controlled sequences), and for how long it then turns freely:

- In random quiet final states the rule accounts for 98%, 95%, 92% of the contribution at ages 2, 3, 4, for 81% at age 5 and 51% at age 6.
- $u_5 \approx 18\,(x_p - \Theta)_+$, where $(\cdot)_+$ replaces negative values by zero and $\Theta$ is the level above which unit 5 fires. $\Theta$ is not one named quantity. As a fraction of the runner-up of that time it has median 0.74 and lies between 0.45 and 0.85 in 80% of cases; each earlier firing raises it. With $\Theta = 0.75\,S_{p-1}$ put in, the rule misses single cases by 57% in the median.
- Such inputs carry 3.5% of the tape's variance in quiet final states.

So for these inputs the tape holds the age, as the power of the eigenvalues, and one amplitude, the height above $\Theta$.

### 6.4 The main part: a fitted table over the two ages

For the maximum and the runner-up there is no rule like (8). Their contributions do not add: the tape of a maximum and a runner-up together differs from the sum of the tapes of each alone by about its own size.

The best description found is a fit. With one pair of seven-number vectors $A$, $B$ for each of the 56 pairs of ages,

$$\frac{c}{M_t} \approx A(a_M, a_S) + B(a_M, a_S)\,\frac{S_t}{M_t} . \tag{9}$$

- Fitted on quiet states of steps 3 to 9, it explains 80% of the variance of $c/M_t$ on held-out states. No function of maximum and runner-up alone can explain more than 82% there (75% at the last step, row 4 of the table in section 3).
- Put in place of the real tape at a step from 3 to 9, with the run continued, it gives a final accuracy 0 to 0.9 points below the untouched network's. But 2–7% of the answers differ from the untouched network's.
- The accuracy flatters the table, because the table is filled in with the true ages: it turns some of the network's own errors right. A fairer test uses real tapes. The tape of another state with the same three ages $a_M$, $a_S$, $a_T$ changes 15% of the answers, and still 9% when $S_t/M_t$ and the lead of the runner-up over the third also agree within 0.05.
- With the third added (one fit per triple of ages, linear in $M_t$, $S_t$, $T_t$) the fit explains 86–92% of each tape mode's piece of the scores, and replacing the tape by it at step 6 or 8 changes 3–4% of final answers. Setting the tape to zero changes 57–79%.

So the real tape holds more than the table, in a form that has to match the rest of the state it sits with.

**When it was written.** Attribute each write $w_m$ of equation (6) to the input that caused it: the input of that step, or the input of the step before for the share of units 4, 5, 9. Of the variance of the old tape entries in quiet final states, 54% comes from writes at the arrival of the current maximum, 34% from the arrival of the current runner-up, and 9% from a displaced runner-up. The split depends on which of the two arrived first. What is written when a maximum arrives is how far it rose above the old maximum, which is the runner-up from then on.

## 7. What the tape does not hold

- **Old inputs that never competed.** With the contenders and the two newest inputs fixed, the other inputs account for 1.0% of the tape's variance.
- **The maximum's value.** A later input is compared with the maximum held by the rest ($f = 0.03$ in equation 5).
- **The scale.** $M_t$ cannot be read from the tape ($R^2 = 0.45$, against 1.00 from the rest).
- **A runner-up younger than two steps** (section 4.1).
- **The maximum's position, as an answer.** Exchange the tape between two states that differ only in the maximum's position: the hybrid names the donor's maximum in 1–2% of states. If a new maximum follows, so that the old maximum should be named, the hybrid names the recipient's old maximum in 43% of cases, the donor's in 18% and neither in 38%.

## 8. What is not established

1. **No formula for the main part.** Equation (9) is a table of 56 pairs of vectors. Two simpler forms were tried (one mark per top input; two marks that only turn with their eigenvalues) and lose 1 to 10 points of accuracy.
2. **Near ties.** No small set of quantities reproduces the tape well enough when runner-up and third are within $0.05\,M_t$ (17% of quiet final states). The network's own errors sit in what the descriptions leave out: take the quiet final states in which the largest old entry of the full score is not the runner-up's. If the tape part is replaced there by a fitted description (the fits of section 6.4) and the real rest is kept, the largest old entry is the same wrong one in only 3–12% of those states.
3. **A small runner-up.** The picture is weakest when the runner-up is small compared with the maximum. For $S_t/M_t < 0.15$ the contenders explain 90% of the tape's variance within that group, and their transplant changes 21% of answers.
4. **Whether each contender can be read back.** Section 3 shows that the tape depends on the contenders. Section 4 shows that the runner-up's age and, partly, the third's age can be read back. That the value and age of every contender can be read back is not shown. 28% of quiet states have four or more contenders, and the tape has seven numbers.
5. **The tape is not a passive store.** What is in the tape helps set the size of the next writes. When the tape's share of a unit's input is removed or taken from another sequence, the final answer changes in 19–25% of quiet final states for unit 5, 15–20% for units 1 and 8, 18–40% for units 0, 2, 3, 10–15, and under 2% for units 4, 6, 7.
6. **The four modes do not stand alone.** The readout through $U$ needs the rest's offset (section 6.2), and a transplant needs the two fast modes to go with the tape (section 3). No other choice of four modes does better at putting the runner-up's entry on top: these are the best of all 126.
7. **States that are not quiet.** One case was tested. In final states whose maximum is 0 or 1 steps old, where the runner-up is the maximum that was just overtaken, a transplanted tape moves the answer to the donor's runner-up in 66–68% of states and the recipient's is named in 1–2%. Before the overtaking, the old maximum's later entry depends mostly on the clock mode: setting the tape to zero beforehand changes 30% of those answers, and setting the clock coordinate to zero 88–90%.
8. **Input distribution.** Repeated on inputs uniform on $[-1, 1]$, with the same outcome: the transplant of the runner-up's position (83–93%), the linear decoding of its age (0.90), the contenders (99.5% of the variance), the ageing test (90%), and the failure of additive rules.
9. **Hybrid states.** In the transplants, 26–64% of hybrid states have a slightly negative entry, which the network itself cannot produce. Replacing negative values by zero changes the rates by at most 5 points and no conclusion.

## 9. How I know

Six investigations ran in parallel, each from a different direction. Each was then given to a second agent who recomputed its numbers with separate code and other random seeds, and tried to refute its reading. I recomputed the main numbers of the first two myself as well. Three further agents reviewed the first draft of this text: one compared every number with its source, one attacked the conclusions with new tests, one read for clarity.

| direction | used in sections | scripts | results, and the check of them (in `hide/notes/`) |
|---|---|---|---|
| decoding | 4, 6.1 | `hide/t1_decoding/` | `t1_A_decode.md`, `tv_A_decode.md`; mine: `hide/e39_tape_checks.py` |
| resampling | 3, 7 | `hide/t1_resampling/` | `t1_B_sufficiency.md`, `tv_B_sufficiency.md`; mine: `hide/e40_tape_resampling.py`, which makes the table of section 3 |
| following the writes | 6.1, 6.4, 8 | `hide/t1_writes/` | `t1_C_writes.md`, `tv_C_writes.md` |
| transplants | 5, 7 | `hide/t1_transplants/` | `t1_D_transplant.md`, `tv_D_transplant.md` |
| controlled sequences | 6.3, 6.4 | `hide/t1_dictionary/` | `t1_E_dictionary.md`, `tv_E_dictionary.md` |
| is the tape self-contained | 6.2, 8 | `hide/t1_selfcontained/` | `t1_F_unit.md`, `tv_F_unit.md` |
| review of this text | all | `hide/tr_numbers/`, `hide/tr_sceptic/` | `trev_numbers.md`, `trev_sceptic.md`, `trev_reader.md` |

All numbers of the investigations reproduced. These readings were changed by the checks and the review:

- "The tape stores the two ages and $S_t/M_t$ and nothing else" did not survive. Two real states with the same three quantities have tapes that differ by 0.6 of their length in the median, and exchanging them lowers the accuracy from 96% to 90%.
- "The tape stores the runner-up" became "the network's current choice of the runner-up": a transplanted tape carries the donor network's wrong choice where it has one (section 5).
- "The rest of the state does not hold the runner-up's age" was true for linear decoders only (section 4.1).
- "One quiet step multiplies the tape by its eigenvalues" is how the readout sees the tape, and holds for real steps only in the median (section 6.1).
- "The slope of the comparison is 72" is an average over states with a wide spread (section 6.2).
- "The rest of the state cancels the tape's trace of unimportant inputs" was a misreading. The cancellation is between the tape modes and the fast modes, for the newest inputs (section 3).
- "The thresholds that decide what is written do not come from the tape" did not survive (point 5 of section 8).
- A table like (9) looked as accurate as the real tape only because it is filled in with the true ages (section 6.4).
