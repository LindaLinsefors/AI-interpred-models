# What happens when one neuron's ReLU is removed

For each neuron $n$ in turn, the network is run with that one neuron linearised: its activation is its pre-activation, with no ReLU,

$$h_t[n] = w_n\,x_t + W[n, :]\,h_{t-1}, \tag{1}$$

while every other neuron keeps $h_t[m] = \mathrm{ReLU}(w_m\,x_t + W[m, :]\,h_{t-1})$. The answer is $\arg\max(U h_9)$, as usual, and it is right if it is the position of the second-largest input.

**Definitions.**
- **Accuracy**: share of right answers at $t = 9$, over $2^{20}$ sequences of independent $\mathcal N(0,1)$ inputs. The untouched network has 0.953.
- **Negative**: share of steps $t = 0..9$ at which the neuron's pre-activation is below 0 in the untouched network. Only on these steps does linearising the neuron change anything.
- **New error**: a sequence the untouched network gets right and the linearised one gets wrong. Its share of all sequences is given in brackets in the last column.
- **Near tie**: $(S - T)/M < 0.05$, where $M$, $S$ and $T$ are the three largest inputs. 16% of all sequences are near ties.
- $a_M$ is the age of the maximum: the number of steps since it arrived.

<!-- markdownlint-disable MD033 -->
<table>
<tr><th>neuron</th><th>group</th><th>accuracy</th><th>negative</th><th>type of error</th></tr>
<tr><td>1</td><td>comparator</td><td style="background:rgb(250,201,150);color:#111">0.402</td><td style="background:rgb(221,207,240);color:#111">27%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>6</td><td>comparator</td><td style="background:rgb(250,190,150);color:#111">0.360</td><td style="background:rgb(220,206,240);color:#111">28%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>7</td><td>comparator</td><td style="background:rgb(250,189,150);color:#111">0.356</td><td style="background:rgb(226,214,243);color:#111">23%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>8</td><td>comparator</td><td style="background:rgb(250,183,150);color:#111">0.333</td><td style="background:rgb(216,199,238);color:#111">32%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>4</td><td>pulse</td><td style="background:rgb(250,120,150);color:#111">0.080</td><td style="background:rgb(160,120,215);color:#111">77%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>5</td><td>pulse</td><td style="background:rgb(243,230,150);color:#111">0.547</td><td style="background:rgb(182,151,224);color:#111">59%</td><td>(42%) spread over all kinds: the maximum (39%), the third largest (26%), older inputs outside the top three (30%). No clear pattern by age.</td></tr>
<tr><td>9</td><td>pulse</td><td style="background:rgb(250,120,150);color:#111">0.081</td><td style="background:rgb(163,125,216);color:#111">74%</td><td>not catalogued (accuracy below 50%)</td></tr>
<tr><td>0</td><td>wave</td><td style="background:rgb(193,230,150);color:#111">0.763</td><td style="background:rgb(224,211,242);color:#111">25%</td><td>(20% of sequences) names the maximum (71%) or the third largest (20%). Error rate about 0.5 when a<sub>M</sub> = 2–4, about 0.1 otherwise. Its pre-activation is negative at the last step in 99% of sequences with a<sub>M</sub> = 2, and almost never at other ages.</td></tr>
<tr><td>2</td><td>wave</td><td style="background:rgb(150,230,150);color:#111">0.953</td><td style="background:rgb(242,236,249);color:#111">10%</td><td>none: 0.02% of answers change, and as many are fixed as broken. It is negative mostly at the first step, or while every input so far is negative.</td></tr>
<tr><td>3</td><td>wave</td><td style="background:rgb(152,230,150);color:#111">0.943</td><td style="background:rgb(226,213,242);color:#111">23%</td><td>(1.5%) the third largest (61%) or the maximum (30%); half are near ties.</td></tr>
<tr><td>10</td><td>wave</td><td style="background:rgb(151,230,150);color:#111">0.945</td><td style="background:rgb(240,234,249);color:#111">12%</td><td>(1.3%) the maximum (53%) or the third largest (42%); half are near ties. Mostly when a<sub>M</sub> ≥ 6: negative at the last step in 95% of sequences with a<sub>M</sub> = 6.</td></tr>
<tr><td>11</td><td>wave</td><td style="background:rgb(150,230,150);color:#111">0.950</td><td style="background:rgb(239,233,248);color:#111">12%</td><td>(0.7%) the third largest (67%) or the maximum (24%); two thirds are near ties. Mostly when a<sub>M</sub> = 5–8: negative at the last step in 97% of sequences with a<sub>M</sub> = 5.</td></tr>
<tr><td>12</td><td>wave</td><td style="background:rgb(150,230,150);color:#111">0.953</td><td style="background:rgb(242,237,249);color:#111">10%</td><td>(0.2%) mostly the third largest (59%); 57% are near ties.</td></tr>
<tr><td>13</td><td>wave</td><td style="background:rgb(150,230,150);color:#111">0.953</td><td style="background:rgb(243,238,250);color:#111">10%</td><td>(0.05%) mostly the third largest (62%).</td></tr>
<tr><td>14</td><td>wave</td><td style="background:rgb(150,230,150);color:#111">0.950</td><td style="background:rgb(237,230,247);color:#111">14%</td><td>(0.7%) the third largest (68%) or the maximum (14%); 47% are near ties.</td></tr>
<tr><td>15</td><td>wave</td><td style="background:rgb(166,230,150);color:#111">0.881</td><td style="background:rgb(221,207,240);color:#111">27%</td><td>(8.2%) the third largest (50%) or the maximum (35%); 34% are near ties. More often when the runner-up or the maximum is 7–8 steps old (up to 14% of sequences).</td></tr>
</table>
<!-- markdownlint-enable MD033 -->

*Table 1. One neuron linearised at a time, in the order of `plots/weights_grouped.png`. Colours: accuracy from red (lowest) to green (the untouched network's 0.953); negative from white (0) to purple (the largest, 77%). In the last column, percentages in brackets are shares of all sequences; the others are shares of that neuron's new errors.*

- On uniform inputs on $(-1, 1)$, the training distribution, the accuracies are within 0.05 of these (untouched: 0.938).
- Neurons 0, 10 and 11 are negative at the last step at one particular age of the maximum: 2, 6 and 5. These are the "near zero at maximum ages 2, 5, 6" neurons of `mechanistic-report/report_v2.md` (section 8.1). Without their ReLU the network mostly names the maximum or the third largest.
- The other wave neurons mostly sharpen close calls: most of their new errors are near ties between the runner-up and the third largest.

**Checks.** One seed per measurement, and my scripts only; nobody else has checked them. Accuracy: `hide/relu_identity.py` (output `relu_identity.txt`); `hide/make_table.py` writes table 1 from it. Errors: `hide/relu_identity_mistakes.py` (output `relu_identity_mistakes.txt`, which also has the error rates for every $a_M$ and $a_S$).
