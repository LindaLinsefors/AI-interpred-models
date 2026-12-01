# Modes of the resting map

The network is

$$h_t = \mathrm{ReLU}(w\,x_t + W h_{t-1}),\qquad h_{-1} = 0,\qquad \text{logits} = U h_9 ,$$

with $w = W_{ih}$ (16 numbers), $W = W_{hh}$ ($16\times16$) and $U = W_{out}$ ($10\times16$).

## Mode coordinates

Copied unchanged from section 2 of [`mechanistic-report/report.md`](../mechanistic-report/report.md). In it, $w_4 = 10.157$ is the input weight of unit 4, $\theta_4$ is the threshold of unit 4 ($h_t[4] = w_4\,[x_t - \theta_4(t)]_+$), and "section 4.3" is a section of that report.

**Mode coordinates.** Let $o$ be the 13 non-pulse units and $A = W[o,o]$, the *resting map*: the exact one-step map of these units when all 13 are on and units 4, 5, 9 are off. Let $A\,r_m = \lambda_m r_m$, and let $\ell_m$ be the dual vectors, $\ell_m^\top r_{m'} = \delta_{mm'}$. The coordinate of mode $m$ is

$$\zeta_m(t) = \ell_m^\top h_t[o] .$$

It is defined in every state, whatever the gates, and $h_t[o] = \sum_{\text{real } m} \zeta_m r_m + \sum_{\text{pairs}} 2\,\mathrm{Re}(\zeta_m r_m)$. This is your $c_m = \ell_m^\dagger h$ in another normalisation: here $\ell_m^\top W[o,4] = 1$ for every $m$, so a pulse of unit 4 adds its size to every coordinate one step later. I quote coordinates in units of $w_4 = 10.157$, which is the coordinate that one unit of input excess over $\theta_4$ produces.

| mode | eigenvalue $\lambda_m$ | your name |
|---|---|---|
| level | 1.0099 | max level |
| runner | 0.9735 | runner-up level |
| clock | $0.951\,e^{\pm i\,42.75°}$ | main clock |
| second harmonic | $0.937\,e^{\pm i\,83.28°}$ | harmonic |
| alternating | $-0.928$ | alternating mode |
| third harmonic | $0.837\,e^{\pm i\,124.78°}$ | harmonic |
| short clock | $0.735\,e^{\pm i\,42.99°}$ | short-lived clock |
| transient | 0.231 | fast decay |
| echo | 0.001 | null |

I write $z = \zeta_{\text{clock}}$ (the member of the pair with the positive angle). $z$ is not an orthogonal projection onto a plane: $\ell_{\text{clock}}$ sits mostly on the comparators, while $r_{\text{clock}}$ is spread over all 13 units. The *clock pattern* is the 13-vector $2\,\mathrm{Re}(z\,r_{\text{clock}})$. Its *comparators' share* is its entries on units 1, 6, 7, 8, and its *wave units' share* the other nine. "Clock mode times $f$" means $h[o] \to h[o] - (1 - f)\,2\,\mathrm{Re}(z\,r_{\text{clock}})$; removing a share subtracts only those entries.

The resting gate pattern itself holds in only 10% of states (section 4.3). The coordinates are used as a basis in every state, and the laws stated for them below are measured on all states.

## What each mode puts on the logits

For each mode $m$, the figure shows two vectors of length 10 against their index (the row of $U$):

- solid: $U[:,o]\,r_m$,
- dotted: $U[:,o]\,W_{hh}[o,o]\,r_m = \lambda_m\,U[:,o]\,r_m$.

The $r_m$ are normalised as above ($\ell_m^\top W[o,4] = 1$). For a complex pair, $r_m$ is the member whose eigenvalue has the positive angle, and the real and imaginary parts are drawn in different colours. The y-axes differ between panels.

![U r_m and U A r_m for the nine modes](mode_readouts.png)

The same figure with the last index (9) left out, so that the y-axes are set by indices 0–8:

![U r_m and U A r_m for the nine modes, indices 0–8](mode_readouts_no9.png)

Script for both: `hide/plot_mode_readouts.py`.

## Size of each mode's piece over inputs

Let $p_m(h)$ be the part of the state $h[o]$ that belongs to mode $m$: $p_m(h) = \zeta_m r_m$ for a real mode and $2\,\mathrm{Re}(\zeta_m r_m)$ for a complex pair, with $\zeta_m = \ell_m^\top h[o]$. The figure shows, for each mode, the histogram of the Euclidean norm of the 10-vector

$$U[:,o]\,W_{hh}[o,o]\,p_m(h_9)$$

over 200,000 input sequences, iid $\mathcal N(0,1)$, with $h_9$ the final state. Blue is the norm over all ten indices 0–9, orange the norm of the same vector with index 9 left out (indices 0–8). The dashed lines are the medians. Each x-axis ends at the 99.5% quantile of the blue norm, and the x-axes differ between panels.

![Histograms of the norm of U A p_m(h_9)](mode_norm_hist.png)

Script: `hide/plot_mode_norm_hist.py`.

## Distribution of the mode coordinates at the last step

The figure shows the distribution of $\zeta_m(9)\,\|r_m\|$, with $\zeta_m(9) = \ell_m^\top h_9[o]$ and $\|r_m\|$ the Euclidean length of the eigenvector, over 1,000,000 input sequences, iid $\mathcal N(0,1)$. The product does not depend on how $r_m$ is scaled (up to a sign for a real mode and a rotation of the plane for a complex pair). For a real mode, $|\zeta_m|\,\|r_m\| = \|\zeta_m r_m\|$ is the length of the mode's part of the state. For a complex pair that part is $2\,\mathrm{Re}(\zeta_m r_m)$, whose length is at most $2\,|\zeta_m|\,\|r_m\|$ and varies with the phase of $\zeta_m$.

The lengths $\|r_m\|$ in the normalisation above ($\ell_m^\top W[o,4] = 1$) are: level 4.40, runner 0.34, clock 1.97, second harmonic 1.04, alternating 0.45, third harmonic 1.14, short clock 1.71, transient 4.22, echo 0.15.

- Real modes: a histogram. The x-axis runs from the 0.5% to the 99.5% quantile.
- Complex pairs: a heat map of the number of inputs over the complex plane (real and imaginary part of $\zeta_m\,\|r_m\|$), with a logarithmic colour scale. The square shown reaches the 99% quantile of $|\zeta_m|\,\|r_m\|$; white cells hold no input.

![Distributions of the mode coordinates at t = 9](zeta_hist.png)

Script: `hide/plot_zeta_hist.py`.
