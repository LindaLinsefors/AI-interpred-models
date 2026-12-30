"""Runner, 2026-12-30. Near ties between runner-up and third: error of the difference e = (g_S - g_T) - (S - T), units of M.  Remembered value = ceiling - deficit, two waves of about 0.3 M that must cancel.
Prediction if mistakes are imperfect cancellation of the two waves: (1) the size of e grows in proportion to the lead M - S and goes to zero without a lead; (2) so at the same S - T, mistakes are more frequent the further the maximum is ahead;
(3) e is larger where the two places sit at different heights of the ceiling: rms(e) grows with |C_S - C_T|.
Rival: e is a fixed blur of 0.03 to 0.06 M whatever the lead.   Output: runner_mistakes_lead.txt"""
import numpy as np

from runner_mist_common import E, HERE, W, data, run, val, w

C4 = [1, 6, 7, 8]; REST = [n for n in range(16) if n not in C4]; X, od, srt, h, bad = data(2307, 1_500_000); m, s, t = od.T[:3]; S, T = srt[:, 1], srt[:, 2]; e = val(h, s) - val(h, t) - (S - T); old = (np.maximum(s, t) <= 7) & (m <= 7) & (X[:, 9] < .5 * S)
part = lambda q, n: (h[:, n] * E[q][:, n]).sum(1); CS, CT = part(s, C4), part(t, C4); DS, DT = -part(s, REST), -part(t, REST)
k = old & (S - T < .1); lines = [f"{k.sum():,} near ties (S - T < 0.1 M), all three at least two steps old, last input below 0.5 S", f"sd of C_S - C_T {(CS - CT)[k].std():.3f} M, of D_S - D_T {(DS - DT)[k].std():.3f} M, of their difference minus (S - T) {e[k].std():.3f} M;  correlation of the two differences {np.corrcoef((CS - CT)[k], (DS - DT)[k])[0, 1]:.3f}", "",
         f"{'lead M - S':>12s} {'n':>8s} {'sd of e':>8s} {'sd / lead':>9s} {'mean e':>7s} | {'wrong, S-T < 0.02':>18s} {'0.02 to 0.05':>13s} {'0.05 to 0.1':>12s} | same gap in units of the lead: {'<0.05':>7s} {'0.05-0.1':>9s} {'0.1-0.2':>8s}"]
for lo, hi in zip((0, .05, .1, .2, .3, .4, .5, .6, .7, .8), (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9)):
    b = k & (1 - S >= lo) & (1 - S < hi); L = (1 - S)[b].mean(); q = lambda a, c: bad[b & (S - T >= a) & (S - T < c)].mean(); gap = lambda a, c: old & (1 - S >= lo) & (1 - S < hi) & (S - T >= a * (1 - S)) & (S - T < c * (1 - S)); r = lambda a, c: bad[gap(a, c)].mean() if gap(a, c).sum() > 50 else np.nan
    lines.append(f"{lo:5.2f} - {hi:4.2f} {b.sum():8,} {e[b].std():8.3f} {e[b].std() / L:9.2f} {e[b].mean():+7.3f} | {q(0, .02):18.3f} {q(.02, .05):13.3f} {q(.05, .1):12.3f} | {'':31s}{r(0, .05):7.3f} {r(.05, .1):9.3f} {r(.1, .2):8.3f}")
lines += ["", "e / lead by how different the ceiling is at the two places (lead > 0.2)"]; z = np.abs(CS - CT) / (1 - S); kk = k & (1 - S > .2)
for lo, hi in ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, 4)):
    b = kk & (z >= lo) & (z < hi); lines.append(f"   |C_S - C_T| / lead {lo:4.2f} - {hi:4.2f}  n {b.sum():7,}   rms e / lead {np.sqrt(np.mean((e / (1 - S))[b] ** 2)):.3f}   wrong at S - T < 0.05 M: {bad[b & (S - T < .05)].mean():.3f}")
txt = "\n".join(lines); print(txt); (HERE / "runner_mistakes_lead.txt").write_text(txt + "\n", encoding="utf-8")
