"""Runner, 2026-12-30. Runner-up or third?  Is a mistake the difference of two separate errors, one per input, each depending only on that input and the maximum?
Run the network on (M, S, zeros) and on (M, T, zeros), each at the real places: remembered values g_S and g_T (against the newest place, input units, relative to M).  Prediction: the third is named if g_T > g_S.
Compared with: the network on the top three alone;  an average error per (age, maximum's age) read off natural states of another sample (a table);  no error at all plus noise of the same size.
Only sequences in which the network names S or T, both old (at least one step old) and S > 0.
Guess: the two separate runs reproduce at least 80% of what the top three alone reproduce.   Output: runner_mistakes_pairs.txt"""
import numpy as np

from runner_mist_common import HERE, data, keep, run, val

rng = np.random.default_rng(5)
X, od, srt, h, bad = data(2303); R = np.arange(len(X)); m, s, t = od[:, 0], od[:, 1], od[:, 2]; S, T = srt[:, 1], srt[:, 2]
real = val(h, s) - val(h, t); top3 = run(keep(X, od, (0, 1, 2))); d3 = val(top3, s) - val(top3, t); gs, gt = val(run(keep(X, od, (0, 1))), s), val(run(keep(X, od, (0, 2))), t); x9low = X[:, 9] * (m != 9); d2 = gs - gt
X2, od2, srt2, h2, _ = data(2304); tab = np.zeros((10, 10, 3)); m2 = od2[:, 0]                                                                       # table: error = c0 + c1 (M - x), per (place of x, place of max)
xs = np.concatenate([srt2[:, 1], srt2[:, 2]]); ps = np.concatenate([od2[:, 1], od2[:, 2]]); ms = np.concatenate([m2, m2]); er = np.concatenate([val(h2, od2[:, 1]) + np.where(m2 != 9, X2[:, 9], 0) - srt2[:, 1], val(h2, od2[:, 2]) + np.where(m2 != 9, X2[:, 9], 0) - srt2[:, 2]])
near = np.concatenate([srt2[:, 1] - srt2[:, 2]] * 2) < .15
for i in range(9):
    for j in range(10):
        k = (ps == i) & (ms == j) & near
        if k.sum() > 30:
            A = np.stack([np.ones(k.sum()), 1 - xs[k]], 1); tab[i, j, :2] = np.linalg.lstsq(A, er[k], rcond=None)[0]; tab[i, j, 2] = (er[k] - A @ tab[i, j, :2]).std()
dt = (S + tab[s, m, 0] + tab[s, m, 1] * (1 - S)) - (T + tab[t, m, 0] + tab[t, m, 1] * (1 - T)); c = S - T < .15; e = real - (S - T); lines = [f"{len(X):,} sequences (S > 0.1 M, S and T old and positive, network names one of them); third named in {bad.mean():.4f}",
        f"where S - T < 0.15 M: error of the difference, (g_S - g_T) - (S - T): mean {e[c].mean():+.3f}, sd {e[c].std():.3f} M", "", f"{'prediction from':44s} {'mistakes found':>14s} {'false alarms':>12s} {'accuracy it predicts':>20s} {'variance of the error left':>27s}"]
def show(nm, d):
    pr = d < 0; lines.append(f"{nm:44s} {np.mean(pr[bad]):14.3f} {np.mean(~bad[pr]):12.3f} {1 - pr.mean():20.4f} {np.mean((real - d)[c] ** 2) / np.mean(e[c] ** 2):27.3f}")
show("the network itself", real); show("top three alone, rest 0", d3); show("two separate runs: (M, S) and (M, T)", d2); show("table by age and maximum's age (linear)", dt); show("noise of the same size (sd above)", S - T + rng.normal(0, e[c].std(), len(S)))
txt = "\n".join(lines); print(txt); (HERE / "runner_mistakes_pairs.txt").write_text(txt + "\n", encoding="utf-8"); np.save(HERE / "runner_mistakes_pairs_table.npy", tab)
