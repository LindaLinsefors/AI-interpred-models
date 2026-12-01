"""The lead's table once more, with the reviewer's natural states, quantities, y and estimator (only resample() is the lead's),
and a look at the ratio column: how heavy are the tails of y / M_t?

Run:  python -B v7_table.py normal > v7_table_normal.txt       (about 2 min)
"""
import sys

import numpy as np

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

sys.path.insert(0, str(L.HERE.parent))
import runner_pairs_ages as lead                                      # noqa: E402


def main(dist, n=100_000, K=16, seed=2024, block=25_000):
    rng = np.random.default_rng(seed)
    X, t = L.natural(rng, 4_000_000, dist)
    nat = L.desc(X, t); nat["y"] = L.y_age(X)
    s = {k: a[:n] for k, a in nat.items()}
    print(f"inputs iid {dist}: reviewer's states; {n:,} groups of K = {K}; Var(y) = {nat['y'].var():.4f}")
    print("| pair | also fixed | V | s.e. | by case: below, new runner-up, new maximum | ratio: variance left (lead's definition) | same with groups and states of M_t > 0.3 only "
          "| largest change of a fixed quantity | z of (group mean of y - own y) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for pair, (kM, kaM, kS, kaS) in L.PAIRS.items():
        big = nat[kS] > 0
        ratio = nat["y"][big] / nat["M"][big]
        big3 = big & (nat["M"] > 0.3)
        for fix_t in (False, True):
            v, vr, dy, moved = [], [], [], 0.0
            for i in range(0, n, block):
                sb = {k: a[i:i + block] for k, a in s.items()}
                Xf, tf = lead.resample(rng, sb, K, pair, dist, fix_t)
                d = L.desc(Xf.reshape(-1, 10), tf.ravel()); y = L.y_age(Xf.reshape(-1, 10)).reshape(tf.shape)
                dy.append(y.mean(1) - sb["y"])
                v.append(y.var(1, ddof=1)); vr.append((y / d["M"].reshape(tf.shape)).var(1, ddof=1))
                for key in (kM, kaM, kS, kaS) + (("t",) if fix_t else ()):
                    moved = max(moved, np.abs(d[key].reshape(tf.shape) - sb[key][:, None]).max())
            v, vr, dy = np.concatenate(v), np.concatenate(vr), np.concatenate(dy)
            pos = s[kS] > 0
            # M_t > 0.3 is a function of the fixed quantities only when M_t is one of them (first two pairs)
            pos3 = pos & (s["M"] > 0.3)
            r3 = f"{vr[pos3].mean() / (nat['y'][big3] / nat['M'][big3]).var():.4f}" if kM == "M" else "(M_t not fixed)"
            print(f"| {pair} | {'ages and t' if fix_t else 'ages'} | {v.mean():.4f} | {v.std() / np.sqrt(n):.4f} | "
                  + " ".join(f"{v[s['case'] == c].mean():.3f}" for c in range(3))
                  + f" | {vr[pos].mean() / ratio.var():.4f} ({ratio.var():.3f}) | {r3} | {moved:.1e} | {dy.mean() / (dy.std() / np.sqrt(n)):+.2f} |", flush=True)

    print("\nTails of the ratio y / M_t (natural states with S_t > 0, then with S_{t-1} > 0):")
    for kS in ("S", "Sp"):
        big = nat[kS] > 0
        r, M = nat["y"][big] / nat["M"][big], nat["M"][big]
        c = (r - r.mean()) ** 2
        srt = np.sort(c)[::-1]
        print(f"  {kS} > 0: {big.sum():,} states, variance {r.var():.4f}; share of the variance from the 0.01% / 0.1% / 1% most extreme states: "
              f"{srt[:len(c) // 10000].sum() / c.sum():.3f} / {srt[:len(c) // 1000].sum() / c.sum():.3f} / {srt[:len(c) // 100].sum() / c.sum():.3f}; "
              f"largest abs ratio {np.abs(r).max():.1f}; variance in four quarters of the states: "
              + " ".join(f"{a.var():.3f}" for a in np.array_split(r, 4))
              + "; variance where M_t < 0.1 / 0.1..0.3 / > 0.3: " + " / ".join(f"{r[g].var():.2f} ({g.mean():.4f} of states)" for g in (M < 0.1, (M >= 0.1) & (M < 0.3), M >= 0.3)))


if __name__ == "__main__":
    main(sys.argv[1])
