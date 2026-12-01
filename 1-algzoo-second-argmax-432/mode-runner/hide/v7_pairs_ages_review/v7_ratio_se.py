"""Standard error of the lead's ratio column: mean over groups (pair's runner-up value > 0) of Var(y / M_t within the group),
divided by Var(y / M_t) over the natural states with that value > 0.  The lead prints no s.e. for it.

Run:  python -B v7_ratio_se.py normal > v7_ratio_se_normal.txt      (about 1 min)
"""
import sys

import numpy as np

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

sys.path.insert(0, str(L.HERE.parent))
import runner_pairs_ages as lead                                      # noqa: E402


def main(dist, n=100_000, K=16, seed=77, block=25_000):
    rng = np.random.default_rng(seed)
    X, t = L.natural(rng, 4_000_000, dist)
    nat = L.desc(X, t); nat["y"] = L.y_age(X)
    s = {k: a[:n] for k, a in nat.items()}
    print(f"inputs iid {dist}; {n:,} groups of K = {K}")
    print("| pair | also fixed | ratio: variance left | s.e. (numerator only) | share of the numerator from the 1% of groups with the largest variance | numerator | denominator (4M states) | denominator on four quarters |")
    print("|---|---|---|---|---|---|---|---|")
    for pair, (kM, kaM, kS, kaS) in L.PAIRS.items():
        big = nat[kS] > 0
        r = nat["y"][big] / nat["M"][big]
        for fix_t in (False, True):
            vr = []
            for i in range(0, n, block):
                sb = {k: a[i:i + block] for k, a in s.items()}
                Xf, tf = lead.resample(rng, sb, K, pair, dist, fix_t)
                d = L.desc(Xf.reshape(-1, 10), tf.ravel()); y = L.y_age(Xf.reshape(-1, 10))
                vr.append((y / d["M"]).reshape(tf.shape).var(1, ddof=1))
            vr = np.concatenate(vr)[s[kS] > 0]
            top = np.sort(vr)[::-1][:len(vr) // 100].sum() / vr.sum()
            print(f"| {pair} | {'ages and t' if fix_t else 'ages'} | {vr.mean() / r.var():.4f} | {vr.std() / np.sqrt(len(vr)) / r.var():.4f} | {top:.3f} | {vr.mean():.4f} | {r.var():.4f} | "
                  + " ".join(f"{a.var():.3f}" for a in np.array_split(r, 4)) + " |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
