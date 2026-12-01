"""Brute force against the lead's resample() of runner_pairs_one_age.py, target by target.

For every target (two values and ONE age; v9_lib.targets) natural states are drawn and those with exactly
the target's age and with its values within eps are kept.  They are compared with
  (1) resample() on a one-row state dictionary holding the exact target (K states; step t free);
  (2) the same with the step fixed, for every step t separately (brute-force states of that step);
  (3) resample() applied to the kept natural states themselves (K = 2 each): if resample is exact, the
      fresh states have the same distribution as the kept ones, with no tolerance effect at all.

Run:  python -B v9_brute.py normal 1000 > v9_brute_normal.txt      (1000 = millions of natural states)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402

EPS = {"normal": (0.05, 0.02, 0.01), "uniform": (0.025, 0.01, 0.005)}
fmt = lambda c, lo: " ".join(f"{v:.3f}" for v in c[lo:] / max(c.sum(), 1))


def flat(out):
    X, t = out
    return X.reshape(-1, 10), t.ravel()


def main(dist, millions, K=400_000, chunk=1_000_000, workers=10):
    from runner_pairs_one_age import resample                        # the lead's function under review
    from runner_given_four import y_final
    tgs, eps = L.targets(dist), EPS[dist]
    rng = np.random.default_rng(99)
    Xc, tc = L.natural(rng, 20_000, dist)
    print(f"own y against the lead's y_final on 20,000 natural states: largest difference {np.abs(L.y_of(Xc) - y_final(Xc)).max():.1e}")

    with Pool(workers) as pool:
        parts = pool.map(L.scan, [(70_000 + i, chunk, dist, tgs, eps[0]) for i in range(millions)], chunksize=1)
    print(f"######## inputs iid {dist}; {millions * chunk:,} natural states; tolerances {eps}; resample K = {K:,} ########")
    print("z = (mean of y, brute force - resample) / s.e.;  p = two-sample chi-square p-value for the counts of the step t,"
          " of the age that is NOT fixed, and of the three cases (below S_{t-1} / new runner-up / new maximum)")
    rows, zs, ps, fixed_bad = [], [], [], 0.0
    for j, tg in enumerate(tgs):
        X = np.concatenate([p[j][0] for p in parts]); t = np.concatenate([p[j][1] for p in parts])
        q = L.quantities(X, t)
        kM, kaM, kS, kaS = L.KEYS[tg["pair"]]
        dev = np.maximum(np.abs(q[kM] - tg["vmax"]), np.abs(q[kS] - tg["vrun"]))
        res = [L.summary(*flat(resample(rng, L.one_row(tg, v, dist), K, tg["pair"], dist, tg["which"], False)), tg) for v in (0, 1)]
        for r in res:                                                # the fixed quantities of the fresh states
            fixed_bad = max(fixed_bad, np.abs(r["q"][kM] - tg["vmax"]).max(), np.abs(r["q"][kS] - tg["vrun"]).max(),
                            np.abs(L.fixed_age(r["q"], tg) - tg["age"]).max(), float(((r["q"]["S"] == r["q"]["Mp"]) != bool(tg["equal"])).any()
                                                                                    if tg["pair"] == "M_{t-1}, S_t" else 0))
        print(f"\n=== {tg['pair']} | {L.name(tg)} ===")
        print(f"  resample, two fillings of the quantities that are not fixed: mean y {res[0]['mean']:.4f} / {res[1]['mean']:.4f} "
              f"(z {L.z_mean(res[0], res[1]):+.2f}), sd {res[0]['sd']:.4f} / {res[1]['sd']:.4f}, p(t) {L.chi_p(res[0]['t'], res[1]['t']):.3f}, "
              f"p(free age) {L.chi_p(res[0]['age'], res[1]['age']):.3f}, p(case) {L.chi_p(res[0]['case'], res[1]['case']):.3f}")
        r = res[0]
        print(f"  resample: P(t = 2..9)        {fmt(r['t'], 2)}\n  resample: P(free age = 0..9) {fmt(r['age'], 0)}\n  resample: case shares        {fmt(r['case'], 0)}")
        for e in eps:
            m = dev < e
            b = L.summary(X[m], t[m], tg)
            z, p = L.z_mean(b, r), [L.chi_p(b[k], r[k]) for k in ("t", "age", "case")]
            if e == eps[1]:
                zs.append(z); ps += p
            rows.append(f"| {tg['pair']} | {L.name(tg)} | {e} | {b['n']:,} | {b['mean']:.4f} | {r['mean']:.4f} | {z:+.2f} | {b['sd']:.4f} | {r['sd']:.4f} | "
                        + " | ".join(f"{v:.3f}" for v in p) + " |")
            print(f"  brute eps {e}: n {b['n']:,}\n     P(t = 2..9)        {fmt(b['t'], 2)}\n     P(free age = 0..9) {fmt(b['age'], 0)}\n     case shares        {fmt(b['case'], 0)}")

        # (2) the step fixed: per step, brute force (middle tolerance) against resample with fix_t
        m = dev < eps[1]; zt, pt, sdr, used = [], [], [], []
        for step in range(max(2, tg["age"]), 10):
            mt = m & (t == step)
            if mt.sum() < 300:
                continue
            b = L.summary(X[mt], t[mt], tg)
            rr = [L.summary(*flat(resample(rng, L.one_row(tg, v, dist, step), 100_000, tg["pair"], dist, tg["which"], True)), tg) for v in (0, 1)]
            assert (rr[0]["q"]["t"] == step).all() and (rr[1]["q"]["t"] == step).all()
            zt += [L.z_mean(b, rr[0]), L.z_mean(rr[0], rr[1])]; sdr.append(b["sd"] / rr[0]["sd"]); used.append(step)
            pt += [L.chi_p(b["age"], rr[0]["age"]), L.chi_p(b["case"], rr[0]["case"])]
            print(f"  t fixed = {step}: brute n {b['n']:,}, mean y {b['mean']:.4f} against {rr[0]['mean']:.4f} / {rr[1]['mean']:.4f} (z {zt[-2]:+.2f}; two fillings z {zt[-1]:+.2f}), "
                  f"sd {b['sd']:.4f} against {rr[0]['sd']:.4f}, p(free age) {pt[-2]:.3f}, p(case) {pt[-1]:.3f}")
        pt = np.array(pt)[~np.isnan(pt)]
        rows.append(f"| {tg['pair']} | {L.name(tg)}, t fixed: steps {used} | {eps[1]} | | | | max abs z {np.abs(zt).max():.2f} | sd ratio {min(sdr):.3f}..{max(sdr):.3f} | "
                    f"| | smallest p {pt.min() if len(pt) else np.nan:.3f} of {len(pt)} | |")
        zs += zt; ps += list(pt)

        # (3) resample seeded with the kept natural states (largest tolerance): exact test
        n3 = min(len(t), 100_000)
        s = {k: v[:n3] for k, v in q.items()}
        nat = L.summary(X[:n3], t[:n3], tg)
        for fix_t in (False, True):
            Xr, tr = resample(rng, s, 2, tg["pair"], dist, tg["which"], fix_t)
            fr = L.summary(*flat((Xr, tr)), tg)
            d1 = fr["y"].reshape(n3, 2).mean(1) - nat["y"]; d2 = (fr["y"] ** 2).reshape(n3, 2).mean(1) - nat["y"] ** 2
            z1, z2 = (d.mean() / (d.std() / np.sqrt(n3)) for d in (d1, d2))
            moved = max(np.abs(fr["q"][k].reshape(n3, 2) - s[k][:, None]).max() for k in (kM, kS, kaM if tg["which"] == "M" else kaS) + (("t",) if fix_t else ()))
            fixed_bad = max(fixed_bad, moved)
            p = [L.chi_p(nat[k], fr[k]) for k in ("t", "age", "case")]
            zs += [z1, z2]; ps += [v for v in p if not np.isnan(v)]
            rows.append(f"| {tg['pair']} | {L.name(tg)}, seeded{', t fixed' if fix_t else ''} | {eps[0]} | {n3:,} | {nat['mean']:.4f} | {fr['mean']:.4f} | {z1:+.2f} (y), {z2:+.2f} (y^2) | "
                        f"{nat['sd']:.4f} | {fr['sd']:.4f} | " + " | ".join(f"{v:.3f}" for v in p) + " |")

    print("\n\n######## table ########")
    print("| pair | target | eps | n brute | mean y, brute | mean y, resample | z | sd y, brute | sd y, resample | p(t) | p(free age) | p(case) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    zs, ps = np.abs(zs), np.array(ps); ps = ps[~np.isnan(ps)]
    print(f"\nsummary (middle tolerance, the t-fixed lines and the seeded lines): {len(zs)} z values, {np.sum(zs > 2)} above 2, {np.sum(zs > 3)} above 3 "
          f"(by chance {0.0455 * len(zs):.1f}, {0.0027 * len(zs):.1f}), largest {zs.max():.2f}; {len(ps)} chi-square p-values, {np.sum(ps < 0.01)} below 0.01 "
          f"(by chance {0.01 * len(ps):.1f}), smallest {ps.min():.2e} (Bonferroni 5% level: {0.05 / len(ps):.1e})")
    print(f"largest deviation of a fixed quantity among all fresh states (values, fixed age, t when fixed, equality S_t = M_(t-1)): {fixed_bad:.1e}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
