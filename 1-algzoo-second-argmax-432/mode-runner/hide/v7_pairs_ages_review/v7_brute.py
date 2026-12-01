"""Brute-force test of the lead's runner_pairs_ages.resample().

For each target (a pair of values and the ages of its two inputs) natural states are drawn, and those with exactly
the target ages and both values within delta of the target are kept.  They are compared with
  (one row)  resample() called on a one-row dictionary that holds the target, what it implies, and garbage elsewhere;
  (matched)  resample() called on the kept natural states themselves (exact for any delta, but blind to leaks).

Run:  python -B v7_brute.py normal 420 [seed] > v7_brute_normal.txt      (420 = millions of natural states; 2 min)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

T = lambda name, pair, vM, aM, vS, aS: dict(name=name, pair=pair, vM=vM, aM=aM, vS=vS, aS=aS)
A, B, C, D = "M_t, S_t", "M_t, S_{t-1}", "M_{t-1}, S_t", "M_{t-1}, S_{t-1}"
TARGETS = {
    "normal": [T("A1 both old", A, 1.2, 3, 0.6, 1), T("A2 new maximum", A, 1.0, 0, 0.3, 2), T("A3 new runner-up", A, 1.5, 2, 0.9, 0),
               T("B1 M_t age 0", B, 1.3, 0, 0.4, 2), T("B2 M_t age 0", B, 1.0, 0, 0.0, 1), T("B5 M_t age 0, high S'", B, 1.6, 0, 1.0, 1),
               T("B3 M_t old", B, 1.3, 2, 0.5, 4), T("B4 M_t old", B, 1.0, 1, 0.2, 3),
               T("C1 S_t = M' (new maximum)", C, 0.8, 2, 0.8, 2), T("C2 S_t = x_t", C, 1.2, 3, 0.5, 0), T("C3 S_t old", C, 1.2, 1, 0.5, 4),
               T("D1", D, 1.2, 1, 0.8, 2), T("D2", D, 0.9, 4, 0.3, 2)],
    "uniform": [T("uA new runner-up", A, 0.6, 2, 0.2, 0), T("uB1 M_t age 0", B, 0.7, 0, 0.3, 1), T("uB2 M_t old", B, 0.6, 3, 0.1, 1),
                T("uC1 S_t = M' (new maximum)", C, 0.4, 2, 0.4, 2), T("uC2 S_t old, at the kink S_t = 0", C, 0.6, 1, 0.0, 3), T("uC3 S_t old", C, 0.6, 1, 0.2, 3), T("uD", D, 0.5, 2, 0.1, 3)],
}
DELTA = {"normal": 0.05, "uniform": 0.04}
CAP = 400_000                                                         # kept natural states per target and worker


def worker(args):
    seed, n_chunks, chunk, dist = args
    rng, keep = np.random.default_rng(seed), [[] for _ in TARGETS[dist]]
    count = np.zeros(len(TARGETS[dist]), int)
    for _ in range(n_chunks):
        X, t = L.natural(rng, chunk, dist)
        d = L.desc(X, t)
        for i, tg in enumerate(TARGETS[dist]):
            g = L.target_mask(d, tg, DELTA[dist])
            if count[i] < CAP and g.any():
                keep[i].append((X[g], t[g])); count[i] += g.sum()
    return [(np.concatenate([a for a, _ in k]), np.concatenate([b for _, b in k])) if k else (np.zeros((0, 10)), np.zeros(0, int)) for k in keep]


def summary(X, t, y=None):
    d = L.desc(X, t)
    y = L.y_age(X) if y is None else y
    n = len(y)
    return dict(n=n, mean=y.mean(), se=y.std() / np.sqrt(n), sd=y.std(), sd_se=y.std() / np.sqrt(2 * n) * np.sqrt(max(stats.kurtosis(y) / 2 + 1, 0.1)),
                pt=np.bincount(t, minlength=10)[2:] / n, case=np.bincount(d["case"], minlength=3) / n,
                x=d["x"].mean(), x_se=d["x"].std() / np.sqrt(n), third=d["third"].mean(), third_se=d["third"].std() / np.sqrt(n), d=d, y=y)


def line(label, s):
    return (f"| {label} | {s['n']:,} | {s['mean']:.4f} ± {s['se']:.4f} | {s['sd']:.4f} ± {s['sd_se']:.4f} | "
            + " ".join(f"{p:.3f}" for p in s["pt"]) + " | " + " ".join(f"{p:.3f}" for p in s["case"])
            + f" | {s['x']:.4f} ± {s['x_se']:.4f} | {s['third']:.4f} ± {s['third_se']:.4f} |")


def main(dist, millions, seed=20261125, workers=14, chunk=1_000_000):
    sys.path.insert(0, str(L.HERE.parent))
    import runner_pairs_ages as lead
    print(L.selfcheck())
    t0 = time.time()
    n_chunks = int(np.ceil(millions * 1e6 / chunk / workers))
    seeds = np.random.SeedSequence(seed + (dist == "uniform")).spawn(workers)
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(worker, [(sd, n_chunks, chunk, dist) for sd in seeds]))
    n_nat = n_chunks * chunk * workers
    print(f"inputs iid {dist}: {n_nat:,} natural states (t uniform on 2..9), delta = {DELTA[dist]} and {DELTA[dist] / 2}; {time.time() - t0:.0f} s")
    print("columns: source | n | mean y ± s.e. | sd y ± s.e. | P(t = 2..9) | shares of the cases (below, new runner-up, new maximum) | mean x_t | mean third largest of x_0..x_t")
    rng, verdicts = np.random.default_rng(99), []
    for i, tg in enumerate(TARGETS[dist]):
        kM, kaM, kS, kaS = L.PAIRS[tg["pair"]]
        X = np.concatenate([p[i][0] for p in parts]); t = np.concatenate([p[i][1] for p in parts])
        nat = summary(X, t); d, y = nat["d"], nat["y"]
        tight = (np.abs(d[kM] - tg["vM"]) < DELTA[dist] / 2) & (np.abs(d[kS] - tg["vS"]) < DELTA[dist] / 2)
        nat2 = summary(X[tight], t[tight], y[tight])
        # local linear: y at the exact target and its sd with the spread of the two values taken out
        cols = [np.ones(len(y)), d[kM] - tg["vM"]] + ([d[kS] - tg["vS"]] if tg["vM"] != tg["vS"] else [])
        Z = np.column_stack(cols); b = np.linalg.lstsq(Z, y, rcond=None)[0]; res = y - Z @ b
        loc_mean, loc_sd = b[0], res.std()
        b2 = np.linalg.lstsq(Z[tight], y[tight], rcond=None)[0]; res2 = y[tight] - Z[tight] @ b2
        tighter = (np.abs(d[kM] - tg["vM"]) < DELTA[dist] / 4) & (np.abs(d[kS] - tg["vS"]) < DELTA[dist] / 4)
        nat4 = summary(X[tighter], t[tighter], y[tighter])
        # one row, steps free
        with np.errstate(all="ignore"):
            K = 300_000
            Xr, tr = lead.resample(np.random.default_rng(7), L.one_row(tg), K, tg["pair"], dist, False)
            Xr2, tr2 = lead.resample(np.random.default_rng(7), L.one_row(tg, garbage_age=5, garbage_case=int(L.one_row(tg)["case"][0] == 2) * 2 or 1, t=7),
                                     K, tg["pair"], dist, False)
        same = np.array_equal(Xr, Xr2) and np.array_equal(tr, tr2)
        one = summary(Xr[0], tr[0]); dr = one["d"]
        kept = max(np.abs(dr[kM] - tg["vM"]).max(), np.abs(dr[kS] - tg["vS"]).max(), np.abs(dr[kaM] - tg["aM"]).max(), np.abs(dr[kaS] - tg["aS"]).max())
        pt = L.p_t(tg, dist)
        ok = pt > 0
        chi_nat = stats.chisquare(nat2["pt"][ok] * nat2["n"], pt[ok] * nat2["n"]).pvalue if ok.sum() > 1 else np.nan
        chi_one = stats.chisquare(one["pt"][ok] * K, pt[ok] * K).pvalue if ok.sum() > 1 else np.nan
        z_mean = (one["mean"] - b2[0]) / np.hypot(nat2["se"], one["se"])
        z_sd = (one["sd"] - res2.std()) / np.hypot(nat2["sd_se"], one["sd_se"])
        z_case = max(abs(one["case"][c] - nat2["case"][c]) / np.sqrt(max(nat2["case"][c] * (1 - nat2["case"][c]), 1e-12) / nat2["n"]) for c in range(3)
                     if 0 < nat2["case"][c] < 1) if any(0 < nat2["case"][c] < 1 for c in range(3)) else 0.0
        z_x = (one["x"] - nat2["x"]) / np.hypot(nat2["x_se"], one["x_se"]) if one["x_se"] > 0 else 0.0
        z_3 = (one["third"] - nat2["third"]) / np.hypot(nat2["third_se"], one["third_se"])
        ks = {}
        # matched: fresh states for the kept natural states themselves (K = 8), paired with their own values
        m = min(len(y), 100_000); sm = {k: v[:m] for k, v in d.items()}
        zm = {}
        for fix_t in (False, True):
            Xm, tm = lead.resample(rng, sm, 8, tg["pair"], dist, fix_t)
            ym = L.y_age(Xm.reshape(-1, 10)).reshape(m, 8); dm = L.desc(Xm.reshape(-1, 10), tm.ravel())
            ks[fix_t] = stats.ks_2samp(y[:m], ym.ravel()).pvalue
            if not fix_t:
                cn, cf = np.bincount(t[:m], minlength=10)[2:], np.bincount(tm.ravel(), minlength=10)[2:]
                okm = cf > 0
                chi_m = stats.chisquare(cn[okm], cf[okm] / cf.sum() * cn.sum()).pvalue if okm.sum() > 1 else np.nan
            for key, fresh, own in (("y", ym, y[:m]), ("y^2", ym ** 2, y[:m] ** 2), ("t", tm, t[:m]), ("x_t", dm["x"].reshape(m, 8), d["x"][:m]),
                                    ("third", dm["third"].reshape(m, 8), d["third"][:m]), ("new max", dm["case"].reshape(m, 8) == 2, d["case"][:m] == 2)):
                diff = fresh.mean(1) - own
                if diff.std() > 0:
                    zm[(fix_t, key)] = diff.mean() / (diff.std() / np.sqrt(m))
        # one row with the step fixed at the most frequent step of the kept natural states
        ts = int(np.argmax(nat2["pt"]) + 2); g = tight & (t == ts)
        natf = summary(X[g], t[g], y[g])
        Zf = Z[g]; bf = np.linalg.lstsq(Zf, y[g], rcond=None)[0]; resf = y[g] - Zf @ bf   # local linear at delta / 2
        with np.errstate(all="ignore"):
            Xf, tf = lead.resample(np.random.default_rng(8), L.one_row(tg, t=ts), K, tg["pair"], dist, True)
        onef = summary(Xf[0], tf[0])
        sef = resf.std() / np.sqrt(len(resf))
        zf_mean = (onef["mean"] - bf[0]) / np.hypot(sef, onef["se"])
        zf_sd = (onef["sd"] - resf.std()) / np.hypot(resf.std() / np.sqrt(2 * len(resf)) * np.sqrt(max(stats.kurtosis(resf) / 2 + 1, 0.1)), onef["sd_se"])
        zf_3 = (onef["third"] - natf["third"]) / np.hypot(natf["third_se"], onef["third_se"])

        print(f"\n### {tg['name']}: pair ({tg['pair']}) = ({tg['vM']}, {tg['vS']}), ages ({tg['aM']}, {tg['aS']})")
        print("| source | n | mean y | sd y | P(t = 2..9) | cases | mean x_t | mean third |")
        print("|---|---|---|---|---|---|---|---|")
        print(line(f"natural, delta {DELTA[dist]}", nat)); print(line(f"natural, delta {DELTA[dist] / 2}", nat2)); print(line(f"natural, delta {DELTA[dist] / 4}", nat4))
        print(f"| natural, delta {DELTA[dist]}, local linear at the target | {nat['n']:,} | {loc_mean:.4f} ± {nat['se']:.4f} | {loc_sd:.4f} ± {nat['sd_se']:.4f} | | | | |")
        print(f"| natural, delta {DELTA[dist] / 2}, local linear at the target | {nat2['n']:,} | {b2[0]:.4f} ± {nat2['se']:.4f} | {res2.std():.4f} ± {nat2['sd_se']:.4f} | | | | |")
        print(line("lead's resample, one row", one))
        print(f"| reviewer's formula for P(t) | | | | " + " ".join(f"{p:.3f}" for p in pt) + " | | | |")
        print(line(f"natural, delta {DELTA[dist] / 2}, t = {ts}", natf))
        print(f"| natural, delta {DELTA[dist] / 2}, local linear, t = {ts} | {len(resf):,} | {bf[0]:.4f} ± {sef:.4f} | {resf.std():.4f} | | | | |")
        print(line(f"lead's resample, one row, t fixed at {ts}", onef))
        print(f"steps free: z(mean y) = {z_mean:+.2f}, z(sd y) = {z_sd:+.2f}, largest z(case share) = {z_case:.2f}, z(mean x_t) = {z_x:+.2f}, z(mean third) = {z_3:+.2f}; "
              f"chi2 p for P(t): natural (delta / 2) against formula {chi_nat:.3f}, one row against formula {chi_one:.3f}")
        print(f"step fixed: z(mean y) = {zf_mean:+.2f}, z(sd y) = {zf_sd:+.2f}, z(mean third) = {zf_3:+.2f}")
        print(f"one row: largest change of a fixed quantity {kept:.1e}; output identical with other garbage in the unfixed entries: {same}; all finite: {np.isfinite(Xr).all()}")
        print(f"matched: KS p of y, natural against fresh: t free {ks[False]:.3f}, t fixed {ks[True]:.3f}; chi2 p of the steps, natural against fresh: {chi_m:.3f}")
        print("matched (paired z): " + ", ".join(f"{'t fixed' if f else 't free'} {k} {v:+.2f}" for (f, k), v in zm.items()))
        zs = dict(mean=z_mean, sd=z_sd, case=z_case, x=z_x, third=z_3)
        verdicts.append((tg["name"], max(abs(v) for v in zs.values()), min(v for v in (ks[False], ks[True], chi_one, chi_nat, chi_m) if np.isfinite(v)),
                         max(abs(zf_mean), abs(zf_sd), abs(zf_3)), max(abs(v) for v in zm.values()), same and kept == 0))
        sys.stdout.flush()
    print("\n### summary")
    print("| target | one row against natural at delta / 2, steps free: largest abs z (mean y, sd y, case shares, x_t, third) | smallest p (matched KS of y, t free and fixed; chi2 of P(t): natural and one row against formula, natural against matched) | step fixed: largest abs z | matched: largest abs z | fixed kept and no use of unfixed entries |")
    print("|---|---|---|---|---|---|")
    for name, a, p, f, m, k in verdicts:
        print(f"| {name} | {a:.2f} | {p:.3f} | {f:.2f} | {m:.2f} | {k} |")
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), *[int(a) for a in sys.argv[3:4]])
