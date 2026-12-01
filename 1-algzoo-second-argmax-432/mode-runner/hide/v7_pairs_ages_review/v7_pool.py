"""Pool the brute-force runs (different seeds) into one compact table.

Run:  python -B v7_pool.py v7_brute_normal.txt v7_brute_normal_rep.txt > v7_brute_normal_pooled.txt
"""
import sys

import numpy as np

sys.dont_write_bytecode = True
pm = lambda cell: [float(a) for a in cell.replace(",", "").split("±")]


def parse(path):
    out, name = {}, None
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("### ") and "summary" not in ln:
            name = ln[4:].strip(); out[name] = {}
        if not ln.startswith("| ") or name is None or name not in out:
            continue
        c = [a.strip() for a in ln.strip().strip("|").split("|")]
        key = c[0]
        if c[0].startswith(("natural", "lead")):
            r = dict(n=int(c[1].replace(",", "")), mean=pm(c[2]), sd=pm(c[3]))
            if len(r["sd"]) == 1:
                r["sd"].append(np.nan)
            if c[4]:
                r["pt"] = np.array(c[4].split(), float); r["case"] = np.array(c[5].split(), float)
            out[name][key] = r
        elif c[0].startswith("reviewer"):
            out[name]["formula"] = np.array(c[4].split(), float)
    return out


def pool(rs):
    """Inverse-variance mean of (value, s.e.) over runs; s.e. missing -> from n."""
    v = np.array([r[0] for r in rs]); se = np.array([r[1] for r in rs])
    wgt = 1 / se ** 2
    return (v * wgt).sum() / wgt.sum(), 1 / np.sqrt(wgt.sum())


def main(paths):
    runs = [parse(p) for p in paths]
    half = [k for k in runs[0][next(iter(runs[0]))] if k.startswith("natural, delta") and "local" not in k and "t = " not in k][1]
    loc = half + ", local linear at the target"
    print(f"pooled over {len(paths)} runs: {', '.join(paths)}.  natural = states with the target ages and both values within the smaller tolerance ('{half}'), "
          "mean and sd of y after a local linear fit in the two values; resample = the lead's resample() on a one-row target.  z = (resample - natural) / s.e.")
    print("\n| target | n natural | mean y: natural | resample | z | sd y: natural | resample | z | P(t) natural (2..9) | P(t) resample | P(t) formula "
          "| cases natural | cases resample | step fixed (at the step in brackets): n | mean y: natural | resample | z | sd y: natural | resample | z |")
    print("|" + "---|" * 20)
    zs = []
    for name in runs[0]:
        b = [r[name] for r in runs]
        n = sum(x[half]["n"] for x in b)
        m, mse = pool([x[loc]["mean"] for x in b]); s, sse = pool([x[loc]["sd"] for x in b])
        one = b[0]["lead's resample, one row"]
        zm, zsd = (one["mean"][0] - m) / np.hypot(mse, one["mean"][1]), (one["sd"][0] - s) / np.hypot(sse, one["sd"][1])
        cnt = sum(x[half]["pt"] * x[half]["n"] for x in b); f = b[0]["formula"]   # chi2 of P(t): see the single runs (exact counts)
        case = sum(x[half]["case"] * x[half]["n"] for x in b) / n
        kf = [k for k in b[0] if k.startswith("natural") and "local linear, t = " in k][0]
        ko = [k for k in b[0] if k.startswith("lead") and "fixed at" in k][0]
        bf = [x for x in b if kf in x]                                # runs whose most frequent step is the same as in the first run
        nf = sum(x[kf]["n"] for x in bf)
        mf, mfse = pool([x[kf]["mean"] for x in bf])
        sf, sfse = pool([(x[kf]["sd"][0], x[kf]["sd"][0] / np.sqrt(2 * x[kf]["n"])) for x in bf])   # s.e. of an sd: normal approximation
        onef = b[0][ko]
        zmf, zsf = (onef["mean"][0] - mf) / np.hypot(mfse, onef["mean"][1]), (onef["sd"][0] - sf) / np.hypot(sfse, onef["sd"][1])
        zs += [zm, zsd, zmf, zsf]
        fmt = lambda a: " ".join(f"{v:.3f}" for v in a)
        print(f"| {name} | {n:,} | {m:.4f} ± {mse:.4f} | {one['mean'][0]:.4f} | {zm:+.2f} | {s:.4f} ± {sse:.4f} | {one['sd'][0]:.4f} | {zsd:+.2f} | {fmt(cnt / n)} | {fmt(one['pt'])} | {fmt(f)} "
              f"| {fmt(case)} | {fmt(one['case'])} | {nf:,} ({ko.split()[-1]}) | {mf:.4f} ± {mfse:.4f} | {onef['mean'][0]:.4f} | {zmf:+.2f} | {sf:.4f} ± {sfse:.4f} | {onef['sd'][0]:.4f} | {zsf:+.2f} |")
    zs = np.abs(zs)
    print(f"\n{len(zs)} values of z: {np.sum(zs > 2)} above 2, {np.sum(zs > 3)} above 3, largest {zs.max():.2f} (by chance about {0.0455 * len(zs):.1f} above 2); rms {np.sqrt((zs ** 2).mean()):.2f} (1 for exact sampling)")


if __name__ == "__main__":
    main(sys.argv[1:])
