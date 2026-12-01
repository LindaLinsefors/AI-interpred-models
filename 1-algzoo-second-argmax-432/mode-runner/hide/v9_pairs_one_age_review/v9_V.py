"""The lead's table recomputed with another estimator and the reviewer's own bookkeeping.

If y_n is y of a natural state and y_f that of ONE fresh state drawn given its fixed quantities q, then
E[(y_f - y_n)^2] / 2 = E[Var(y | q)] = V.  Uses the lead's resample() (confirmed separately), but not the lead's
groups(), describe(), y_final() or states, and other random numbers.  Compared with the lead's full output file.

Run:  python -B v9_V.py normal 2000000 > v9_V_normal.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402
from runner_pairs_one_age import resample                            # noqa: E402


def lead_table(dist):
    rows = {}
    for ln in (HERE.parent / f"runner_pairs_one_age_{dist}.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        c = [v.strip() for v in ln.split("|")]
        if len(c) > 9 and c[1] in L.KEYS:
            rows[c[1], c[2]] = [float(c[3]), float(c[4])] + [float(v) for v in c[6:9]]
    return rows


def main(dist, N, block=250_000):
    rng = np.random.default_rng(2026)
    X, t = L.natural(rng, N, dist)
    q = L.quantities(X, t); yn = L.y_of(X)
    lead = lead_table(dist)
    print(f"######## inputs iid {dist}; {N:,} natural states, one fresh state each; Var(y) = {yn.var():.4f} ########")
    print("V and its split by the case of the natural state (x_t below S_{t-1} / new runner-up / new maximum); z = (mine - lead) / combined s.e.")
    print("| pair | also fixed | V, mine | s.e. | V, lead | s.e. | z | below: mine | lead | new runner-up: mine | lead | new maximum: mine | lead |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    zs = []
    for pair, which in L.COMBOS:
        for fix_t in (False, True):
            yf = np.empty(N)
            for i in range(0, N, block):
                Xr, _ = resample(rng, {k: v[i:i + block] for k, v in q.items()}, 1, pair, dist, which, fix_t)
                yf[i:i + block] = L.y_of(Xr[:, 0])
            h = (yf - yn) ** 2 / 2
            label = f"age of {pair.split(', ')[which == 'S']}" + (" and t" if fix_t else "")
            ld = lead[pair, label]
            zs.append((h.mean() - ld[0]) / np.hypot(h.std() / np.sqrt(N), ld[1]))
            print(f"| {pair} | {label} | {h.mean():.4f} | {h.std() / np.sqrt(N):.4f} | {ld[0]:.4f} | {ld[1]:.4f} | {zs[-1]:+.2f} | "
                  + " | ".join(f"{h[q['case'] == c].mean():.3f} | {ld[2 + c]:.3f}" for c in range(3)) + " |", flush=True)
    print(f"largest abs z {np.abs(zs).max():.2f}; {np.sum(np.abs(zs) > 2)} of {len(zs)} above 2")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
