"""How long the runner coordinate keeps the runner-up from before the last event (Juniper's table, 12-10).

Last event = arrival of the newer of M_t, S_t, a_new = its age.  R = the runner-up just before that event = second
largest of the inputs older than a_new (0 if there is none).  In every cell (a(M_t), a(S_t)), all cases together,
fit zeta / w_4 = c_M M_t+ + c_S S_t+ + c_R R+ (least squares, no intercept).  Then tabulate c_R and the coefficient of
the newer input against a_new = 0, 1, 2, ..., one block per kind of event:
  new runner-up (S_t newer): the old runner-up R was pushed out;
  overtaking (M_t newer): the old maximum became S_t, and R was the runner-up before that.
Also: share of the within-case variance left with and without R, per case.  States with S_t > 0, N(0,1) inputs.
Output: old_runner_up.txt.   Run: python -B old_runner_up.py [n_millions]   (default 8)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import AGE, CASES, natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402


def pre_event_runner_up(X, t, q):
    a_new = np.minimum(q["aM"], q["aS"])
    win = np.where((AGE > a_new[:, None]) & (AGE <= t[:, None]), X, -np.inf)
    two = -np.sort(-win, 1)[:, :2]
    return np.where(np.isfinite(two[:, 1]), two[:, 1], 0.0)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    st = {}
    for s in np.random.SeedSequence(44).spawn(n):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = quantities(X, t)
        R = pre_event_runner_up(X, t, q)
        m = q["S"] > 0
        A = np.column_stack([np.maximum(q["M"], 0), np.maximum(q["S"], 0), np.maximum(R, 0)])[m]
        yc, cell = y[m], (q["aM"] * 10 + q["aS"])[m]
        for c in np.unique(cell):
            k = cell == c
            e = st.setdefault(int(c), [np.zeros((3, 3)), np.zeros(3), 0.0, 0, 0.0])
            e[0] += A[k].T @ A[k]; e[1] += A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    coef, case_of = {}, {}
    acc = {}
    for c, (G, b, yy, k, sk) in st.items():
        aM, aS = divmod(c, 10)
        cm, cs = min(aM, 2), min(aS, 2)
        case = {(0, 1): 0, (0, 2): 1, (1, 0): 2, (1, 2): 3, (2, 0): 4, (2, 1): 5, (2, 2): 6}[(cm, cs)]
        full = np.linalg.lstsq(G, b, rcond=None)[0]
        two = np.linalg.lstsq(G[:2, :2], b[:2], rcond=None)[0]
        a = acc.setdefault(case, [0.0, 0.0, 0.0, 0.0, 0.0])
        a[0] += yy - full @ b; a[1] += yy - two @ b[:2]; a[2] += yy; a[3] += sk; a[4] += k
        coef[(aM, aS)] = (full, k)
    out = [f"{n} million natural states, S_t > 0. R = runner-up just before the last event.", "",
           "| case | left with M_t, S_t per cell | left with M_t, S_t, R per cell |", "|---|---|---|"]
    for case in range(7):
        rf, r2, yy, sy, nn = acc[case]
        v = yy - sy ** 2 / nn
        out.append(f"| {CASES[case]} | {r2 / v:.3%} | {rf / v:.3%} |")
    for kind, newer_is_S in (("new runner-up (S_t is the newer input)", True), ("overtaking (M_t is the newer input)", False)):
        out += ["", f"-- {kind}: c_R / c_new, rows e = age of the older input when the newer one arrived, columns a_new = 0..7"]
        for e in range(1, 8):
            cells = []
            for an in range(8):
                aM, aS = (an + e, an) if newer_is_S else (an, an + e)
                if (aM, aS) in coef and aM <= 9 and aS <= 9:
                    full, k = coef[(aM, aS)]
                    cnew = full[1] if newer_is_S else full[0]
                    cells.append(f"{full[2]:5.2f}/{cnew:5.2f}")
                else:
                    cells.append("     -     ")
            out.append(f"e={e}: " + "  ".join(cells))
    (HERE / "old_runner_up.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
