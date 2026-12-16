"""Linda's hypothesis (12-11): where the runner coordinate holds S_prev instead of S_t (large e), the network may know
WHERE the runner-up is but hold the wrong VALUE; then a new input between S_prev and S_t would be mistaken for a new
runner-up.

Test: take main-case states at step t <= 8 (S_t > 0), append one more input x_(t+1), and check the network's answer at
t + 1.  x is drawn in one of three bands:
  between:  S_prev+ < x < S_t        (true runner-up unchanged; the hypothesis predicts errors at large e)
  below:    the same width just below S_prev+   (true runner-up unchanged; control)
  far:      x < S_prev+ - 2 (S_t - S_prev+)       (control)
The answer is right if it names S_t (now one step older).  Shares by kind of event and e (at step t).
Output: answers_between.txt.   Run: python -B answers_between.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import W, w, U                                         # noqa: E402


def answer_age(X):
    h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return 9 - np.argmax(h @ U.T, 1)


def main():
    rng = np.random.default_rng(71)
    X, t = natural(rng, 6_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main") & (t <= 8)
    X, t, q = X[m], t[m], {k: v[m] for k, v in q.items()}
    sv = np.maximum(q["Sv"], 0)
    width = q["S"] - sv
    e = np.abs(q["aM"] - q["aS"])
    base = answer_age(X) == q["aS"]
    out = [f"main-case states at t <= 8 with S_t > 0: {len(X):,}. Share of answers right at step t+1 (and, for reference,",
           "right at step t), by band of the new input x_(t+1); rows by kind of event and e at step t", ""]
    res = {}
    for band in ("between", "below", "far"):
        u = rng.random(len(X))
        if band == "between":
            x = sv + u * width
        elif band == "below":
            x = sv - u * width
        else:
            x = sv - (2 + u) * width
        X2 = np.concatenate([X[:, 1:], x[:, None]], 1)
        res[band] = answer_age(X2) == q["aS"] + 1
    for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
        out.append(f"-- {kind}: e | states | right at t | x between | x just below S_prev | x far below")
        for ee in range(1, 8):
            k = sel & (e == ee)
            if k.sum() < 1000:
                continue
            out.append(f"e={ee} | {k.sum():>7,} | {base[k].mean():.3f} | {res['between'][k].mean():.3f} | "
                       f"{res['below'][k].mean():.3f} | {res['far'][k].mean():.3f}")
    # where in the band the new input sits: u = (x - S_prev+) / (S_t - S_prev+), and whether a wrong answer names it
    u = rng.random(len(X))
    x = sv + u * width
    X2 = np.concatenate([X[:, 1:], x[:, None]], 1)
    ans = answer_age(X2)
    right, names_new = ans == q["aS"] + 1, ans == 0
    out += ["", "x between: share right by position u = (x - S_prev+) / (S_t - S_prev+) in the band (0 = at S_prev+, 1 = at S_t),",
            "and in brackets the share of all states where the answer names the new input itself"]
    edges = [0, 0.25, 0.5, 0.75, 0.9, 1.0]
    for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
        out.append(f"-- {kind}: e group | " + " | ".join(f"u {a:.2f}-{b:.2f}" for a, b in zip(edges, edges[1:])))
        for lab, eg in (("e = 1", e == 1), ("e = 2-3", (e >= 2) & (e <= 3)), ("e = 4", e == 4), ("e = 5-6", (e >= 5) & (e <= 6))):
            cells = []
            for a, b in zip(edges, edges[1:]):
                k = sel & eg & (u >= a) & (u < b)
                cells.append(f"{right[k].mean():.3f} ({names_new[k].mean():.3f})")
            out.append(f"{lab} | " + " | ".join(cells))
    (HERE / "answers_between.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
