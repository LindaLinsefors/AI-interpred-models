"""Main case, S_t > 0: formulas for the runner coordinate that include S_prev, the runner-up just before the last event
(Linda 12-11: "If you have a better formula, including S_prev, I'd be interested to see it").

Per cell (a(M_t), a(S_t)) the coefficient of each value v in {M_t, S_t, S_prev} is  sum_j theta_j g_vj(cell).
Models (all fitted at once from per-cell moments, fit on 8M states, scored on 8M others):
  free per cell (3 values), the equation-1 form with free tables over (e, o), and short forms with a level and an
  undamped clock cosine in e.  a_new = min of the two ages, e = |a(M_t) - a(S_t)|, o = which input is older.
Output: formula_sprev.txt.   Run: python -B formula_sprev.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import natural, quantities, y_final        # noqa: E402
from old_runner_up import pre_event_runner_up              # noqa: E402
from runner_given_four import L, ORD, W, w                 # noqa: E402

W42 = 42.75 * np.pi / 180


def collect(seed, n=8):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(n):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = quantities(X, t)
        m = (q["S"] > 0) & (q["case"] == 6)
        R = pre_event_runner_up(X, t, q)
        A = np.column_stack([q["M"], q["S"], np.maximum(R, 0)])[m]
        yc, cell = y[m], (q["aM"] * 10 + q["aS"])[m]
        for c in np.unique(cell):
            k = cell == c
            e = st.setdefault(divmod(int(c), 10), [np.zeros((3, 3)), np.zeros(3), 0.0, 0, 0.0])
            e[0] += A[k].T @ A[k]; e[1] += A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st


def var_of(st):
    yy = sum(v[2] for v in st.values()); sy = sum(v[4] for v in st.values()); nn = sum(v[3] for v in st.values())
    return yy - sy ** 2 / nn


def fit_score(fit, test, bases, rates=(0.97349, 0.97349, 0.97349)):
    """bases[v](e, o) -> list of floats for value v (0 = M_t, 1 = S_t, 2 = S_prev); a value's coefficient is
    rates[v]^a_new times its basis combination.  Returns (left on fit, left on test, n numbers, theta)."""
    sizes = [len(b(1, False)) for b in bases]
    off = np.cumsum([0] + sizes)

    def D(cell):
        aM, aS = cell
        e, o, an = abs(aM - aS), aS > aM, min(aM, aS)
        d = np.zeros((3, off[-1]))
        for v in range(3):
            d[v, off[v]:off[v + 1]] = rates[v] ** an * np.array(bases[v](e, o), float)
        return d
    G = sum(D(c).T @ s[0] @ D(c) for c, s in fit.items())
    b = sum(D(c).T @ s[1] for c, s in fit.items())
    th = np.linalg.lstsq(G, b, rcond=None)[0]
    rss = lambda st: sum(s[2] - 2 * th @ (D(c).T @ s[1]) + th @ D(c).T @ s[0] @ D(c) @ th for c, s in st.items())
    return rss(fit) / var_of(fit), rss(test) / var_of(test), off[-1], th


def main():
    fit, test = collect(51), collect(52)
    free = lambda st, k: sum(s[2] - np.linalg.lstsq(s[0][:k, :k], s[1][:k], rcond=None)[0] @ s[1][:k] for s in st.values()) / var_of(st)
    out = ["main case, S_t > 0; variance left within the case (fit 8M states / test 8M others); best possible without S_prev 1.493%",
           f"free per cell, M_t and S_t (112 numbers): {free(fit, 2):.3%} / {free(test, 2):.3%}",
           f"free per cell, M_t, S_t and S_prev (168 numbers): {free(fit, 3):.3%} / {free(test, 3):.3%}", ""]
    table = lambda e, o: [float(e == k and o == oo) for k in range(1, 8) for oo in (False, True)]
    none = lambda e, o: []
    const = lambda e, o: [1.0]
    split = lambda e, o: [1.0 - o, float(o)]
    lc = lambda e, o: [1.0, np.cos(W42 * e), np.sin(W42 * e)]
    lcs = lambda e, o: [x * s for s in (1.0 - o, float(o)) for x in (1.0, np.cos(W42 * e), np.sin(W42 * e))]
    models = [
        ("equation 1 (tables over e, o), without S_prev", [table, table, none]),
        ("equation 1 with S_prev, tables over e, o for all three", [table, table, table]),
        ("M_t constant; S_t and S_prev each level + clock cosine in e", [const, lc, lc]),
        ("the same, each split by which input is older", [split, lcs, lcs]),
    ]
    best = None
    for name, bases in models:
        f, t_, k, th = fit_score(fit, test, bases)
        out.append(f"{f:.3%} / {t_:.3%}  ({k} numbers)  {name}")
        if "M_t constant; S_t and S_prev each level" in name and "split" not in name:
            best = (bases, th)
    # S_prev's own decay since the event, for the 7-number form
    bases = best[0]
    grid = np.round(np.arange(0.85, 1.001, 0.005), 3)
    scores = [(fit_score(fit, test, bases, (0.97349, 0.97349, r))[0], r) for r in grid]
    rP = min(scores)[1]
    f, t_, k, th = fit_score(fit, test, bases, (0.97349, 0.97349, rP))
    out.append(f"{f:.3%} / {t_:.3%}  ({k + 1} numbers)  the 7-number form with S_prev's own decay since the event fitted: {rP}")
    amp = lambda a, b: (np.hypot(a, b), np.degrees(np.arctan2(b, a)) / 42.75)
    AS, pS = amp(th[2], th[3]); AP, pP = amp(th[5], th[6])
    out += ["", f"coefficients of that form: c_M = {th[0]:.2f}; c_S = {th[1]:.2f} + {AS:.2f} cos(42.75 (e - {pS:.2f})); "
            f"c_Sprev = {th[4]:.2f} + {AP:.2f} cos(42.75 (e - {pP:.2f})); decay 0.9735^a_new for M_t, S_t and {rP}^a_new for S_prev",
            "sum c_S + c_Sprev at e = 1..7: " + " ".join(f"{th[1] + th[4] + AS * np.cos(W42 * (e - pS)) + AP * np.cos(W42 * (e - pP)):.2f}" for e in range(1, 8))]
    (HERE / "formula_sprev.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
