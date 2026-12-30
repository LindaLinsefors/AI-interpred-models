"""Runner, 2026-12-30 (angles). Step 15: which part of the state holds the VALUES?  (o14: the places of both top inputs sit together in nine dimensions: clock, 2nd, 3rd,
alternating, short clock in ours; neurons 1, 2, 7-12, 14 in net 574.)

B = A with only the runner-up's value changed (S' = S +- 0.15 M, still second), or only the maximum's (M' = 1.25 M).  Same places, same other inputs, both quiet.  Swap one part from B
into A and measure two boundaries of the NEXT input:
    x*      the smallest next input that is named       (= S when the network is right)
    x_max   the smallest next input that fires the detector of a new maximum (ours neuron 4, net 574 neuron 15)
Share moved = (boundary with the part swapped - boundary of A) / (boundary of B - boundary of A), regression over the pairs (sum xy / sum xx).
Guess: net 574: all of x* from neuron 4, all of x_max from 13.  Ours: x* half from values (level, runner), half from places; x_max 0.8 from values.
Output: o15_values_or_places.txt"""
import numpy as np

from nets import HERE, load

P = load(); T, out = 8, []; E = np.eye(16); W0, o = P["W"][0], [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W0[np.ix_(o, o)]); L = np.linalg.inv(V)


def proj(rates):
    g = [i for i in range(13) if any(abs(abs(lam[i]) - r) < .004 for r in rates)]; Q = np.zeros((16, 16)); Q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; return Q, len(g)


def run(w, W, X):
    h = np.zeros((len(X), 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def bounds(w, W, U, h, d):
    lo, hi = np.full(len(h), -.5), np.full(len(h), 2.); b = h @ W.T
    for _ in range(18):
        x = (lo + hi) / 2; new = (np.maximum(b + x[:, None] * w, 0) @ U.T)[:, 1:].argmax(1) == 8; hi = np.where(new, x, hi); lo = np.where(new, lo, x)
    return hi, -b[:, d] / w[d]


def test(j, det, d, parts, title):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; X = np.random.default_rng(101).standard_normal((60_000, T)); X = X / X.max(1, keepdims=True).clip(1e-3); R = np.arange(len(X)); q = np.argsort(-X, 1); m, s = q[:, 0], q[:, 1]; S, Th = X[R, s], np.maximum(X[R, q[:, 2]], 0)
    out.append(f"\n{title}\n   part swapped (dimensions)" + " " * 26 + "S changed: x*    x_max  |  M changed: x*    x_max")
    res = {}
    for what in "SM":
        Y = X.copy(); sg = np.where(R % 2 == 0, .15, -.15); Y[R, s if what == "S" else m] = S + sg if what == "S" else 1.25; ok = (S + sg < .97) & (S + sg > Th + .03) if what == "S" else np.ones(len(X), bool)
        hA, hB = run(w, W, X), run(w, W, Y); k = ok & (S > .2) & (S < .97) & (np.maximum(m, s) <= T - 3) & (hA[:, det].sum(1) < 1e-6) & (hB[:, det].sum(1) < 1e-6); hA, hB = hA[k], hB[k]; a, b = bounds(w, W, U, hA, d), bounds(w, W, U, hB, d)
        for nm, (Q, _) in parts.items():
            c = bounds(w, W, U, hA + (hB - hA) @ Q.T, d); res[nm, what] = [((c[i] - a[i]) * (b[i] - a[i])).sum() / ((b[i] - a[i]) ** 2).sum() for i in (0, 1)]
        res["moves", what] = [np.median(np.abs(b[i] - a[i])) for i in (0, 1)] + [k.sum()]
    for nm, (_, n) in parts.items():
        out.append(f"   {nm + f' ({n})':52s}" + "  |  ".join(f"        {res[nm, z][0]:+5.2f}   {res[nm, z][1]:+5.2f}" for z in "SM"))
    out.append(f"   median size of the move, B against A (units of M)   " + "  |  ".join(f"        {res['moves', z][0]:5.3f}   {res['moves', z][1]:5.3f}" for z in "SM") + f"      ({res['moves', 'S'][2]:,} and {res['moves', 'M'][2]:,} pairs)")


N = lambda *n: (np.diag([1. if i in n else 0. for i in range(16)]), len(n))
test(574, [0, 3, 15], 15, {"values: neuron 13": N(13), "values: neuron 4": N(4), "places: 1 2 7 8 9 10 11 12 14": N(1, 2, 7, 8, 9, 10, 11, 12, 14), "rest: 5 6": N(5, 6)}, "net 574 (0.963)")
test(0, [4, 5, 9], 4, {"values: level, runner": proj([1.0098, .9735]), "   level alone": proj([1.0098]), "   runner alone": proj([.9735]), "places: clock, 2nd, 3rd, alternating, short": proj([.951, .937, .928, .837, .735]), "   clock alone": proj([.951]), "newest: transient, echo": proj([.231, .001])}, "ours (0.953), by modes")
test(0, [4, 5, 9], 4, {"neuron 2": N(2), "comparators 1 6 7 8": N(1, 6, 7, 8), "belt 0 3 10-15": N(0, 3, 10, 11, 12, 13, 14, 15)}, "ours (0.953), by neurons")
txt = "\n".join(out); print(txt); (HERE / "o15_values_or_places.txt").write_text(txt + "\n", encoding="utf-8")
