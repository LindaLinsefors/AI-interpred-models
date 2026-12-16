"""Exchange the top two values. Compare score derivatives at matched positions.

Initial guesses (before seed 1614): changing which position is read accounts
for most of the difference between events. Neuron 5 one step after the event
may copy sensitivity to the previous runner-up into the later position.
"""
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lyra_comparison import U, W, w, N, crossing, sample


def paired(rng, n):
    x, second, first, prev, late = sample(rng, n)
    early = np.minimum(first, second)
    row = np.arange(len(x))
    m, s = x[row, first], x[row, second]
    x[row, early], x[row, late] = m, s
    y = x.copy()
    y[row, early], y[row, late] = s, m
    return x, y, early, late, prev


def gates(x, early, late, prev, rival):
    h = np.zeros((len(x), 16))
    masks = []
    for val in x.T:
        z = h @ W.T + val[:, None] * w
        masks.append(z > 0)
        h = z.clip(min=0)
    r = np.arange(len(x))
    s = x[r, rival]
    xstar, ok, on, other = crossing(h, 2*x[r, prev]-s, (x[r, early]+x[r, late])/2)
    masks.append(on)
    return ok & (other == rival-1), np.stack(masks, 1), xstar


def matched(rng, n):
    x, y, early, late, prev = paired(rng, n)
    a, ga, xa = gates(x, early, late, prev, late)
    b, gb, xb = gates(y, early, late, prev, early)
    keep = a & b
    return [v[keep] for v in [x, y, early, late, prev, ga, gb, xa, xb]], [len(x), a.sum(), b.sum(), keep.sum()]


def pass_event(g, late):
    g = g.copy()
    g[np.arange(len(g))[:, None], late[:, None], N] = True
    return g


def propagate(g, prev, stop=None):
    v = np.zeros((len(g), 16))
    for c in range(g.shape[1]):
        v = (v @ W.T + (prev == c)[:, None] * w) * g[:, c]
        if stop is not None:
            t, neuron = stop
            v[c == t, neuron] = 0
    return v


def margins(v, early, late):
    # Derivatives of score differences (next minus each competitor).
    out = v @ U.T
    r = np.arange(len(v))
    return np.stack([out[:, 9], out[r, late-1], out[r, early-1],
                     out[:, 9]-out[r, late-1], out[:, 9]-out[r, early-1]], 1)


if __name__ == "__main__":
    (x, y, early, late, prev, ga, gb, xa, xb), counts = matched(np.random.default_rng(1614), 400_000)
    print(counts)
    def show(label, a):
        print(label, "mean", a.mean(0).round(2), "mean |.|", abs(a).mean(0).round(2))
    print("next, later, earlier, next-later, next-earlier")
    for gs in [ga, gb]:
        g = pass_event(gs, late)
        v = propagate(g, prev)
        m = margins(v, early, late)
        show("full", m)
        show("actual", margins(propagate(gs, prev), early, late))
        for gap in range(1, 7):
            show(gap, m[late-early==gap])
        for dt, neuron in [(0,4),(1,5),(1,9),(2,0)]:
            show((dt,neuron), m-margins(propagate(g, prev, (late+dt, neuron)), early, late))
        for lim in [0,1,2,3,4,5,6,7]:
            repl = np.where((np.arange(11) <= (late+lim)[:,None])[:,:,None], g,
                            pass_event(gb if gs is ga else ga,late))
            show("switch after "+str(lim), margins(propagate(repl,prev),early,late))
