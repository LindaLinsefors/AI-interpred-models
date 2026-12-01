"""(b) Does the fitted phase agree with the derived 2.84, and for which configuration?  (reviewer)

1. Profile: the formula of section 1 with g(e) = cos(w (e - phi)) for phi = 2.0..3.6, all five numbers refitted (seed 1),
   variance left on the bench.
2. Free phase per configuration inside the formula: cos and sin of w e with own amplitudes for 'after' (aS < aM),
   'before' (aS > aM) and the diagonal (on Mp+); also 'after' split into aS <= 1 and aS >= 2.
3. Which missing term moves the skeleton's peak from 2.84 to 2.34 (section 5.4): the skeleton with an e = 1 bump only,
   the young step only, the decay only.
4. Cosine fits A + B cos(w (e - phi)) to the exact event writes of sc_events.txt (e = 2..8).

Run:  python -B sc_phase.py > sc_phase.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_lib import W, bench, data, derived, fit, predict, scores     # noqa: E402

d, b = data(2_000_000, 1), bench()
cosw = lambda key, ph=0.0, mask=None: (lambda z: np.cos(W * (z[key] - ph)) * (1 if mask is None else z[mask]))
sinw = lambda key, ph=0.0, mask=None: (lambda z: np.sin(W * (z[key] - ph)) * (1 if mask is None else z[mask]))
peak = lambda c, s: (np.hypot(c, s), np.degrees(np.arctan2(s, c)) / 42.75)

print("1. phase profile of the formula (5 numbers refitted for each phase): phi, variance left on the bench, training MSE / Var")
best = []
for ph in np.arange(2.0, 3.61, 0.1):
    go, gd = [cosw("e", ph)], [cosw("aM", ph)]
    c, _ = fit(d, go, gd)
    tr = ((d["y"] - predict(d, c, go, gd)) ** 2).mean() / 16.475
    l1, _ = scores(predict(b, c, go, gd), b)
    best.append((tr, ph))
    print(f"  phi {ph:.2f}: bench {l1:.3%}   train {tr:.4%}   G = {c[4]:.3f}")
print(f"  best on training: phi = {min(best)[1]:.2f}")

print("\n2. own free phase per configuration (shared a, b, delta, a_d)")
sets = {"after / before / diagonal": [("after", "e"), ("before", "e"), ("diag", "aM")],
        "after aS<=1 / after aS>=2 / before / diagonal": [("yS", "e"), ("aft2", "e"), ("before", "e"), ("diag", "aM")]}
for name, parts in sets.items():
    go, gd, labels = [], [], []
    for mask, key in parts:
        if mask == "diag":
            go += [lambda z: 0 * z["e"], lambda z: 0 * z["e"]]
            gd += [cosw("aM"), sinw("aM")]
        else:
            if mask == "aft2":
                mfun = lambda z: z["after"] & ~z["yS"]
            else:
                mfun = (lambda mk: (lambda z: z[mk]))(mask)
            go += [(lambda mf: (lambda z: np.cos(W * z["e"]) * mf(z)))(mfun), (lambda mf: (lambda z: np.sin(W * z["e"]) * mf(z)))(mfun)]
            gd += [None, None]
        labels.append(mask)
    c, names = fit(d, go, gd)
    l1, _ = scores(predict(b, c, go, gd), b)
    out = [f"{lab}: {peak(c[4 + 2 * i], c[5 + 2 * i])[0]:.2f} cos(w (e - {peak(c[4 + 2 * i], c[5 + 2 * i])[1]:.2f}))" for i, lab in enumerate(labels)]
    print(f"  {name}: bench {l1:.2%};  " + ";  ".join(out))


# ---------------------------------------------------------------- 3. the skeleton's phase with one term added
def skel(q, add):
    z = derived(q)
    off, diag, Mp, S = z["off"], z["diag"], z["Mp"], z["S"]
    dec = z["dec"] if "decay" in add else 1.0
    cols = [Mp * diag, Mp * off * dec, S * off * dec, S * off * dec * np.cos(W * z["e"]), S * off * dec * np.sin(W * z["e"]),
            Mp * diag * np.cos(W * z["aM"]), Mp * diag * np.sin(W * z["aM"])]
    if "bump" in add:
        cols.append(S * off * z["E1"] * dec)
    if "young" in add:
        cols += [Mp * z["yM"], S * z["yS"]]
    return np.column_stack(cols)


print("\n3. skeleton (d) of user_form.py with single terms added: peak of the off-diagonal cosine")
for add in ((), ("bump",), ("young",), ("decay",), ("bump", "young"), ("bump", "young", "decay")):
    c = np.linalg.lstsq(skel(d, add), d["y"], rcond=None)[0]
    l1, _ = scores(skel(b, add) @ c, b)
    A, ph = peak(c[3], c[4])
    print(f"  + {', '.join(add) or 'nothing':24s}: bench {l1:.2%};  off-diagonal {A:.2f} cos(w (e - {ph:.2f}))")

print("\n4. cosine fits to the exact writes at the event (numbers from sc_events.txt, e = 2..8)")
E = np.arange(2, 9)
profiles = {"overtaking: write per unit gap": [4.24, 4.95, 3.38, 0.28, -2.73, -3.85, -2.69],
            "overtaking: all-four clock formula per unit gap": [4.10, 4.82, 3.22, -0.06, -3.24, -4.61, -3.56],
            "new runner-up: coefficient of x+ in the write": [3.88, 4.87, 3.82, 1.15, -1.38, -1.44, -0.54],
            "overtaking: coefficient of M_old+ in the write": [4.35, 4.99, 3.48, 0.64, -2.08, -2.85, -1.84]}
for name, v in profiles.items():
    X = np.column_stack([np.ones(len(E)), np.cos(W * E), np.sin(W * E)])
    c, *_ = np.linalg.lstsq(X, np.array(v), rcond=None)
    A, ph = peak(c[1], c[2])
    rms = np.sqrt(np.mean((X @ c - np.array(v)) ** 2))
    print(f"  {name:50s} {c[0]:5.2f} + {A:.2f} cos(w (e - {ph:.2f}))   rms {rms:.2f}")
