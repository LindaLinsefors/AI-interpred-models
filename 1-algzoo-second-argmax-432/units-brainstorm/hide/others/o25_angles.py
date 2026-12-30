"""Runner, 2026-12-30. Alder's reason for 43 to 45 degrees per step: eight places have to fit on one turn. Do the pointers of the other networks (o22) turn by angles that keep the places apart?
Smallest angle between any two of the first P places k * angle (mod 360), against angles drawn at random from the same range.
Guess before running: with P = 8 the others' median gap is at least 1.5 times the random one.   Output: o25_angles.txt"""
import json

import numpy as np

from nets import HERE

R = [r for r in json.loads((HERE / "o22_turn.json").read_text(encoding="utf-8")) if "error" not in r and r["turn"]]; A = {n: np.array([abs(r["turn"]["ang"][0]) for r in R if bool(r["net"]) == n and .01 < abs(r["turn"]["ang"][0]) < 179.99]) for n in (False, True)}
def gap(ang, P):
    k = np.sort(np.arange(P) * np.asarray(ang)[:, None] % 360, axis=1); return np.diff(np.concatenate([k, k[:, :1] + 360], axis=1), axis=1).min(1)
rnd = np.random.default_rng(1).uniform(A[True].min(), 180, 200_000); out = [f"{len(A[True])} other networks with a turning pointer; ours {A[False][0]:.1f} degrees"]
for P in (6, 7, 8, 9):
    g, r = gap(A[True], P), gap(rnd, P); best = 360 / P; p = np.mean([np.median(gap(np.random.default_rng(s).uniform(A[True].min(), 180, len(g)), P)) >= np.median(g) for s in range(2000)])
    out.append(f"{P} places (at best {best:.0f} apart): ours {gap(A[False], P)[0]:.0f};  others median {np.median(g):.0f} [{np.quantile(g, .1):.0f}, {np.quantile(g, .9):.0f}];  random angles median {np.median(r):.0f} [{np.quantile(r, .1):.0f}, {np.quantile(r, .9):.0f}];  chance of a random median this large {p:.3f};  below 10 degrees: others {np.mean(g < 10):.2f}, random {np.mean(r < 10):.2f}")
txt = "\n".join(out); print(txt); (HERE / "o25_angles.txt").write_text(txt + "\n", encoding="utf-8")
