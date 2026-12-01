"""Check (b) for whole distributions, not only means.

If a sampler is exact, ONE fresh state per group (G4 taken from a natural state, the rest redrawn) is an iid draw
from the population. Two-sample Kolmogorov-Smirnov tests of such states against independent natural states.
Every sampler gets its own natural states and its own groups, so the four blocks of tests are independent.
The test with the smallest p-value is then repeated on new samples twice as large.

Run:  python -B check_distribution.py      (output: check_distribution.txt beside this script; about 4 min)
"""
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import ks_2samp
from lib import *

N = 2_000_000
TESTS = {"y": lambda D: D["y"], "y at t = 9": lambda D: D["y"][D["t"] == 9],
         "y, new maximum": lambda D: D["y"][D["case"] == 2], "y, age of maximum >= 5": lambda D: D["y"][D["aM"] >= 5],
         "third largest of x_0..x_t": lambda D: D["T"], "mean of x_0..x_t": lambda D: D["xbar"],
         "t + uniform noise": lambda D: D["t"] + D["u"], "age of runner-up + uniform noise": lambda D: D["aS"] + D["u"]}


def ks_block(rng, name, n, labels=TESTS):
    """KS tests of n natural states against one fresh state from each of n groups: label -> (D, p)."""
    sampler, fixed = SAMPLERS[name]
    nat, src = population(rng, n), population(rng, n)
    parts = [describe(*sampler(rng, {k: v[s] for k, v in src.items()})) for s in chunks(n, 500_000)]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert all(np.array_equal(D[k], src[k]) for k in fixed)
    nat["u"], D["u"] = rng.random(n), rng.random(n)          # breaks the ties of the integer-valued quantities
    return {label: tuple(ks_2samp(TESTS[label](nat), TESTS[label](D))) for label in labels}


rng = np.random.default_rng(20261127)
with open(HERE / "check_distribution.txt", "w", encoding="utf-8") as log:
    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"{N} natural states against {N} fresh states (one per group); Kolmogorov-Smirnov statistic D and p-value")
    res = {}
    for name in SAMPLERS:
        say(f"\n-- fresh states drawn given {name}")
        for label, (stat, p) in ks_block(rng, name, N).items():
            res[name, label] = p
            say(f"   {label:34s} D = {stat:.5f}   p = {p:.3f}")
    worst = min(res, key=res.get)
    say(f"\n{len(res)} tests: number with p < 0.05: {sum(p < 0.05 for p in res.values())} (expected 1.6 if exact); "
        f"smallest p = {res[worst]:.4f} for '{worst[1]}' given {worst[0]}")
    stat, p = ks_block(rng, worst[0], 2 * N, [worst[1]])[worst[1]]
    say(f"that test again on new samples of {2 * N} states: D = {stat:.5f}   p = {p:.3f}")
