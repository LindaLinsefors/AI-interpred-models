"""Sharp test that resample() of runner_subsets.py draws from the exact conditional distributions.

If it does, a natural state and a fresh state drawn given some of its values are exchangeable, so for
every quantity the mean over states of (fresh - own) is zero.  With many states and two fresh states
each, a bias that gave z = 2.5 in the main run (200,000 states) would give z of about 8 here.

Run:  python -B check_exactness.py > check_exactness.txt        (about 4 min)
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_given_four import natural                                 # noqa: E402
from runner_subsets import CHECKED, NAME, groups                      # noqa: E402

for dist, seed in (("normal", 123), ("uniform", 321)):
    rng = np.random.default_rng(seed)
    s = natural(rng, 2_000_000, dist)
    print(f"\n######## inputs iid {dist}: z of (fresh - own) for 2,000,000 natural states with 2 fresh states each ########")
    print("fixed".ljust(34) + "".join(key.rjust(7) for key in CHECKED))
    zs = []
    for k in (4, 3, 2, 1):
        for fixed in combinations(NAME, k):
            z = groups(rng, s, 2, fixed, dist, block=250_000, K_check=2)[3]
            zs += list(z.values())
            print(", ".join(NAME[key] for key in fixed).ljust(34) + "".join((f"{z[key]:+7.2f}" if key in z else "      .") for key in CHECKED), flush=True)
    zs = np.abs(zs)
    print(f"{len(zs)} values: {np.sum(zs > 2)} above 2 (expected {0.0455 * len(zs):.0f}), {np.sum(zs > 3)} above 3 (expected {0.0027 * len(zs):.1f}), largest {zs.max():.2f}")
    print("('.' = fixed, or determined by the fixed values.  Values in one column share the natural states, so they are correlated.)")
