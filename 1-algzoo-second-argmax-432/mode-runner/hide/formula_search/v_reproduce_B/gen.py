"""Independent generator of states and quantities (v_reproduce_B).

Population: t uniform on {2..9}, x_0..x_t iid N(0,1). Inputs are padded with zeros in front to
length 10 (exact), so the input at padded position p has age 9 - p for every t.
Target y = Re(LEFT["runner"]) . h_t[ORD] / w[4].
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

MR = Path(__file__).resolve().parents[4] / "mechanistic-report" / "hide"
sys.path.insert(0, str(MR))
from common import w, W, ORD  # noqa: E402
from modes import LEFT  # noqa: E402

RL = np.real(LEFT["runner"])
W4 = w[4]
AGE = 9 - np.arange(10)          # age of padded position p
CASES = {"(0,1)": (0, 1), "(0,>1)": (0, 2), "(1,0)": (1, 0), "(1,>1)": (1, 2),
         "(>1,0)": (2, 0), "(>1,1)": (2, 1), "(>1,>1)": (2, 2)}


def top2(x, min_age, t):
    """Largest and second largest of the inputs with age in [min_age, t]; values and ages.
    Second is NaN/-1 where it does not exist."""
    valid = (AGE[None, :] >= min_age) & (AGE[None, :] <= t[:, None])
    a = np.where(valid, x, -np.inf)
    i1 = a.argmax(1)
    r = np.arange(len(x))
    v1 = a[r, i1]
    a[r, i1] = -np.inf
    i2 = a.argmax(1)
    v2 = a[r, i2]
    ok2 = np.isfinite(v2)
    return v1, AGE[i1], np.where(ok2, v2, np.nan), np.where(ok2, AGE[i2], -1)


def quantities(x, t):
    q = {}
    q["Mt"], q["aMt"], q["St"], q["aSt"] = top2(x, 0, t)
    q["M1"], q["aM1"], q["S1"], q["aS1"] = top2(x, 1, t)
    q["M2"], q["aM2"], q["S2"], q["aS2"] = top2(x, 2, t)
    miss = np.isnan(q["S2"])                       # only at t = 2
    assert np.all(miss == (t == 2))
    q["S2"] = np.where(miss, 0.0, q["S2"])
    q["aS2"] = np.where(miss, 2, q["aS2"])
    q["xt"] = x[:, 9]
    q["x1"] = x[:, 8]
    q["t"] = t
    return q


def case_code(aM, aS):
    return np.minimum(aM, 2) * 3 + np.minimum(aS, 2)


def target(x):
    h = np.zeros((len(x), 16))
    WT = W.T
    for p in range(10):
        h = np.maximum(x[:, p, None] * w + h @ WT, 0.0)
    return h[:, ORD] @ RL / W4


def collect(case, n_need, seed, chunk=2_000_000):
    """n_need states of one case, drawn from the population and filtered (rejection)."""
    cm, cs = CASES[case]
    code = cm * 3 + cs
    rng = np.random.default_rng(seed)
    parts, have, drawn = [], 0, 0
    while have < n_need:
        t = rng.integers(2, 10, chunk)
        x = rng.standard_normal((chunk, 10))
        x[AGE[None, :] > t[:, None]] = 0.0
        drawn += chunk
        q0 = top2(x, 0, t)
        keep = case_code(q0[1], q0[3]) == code
        xs, ts = x[keep], t[keep]
        parts.append((xs, ts))
        have += len(ts)
    x = np.concatenate([p[0] for p in parts])[:n_need]
    t = np.concatenate([p[1] for p in parts])[:n_need]
    q = quantities(x, t)
    q["y"] = target(x)
    q["frac"] = have / drawn
    return q


if __name__ == "__main__":
    import time
    t0 = time.time()
    q = collect("(1,>1)", 200_000, 7)
    print("frac", q["frac"], "time", time.time() - t0)
    for k in ("Mt", "St", "M1", "S1", "M2", "S2", "aMt", "aSt", "aM1", "aS1", "aM2", "aS2"):
        print(k, q[k][:6])
    print("t", q["t"][:6], "y", q["y"][:6], "var y", q["y"].var())
