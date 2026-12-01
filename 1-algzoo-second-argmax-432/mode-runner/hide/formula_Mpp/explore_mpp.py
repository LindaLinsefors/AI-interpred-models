"""Exploration for formula_M_(t-2)_S_t.md: the formula of formula_M_(t-1)_S_t.md carried over, oracles, free cells.
Run:  python -B explore_mpp.py > explore_mpp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_mpp import CONFIGS, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
g = lambda e: np.cos(W * (e - 2.84))


def old(Mp, S, aM, aS):
    """formula_M_(t-1)_S_t.md, eq. 2 and 3 (printed numbers), with M_{t-1} = Mp at age aM, S_t = S at age aS."""
    Mp, S = P(Mp), P(S)
    diag = (5.65 + 1.59 * g(aM)) * Mp
    e = np.abs(aS - aM)
    dec = 0.9735 ** np.maximum(np.minimum(aS, aM) - 2, 0)
    off = dec * (1.93 * Mp + (5.04 + 1.59 * g(e) + 1.17 * (e == 1)) * S) - 1.17 * ((aM == 1) * Mp + (aS <= 1) * S)
    return np.where(aS == aM, diag, off)


def show(label, f, b):
    v, r, c = scores(f, b)
    print(f"{label}: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in c.values()))


if __name__ == "__main__":
    fit, b = data(2_000_000, 1), data(5_000_000, 2)
    print("configurations:", list(CONFIGS), "\n")
    # oracle: the old formula with the true M_{t-1} and its age
    show("old formula with the true M_{t-1}, aMp (oracle)", old(b["Mp"], b["S"], b["aMp"], b["aS"]), b)
    # translated: below exact; one over: mixture 1/2 - 1/2 with M_t replaced by S_t; two over: the two cases by aS
    M, S, aM, aS = b["M"], b["S"], b["aM"], b["aS"]
    below = old(M, S, aM, aS)
    one = 0.5 * old(S, S, aM, aM) + 0.5 * old(S, S, np.ones_like(aM), aM)      # new max at t / at t-1 (M_t ~ S_t)
    two = old(S, S, np.ones_like(aS), np.zeros_like(aS))                       # aS = 0: M_{t-1} = x_{t-1} >= S
    two = np.where(aS == 1, old(S, S, np.ones_like(aS), np.ones_like(aS)), two)  # aS = 1: x_t new max over x_{t-1} = S
    trans = np.select([b["conf"] == 0, b["conf"] == 1], [below, one], two)
    show("translated (M_t replaced by S_t where unknown)", trans, b)
    # with which of x_{t-1}, x_t was the new max known (oracle for 'one over')
    one_or = np.where(b["aMt"] == 0, old(S, S, aM, aM), old(b["Mt"], S, np.ones_like(aM), aM))
    show("translated, 'one over' with the true case and M_t (oracle)", np.select([b["conf"] == 0, b["conf"] == 1], [below, one_or], two), b)

    # free coefficients per cell (conf, aM, aS) on M+, S+, fitted on seed 1
    def cells(cols, label):
        f = np.zeros(len(b["y"]))
        key_f = (fit["conf"] * 11 + fit["aM"]) * 11 + fit["aS"]
        key_b = (b["conf"] * 11 + b["aM"]) * 11 + b["aS"]
        for k in np.unique(key_b):
            m, mb = key_f == k, key_b == k
            if m.sum() < 50:
                continue
            c = np.linalg.lstsq(cols(fit, m), fit["y"][m], rcond=None)[0]
            f[mb] = cols(b, mb) @ c
        show(label, f, b)
        return f

    cells(lambda q, m: np.column_stack([P(q["M"][m]), P(q["S"][m])]), "free M+, S+ per cell")
    cells(lambda q, m: np.column_stack([P(q["M"][m]), P(q["S"][m]), np.ones(m.sum())]), "free M+, S+, constant per cell (not degree 1)")

    # 'one over': coefficient of S+ per aM, free and translated
    print("\n'one over' (S_t = M_{t-2}): free coefficient of S+ per aM, against the translated one")
    for a in range(2, 10):
        m, mb = (fit["conf"] == 1) & (fit["aM"] == a), (b["conf"] == 1) & (b["aM"] == a)
        c = (fit["y"][m] @ P(fit["S"][m])) / (P(fit["S"][m]) @ P(fit["S"][m]))
        tr = 0.5 * (5.65 + 1.59 * g(a)) + 0.5 * (1.93 - 1.17 + 5.04 + 1.59 * g(a - 1) + 1.17 * (a == 2))
        print(f"   aM = {a}: free {c:.3f}, translated {tr:.3f}, share {mb.mean():.4f}")
    print("\n'two over' (S_t > M_{t-2}): free coefficients of M+, S+ per aS (and aM pooled), translated S+ coefficient")
    for a in (0, 1):
        m = (fit["conf"] == 2) & (fit["aS"] == a)
        c = np.linalg.lstsq(np.column_stack([P(fit["M"][m]), P(fit["S"][m])]), fit["y"][m], rcond=None)[0]
        tr = (1.93 - 1.17 + 5.04 + 1.59 * g(1) + 1.17 - 1.17) if a == 0 else (5.65 + 1.59 * g(1))
        print(f"   aS = {a}: free M+ {c[0]:.3f}, S+ {c[1]:.3f}; translated S+ {tr:.3f}")
        for am in range(2, 10):
            mm = m & (fit["aM"] == am)
            c = np.linalg.lstsq(np.column_stack([P(fit["M"][mm]), P(fit["S"][mm])]), fit["y"][mm], rcond=None)[0]
            print(f"      aM = {am}: M+ {c[0]:+.3f}, S+ {c[1]:.3f}  (n {mm.sum()})")
