"""s1: does a transplanted tape carry the donor's TRUE runner-up or the donor NETWORK's answer?
Final states (t = 9).  hybrid = rest of A + tape part of B.
 (a) S_pos pairs: B = A with the runner-up swapped with a random other old position (not the maximum).
 (b) unrelated donors with the same position of the maximum (B rescaled to A's M).
 (c) the same S_pos pairs in NON-quiet states: maximum of age 0 or 1, runner-up old and positive."""
from sc import *


def table(label, m, aH, cols):
    if m.sum() == 0:
        return
    print(f"   {label:58s} n = {m.sum():7d}   " + "  ".join(f"{k} {np.mean(aH[m] == v[m]):.3f}" for k, v in cols.items()))


def spos_pairs(x, st, rng):
    n = len(x); ar = np.arange(n)
    cand = np.ones((n, 10), bool); cand[:, 8:] = False
    cand[ar, st["pM"]] = False; cand[ar, st["pS"]] = False
    j = (rng.random((n, 10)) * cand).argmax(1)
    xB = x.copy()
    xB[ar, j], xB[ar, st["pS"]] = x[ar, st["pS"]], x[ar, j]
    return xB


for dist in ("normal", "uniform"):
    x0 = sample(700_000, 71, dist)
    s0 = stats(x0, 9)
    rng = np.random.default_rng(72)
    print(f"\n==================== inputs: {dist} ====================")
    for name, mask in (("QUIET final states", s0["quiet"]),
                       ("NON-quiet: a_M <= 1, a_S >= 2, S > 0", (s0["aM"] <= 1) & (s0["aS"] >= 2) & (s0["S"] > 0))):
        x, st = x0[mask], sub(s0, mask)
        hA = run(x)[:, 9]; aA = ans(hA)
        xB = spos_pairs(x, st, rng)
        sB = stats(xB, 9)
        hB = run(xB)[:, 9]; aB = ans(hB)
        aH = ans(hybrid(hA, hB)); aHc = ans(np.maximum(hybrid(hA, hB), 0))
        cols = {"hyb=S_B": sB["pS"], "hyb=netans_B": aB, "hyb=S_A": st["pS"], "hyb=M": st["pM"], "hyb=T_B": sB["pT"]}
        okA, okB = aA == st["pS"], aB == sB["pS"]
        print(f"\n(a) S_pos pairs, {name}: {len(x)} states; network right on A {okA.mean():.3f}, on B {okB.mean():.3f}")
        allm = np.ones(len(x), bool)
        table("all", allm, aH, cols)
        table("all, hybrid clipped at zero", allm, aHc, cols)
        table("donor network RIGHT", okB, aH, cols)
        table("donor network WRONG", ~okB, aH, cols)
        oldB = aB <= 7
        table("donor WRONG, its answer is an old position", ~okB & oldB, aH, cols)
        table("donor WRONG, its answer is a young position (age 0, 1)", ~okB & ~oldB, aH, cols)
        table("donor WRONG -> third; recipient RIGHT; third not moved", ~okB & (aB == sB["pT"]) & okA & (sB["pT"] == st["pT"]) & oldB, aH, cols)
        table("donor WRONG -> maximum", ~okB & (aB == sB["pM"]), aH, cols)
        table("donor RIGHT, recipient WRONG", okB & ~okA, aH, cols)
        table("donor WRONG, recipient RIGHT", ~okB & okA, aH, cols)
        gap = (sB["S"] - np.maximum(sB["T"], 0)) / sB["M"]
        for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.1, .3), (.3, 9)):
            table(f"(S - T+)/M in [{lo}, {hi})", (gap >= lo) & (gap < hi), aH, cols)
        if name.startswith("QUIET"):
            for lo, hi in ((0, .15), (.15, .3), (.3, .6), (.6, 1.01)):
                table(f"S/M in [{lo}, {hi})", (sB["S"] / sB["M"] >= lo) & (sB["S"] / sB["M"] < hi), aH, cols)
            # what share of the network's own behaviour does the hybrid reproduce?
            print(f"   hybrid = donor network's answer: {np.mean(aH == aB):.3f};  hybrid = donor's true runner-up: {np.mean(aH == sB['pS']):.3f}")

        if not name.startswith("QUIET"):
            continue
        # (b) unrelated donors with the same position of the maximum
        don = np.arange(len(x))
        for pm in range(8):
            idx = np.flatnonzero(st["pM"] == pm)
            don[idx] = np.roll(idx, 1)
        hBu = hA[don] * (st["M"] / st["M"][don])[:, None]
        aBu = aA[don]; aHu = ans(hybrid(hA, hBu))
        dS, dT, dM = st["pS"][don], st["pT"][don], st["pM"][don]
        cols = {"hyb=S_B": dS, "hyb=netans_B": aBu, "hyb=S_A": st["pS"], "hyb=M": st["pM"], "hyb=T_B": dT}
        okBu = aBu == dS
        diff = dS != st["pS"]                                 # donor's runner-up sits elsewhere
        print(f"\n(b) unrelated quiet donors with the same position of the maximum, {dist}: donor's runner-up elsewhere in {diff.mean():.3f}")
        table("donor's runner-up elsewhere, all", diff, aHu, cols)
        table("... donor network RIGHT", diff & okBu, aHu, cols)
        table("... donor network WRONG", diff & ~okBu, aHu, cols)
        table("... donor WRONG, its answer old, not S_A, not M", diff & ~okBu & (aBu <= 7) & (aBu != st["pS"]) & (aBu != st["pM"]), aHu, cols)
        table("... donor WRONG -> its third (old), not S_A", diff & ~okBu & (aBu == dT) & (aBu <= 7) & (aBu != st["pS"]), aHu, cols)
        table("... donor WRONG -> young position", diff & ~okBu & (aBu >= 8), aHu, cols)
