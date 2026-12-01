"""Zero-ablation of the parts of the final state h_9 on quiet final states (2026-11-24).  Backs ../quiet_predictions.md.

    h_9 = sum_{n in 4,5,9} h_9[n] e_n + sum_{9 modes k} (mode part k),      s = U h_9 = sum_c s^c   (12 parts c)
    zeroing a set Z of parts:  answer_Z = argmax_p (s - sum_{c in Z} s^c)[p],   accuracy = P(answer_Z = runner-up | quiet)
Part 1: single parts (accuracy, kinds of mistakes), N(0,1) and uniform.  Part 2: pairs.  Part 3: all 4096 subsets.
Output: outputs/e49_quiet_ablation.txt
"""
import itertools
from tape_common import *

PARTS = ["n4", "n5", "n9"] + NAMES
N_SEQ, N_SUB = 1_000_000, 200_000
lines = []
P = lambda s="": lines.append(s)


def part_scores(h):
    """(B, 16) -> (B, 12, 10): what U reads from each of the 12 parts of the state."""
    out = [h[:, n, None] * U[:, n] for n in PULSE]
    out += [h[:, ORD] @ projector([k]).T @ U[:, ORD].T for k in NAMES]
    return np.stack(out, 1)


def setup(dist, seed=49):
    x = sample(N_SEQ, seed, dist)
    h = run(x)[:, 9]
    st = prefix_stats(x, 9)
    q = st["quiet"]
    sc = part_scores(h[q])
    assert np.abs(sc.sum(1) - h[q] @ U.T).max() < 1e-8
    return x[q], h[q], sc, {k: v[q] for k, v in st.items()}, q.mean()


def kinds(ans, x, st):
    """Shares of all quiet states by what the answer names."""
    pS, pM, pT = st["pS"], st["pM"], st["pT"]
    wrong = ans != pS
    other = wrong & (ans != pM) & (ans != pT)
    return dict(wrong=wrong.mean(), maximum=(ans == pM).mean(), third=(ans == pT).mean(),
                other_old=(other & (ans < 8)).mean(), x8=(other & (ans == 8)).mean(), x9=(other & (ans == 9)).mean(),
                older=(wrong & (ans < pS)).mean(), younger=(wrong & (ans > pS)).mean(),
                neg=(wrong & (x[np.arange(len(x)), ans] < 0)).mean())


# ---------------------------------------------------------------- part 1: single parts
for dist in ("normal", "uniform"):
    x, h, sc, st, qshare = setup(dist)
    full = sc.sum(1)
    n = len(x)
    pS, M = st["pS"], st["M"]
    base = full.argmax(1)
    P(f"\n================ {dist} inputs: {N_SEQ} sequences, quiet final states {qshare:.4f} ({n})")
    P("\nsize of each part: share of states with a nonzero neuron; rms over states and entries of the part's scores,"
      "\ncentred over the ten entries, in units of M; the same for the eight old entries only")
    cen = lambda a: a - a.mean(-1, keepdims=True)
    for c, name in enumerate(PARTS):
        nz = f"{(h[:, PULSE[c]] > 0).mean():.4f}" if c < 3 else "      "
        P(f"  {name:<7}{nz:>8}  rms10 {np.sqrt((cen(sc[:, c] / M[:, None]) ** 2).mean()):7.2f}"
          f"   rms8 {np.sqrt((cen(sc[:, c, :8] / M[:, None]) ** 2).mean()):7.2f}")
    P(f"  full            rms10 {np.sqrt((cen(full / M[:, None]) ** 2).mean()):7.2f}"
      f"   rms8 {np.sqrt((cen(full[:, :8] / M[:, None]) ** 2).mean()):7.2f}")

    P("\nkinds of answers, as shares of all quiet states (wrong = maximum + third + other_old + x8 + x9;"
      " older/younger = wrong and named input older/younger than the runner-up; neg = wrong and named input < 0)")
    P(f"  {'zeroed':<7}{'acc':>8}{'wrong':>8}{'maximum':>9}{'third':>8}{'oth_old':>9}{'x8':>8}{'x9':>8}"
      f"{'older':>8}{'younger':>9}{'neg':>8}{'broke':>8}{'fixed':>8}{'top named (share of errors)':>30}")
    answers = {}
    for name, s in [("nothing", full)] + [(nm, full - sc[:, c]) for c, nm in enumerate(PARTS)]:
        a = s.argmax(1)
        answers[name] = a
        k = kinds(a, x, st)
        w = a != pS
        cnt = np.bincount(a[w], minlength=10) / max(w.sum(), 1)
        top = "  ".join(f"x{p}:{cnt[p]:.2f}" for p in np.argsort(-cnt)[:3])
        P(f"  {name:<7}{1 - k['wrong']:>8.4f}{k['wrong']:>8.4f}{k['maximum']:>9.4f}{k['third']:>8.4f}{k['other_old']:>9.4f}"
          f"{k['x8']:>8.4f}{k['x9']:>8.4f}{k['older']:>8.4f}{k['younger']:>9.4f}{k['neg']:>8.4f}"
          f"{((base == pS) & w).mean():>8.4f}{((base != pS) & ~w).mean():>8.4f}   {top}")

    if dist == "uniform":
        continue
    P("\nerror rate by the position of the runner-up (columns x0..x7; last row = share of quiet states)")
    for name, a in answers.items():
        P(f"  {name:<7}" + "".join(f"{np.mean(a[pS == p] != p):>8.3f}" for p in range(8)))
    P(f"  {'share':<7}" + "".join(f"{np.mean(pS == p):>8.3f}" for p in range(8)))

    P("\nerror rate by the position of the maximum (columns x0..x7)")
    for name, a in answers.items():
        P(f"  {name:<7}" + "".join(f"{np.mean((a != pS)[st['pM'] == p]):>8.3f}" for p in range(8)))

    P("\nerror rate by S/M (bins 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-0.9, 0.9-1) and by (S-T)/M (<0.02, 0.02-0.05,"
      " 0.05-0.1, 0.1-0.2, 0.2-0.5, >0.5; T counted as it is)")
    r, g = st["S"] / M, (st["S"] - st["T3"]) / M
    rb, gb = np.digitize(r, [0.2, 0.4, 0.6, 0.8, 0.9]), np.digitize(g, [0.02, 0.05, 0.1, 0.2, 0.5])
    for name, a in answers.items():
        w = a != pS
        P(f"  {name:<7}" + "".join(f"{w[rb == b].mean():>7.3f}" for b in range(6)) + "   |"
          + "".join(f"{w[gb == b].mean():>7.3f}" for b in range(6)))

    P("\nnamed position minus runner-up position, shares of the errors (columns -7..-1, +1..+9 pooled as: <=-3, -2, -1, +1, +2, >=+3)")
    for name, a in answers.items():
        w = a != pS
        d = (a - pS)[w]
        P(f"  {name:<7}" + "".join(f"{v:>8.3f}" for v in [(d <= -3).mean(), (d == -2).mean(), (d == -1).mean(),
                                                           (d == 1).mean(), (d == 2).mean(), (d >= 3).mean()]))

    P("\nnamed position, shares of the errors (columns x0..x9)")
    for name, a in answers.items():
        w = a != pS
        P(f"  {name:<7}" + "".join(f"{v:>7.3f}" for v in np.bincount(a[w], minlength=10) / w.sum()))

    P("\nmargin of the runner-up's entry over a rival's entry, part by part, in units of M: mean (and 5% quantile) over quiet"
      "\nstates of (s^c[pS] - s^c[rival]) / M.  rivals: maximum, third, x8, x9 (x8, x9 only where not the third),"
      " mean of the old entries outside the top three")
    ar = np.arange(n)
    oth = np.ones((n, 10), bool)
    oth[:, 8:] = False
    for key in ("pM", "pS", "pT"):
        oth[ar, st[key]] = False
    cols = {"maximum": (st["pM"], None), "third": (st["pT"], None), "x8": (np.full(n, 8), st["pT"] != 8),
            "x9": (np.full(n, 9), st["pT"] != 9)}
    P(f"  {'part':<7}" + "".join(f"{c_:>18}" for c_ in list(cols) + ["other old"]))
    for name, s in [(nm, sc[:, c]) for c, nm in enumerate(PARTS)] + [("full", full)]:
        row = ""
        for p_, sel in cols.values():
            d = (s[ar, pS] - s[ar, p_]) / M
            d = d if sel is None else d[sel]
            row += f"{d.mean():>9.2f} ({np.quantile(d, 0.05):>6.2f})"
        has = oth.any(1)
        d = ((s[ar, pS] - (s * oth).sum(1) / np.maximum(oth.sum(1), 1)) / M)[has]
        P(f"  {name:<7}{row}{d.mean():>9.2f} ({np.quantile(d, 0.05):>6.2f})")

    # ------------------------------------------------------------ part 2 and 3: all subsets, on the first N_SUB quiet states
    m = min(N_SUB, n)
    sc32, pSm = sc[:m].astype(np.float32), pS[:m]
    masks = np.array(list(itertools.product([0, 1], repeat=12)), dtype=np.float32)       # 1 = kept
    acc = np.empty(len(masks))
    for i in range(0, len(masks), 32):
        s = np.einsum("kc,ncp->knp", masks[i:i + 32], sc32)
        acc[i:i + 32] = (s.argmax(-1) == pSm).mean(1)
    kept = masks.astype(bool)
    idx = {tuple(k): i for i, k in enumerate(kept)}
    acc_zero = lambda zs: acc[idx[tuple(nm not in zs for nm in PARTS)]]
    a0 = acc_zero(())
    P(f"\n================ subsets, first {m} quiet states (normal).  nothing zeroed: {a0:.4f}")
    P("\naccuracy with two parts zeroed (diagonal: one part)")
    P("  " + " " * 7 + "".join(f"{nm:>8}" for nm in PARTS))
    for a_ in PARTS:
        P(f"  {a_:<7}" + "".join(f"{acc_zero({a_, b_}):>8.3f}" for b_ in PARTS))
    P("\ninteraction: drop(a, b) - drop(a) - drop(b), in percentage points (positive = worse together than the sum)")
    P("  " + " " * 7 + "".join(f"{nm:>8}" for nm in PARTS))
    for a_ in PARTS:
        P(f"  {a_:<7}" + "".join(f"{'':>8}" if a_ == b_ else
                                 f"{100 * (acc_zero({a_}) + acc_zero({b_}) - a0 - acc_zero({a_, b_})):>8.1f}" for b_ in PARTS))
    P("\nbest sets of parts to KEEP, by number kept (top 3 each)")
    nk = kept.sum(1)
    for k in range(1, 13):
        ii = np.where(nk == k)[0]
        for i in ii[np.argsort(-acc[ii])[:3]]:
            P(f"  keep {k:>2}: {acc[i]:.4f}  " + " ".join(nm for nm, kk in zip(PARTS, kept[i]) if kk))
    P("\nworst sets of parts to ZERO, by number zeroed (top 3 each, up to 3)")
    for k in range(1, 4):
        ii = np.where(nk == 12 - k)[0]
        for i in ii[np.argsort(acc[ii])[:3]]:
            P(f"  zero {k:>2}: {acc[i]:.4f}  " + " ".join(nm for nm, kk in zip(PARTS, kept[i]) if not kk))
    P("\nkeeping one part only / keeping the tape + one more / keeping groups")
    for nm in PARTS:
        P(f"  only {nm:<7}{acc_zero(set(PARTS) - {nm}):.4f}")
    groups = {"tape (alt short h2 h3)": TAPE, "tape + trans": TAPE + ["trans"], "tape + trans + runner": TAPE + ["trans", "runner"],
              "tape + trans + runner + clock": TAPE + ["trans", "runner", "clock"], "all 9 modes": NAMES,
              "rest (level runner clock trans echo n4 n5 n9)": [p for p in PARTS if p not in TAPE]}
    for zs in (["level", "runner", "echo"], ["level", "echo"], ["n5", "level"], ["short", "clock", "level"]):
        groups["all but " + " ".join(zs)] = [p for p in PARTS if p not in zs]
    for nm, g_ in groups.items():
        P(f"  keep {nm:<48}{acc_zero(set(PARTS) - set(g_)):.4f}")

out = "\n".join(lines)
print(out)
(HIDE / "outputs" / "e49_quiet_ablation.txt").write_text(out + "\n", encoding="utf-8")
