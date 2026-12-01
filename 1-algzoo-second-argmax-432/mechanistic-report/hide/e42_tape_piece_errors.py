"""Which quiet final states does the tape piece of the scores get wrong, and can that be predicted? (2026-11-24)

    answer_tape = argmax of s_tape = U (tape part of h_9), over all ten entries.
`python -B e42_tape_piece_errors.py list` prints 20 random failures; without argument it prints the statistics.
Output: outputs/e42_tape_piece_errors.txt (statistics), outputs/e42_failures.txt (the list)
"""
from tape_common import *

N_SEQ = 1_000_000
x = sample(N_SEQ, 42)
h = run(x)[:, 9]
st = prefix_stats(x, 9)
q = st["quiet"]
x, h = x[q], h[q]
st = {k: v[q] for k, v in st.items()}
M, S, T3, pM, pS, pT = (st[k] for k in ("M", "S", "T3", "pM", "pS", "pT"))
full, tape = h @ U.T, tape_scores(h)
a_tape, a_full = tape.argmax(1), full.argmax(1)
wrong = a_tape != pS
rank = (x > np.take_along_axis(x, a_tape[:, None], 1)).sum(1) + 1      # rank of the input the tape piece names
ar = np.arange(len(x))


def show(i):
    cells = []
    for p in range(10):
        mark = "M" if p == pM[i] else "S" if p == pS[i] else "T" if p == pT[i] else " "
        cells.append(f"{x[i, p]:6.2f}{mark}")
    return (" ".join(cells) + f" | tape names x{a_tape[i]} (rank {rank[i]}), full network x{a_full[i]}"
            + (" ok" if a_full[i] == pS[i] else " WRONG"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        rng = np.random.default_rng(0)
        idx = rng.choice(np.flatnonzero(wrong), 20, replace=False)
        head = " ".join(f"   x{p}  " for p in range(10))
        out = "\n".join([head] + [show(i) for i in idx])
        print(out)
        (HIDE / "outputs" / "e42_failures.txt").write_text(out + "\n", encoding="utf-8")
        sys.exit()

    L = []
    P = lambda s="": L.append(s)
    gap = (S - T3) / M                                   # lead of the runner-up over the third, in units of the maximum
    P(f"{len(x)} quiet final states, N(0,1).  tape piece wrong: {wrong.mean():.4f}   full network wrong: {(a_full != pS).mean():.4f}")
    P(f"of the tape piece's errors: full network right in {np.mean(a_full[wrong] == pS[wrong]):.3f}")

    P("\nerror rate of the tape piece by position of the runner-up (columns) and of the maximum (rows)")
    P("pM/pS " + " ".join(f"{p:>6}" for p in range(8)) + "    all")
    for m in range(8):
        row = [f"{wrong[(pM == m) & (pS == s)].mean():6.3f}" if m != s else "     -" for s in range(8)]
        P(f"{m:>5} " + " ".join(row) + f" {wrong[pM == m].mean():6.3f}")
    P("  all " + " ".join(f"{wrong[pS == s].mean():6.3f}" for s in range(8)))
    P("share of all errors, by position of the runner-up: " + " ".join(f"{np.mean(pS[wrong] == s):.3f}" for s in range(8)))
    P("share of all states, by position of the runner-up: " + " ".join(f"{np.mean(pS == s):.3f}" for s in range(8)))

    P("\nwhich position the tape piece names when wrong (rows: position of the runner-up; columns: named position), share of that row's errors")
    for s in range(8):
        k = wrong & (pS == s)
        P(f"pS={s} " + " ".join(f"{np.mean(a_tape[k] == p):6.3f}" for p in range(10)))

    P("\nwhat the named input is, among errors: maximum {:.3f}, third {:.3f}, rank 4+ {:.3f}".format(
        np.mean(rank[wrong] == 1), np.mean(rank[wrong] == 3), np.mean(rank[wrong] >= 4)))
    for s_is_7 in (True, False):
        k = wrong & ((pS == 7) == s_is_7)
        P(f"  runner-up at x7: {s_is_7}:  n = {k.sum()},  maximum {np.mean(rank[k] == 1):.3f}, third {np.mean(rank[k] == 3):.3f}, rank 4+ {np.mean(rank[k] >= 4):.3f}, names x0 {np.mean(a_tape[k] == 0):.3f}")

    P("\nerror rate by lead of the runner-up over the third, (S - T)/M, split by runner-up at x7 or older")
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 10]
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (gap >= lo) & (gap < hi)
        P(f"  {lo:4.2f}-{hi:5.2f}: share {b.mean():.3f}   pS=7: {wrong[b & (pS == 7)].mean():.3f}   pS<7: {wrong[b & (pS < 7)].mean():.3f}   full net pS<7: {(a_full != pS)[b & (pS < 7)].mean():.3f}")

    P("\nerror rate by S/M, split the same way")
    edges = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (S / M >= lo) & (S / M < hi)
        P(f"  {lo:4.2f}-{hi:5.2f}: share {b.mean():.3f}   pS=7: {wrong[b & (pS == 7)].mean():.3f}   pS<7: {wrong[b & (pS < 7)].mean():.3f}")

    out = "\n".join(L)
    print(out)
    (HIDE / "outputs" / "e42_tape_piece_errors.txt").write_text(out + "\n", encoding="utf-8")
