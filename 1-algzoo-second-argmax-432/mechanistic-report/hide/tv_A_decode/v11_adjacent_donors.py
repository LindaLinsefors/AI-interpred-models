"""v11: ATTACK on 'the answer follows the tape, not anything in the rest' at EARLIER steps.  My own code, seed 1111, numpy only.
v3 part B found that a tape made one resting step older at step t (c_m -> lam_m c_m) moves the final answer by one position in
only 43-86% for t = 4..8, although a real donor tape with another a_S is followed in 88-90%.  Two readings:
   (1) the rest also knows the runner-up's age and re-writes a tape that disagrees with it by one step;
   (2) the artificially advanced tape is a poor imitation of a real tape (wrong amplitudes, state off the reachable set).
Test: REAL donor tapes whose runner-up is exactly one step older or younger (or 2, 3 steps), same step t, same a_M, tape scaled
by M_rec / M_don; run continued on the recipient's real later inputs.  Only 'calm' cases: no later input above the
recipient's runner-up nor above the donor's (in the recipient's units).  Under (1) adjacent real donors fail like the
advanced tape; under (2) they succeed like the other donors.
300,000 N(0,1) sequences, quiet states of t = 4..9.
Output: v11_adjacent_donors.txt"""
from vcommon import *

out = Tee(__file__.replace(".py", ".txt"))
x, H, seq, step, st, hq = pooled(300_000, 1111, steps=range(4, 10))
M, S, aM, aS, pS, pM = (st[k] for k in ("M", "S", "aM", "aS", "pS", "pM"))
c = tape_coords(hq); rng = np.random.default_rng(3); base = answer(H[:, 9])
later = np.where(np.arange(10)[None] > step[:, None], x[seq], -np.inf).max(1)
key = step * 100 + aM * 10 + aS; o = np.argsort(key, kind="stable"); ks = key[o]
out(f"300000 sequences (seed 1111); quiet states t = 4..9: {len(seq)}")


def donor(delta):
    """a random state of the same step and a_M whose runner-up's age is a_S + delta."""
    want = key + delta; lo, hi = np.searchsorted(ks, want), np.searchsorted(ks, want, side="right")
    d = o[np.minimum(lo + (rng.random(len(want)) * (hi - lo)).astype(int), len(o) - 1)]
    return d, (hi > lo) & (aS + delta != aM) & (aS + delta >= 2) & (aS + delta <= step)


def final(hn, k, t):
    return answer(hn) if t == 9 else answer(run(x[seq[k], t + 1:], h0=hn)[:, -1])


out("final answer = tape owner's runner-up position / rest owner's runner-up position (n);  'adv' = tape made one resting step older, on the recipients of the +1 column")
out(f"   {'t':>2s} {'untouched = p_S':>16s}" + "".join(f"{'donor a_S ' + f'{dl:+d}':>26s}" for dl in (1, -1, 2, -2, 3)) + f"{'adv: p_S - 1 / p_S':>24s}{'adv clipped':>14s}")
for t in range(4, 10):
    row, adv = "", ""
    for dl in (1, -1, 2, -2, 3):
        d, ok = donor(dl)
        k = np.flatnonzero(ok & (step == t) & (later < S) & (later < S[d] * M / M[d])); dk = d[k]
        if len(k) < 200: row += f"{'-':>26s}"; continue
        a = final(set_tape(hq[k], c[dk] * (M[k] / M[dk])[:, None]), k, t)
        row += f"{np.mean(a == pS[dk]):12.3f} / {np.mean(a == pS[k]):.3f} ({len(k):5d})"
        if dl == 1:
            hn = set_tape(hq[k], advance(c[k], 1)); a1, a1c = final(hn, k, t), final(np.maximum(hn, 0), k, t)
            adv = f"{np.mean(a1 == pS[k] - 1):14.3f} / {np.mean(a1 == pS[k]):.3f}{np.mean(a1c == pS[k] - 1):14.3f}"
            unt = np.mean(base[seq[k]] == pS[k])
    out(f"   {t:2d} {unt:16.3f}{row}{adv}")
