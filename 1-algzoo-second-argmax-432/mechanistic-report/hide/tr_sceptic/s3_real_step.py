"""s3: is the tape of the next quiet state the aged tape (coordinates times eigenvalues)?
Sequences whose state at step 8 is quiet and whose x_9 is below the runner-up, so the state at step 9 is quiet with
the same maximum and runner-up, one step older.  Everything is on-distribution (real 10-step sequences).
At step 8 the runner-up reads at score index p_S + 1 (zero-prefix identity); at step 9 at index p_S."""
from sc import *
import tape_common as tc

lamv = [tc.LAM["alt"].real] + [tc.LAM[n] for n in ("short", "h2", "h3")]


def age_coords(c):
    out = c.copy()
    out[:, 0] *= lamv[0]
    for j in range(3):
        z = (c[:, 1 + 2 * j] + 1j * c[:, 2 + 2 * j]) * lamv[1 + j]
        out[:, 1 + 2 * j], out[:, 2 + 2 * j] = z.real, z.imag
    return out


def qs(v):
    return "  ".join(f"{q:.2f}" for q in np.quantile(v, [.1, .25, .5, .75, .9]))


for dist in ("normal", "uniform"):
    x = sample(600_000, 73, dist)
    s8 = stats(x, 8)
    m = s8["quiet"] & (x[:, 9] < s8["S"])
    x, s8 = x[m], sub(s8, m)
    H = run(x)
    h8, h9 = H[:, 8], H[:, 9]
    pS, M, S, x9 = s8["pS"], s8["M"], s8["S"], x[:, 9]
    c8, c9 = tc.tape_coords(h8), tc.tape_coords(h9)
    ca = age_coords(c8)
    nrm = lambda a: np.sqrt((a ** 2).sum(1))
    print(f"\n==================== inputs: {dist}: {len(x)} sequences (quiet at 8, x_9 < S) ====================")
    print("functional comparison (share of states whose top score entry is the runner-up's entry of that step)")
    print(f"   real h_9, answer = p_S                                   : {np.mean(ans(h9) == pS):.3f}")
    print(f"   real h_8, running answer = p_S + 1                       : {np.mean(ans(h8) == pS + 1):.3f}")
    print(f"   rest(h_8) + AGED tape(h_8): top entry = p_S (one older)  : {np.mean(ans(aged(h8)) == pS):.3f}   stays at p_S + 1: {np.mean(ans(aged(h8)) == pS + 1):.3f}")
    print(f"   rest(h_8) + REAL next tape(h_9): top entry = p_S         : {np.mean(ans(hybrid(h8, h9)) == pS):.3f}   stays at p_S + 1: {np.mean(ans(hybrid(h8, h9)) == pS + 1):.3f}")
    hyA = rest_part(h9) + tape_part(aged(h8))
    print(f"   rest(h_9) + AGED tape(h_8), answer = p_S                 : {np.mean(ans(hyA) == pS):.3f}   (real h_9: {np.mean(ans(h9) == pS):.3f});  answer differs from real h_9's in {np.mean(ans(hyA) != ans(h9)):.3f}")
    hy0 = rest_part(h9) + tape_part(h8)
    print(f"   rest(h_9) + UNAGED tape(h_8), answer = p_S               : {np.mean(ans(hy0) == pS):.3f}   answer = p_S + 1: {np.mean(ans(hy0) == pS + 1):.3f}")
    print("size of the difference between the real next tape c_9 and the aged tape lam*c_8 (7 coordinates, gauge of tape_common)")
    rel = nrm(c9 - ca) / nrm(c9)
    print(f"   |c_9 - lam c_8| / |c_9|   quantiles 10 25 50 75 90 %: {qs(rel)}")
    print(f"   |c_9 - c_8| / |c_9| (no ageing at all)              : {qs(nrm(c9 - c8) / nrm(c9))}")
    print(f"   pooled: sum|c_9 - lam c_8|^2 / sum|c_9|^2 = {((c9 - ca) ** 2).sum() / (c9 ** 2).sum():.3f};  in units of M: rms|c_9 - lam c_8|/M = {np.sqrt((((c9 - ca) / M[:, None]) ** 2).sum(1).mean()):.2f}, rms|c_9|/M = {np.sqrt(((c9 / M[:, None]) ** 2).sum(1).mean()):.2f}")
    names = ["alt", "short", "h2", "h3"]; sl = [slice(0, 1), slice(1, 3), slice(3, 5), slice(5, 7)]
    print("   per mode, sum|c_9 - lam c_8|^2 / sum|c_9|^2: " + "  ".join(f"{n} {((c9[:, s_] - ca[:, s_]) ** 2).sum() / (c9[:, s_] ** 2).sum():.3f}" for n, s_ in zip(names, sl)))
    # tape piece of the score differences: real vs aged
    ar = np.arange(len(x))
    print("by the size of the new input x_9 (r = x_9 / S):")
    print("   bin                 share   median rel. diff   pooled ratio   aged-tape hybrid differs from real h_9   real h_9 right")
    r = x9 / S
    for lab, mm in (("x_9 < -0.5 M", x9 < -0.5 * M), ("-0.5 M <= x_9 < 0", (x9 >= -0.5 * M) & (x9 < 0)), ("0 <= r < 0.5", (r >= 0) & (r < .5)),
                    ("0.5 <= r < 0.75", (r >= .5) & (r < .75)), ("0.75 <= r < 0.9", (r >= .75) & (r < .9)), ("0.9 <= r < 1", r >= .9)):
        print(f"   {lab:18s}  {mm.mean():.3f}   {np.median(rel[mm]):.2f}               {((c9[mm] - ca[mm]) ** 2).sum() / (c9[mm] ** 2).sum():.3f}          "
              f"{np.mean(ans(hyA[mm]) != ans(h9[mm])):.3f}                                 {np.mean(ans(h9[mm]) == pS[mm]):.3f}")
    # gate pattern: how many of the 13 ordinary units are off / pulse units on at step 9 (the step is 'resting' only if none)
    off = (h9[:, ORD] <= 0).sum(1); pul = (h9[:, PULSE] > 0).sum(1); pul8 = (h8[:, PULSE] > 0).any(1)
    exact = (off == 0) & ~pul8
    print(f"   exact resting step (all 13 ordinary units on at step 9, pulse units off at step 8): {exact.mean():.3f} of these sequences;"
          f" median rel. diff there {np.median(rel[exact]) if exact.any() else float('nan'):.2f}")
