"""Runner, 2026-12-30 (angles). Step 16: is the whole state a mixture of TWO patterns, each known from one 0/1 sequence?

    h(x) = S h(1 at both top places) + (M - S) h(1 at the maximum's place)          (nothing fitted; Lyra's cut by heights, only the top two kept)

State after 9 random inputs and one 0.  Compared per state, everything divided by M.  Left = sum over neurons of the mean squared error / sum of the variances (1 = as bad as a constant);
length = rms error / rms length of the state.
Rivals: M h(1 at the maximum) alone; S h(1 at the runner-up) + M h(1 at the maximum) ... two separate items that add; three heights (with the third largest T); all heights.
Control: the two places drawn at random (values kept).   Same for the scores of old places only (what is shown).
Guess: ours 15% of the variance left (length 0.15), two separate items 60%.
Output: o16_two_patterns.txt"""
import numpy as np

from nets import HERE, load

P = load(); T, N = 9, 60_000; rng = np.random.default_rng(105); X = rng.standard_normal((N, T)); X = np.c_[X, np.zeros(N)]; R = np.arange(N); q = np.argsort(-X[:, :T], 1); V = np.maximum(np.take_along_axis(X[:, :T], q, 1), 0); M, S, Th = V[:, 0], V[:, 1], V[:, 2]
k = S > .2 * M; X, q, V, M, S, Th = X[k], q[k], V[k], M[k], S[k], Th[k]; N = len(M); R = np.arange(N); D = np.load(HERE / "o6_holders.npz"); best = [int(j) for j in D["keep"][np.argsort(-D["acc"])] if j > 1][:8]; mid = [int(j) for j in D["keep"][(D["acc"] >= .90) & (D["acc"] < .93)][:40]]


def marks(*places):
    B = np.zeros((N, T + 1))
    for p in places:
        B[R, p] = 1
    return B


rp = np.argsort(rng.random((N, T)), 1); m, s, t3 = q[:, 0], q[:, 1], q[:, 2]; IN = {"x": X, "M": marks(m), "MS": marks(m, s), "S": marks(s), "MST": marks(m, s, t3), "rM": marks(rp[:, 0]), "rMS": marks(rp[:, 0], rp[:, 1]), "zero neg": np.maximum(X, 0)}


def net(j):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; H = {}
    for nm, B in IN.items():
        h = np.zeros((N, 16))
        for t in range(T + 1):
            h = np.maximum(B[:, t, None] * w + h @ W.T, 0)
        H[nm] = h
    h, c = H["x"] / M[:, None], lambda v: (v / M)[:, None]; G = {"S (both) + (M - S) (max)": c(S) * H["MS"] + c(M - S) * H["M"], "with the third largest": c(Th) * H["MST"] + c(S - Th) * H["MS"] + c(M - S) * H["M"], "M (max) alone": H["M"], "two items: M (max) + S (runner-up)": H["M"] + c(S) * H["S"], "control: random places": c(S) * H["rMS"] + c(M - S) * H["rM"]}
    var, res = h.var(0).sum(), []; Uo = U[:8] - U[:8].mean(0); so = h @ Uo.T
    for g in G.values():
        res.append((((h - g) ** 2).mean(0).sum() / var, np.sqrt(((h - g) ** 2).sum(1).mean() / (h ** 2).sum(1).mean()), ((so - g @ Uo.T) ** 2).mean(0).sum() / so.var(0).sum()))
    return list(G), np.array(res)


out = [f"{N:,} states (S > 0.2 M) after {T} inputs and one 0;  each cell: variance left | error / length | variance left in the scores of the eight old places"]; nm, a = net(0); rows = {"ours": a}
for j in best:
    rows[f"net {j}"] = net(j)[1]
z = np.array([net(j)[1] for j in mid[:20]]); rows["20 nets 0.90-0.93, median"] = np.median(z, 0); out.append(f"{'':28s}" + "".join(f"{n:>38s}" for n in nm))
for r, v in rows.items():
    out.append(f"{r:28s}" + "".join(f"{f'{x[0]:.3f} | {x[1]:.3f} | {x[2]:.3f}':>38s}" for x in v))
txt = "\n".join(out); print(txt); (HERE / "o16_two_patterns.txt").write_text(txt + "\n", encoding="utf-8")
