"""E39. The lead's own check of three results of the decoding investigation (t1_decoding) used in tape_v2.md.
 1. Making the tape one quiet step older (each tape coordinate times its eigenvalue) moves the answer one position.
 2. The runner-up's age is readable from the tape and not from the rest; the maximum's age the other way round.
 3. The phase of the short coordinate follows the runner-up's age.
Quiet final states of N(0,1) sequences.   Run: python -B hide/e39_tape_checks.py > hide/outputs/e39_tape_checks.txt"""
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from tape_common import *

x = sample(400_000, 3939)
h = run(x)[:, 9]
st = prefix_stats(x, 9)
q = st["quiet"]
h, pM, pS, M, S = h[q], st["pM"][q], st["pS"][q], st["M"][q], st["S"][q]
c = tape_coords(h)
print(f"{q.sum()} quiet final states of {len(x)}; the network names the runner-up in {np.mean(answer(h) == pS):.3f}")

# ---- 1. the tape one quiet step older
lam = np.array([LAM["alt"].real] + [LAM[n] for n in ("short", "h2", "h3")])
def aged(c, which):                                   # multiply the chosen modes' coordinates by their eigenvalue
    out = c.copy()
    if "alt" in which:
        out[:, 0] *= lam[0].real
    for j, n in enumerate(("short", "h2", "h3")):
        if n in which:
            z = (c[:, 1 + 2 * j] + 1j * c[:, 2 + 2 * j]) * lam[1 + j]
            out[:, 1 + 2 * j], out[:, 2 + 2 * j] = z.real, z.imag
    return out
ok = pS >= 1                                          # the position one step older than the runner-up exists
print(f"\n1. tape coordinates times their eigenvalues ({ok.sum()} states where the position p_S - 1 exists)")
print("   modes changed            answer = p_S - 1   answer = p_S   (same with the state clipped at zero)   share with a negative unit")
for which in (("alt", "short", "h2", "h3"), ("short",), ("h2",), ("h3",), ("alt",), ("short", "h2", "h3")):
    hn = set_tape(h[ok], aged(c[ok], which))
    a, ac = answer(hn), answer(np.maximum(hn, 0))
    print(f"   {'+'.join(which):22s}   {np.mean(a == pS[ok] - 1):.3f}              {np.mean(a == pS[ok]):.3f}          "
          f"({np.mean(ac == pS[ok] - 1):.3f} / {np.mean(ac == pS[ok]):.3f})               {np.mean((hn < -0.01 * M[ok, None]).any(1)):.2f}")
onmax = ok & (pS - 1 == pM)
hn = set_tape(h[onmax], aged(c[onmax], ("alt", "short", "h2", "h3")))
print(f"   when p_S - 1 is the maximum's own position ({onmax.sum()} states): answer = p_S - 1 in {np.mean(answer(hn) == pS[onmax] - 1):.3f}")

# ---- 2. decoding the two ages and S/M from the tape and from the rest (scale removed by each source's own norm)
rest = np.concatenate([np.stack([np.real(v) if not np.iscomplexobj(v) else v.real for v in
                                 (coords(h)[n] for n in ("level", "runner", "trans", "echo"))], 1),
                       np.stack([coords(h)["clock"].real, coords(h)["clock"].imag], 1), h[:, PULSE]], 1)
src = {"tape": c / np.linalg.norm(c, axis=1, keepdims=True), "rest": rest / np.linalg.norm(rest, axis=1, keepdims=True),
       "full state": h / np.linalg.norm(h, axis=1, keepdims=True)}
n = len(h); tr, te = np.arange(n) < int(0.75 * n), np.arange(n) >= int(0.75 * n)
sub = np.flatnonzero(tr)[:80_000]
print(f"\n2. decoding on held-out states (train {tr.sum()}, test {te.sum()}; flexible decoder trained on {len(sub)})")
for name, y in (("age of the runner-up", 9 - pS), ("age of the maximum", 9 - pM)):
    print(f"   {name}: majority class {np.bincount(y[te]).max() / te.sum():.3f}")
    for s_, X in src.items():
        lin = LogisticRegression(max_iter=300).fit(X[tr], y[tr]).score(X[te], y[te])
        flex = HistGradientBoostingClassifier(max_iter=120, random_state=0).fit(X[sub], y[sub]).score(X[te], y[te])
        print(f"      from the {s_:10s}: linear {lin:.3f}   flexible {flex:.3f}")
y = S / M
for s_, X in src.items():
    r2 = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[sub], y[sub]).score(X[te], y[te])
    print(f"   S/M from the {s_:10s}: flexible R2 {r2:.3f}")

# ---- 3. phase of the short coordinate against the runner-up's age
z = c[:, 1] + 1j * c[:, 2]
aS = 9 - pS
w = np.angle(LAM["short"])
print(f"\n3. short coordinate: |mean of (z/|z|) exp(-i w a_S)| = {abs(np.mean(z / np.abs(z) * np.exp(-1j * w * aS))):.3f}  (1 = exact; w = {np.degrees(w):.2f} deg)")
print("   a_S :   circular mean of arg z - w a_S (deg)   resultant length")
for a in range(2, 10):
    u = (z / np.abs(z) * np.exp(-1j * w * aS))[aS == a]
    print(f"   {a}   :   {np.degrees(np.angle(u.mean())) % 360:7.1f}                            {abs(u.mean()):.2f}")
