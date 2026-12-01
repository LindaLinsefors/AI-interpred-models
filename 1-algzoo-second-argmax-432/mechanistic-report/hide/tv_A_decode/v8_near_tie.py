"""v8: ATTACK on 'the tape flags inputs close to the runner-up'.  My own code, seed 808, quiet final states of 400,000 sequences.
For each age a = 2..9, on states where the input of that age is neither maximum nor runner-up:  flag = (S - x) / M < 0.1.
  1. linear decoder (logistic regression on c/|c|): ROC AUC, and AVERAGE PRECISION (the flag is rare, so AUC flatters).
  2. who are the positives: share that are the third largest.
  3. the same decoder scored only on states where that input is NOT the third (positives = fourth or lower, yet within 0.1 M).
  4. alternative explanation, no training: the score difference of the tape piece itself, s_tape[9 - a] - s_tape[9 - a_S]
     (the 'clipped comparison with the runner-up' of the earlier drafts), and the same from the full scores.
     If 4 is as good as 1, the flag is the known comparison and nothing new.
Output: v8_near_tie.txt"""
from vcommon import *
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as aps, roc_auc_score as auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 808)
M, S, aM, aS, aT, pS = (st[k] for k in ("M", "S", "aM", "aS", "aT", "pS"))
B = len(x); ntr = int(0.75 * B); ar = np.arange(B); c = tape_coords(h); X = c / np.linalg.norm(c, axis=1, keepdims=True)
s_tape, s_full = tape13(c) @ U[:, ORD].T, h @ U.T
out(f"quiet final states {B} (seed 808); train {ntr}, test {B - ntr}")


def one(a):
    k = (aM != a) & (aS != a); y = ((S - x[:, 9 - a]) / M < 0.1).astype(int)
    tr, te = np.flatnonzero(k & (ar < ntr)), np.flatnonzero(k & (ar >= ntr))
    p = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=400)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    d_t, d_f = (s_tape[te, 9 - a] - s_tape[te, pS[te]]), (s_full[te, 9 - a] - s_full[te, pS[te]])
    nt = aT[te] != a
    return (len(te), y[te].mean(), auc(y[te], p), aps(y[te], p), (aT[te] == a)[y[te] == 1].mean(), y[te][nt].mean(), auc(y[te][nt], p[nt]), aps(y[te][nt], p[nt]),
            auc(y[te], d_t), aps(y[te], d_t), auc(y[te], d_f), aps(y[te], d_f))


out("age  n_test  base rate | linear decoder: AUC  av.prec. | positives that are the third | not-the-third only: base rate  AUC  av.prec. |"
    " tape-piece difference (no training): AUC  av.prec. | full-score difference: AUC  av.prec.")
for a, r in zip(range(2, 10), Parallel(n_jobs=8)(delayed(one)(a) for a in range(2, 10))):
    out(f"{a:3d} {r[0]:7d} {r[1]:9.3f} | {r[2]:19.3f} {r[3]:8.3f} | {r[4]:28.3f} | {r[5]:29.4f} {r[6]:5.3f} {r[7]:8.3f} | {r[8]:35.3f} {r[9]:8.3f} | {r[10]:26.3f} {r[11]:8.3f}")
