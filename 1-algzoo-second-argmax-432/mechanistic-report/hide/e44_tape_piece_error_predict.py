"""Can the tape piece's errors on quiet final states be predicted from the inputs? (2026-11-24)

Gradient boosting fitted on 300,000 quiet final states and tested on the others, for growing sets of features.
All values are divided by the maximum M (the network is scale-equivariant).
Output: outputs/e44_tape_piece_error_predict.txt
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from e42_tape_piece_errors import *

xs = x / M[:, None]
gap = (S - T3) / M
onehot = lambda p: np.eye(10)[p][:, :8]
feats = {
    "position of S": onehot(pS),
    "positions of M, S": np.c_[onehot(pM), onehot(pS)],
    "+ S/M": np.c_[onehot(pM), onehot(pS), S / M],
    "+ position and value of T": np.c_[onehot(pM), onehot(pS), S / M, np.eye(10)[pT], T3 / M],
    "+ x8, x9": np.c_[onehot(pM), onehot(pS), S / M, np.eye(10)[pT], T3 / M, xs[:, 8:]],
    "+ all ten inputs": np.c_[onehot(pM), onehot(pS), S / M, np.eye(10)[pT], T3 / M, xs],
}
n_fit = 300_000
tr, te = slice(0, n_fit), slice(n_fit, None)
y = wrong
L = [f"{len(x)} quiet final states; fitted on {n_fit}, tested on {len(x) - n_fit}. tape piece wrong in {y[te].mean():.4f} of the test states",
     f"{'features':<28}{'AUC':>7}{'correct':>9}{'flagged':>9}{'precision':>11}{'recall':>8}"]
for name, F in feats.items():
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(F[tr], y[tr])
    p = clf.predict_proba(F[te])[:, 1]
    f = p > 0.5
    L.append(f"{name:<28}{roc_auc_score(y[te], p):7.3f}{np.mean(f == y[te]):9.3f}{f.mean():9.3f}{y[te][f].mean():11.3f}{f[y[te]].mean():8.3f}")
    if name == "+ all ten inputs":
        np.save(HIDE / "e44_p_wrong.npy", p)
L.append("always 'right':             " + f"{'':7}{1 - y[te].mean():9.3f}")

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e44_tape_piece_error_predict.txt").write_text(out + "\n", encoding="utf-8")
