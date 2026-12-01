"""Upper bound on V(q) = E[Var(y | q)] for a subset q of {Mp, Sp, M, S}: the held-out mean squared
residual of a flexible regression of y on functions of q (least squares on the features, then
gradient-boosted trees on its residual).  Naturally sampled states only.  Called by run_modal.py."""
import sys
sys.dont_write_bytecode = True
import time
from itertools import combinations
import numpy as np
from data import NAMES, simulate

N_TRAIN, N_VAL, N_TEST = 1_000_000, 200_000, 1_000_000   # sequences; 8 states each
SEEDS = dict(train=11, val=12, test=13)
EQUAL = [("S", "Sp"), ("M", "Mp"), ("S", "Mp")]           # the equalities that can hold
SUBSETS = [list(q) for k in (1, 2, 3, 4) for q in combinations(NAMES, k)]
CONFIGS = {"small": dict(max_leaf_nodes=31, learning_rate=0.1),
           "slow": dict(max_leaf_nodes=31, learning_rate=0.03),
           "medium": dict(max_leaf_nodes=127, learning_rate=0.1),
           "large": dict(max_leaf_nodes=511, learning_rate=0.05)}


def features(vals, q):
    """Functions of the values in q only: values, positive parts, pairwise differences, equalities."""
    c = {n: vals[:, NAMES.index(n)] for n in q}
    f = [c[n] for n in q] + [np.maximum(c[n], 0) for n in q]
    f += [c[a] - c[b] for a, b in combinations(q, 2)]
    f += [(c[a] == c[b]).astype(float) for a, b in EQUAL if a in q and b in q]
    return np.stack(f, 1)


def fit_score(q, config, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, nn_sample=False):
    """-> dict with the mean squared residuals (validation: mean; test: one number per sequence).
    nn_sample=True also scores the fit on the sample of nn.py (mean squared residual in its 32 blocks),
    so that the two estimators can be compared on the same states."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    data = {k: simulate(n, SEEDS[k]) for k, n in (("train", n_train), ("val", n_val), ("test", n_test))}
    y = {k: d[0].ravel() for k, d in data.items()}
    X = {k: np.column_stack([features(d[1].reshape(-1, 4), q), np.ones(d[0].size)]) for k, d in data.items()}
    beta = np.linalg.lstsq(X["train"], y["train"], rcond=None)[0]
    res = {k: y[k] - X[k] @ beta for k in y}               # residual of the least-squares fit
    per_seq = lambda r: (r ** 2).reshape(-1, 8).mean(1).astype(np.float32)
    out = dict(q=q, config=config, n_train=n_train, var_y=y["test"].var(),
               lin_val=np.mean(res["val"] ** 2), lin_test=np.mean(res["test"] ** 2))
    if config != "linear":
        X = {k: v[:, :-1].astype(np.float32) for k, v in X.items()}
        g = HistGradientBoostingRegressor(max_iter=5000, early_stopping=True, n_iter_no_change=30, tol=0.0,
                                          min_samples_leaf=100, random_state=0, **CONFIGS[config])
        g.fit(X["train"], res["train"], X_val=X["val"], y_val=res["val"])
        out.update(trees=g.n_iter_, val=np.mean((res["val"] - g.predict(X["val"])) ** 2),
                   test=per_seq(res["test"] - g.predict(X["test"])),
                   train_mse=np.mean((res["train"] - g.predict(X["train"])) ** 2))
        if nn_sample:
            import nn
            yn, vn = nn.sample()
            Xn = features(vn, q)
            r = yn - Xn @ beta[:-1] - beta[-1] - g.predict(Xn.astype(np.float32))
            out["nn_blocks"] = (r ** 2).reshape(nn.LEVELS[-1], -1).mean(1)
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":                                 # small local smoke test
    o = fit_score(NAMES, "small", 50_000, 20_000, 50_000)
    print({k: (float(np.mean(v)) if isinstance(v, np.ndarray) else v) for k, v in o.items()})
