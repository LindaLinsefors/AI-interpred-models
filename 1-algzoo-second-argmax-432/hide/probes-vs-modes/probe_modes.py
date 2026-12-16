"""Which parts of the state do the linear probes of linear-probes-positive read?

Parts (basis.py): the nine modes of the resting map and the pulse neurons 4, 5, 9 (and x_t for
the update probes "probe 1"). Each probe's output (each class logit for a classifier) is a sum
of one piece per part. On the held-out states each probe is scored on (all t pooled):
  regressions (value probes, record increment):
    share = Cov(piece_j, y) / Var(y): sums to the probe's R^2 (negative = counterweight)
    -mean = R^2 of the trained probe with piece_j replaced by its mean (no refit)
    alone = R^2 of a least-squares refit on part j's coordinates only
    w/o   = R^2 of a refit on all coordinates except part j's
  classifiers (ages, update events): -mean as accuracy; alone and w/o from refits.npz
  (refits_modal.py), whose 'all' refit on the same 400k-state subsample is the reference.
Run:  python -B probe_modes.py   (writes probe_modes.txt beside this script)
"""
import numpy as np

from basis import (HERE, IDX, PARTS, PARTS_X, T, data, events, features, increment, pieces,
                   pooled, r2, stack, to_q, to_wq)

PROBES = HERE.parent / "linear-probes-positive"
VAL = ["max", "2nd max", "3rd max"]
AGE = ["a1", "a2", "a3"]
EV = ["new max", "new 2nd", "2nd changed", "2nd shifted", "new 3rd", "3rd changed", "3rd shifted"]
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def table(title, rows, parts, fmt="{:6.2f}", extra=("probe",)):
    out(f"\n{title}")
    out(f"{'':22s}" + "".join(f"{e:>7s}" for e in extra) + "".join(f"{p:>7s}" for p in parts))
    for name, ref, vals in rows:
        out(f"{name:22s}" + "".join(fmt.format(r).rjust(7) for r in np.atleast_1d(ref))
            + "".join(("" if np.isnan(v) else fmt.format(v)).rjust(7) for v in vals))


def ols(Ft, yt, Fe, ye):
    w, *_ = np.linalg.lstsq(np.c_[Ft, np.ones(len(Ft))], yt, rcond=None)
    return r2(ye, Fe @ w[:-1] + w[-1])


def regression(Ht, yt, He, ye, w, b):
    Qt, Qe = to_q(Ht), to_q(He)
    P, pred = pieces(Qe, to_wq(w), PARTS), He @ w + b
    assert np.allclose(sum(P.values()) + b, pred)
    yc = ye - ye.mean()
    share = [((P[p] - P[p].mean()) * yc).mean() / yc.var() for p in PARTS]
    abl = [r2(ye, pred - P[p] + P[p].mean()) for p in PARTS]
    alone = [ols(Qt[:, IDX[p]], yt, Qe[:, IDX[p]], ye) for p in PARTS]
    keep = {p: np.setdiff1d(np.arange(16), IDX[p]) for p in PARTS}
    wo = [ols(Qt[:, keep[p]], yt, Qe[:, keep[p]], ye) for p in PARTS]
    rms = [P[p].std() / ye.std() for p in PARTS]
    return r2(ye, pred), share, abl, alone, wo, rms


def classifier(Fe, ye, W, b, mu, sd, classes, parts):
    """Accuracy of the trained probe, and with each part's logit piece set to its mean."""
    Wr = (np.atleast_2d(W) / sd).T                              # (F, K) raw weights
    logit = Fe @ Wr + (np.atleast_1d(b) - (np.atleast_2d(W) / sd) @ mu)
    P = pieces(to_q(Fe), to_wq(Wr), parts)
    assert np.allclose(sum(P.values()), Fe @ Wr)
    pred = (lambda L: classes[L.argmax(1)]) if Wr.shape[1] > 1 else (lambda L: (L[:, 0] > 0).astype(int))
    return (pred(logit) == ye).mean(), [(pred(logit - P[p] + P[p].mean(0)) == ye).mean() for p in parts]


def main():
    (Xtr, Xte), (Htr, Hte), (Ytr, Yte) = data(200_000, 0)

    # ---- regressions
    vp, ip = np.load(PROBES / "value_probes.npz"), np.load(PROBES / "increment_probe.npz")
    reg = []
    for v in range(2):
        for k in range(3):
            (Ht, yt, _), (He, ye, _) = pooled(Htr, Ytr[v, k]), pooled(Hte, Yte[v, k])
            reg.append((f"{VAL[k]} ({'incl' if v == 0 else 'excl'})",
                        regression(Ht, yt, He, ye, vp["w"][v, k], vp["b"][v, k])))
    dtr, dte = increment(Xtr), increment(Xte)
    reg.append(("increment d_t", regression(Htr.reshape(-1, 16), dtr.ravel(), Hte.reshape(-1, 16),
                                            dte.ravel(), ip["w"], float(ip["b"]))))
    for title, i in [("REGRESSIONS: share of R^2 = Cov(piece, y)/Var(y)  (sums to R^2)", 1),
                     ("REGRESSIONS: R^2 of the trained probe with the piece set to its mean", 2),
                     ("REGRESSIONS: R^2 of a refit on this part alone", 3),
                     ("REGRESSIONS: R^2 of a refit on all parts but this one", 4),
                     ("REGRESSIONS: rms of the piece / sd of the target", 5)]:
        table(title, [(n, r[0], r[i]) for n, r in reg], PARTS, extra=("R^2",))

    # ---- classifiers: trained probes, mean-ablation
    ap, upd = np.load(PROBES / "age_probes.npz"), np.load(PROBES / "update_probes.npz")
    cls_rows = {}
    for i in range(6):
        v, k = divmod(i, 3)
        He, ye, _ = pooled(Hte, Yte[v, 3 + k])
        acc, abl = classifier(He, ye.astype(int), ap[f"W{i}"], ap[f"b{i}"], ap[f"mu{i}"],
                              ap[f"sigma{i}"], ap[f"classes{i}"], PARTS)
        cls_rows[("age", i)] = (f"{AGE[k]} ({'incl' if v == 0 else 'excl'})", acc, abl)
    Ete = events(Xte)
    for p in (1, 2):
        for e in range(7):
            Fe, ye, _ = stack(features(Xte, Hte, p), Ete[e])
            parts = PARTS_X if p == 1 else PARTS
            acc, abl = classifier(Fe, ye, upd[f"W{p}"][e], upd[f"b{p}"][e], upd[f"mu{p}"][e],
                                  upd[f"sigma{p}"][e], None, parts)
            cls_rows[(f"upd{p}", e)] = (f"p{p} {EV[e]}", acc, abl + ([] if p == 1 else [np.nan]))
    rows = list(cls_rows.values())
    table("CLASSIFIERS: accuracy of the trained probe with the piece set to its mean "
          "(p1 reads [h_(t-1), x_t] for the event at t, p2 reads h_s)", rows, PARTS_X, extra=("acc",))

    # ---- classifiers: refits
    f = HERE / "refits.npz"
    if f.exists():
        z = np.load(f)
        acc = dict(zip(z["keys"], z["acc"]))
        get = lambda kind, i, mode, p: acc.get(f"{kind}|{i}|{mode}|{p}", np.nan)
        for mode, title in [("alone", "CLASSIFIERS: accuracy of a refit on this part alone"),
                            ("without", "CLASSIFIERS: accuracy of a refit on all parts but this one")]:
            table(title + "  (base = majority class)",
                  [(n, [get(kind, i, "all", ""), base(kind, i, Ytr, Xtr)],
                    [get(kind, i, mode, p) for p in PARTS_X]) for (kind, i), (n, _, _) in cls_rows.items()],
                  PARTS_X, extra=("all", "base"))
    (HERE / "probe_modes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def base(kind, i, Ytr, Xtr):
    """Majority-class accuracy over the pooled training states."""
    if kind == "age":
        y = Ytr[divmod(i, 3)[0], 3 + divmod(i, 3)[1]]
    else:
        y = events(Xtr)[i]
    y = y[~np.isnan(y)]
    return np.unique(y, return_counts=True)[1].max() / len(y)


if __name__ == "__main__":
    main()
