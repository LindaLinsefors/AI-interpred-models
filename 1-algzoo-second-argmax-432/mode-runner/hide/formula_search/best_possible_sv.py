"""Best possible in the main case (M_t > 0, S_t > 0, both at least 2 steps old) when S_prev is also allowed:
V = E[Var(y | M_t, S_t, a(M_t), a(S_t), S_prev+)] by exact conditional resampling (and, with 'age', also given a(S_prev)).

S_prev = the runner-up just before the last event = the largest of the 'older others', the inputs older than the newer
of M_t, S_t other than the older one.  Given the fixed quantities and t:
  inputs younger than a_new (a_new of them): iid below S_t;
  older others (n_old = t - a_new - 1 of them): if S_prev > 0, one equals S_prev (position uniform, or fixed with 'age')
  and the rest are iid below it; if S_prev+ = 0, all are iid below 0;
  P(t) is proportional to n_old F(S_prev)^(n_old - 1) (F(S_prev)^(n_old - 1) with 'age', t >= a(S_prev)), or F(0)^n_old,
  on t = max(2, a_old) .. 9 (t uniform on 2..9 in the population; the factor F(S_t)^a_new does not depend on t).
Checks: the fixed quantities are unchanged in every drawn state; z of t and y against the natural states.
Results for all main-case states and split into after a new runner-up / after an overtaking.
Run:  python -B best_possible_sv.py [age] > best_possible_sv[_age].txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fs_main as F                                                # noqa: E402
from fs_common import AGE, natural, y_final                        # noqa: E402
from runner_given_four import L, ORD, W, w                         # noqa: E402

TT = np.arange(10)


def resample(rng, q, K, age):
    n = len(q["M"])
    a_new, a_old = np.minimum(q["aM"], q["aS"]), np.maximum(q["aM"], q["aS"])
    sv = np.maximum(q["Sv"], 0)
    n_old = TT[None, :] - a_new[:, None] - 1                       # per row and t
    lo = np.maximum(2, a_old)
    if age:
        lo = np.where(sv > 0, np.maximum(lo, q["aSv"]), lo)
    Fsv = np.where(sv > 0, ndtr(sv), 0.5)
    wpos = np.where(age, 1.0, np.maximum(n_old, 0)) * Fsv[:, None] ** np.clip(n_old - 1, 0, None)
    wt = np.where(sv[:, None] > 0, wpos, 0.5 ** np.clip(n_old, 0, None))
    wt = np.where(TT[None, :] >= lo[:, None], wt, 0.0)
    c = np.cumsum(wt, 1)
    t = (rng.random((n, K, 1)) * c[:, None, -1:] >= c[:, None, :]).sum(-1)       # (n, K)
    rep = lambda v: np.repeat(v[:, None, None], K, 1)
    ages = AGE[None, None, :]
    tt = t[..., None]
    U = rng.random((n, K, 10))
    young = ndtri(U * rep(ndtr(q["S"])))
    cut_old = np.where(rep(sv) > 0, rep(Fsv), 0.5)
    old = ndtri(U * cut_old)
    X = np.where(ages < rep(a_new), young, old)
    X = np.where(ages > tt, 0.0, X)
    newer = np.where(q["aS"] < q["aM"], q["S"], q["M"])
    older = np.where(q["aS"] < q["aM"], q["M"], q["S"])
    X = np.where(ages == rep(a_new), rep(newer), X)
    X = np.where(ages == rep(a_old), rep(older), X)
    # place S_prev among the older others
    if age:
        pos = np.repeat(q["aSv"][:, None], K, 1)
    else:
        nk = t - a_new[:, None] - 1                                 # number of older others, >= 1 where sv > 0
        r = (rng.random((n, K)) * np.maximum(nk, 1)).astype(int)    # r-th older other, counted from a_new + 1 upward
        cand = a_new[:, None] + 1 + r
        pos = np.where(cand >= a_old[:, None], cand + 1, cand)
    put = (rep(sv) > 0) & (ages == pos[..., None])
    X = np.where(put, rep(sv), X)
    return X.reshape(-1, 10), t.ravel()


def main():
    age = sys.argv[1:] == ["age"]
    rng = np.random.default_rng(17)
    X, t = natural(rng, 6_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    q = {k: v[m] for k, v in q.items()}
    y = y_final(X[m], W, w, np.array(ORD), L)
    K, G = 32, 100_000
    sel = np.arange(G)
    qc = {k: v[sel] for k, v in q.items()}
    Xr, tr = resample(rng, qc, K, age)
    qr = F.quantities(Xr, tr)
    yr = y_final(Xr, W, w, np.array(ORD), L).reshape(G, K)
    fixed = ["M", "S", "aM", "aS"] + (["aSv"] if age else [])
    moved = max(np.abs(qr[k].reshape(G, K) - qc[k][:, None]).max() for k in fixed)
    moved_sv = np.abs(np.maximum(qr["Sv"], 0).reshape(G, K) - np.maximum(qc["Sv"], 0)[:, None])
    if age:
        moved_sv = np.where(np.maximum(qc["Sv"], 0)[:, None] > 0, moved_sv, 0)
    case_ok = (qr["case"].reshape(G, K) == 6).all()
    v = yr.var(1, ddof=1)
    z = lambda a, b: (a.mean(1) - b).mean() / ((a.mean(1) - b).std() / np.sqrt(len(b)))
    print(f"main case, S_t > 0: {m.sum():,} of 6,000,000 natural states; {G:,} groups of K = {K}; given M_t, S_t, ages, "
          f"S_prev+{' and a(S_prev)' if age else ''}")
    print(f"checks: largest change of a fixed quantity {moved:.1e}, of S_prev+ {moved_sv.max():.1e}; all drawn states in the "
          f"main case: {case_ok}; z of t {z(tr.reshape(G, K).astype(float), qc['t'].astype(float)):+.2f}, "
          f"z of y {z(yr, y[sel]):+.2f}")
    for name, sub in (("all main-case states", np.ones(G, bool)), ("after a new runner-up", qc["aS"] < qc["aM"]),
                      ("after an overtaking", qc["aM"] < qc["aS"])):
        msub = (q["aS"] < q["aM"]) if name.startswith("after a new") else (q["aM"] < q["aS"]) if name.startswith("after an o") else np.ones(len(y), bool)
        V, se = v[sub].mean(), v[sub].std() / np.sqrt(sub.sum())
        print(f"{name}: V = {V:.4f} (s.e. {se:.4f}); variance left within it {V / y[msub].var():.3%}")
    e_c, e_all = np.abs(qc["aM"] - qc["aS"]), np.abs(q["aM"] - q["aS"])          # per kind and gap e (added 12-12)
    for kname, kc, ka in (("new runner-up", qc["aS"] < qc["aM"], q["aS"] < q["aM"]), ("overtaking", qc["aM"] < qc["aS"], q["aM"] < q["aS"])):
        for ee in range(1, 8):
            sub, msub = kc & (e_c == ee), ka & (e_all == ee)
            V, se = v[sub].mean(), v[sub].std() / np.sqrt(sub.sum())
            print(f"{kname}, e={ee}: {sub.sum():,} groups; V = {V:.4f} (s.e. {se:.4f}); variance left within it {V / y[msub].var():.3%}")


if __name__ == "__main__":
    main()
