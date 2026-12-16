"""Direction 2: terms with free nonlinear parameters (decay r, frequency w, centre c), cases 3, 4, 5, k = 1..5.
(A) relaxation: each of the lead's top-10 subsets per k (from results_case<c>.json + spec.json) with every fixed
    eigenvalue/frequency freed; (B) continuous 1-swap: in the best relaxed formula, replace one term by a free damped
    cosine r^u cos(w u - phi) * v (screened on an (r, w) grid over all value parts and age arguments, then refined).
Fit on data_fit (seed 777), score on data_test (seed 888).  Run: python -B d2_free.py <case>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NFIT = 200_000
AGES = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]
VALUES = ["M", "Mp", "Mpp", "S", "Sp", "Spp", "x0", "x1"]


def load(tag, case, n=None):
    d = dict(np.load(HERE / f"data_{tag}_c{case}.npz"))
    return {k: (v[:n] if n else v).astype(float) for k, v in d.items()}


def uval(q, u):
    if u[0] == "a":
        return q[u[1]]
    a, b = q[u[1]], q[u[2]]
    return {"d": a - b, "ad": np.abs(a - b), "mn": np.minimum(a, b), "mx": np.maximum(a, b),
            "s": a + b, "d2": a - 2 * b}[u[0]]


def vpart(q, v, s):
    return np.maximum(q[v], 0) if s > 0 else np.minimum(q[v], 0)


# a term: dict(v, s, kind, u, p (nonlinear params list), ncol)
def cols(q, T, p):
    vp = vpart(q, T["v"], T["s"])
    k = T["kind"]
    if k == "const":
        return [vp]
    u = uval(q, T["u"])
    if k == "lin":
        return [vp * u]
    if k == "sq":
        return [vp * (u - p[0]) ** 2]
    if k == "pow":
        return [vp * np.sign(p[0]) ** u * np.abs(p[0]) ** u]
    if k in ("osc", "dosc"):
        r = p[1] if k == "dosc" else 1.0
        amp = np.abs(r) ** u
        c = [vp * amp * np.cos(np.radians(p[0]) * u)]
        if T["ncol"] == 2:
            c.append(vp * amp * np.sin(np.radians(p[0]) * u))
        return c
    raise ValueError(k)


def design(q, terms, theta):
    out, i = [], 0
    for T in terms:
        np_ = len(T["p"])
        out += cols(q, T, theta[i:i + np_])
        i += np_
    return np.column_stack(out)


def theta0(terms):
    return np.array([x for T in terms for x in T["p"]], float)


def fit(q, terms, free=True):
    y = q["y"]
    th = theta0(terms)

    def res(t):
        X = design(q, terms, t)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return y - X @ beta

    if free and len(th):
        th = least_squares(res, th, x_scale="jac", max_nfev=200, diff_step=1e-4).x
    X = design(q, terms, th)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return th, beta


def score(q, terms, th, beta, chunk=500_000):
    y = q["y"]
    sse = 0.0
    for i in range(0, len(y), chunk):
        qq = {k: v[i:i + chunk] for k, v in q.items()}
        sse += ((qq["y"] - design(qq, terms, th) @ beta) ** 2).sum()
    return sse / len(y) / y.var()


def from_group(g):
    c0 = g["cols"][0]
    T = dict(v=g["value"], s=g["sign"], ncol=len(g["cols"]))
    kind = c0[0]
    if kind == "const":
        T.update(kind="const", u=None, p=[])
    elif kind == "osc":
        T.update(kind="osc", u=tuple(c0[3]), p=[c0[1]])
    elif kind == "dosc":
        T.update(kind="dosc", u=tuple(c0[4]), p=[c0[2], c0[1]])
    elif kind == "pow":
        T.update(kind="pow", u=tuple(c0[2]), p=[c0[1]])
    elif kind == "lin":
        T.update(kind="lin", u=tuple(c0[1]), p=[])
    elif kind == "sq":
        T.update(kind="sq", u=tuple(c0[1]), p=[0.0])
    return T


def show(terms, th, beta):
    s, i, j = [], 0, 0
    for T in terms:
        p = th[i:i + len(T["p"])]
        i += len(T["p"])
        b = beta[j:j + T["ncol"]]
        j += T["ncol"]
        v = ("" if T["s"] > 0 else "-") + T["v"] + ("+" if T["s"] > 0 else "-")
        u = "" if T["u"] is None else "".join(str(x) for x in T["u"])
        if T["kind"] in ("osc", "dosc"):
            A, ph = np.hypot(*b) if len(b) == 2 else b[0], (np.degrees(np.arctan2(b[1], b[0])) if len(b) == 2 else 0)
            r = f"{abs(p[1]):.4f}^u*" if T["kind"] == "dosc" else ""
            s.append(f"{A:.3f}*{r}cos({p[0]:.2f}deg*u - {ph:.1f}deg)[u={u}]*{v}")
        elif T["kind"] == "pow":
            s.append(f"{b[0]:.3f}*{p[0]:.4f}^u[u={u}]*{v}")
        elif T["kind"] == "sq":
            s.append(f"{b[0]:.4f}*(u-{p[0]:.3f})^2[u={u}]*{v}")
        elif T["kind"] == "lin":
            s.append(f"{b[0]:.4f}*u[u={u}]*{v}")
        else:
            s.append(f"{b[0]:.3f}*{v}")
    return " + ".join(s)


def nfitted(terms):
    return sum(T["ncol"] + len(T["p"]) for T in terms)


def age_args(q):
    """Age arguments that vary in this case's data (single ages, diffs, abs diffs, min, max, sums, a - 2b)."""
    ages = [a for a in AGES if q[a].std() > 0]
    us = [("a", a) for a in ages]
    for a, b in combinations(ages, 2):
        us += [("d", a, b), ("ad", a, b), ("mn", a, b), ("mx", a, b), ("s", a, b), ("d2", a, b), ("d2", b, a)]
    out, seen = [], set()
    for u in us:
        x = uval(q, u)[:20000]
        key = tuple(np.round(x[:200], 6))
        key2 = tuple(np.round(-x[:200], 6))
        if x.std() == 0 or key in seen:
            continue
        seen.add(key)
        out.append(u)
    return out


def screen(q, base_terms, th, us, rs, ws, n=60_000):
    """Best free damped cosines to add to base_terms (exact projection on a grid of (r, w))."""
    qq = {k: v[:n] for k, v in q.items()}
    Xb = design(qq, base_terms, th) if base_terms else np.zeros((n, 0))
    Qb = np.linalg.qr(Xb)[0] if Xb.shape[1] else np.zeros((n, 0))
    y = qq["y"] - Qb @ (Qb.T @ qq["y"])
    best = []
    vals = [(v, s) for v in VALUES for s in (1, -1) if np.abs(vpart(qq, v, s)).max() > 0]
    for u in us:
        uu = uval(qq, u)
        for v, s in vals:
            vp = vpart(qq, v, s)
            for r in rs:
                amp = vp * r ** uu
                for w in ws:
                    C = np.column_stack([amp * np.cos(np.radians(w) * uu), amp * np.sin(np.radians(w) * uu)])
                    C = C - Qb @ (Qb.T @ C)
                    G = C.T @ C
                    if np.linalg.eigvalsh(G).min() < 1e-8 * max(G.trace(), 1e-300):
                        if G.trace() < 1e-12:
                            continue
                        C = C[:, :1]
                        G = C.T @ C
                    b = C.T @ y
                    gain = b @ np.linalg.solve(G, b)
                    best.append((gain, v, s, u, r, w))
    best.sort(key=lambda x: -x[0])
    return best


if __name__ == "__main__":
    case = int(sys.argv[1])
    qf = load("fit", case, NFIT)
    spec = json.loads((HERE.parent / "spec.json").read_text())[str(case)]
    lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())["k"]
    report = {}
    for k in range(1, 6):
        lead_test = lead[str(k)][0]["test2"]
        rows = []
        for r in lead[str(k)][:10]:
            terms = [from_group(spec[g]) for g in r["groups"]]
            th0, b0 = fit(qf, terms, free=False)
            try:
                th, b = fit(qf, terms, free=True)
            except Exception as e:                                   # noqa: BLE001
                print("fail", e)
                continue
            rows.append(dict(groups=r["groups"], fixed=float(score(qf, terms, th0, b0)),
                             free=float(score(qf, terms, th, b)), th=th.tolist(), beta=b.tolist(),
                             formula=show(terms, th, b), nfit=nfitted(terms), lead_nfit=sum(T["ncol"] for T in terms)))
        rows.sort(key=lambda x: x["free"])
        report[k] = dict(lead_test2=lead_test, relax=rows[:3])
        print(f"case {case} k {k}: lead test2 {100*lead_test:.4f}%; relaxed fit-set best {100*rows[0]['free']:.4f}% "
              f"(same terms, fixed {100*rows[0]['fixed']:.4f}%) groups {rows[0]['groups']}", flush=True)
        print("    ", rows[0]["formula"], flush=True)
    (HERE / f"d2_relax_case{case}.json").write_text(json.dumps(report))
