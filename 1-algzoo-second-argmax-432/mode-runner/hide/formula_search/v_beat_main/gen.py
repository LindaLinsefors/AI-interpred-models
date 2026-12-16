"""Direction 2: terms outside the lead's candidate set, main case.
Generic term: c * exp(alpha . a) * g * [cos(omega . a - phi)] * v, a = (a(M_t), a(S_t), |a(M_t) - a(S_t)|), with alpha,
omega in R^3 free (any of the lead's arguments, signed difference, min, max, sums like a(S_t) - 2 a(M_t) are linear
combinations of these three), g a fixed factor (1, or the lead's u, u^2).  Modes:
  relax:   only the constants already in the lead's term are free (decay rates and frequencies, same arguments);
  generic: alpha and omega free in all three directions.
Starting points: the lead's top-10 subsets for k = 1..6; objective = fit RSS (variable projection), L-BFGS-B.
Run:  python -B gen.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vcommon import AM, AS, FIT, FS, SPEC, TEST, VP, gram, score  # noqa: E402

A3 = np.column_stack([AM, AS, np.abs(AM - AS)])               # (56, 3)
UV = {"aM": (1, 0, 0), "aS": (0, 1, 0)}
RUNNER = 0.97349


def uvec(u):
    if u[0] == "a":
        return np.array(UV[u[1]], float)
    a, b = np.array(UV[u[1]], float), np.array(UV[u[2]], float)   # main case: u[1] = aM, u[2] = aS (or reverse)
    sgn = 1.0 if u[1] == "aM" else -1.0
    e = np.array([0, 0, 1.0])
    return {"d": a - b, "ad": e, "mn": (a + b - e) / 2 * 1, "mx": (a + b + e) / 2}[u[0]] if u[0] != "d" else (a - b)


def term_of(group):
    """Map a lead group to (v, osc, alpha dirs+values, omega dirs+values, g)."""
    col = group["cols"][0]
    adir, aval, wdir, wval, g = [], [], [], [], None
    if col[0] == "prod":
        adir.append(uvec(tuple(col[1]))); aval.append(np.log(RUNNER))
        col = col[2]
    kind = col[0]
    if kind == "osc":
        wdir.append(uvec(tuple(col[-1]))); wval.append(np.radians(col[1]))
    elif kind == "dosc":
        u = uvec(tuple(col[-1]))
        adir.append(u); aval.append(np.log(col[1])); wdir.append(u); wval.append(np.radians(col[2]))
    elif kind == "pow":
        u = uvec(tuple(col[-1]))
        adir.append(u); aval.append(np.log(abs(col[1])))
        if col[1] < 0:
            wdir.append(u); wval.append(np.pi)
    elif kind in ("lin", "sq"):
        uu = A3 @ uvec(tuple(col[-1]))
        g = uu if kind == "lin" else uu ** 2
    osc = len(group["cols"]) == 2 or (kind == "pow" and col[1] < 0)
    return dict(v=VP[(group["value"], group["sign"])], osc=osc, adir=adir, aval=aval, wdir=wdir, wval=wval,
                g=np.ones(len(AM)) if g is None else g, two=len(group["cols"]) == 2)


def columns(terms, p, mode):
    F, V, i = [], [], 0
    for T in terms:
        if mode == "relax":
            na, nw = len(T["aval"]), len(T["wval"])
            al = sum((p[i + j] * T["adir"][j] for j in range(na)), np.zeros(3)); i += na
            om = sum((p[i + j] * T["wdir"][j] for j in range(nw)), np.zeros(3)); i += nw
        else:
            al = p[i:i + 3]; i += 3
            om = p[i:i + 3] if T["osc"] else np.zeros(3); i += 3 if T["osc"] else 0
        base = np.exp(np.clip(A3 @ al, -50, 50)) * T["g"]
        if T["osc"]:
            ph = A3 @ om
            if T["two"] or mode == "generic":
                F += [base * np.cos(ph), base * np.sin(ph)]; V += [T["v"]] * 2
            else:
                F.append(base * np.cos(ph)); V.append(T["v"])
        else:
            F.append(base); V.append(T["v"])
    return np.column_stack(F), np.array(V)


def p0(terms, mode):
    p = []
    for T in terms:
        if mode == "relax":
            p += list(T["aval"]) + list(T["wval"])
        else:
            p += list(sum((a * d for a, d in zip(T["aval"], T["adir"])), np.zeros(3)))
            if T["osc"]:
                p += list(sum((w * d for w, d in zip(T["wval"], T["wdir"])), np.zeros(3)))
    return np.array(p, float)


def obj(p, terms, mode):
    F, V = columns(terms, p, mode)
    G, b = gram(F, V, FIT)
    beta = np.linalg.lstsq(G, b, rcond=1e-12)[0]
    return (FIT["YY"] - b @ beta) / (FIT["N"] * FIT["var"])


def run(args):
    k, rank, groups, mode = args
    terms = [term_of(SPEC[g]) for g in groups]
    x0 = p0(terms, mode)
    f0 = obj(x0, terms, mode)
    best = (f0, x0)
    if len(x0):
        for trial in range(4 if mode == "generic" else 1):
            xs = x0 if trial == 0 else x0 + np.random.default_rng(trial + 77 * rank).normal(0, 0.05, len(x0))
            r = minimize(obj, xs, args=(terms, mode), method="L-BFGS-B", options=dict(maxiter=400))
            if r.fun < best[0]:
                best = (r.fun, r.x)
    F, V = columns(terms, best[1], mode)
    G, b = gram(F, V, FIT)
    beta = np.linalg.lstsq(G, b, rcond=1e-12)[0]
    te0F, te0V = columns(terms, x0, mode)
    G0, b0 = gram(te0F, te0V, FIT)
    t0 = score(te0F, te0V, np.linalg.lstsq(G0, b0, rcond=1e-12)[0], TEST)
    nlin = len(beta)
    return dict(k=k, rank=rank, groups=groups, mode=mode, fit0=100 * f0, test0=100 * t0, fit=100 * best[0],
                test=100 * score(F, V, beta, TEST), p=best[1].tolist(), beta=beta.tolist(), nlin=nlin,
                nnl=len(x0))


if __name__ == "__main__":
    R = json.loads((FS / "results_case6.json").read_text())["k"]
    jobs = [(k, i, R[str(k)][i]["groups"], mode) for k in range(1, 7) for i in range(len(R[str(k)]))
            for mode in ("relax", "generic")]
    with Pool(20) as pool:
        res = pool.map(run, jobs)
    (Path(__file__).resolve().parent / "gen.json").write_text(json.dumps(res))
    for k in range(1, 7):
        for mode in ("relax", "generic"):
            rs = sorted([r for r in res if r["k"] == k and r["mode"] == mode], key=lambda r: r["fit"])
            lead = [r for r in res if r["k"] == k and r["mode"] == mode and r["rank"] == 0][0]
            r = rs[0]
            print(f"k={k} {mode:7s}: lead front fit {lead['fit0']:.4f} test {lead['test0']:.4f} | best relaxed "
                  f"(start rank {r['rank']}) fit {r['fit']:.4f} test {r['test']:.4f}  numbers {r['nlin']}+{r['nnl']}",
                  flush=True)
