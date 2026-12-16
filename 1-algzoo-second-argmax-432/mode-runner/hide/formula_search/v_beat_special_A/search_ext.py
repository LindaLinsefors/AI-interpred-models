"""Direction 2: an extended candidate set (free rates/frequencies on a grid, more age arguments, products of two
age functions, other smooth f), beam search on cell statistics of my fit set, then continuous refinement of the
nonlinear parameters, scored on my test set.  Run: python -B search_ext.py <case>
"""
import json
import pickle
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cellfit import AGES, NAMES, NP, Search, fit_beta, fval, pname, score  # noqa: E402
from check_lead import lead_gspec  # noqa: E402

R = [0.5, 0.6, 0.7, 0.735, 0.8, 0.837, 0.88, 0.9, 0.937, 0.951, 0.97349, 1.0, 1.00989, 1.03, 1.06, 1.1, 1.2]
OM = [0, 15, 25, 33, 38, 42.748, 46, 52, 60, 70, 83.281, 100, 124.781, 150, 180]
R2 = [0.735, 0.837, 0.951, 0.97349, 1.0]
OM2 = [0, 42.748, 83.281, 124.781, 180]
R1 = [0.951, 0.97349, 1.00989]


def args_of(st):
    var = [a for i, a in enumerate(AGES) if np.ptp(st.ages[:, i]) > 0]
    us = [("a", a) for a in var]
    for a, b in permutations(var, 2):
        us += [("d", a, b), ("s", a, b), ("l", a, b, 2.0)] if a < b else [("l", a, b, 2.0)]
        if a < b:
            us += [("ad", a, b), ("mn", a, b), ("mx", a, b)]
    return var, us


def fgroups(u, rs=R, oms=OM):
    out = []
    for r in rs:
        for om in oms:
            if om == 0:
                out.append([("pw", r, u)])
            elif om == 180:
                out.append([("pw", -r, u)])
            else:
                out.append([("dc", r, om, "c", u), ("dc", r, om, "s", u)])
    out += [[("lin", u)], [("sq", u)], [("log", u)], [("inv", u)]]
    return out


def candidates(st, products=True):
    var, us = args_of(st)
    fg = [[("const",)]]
    for u in us:
        fg += fgroups(u)
    if products:
        for a in var:
            for r1 in R1:
                for u in us:
                    if u[1:3] != (a,) and u != ("a", a):
                        fg += [[("prod", r1, ("a", a), f) for f in g] for g in fgroups(u, R2, OM2)[:-4]]
    # deduplicate (value part, span of f over the cells where the part is nonzero)
    rng = np.random.default_rng(7)
    groups, seen = [], set()
    for p in range(NP):
        w = st.Mvv[:, p, p]
        live = w > 1e-9 * w.max() if w.max() > 0 else None
        if live is None or live.sum() == 0:
            continue
        rv = rng.standard_normal((live.sum(), 2))
        for g in fg:
            X = np.column_stack([fval(st.q, f)[live] for f in g]) * np.sqrt(w[live])[:, None]
            if not np.all(np.isfinite(X)) or np.abs(X).max() < 1e-12:
                continue
            Q, Rm = np.linalg.qr(X)
            d = np.abs(np.diag(Rm))
            if d.min() < 1e-9 * d.max():
                if len(g) == 1:
                    continue
                g = [g[int(np.argmax(d))]]
                Q, _ = np.linalg.qr(X[:, [int(np.argmax(d))]])
            sig = Q @ (Q.T @ rv)
            key = (p, len(g)) + tuple(np.round(sig.ravel() / (np.abs(sig).max() + 1e-300), 6))
            if key in seen:
                continue
            seen.add(key)
            groups.append((p, g))
    return groups


# ------------------------------------------------------------------ continuous refinement of nonlinear numbers
def free_params(gspec):
    """Return list of (group index, f index, slot) for every r / omega in the formula."""
    out = []
    for gi, (p, fs) in enumerate(gspec):
        f = fs[0]
        if f[0] == "dc":
            out += [(gi, "r"), (gi, "om")]
        elif f[0] == "pw":
            out += [(gi, "r")]
        elif f[0] == "prod":
            out += [(gi, "r1")]
            if f[3][0] == "dc":
                out += [(gi, "r"), (gi, "om")]
            elif f[3][0] == "pw":
                out += [(gi, "r")]
    return out


def setp(gspec, slots, x):
    gs = [(p, list(fs)) for p, fs in gspec]
    for (gi, s), v in zip(slots, x):
        p, fs = gs[gi]
        new = []
        for f in fs:
            if f[0] == "prod":
                g = f[3]
                if s == "r1":
                    f = ("prod", v, f[2], g)
                elif s == "r":
                    g = (g[0], np.sign(g[1]) * abs(v)) + g[2:] if g[0] == "pw" else (g[0], v) + g[2:]
                    f = ("prod", f[1], f[2], g)
                elif s == "om":
                    f = ("prod", f[1], f[2], (g[0], g[1], v) + g[3:])
            elif s == "r":
                f = (f[0], np.sign(f[1]) * abs(v)) + f[2:] if f[0] == "pw" else (f[0], v) + f[2:]
            elif s == "om":
                f = (f[0], f[1], v) + f[3:]
            new.append(f)
        gs[gi] = (p, new)
    return gs


def getp(gspec, slots):
    x = []
    for gi, s in slots:
        f = gspec[gi][1][0]
        if f[0] == "prod":
            x.append(f[1] if s == "r1" else (abs(f[3][1]) if s == "r" else f[3][2]))
        else:
            x.append(abs(f[1]) if s == "r" else f[2])
    return np.array(x, float)


def refine(sf, gspec):
    slots = free_params(gspec)
    if not slots:
        return gspec, fit_beta(sf, gspec)[1]

    def obj(x):
        try:
            v = fit_beta(sf, setp(gspec, slots, x))[1]
            return v if np.isfinite(v) else 1.0
        except Exception:
            return 1.0
    x0 = getp(gspec, slots)
    r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=600 * len(x0), xatol=1e-4, fatol=1e-10))
    return setp(gspec, slots, r.x), r.fun


def fstr(f):
    k = f[0]
    if k == "const":
        return "1"
    if k == "prod":
        return f"{f[1]:.4g}^{ustr(f[2])}*{fstr(f[3])}"
    if k == "lead":
        return "lead" + json.dumps(f[1])
    u = ustr(f[-1])
    if k == "dc":
        return f"{f[1]:.4g}^{u}*{'cos' if f[3] == 'c' else 'sin'}({f[2]:.4g}deg*{u})"
    if k == "pw":
        return f"({f[1]:.4g})^{u}"
    return f"{k}({u})"


def ustr(u):
    n = lambda a: NAMES[a]
    if u[0] == "a":
        return n(u[1])
    if u[0] == "l":
        return f"({n(u[1])}-{u[3]:g}{n(u[2])})"
    sym = {"d": "-", "s": "+"}
    if u[0] in sym:
        return f"({n(u[1])}{sym[u[0]]}{n(u[2])})"
    return f"{u[0]}({n(u[1])},{n(u[2])})"


def describe(gspec, beta):
    out, i = [], 0
    for p, fs in gspec:
        cs = beta[i:i + len(fs)]
        i += len(fs)
        if len(fs) == 2:
            A, ph = np.hypot(*cs), np.degrees(np.arctan2(cs[1], cs[0]))
            out.append(f"{A:.4g}*[{fstr(fs[0]).replace('cos', 'COS')} phase {ph:.1f}deg]*{pname(p)}")
        else:
            out.append(f"{cs[0]:.4g}*{fstr(fs[0])}*{pname(p)}")
    return " + ".join(out)


def nnum(gspec):
    return sum(len(fs) for _, fs in gspec) + len(free_params(gspec))


if __name__ == "__main__":
    case = int(sys.argv[1])
    products = len(sys.argv) < 3 or sys.argv[2] != "noprod"
    eig = "eig" in sys.argv[2:]
    if eig:                                   # only the network's eigenvalues: no free rates or frequencies
        R[:] = [0.735, 0.837, 0.9283, 0.937, 0.951, 0.97349, 1.0, 1.00989]
        OM[:] = [0, 42.748, 83.281, 124.781, 180]
    stats = pickle.load(open(HERE / "stats.pkl", "rb"))
    sf, stt = stats[case]
    res_lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())
    groups = candidates(sf, products)
    print(f"case {case}: {len(groups)} candidate groups (products={products})", flush=True)
    S = Search(sf, groups)
    res = S.beam(kmax=5, width=400 if eig else 800, ext=30, top=15)
    out = {}
    for k in range(1, 6):
        lg = lead_gspec(case, res_lead["k"][str(k)][0]["groups"])
        lb, lf = fit_beta(sf, lg)
        lead_test = score(stt, lg, lb)
        rows = []
        for r, sub in res[k][:8]:
            gs = [groups[g] for g in sub]
            b0, f0 = fit_beta(sf, gs)
            t0 = score(stt, gs, b0)
            gr, fr = refine(sf, gs)
            br, _ = fit_beta(sf, gr)
            tr = score(stt, gr, br)
            rows.append(dict(grid_fit=f0, grid_test=t0, ref_fit=fr, ref_test=tr, n_grid=nnum(gs), n_ref=nnum(gr),
                             grid=describe(gs, b0), ref=describe(gr, br)))
        best = min(rows, key=lambda d: d["ref_fit"])
        print(f"k={k}: lead (refit on my fit) fit {lf:.4%} test {lead_test:.4%} | reported {res_lead['k'][str(k)][0]['test2']:.4%}")
        for d in sorted(rows, key=lambda d: d["grid_fit"])[:3]:
            print(f"   grid fit {d['grid_fit']:.4%} test {d['grid_test']:.4%} ({d['n_grid']} nums) | refined fit {d['ref_fit']:.4%}"
                  f" test {d['ref_test']:.4%} ({d['n_ref']} nums)\n      grid: {d['grid']}\n      ref:  {d['ref']}", flush=True)
        out[k] = dict(lead_fit=lf, lead_test=lead_test, rows=rows)
    pickle.dump(out, open(HERE / f"ext_case{case}{'' if products else '_noprod'}{'_eig' if eig else ''}.pkl", "wb"))
