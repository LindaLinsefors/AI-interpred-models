"""Pareto fronts and formulas from results_case<c>.json (fs_modal.py searches) in readable form.

Front: for each number of terms k, the subset with the lowest fit RSS; it is on the front if it leaves less on both
test sets than every front formula with fewer terms.  A cosine group (a cos(w u) + b sin(w u)) is printed as
A cos(w (u - phi)), A = sqrt(a^2 + b^2), phi = atan2(b, a) / w in steps.
Run:  python -B show_results.py [tag] > pareto_fronts.md   (tag _pos: states with S_t > 0, spec_pos.json, best_possible_pos.txt)
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                    # noqa: E402
from fs_common import CASES, NAMES, natural, quantities   # noqa: E402

# identities within each case (pilot states): constant ages, and equal ages or values, named by a preferred order
PREF_V = ["M", "S", "Mp", "Sp", "Mpp", "Spp", "x0", "x1"]
PREF_A = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]
_q = quantities(*natural(np.random.default_rng(3), 400_000))
CANON = {}
for _c in range(7):
    _m = _q["case"] == _c
    cv = {v: next(w for w in PREF_V if np.array_equal(_q[w][_m], _q[v][_m])) for v in PREF_V}
    ca = {}
    for a in PREF_A:
        x = _q[a][_m]
        ca[a] = int(x[0]) if np.ptp(x) == 0 else next(b for b in PREF_A if np.array_equal(_q[b][_m], x))
    CANON[_c] = (cv, ca)
CASE = [6]

POS = any(a.startswith("_pos") for a in sys.argv[1:])
BEST = {}                                                       # best possible, from best_possible.txt
for line in (HERE / ("best_possible_pos.txt" if POS else "best_possible.txt")).read_text(encoding="utf-8").splitlines():
    c = [x.strip() for x in line.split("|")]
    if len(c) > 8 and c[1] in CASES:
        BEST[c[1]] = (c[6], c[7])
ANG = {42.748: "42.75°", 83.281: "83.28°", 124.781: "124.78°", 42.995: "43.00°"}
UNIQ = ["n"]


def u_str(u):
    ca = CANON[CASE[0]][1]
    nm = lambda a: str(ca[a]) if isinstance(ca[a], int) else NAMES[ca[a]]
    if u[0] == "a":
        return nm(u[1])
    a, b = ca[u[1]], ca[u[2]]
    A, B = nm(u[1]), nm(u[2])
    if u[0] == "d":
        if a == 0:
            return f"(−{B})"
        return f"({A} − {B})"
    if u[0] == "ad":
        if a == 0:
            return B
        if b == 0:
            return A
        return f"|{A} − {B}|"
    return {"mn": f"min({A}, {B})", "mx": f"max({A}, {B})"}[u[0]]


def num(x, d=2):
    return f"{x:.{d}f}"


def term(g, beta):
    """One term as text; beta = its coefficients (1 or 2)."""
    v = NAMES[CANON[CASE[0]][0][g["value"]]] + ("⁺" if g["sign"] > 0 else "⁻")
    cols = g["cols"]
    pre = ""
    if cols[0][0] == "prod":
        pre = f"0.9735^{u_str(cols[0][1])}·"
        cols = [c[2] for c in cols]
    f = cols[0]
    kind = f[0]
    if kind == "const":
        return f"{num(beta[0])}·{pre}{v}"
    u = u_str(f[-1])
    if kind in ("osc", "dosc"):
        deg = f[1] if kind == "osc" else f[2]
        damp = "" if kind == "osc" else f"{f[1]:.3f}^{u}·"
        if len(cols) == 2:
            a, b = beta
            A, phi = math.hypot(a, b), math.degrees(math.atan2(b, a)) / deg
            shift = f"{u} − {phi:.4f}" if phi >= 0 else f"{u} + {-phi:.4f}"
            return f"{num(A)}·{pre}{damp}cos({ANG[deg]}·({shift}))·{v}"
        fn = "cos" if f[-2] == "c" else "sin"
        return f"{num(beta[0])}·{pre}{damp}{fn}({ANG[deg]}·{u})·{v}"
    if kind == "pow":
        base = "(−1)" if f[1] == -1.0 else (f"(−{abs(f[1]):.4f})" if f[1] < 0 else f"{f[1]:.4f}")
        return f"{num(beta[0])}·{pre}{base}^{u}·{v}"
    if kind == "upow":
        return f"{num(beta[0], 3)}·{pre}{u}·{f[1]:.4f}^{u}·{v}"
    if kind == "lin":
        return f"{num(beta[0], 3)}·{pre}{u}·{v}"
    if kind == "sq":
        return f"{num(beta[0], 4)}·{pre}{u}²·{v}"
    raise ValueError(kind)


def formula(spec, groups, beta):
    out, i = [], 0
    for gi in groups:
        g = spec[gi]
        nc = len(g["cols"])
        out.append(term(g, beta[i:i + nc]))
        i += nc
    return " + ".join(out).replace("+ -", "− ")


# ---------------------------------------------------------------- LaTeX versions (for the .md file at mode-runner/)
TEXN = {"M": "M_t", "Mp": "M_{t-1}", "Mpp": "M_{t-2}", "S": "S_t", "Sp": "S_{t-1}", "Spp": "S_{t-2}", "x0": "x_t",
        "x1": "x_{t-1}", "aM": "a(M_t)", "aS": "a(S_t)", "aMp": "a(M_{t-1})", "aSp": "a(S_{t-1})",
        "aMpp": "a(M_{t-2})", "aSpp": "a(S_{t-2})"}
TEXANG = {42.748: "42.75", 83.281: "83.28", 124.781: "124.78", 42.995: "43.00"}


def u_tex(u, bare=False):
    """bare: without the outer parentheses of a difference (used inside another bracket)."""
    ca = CANON[CASE[0]][1]
    nm = lambda a: str(ca[a]) if isinstance(ca[a], int) else TEXN[ca[a]]
    if u[0] == "a":
        return nm(u[1])
    a, b = ca[u[1]], ca[u[2]]
    A, B = nm(u[1]), nm(u[2])
    if u[0] == "d":
        inner = f"-{B}" if a == 0 else f"{A} - {B}"
        return inner if bare else f"({inner})"
    if u[0] == "ad":
        if a == 0:
            return B
        if b == 0:
            return A
        return rf"\lvert {A} - {B} \rvert"
    return {"mn": rf"\min({A}, {B})", "mx": rf"\max({A}, {B})"}[u[0]]


def term_tex(g, beta):
    v = TEXN[CANON[CASE[0]][0][g["value"]]] + ("^{+}" if g["sign"] > 0 else "^{-}")
    cols = g["cols"]
    pre = ""
    if cols[0][0] == "prod":
        pre = rf"0.9735^{{{u_tex(cols[0][1], True)}}}\,"
        cols = [c[2] for c in cols]
    f = cols[0]
    kind = f[0]
    if kind == "const":
        return rf"{num(beta[0])} \cdot {pre}{v}" if pre else rf"{num(beta[0])}\,{v}"
    u, ub = u_tex(f[-1]), u_tex(f[-1], True)
    # a coefficient followed by a number (a decay base) gets a \cdot, otherwise a thin space
    join = lambda c, rest: rf"{c} \cdot {rest}" if rest[:1].isdigit() or rest[:1] == "(" else rf"{c}\,{rest}"
    if kind in ("osc", "dosc"):
        deg = f[1] if kind == "osc" else f[2]
        damp = "" if kind == "osc" else rf"{f[1]:.3f}^{{{ub}}}\,"
        if len(cols) == 2:
            a, b = beta
            A, phi = math.hypot(a, b), math.degrees(math.atan2(b, a)) / deg
            arg = ub
            if ub.startswith("-") and " " not in ub:              # cos(w(-a - phi)) = cos(w(a + phi))
                arg, phi = ub[1:], -phi
            shift = f"{arg} - {phi:.4f}" if phi >= 0 else f"{arg} + {-phi:.4f}"
            return join(num(A), rf"{pre}{damp}\cos\big({TEXANG[deg]}^\circ\,({shift})\big)\,{v}")
        fn = r"\cos" if f[-2] == "c" else r"\sin"
        return join(num(beta[0]), rf"{pre}{damp}{fn}\big({TEXANG[deg]}^\circ\,{u}\big)\,{v}")
    if kind == "pow":
        base = "(-1)" if f[1] == -1.0 else (f"(-{abs(f[1]):.4f})" if f[1] < 0 else f"{f[1]:.4f}")
        return join(num(beta[0]), rf"{pre}{base}^{{{ub}}}\,{v}")
    if kind == "upow":
        return join(num(beta[0], 3), rf"{pre}{ub}\,{f[1]:.4f}^{{{ub}}}\,{v}")
    if kind == "lin":
        return join(num(beta[0], 3), rf"{pre}{u}\,{v}")
    if kind == "sq":
        return join(num(beta[0], 4), rf"{pre}{u}^2\,{v}")
    raise ValueError(kind)


def formula_tex(spec, groups, beta):
    out, i = [], 0
    for gi in groups:
        g = spec[gi]
        nc = len(g["cols"])
        out.append(term_tex(g, beta[i:i + nc]))
        i += nc
    return "$" + " + ".join(out).replace("+ -", "- ") + "$"


HEADER = r"""# Pareto fronts of formulas for the runner coordinate, by case

Search of 2026-12-02 (scripts in `hide/formula_search/`; not yet independently checked). $\zeta_{\text{runner}}$ in units of $w_4$; states $(x_0..x_t, t)$ with $t$ uniform on $2..9$ and inputs iid $\mathcal N(0,1)$.

- **Cases** by $(a(M_t), a(S_t))$, the ages of $M_t$ and $S_t$ (each 0, 1 or $>1$). Ages are counted back from $t$: $x_{t-a}$ has age $a$. In the main case $(>1,>1)$ the formula may use only $M_t$, $S_t$ and their ages; in the other cases $M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}, x_t, x_{t-1}$ and the ages of the first six. Several of these coincide within a case (listed under each case); each formula is written in the first of the names in the order $M_t, S_t, M_{t-1}, S_{t-1}, M_{t-2}, S_{t-2}, x_t, x_{t-1}$.
- **Terms.** $v^{+} = \max(v, 0)$, $v^{-} = \min(v, 0)$. A term is a number times a function of ages times $v^{+}$ or $v^{-}$. A cosine with a fitted phase, $A\cos(\omega(u - \varphi))$, counts as one term and two fitted numbers ($\varphi$ in steps). Phases are printed to 4 decimals: where two large cosine terms nearly cancel, phases rounded to 2 decimals made the printed formula much worse than the fitted one (found by the independent checks). Frequencies and bases are the eigenvalues of the network's resting map: $42.75^\circ$, $0.951$ (clock), $83.28^\circ$, $0.937$ (h2), $124.78^\circ$, $0.837$ (h3), $43.00^\circ$, $0.735$ (short clock), $0.9735$ (runner), $1.0099$ (level), $-0.9283$ (alt), and $(-1)^u$.
- **Columns.** For each number of terms, the formula with the lowest error on the fit set (seed 1, 20 million states). *Fit*, *test*: variance left within the case, on the fit set and on two test sets (seeds 2 and 5, 20 million states each). *On the front*: it leaves less on both test sets than every formula with fewer terms. *Share of total*: the variance left in this case as a share of the variance of $\zeta_{\text{runner}}$ over all states. *Best possible*: $\mathrm E[\mathrm{Var}(\zeta_{\text{runner}} \mid \text{allowed quantities})]$, by exact conditional resampling. Terms 1–3 are exact best subsets of the candidate set; from 4 terms on, beam search.
"""

if __name__ == "__main__":
    LATEX = "--latex" in sys.argv
    KMAX = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--kmax=")), 99)   # --kmax=5: first 5 rows
    args = [a for a in sys.argv[1:] if a != "--latex" and not a.startswith("--kmax=")]
    tag = args[0] if args else ""
    show = formula_tex if LATEX else formula
    if LATEX:
        print(HEADER)
    spec = json.loads((HERE / ("spec_pos.json" if POS else "spec.json")).read_text())
    for c, name in enumerate(CASES):
        p = HERE / f"results{tag}_case{c}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        hd = name.replace(">", "&gt;") if LATEX else name
        if "fit_direct" not in d["k"]["1"][0]:
            print(f"\n## Case {hd}\n\nStill running.\n")
            continue
        sp = spec[str(c)]
        CASE[0] = c
        best = BEST.get(name, ("?", "?"))
        print(f"\n## Case {hd}\n\nBest possible: {best[0]} of the case's variance ({best[1]} of the total). "
              f"{len(sp)} candidate terms; {int(d['n_fit']):,} fit states.\n")
        cv, ca = CANON[c]
        if c != 6:
            N = TEXN if LATEX else NAMES
            ids = [f"{N[v]} = {N[w]}" for v, w in cv.items() if v != w]
            ids += [f"{N[a]} = {b if isinstance(b, int) else N[b]}" for a, b in ca.items() if b != a]
            print("Identities in this case: " + ", ".join((f"${x}$" if LATEX else x) for x in ids) + ".\n")
        print("| terms | fitted numbers | on the front | fit | test (seed 2) | test (seed 5) | share of total (seed 2) | largest coefficient | formula |")
        print("|---|---|---|---|---|---|---|---|---|")
        lo2 = lo5 = float("inf")
        for k in sorted(d["k"], key=int)[:KMAX]:
            r = d["k"][k][0]
            front = r["test2"] < lo2 and r["test5"] < lo5
            lo2, lo5 = min(lo2, r["test2"]), min(lo5, r["test5"])
            nnum = sum(len(sp[g]["cols"]) for g in r["groups"])
            print(f"| {k} | {nnum} | {'yes' if front else 'no'} | {r['fit']:.3%} | {r['test2']:.3%} | {r['test5']:.3%} | "
                  f"{r['total2']:.4%} | {max(abs(x) for x in r['beta']):.1f} | {show(sp, r['groups'], r['beta'])} |")
        if not LATEX:
            print("\nruns: " + " / ".join(d["log"]))
