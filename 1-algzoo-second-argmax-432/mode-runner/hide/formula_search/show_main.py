"""Fronts of the main-case variants (resultsM_<variant>.json from fs_modal_main.py) in readable form.
For each number of terms k: the subset with the lowest fit RSS, its variance left on the two test sets, and the formula.
Run:  python -B show_main.py [variant ...] [--kmax=N] > fronts_main.txt
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_main                                                      # noqa: E402,F401  (names, indicator columns)
import show_results as S                                            # noqa: E402

S.CANON["M"] = ({v: v for v in ("M", "S", "Sv")}, {a: a for a in ("aM", "aS", "aSv")})
S.CASE[0] = "M"
_term = S.term
_u_str = S.u_str


def u_str(u):
    if u[0] == "n":
        return f"(−{u_str(tuple(u[1]))})"
    if u[0] == "s":
        return f"({S.NAMES[u[1]]} + {S.NAMES[u[2]]})"
    return _u_str(u)


S.u_str = u_str


def col_str(c):
    """One single column as text (for products of two columns)."""
    k = c[0]
    if k == "const":
        return "1"
    u = u_str(tuple(c[-1]))
    if k == "osc":
        return f"{'cos' if c[2] == 'c' else 'sin'}({S.ANG[c[1]]}·{u})"
    if k == "dosc":
        return f"{c[1]:.3f}^{u}·{'cos' if c[3] == 'c' else 'sin'}({S.ANG[c[2]]}·{u})"
    if k == "pow":
        return f"({c[1]:.4f})^{u}" if c[1] < 0 else f"{c[1]:.4f}^{u}"
    if k == "upow":
        return f"{u}·{c[1]:.4f}^{u}"
    if k == "lin":
        return u
    if k == "sq":
        return f"{u}²"
    raise ValueError(k)


def term(g, beta):
    f = g["cols"][0]
    if f[0] == "mul":
        v = S.NAMES[g["value"]] + ("⁺" if g["sign"] > 0 else "⁻")
        return f"{S.num(beta[0], 3)}·{col_str(f[1])}·{col_str(f[2])}·{v}"
    if f[0] == "ind":
        v = S.NAMES[g["value"]] + ("⁺" if g["sign"] > 0 else "⁻")
        cond = {"ad": "e = 1", "mn": "a_new = 2"}[f[1][0]]
        return f"{S.num(beta[0])}·1[{cond}]·{v}"
    return _term(g, beta)


S.term = term


def main():
    kmax = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--kmax=")), 12)
    variants = [a for a in sys.argv[1:] if not a.startswith("--")] or fs_main.VARIANTS
    spec = json.loads((HERE / "spec_main.json").read_text())
    for v in variants:
        p = HERE / f"resultsM_{v}.json"
        if not p.exists():
            print(f"\n## {v}: no results yet")
            continue
        d = json.loads(p.read_text())
        print(f"\n## {v}  ({int(d['n_fit']):,} fit states, {len(spec[v])} candidate terms)\n")
        print("| terms | numbers | fit | test 2 | test 5 | formula |\n|---|---|---|---|---|---|")
        for k in sorted(map(int, d["k"]))[:kmax]:
            r = min(d["k"][str(k)], key=lambda r: r["fit"])
            print(f"| {k} | {len(r['beta'])} | {r['fit']:.3%} | {r['test2']:.3%} | {r['test5']:.3%} | "
                  f"{S.formula(spec[v], r['groups'], r['beta'])} |")


if __name__ == "__main__":
    main()
