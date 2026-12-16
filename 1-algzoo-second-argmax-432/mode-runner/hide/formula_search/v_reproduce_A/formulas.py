"""Parse the Pareto-front formulas of pareto_fronts.md (from the printed text only).

A formula is split into terms at top-level ' + ' / ' − ' (outside parentheses and |..|).
Each term: sign, coefficient, rest. The whole formula, or one term's rest, is translated into a
NumPy expression in the variables of gen.quantities.
"""
import re
import sys
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE.parent / "pareto_fronts.md"
CASE_HEAD = {"01": "## Case (0,1)", "0g": "## Case (0,>1)", "10": "## Case (1,0)"}

# order matters: ages before values
TOKENS = [("a(M_{t-2})", "aMpp"), ("a(S_{t-2})", "aSpp"), ("a(M_{t-1})", "aMp"), ("a(S_{t-1})", "aSp"),
          ("a(M_t)", "aMt"), ("a(S_t)", "aSt")]
VALUES = [("M_{t-2}", "Mpp"), ("S_{t-2}", "Spp"), ("M_{t-1}", "Mp"), ("S_{t-1}", "Sp"),
          ("x_{t-1}", "xp"), ("M_t", "Mt"), ("S_t", "St"), ("x_t", "xt")]


def read_case(case):
    lines = MD.read_text(encoding="utf-8").splitlines()
    i = lines.index(CASE_HEAD[case])
    rows, ident = [], None
    for ln in lines[i + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("Identities"):
            ident = ln
        if ln.startswith("| ") and not ln.startswith("| terms") and not ln.startswith("|---"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            # the formula itself contains '|' (absolute values): rejoin everything after column 8
            c = [x.strip() for x in ln.strip()[1:-1].split(" | ")]
            rows.append(dict(k=int(c[0]), nfit=int(c[1]), fit=c[3], test2=c[4], test5=c[5],
                             formula=" | ".join(c[8:])))
    return rows, ident


def split_terms(f):
    """Top-level split; returns list of (sign, text)."""
    terms, depth, in_abs, cur, sign, i = [], 0, False, "", 1, 0
    f = f.strip()
    if f.startswith("-") or f.startswith("−"):
        sign, f = -1, f[1:]
    while i < len(f):
        ch = f[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "|":
            in_abs = not in_abs
        if depth == 0 and not in_abs and f[i:i + 3] in (" + ", " − "):
            terms.append((sign, cur))
            sign = 1 if f[i + 1] == "+" else -1
            cur, i = "", i + 3
            continue
        cur += ch
        i += 1
    terms.append((sign, cur))
    return terms


def to_numpy(s):
    for a, b in TOKENS:
        s = s.replace(a, b)
    for a, b in VALUES:
        s = s.replace(a + "⁺", f"P({b})").replace(a + "⁻", f"N({b})")
    s = re.sub(r"\|([^|]+)\|", r"np.abs(\1)", s)
    s = s.replace("max(", "np.maximum(").replace("min(", "np.minimum(")
    s = re.sub(r"([\d.]+)°", r"(\1*DEG)", s)
    s = s.replace("cos(", "np.cos(").replace("sin(", "np.sin(")
    s = s.replace("−", "-").replace("·", "*").replace("^", "**").replace("²", "**2")
    if re.search(r"[^\x00-\x7f]", s):
        raise ValueError("untranslated: " + s)
    return s


COS = re.compile(r"cos\(([\d.]+)°·\((.*) ([+−]) ([\d.]+)\)\)")


def parse_term(sign, text):
    m = re.match(r"([\d.]+)·(.*)$", text)
    coef, rest = (float(m.group(1)), m.group(2)) if m else (1.0, text)
    c = COS.search(rest)
    if c is None:
        cols = [to_numpy(rest)]
        cos = None
    else:
        om, u = c.group(1), c.group(2)
        phi = float(c.group(4)) * (1 if c.group(3) == "−" else -1)
        cols = [to_numpy(rest[:c.start()] + f"cos({om}°·({u}))" + rest[c.end():]),
                to_numpy(rest[:c.start()] + f"sin({om}°·({u}))" + rest[c.end():])]
        cos = dict(omega=float(om), u=u, phi=phi)
    return dict(sign=sign, coef=coef, rest=rest, cols=cols, cos=cos, text=text)


if __name__ == "__main__":
    for case in CASE_HEAD:
        rows, ident = read_case(case)
        print(case, ident)
        for r in rows:
            terms = [parse_term(*t) for t in split_terms(r["formula"])]
            nfit = sum(len(t["cols"]) for t in terms)
            print(f"  k={r['k']:2d} parsed terms={len(terms):2d} fitted numbers: table {r['nfit']} parsed {nfit}"
                  + ("" if (len(terms) == r["k"] and nfit == r["nfit"]) else "   <-- MISMATCH"))
