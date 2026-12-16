"""Parse the formula text of pareto_fronts.md into NumPy expressions (v_reproduce_B)."""
import re
import sys

sys.dont_write_bytecode = True
import numpy as np

AGES = [("a(M_{t-1})", "aM1"), ("a(M_{t-2})", "aM2"), ("a(M_t)", "aMt"),
        ("a(S_{t-1})", "aS1"), ("a(S_{t-2})", "aS2"), ("a(S_t)", "aSt")]
VALS = [("M_{t-1}", "M1"), ("M_{t-2}", "M2"), ("M_t", "Mt"),
        ("S_{t-1}", "S1"), ("S_{t-2}", "S2"), ("S_t", "St"),
        ("x_{t-1}", "x1"), ("x_t", "xt")]
ENV = {"P": lambda v: np.maximum(v, 0.0), "N": lambda v: np.minimum(v, 0.0),
       "MAX": np.maximum, "MIN": np.minimum, "COS": np.cos, "SIN": np.sin,
       "abs": np.abs, "DEG": np.pi / 180}


def convert(s):
    s = s.replace("−", "-").replace("‑", "-")
    for a, b in AGES:
        s = s.replace(a, b)
    for a, b in VALS:
        s = s.replace(a + "⁺", f"P({b})").replace(a + "⁻", f"N({b})")
    for a, b in VALS:                      # bare values (identities)
        s = s.replace(a, b)
    s = re.sub(r"\|([^|]*)\|", r"abs(\1)", s)
    s = (s.replace("^", "**").replace("²", "**2").replace("·", "*")
          .replace("°", "*DEG").replace("max(", "MAX(").replace("min(", "MIN(")
          .replace("cos(", "COS("))
    return s


def split_top(s):
    """Split a converted formula into signed terms at depth 0."""
    terms, depth, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if depth == 0 and s[i:i + 3] in (" + ", " - "):
            terms.append(cur.strip())
            cur = "-" if s[i + 1] == "-" else ""
            i += 3
            continue
        cur += c
        i += 1
    terms.append(cur.strip())
    return terms


def matching(s, i):
    """Index of the ')' matching the '(' at s[i]."""
    d = 0
    for j in range(i, len(s)):
        d += s[j] == "("
        d -= s[j] == ")"
        if d == 0:
            return j
    raise ValueError(s)


def parse_term(term):
    m = re.match(r"^(-?)([\d.]+)\*(.*)$", term)
    assert m, term
    sign = -1.0 if m.group(1) else 1.0
    coef, rest = sign * float(m.group(2)), m.group(3)
    vals = re.findall(r"\b([PN])\((\w+)\)", rest)
    ages = sorted(set(re.findall(r"\ba(?:Mt|M1|M2|St|S1|S2)\b", rest)))
    ncos = rest.count("COS(")
    cols = [rest]
    if ncos:
        assert ncos == 1, term
        i = rest.index("COS(")
        j = matching(rest, i + 3)
        inner = rest[i + 4:j]
        mm = re.match(r"^([\d.]+)\*DEG\*\((.*) ([+-]) ([\d.]+)\)$", inner)
        assert mm, inner
        om, U = mm.group(1), mm.group(2)
        cols = [rest[:i] + f"COS({om}*DEG*({U}))" + rest[j + 1:],
                rest[:i] + f"SIN({om}*DEG*({U}))" + rest[j + 1:]]
    return dict(coef=coef, rest=rest, vals=vals, ages=ages, ncos=ncos, cols=cols,
                indicator=bool(re.search(r"1\[|\U0001d7d9|==|<|>|\[", rest)))


def parse_formula(text):
    conv = convert(text)
    terms = [parse_term(t) for t in split_top(conv)]
    return dict(text=text, conv=conv, terms=terms,
                printed=compile(conv, "<f>", "eval"),
                cols=[compile(c, "<c>", "eval") for t in terms for c in t["cols"]],
                col_src=[c for t in terms for c in t["cols"]])


def read_md(path, cases):
    """{case: dict(identities=str, rows=[(k, nfit, test2, formula_text)])}."""
    out, cur = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^## Case (\(.*\))", line)
        if m:
            cur = m.group(1) if m.group(1) in cases else None
            if cur:
                out[cur] = dict(identities="", rows=[])
            continue
        if cur is None:
            continue
        if line.startswith("Identities in this case:"):
            out[cur]["identities"] = line.split(":", 1)[1].strip().rstrip(".")
        if re.match(r"^\| \d+ \|", line):
            c = line.strip()[2:-2].split(" | ")
            assert len(c) == 9, line
            out[cur]["rows"].append((int(c[0]), int(c[1]), float(c[4].rstrip("%")), c[8].strip()))
    return out


if __name__ == "__main__":
    from pathlib import Path
    md = Path(__file__).resolve().parent.parent / "pareto_fronts.md"
    d = read_md(md, ["(1,>1)", "(>1,0)", "(>1,1)", "(>1,>1)"])
    for c, v in d.items():
        print(c, len(v["rows"]), v["identities"])
        for k, nf, t2, f in v["rows"]:
            p = parse_formula(f)
            nt = len(p["terms"])
            nc = sum(t["ncos"] for t in p["terms"])
            print(f"  k={k} terms parsed={nt} fitted={nf} terms+cos={nt + nc} test2={t2}",
                  "OK" if (nt == k and nt + nc == nf) else "MISMATCH")
        print("  example:", parse_formula(v["rows"][4][3])["conv"])
