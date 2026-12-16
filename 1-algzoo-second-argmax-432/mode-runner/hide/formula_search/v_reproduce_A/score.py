"""Re-score the lead's Pareto-front formulas for cases (0,1), (0,>1), (1,0).

(a) printed coefficients, evaluated on the test set (seed 13) and on the fit set (seed 11);
(b) least-squares refit on seed 11 (a free-phase cosine -> cos and sin columns), scored on seed 13.
Also checks the rules (allowed quantities, no indicators, f(ages) * one value part per term) and
the identities the lead lists for each case.
Usage: python -B score.py [all]   (default: k <= 8 and the last formula of each case)
"""
import re
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import formulas as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
NS0 = dict(np=np, P=lambda v: np.maximum(v, 0.0), N=lambda v: np.minimum(v, 0.0), DEG=DEG)
VALUE_NAMES = {"Mt", "Mp", "Mpp", "St", "Sp", "Spp", "xt", "xp"}
AGE_NAMES = {"aMt", "aMp", "aMpp", "aSt", "aSp", "aSpp"}
FUNCS = {"np", "P", "N", "DEG", "cos", "sin", "maximum", "minimum", "abs"}


def load(seed, case):
    d = np.load(HERE / f"states_{seed}.npz")
    return {k[len(case) + 1:]: d[k] for k in d.files if k.startswith(case + "_")}


def ev(expr, q):
    return np.broadcast_to(eval(expr, dict(NS0), q), q["y"].shape).astype(np.float64)


def rule_check(case, row):
    """Return a list of rule violations of one formula's text."""
    issues = []
    f = row["formula"]
    if "1[" in f or "==" in f or "<" in f or ">" in f:
        issues.append("indicator-like text")
    for sign, text in F.split_terms(f):
        term = F.parse_term(sign, text)
        expr = F.to_numpy(term["rest"])
        names = set(compile(expr, "", "eval").co_names)
        vals = re.findall(r"[PN]\((\w+)\)", expr)
        if len(vals) != 1:
            issues.append(f"term with {len(vals)} value parts: {text}")
        if not re.search(r"\*[PN]\(\w+\)$", expr) and not re.fullmatch(r"[PN]\(\w+\)", expr):
            issues.append(f"value part not a final factor: {text}")
        other = names - FUNCS - VALUE_NAMES - AGE_NAMES
        if other:
            issues.append(f"unknown names {other} in: {text}")
        if names & {"t"}:
            issues.append("uses t")
    return issues


IDENT = {  # the lead's identities per case, as pairs of arrays that must be equal
    "01": [("Mp", "St"), ("Mpp", "Sp"), ("xt", "Mt"), ("xp", "St"), ("aMt", 0), ("aSt", 1),
           ("aMp", 1), ("aMpp", "aSp")],
    "0g": [("Mp", "St"), ("Mpp", "St"), ("xt", "Mt"), ("aMt", 0), ("aMp", "aSt"), ("aMpp", "aSt")],
    "10": [("Mp", "Mt"), ("Mpp", "Sp"), ("xt", "St"), ("xp", "Mt"), ("aMt", 1), ("aSt", 0),
           ("aMp", 1), ("aMpp", "aSp")],
}


def identity_check(case, q):
    out = []
    for a, b in IDENT[case]:
        A = q[a]
        B = q[b] if isinstance(b, str) else b
        out.append(f"{a}={b}: {'holds' if np.array_equal(A, np.broadcast_to(B, A.shape)) else 'FAILS ' + str(np.mean(A != B))}")
    return out


def main(all_rows=False):
    cases = {"01": "(0,1)", "0g": "(0,>1)", "10": "(1,0)"}
    lines = []
    for case, label in cases.items():
        fit, test = load(11, case), load(13, case)
        rows, ident = F.read_case(case)
        vfit, vtest = fit["y"].var(), test["y"].var()
        lines.append(f"== case {label}: n_fit {len(fit['y'])}, n_test {len(test['y'])}, "
                     f"Var(y) fit {vfit:.4f}, test {vtest:.4f}")
        lines.append("   identities on test set: " + "; ".join(identity_check(case, test)))
        lines.append("   identities on fit set:  " + "; ".join(identity_check(case, fit)))
        # ranges of ages for the record
        lines.append("   age ranges (test): " + ", ".join(f"{a} {test[a].min()}..{test[a].max()}" for a in sorted(AGE_NAMES)))
        last = max(r["k"] for r in rows)
        lines.append(f"   {'k':>3} {'lead fit':>9} {'lead test2':>10} {'printed@13':>10} {'printed@11':>10} "
                     f"{'refit in':>9} {'refit out':>9} {'rel diff':>8}  rules")
        for r in rows:
            if not all_rows and r["k"] > 8 and r["k"] != last:
                continue
            full = F.to_numpy(r["formula"])
            p13 = np.mean((test["y"] - ev(full, test)) ** 2) / vtest
            p11 = np.mean((fit["y"] - ev(full, fit)) ** 2) / vfit
            terms = [F.parse_term(*t) for t in F.split_terms(r["formula"])]
            cols = [c for t in terms for c in t["cols"]]
            Xf = np.stack([ev(c, fit) for c in cols], 1)
            beta, *_ = np.linalg.lstsq(Xf, fit["y"], rcond=None)
            rin = np.mean((fit["y"] - Xf @ beta) ** 2) / vfit
            del Xf
            Xt = np.stack([ev(c, test) for c in cols], 1)
            rout = np.mean((test["y"] - Xt @ beta) ** 2) / vtest
            del Xt
            lead = float(r["test2"].rstrip("%")) / 100
            rel = rout / lead - 1
            flag = ""
            if (lead < 0.003 and abs(rout - lead) > 1e-4) or (lead >= 0.003 and abs(rel) > 0.03):
                flag = " FLAG"
            iss = rule_check(case, r)
            lines.append(f"   {r['k']:3d} {r['fit']:>9} {r['test2']:>10} {100*p13:9.3f}% {100*p11:9.3f}% "
                         f"{100*rin:8.3f}% {100*rout:8.3f}% {100*rel:+7.1f}%{flag}  "
                         + ("ok" if not iss else "; ".join(iss)))
        print("\n".join(lines[-(len(lines)):]))
        lines = []


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "all")
