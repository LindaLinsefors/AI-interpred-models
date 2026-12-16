"""Re-score the lead's Pareto-front formulas of one case (v_reproduce_B).

python -B run.py "<case>" [n_states]   -> writes result_<tag>.txt beside this script.
Fit and test sets: n_states fresh states of the case each (seeds 1101+i / 2101+i).
Scored formulas: k <= 8 terms and the last one of the case.
"""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

from gen import collect, CASES
from parse import read_md, parse_formula, convert, ENV

HERE = Path(__file__).resolve().parent
MD = HERE.parent / "pareto_fronts.md"
ALLOWED_V = {"Mt", "M1", "M2", "St", "S1", "S2", "xt", "x1"}
ALLOWED_A = {"aMt", "aM1", "aM2", "aSt", "aS1", "aS2"}
CHUNK = 500_000


def env(q, sl):
    e = dict(ENV)
    for k in ("Mt", "M1", "M2", "St", "S1", "S2", "xt", "x1"):
        e[k] = q[k][sl]
    for k in ALLOWED_A:
        e[k] = q[k][sl].astype(np.float64)
    return e


def chunks(n):
    for s in range(0, n, CHUNK):
        yield slice(s, min(s + CHUNK, n))


def score_printed(f, q):
    n, sse = len(q["y"]), 0.0
    for sl in chunks(n):
        sse += np.sum((q["y"][sl] - eval(f["printed"], env(q, sl))) ** 2)
    return sse / n / q["y"].var()


def design(f, e, m):
    X = np.empty((m, len(f["cols"])))
    for j, c in enumerate(f["cols"]):
        X[:, j] = np.broadcast_to(eval(c, e), (m,))
    return X


def refit(f, qf, qt):
    p = len(f["cols"])
    G, b = np.zeros((p, p)), np.zeros(p)
    for sl in chunks(len(qf["y"])):
        X = design(f, env(qf, sl), sl.stop - sl.start)
        G += X.T @ X
        b += X.T @ qf["y"][sl]
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    beta_s, _, rank, sv = np.linalg.lstsq(G / np.outer(d, d), b / d, rcond=1e-13)
    beta = beta_s / d
    sse_fit = (qf["y"] @ qf["y"] - 2 * beta @ b + beta @ G @ beta)
    sse = 0.0
    for sl in chunks(len(qt["y"])):
        X = design(f, env(qt, sl), sl.stop - sl.start)
        sse += np.sum((qt["y"][sl] - X @ beta) ** 2)
    return (sse / len(qt["y"]) / qt["y"].var(), sse_fit / len(qf["y"]) / qf["y"].var(),
            rank, p, beta)


def check_identities(text, q):
    out = []
    for item in [s for s in text.split(", ") if s]:
        lhs, rhs = [convert(s.strip()) for s in item.split(" = ")]
        e = env(q, slice(0, len(q["y"])))
        ok = np.mean(np.asarray(eval(lhs, e)) == np.asarray(eval(rhs, e)))
        out.append(f"{item}: holds in {100 * ok:.4f}% of states")
    return out


def check_rules(f, case):
    bad = []
    main = case == "(>1,>1)"
    av = {"Mt", "St"} if main else ALLOWED_V
    aa = {"aMt", "aSt"} if main else ALLOWED_A
    for i, t in enumerate(f["terms"]):
        if len(t["vals"]) != 1:
            bad.append(f"term {i + 1}: {len(t['vals'])} value factors")
        for _, v in t["vals"]:
            if v not in av:
                bad.append(f"term {i + 1}: value {v} not allowed")
        for a in t["ages"]:
            if a not in aa:
                bad.append(f"term {i + 1}: age {a} not allowed")
        if t["indicator"]:
            bad.append(f"term {i + 1}: indicator-like syntax")
    for tok in ("1[", "\U0001d7d9", "if ", "where"):
        if tok in f["text"]:
            bad.append(f"token {tok!r} in text")
    return bad


def main():
    case = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2_100_000
    i = list(CASES).index(case)
    t0 = time.time()
    rows = read_md(MD, [case])[case]
    qf = collect(case, n, 1101 + i)
    qt = collect(case, n, 2101 + i)
    lines = [f"case {case}: fit {n} states (seed {1101 + i}), test {n} states (seed {2101 + i}); "
             f"share of population {qf['frac']:.4f}; var y (test) {qt['y'].var():.4f}; "
             f"generation {time.time() - t0:.0f} s"]
    lines.append("identities (test set):")
    lines += ["  " + s for s in check_identities(rows["identities"], qt)]
    sel = [r for r in rows["rows"] if r[0] <= 8] + [rows["rows"][-1]]
    lines.append("k | fitted | lead test2 % | printed % | refit test % | refit fit % | rank/cols | flag | rules")
    for k, nfit, lead, text in sel:
        f = parse_formula(text)
        pr = 100 * score_printed(f, qt)
        rt, rf, rank, p, beta = refit(f, qf, qt)
        rt, rf = 100 * rt, 100 * rf
        tol = 0.01 if max(lead, rt) < 0.3 else 0.03 * lead
        flag = "FLAG" if abs(rt - lead) > tol else "ok"
        bad = check_rules(f, case)
        lines.append(f"{k} | {nfit} | {lead:.3f} | {pr:.4f} | {rt:.4f} | {rf:.4f} | {rank}/{p} | {flag} "
                     f"({100 * (rt - lead) / lead:+.2f}% rel) | {'; '.join(bad) or 'ok'}")
        print(lines[-1], flush=True)
    lines.append(f"total time {time.time() - t0:.0f} s")
    tag = case.replace(">", "g").replace("(", "").replace(")", "").replace(",", "_")
    (HERE / f"result_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
