"""One line per target from v9_brute_<dist>.txt.   Run:  python -B v9_compact.py > v9_compact.txt"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

for dist in ("normal", "uniform"):
    text = (HERE / f"v9_brute_{dist}.txt").read_text(encoding="utf-8")
    rows = [[c.strip() for c in ln.split("|")[1:-1]] for ln in text.split("######## table ########")[1].splitlines() if ln.startswith("| M_")]
    eps = sorted({float(r[2]) for r in rows}, reverse=True)
    print(f"\n######## inputs iid {dist}: brute force (natural states within the tolerance) against the lead's resample ########")
    print(f"| target (two values, ONE age) | n brute, eps {eps[1]} | mean y: brute | resample | z at eps {eps[0]} / {eps[1]} / {eps[2]} | sd y: brute | resample "
          f"| p(t) | p(age not fixed) | p(case) | t fixed, per step: steps, largest abs z, sd ratio, smallest p | seeded z (y): t free / t fixed |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    names = []
    for r in rows:
        if r[1] not in names and "fixed" not in r[1] and "seeded" not in r[1]:
            names.append(r[1])
    for nm in names:
        by = {float(r[2]): r for r in rows if r[1] == nm}
        mid = by[eps[1]]
        tf = [r for r in rows if r[1].startswith(nm + ", t fixed")][0]
        steps = re.search(r"steps \[(.*)\]", tf[1]).group(1).replace(" ", "")
        sd = [r for r in rows if r[1] == nm + ", seeded"][0][6].split(" ")[0], [r for r in rows if r[1] == nm + ", seeded, t fixed"][0][6].split(" ")[0]
        print(f"| {nm} | {mid[3]} | {mid[4]} | {mid[5]} | {by[eps[0]][6]} / {mid[6]} / {by[eps[2]][6]} | {mid[7]} | {mid[8]} | {mid[9]} | {mid[10]} | {mid[11]} | "
              f"{steps}; {tf[6].replace('max abs z ', '')}; {tf[7].replace('sd ratio ', '')}; {tf[10].replace('smallest p ', '')} | {sd[0]} / {sd[1]} |")
    print(text.strip().splitlines()[-2])
    print(text.strip().splitlines()[-1])
