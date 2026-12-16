"""Juniper, 2026-12-16, Linda's question on tables 6 and 8 of ../report.md: divide each part's piece by the total
(all parts) of the same event, then take the mean and the spread over events.  Uses the per-event values collected by
handover_spread.py (its code up to the point where it prints).  Shown to her in chat; not in the report.

For a new maximum the total is below 5 (score units per unit of the old maximum) in 2-4% of events and negative in
0.5%, and the share then explodes; so each block is printed for all events and for events whose total is above 5.

Output: handover_shares.txt.   Run: python -B handover_shares.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
src = (HERE / "handover_spread.py").read_text(encoding="utf-8").split("out = []\nfor ev, name in")[0]
ns = {"__file__": str(HERE / "handover_spread.py")}
exec(compile(src, "handover_spread.py", "exec"), ns)
vals, ROWS = ns["vals"], ns["ROWS"]
lines = []
for ev, name in (("B", "new runner-up (table 6)"), ("A", "new maximum (table 8)")):
    for label, cond in (("all events", None), ("events whose total is above 5", 5.0)):
        lines.append(f"{name}; {label}: share of the total = piece / total per event; mean (sd) | median")
        for k in ROWS:
            cells = []
            for j in range(3):
                tot = np.concatenate(vals[(ev, j, "all parts")]); v = np.concatenate(vals[(ev, j, k)])
                m = np.ones(len(tot), bool) if cond is None else tot > cond
                s = v[m] / tot[m]
                cells.append(f"{s.mean():8.2f} ({s.std():8.2f}) | {np.median(s):5.2f}")
            lines.append(f"   {k:20s} " + "   ".join(cells))
        tot0 = [np.concatenate(vals[(ev, j, "all parts")]) for j in range(3)]
        lines.append("   share of events with total above 5: " + ", ".join(f"{(t > 5).mean():.3f}" for t in tot0)
                     + ";  total below 0: " + ", ".join(f"{(t < 0).mean():.3f}" for t in tot0))
        lines.append("")
(HERE / "handover_shares.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
