"""Combine the V estimates of the four seeds (inverse-variance weights) and compare with the lead's."""
import re, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
runs = {}
for f in sorted(H.glob("vbp_seed*.txt")):
    for line in f.read_text().splitlines():
        m = re.match(r"^(\(\S+\))\s+\S+\s+\S+\s+(\S+)\s+(\S+)", line)
        if m:
            runs.setdefault(m[1], []).append((float(m[2]), float(m[3])))
lead = {}
for line in (H.parent / "best_possible.txt").read_text().splitlines():
    c = [x.strip() for x in line.split("|")]
    if len(c) > 7 and c[1].startswith("("):
        share_var = float(c[4]) / float(c[6].rstrip("%")) * 100     # V / (percent / 100) = Var(y | case)
        lead[c[1]] = (float(c[6].rstrip("%")), float(c[5]) / share_var * 100)
for k, v in runs.items():
    a = np.array(v); wts = 1 / a[:, 1] ** 2
    m = (a[:, 0] * wts).sum() / wts.sum(); se = wts.sum() ** -0.5
    L, Lse = lead[k]
    print(f"{k:8s} mine {m:.4f} +- {se:.4f} %  (seeds: {', '.join(f'{x:.3f}' for x in a[:, 0])})"
          f"   lead {L:.3f} +- {Lse:.4f} %   z = {(m - L) / np.hypot(se, Lse):+.2f}")
