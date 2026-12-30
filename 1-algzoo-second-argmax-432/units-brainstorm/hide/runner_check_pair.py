"""Runner, 2026-12-30. Lyra's pair of sequences: same level, same runner coordinate, different runner-up.  Output: runner_check_pair.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402
from modes import LEFT, ORD                                             # noqa: E402

out = []
for M, S in ((1.0, 0.43156756), (0.89284161, 0.80355745)):
    h = np.zeros(16)
    for x in (M, 0, 0, 0, 0, 0, S, 0, 0):
        h = np.maximum(x * w + W @ h, 0)
    lev, run = (np.real(LEFT[k] @ h[ORD]) / 10.157 for k in ("level", "runner"))
    s = U @ np.maximum(0.7 * w + W @ h, 0)
    out.append(f"M = {M:.8f}, S = {S:.8f}: level {lev:.6f}, runner {run:.6f} (units of w_4); answer now: position {int((U @ h)[1:].argmax())} (S is at 6);  next input 0.7: its score minus S's {s[9] - s[6]:+.2f}, named position {int(s.argmax())}, true runner-up {9 if 0.7 > S else 6}")
print("\n".join(out)); (HERE / "runner_check_pair.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
