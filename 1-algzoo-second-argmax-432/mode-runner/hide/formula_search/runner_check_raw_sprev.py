"""Runner, 2026-12-16: check of Lyra's claim that free_cells_main.py's 'raw S_prev' row is really two columns
(S_prev+ and S_prev-) and that ONE column plain S_prev leaves 0.714%. Same data and fit as free_cells_main.py
(collect() reused); one column = T A with T = [e0, e1, e2 + e3].  Output: runner_check_raw_sprev.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.argv = ["x"]
HERE = Path(__file__).resolve().parent
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import free_cells_main as FC                                   # noqa: E402  (runs its own fits; output discarded)
T = {"M_t, S_t, S_prev+": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], float),
     "M_t, S_t, S_prev+ and S_prev- (two columns)": np.eye(4),
     "M_t, S_t, plain S_prev (one column)": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]], float)}
out = ["main case, S_t > 0: free per cell, variance left (fit seed 51 / test seed 52)"]
for name, keep in (("all", lambda c: True), ("after a new runner-up", lambda c: c[1] < c[0]), ("after an overtaking", lambda c: c[0] < c[1])):
    for lab, Tm in T.items():
        res = []
        for st in (FC.fit, FC.test):
            rss = yy = sy = nn = 0.0
            for c, s in st.items():
                if not keep(c):
                    continue
                f = FC.fit[c]
                beta = np.linalg.lstsq(Tm @ f[0] @ Tm.T, Tm @ f[1], rcond=None)[0]
                rss += s[2] - 2 * beta @ (Tm @ s[1]) + beta @ (Tm @ s[0] @ Tm.T) @ beta; yy += s[2]; sy += s[4]; nn += s[3]
            res.append(rss / (yy - sy ** 2 / nn))
        out.append(f"{name}, {lab}: {res[0]:.3%} / {res[1]:.3%}")
print("\n".join(out)); (HERE / "runner_check_raw_sprev.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
