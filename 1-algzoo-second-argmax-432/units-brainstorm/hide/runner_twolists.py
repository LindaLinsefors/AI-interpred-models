"""Runner, 2026-12-30 (units brainstorm, round 3). r(a) = own value + largest of the others - M, on real forward passes.

State after x_t, seen through one more 0 (so every old input is on its place): score differences to the newest entry / 61.8.
   T(a)  = comparators' share                     should be the largest input other than a:   M, and S for the maximum
   v(a)  = everybody else's share                 should be own value minus M (floor for unimportant inputs)
   r(a)  = T(a) + v(a)                            remembered value
(1) two example sequences, printed as tables; (2) statistics on natural states: T and v by role, ages >= 2 at the reading;
(3) how blurred: T at the neighbours of the maximum (distance 1, 2, 3, 4).
Output: runner_twolists.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us = U[::-1]; C = [1, 6, 7, 8]; Q = [i for i in range(16) if i not in C]; K = 61.8


def lists(h):
    """h (N, 16) -> T, v (N, 9) for ages 1..9 at the next step"""
    z = np.maximum(h @ W.T, 0)
    c, q = z[:, C] @ Us[:, C].T, z[:, Q] @ Us[:, Q].T
    return (c[:, 1:] - c[:, [0]]) / K, (q[:, 1:] - q[:, [0]]) / K


out = []
for x in ([1.0, 0.2, -0.3, 0.5, 0.1, 0.7, -0.2, 0.9, 0.6, 0.3], [0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4]):
    out += [f"x = {x}", "  after    |  T(a), inputs x_0, x_1, ...  (ideal: M; S at the maximum *)            |  v(a) + M  (ideal: own value)                           |  r(a)"]
    h = np.zeros((1, 16))
    for t in range(9):
        h = np.maximum(x[t] * w + h @ W.T, 0)
        if t < 2:
            continue
        T, v = lists(h); M = max(x[:t + 1]); p = int(np.argmax(x[:t + 1]))
        f = lambda a: " ".join(f"{a[0, t - s]:5.2f}{'*' if s == p else ' '}" for s in range(t + 1)).ljust(55)
        out.append(f"  x_{t} = {x[t]:+.1f} |  {f(T)}|  {f(v + M)}|  {f(T + v)}")
    out.append("")
N = 60_000
X = sample(N, seed=1330)[:, :9]; R = np.arange(N); h = np.zeros((N, 16))
for t in range(9):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
T, v = lists(h); od = np.argsort(-X, 1); M, S, Th = [X[R, od[:, i]] for i in range(3)]; ag = 9 - od                # age at the reading
k = (S > 0.2 * M) & (ag[:, 0] >= 2) & (ag[:, 1] >= 2)
q3 = lambda z: f"{np.median(z):+.2f} [{np.quantile(z, .1):+.2f}, {np.quantile(z, .9):+.2f}]"
g = lambda A, i: A[R, ag[:, i] - 1]
out += [f"natural states, 9 inputs read, both top inputs at least 2 old at the reading ({k.sum():,}); median [10%, 90%], units of M",
        f"   T at the maximum minus S            {q3(((g(T, 0) - S) / M)[k])}", f"   T at the runner-up minus M          {q3(((g(T, 1) - M) / M)[k])}", f"   T at the third minus M              {q3(((g(T, 2) - M) / M)[k & (ag[:, 2] >= 2)])}",
        f"   v at the maximum (ideal 0)          {q3((g(v, 0) / M)[k])}", f"   v at the runner-up minus (S - M)    {q3(((g(v, 1) - S + M) / M)[k])}", f"   r at the runner-up minus S          {q3(((g(T + v, 1) - S) / M)[k])}",
        f"   r at the maximum minus S            {q3(((g(T + v, 0) - S) / M)[k])}", "", "   T(a) by distance d from the maximum's place, as (T - S) / (M - S), states with M - S > 0.3 M (ideal: 0 at d = 0, 1 elsewhere)"]
k2 = k & (M - S > 0.3 * M)
for d in range(-5, 6):
    a = ag[:, 0] + d; kk = k2 & (a >= 2) & (a <= 9)
    if kk.sum() > 200:
        out.append(f"      d = {d:+d}: {q3(((T[R, np.clip(a, 1, 9) - 1] - S) / (M - S))[kk])}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_twolists.txt").write_text(txt + "\n", encoding="utf-8")
