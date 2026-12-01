"""Sceptic review of tape_v2.md: own tape projector, built directly from the eigen-decomposition of A = W[o, o].
The tape modes are picked by eigenvalue (alt -0.928; short 0.735 at 42.99 deg; h2 0.937 at 83.28; h3 0.837 at 124.78).
P = tape projector on the 13 non-pulse units, PA = A P = the tape part after one resting step (coordinates times eigenvalues)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True
import numpy as np
from common import w, W, U, ORD, PULSE, run, sample

A = W[np.ix_(ORD, ORD)]
lam, V = np.linalg.eig(A)
L = np.linalg.inv(V)


def pick(mod, deg):
    return [k for k in range(13) if abs(abs(lam[k]) - mod) < 2e-3 and abs(abs(np.degrees(np.angle(lam[k]))) - deg) < 0.5]


SEL = {"alt": pick(0.928, 180), "short": pick(0.735, 42.99), "h2": pick(0.937, 83.28), "h3": pick(0.837, 124.78)}
assert [len(v) for v in SEL.values()] == [1, 2, 2, 2], SEL
IDX = sum(SEL.values(), [])
P = np.real(V[:, IDX] @ L[IDX, :])
PA = np.real(V[:, IDX] @ np.diag(lam[IDX]) @ L[IDX, :])
Uo = U[:, ORD]


def tape13(H):
    return H[..., ORD] @ P.T


def tape_part(H):
    out = np.zeros(H.shape)
    out[..., ORD] = tape13(H)
    return out


def rest_part(H):
    return H - tape_part(H)


def hybrid(Hrec, Hdon):
    """rest of the recipient + tape part of the donor"""
    return rest_part(Hrec) + tape_part(Hdon)


def aged(H):
    """H with every tape coordinate multiplied by its eigenvalue (rest untouched)"""
    out = H.copy()
    out[..., ORD] += H[..., ORD] @ (PA - P).T
    return out


def ans(h):
    return (h @ U.T).argmax(-1)


def tape_scores(H):
    return tape13(H) @ Uo.T


def stats(x, t):
    pre = x[:, : t + 1]
    o = np.argsort(-pre, 1, kind="stable")
    ar = np.arange(len(x))
    d = {"pM": o[:, 0], "pS": o[:, 1], "pT": o[:, 2]}
    for k, nm in (("pM", "M"), ("pS", "S"), ("pT", "T")):
        d[nm] = pre[ar, d[k]]
        d["a" + nm] = t - d[k]
    d["quiet"] = (d["aM"] >= 2) & (d["aS"] >= 2) & (d["S"] > 0)
    return d


def sub(d, m):
    return {k: v[m] for k, v in d.items()}
