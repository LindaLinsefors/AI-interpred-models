"""Formulas for y = zeta_runner / w_4 from Mp = M_{t-1}, S = S_t and their ages aMp, aS, found by sparse selection
(sparse/select_*.py: greedy, beam and lasso searches over dictionaries of value factor x mask x shape; the sets below
are from sparse/select_final.py, their constants from sparse/fit_formulas.py, fitted on 16,000,000 states of seeds
300..315 and chosen on 8,000,000 states of seeds 400..407).

Notation (used in all four):
    P = max(Mp, 0), Q = max(S, 0)
    e = |aS - aMp| if aS != aMp, else aMp     (age of the older input of the pair at the event that made the pair)
    m = min(aS, aMp) if aS != aMp, else 0     (steps since that event; on the diagonal aS = aMp the event is now)
    d = 0.9735^m (0.9735 = eigenvalue of the runner mode),  w = 42.75 deg (main clock) unless stated.
    after: aS < aMp;  before: aS > aMp;  diag: aS = aMp;  young: m <= 1.

FORMULAS = {name: (number of fitted parameters, predict)}.  The decay rate 0.9735 and the frequency 42.75 deg are the
network's own eigenvalues and are not counted; the frequency 38.3 deg of sparse_9 is fitted and counted.
"""
import numpy as np

W42, RHO = np.radians(42.75), 0.9735


def _parts(q):
    Mp, S = np.asarray(q["Mp"], float), np.asarray(q["S"], float)
    aMp, aS = np.asarray(q["aMp"]), np.asarray(q["aS"])
    diag = aS == aMp
    m = np.where(diag, 0, np.minimum(aS, aMp)).astype(float)
    return dict(P=np.maximum(Mp, 0), Q=np.maximum(S, 0), aMp=aMp, e=np.where(diag, aMp, np.abs(aS - aMp)).astype(float),
                m=m, d=RHO ** m, after=aS < aMp, before=aS > aMp, diag=diag)


def sparse_3(q):
    """y = (1.3766 [aMp >= 2] + 0.8232 sin(w e)) P + 6.2498 * 0.9735^aMp * Q"""
    p = _parts(q)
    return (1.3766 * (p["aMp"] >= 2) + 0.8232 * np.sin(W42 * p["e"])) * p["P"] + 6.2498 * RHO ** p["aMp"] * p["Q"]


def sparse_5(q):
    """y = (1.8443 - 0.7697 d [aMp = 1]) P + (1.1645 d sin(w e) + {5.9333 d if m >= 2; 4.7901 * 0.9735^aMp if m <= 1}) Q"""
    p = _parts(q)
    A = 1.8443 - 0.7697 * p["d"] * (p["aMp"] == 1)
    B = 1.1645 * p["d"] * np.sin(W42 * p["e"]) + np.where(p["m"] >= 2, 5.9333 * p["d"], 4.7901 * RHO ** p["aMp"])
    return A * p["P"] + B * p["Q"]


def sparse_9(q):
    """w9 = 38.3 deg (fitted).  y = -0.2434 + (0.9050 + 1.1451 d [aMp >= 2] + 0.2137 sin(3 w9 e)) P
         + (1.6085 d sin(w9 e) + 1.3369 [before, m = 1] + {5.6019 d if m >= 2; 3.9967 if m <= 1}) Q"""
    p, w = _parts(q), np.radians(38.3)
    A = 0.9050 + 1.1451 * p["d"] * (p["aMp"] >= 2) + 0.2137 * np.sin(3 * w * p["e"])
    B = (1.6085 * p["d"] * np.sin(w * p["e"]) + 1.3369 * (p["before"] & (p["m"] == 1))
         + np.where(p["m"] >= 2, 5.6019 * p["d"], 3.9967))
    return -0.2434 + A * p["P"] + B * p["Q"]


def sparse_16(q):
    """y = -0.2527 + A P + B Q with (w = 42.75 deg)
    A = 2.0814 d - 1.2975 [aMp = 1] + 0.1846 d cos(w e) [after] + 0.3560 d sin(w e) [before or diag] + 0.1863 sin(3 w e) [young]
    B = sin(w e) {1.4672 d if aMp = 1; 1.0516 if aMp >= 2} + 0.2981 cos(2 w e) - 0.3687 [before]
        + [before, m = 1] (1.0647 + 0.4006 sin(2 w e)) - 0.3889 [m = 0]
        + {6.1915 d if m >= 2; 4.9423 * 0.9735^aMp - 0.5796 d cos(w e) if m <= 1}"""
    p, w = _parts(q), W42
    e, d, young = p["e"], p["d"], p["m"] <= 1
    A = (2.0814 * d - 1.2975 * (p["aMp"] == 1) + 0.1846 * d * np.cos(w * e) * p["after"]
         + 0.3560 * d * np.sin(w * e) * (p["before"] | p["diag"]) + 0.1863 * np.sin(3 * w * e) * young)
    B = (np.sin(w * e) * np.where(p["aMp"] == 1, 1.4672 * d, 1.0516) + 0.2981 * np.cos(2 * w * e) - 0.3687 * p["before"]
         + (p["before"] & (p["m"] == 1)) * (1.0647 + 0.4006 * np.sin(2 * w * e)) - 0.3889 * (p["m"] == 0)
         + np.where(young, 4.9423 * RHO ** p["aMp"] - 0.5796 * d * np.cos(w * e), 6.1915 * d))
    return -0.2527 + A * p["P"] + B * p["Q"]


FORMULAS = {"sparse_3": (3, sparse_3), "sparse_5": (5, sparse_5), "sparse_9": (9, sparse_9), "sparse_16": (16, sparse_16)}
