"""Formulas for y = zeta_runner / w_4 from Mp = M_{t-1}, S = S_t and their ages aMp, aS: a values-only base whose
S+ coefficient is multiplied by a clock factor in the age difference (search and scores: factor/f1..f26, final numbers
in factor/f24_final.txt).

Notation: x+ = max(x, 0).  diag: aS = aMp (x_t is a new maximum, S_t is the old maximum M_{t-1});
after: aS < aMp (the runner-up arrived after the maximum); before: aS > aMp (the runner-up is the old maximum that
M_{t-1} overtook).
    e = |aS - aM| with aM the age of M_t:  |aS - aMp| off the diagonal, aMp on it
        (the age of the older input of the pair when the younger one arrived),
    m = min(aS, aMp) off the diagonal, 0 on it (steps since that event),
    g(e) = 1 + kap cos(42.75 deg * phi),  phi = max(e - e0, 0) off the diagonal if plateau, else e - e0.

    y = A Mp+ + B S+ + gA max(aMp, aS)
    A = 0 (diag),  a - delta [aMp = 1] (otherwise)
    B = [lev - delta [after, aS <= 1] + eta [e = 1, not diag] + jb [before, aMp >= 2]] g(e) 0.9735^max(m - 2, 0)
    lev = c on the diagonal (c = b if not given), b otherwise;  kap = kapR in the configuration after (if given).

42.75 deg (main clock) and 0.9735 (runner mode) are network constants, not fitted.  Constants fitted on
data(2_000_000, seed=3); forms chosen on seed 4.  Variance left on the bench (best possible 3.49%):
clock5 4.19%, clock6 3.99%, clock7 3.88%, clock10 3.81%.
"""
import numpy as np

OM = np.radians(42.75)
RHO = 0.9735


def predict(q, p, plateau):
    Mp, S = np.maximum(q["Mp"], 0.0), np.maximum(q["S"], 0.0)
    aMp, aS = np.asarray(q["aMp"]).astype(int), np.asarray(q["aS"]).astype(int)
    diag, after, before = aS == aMp, aS < aMp, aS > aMp
    e = np.where(diag, aMp, np.abs(aS - aMp))
    m = np.where(diag, 0, np.minimum(aS, aMp))
    lin = e - p["e0"]
    phi = np.where(diag, lin, np.maximum(lin, 0.0)) if plateau else lin
    kap = np.where(after, p.get("kapR", p["kap"]), p["kap"])
    lev = np.where(diag, p.get("c", p["b"]), p["b"])
    B0 = (lev - p["delta"] * (after & (aS <= 1)) + p.get("eta", 0.0) * ((e == 1) & ~diag)
          + p.get("jb", 0.0) * (before & (aMp >= 2)))
    B = B0 * (1 + kap * np.cos(OM * phi)) * RHO ** np.maximum(m - 2, 0)
    A = np.where(diag, 0.0, p["a"] - p["delta"] * (aMp == 1))
    return A * Mp + B * S + p.get("gA", 0.0) * np.maximum(aMp, aS)


# name: (plateau, fitted constants)
PARAMS = {
    "clock5": (True, dict(a=1.714, b=5.305, kap=0.2904, e0=2.762, delta=1.042)),
    "clock6": (True, dict(a=1.871, b=4.918, c=5.587, kap=0.3256, e0=2.860, delta=1.004)),
    "clock7": (True, dict(a=2.033, b=5.080, c=5.828, kap=0.2959, e0=2.911, delta=1.099, gA=-0.06544)),
    "clock10": (False, dict(a=2.052, b=5.291, c=5.749, kap=0.3282, kapR=0.2606, e0=2.830, delta=1.209, eta=0.9759,
                            jb=-0.2305, gA=-0.06621)),
}

FORMULAS = {name: (len(p), (lambda q, pl=pl, p=p: predict(q, p, pl))) for name, (pl, p) in PARAMS.items()}
