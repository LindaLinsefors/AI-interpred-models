"""Formulas for the runner coordinate y = zeta_runner / w_4 from Mp = M_{t-1}, S = S_t and their ages aMp, aS
(harmonic angle; fitting scripts and outputs in harm/, constants from harm/h16_final_fit.txt).

Quantities (x+ = max(x, 0); all are functions of Mp, S, aMp, aS only):
    e  = aMp if aS = aMp, else |aS - aMp|   age of the then-maximum when the current pair (maximum, runner-up) formed:
         the overtaken M_{t-1} if x_t is a new maximum, M_{t-1} if the runner-up came after it, S_t if it came before
    m  = min(aS, aMp) if aS != aMp, else 0  steps since that event
    D  = 0.9735^(m - 2) if m >= 2, else 1   decay with the runner eigenvalue once neuron 5's write is in (not fitted)
    N  = [aS != aMp]                        x_t is not a new maximum (if it is, S+ = Mp+)
    J  = [aMp = 1]                          M_{t-1} is one step old
    Y  = [aS < aMp and aS <= 1]             the runner-up arrived after the maximum, at this step or the last
    E1 = [e = 1];  w = 42.75 deg, the clock's rotation per step (not fitted)
Each formula is  y = D * (Mp+ * A + S+ * B)  with A, B below.  FORMULAS = {name: (number of fitted numbers, predict)}.
"""
import numpy as np

W = np.radians(42.75)
RHO = 0.9735


def _q(q):
    aMp, aS = np.asarray(q["aMp"]), np.asarray(q["aS"])
    new_max = aS == aMp
    e = np.where(new_max, aMp, np.abs(aS - aMp))
    m = np.where(new_max, 0, np.minimum(aS, aMp))
    one = np.ones(len(e))
    return dict(Mp=np.maximum(q["Mp"], 0), S=np.maximum(q["S"], 0), D=np.where(m >= 2, RHO ** (m - 2.0), 1.0),
                N=one * ~new_max, J=one * (aMp == 1), Y=one * ((aS < aMp) & (aS <= 1)), E1=one * (e == 1),
                after=one * (aS < aMp), before=one * (aS > aMp), old=one * (~new_max & (m >= 2)), young=one * (~new_max & (m <= 1)),
                c=np.cos(W * e), s=np.sin(W * e), s2=np.sin(2 * W * e))


def h5(q):
    """y = D [Mp+ N (1.857 - 1.086 J) + S+ (5.622 - 1.340 Y + 1.282 sin(w e))]"""
    p = _q(q)
    A = p["N"] * (1.8574 - 1.0856 * p["J"])
    B = 5.6218 - 1.3400 * p["Y"] + 1.2821 * p["s"]
    return p["D"] * (p["Mp"] * A + p["S"] * B)


def h7(q):
    """y = D [Mp+ N (1.648 - 1.137 J + 0.591 E1) + S+ (5.581 - 1.278 Y + 1.373 sin(w e) - 0.653 cos(w e))]"""
    p = _q(q)
    A = p["N"] * (1.6477 - 1.1374 * p["J"] + 0.5909 * p["E1"])
    B = 5.5809 - 1.2783 * p["Y"] + 1.3730 * p["s"] - 0.6533 * p["c"]
    return p["D"] * (p["Mp"] * A + p["S"] * B)


def h11(q):
    """H7 with configuration-dependent offset and amplitudes of the S+ term, and E1 on S+ for young states."""
    p = _q(q)
    A = p["N"] * (1.8212 - 1.2353 * p["J"] + 0.3525 * p["E1"])
    B = (5.5996 - 1.6051 * p["Y"] + 1.5862 * p["s"] - 0.9283 * p["c"]
         - 0.3549 * p["before"] + 0.6271 * p["old"] * p["c"] - 0.4958 * p["after"] * p["s"] + 0.9681 * p["young"] * p["E1"])
    return p["D"] * (p["Mp"] * A + p["S"] * B)


def h14(q):
    """H11 plus a second harmonic in Y, cos(w e) on Mp+ after the maximum, and E1 on S+ off the diagonal."""
    p = _q(q)
    A = p["N"] * (1.8638 - 1.2136 * p["J"] + 0.1755 * p["E1"] + 0.1630 * p["after"] * p["c"])
    B = (5.5424 - 1.5713 * p["Y"] + 1.6302 * p["s"] - 1.0306 * p["c"]
         - 0.4471 * p["before"] + 0.5085 * p["old"] * p["c"] - 0.6189 * p["after"] * p["s"] + 0.9325 * p["young"] * p["E1"]
         + 0.4341 * p["N"] * p["E1"] - 0.2554 * p["Y"] * p["s2"])
    return p["D"] * (p["Mp"] * A + p["S"] * B)


FORMULAS = {"harm H5": (5, h5), "harm H7": (7, h7), "harm H11": (11, h11), "harm H14": (14, h14)}
