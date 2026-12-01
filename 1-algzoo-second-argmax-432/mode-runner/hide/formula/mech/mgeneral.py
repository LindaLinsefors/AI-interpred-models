"""One general mechanism-shaped model with switchable parameters, for elimination runs.

    g_c(e)  = cos(phi(e) - psi_c),   phi(e) = om (e - 1) - kink [e >= 2]          (clock phase at the event)
    diag:    y = (ad + Gd g_d(e)) Mp+                                               (x_t a new maximum, e = aMp)
    after:   y = [a - dA [aMp = 1] - k Ga g_a(e)] rA^(m-2)+ Mp+ + [b + Ga g_a(e) - dB [aS <= 1] + e1 [e = 1]] rB^(m-2)+ S+
    before:  y = [a - dA [aMp = 1]] rA^(m-2)+ Mp+ + [b + Gb g_b(e) + e1b [e = 1]] rB^(m-2)+ S+
with e = |aS - aMp| (aMp on the diagonal), m = min(aS, aMp), (m-2)+ = max(m - 2, 0).
Later switches (off by default, see tables()): ab, bb (own a, b for 'before'), sA, e1d, lon/launch (g(1) replaced by
a constant), yd (pulse step on the diagonal), kz (no k-term at e = 1), rc (radius decay of g), Gold (amplitude
change for m >= 2).  The final formulas are written out separately in ../cand_mech.py.
A spec maps a parameter name to None (free), a number (fixed) or the name of another parameter (tied)."""
import numpy as np

from mforms import AF, BF, DG, E, MM, RAD, run   # noqa: F401
from mlib import AM, AS, LAM

MM2 = np.maximum(MM - 2.0, 0)
DEFAULT = dict(a=1.9, b=5.3, ad=5.6, Gd=1.9, Ga=1.3, Gb=1.5, pd=74.0, pa=72.0, pb=49.0, dA=1.05, dB=1.25, rA=0.98, rB=LAM,
               e1=0.9, e1b=0.0, k=0.0, om=42.75, kink=6.75, ab="a", bb="b", sA=0.0, e1d=0.0, lon=0.0, launch=1.0, yd=0.0, kz=0.0,
               rc=1.0, Gold=0.0)
FIXED0 = dict(e1b=0.0, k=0.0, om=42.75, kink=6.75, ab="a", bb="b", sA=0.0, e1d=0.0, lon=0.0, launch=1.0, yd=0.0, kz=0.0,
              rc=1.0, Gold=0.0)   # off/fixed/tied unless freed


def tables(p):
    """Extra switches: ab, bb (before: own a, b); sA (before: A gets -sA g_b(e)); e1d (diagonal: bump at e = 1);
    lon = 1: every g at e = 1 is replaced by `launch` (there the thresholds are set by neuron 4's pulse, not by the clock);
    yd (1: the pulse step dA applies on the diagonal too, where aMp = 1); kz = 1: no k-term at e = 1;
    rc: every g times rc^(e-2)+ (the clock radius shrinks by |lambda_clock| per step); Gold: added to the
    amplitude where m >= 2 (after neuron 5's write has arrived)."""
    ph = p["om"] * (E - 1) - p["kink"] * (E >= 2)
    g = lambda psi: (np.where((E == 1) & (p["lon"] > 0.5), p["launch"], np.cos(RAD * (ph - psi))) * p["rc"] ** np.maximum(E - 2, 0)
                     * (1 + p["Gold"] * (MM >= 2)))
    ga, gb, gd = g(p["pa"]), g(p["pb"]), g(p["pd"])
    yA = (AM == 1) & ~DG
    decA, decB = p["rA"] ** MM2, p["rB"] ** MM2
    A = np.where(DG, p["ad"] + p["Gd"] * gd + p["e1d"] * (E == 1) - p["yd"] * p["dA"] * (AM == 1),
                 np.where(AF, (p["a"] - p["dA"] * yA - p["k"] * p["Ga"] * ga * (1 - p["kz"] * (E == 1))) * decA,
                          (p["ab"] - p["dA"] * yA - p["sA"] * gb) * decA))
    Bc = np.where(AF, p["b"] + p["Ga"] * ga - p["dB"] * (AS <= 1) + p["e1"] * (E == 1),
                  p["bb"] + p["Gb"] * gb + p["e1b"] * (E == 1))
    return A, np.where(DG, 0, Bc * decB)


def build(spec):
    """spec: name -> None (free), number (fixed), or name of a parameter (tied).  Unlisted: DEFAULT free, FIXED0 fixed."""
    full = {n: (FIXED0[n] if n in FIXED0 else None) for n in DEFAULT}
    full.update(spec)
    free = [n for n, v in full.items() if v is None]

    def resolve(th):
        p = dict(zip(free, th))
        for n, v in full.items():
            if v is not None:
                p[n] = v if not isinstance(v, str) else None
        for _ in range(3):                                   # ties may chain
            for n, v in full.items():
                if isinstance(v, str):
                    p[n] = p[v]
        return p
    start = {n: (DEFAULT[DEFAULT[n]] if isinstance(DEFAULT[n], str) else DEFAULT[n]) for n in DEFAULT}
    return dict(names=free, start=[start[n] for n in free], f=lambda p: tables(resolve([p[n] for n in free]))), resolve
