"""Cell-level sufficient statistics and subset search for formulas sum_j c_j f_j(ages) v_j.
A cell = one tuple of the six ages; every f depends on the ages only, so Gram entries are sums over cells of
f_i f_j * (sum over the cell's rows of v_i v_j).  Exact for any candidate set, without touching rows again.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fs_common import f_eval  # noqa: E402

VALS = ["M", "Mp", "Mpp", "S", "Sp", "Spp", "x0", "x1"]
AGES = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]
NAMES = {"M": "M_t", "Mp": "M_{t-1}", "Mpp": "M_{t-2}", "S": "S_t", "Sp": "S_{t-1}", "Spp": "S_{t-2}", "x0": "x_t",
         "x1": "x_{t-1}", "aM": "a(M_t)", "aS": "a(S_t)", "aMp": "a(M_{t-1})", "aSp": "a(S_{t-1})",
         "aMpp": "a(M_{t-2})", "aSpp": "a(S_{t-2})"}
NP = 16                                                    # value part p = 2*i + (0: v+, 1: v-)


def pname(p):
    return NAMES[VALS[p // 2]] + ("+" if p % 2 == 0 else "-")


def load(tag, c, nmax=None):
    d = np.load(HERE / f"data_{tag}_c{c}.npz")
    s = slice(None, nmax)
    return d["V"][s], d["A"][s], d["y"][s]


class Stats:
    def __init__(self, V, A, y):
        key = A.astype(np.int64) @ (10 ** np.arange(6))
        cells, idx = np.unique(key, return_inverse=True)
        C = len(cells)
        P = np.empty((len(V), NP))
        P[:, 0::2], P[:, 1::2] = np.maximum(V, 0), np.minimum(V, 0)
        self.Mvv = np.zeros((C, NP, NP))
        for i in range(NP):
            for j in range(i, NP):
                self.Mvv[:, i, j] = self.Mvv[:, j, i] = np.bincount(idx, P[:, i] * P[:, j], C)
        self.Mvy = np.stack([np.bincount(idx, P[:, i] * y, C) for i in range(NP)], 1)
        self.cnt = np.bincount(idx, minlength=C)
        self.n, self.yy, self.sy = len(y), float(y @ y), float(y.sum())
        self.var = self.yy / self.n - (self.sy / self.n) ** 2
        self.ages = (cells[:, None] // 10 ** np.arange(6)) % 10
        self.q = {a: self.ages[:, i].astype(float) for i, a in enumerate(AGES)}
        self.q["t"] = np.zeros(C)

    def free_cells(self, parts):
        """Variance left with a free coefficient per cell for each value part in `parts`."""
        rss = self.yy
        for c in range(len(self.cnt)):
            G = self.Mvv[c][np.ix_(parts, parts)]
            b = self.Mvy[c, parts]
            rss -= b @ np.linalg.lstsq(G, b, rcond=1e-12)[0]
        return rss / self.n / self.var


# ------------------------------------------------------------------ f evaluation on cells
def u_of(q, u):
    """u = (a, x) | (d, x, y) | (ad, x, y) | (mn, x, y) | (mx, x, y) | (s, x, y) | (l, x, y, k) = x - k y."""
    if u[0] == "a":
        return q[u[1]]
    a, b = q[u[1]], q[u[2]]
    if u[0] == "d":
        return a - b
    if u[0] == "ad":
        return np.abs(a - b)
    if u[0] == "mn":
        return np.minimum(a, b)
    if u[0] == "mx":
        return np.maximum(a, b)
    if u[0] == "s":
        return a + b
    if u[0] == "l":
        return a - u[3] * b
    raise ValueError(u)


def fval(q, f):
    """f = (dc, r, deg, c|s, u) | (pw, r, u) [sign(r)^u |r|^u] | (lin, u) | (sq, u) | (log, u) | (inv, u)
    | (prod, r1, u1, g) = r1^u1 * g | (const,) | (lead, f_lead)."""
    k = f[0]
    if k == "const":
        return np.ones(len(q["t"]))
    if k == "lead":
        return f_eval(q, f[1], {})
    if k == "prod":
        return f[1] ** u_of(q, f[2]) * fval(q, f[3])
    u = u_of(q, f[-1])
    if k == "dc":
        return f[1] ** u * (np.cos if f[3] == "c" else np.sin)(np.radians(f[2]) * u)
    if k == "pw":
        return np.sign(f[1]) ** u * abs(f[1]) ** u
    if k == "lin":
        return u
    if k == "sq":
        return u * u
    if k == "log":
        return np.log1p(np.abs(u))
    if k == "inv":
        return 1.0 / (1.0 + np.abs(u))
    raise ValueError(f)


def gram(st, gspec):
    cols, pc = [], []
    for p, fs in gspec:
        for f in fs:
            cols.append(fval(st.q, f))
            pc.append(p)
    F, pc = np.column_stack(cols), np.array(pc)
    G = np.einsum("ci,cj,cij->ij", F, F, st.Mvv[:, pc][:, :, pc])
    b = np.einsum("cj,cj->j", F, st.Mvy[:, pc])
    return G, b


def fit_beta(st, gspec):
    G, b = gram(st, gspec)
    beta = np.linalg.lstsq(G, b, rcond=1e-12)[0]
    return beta, (st.yy - b @ beta) / st.n / st.var


def score(st, gspec, beta):
    G, b = gram(st, gspec)
    return (st.yy - 2 * beta @ b + beta @ G @ beta) / st.n / st.var


# ------------------------------------------------------------------ the search on one Stats
class Search:
    TOL = 1e-6

    def __init__(self, st, groups):
        """groups: list of (p, [f, ...]) (1 or 2 f's)."""
        self.st, self.groups = st, groups
        cols, pc, gid = [], [], []
        for g, (p, fs) in enumerate(groups):
            for f in fs:
                cols.append(fval(st.q, f))
                pc.append(p)
                gid.append(g)
        F = np.column_stack(cols)
        self.pc, self.gid = np.array(pc), np.array(gid)
        dg = np.einsum("cj,cj,cj->j", F, F, st.Mvv[:, self.pc, self.pc])
        s = np.sqrt(np.maximum(dg, 0))
        s[s == 0] = 1.0
        self.F, self.s = F / s, s
        self.dg = dg / s ** 2
        self.b = np.einsum("cj,cj->j", self.F, st.Mvy[:, self.pc])
        ng = len(groups)
        self.cols = [[] for _ in range(ng)]
        for j, g in enumerate(self.gid):
            self.cols[g].append(j)
        self.c1 = np.array([c[0] for c in self.cols])
        self.c2 = np.array([c[-1] for c in self.cols])
        self.two = np.array([len(c) > 1 for c in self.cols])
        self.ng = ng
        self._gc = {}
        o = np.zeros(ng)
        F1, F2 = self.F[:, self.c1], self.F[:, self.c2]
        Mx = st.Mvv[:, self.pc[self.c1], self.pc[self.c2]]
        o = np.einsum("cg,cg,cg->g", F1, F2, Mx)
        self.off = np.where(self.two, o, 0.0)

    def gcol(self, j):
        if j not in self._gc:
            if len(self._gc) > 5000:
                self._gc.clear()
            W = self.st.Mvv[:, :, self.pc[j]] * self.F[:, j][:, None]          # C x NP
            self._gc[j] = np.einsum("cj,cj->j", self.F, W[:, self.pc])
        return self._gc[j]

    def colsof(self, groups):
        return [j for g in groups for j in self.cols[g]]

    def gains(self, groups):
        c = self.colsof(groups)
        if c:
            Gc = np.stack([self.gcol(j) for j in c])                            # |c| x D
            P = np.linalg.pinv(Gc[:, c], rcond=1e-12)
            Z = P @ Gc
            zb = P @ self.b[c]
            r = self.b - Gc.T @ zb
            cd = self.dg - np.einsum("sj,sj->j", Gc, Z)
            off = self.off - np.einsum("sj,sj->j", Gc[:, self.c1], Z[:, self.c2])
            rss0 = self.st.yy - self.b[c] @ zb
        else:
            r, cd, off, rss0 = self.b, self.dg, self.off, self.st.yy
        r1, r2, d1, d2 = r[self.c1], r[self.c2], cd[self.c1], cd[self.c2]
        lam = np.where(self.two, (d1 + d2) / 2 - np.sqrt(((d1 - d2) / 2) ** 2 + off ** 2), d1)
        ok = lam > self.TOL
        det = np.where(ok & self.two, d1 * d2 - off ** 2, 1.0)
        g1 = r1 ** 2 / np.where(ok, d1, 1.0)
        g2 = (d2 * r1 ** 2 - 2 * off * r1 * r2 + d1 * r2 ** 2) / det
        out = np.where(ok, rss0 - np.where(self.two, g2, g1), np.inf)
        out[list(groups)] = np.inf
        return out

    def rss(self, groups):
        c = self.colsof(groups)
        G = np.stack([self.gcol(j)[c] for j in c])
        beta = np.linalg.lstsq(G, self.b[c], rcond=1e-12)[0]
        return self.st.yy - self.b[c] @ beta

    def refine(self, sub):
        sub, best = list(sub), self.rss(list(sub))
        improved = True
        while improved:
            improved = False
            for pos in range(len(sub)):
                rest = sub[:pos] + sub[pos + 1:]
                g = self.gains(rest)
                l = int(np.argmin(g))
                if g[l] < best - 1e-12 * abs(best):
                    sub, best, improved = rest + [l], g[l], True
        return best, tuple(sorted(sub))

    def beam(self, kmax=5, width=600, ext=25, top=10, log=print):
        res = {}
        g1 = self.gains([])
        o = np.argsort(g1)
        res[1] = [(g1[i], (int(i),)) for i in o[:width]]
        log(f"   k = 1: best fit {res[1][0][0] / self.st.n / self.st.var:.4%}")
        for k in range(2, kmax + 1):
            cand = {}
            for _, sub in res[k - 1]:
                g = self.gains(list(sub))
                idx = np.argpartition(g, ext)[:ext]
                for l in idx:
                    if np.isfinite(g[l]):
                        cand[tuple(sorted(sub + (int(l),)))] = g[l]
            lst = sorted((v, kk) for kk, v in cand.items())[:width]
            ref = [self.refine(sub) for _, sub in lst[:top]]
            have = {kk for _, kk in lst}
            lst += [(r, sub) for r, sub in ref if sub not in have]
            lst.sort()
            res[k] = lst[:width]
            log(f"   k = {k}: best fit {lst[0][0] / self.st.n / self.st.var:.4%}")
        return res
