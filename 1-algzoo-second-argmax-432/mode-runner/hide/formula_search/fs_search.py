"""Best-subset search over groups of columns from Gram matrices (pure numpy; used on Modal by fs_modal.py).

RSS(S) = y'y - b_S' G_SS^-1 b_S on the fit set.  A group is one term (1 or 2 columns; 2 = cos and sin of one argument,
i.e. a cosine with free amplitude and phase).  A term is admissible only if the part of its standardized columns
not explained by the terms already chosen is at least TOL = 1e-6 (this bounds the condition number; without it the
RSS of nearly collinear subsets is lost to rounding).  Exact best subsets for 1..EXACT terms; beyond that a beam search
(keep the BEAM best subsets of each size, extend each by every group) followed by swap refinement (replace one
term at a time while that lowers the fit RSS).
"""
import heapq
import os
from multiprocessing import Pool

import numpy as np

S_ = {}                                                         # the searcher in each worker process (fork)
TOL = 1e-6                                                      # smallest admissible new part of a term (standardized)


class Searcher:
    def __init__(self, G, b, yy, gid):
        s = np.sqrt(np.diag(G)).copy()
        s[s == 0] = 1.0
        self.s, self.G, self.b, self.yy = s, G / np.outer(s, s), b / s, yy
        self.gid = gid
        ng = gid.max() + 1
        self.cols = [np.flatnonzero(gid == g) for g in range(ng)]
        self.c1 = np.array([c[0] for c in self.cols])
        self.c2 = np.array([c[1] if len(c) > 1 else c[0] for c in self.cols])
        self.two = np.array([len(c) > 1 for c in self.cols])
        self.dg = np.diag(self.G).copy()
        self.ng = ng

    def colsof(self, groups):
        return np.concatenate([self.cols[g] for g in groups]) if len(groups) else np.array([], int)

    def rss(self, groups):
        c = self.colsof(groups)
        beta = np.linalg.lstsq(self.G[np.ix_(c, c)], self.b[c], rcond=1e-12)[0]
        return self.yy - self.b[c] @ beta

    def beta(self, groups):
        """Coefficients in the original units of the columns."""
        c = self.colsof(groups)
        return np.linalg.lstsq(self.G[np.ix_(c, c)], self.b[c], rcond=1e-12)[0] / self.s[c]

    def gains(self, groups):
        """RSS after adding each group to `groups` (inf for groups already in)."""
        c = self.colsof(groups)
        if len(c):
            Gs = self.G[np.ix_(c, c)]
            P = np.linalg.pinv(Gs, rcond=1e-12)
            Z = P @ self.G[c, :]
            zb = P @ self.b[c]
            r = self.b - self.G[:, c] @ zb
            Gc = self.G[c, :]
            cd = self.dg - np.einsum("sj,sj->j", Gc, Z)
            off = self.G[self.c1, self.c2] - np.einsum("sj,sj->j", Gc[:, self.c1], Z[:, self.c2])
            rss0 = self.yy - self.b[c] @ zb
        else:
            r, cd, off, rss0 = self.b, self.dg, self.G[self.c1, self.c2], self.yy
        r1, r2, d1, d2 = r[self.c1], r[self.c2], cd[self.c1], cd[self.c2]
        # conditioning: a group is admissible only if the part of its (standardized) columns not explained by the
        # groups already in is at least TOL (smallest eigenvalue of its Schur block); otherwise inf
        lam_min = np.where(self.two, (d1 + d2) / 2 - np.sqrt(((d1 - d2) / 2) ** 2 + off ** 2), d1)
        ok = lam_min > TOL
        det = np.where(ok, d1 * d2 - off ** 2, 1.0)
        g1 = r1 ** 2 / np.where(ok, d1, 1.0)
        g2 = (d2 * r1 ** 2 - 2 * off * r1 * r2 + d1 * r2 ** 2) / det
        out = np.where(ok, rss0 - np.where(self.two, g2, g1), np.inf)
        out[list(groups)] = np.inf
        return out


def _init(searcher):
    S_["s"] = searcher


def _pairs_block(args):
    """Exact triples for pairs (i, j) with i in block, j > i: keep the `keep` best l > j per pair."""
    block, keep = args
    s = S_["s"]
    out = []
    for i in block:
        for j in range(i + 1, s.ng):
            g = s.gains([i, j])
            g[: j + 1] = np.inf
            if keep >= s.ng - j - 1:
                idx = np.flatnonzero(np.isfinite(g))
            else:
                idx = np.argpartition(g, keep)[:keep]
            out += [(g[l], (i, j, int(l))) for l in idx if np.isfinite(g[l])]
        out = heapq.nsmallest(20_000, out)
    return out


def _extend(args):
    subsets, keep = args
    s = S_["s"]
    out = []
    for sub in subsets:
        g = s.gains(list(sub))
        idx = np.argpartition(g, keep)[:keep]
        out += [(g[l], tuple(sorted(sub + (int(l),)))) for l in idx if np.isfinite(g[l])]
    return out


def _refine(sub):
    """Swap refinement: replace one group at a time while the fit RSS falls."""
    s = S_["s"]
    sub, best = list(sub), s.rss(list(sub))
    improved = True
    while improved:
        improved = False
        for pos in range(len(sub)):
            rest = sub[:pos] + sub[pos + 1:]
            g = s.gains(rest)
            l = int(np.argmin(g))
            if g[l] < best - 1e-12 * abs(best):
                sub, best, improved = rest + [l], g[l], True
    return best, tuple(sorted(sub))


def search(G, b, yy, gid, exact=3, beam=5000, kmax=25, top=10, stop_rel=1e-5, var_n=None, procs=None, log=print):
    """Return {k: [(fit rss, subset), ...] best `top` by fit RSS} for k = 1..kmax (or until the gain stops)."""
    s = Searcher(G, b, yy, gid)
    procs = procs or os.cpu_count()
    res = {}
    with Pool(procs, initializer=_init, initargs=(s,)) as pool:
        g1 = s.gains([])
        order = np.argsort(g1)
        res[1] = [(g1[i], (int(i),)) for i in order[:beam]]
        log(f"k = 1: best rss {g1[order[0]]:.6g}; {s.ng} groups")
        cand = []
        for i in range(s.ng):
            g = s.gains([i])
            g[: i + 1] = np.inf
            idx = np.argsort(g)[:200]
            cand += [(g[l], (i, int(l))) for l in idx if np.isfinite(g[l])]
        res[2] = heapq.nsmallest(beam, cand)
        log(f"k = 2: best rss {res[2][0][0]:.6g} (exact)")
        k = 2
        if exact >= 3:
            blocks = [list(range(i, s.ng, procs * 4)) for i in range(procs * 4)]
            parts = pool.map(_pairs_block, [(bl, 30) for bl in blocks])
            res[3] = heapq.nsmallest(beam, [x for p in parts for x in p])
            log(f"k = 3: best rss {res[3][0][0]:.6g} (exact)")
            k = 3
        while k < kmax:
            subs = [sub for _, sub in res[k]]
            chunks = [subs[i::procs * 4] for i in range(procs * 4)]
            parts = pool.map(_extend, [(c, 40) for c in chunks if c])
            seen, nxt = set(), []
            for r, sub in sorted(x for p in parts for x in p):
                if sub not in seen:
                    seen.add(sub)
                    nxt.append((r, sub))
                if len(nxt) >= beam:
                    break
            refined = pool.map(_refine, [sub for _, sub in nxt[:top]])
            for r, sub in refined:
                if sub not in seen:
                    seen.add(sub)
                    nxt.append((r, sub))
            nxt.sort()
            k += 1
            res[k] = nxt[:beam]
            gain = res[k - 1][0][0] - res[k][0][0]
            log(f"k = {k}: best rss {res[k][0][0]:.6g}; gain {gain / var_n:.2e} of the case's variance" if var_n else f"k = {k}: {res[k][0][0]:.6g}")
            if var_n and gain / var_n < stop_rel and k > exact + 2:
                prev = res[k - 2][0][0] - res[k - 1][0][0]
                if prev / var_n < stop_rel:
                    break
        # swap refinement of the exact sizes' winners too (no-op if exact)
    return s, {kk: v[:top] for kk, v in res.items()}
