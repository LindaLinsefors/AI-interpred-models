"""Runner, 2026-12-30 (angles). Is there a better linear cut into four jobs than the modes?      python -B runner_best_cut.py <start: random|modes> <seed>

The 13 non-pulse numbers are cut into four groups of 2, 2, 7, 2 by any invertible matrix G (group g = G[:, g] G^-1[g, :]).  G is trained (Adam) so that taking group g of a state from history B
instead of A changes exactly the behaviour of its job (pairs and jobs as in runner_jobs.py; calm states, M = 1):
    values: x_max (threshold of neuron 4) when M changes;   pointer: 'then' when the two are exchanged;   list: 'now' when they are exchanged or the runner-up moves;
    newest: the newest input's remembered value;   every other behaviour must stay as in A.   (Maximum's place 'then' and the runner-up's value are not trained: two groups share them.)
Then on fresh pairs: the job table of the learned cut and of the modes, and how close each learned group is to the mode group of the same job: overlap = mean squared cosine between the two
subspaces, for patterns (columns) and readers (rows), states whitened;  1 = same, dimension/13 = random.
Guess: learned cut 0.95 on every job (modes 0.90 at worst); from random starts the overlap with the modes is above 0.8 for pointer, values and newest.
Output: runner_best_cut_<start><seed>.txt"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

t00 = time.time(); start, seed = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(seed); T, o = 9, [n for n in range(16) if n not in (4, 5, 9)]; DIM = [2, 2, 7, 2]; NAMES = ["values", "pointer", "list", "newest"]; at = np.r_[0, np.cumsum(DIM)]
lam, V = np.linalg.eig(W[np.ix_(o, o)]); V = V[:, np.argsort(-abs(lam))]; lam = lam[np.argsort(-abs(lam))]; col = lambda r: [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; order = col((1.0099, .9735)) + col((.9509,)) + col((.9370, .9283, .8373, .7350)) + col((.2310, .0010))
Vr = V[:, order]; Vr = np.stack([Vr[:, i].imag if i and abs(Vr[:, i] - Vr[:, i - 1].conj()).max() < 1e-9 and abs(Vr[:, i].imag).max() > 1e-9 else Vr[:, i].real for i in range(13)], 1)      # real basis of the same groups


def data(seed, n):
    rng = np.random.default_rng(seed); X = sample(60_000, seed=seed)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S, Th = X[R, s], np.maximum(X[R, od[:, 2]], 0)
    z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)

    def run(X):
        h = np.zeros((N, 16))
        for t in range(T):
            h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        return h

    def sw(a, b):
        Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y
    d = np.where(R % 2, .15, -.15); Y1 = X.copy(); Y1[R, s] += d; Y2 = X.copy(); Y2[R, m] = 1.25; X6, Y6 = X.copy(), X.copy(); X6[:, 8] = rng.random(N) * .9 * S; Y6[:, 8] = rng.random(N) * .9 * S; hA = run(X); out = []
    for A, Y, ok, nowB, thenB in ((hA, Y1, (S + d < .97) & (S + d > Th + .03), s, m), (hA, Y2, True, s, m), (hA, sw(m, s), True, m, s), (hA, sw(s, low), True, low, m), (hA, sw(m, low), True, s, low), (run(X6), Y6, True, s, m)):
        B = run(Y); k = np.flatnonzero(base & ok & (A[:, [4, 5, 9]].sum(1) + B[:, [4, 5, 9]].sum(1) < 1e-9))[:n]; out.append([torch.tensor(v[k], dtype=torch.float32) for v in (A[:, o], B[:, o])] + [torch.tensor(v[k]) for v in (s + 1, m, nowB + 1, thenB)])
    return out


Ut, Wt, wt = torch.tensor(U, dtype=torch.float32), torch.tensor(W[:, o], dtype=torch.float32), torch.tensor(w, dtype=torch.float32)
now = lambda h: h @ Ut[:, o].T
then = lambda h: torch.relu(h @ Wt.T + 1.5 * wt) @ Ut.T
xmax = lambda h: -(h @ Wt[4]) / wt[4]
new = lambda h: (lambda s: (s[..., 8] - s[..., 9]) / 61.8)(torch.relu(h @ Wt.T) @ Ut.T)
tr, te = data(3000 + seed, 6000), data(3100 + seed, 6000); H = torch.cat([d[0] for d in tr]); C = (H.T @ H / len(H)).double(); ev, E = torch.linalg.eigh(C); root = (E * ev.clamp(min=1e-9).sqrt()) @ E.T; iroot = (E / ev.clamp(min=1e-9).sqrt()) @ E.T
G0 = torch.linalg.qr(torch.randn(13, 13, dtype=torch.float64))[0] if start == "random" else iroot @ torch.tensor(Vr) / (iroot @ torch.tensor(Vr)).norm(dim=0); G = G0.clone().requires_grad_(True); opt = torch.optim.Adam([G], lr=.02 if start == "random" else .003); rng = np.random.default_rng(seed); ce = torch.nn.functional.cross_entropy
JOB = {(1, "xmax"): 0, (2, "then"): 1, (2, "now"): 2, (3, "now"): 2, (5, "new"): 3}; SKIP = {(4, "then")}


def proj(G):
    F, Fi = root @ G, torch.linalg.inv(G) @ iroot; return [(F[:, at[g]:at[g + 1]] @ Fi[at[g]:at[g + 1]]).float() for g in range(4)]


steps = 1500 if start == "random" else 0; big = [torch.cat([d[i] for d in tr]) for i in range(6)] + [torch.cat([torch.full((len(d[0]),), c) for c, d in enumerate(tr)])]
JB = {q: torch.tensor([JOB.get((c, q), -1) for c in range(6)]) for q in ("now", "then", "xmax", "new")}
for it in range(steps):
    Q = torch.stack(proj(G)); i = rng.integers(0, len(big[0]), 768); A, B, nA, tA, nB, tB, c = [v[i] for v in big]; h = A[None] + torch.einsum("gij,nj->gni", Q, B - A)
    on = lambda q: torch.stack([JB[q][c] == g for g in range(4)])                                          # job of group g?
    tn, tt = torch.where(on("now"), nB[None], nA[None]), torch.where(on("then"), tB[None], tA[None]); keep = (c != 4).float()[None].expand(4, -1)
    loss = ce(now(h).flatten(0, 1) * .2, tn.flatten()) + (ce(then(h).flatten(0, 1) * .2, tt.flatten(), reduction="none") * keep.flatten()).mean()
    for q, f, z in (("xmax", xmax, 1), ("new", new, 5)):
        loss = loss + 5 * (((f(h) - torch.where(on(q), f(B)[None], f(A)[None])) ** 2) * (c == z)[None]).mean() * 6
    opt.zero_grad(); loss.backward(); opt.step()
    if it == int(steps * .6):
        opt.param_groups[0]["lr"] = .005


def table(Q):
    rows = []
    for nm, c, q in (("maximum's value (x_max)", 1, "xmax"), ("exchanged: now", 2, "now"), ("exchanged: then", 2, "then"), ("runner-up's place: now", 3, "now"), ("runner-up's place: then", 3, "then"), ("maximum's place: now", 4, "now"), ("maximum's place: then", 4, "then"), ("newest input's value", 5, "new")):
        A, B, nA, tA, nB, tB = te[c]; r = []
        for S in ([0], [1], [2], [3], [1, 2]):
            h = A + sum((B - A) @ Q[g].T for g in S)
            if q in ("now", "then"):
                r.append(((now(h) if q == "now" else then(h)).argmax(1) == (nB if q == "now" else tB)).float().mean().item())
            else:
                f = xmax if q == "xmax" else new; a, b, v = f(A), f(B), f(h); r.append((((v - a) * (b - a)).sum() / ((b - a) ** 2).sum()).item())
        rows.append((nm, r))
    return rows


with torch.no_grad():
    Gm = iroot @ torch.tensor(Vr); Gm = Gm / Gm.norm(dim=0); Q, Qm = proj(G), proj(Gm); a, b = table(Q), table(Qm); out = [f"start {start}, seed {seed}; share that follows B; columns: only values | pointer | list | newest | pointer + list", f"{'':26s} learned cut                              modes"]
    out += [f"{x[0]:26s} " + " ".join(f"{v:5.2f}" for v in x[1]) + "      |   " + " ".join(f"{v:5.2f}" for v in y[1]) for x, y in zip(a, b)]; orth = lambda M: torch.linalg.qr(M)[0]; Gi, Gmi = torch.linalg.inv(G).T, torch.linalg.inv(Gm).T; out.append("overlap of the learned groups with the mode groups (patterns / readers; random = " + ", ".join(f"{d / 13:.2f}" for d in DIM) + ")")
    for g in range(4):
        i = slice(at[g], at[g + 1]); out.append(f"    {NAMES[g]:8s} " + " / ".join(f"{((orth(p[:, i]).T @ orth(q[:, i])) ** 2).sum().item() / DIM[g]:.2f}" for p, q in ((G, Gm), (Gi, Gmi))))
txt = "\n".join(out); print(txt, f"\n(final loss {loss.item():.3f}, {time.time() - t00:.0f} s)" if steps else ""); (HERE / f"runner_best_cut_{start}{seed}.txt").write_text(txt + "\n", encoding="utf-8")
