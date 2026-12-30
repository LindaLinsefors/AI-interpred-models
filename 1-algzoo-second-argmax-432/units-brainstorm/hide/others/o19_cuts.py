"""Runner, 2026-12-30 (angles). Step 19: do other good networks have the same four jobs, and is the store 'list + pointer' or 'runner-up's place + maximum's place'?
python -B o19_cuts.py <pointer dimensions> <demand 0|1> <net> [<net> ...]        (GPU, about 8 s per network)

As ../runner_best_cut.py, for any network: the best linear cut of the calm state into values (2) | pointer (d) | list (rest) | newest (2), from a random start.
Jobs: values: x_max = the threshold of the neuron that detects a new maximum, when M changes;  pointer: 'then' after an exchange;  list: 'now' after an exchange or when the runner-up moves;
newest: remembered value of the newest input.  Everything else must stay.
demand 1 also asks the pointer ALONE to carry the maximum's place ('then' when the maximum moves).  Hypothesis 'list + pointer' (ours): impossible, the list's mark is needed too.
Printed: share that follows B on fresh pairs.   Guess: the four jobs reach 0.9 in all of the best networks with d = 3;  demand 1 stays under 0.7 in ours for every d."""
import sys
import time

import numpy as np
import torch

from nets import load

P = load(); dp, demand, T, dev = int(sys.argv[1]), int(sys.argv[2]), 9, "cuda" if torch.cuda.is_available() else "cpu"; NT = np.array([1])
print(f"pointer {dp} numbers, demand {demand}\n net   acc   n on | x_max: values (others) | exchanged now: list (others) | then: pointer (others) | runner-up now: list | maximum then: pointer, both | newest | loss, s")


def fit(j, seed=7):
    t0 = time.time(); w, W, U = P["w"][j], P["W"][j], P["U"][j]; torch.manual_seed(seed); share = None

    def data(sd, n):
        nonlocal share
        rng = np.random.default_rng(sd); X = rng.standard_normal((50_000, T)); X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]
        z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)

        def run(X):
            h = np.zeros((N, 16))
            for t in range(T):
                h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
            return h

        def sw(a, b):
            Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y
        Y2 = X.copy(); Y2[R, m] = 1.25; X6, Y6 = X.copy(), X.copy(); X6[:, 8] = rng.random(N) * .9 * S; Y6[:, 8] = rng.random(N) * .9 * S; hA = run(X)
        if share is None:
            on = (hA[base] > 1e-6).mean(0); th = -(hA[base] @ W.T) / np.where(w == 0, 1, w); rd = w ** 2 / (w ** 2 + (hA @ W.T).var(0)) > .05; e = np.where(rd & (w > 0), np.sqrt(((th - 1) ** 2).mean(0)), 9); share = (np.flatnonzero(on > .15), int(e.argmin()), e.min())
        o = share[0]; off = np.setdiff1d(np.arange(16), o); out = []
        for A, Y, nB, tB in ((hA, Y2, s, m), (hA, sw(m, s), m, s), (hA, sw(s, low), low, m), (hA, sw(m, low), s, low), (run(X6), Y6, s, m)):
            B = run(Y); k = np.flatnonzero(base & (A[:, off].sum(1) + B[:, off].sum(1) < 1e-6))[:n]; out.append([torch.tensor(v[k], dtype=torch.float32, device=dev) for v in (A[:, o], B[:, o])] + [torch.tensor(v[k], device=dev) for v in (s + 1, m, nB + 1, tB)])
        return out
    tr = data(100 + seed, 5000); te = data(200 + seed, 5000); o, d, err = share; K = len(o); DIM = [2, dp, K - 4 - dp, 2]; at = np.r_[0, np.cumsum(DIM)]; t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev); Ut, Uo, Wo, wt = t(U), t(U[:, o]), t(W[:, o]), t(w)
    now = lambda h: (h @ Uo.T)[..., 1:]; then = lambda h: torch.relu(h @ Wo.T + 1.5 * wt) @ Ut.T; xmax = lambda h: -(h @ Wo[d]) / wt[d]; new = lambda h: (lambda s: (s[..., 8] - s[..., 9]) / 61.8)(torch.relu(h @ Wo.T) @ Ut.T)
    big = [torch.cat([q[i] for q in tr]) for i in range(6)] + [torch.cat([torch.full((len(q[0]),), c, device=dev) for c, q in enumerate(tr)])]; H = big[0]; C = (H.T @ H / len(H)).double(); ev, E = torch.linalg.eigh(C); ev = ev.clamp(min=ev.max() * 1e-7); root, iroot = ((E * ev ** .5) @ E.T).float(), ((E * ev ** -.5) @ E.T).float()
    JOB = {("xmax", 0): 0, ("then", 1): 1, ("now", 1): 2, ("now", 2): 2, ("new", 4): 3}
    if demand:
        JOB["then", 3] = 1
    JB = {q: torch.tensor([JOB.get((q, c), -1) for c in range(5)], device=dev) for q in ("now", "then", "xmax", "new")}; G = torch.linalg.qr(torch.randn(K, K))[0].to(dev).requires_grad_(True); opt = torch.optim.Adam([G], lr=.02); ce = torch.nn.functional.cross_entropy
    proj = lambda: torch.stack([(root @ G)[:, at[g]:at[g + 1]] @ (torch.linalg.inv(G) @ iroot)[at[g]:at[g + 1]] for g in range(4)])
    for it in range(1300):
        Q = proj(); i = torch.randint(0, len(H), (768,), device=dev); A, B, nA, tA, nB, tB, c = [v[i] for v in big]; h = A[None] + torch.einsum("gij,nj->gni", Q, B - A); on = lambda q: torch.stack([JB[q][c] == g for g in range(4)])
        keep = ((c != 3) | bool(demand)).float()[None].expand(4, -1); loss = ce(now(h).flatten(0, 1) * .2, torch.where(on("now"), nB[None], nA[None]).flatten() - 1) + (ce(then(h).flatten(0, 1) * .2, torch.where(on("then"), tB[None], tA[None]).flatten(), reduction="none") * keep.flatten()).mean()
        for q, f, z in (("xmax", xmax, 0), ("new", new, 4)):
            loss = loss + 30 * (((f(h) - torch.where(on(q), f(B)[None], f(A)[None])) ** 2).clamp(max=4) * (c == z)[None]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it == 900:
            opt.param_groups[0]["lr"] = .005
    with torch.no_grad():
        Q = proj(); mix = lambda c, S: te[c][0] + sum((te[c][1] - te[c][0]) @ Q[g].T for g in S); hit = lambda c, S, q: ((now(mix(c, S)).argmax(1) + 1 == te[c][4]) if q == "now" else (then(mix(c, S)).argmax(1) == te[c][5])).float().mean().item()

        def reg(c, S, f):
            a, b, v = f(te[c][0]), f(te[c][1]), f(mix(c, S)); return (((v - a) * (b - a)).sum() / ((b - a) ** 2).sum()).item()
        oth = lambda f, g: max((abs(f(i)) for i in range(4) if i != g)); a = lambda g: reg(0, [g], xmax); b = lambda g: hit(1, [g], "now"); c1 = lambda g: hit(1, [g], "then"); e = lambda g: reg(4, [g], new)
        print(f"{j:4d}  {P['acc'][j]:.3f}  {K:3d}  |  {a(0):5.2f} ({oth(a, 0):.2f})          |  {b(2):.2f} ({oth(b, 2):.2f})                 |  {c1(1):.2f} ({oth(c1, 1):.2f})           |  {hit(2, [2], 'now'):.2f}                |  {hit(3, [1], 'then'):.2f}, {hit(3, [1, 2], 'then'):.2f}                  |  {e(3):.2f} ({oth(e, 3):.2f}) | {loss.item():.2f}, {time.time() - t0:.0f}  detector {d} ({err:.2f} M)", flush=True)


for j in sys.argv[3:]:
    fit(int(j))
