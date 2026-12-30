"""Runner, 2026-12-30 (angles). Step 19: do other good networks have the same four jobs, and is the store 'list + pointer' or 'runner-up's place + maximum's place'?
cutlib.fit(P, net, pointer dimensions, demand, seed) -> dict;  run on Modal by o19_modal.py (about 1 min per fit on 2 cores)

As ../runner_best_cut.py, for any network: the best linear cut of the calm state into values (2) | pointer (d) | list (rest) | newest (2), from a random start.
Jobs: values: x_max = the threshold of the neuron that detects a new maximum, when M changes;  pointer: 'then' after an exchange;  list: 'now' after an exchange or when the runner-up moves;
newest: remembered value of the newest input.  Everything else must stay.
demand 1 also asks the pointer ALONE to carry the maximum's place ('then' when the maximum moves).  Hypothesis 'list + pointer' (ours): impossible, the list's mark is needed too.
Printed: share that follows B on fresh pairs.   Guess: the four jobs reach 0.9 in all of the best networks with d = 3;  demand 1 stays under 0.7 in ours for every d."""
import time

import numpy as np
import torch

T, dev = 9, "cpu"


def fit(P, j, dp, demand, seed=7, with_later=False):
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
    tr = data(100 + seed, 5000); te = data(200 + seed, 5000); o, d, err = share; K = len(o); DIM = [2, dp, K - 4 - dp, 2]; at = np.r_[0, np.cumsum(DIM)]; t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev); Ut, Uo, Wo, wt = t(U), t(U[:, o]), t(W[:, o]), t(w); Woo, o_t = t(W[np.ix_(o, o)]), torch.tensor(o)
    now = lambda h: (h @ Uo.T)[..., 1:]; then = lambda h: torch.relu(h @ Wo.T + 1.5 * wt) @ Ut.T; xmax = lambda h: -(h @ Wo[d]) / wt[d]; new = lambda h: (lambda s: (s[..., 8] - s[..., 9]) / 61.8)(torch.relu(h @ Wo.T) @ Ut.T)
    big = [torch.cat([q[i] for q in tr]) for i in range(6)] + [torch.cat([torch.full((len(q[0]),), c, device=dev) for c, q in enumerate(tr)])]; H = big[0]; C = (H.T @ H / len(H)).double(); ev, E = torch.linalg.eigh(C); ev = ev.clamp(min=ev.max() * 1e-7); root, iroot = ((E * ev ** .5) @ E.T).float(), ((E * ev ** -.5) @ E.T).float()
    JOB = {("xmax", 0): 0, ("then", 1): 1, ("now", 1): 2, ("now", 2): 2, ("new", 4): 3}
    if demand == 1:
        JOB["then", 3] = 1
    if demand == 2:                                                      # control: jobs swapped, the small group must carry "now", the large one "then"
        JOB = {("xmax", 0): 0, ("then", 1): 2, ("now", 1): 1, ("now", 2): 1, ("new", 4): 3}
    JB = {q: torch.tensor([JOB.get((q, c), -1) for c in range(5)], device=dev) for q in ("now", "then", "xmax", "new")}; G = torch.linalg.qr(torch.randn(K, K))[0].to(dev).requires_grad_(True); opt = torch.optim.Adam([G], lr=.02); ce = torch.nn.functional.cross_entropy
    proj = lambda: torch.stack([(root @ G)[:, at[g]:at[g + 1]] @ (torch.linalg.inv(G) @ iroot)[at[g]:at[g + 1]] for g in range(4)])
    for it in range(1300):
        Q = proj(); i = torch.randint(0, len(H), (768,), device=dev); A, B, nA, tA, nB, tB, c = [v[i] for v in big]; h = A[None] + torch.einsum("gij,nj->gni", Q, B - A); on = lambda q: torch.stack([JB[q][c] == g for g in range(4)])
        keep = ((c != 3) | (demand == 1)).float()[None].expand(4, -1); loss = ce(now(h).flatten(0, 1) * .2, torch.where(on("now"), nB[None], nA[None]).flatten() - 1) + (ce(then(h).flatten(0, 1) * .2, torch.where(on("then"), tB[None], tA[None]).flatten(), reduction="none") * keep.flatten()).mean()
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
        sw = demand == 2; full = [hit(1, range(4), "now"), hit(1, range(4), "then"), hit(2, range(4), "now"), hit(3, range(4), "then")]
        # ---- later (o21): the swap is made after 9 inputs, then k = 1, 2 low inputs are read; do the behaviours still follow, and is what was swapped in still in the same part?
        later = {}
        if with_later:
            rng = np.random.default_rng(j); low = lambda n: torch.tensor(rng.uniform(-1, .05, n), dtype=torch.float32, device=dev)
            for nm, c, S, job, tgt in (("ex_then: pointer", 1, [1], "then", 5), ("ex_then: list", 1, [2], "then", 5), ("ex_now: list", 1, [2], "now", 4), ("ex_now: pointer", 1, [1], "now", 4), ("ru_now: list", 2, [2], "now", 4), ("ru_now: pointer", 2, [1], "now", 4)):
                A, B = te[c][0], te[c][1]; h = [A, B, mix(c, S)]; row = []
                for k in range(3):
                    g = S[0]; d1, d2 = (h[2] - h[1]) @ Q[g].T, (h[0] - h[1]) @ Q[g].T; kept = 1 - (d1 ** 2).sum().item() / (d2 ** 2).sum().item(); s1 = (h[2] @ Uo.T if job == "now" else torch.relu(h[2] @ Wo.T + 1.5 * wt) @ Ut.T); shift = k if job == "now" else k; p = te[c][tgt] - shift; okp = p >= (1 if job == "now" else 0)
                    if job == "now":
                        s1 = s1[:, 1:]; p = p - 1
                    v = (s1.argmax(1) == p)[okp].float().mean().item(); row.append([round(v, 3), round(kept, 3)]); x = low(len(A))[:, None]; h = [torch.relu(z @ Woo.T + x * wt[o_t]) for z in h]
                later[nm] = row
        # ---- turn (o22): the pointer's own map per low input.  c = coordinates of the swapped-in difference on the pointer; least squares c(k+1) = R c(k);  eigenvalues of R, share of variance left
        turn = {}
        if with_later:
            Lp = (torch.linalg.inv(G) @ iroot)[at[1]:at[2]]; A, B = te[1][0], te[1][1]; h = [A, mix(1, [1])]; c0 = (h[1] - h[0]) @ Lp.T; cs = [c0]
            for k in range(2):
                x = low(len(A))[:, None]; h = [torch.relu(z @ Woo.T + x * wt[o_t]) for z in h]; cs.append((h[1] - h[0]) @ Lp.T)
            t1, t2 = torch.cat(cs[:2]).double(), torch.cat(cs[1:]).double(); Rm = torch.linalg.lstsq(t1, t2).solution.T; er = t2 - t1 @ Rm.T; ew = torch.linalg.eigvals(Rm); turn = dict(mod=ew.abs().tolist(), ang=torch.rad2deg(torch.angle(ew)).tolist(), left=((er ** 2).sum() / (t2 ** 2).sum()).item())
        return dict(net=int(j), acc=float(P["acc"][j]), n=K, dp=dp, demand=demand, seed=seed, xmax=a(0), xmax_o=oth(a, 0), ex_now=b(1 if sw else 2), ex_now_o=oth(b, 1 if sw else 2), ex_then=c1(2 if sw else 1), ex_then_o=oth(c1, 2 if sw else 1), ru_now=hit(2, [1 if sw else 2], "now"), ru_now_p=hit(2, [1], "now"), max_then_p=hit(3, [1], "then"), max_then_l=hit(3, [2], "then"), max_then_both=hit(3, [1, 2], "then"),
                    new=e(3), new_o=oth(e, 3), full=full, loss=loss.item(), later=later, turn=turn, detector=d, det_err=float(err), secs=time.time() - t0)
