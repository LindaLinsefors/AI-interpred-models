"""Runner, 2026-12-30 (angle 'Other networks'). All bias-free networks trained on the task in November, in one array.
Index 0 = M_16,10 (ours), index 1 = ARC's official zoo model for the same task (other recipe), 2.. = replica/hide/runs_modal (r1 and final).
load() -> dict w (n, 16), W (n, 16, 16), U (n, 10, 16), acc (accuracy on N(0,1), recomputed on 40,000 sequences), bs (batch size).
run(P, X) -> states (n, N, T, 16) for inputs X (N, T): the same sequences for every network.  Cached in nets.npz."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[2]


def build():
    import torch
    ws, Ws, Us, bs = [], [], [], []

    def add(w, W, U, b):
        ws.append(np.asarray(w, float).reshape(-1, 16)); Ws.append(np.asarray(W, float).reshape(-1, 16, 16)); Us.append(np.asarray(U, float).reshape(-1, 10, 16)); bs.extend([b] * len(ws[-1]))
    raw = CASE / "mechanistic-report" / "hide" / "notes" / "arc_raw" / "models"
    for f in ("one_layer_16_hidden_94_acc_2nd_argmax.pth", "2nd_argmax_16_10_1073741824_2.pth"):
        d = torch.load(raw / f, weights_only=False, map_location="cpu"); d = d if isinstance(d, dict) else d.state_dict(); d = d.get("state_dict", d)
        k = {("w" if "ih" in q else "W" if "hh" in q else "U"): v.detach().numpy() for q, v in d.items() if "bias" not in q}; add(k["w"], k["W"], k["U"], 0)
    for f in sorted((CASE / "replica" / "hide" / "runs_modal").glob("*/none_*.pt")):
        if "smoke" in str(f):
            continue
        d = torch.load(f, weights_only=False, map_location="cpu"); p = {k: v.numpy() for k, v in d["params"].items()}
        if not ws[2:]:
            print({k: v.shape for k, v in p.items()})
        kw = [k for k in p if p[k].size == d["K"] * 16][0]; kW = [k for k in p if p[k].size == d["K"] * 256][0]; kU = [k for k in p if p[k].size == d["K"] * 160][0]
        add(p[kw], p[kW], p[kU], d["batch_size"])
    P = dict(w=np.concatenate(ws), W=np.concatenate(Ws), U=np.concatenate(Us), bs=np.array(bs))
    X = np.random.default_rng(0).standard_normal((40_000, 10)); y = np.argsort(X, 1)[:, -2]
    P["acc"] = np.concatenate([(np.einsum("npd,nNd->nNp", P["U"][i:i + 40], last(P, X, slice(i, i + 40))).argmax(2) == y).mean(1) for i in range(0, len(P["w"]), 40)])
    np.savez(HERE / "nets.npz", **P); return P


def last(P, X, sel):
    w, W = P["w"][sel], P["W"][sel]; h = np.zeros((len(w), len(X), 16)); WT = W.transpose(0, 2, 1)
    for t in range(X.shape[1]):
        h = np.maximum(X[None, :, t, None] * w[:, None] + h @ WT, 0)
    return h


def load():
    f = HERE / "nets.npz"
    return dict(np.load(f)) if f.exists() else build()


def run(P, X, sel=slice(None)):
    w, W = P["w"][sel], P["W"][sel]; h = np.zeros((len(w), len(X), 16)); WT = W.transpose(0, 2, 1); H = np.empty((len(w), len(X), X.shape[1], 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[None, :, t, None] * w[:, None] + h @ WT, 0); H[:, :, t] = h
    return H


if __name__ == "__main__":
    P = build(); a = P["acc"]
    print({k: v.shape for k, v in P.items()}); print("ours", a[0], "ARC zoo", a[1], "| retrained:", len(a) - 2, "median", np.median(a[2:]), ">= .90:", (a[2:] >= .9).sum(), ">= .95:", (a[2:] >= .95).sum(), "best", a[2:].max())
