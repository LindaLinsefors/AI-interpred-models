"""Runner, 2026-12-30.  Does training widen a narrow spread of the thresholds?  (Alder's reason for the wide spread: a narrow one needs large read weights, which need exact weights.)
Train on, with the original recipe (Adam, batch 64, cross-entropy, fresh Unif(-1, 1) sequences; replica/README.md), from the networks of train_on_inits.npz.  One container per learning rate; within a run the rate falls by a factor of 150 as in the original
(200 epochs of 100,000 sequences instead of 1000).  Prediction, written before the run: at 0.005 (the original start) the narrow network loses accuracy at first and its spread grows to 0.2 or more; at 0.0005 and below it stays narrow (< 0.05) and gets better than 98.5%.
    modal run --detach train_on.py     -> volume runner-pareto: train_on_<lr>.npz    (summary: train_on_summary.py)"""
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent; REPL = HERE.parents[2] / "replica" / "hide" if len(HERE.parents) > 2 else HERE
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy").pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128").add_local_file(REPL / "batched.py", "/root/batched.py").add_local_file(HERE / "train_on_inits.npz", "/root/inits.npz")
app = modal.App("runner-train-on", image=image); vol = modal.Volume.from_name("runner-pareto")
LOG = [0, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 80, 100, 130, 160, 200]


@app.function(gpu="H100", timeout=3600, volumes={"/vol": vol})
def job(lr, seeds=4, epochs=200, B=64, tag=""):
    import time

    import batched
    import numpy as np
    import torch
    import torch.nn.functional as F
    d = np.load("/root/inits.npz"); names = [str(n) for n in d["names"]]; K = len(names) * seeds; dev = "cuda"; torch.manual_seed(int(lr * 1e7) + 7); rep = lambda v: torch.tensor(np.repeat(v, seeds, 0), dtype=torch.float32, device=dev)
    p = {"W_ih": rep(d["w"][:, :, None]), "W_hh": rep(d["W"]), "W_out": rep(d["U"])}; p0 = {k: v.clone() for k, v in p.items()}; p = {k: v.requires_grad_() for k, v in p.items()}
    lr_t = torch.tensor(lr, device=dev); opt = torch.optim.Adam(list(p.values()), lr=lr_t, weight_decay=1e-14, capturable=True); loss = torch.zeros(K, device=dev)
    def step():
        x = batched.sample(K, B, "unif", dev); y = batched.targets(x); l = F.cross_entropy(batched.forward(p, x).reshape(-1, 10), y.reshape(-1), reduction="none").view(K, B).mean(1); opt.zero_grad(set_to_none=False); l.sum().backward(); opt.step()
        with torch.no_grad():
            loss.add_(l.detach())
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    with torch.no_grad():
        [p[k].copy_(p0[k]) for k in p]; [v.zero_() for st in opt.state.values() for v in st.values()]; loss.zero_()
    g = torch.cuda.CUDAGraph(); opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(g):
        step()
    snap, acc, ls, t0, n = [], [], [], time.time(), 100_000 // B
    for e in range(epochs + 1):
        if e in LOG:
            snap.append({k: v.detach().cpu().numpy() for k, v in p.items()}); a, _ = batched.evaluate(p, "gauss", n=2 ** 18); u, _ = batched.evaluate(p, "unif", n=2 ** 18); acc.append((a.numpy(), u.numpy())); ls.append((loss / n).detach().cpu().numpy())
            print(f"lr {lr}  epoch {e}  {time.time() - t0:.0f} s  normal accuracy by start: " + ", ".join(f"{nm} {a[i * seeds:(i + 1) * seeds].mean():.3f}" for i, nm in enumerate(names)), flush=True)
        if e == epochs:
            break
        loss.zero_()
        for _ in range(n):
            g.replay()
        lr_t.mul_(150 ** (-1 / epochs))
    f = f"/vol/train_on_{tag}{lr}.npz"; np.savez(f, names=np.array(names), seeds=seeds, epochs=np.array(LOG), w=np.array([s["W_ih"][:, :, 0] for s in snap]), W=np.array([s["W_hh"] for s in snap]), U=np.array([s["W_out"] for s in snap]), acc=np.array(acc), loss=np.array(ls)); vol.commit(); return f


@app.local_entrypoint()
def main(smoke: bool = False):
    for r in job.starmap([(.005, 1, 1, 64, "smoke_")] if smoke else [(lr,) for lr in (.005, .0015, .0005, .00015, .00005)]):
        print("done", r, flush=True)
