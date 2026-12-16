"""Modal app for the main-case deep dive (fs_main.py variants; candidate sets in spec_main.json).

  gram(variant, seed):  20,000,000 natural states of the seed (1 = fit, 2 and 5 = test), the variant's states and
                        candidate columns, their Gram matrix; saved on volume runner-pareto as gramM_<variant>_s<seed>.npz
  search_variant(v):    exact best subsets for 1..3 terms, beam beyond (fs_search.search), scored on both test Grams.
Run:  modal run --detach fs_modal_main.py::grams      (27 containers)
      modal run --detach fs_modal_main.py::searches   (9 containers; writes resultsM_<variant>.json here)
"""
import json
import sys
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
N_STATES, CHUNK, SUB = 20_000_000, 1_000_000, 20_000
SEEDS = (1, 2, 5)
VARIANTS = "main,nru,ovt,main_sv,nru_sv,ovt_sv,main_ind,main_sv_ind,main_sva"

base = modal.Image.debian_slim(python_version="3.11").pip_install("numpy==2.3.5", "scipy==1.16.3")
local = lambda im: (im.add_local_file(HERE / "fs_common.py", "/root/fs_common.py")
                    .add_local_file(HERE / "fs_main.py", "/root/fs_main.py")
                    .add_local_file(HERE / "fs_search.py", "/root/fs_search.py")
                    .add_local_file(HERE / "spec_main.json", "/root/spec_main.json"))
image = local(base)
image_search = local(base.env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}))
app = modal.App("runner-main", image=image)
vol = modal.Volume.from_name("runner-pareto", create_if_missing=True)


@app.function(cpu=16, memory=65536, timeout=3600, volumes={"/vol": vol})
def gram(variant, seed, W, w, ORD, L, n_states=N_STATES):
    sys.path.insert(0, "/root")
    import fs_main as F
    from fs_common import design, natural, y_final
    spec = json.loads(Path("/root/spec_main.json").read_text())[variant]
    G = b = None
    yy = sy = n = 0.0
    for ss in np.random.SeedSequence(seed).spawn(max(n_states // CHUNK, 1)):
        X, t = natural(np.random.default_rng(ss), min(CHUNK, n_states))
        y = y_final(X, W, w, ORD, L)
        q = F.quantities(X, t)
        m = F.mask(q, variant)
        qc, yc = {k: v[m] for k, v in q.items()}, y[m]
        for i in range(0, len(yc), SUB):
            A, gid = design({k: v[i:i + SUB] for k, v in qc.items()}, spec)
            ys = yc[i:i + SUB]
            G = A.T @ A if G is None else G + A.T @ A
            b = A.T @ ys if b is None else b + A.T @ ys
            yy, sy, n = yy + ys @ ys, sy + ys.sum(), n + len(ys)
    np.savez(f"/vol/gramM_{variant}_s{seed}.npz", G=G, b=b, yy=yy, sy=sy, n=n, gid=gid)
    vol.commit()
    return variant, seed, n


@app.function(image=image_search, cpu=16, memory=65536, timeout=7200, volumes={"/vol": vol})
def search_variant(variant, beam=2000, kmax=12, top=10, out_tag=""):
    sys.path.insert(0, "/root")
    from fs_search import search
    vol.reload()
    d = {s: dict(np.load(f"/vol/gramM_{variant}_s{s}.npz")) for s in SEEDS}
    f = d[1]
    var_n = f["yy"] - f["sy"] ** 2 / f["n"]
    logs = []
    s, res = search(f["G"], f["b"], f["yy"], f["gid"], exact=3, beam=beam, kmax=kmax, top=top, var_n=var_n,
                    log=lambda m: logs.append(m), procs=16)

    def test(groups, seed):
        t = d[seed]
        c = s.colsof(list(groups))
        beta = s.beta(list(groups))
        mse = (t["yy"] - 2 * beta @ t["b"][c] + beta @ t["G"][np.ix_(c, c)] @ beta) / t["n"]
        return mse / (t["yy"] / t["n"] - (t["sy"] / t["n"]) ** 2)

    out = {"variant": variant + out_tag, "log": logs, "n_fit": float(f["n"]), "k": {}}
    for k, lst in res.items():
        out["k"][int(k)] = [dict(groups=[int(g) for g in sub], fit=float(r / var_n), test2=float(test(sub, 2)),
                                 test5=float(test(sub, 5)), beta=[float(x) for x in s.beta(list(sub))]) for r, sub in lst]
    Path(f"/vol/resultsM_{variant}{out_tag}.json").write_text(json.dumps(out))
    vol.commit()
    return out


def _weights():
    sys.path.insert(0, str(HERE.parent))
    from runner_given_four import L, ORD, W, w
    return W, w, np.array(ORD), L


@app.local_entrypoint()
def grams(n_states: int = N_STATES, variants: str = VARIANTS):
    W, w, ORD, L = _weights()
    jobs = [(v, s, W, w, ORD, L, n_states) for v in variants.split(",") for s in SEEDS]
    for v, seed, n in gram.starmap(jobs):
        print(f"{v} seed {seed}: {int(n):,} states", flush=True)


@app.local_entrypoint()
def searches(beam: int = 2000, kmax: int = 12, variants: str = VARIANTS, out_tag: str = ""):
    for out in search_variant.starmap([(v, beam, kmax, 10, out_tag) for v in variants.split(",")]):
        (HERE / f"resultsM_{out['variant']}.json").write_text(json.dumps(out))
        print(f"{out['variant']}:", *out["log"], sep="\n   ", flush=True)
