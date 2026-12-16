"""Modal app for the Pareto search (mode-runner/formula_pareto.md).

  gram(case, seed):  20,000,000 natural states of the seed (seed 1 = fit set, seeds 2 and 5 = test sets), the
                     columns of the case's candidate set, and their Gram matrix, saved on the volume.
  search_case(case): exact best subsets for 1..3 terms, beam search beyond, from the fit Gram; every subset kept is
                     scored on both test Grams.  Results saved on the volume and returned.
Run:  modal run fs_modal.py::grams          (21 containers, about 10 min)
      modal run fs_modal.py::searches       (7 containers; writes results_case<c>.json here)
"""
import json
import sys
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
N_STATES, CHUNK, SUB = 20_000_000, 1_000_000, 40_000
SEEDS = (1, 2, 5)

base = modal.Image.debian_slim(python_version="3.11").pip_install("numpy==2.3.5", "scipy==1.16.3")
local = lambda im: (im.add_local_file(HERE / "fs_common.py", "/root/fs_common.py")
                    .add_local_file(HERE / "fs_search.py", "/root/fs_search.py")
                    .add_local_file(HERE / "spec.json", "/root/spec.json")
                    .add_local_file(HERE / "spec_pos.json", "/root/spec_pos.json"))
image = local(base)
app = modal.App("runner-pareto", image=image)
# the search runs one process per core: one BLAS thread each, or the processes oversubscribe the cores
image_search = local(base.env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}))
vol = modal.Volume.from_name("runner-pareto", create_if_missing=True)


@app.function(cpu=16, memory=65536, timeout=3600, volumes={"/vol": vol})
def gram(case, seed, W, w, ORD, L, n_states=N_STATES, tag=''):
    sys.path.insert(0, "/root")
    from fs_common import design, natural, quantities, y_final
    pos = tag.startswith("_pos")                      # Linda 12-10: only states with S_t > 0
    spec = json.loads(Path("/root/spec_pos.json" if pos else "/root/spec.json").read_text())[str(case)]
    G = b = None
    yy = sy = n = 0.0
    yy_all = sy_all = n_all = 0.0
    for ss in np.random.SeedSequence(seed).spawn(max(n_states // CHUNK, 1)):
        X, t = natural(np.random.default_rng(ss), min(CHUNK, n_states))
        y = y_final(X, W, w, ORD, L)
        yy_all, sy_all, n_all = yy_all + y @ y, sy_all + y.sum(), n_all + len(y)
        q = quantities(X, t)
        m = (q["case"] == case) & ((q["S"] > 0) if pos else True)
        qc, yc = {k: v[m] for k, v in q.items()}, y[m]
        for i in range(0, len(yc), SUB):
            A, gid = design({k: v[i:i + SUB] for k, v in qc.items()}, spec)
            ys = yc[i:i + SUB]
            G = A.T @ A if G is None else G + A.T @ A
            b = A.T @ ys if b is None else b + A.T @ ys
            yy, sy, n = yy + ys @ ys, sy + ys.sum(), n + len(ys)
    np.savez(f"/vol/gram{tag}_c{case}_s{seed}.npz", G=G, b=b, yy=yy, sy=sy, n=n, gid=gid,
             yy_all=yy_all, sy_all=sy_all, n_all=n_all)
    vol.commit()
    return case, seed, n, n_all


@app.function(image=image_search, cpu=16, memory=65536, timeout=7200, volumes={"/vol": vol})
def search_case(case, beam=5000, kmax=25, top=10, tag='', out_tag=''):
    sys.path.insert(0, "/root")
    from fs_search import search
    vol.reload()
    d = {s: dict(np.load(f"/vol/gram{tag}_c{case}_s{s}.npz")) for s in SEEDS}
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
        var_case = t["yy"] / t["n"] - (t["sy"] / t["n"]) ** 2
        var_all = t["yy_all"] / t["n_all"] - (t["sy_all"] / t["n_all"]) ** 2
        return mse / var_case, mse * t["n"] / t["n_all"] / var_all

    out = {"case": case, "log": logs, "n_fit": float(f["n"]), "k": {}}
    for k, lst in res.items():
        rows = []
        for r, sub in lst:
            (w2, a2), (w5, a5) = test(sub, 2), test(sub, 5)
            cs = s.colsof(list(sub))
            eig = float(np.linalg.eigvalsh(s.G[np.ix_(cs, cs)]).min())
            rows.append(dict(groups=[int(g) for g in sub], fit=float(r / var_n), fit_direct=float(s.rss(list(sub)) / var_n),
                             min_eig=eig, test2=float(w2), test5=float(w5),
                             total2=float(a2), total5=float(a5), beta=[float(x) for x in s.beta(list(sub))]))
        out["k"][int(k)] = rows
    Path(f"/vol/results{tag}{out_tag}_case{case}.json").write_text(json.dumps(out))
    vol.commit()
    return out


def _weights():
    sys.path.insert(0, str(HERE.parent))
    from runner_given_four import L, ORD, W, w
    return W, w, np.array(ORD), L


@app.local_entrypoint()
def grams(n_states: int = N_STATES, tag: str = "", cases: str = "0123456"):
    W, w, ORD, L = _weights()
    jobs = [(int(c), s, W, w, ORD, L, n_states, tag) for c in cases for s in SEEDS]
    for case, seed, n, n_all in gram.starmap(jobs):
        print(f"case {case} seed {seed}: {int(n):,} of {int(n_all):,} states", flush=True)


@app.local_entrypoint()
def searches(beam: int = 5000, kmax: int = 25, tag: str = "", cases: str = "0123456", out_tag: str = ""):
    for out in search_case.starmap([(int(c), beam, kmax, 10, tag, out_tag) for c in cases]):
        (HERE / f"results{tag}{out_tag}_case{out['case']}.json").write_text(json.dumps(out))
        print(f"case {out['case']}:", *out["log"], sep="\n   ", flush=True)
