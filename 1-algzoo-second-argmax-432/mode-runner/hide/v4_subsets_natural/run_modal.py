"""V(q) = E[Var(y | q)] for all 15 non-empty subsets q of {Mp, Sp, M, S} = {M_{t-1}, S_{t-1}, M_t, S_t},
y = runner coordinate / w[4], from naturally sampled states only.  Two estimators:
  regression (regress.py): held-out mean squared residual, an upper bound on V(q);
  nearest neighbours (nn.py): converges to V(q) from above as the sample grows.
All fits fan out on Modal (one container per fit; each rebuilds its data in seconds).

  modal run run_modal.py        run everything, cache the raw results, print the report
  python -B run_modal.py        print the report again from the cache
"""
import sys
sys.dont_write_bytecode = True
import os
import pickle
import tempfile
from pathlib import Path
import modal
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = (HERE.parents[3] / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz"
           if modal.is_local() else HERE / "m16_10_weights.npz")
# raw results; outside the project (only .py and .txt belong there), folder given by the environment variable V4_CACHE
CACHE = Path(os.environ.get("V4_CACHE", tempfile.gettempdir())) / "v4_subsets_natural_results.pkl"
CURVE = (62_500, 125_000, 250_000, 500_000)               # training sequences of the learning curve

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==2.3.5", "scikit-learn==1.7.2", "scipy==1.16.3")
         .env({"OMP_NUM_THREADS": "16"})
         .add_local_file(WEIGHTS, "/root/m16_10_weights.npz")
         .add_local_file(HERE / "data.py", "/root/data.py")
         .add_local_file(HERE / "regress.py", "/root/regress.py")
         .add_local_file(HERE / "nn.py", "/root/nn.py"))
app = modal.App("v4-subsets-natural", image=image)


@app.function(cpu=16, memory=24576, timeout=3 * 3600)
def fit(q, config, n_train):
    import regress
    return regress.fit_score(q, config, n_train, nn_sample=n_train == regress.N_TRAIN)


@app.function(cpu=16, memory=24576, timeout=3 * 3600)
def neighbours(q):
    import nn
    y, vals = nn.sample()
    var_se = ((y - y.mean()) ** 2).std() / np.sqrt(len(y))
    return dict(q=q, var_y=y.var(), var_y_se=var_se, levels=nn.estimate(y, vals, q, workers=16))


@app.local_entrypoint()
def main():
    import regress
    jobs = [(q, c, regress.N_TRAIN) for q in regress.SUBSETS for c in regress.CONFIGS]
    jobs += [(q, "small", n) for q in (regress.NAMES, ["Mp", "Sp", "S"]) for n in CURVE]
    nn_calls = [neighbours.spawn(q) for q in regress.SUBSETS]
    fits = list(fit.starmap(jobs))
    CACHE.write_bytes(pickle.dumps(dict(fits=fits, nn=[c.get() for c in nn_calls])))
    report()


def mean_se(a):
    return float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))


def report():
    import regress
    import nn as nnmod
    R = pickle.loads(CACHE.read_bytes())
    name = lambda q: "+".join(q)
    subsets = [name(q) for q in regress.SUBSETS]
    full = name(regress.NAMES)
    main_fits = {(name(o["q"]), o["config"]): o for o in R["fits"] if o["n_train"] == regress.N_TRAIN}
    var_y, var_nn, var_nn_se = main_fits[full, "small"]["var_y"], R["nn"][0]["var_y"], R["nn"][0]["var_y_se"]
    print("Symbols: Mp = M_{t-1}, Sp = S_{t-1}, M = M_t, S = S_t.  y = runner coordinate / w[4].")
    print("V(q) = E[Var(y | q)] over states (sequence, t), t = 2..9, inputs iid N(0,1).")
    print(f"Var(y) = {var_y:.4f} on the regression test set ({8 * regress.N_TEST} states, 8 per sequence), "
          f"{var_nn:.4f} +- {var_nn_se:.4f} on the nearest-neighbour sample ({nnmod.N} states, one per sequence)\n")

    print("1. REGRESSION: held-out mean squared residual (an UPPER BOUND on V(q), up to noise).")
    print(f"   train {8 * regress.N_TRAIN} states, validation {8 * regress.N_VAL} (early stopping and choice of the"
          f" configuration), test {8 * regress.N_TEST}.")
    print("   'linear' = least squares on the features alone; the trees are fitted to its residual.")
    cfgs = list(regress.CONFIGS)
    print(f"\n{'subset':11s}{'lin val':>9s}{'lin test':>9s}" + "".join(f"{c + ' val':>11s}{c + ' test':>12s}" for c in cfgs)
          + "   trees (" + ", ".join(cfgs) + ")   train MSE of the chosen fit")
    reg, perseq, reg_nn = {}, {}, {}
    for s in subsets:
        o = {c: main_fits[s, c] for c in cfgs}
        pick = min(cfgs, key=lambda c: o[c]["val"])
        reg[s], perseq[s], reg_nn[s] = (pick, *mean_se(o[pick]["test"])), o[pick]["test"].astype(float), o[pick]["nn_blocks"]
        print(f"{s:11s}{o[cfgs[0]]['lin_val']:9.4f}{o[cfgs[0]]['lin_test']:9.4f}"
              + "".join(f"{o[c]['val']:11.4f}{o[c]['test'].mean():12.4f}" for c in cfgs)
              + "   " + ", ".join(str(o[c]["trees"]) for c in cfgs) + f"   {o[pick]['train_mse']:.4f} ({pick})")
    print("\n   learning curve (configuration 'small'): test MSE against the number of training states")
    curve = [o for o in R["fits"] if o["n_train"] != regress.N_TRAIN] + [main_fits[full, "small"], main_fits["Mp+Sp+S", "small"]]
    for s in (full, "Mp+Sp+S"):
        print(f"   {s:11s}" + "".join(f"  {8 * o['n_train']}: {o['test'].mean():.4f}"
                                        for o in sorted(curve, key=lambda o: o["n_train"]) if name(o["q"]) == s))

    print("\n2. NEAREST NEIGHBOURS within the strata of equal values (a CONVERGING estimate, biased upward at finite n).")
    print(f"   {nnmod.N} states, one per sequence, cut into 1, 2, ..., 32 blocks; se = spread over the 32 blocks / sqrt(32);")
    print("   'extrap.' = Richardson step from the two largest block sizes, bias ~ n^(-2/d) in each stratum (noisy).")
    nn, nn_blocks, strata = {}, {}, {}
    lv0 = R["nn"][0]["levels"]
    print(f"\n{'subset':11s}" + "".join(f"{'n=' + str(l[0]):>11s}" for l in lv0) + f"{'se':>8s}{'extrap.':>9s}   strata: share, dimension")
    for o in R["nn"]:
        s, lv = name(o["q"]), o["levels"]
        nn_blocks[s], strata[s] = lv[-1][4], lv[0][3]
        se = lv[-1][4].std(ddof=1) / np.sqrt(len(lv[-1][4]))
        nn[s] = (lv[0][1], se, nnmod.extrapolate(lv[0], lv[1]))
        print(f"{s:11s}" + "".join(f"{l[1]:11.4f}" for l in lv) + f"{se:8.4f}{nn[s][2]:9.4f}   "
              + ", ".join(f"{p[0]:.3f} d={p[2]}" for p in lv[0][3].values()))
    print("\n   mean conditional variance inside each stratum (largest n), subsets of three and four values")
    for s in subsets[10:]:
        label = lambda code: " & ".join(f"{a}={b}" for k, (a, b) in enumerate(nnmod.EQUAL) if code >> k & 1) or "no equality"
        print(f"   {s:11s}" + ";  ".join(f"[{label(c)}] share {p[0]:.4f}, V = {p[1]:.4f}" for c, p in strata[s].items()))

    print("\n3. RESULT.  regression: upper bound; nearest neighbours (NN): converging estimate at the largest n.")
    print("   /Var(y): each estimate over the Var(y) of its own sample.  Last columns: the chosen regression fit scored on")
    print("   the NN sample, and its excess over the NN estimate on those same states (se from the 32 blocks, block size 250000).")
    print(f"{'subset':11s}{'regr. V':>9s}{'se':>8s}{'/Var(y)':>9s}{'config':>8s}  |{'NN V':>9s}{'se':>8s}{'/Var(y)':>9s}"
          f"{'NN extrap.':>12s}  |{'regr. on NN sample':>20s}{'minus NN':>10s}{'se':>8s}")
    for s in subsets:
        (pick, m, se), (v, se2, ex) = reg[s], nn[s]
        _, dse = mean_se(reg_nn[s] - nn_blocks[s])
        print(f"{s:11s}{m:9.4f}{se:8.4f}{m / var_y:9.4f}{pick:>8s}  |{v:9.4f}{se2:8.4f}{v / var_nn:9.4f}{ex:12.4f}  |"
              f"{reg_nn[s].mean():20.4f}{reg_nn[s].mean() - v:10.4f}{dse:8.4f}")

    print("\n4. RISE of V when values are dropped from the full set (paired: same test sequences / same blocks).")
    print(f"{'fixed':11s}{'regr. rise':>11s}{'se':>9s}{'NN rise':>10s}{'se':>9s}{'V(q)/V(full), regr.':>21s}{'NN':>7s}")
    for s in subsets[:-1]:
        d, dse = mean_se(perseq[s] - perseq[full])
        _, ese = mean_se(nn_blocks[s] - nn_blocks[full])
        print(f"{s:11s}{d:11.5f}{dse:9.5f}{nn[s][0] - nn[full][0]:10.5f}{ese:9.5f}{reg[s][1] / reg[full][1]:21.4f}"
              f"{nn[s][0] / nn[full][0]:7.4f}")

    print("\n5. SELF-CHECKS")
    sets = {s: set(s.split("+")) for s in subsets}
    for label, est in (("regression", {s: reg[s][1] for s in subsets}), ("nearest neighbours", {s: nn[s][0] for s in subsets})):
        pairs = [(est[a] - est[b], a, b) for a in subsets for b in subsets if sets[a] < sets[b]]
        worst = min(pairs)
        print(f"   {label}: smallest V(q) - V(q') over all {len(pairs)} pairs q < q' (must be >= 0 up to noise): "
              f"{worst[0]:.5f} at q = {worst[1]}, q' = {worst[2]}")
    gap = [(reg_nn[s].mean() - nn[s][0], s) for s in subsets]
    print(f"   regression minus nearest neighbours on the same states (must be >= 0 up to noise): "
          f"min {min(gap)[0]:.4f} ({min(gap)[1]}), max {max(gap)[0]:.4f} ({max(gap)[1]})")


if __name__ == "__main__":
    report()
