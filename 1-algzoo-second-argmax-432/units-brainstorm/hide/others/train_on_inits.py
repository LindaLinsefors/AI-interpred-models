"""Starting points for train_on.py: Alder's hand-built network at several spreads, ours, the best other trained one; all rescaled so that each neuron's incoming and outgoing weights are equally long.   Output: train_on_inits.npz"""
import sys

import numpy as np

sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/linda/VS Code Workspace/Builder/hide")
from build import build                                                  # noqa: E402

from nets import HERE, load                                             # noqa: E402
from spread_lib import accuracy, balance, measure                       # noqa: E402

P = load(); L = {"Alder A=0.01": build(), "Alder A=0.03": build(A=.03, mu=.15), "Alder A=0.1": build(A=.1, mu=.25), "Alder A=0.3": build(A=.3, mu=.25), "ours": (P["w"][0], P["W"][0], P["U"][0]), "net 574": (P["w"][574], P["W"][574], P["U"][574])}; B = {}
for k, v in L.items():
    q = tuple(np.asarray(x, float) for x in v); b = balance(*q); B[k] = b; m = measure(*b); print(f"{k:14s} accuracy {accuracy(*q):.4f} -> {accuracy(*b):.4f};  largest weight |w| {abs(b[0]).max():.1f}, |W| {abs(b[1]).max():.1f}, |U| {abs(b[2]).max():.1f};  " + ", ".join(f"{a} {x:.2f}" for a, x in m.items()))
np.savez(HERE / "train_on_inits.npz", names=np.array(list(B)), w=np.array([b[0] for b in B.values()]), W=np.array([b[1] for b in B.values()]), U=np.array([b[2] for b in B.values()]))
