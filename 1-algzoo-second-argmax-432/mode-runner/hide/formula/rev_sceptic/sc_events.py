"""(b) The phase derived from the weights: does its premise hold at the events?  (reviewer)

Section 5.1 of formula.md derives the peak e = 2.84 from the clock part of the write of ALL FOUR comparators,
-2 Re(lam z kappa_C), kappa_C = sum over n in {1,6,7,8} of l_runner[n] r_clock[n].  Here, on natural sequences, at
every event step t' (a new maximum = an overtaking, or a new runner-up S_(t'-1) < x < M_(t'-1)):
  - which comparators are clipped (pre-activation < 0);
  - the exact comparator write into y = zeta_runner / w_4: sum over clipped n of L[n] (-pre[n]), L = l_runner / w_4;
  - its clock part with the comparators actually clipped, and the all-four formula -2 Re(lam z kappa_C) / w_4;
  - the phase of lam z(t'-1) (the clock phase at the event).
e = age at t' of the maximum before the event (the age of the older input of the pair at the event).
gap = M_(t'-1) - max(S_(t'-1), 0) (the gap at the event, before it).

Run:  python -B sc_events.py > sc_events.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent.parent / "mechanistic-report" / "hide"))
from common import ORD, W, run, w, running_stats     # noqa: E402
from modes import LAM, LEFT, RIGHT, coords          # noqa: E402

C = [1, 6, 7, 8]
iC = [ORD.index(n) for n in C]
L = np.real(LEFT["runner"]) / w[4]
lam, r = LAM["clock"], RIGHT["clock"]
kappa = (np.real(LEFT["runner"])[iC] * r[iC]).sum()
print(f"kappa_C = {abs(kappa):.3f} at {np.degrees(np.angle(kappa)):.1f} deg; all-four write peaks at clock phase "
      f"{180 - np.degrees(np.angle(kappa)):.1f} deg; 2|kappa||lam| = {2 * abs(kappa) * abs(lam):.2f}")
launch = -(np.real(LEFT["runner"])[iC] @ W[C, 4])
print(f"launch write per unit of neuron 4's excess d: -l_runner[C] . W[C,4] = {launch:.3f}")
for sub in ([1], [6], [7], [8], [6, 8], [1, 6, 8], [1, 8], [6, 7, 8]):
    k = (np.real(LEFT["runner"])[[ORD.index(n) for n in sub]] * r[[ORD.index(n) for n in sub]]).sum()
    print(f"  kappa for the subset {sub}: {abs(k):.3f} at {np.degrees(np.angle(k)):6.1f} deg -> write peaks at clock phase "
          f"{(180 - np.degrees(np.angle(k))) % 360:6.1f} deg")

N = 300_000
x = np.random.default_rng(21).standard_normal((N, 10))
H, Z = run(x, return_pre=True)
st = running_stats(x)
rows = []          # per event: type (0 overtaking, 1 new runner-up), e, gap, M_old, S_old+, x, nclip, clipped mask, write, clock parts, phase
for t in range(1, 10):
    Mo, So, pM = st["M1"][:, t - 1], st["M2"][:, t - 1], st["p1"][:, t - 1]
    So = np.where(np.isfinite(So), So, -np.inf)
    xt = x[:, t]
    typ = np.where(xt > Mo, 0, np.where(xt > So, 1, -1))
    ev = typ >= 0
    z = coords(H[:, t - 1])["clock"]                       # clock coordinate before the step
    clip = Z[:, t][:, C] < 0                               # (N, 4)
    write = (np.maximum(-Z[:, t][:, C], 0) * L[iC]).sum(1)
    part = 2 * np.real(lam * z[:, None] * r[iC][None, :])  # clock part of each comparator's pre-activation
    clock_act = -(clip * part * L[iC]).sum(1)
    clock_all = -(part * L[iC]).sum(1)
    rows.append(dict(typ=typ[ev], e=(t - pM)[ev], gap=(Mo - np.maximum(So, 0))[ev], M=Mo[ev], S=np.maximum(So, 0)[ev], x=xt[ev],
                     nclip=clip.sum(1)[ev], clip=clip[ev], write=write[ev], cact=clock_act[ev], call=clock_all[ev],
                     phase=(np.degrees(np.angle(lam * z)) % 360)[ev]))
E = {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}
g = lambda e: np.cos(np.radians(42.75 * (e - 2.84)))

for typ, name in ((0, "OVERTAKING (x a new maximum; the 'before' configuration and the diagonal)"),
                  (1, "NEW RUNNER-UP (S_(t'-1) < x < M_(t'-1); the 'after' configuration)")):
    print(f"\n{name}; restricted to M_(t'-1) > 0.2 and gap > 0.1")
    print("  e  events  all 4 off  mean #off  P(off) for n=1,6,7,8   median phase of lam z | write/gap: actual  clock part (actual"
          " subset)  all-four formula | cos(w(e-2.84))")
    for e in range(1, 10):
        s = (E["typ"] == typ) & (E["e"] == e) & (E["M"] > 0.2) & (E["gap"] > 0.1)
        if s.sum() < 500:
            continue
        gp = E["gap"][s]
        ratio = lambda v: np.sum(v[s] * gp) / np.sum(gp ** 2)        # least-squares slope through 0 on the gap
        print(f"  {e}  {s.sum():6d}  {np.mean(E['nclip'][s] == 4):8.1%}  {E['nclip'][s].mean():8.2f}   "
              + " ".join(f"{v:5.2f}" for v in E["clip"][s].mean(0))
              + f"   {np.median(E['phase'][s]):10.1f}        | {ratio(E['write']):8.2f}  {ratio(E['cact']):12.2f}  {ratio(E['call']):18.2f}"
              f"   | {g(e):6.2f}")

print("\nThe exact comparator write at the event, regressed per e on M_(t'-1)+, S_(t'-1)+ and x+ (all events with M > 0.2):")
for typ, name in ((0, "overtaking"), (1, "new runner-up")):
    print(f"  {name}:   e: coefficients of M_old+, S_old+, x+   (R^2)")
    for e in range(1, 10):
        s = (E["typ"] == typ) & (E["e"] == e) & (E["M"] > 0.2)
        if s.sum() < 500:
            continue
        X = np.column_stack([np.maximum(E["M"][s], 0), E["S"][s], np.maximum(E["x"][s], 0)])
        c, res, *_ = np.linalg.lstsq(X, E["write"][s], rcond=None)
        r2 = 1 - ((E["write"][s] - X @ c) ** 2).sum() / ((E["write"][s] - E["write"][s].mean()) ** 2).sum()
        print(f"     {e}: {c[0]:6.2f} {c[1]:6.2f} {c[2]:6.2f}   ({r2:.2f})")
