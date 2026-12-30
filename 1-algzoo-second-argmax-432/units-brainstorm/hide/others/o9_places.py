"""Runner, 2026-12-30 (angle 'Other networks'). Step 9: where does net 574 (best, 0.963) keep the PLACES of the maximum and the runner-up?   python -B o9_places.py [index]

Quiet states after 9 inputs (S > 0.2 M, both at least 2 steps old, no detector pulse in the state).  Each neuron in units where its rms activity / M is 1.
  additive  h_n = M alpha_n(aM) + S beta_n(aS)       two separate place codes
  M only / S only                                     one of them
  full      h_n = M alpha_n(aM, aS) + S beta_n(aM, aS)
Printed: share of the variance (of h_n / M) left by each, then alpha_n(a), beta_n(a) of the additive fit.
Guess: some neurons need only (M, aM), others only (S, aS); additive leaves under 10% for all.
Output: o9_places_<index>.txt"""
import sys

import numpy as np

from nets import HERE, load

j = int(sys.argv[1]) if len(sys.argv) > 1 else 574; P = load(); w, W, U = P["w"][j], P["W"][j], P["U"][j]; rng = np.random.default_rng(90); N, T = 300_000, 9
X = rng.standard_normal((N, T)); h = np.zeros((N, 16))
for t in range(T):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
q = np.argsort(-X, 1); R = np.arange(N); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; aM, aS = T - 1 - q[:, 0], T - 1 - q[:, 1]
share = w ** 2 / (w ** 2 + (h @ W.T).var(0)); det = (share > .05) & (w > 0)
k = (S > .2 * M) & (aM >= 2) & (aS >= 2) & (h[:, det].sum(1) < 1e-6 * M); h, M, S, aM, aS = h[k] / M[k, None], M[k], S[k], aM[k], aS[k]; s = S / M
rms = np.sqrt((h ** 2).mean(0)); live = rms > 1e-6; h = h / np.where(live, rms, 1); on = (h > 0).mean(0); A = np.eye(T)[aM][:, 2:]; B = np.eye(T)[aS][:, 2:]; half = np.arange(len(M)) % 2 == 0
var = h.var(0) + 1e-12


def left(D):
    c = np.linalg.lstsq(D[half].T @ D[half] + 1e-6 * np.eye(D.shape[1]), D[half].T @ h[half], rcond=None)[0]; return ((h[~half] - D[~half] @ c) ** 2).mean(0) / var, c


pair = (A[:, :, None] * B[:, None]).reshape(len(M), -1); pair = pair[:, pair.any(0)]
lM, _ = left(A); lS, _ = left(np.c_[s[:, None] * B, np.ones(len(M))]); lA, c = left(np.c_[A, s[:, None] * B]); lF, _ = left(np.c_[pair, s[:, None] * pair]); lAS, _ = left(np.c_[A, s[:, None] * A])
out = [f"net {j}, accuracy {P['acc'][j]:.3f}, {len(M):,} quiet states; detectors {np.flatnonzero(det)}", " n   on  | variance left:  (M, aM)  (S, aS)  (M, S, aM)  additive   full |  alpha(a = 2..8): M's place code            |  beta(a = 2..8): S's place code"]
for n in np.argsort(lM):
    if live[n]:
        out.append(f"{n:2d}  {on[n]:.2f} |                {lM[n]:7.3f}  {lS[n]:7.3f}  {lAS[n]:7.3f}     {lA[n]:7.3f}  {lF[n]:6.3f} | " + " ".join(f"{v:+5.2f}" for v in c[:7, n]) + "  | " + " ".join(f"{v:+5.2f}" for v in c[7:, n]))
# the resting map in the usual on/off pattern, eigenvalues on the live non-detector neurons
o = np.flatnonzero(live & ~det & (on > .5)); lam = np.linalg.eigvals(W[np.ix_(o, o)]); lam = lam[np.argsort(-abs(lam))]; out += ["", f"neurons usually on: {o}", "rates of the resting map on them: " + "  ".join(f"{abs(z):.3f}@{np.degrees(np.angle(z)):.1f}" for z in lam if z.imag >= -1e-9)]
sc = (h * rms) @ U.T; ans = sc[:, ::-1].argmax(1); out.append(f"names the runner-up in {np.mean(ans == aS):.3f} of these states, the maximum in {np.mean(ans == aM):.3f}")
txt = "\n".join(out); print(txt); (HERE / f"o9_places_{j}.txt").write_text(txt + "\n", encoding="utf-8")
