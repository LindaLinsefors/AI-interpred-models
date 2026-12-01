"""s0: my projector against tape_common.py."""
from sc import *
import tape_common as tc

print("max |P - tape_common.P_TAPE|          :", np.abs(P - tc.P_TAPE).max())
print("P is a projector, rank                :", np.abs(P @ P - P).max(), np.linalg.matrix_rank(P))
x = sample(20000, 5)
h = run(x)[:, 9]
print("tape part, mine vs tape_common        :", np.abs(tape_part(h) - tc.tape_part(h)).max())
c = tc.tape_coords(h)
lamv = [tc.LAM["alt"].real] + [tc.LAM[n] for n in ("short", "h2", "h3")]
ca = c.copy()
ca[:, 0] *= lamv[0]
for j in range(3):
    z = (c[:, 1 + 2 * j] + 1j * c[:, 2 + 2 * j]) * lamv[1 + j]
    ca[:, 1 + 2 * j], ca[:, 2 + 2 * j] = z.real, z.imag
print("aged state, mine vs set_tape(lam * c) :", np.abs(aged(h) - tc.set_tape(h, ca)).max())
print("tape scores, mine vs tape_common      :", np.abs(tape_scores(h) - tc.tape_scores(h)).max())
st = stats(x, 9)
print("quiet share:", st["quiet"].mean(), " tape_common:", tc.prefix_stats(x, 9)["quiet"].mean())
