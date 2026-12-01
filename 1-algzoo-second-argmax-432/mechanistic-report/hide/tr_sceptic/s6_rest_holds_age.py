"""s6: 'the rest of the state does not hold it' (the runner-up's age).  Flexible decoder of a_S from the rest (level, runner,
trans, echo, clock re/im, pulse units; divided by their own length), accuracy split by the runner-up's age and by whether
the runner-up arrived before the maximum.  Baselines: a_S from the maximum's age alone; a_S from the tape."""
from sklearn.ensemble import HistGradientBoostingClassifier

from sc import *
import tape_common as tc

x = sample(330_000, 78)
st = stats(x, 9)
q = st["quiet"]
x, st = x[q], sub(st, q)
h = run(x)[:, 9]
cd = tc.coords(h)
rest = np.column_stack([cd["level"], cd["runner"], cd["trans"], cd["echo"], cd["clock"].real, cd["clock"].imag, h[:, PULSE]])
rest /= np.linalg.norm(rest, axis=1, keepdims=True)
tape = tc.tape_coords(h); tape /= np.linalg.norm(tape, axis=1, keepdims=True)
n = len(h); tr = np.arange(n) < 100_000; te = ~tr
aS, aM = st["aS"], st["aM"]
print(f"{n} quiet final states, train {tr.sum()}, test {te.sum()}; majority class {np.bincount(aS[te]).max() / te.sum():.3f}")
# baseline: best guess of a_S from a_M alone
tab = np.zeros((10, 10))
np.add.at(tab, (aM[tr], aS[tr]), 1)
print(f"a_S guessed from a_M alone: accuracy {np.mean(tab.argmax(1)[aM[te]] == aS[te]):.3f}")
for name, X in (("rest", rest), ("tape", tape)):
    pr = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], aS[tr]).predict(X[te])
    okp = pr == aS[te]
    print(f"\nfrom the {name}: accuracy {okp.mean():.3f}")
    print("   by a_S:  " + "  ".join(f"{a}: {okp[aS[te] == a].mean():.2f}" for a in range(2, 10)))
    before = (st["pS"] < st["pM"])[te]
    print(f"   runner-up arrived BEFORE the maximum (share {before.mean():.3f}): {okp[before].mean():.3f};  AFTER: {okp[~before].mean():.3f}")
    for lab, m in (("a_M = 2", aM[te] == 2), ("a_M = 3", aM[te] == 3), ("a_M >= 6", aM[te] >= 6)):
        print(f"   {lab}: {okp[m].mean():.3f}")
