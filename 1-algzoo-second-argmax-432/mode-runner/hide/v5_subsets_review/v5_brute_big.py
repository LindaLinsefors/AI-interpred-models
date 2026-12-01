"""One billion natural states for the two {S_(t-1), S_t} targets with S_t > S_(t-1): in v5_brute.py and its replicate the
natural states within 0.015 of S_(t-1) = 0.2, S_t = 0.9 had a mean of y about 0.03 below resample()'s (z = -2.4 and -2.2).

Run:  python -B v5_brute_big.py > v5_brute_big.txt      (about 10 min)
"""
import v5_brute as b

b.TARGETS = [t for t in b.TARGETS if t[0] in (dict(Sp=0.2, S=0.9), dict(Sp=-0.2, S=0.3))]
assert len(b.TARGETS) == 2
b.N, b.SHARE, b.SEED, b.K, b.CAP = 1_000_000_000, {2: 1.0}, 99, 2_000_000, 2_000_000
b.TOLS = {2: (0.03, 0.015, 0.0075)}
b.main()
