"""Replicate of v5_brute.py with a fresh seed for the three targets that had the largest |z| there (all below 3),
with more natural states for the two-value targets and more fresh states for (a).

Run:  python -B v5_brute_rep.py > v5_brute_rep.txt
"""
import v5_brute as b

b.TARGETS = [t for t in b.TARGETS if t[0] in (dict(Sp=0.2, S=0.9), dict(Mp=1.2, Sp=0.5, S=0.5), dict(S=0.6))]
assert len(b.TARGETS) == 3
b.SHARE, b.SEED, b.K, b.CAP = {1: 0.2, 2: 1.0, 3: 1.0}, 7, 1_000_000, 1_000_000
b.main()
