"""Second replicate of v5_brute.py (fresh seed, 400 million natural states) for the target with the largest |z| in the
tolerance-free comparison (b) there: M_(t-1) = M_t = 0.8, S_t = 0.1 (z = -2.4, -2.9, -1.3), the window piece with M_t in the prefix.

Run:  python -B v5_brute_rep2.py > v5_brute_rep2.txt
"""
import v5_brute as b

b.TARGETS = [t for t in b.TARGETS if t[0] in (dict(Mp=0.8, M=0.8, S=0.1), dict(Mp=1.3, S=0.5))]
assert len(b.TARGETS) == 2
b.N, b.SHARE, b.SEED, b.K, b.CAP = 400_000_000, {2: 1.0}, 8, 2_000_000, 2_000_000
b.main()
