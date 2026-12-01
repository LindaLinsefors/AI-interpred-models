"""Derived numbers of report.md recomputed from the printed outputs of the lead's scripts and of the agents.

Run:  python -B check_arith.py > check_arith.txt
"""
VAR, VARU = 16.4750, 5.1154                       # runner_subsets_normal.txt / _uniform.txt, line 4
# section 5 table: V normal, V uniform (runner_subsets_*.txt)
ROWS = {"Mp,Sp,M,S": (1.3483, 0.4495), "Mp,Sp,S": (1.3508, 0.4483), "Sp,M,S": (1.5098, 0.4847), "Mp,M,S": (1.6061, 0.5472),
        "Mp,Sp,M": (1.6882, 0.5875), "Mp,S": (1.6067, 0.5499), "Mp,Sp": (1.9993, 0.7012), "Sp,S": (2.0960, 0.5596),
        "M,S": (2.1691, 0.6784), "Sp,M": (2.1964, 0.7563), "Mp,M": (5.5905, 1.9223), "S": (2.6901, 0.7448),
        "Sp": (3.3949, 1.0211), "Mp": (5.7974, 1.9955), "M": (7.4764, 2.5451)}
print("section 5 table: fixed | variance left normal % | best R2 | variance left uniform %")
for name, (v, vu) in ROWS.items():
    print(f"  {name:10s} {100 * v / VAR:6.3f}  {1 - v / VAR:.4f}  {100 * vu / VARU:6.3f}")

print("\nsection 1, rises in points of Var(y) = 16.4750 (rise, s.e. from runner_subsets_normal.txt):")
for name, rise, se in (("M_t", 0.0025, 0.0030), ("M_(t-1)", 0.1615, 0.0034), ("S_(t-1)", 0.2578, 0.0035), ("S_t", 0.3399, 0.0037)):
    print(f"  without {name:8s} +{100 * rise / VAR:.3f} +- {100 * se / VAR:.3f}")
print(f"  bound for M_t: 0.1790 x 0.00523 = {0.1790 * 0.00523:.5f} = {100 * 0.1790 * 0.00523 / VAR:.4f} points;  0.179 x 0.0052 = {0.179 * 0.0052:.5f}")

print("\nsection 4 (runner_given_four.txt):")
print(f"  four values / M_t alone: 0.0817 / 0.4544 = {0.0817 / 0.4544:.3f};  1.3462 / 7.4856 = {1.3462 / 7.4856:.3f}")
print(f"  S_(t-1) > 0: 1.6557 / 13.1727 = {1.6557 / 13.1727:.4f}")
V_T = [0.1968, 0.4445, 0.4653, 0.6908, 1.2991, 1.9892, 2.3788, 2.4481]
VAR_T = [7.4521, 11.1312, 13.5676, 14.7382, 15.2208, 15.1489, 14.6609, 13.8080]
print("  by step, lead:      " + ", ".join(f"{100 * a / b:.2f}" for a, b in zip(V_T, VAR_T)) + f";  mean V = {sum(V_T) / 8:.4f}")
A1 = [(0.2006, 7.4057), (0.43776, 11.075), (0.46707, 13.605), (0.68836, 14.746), (1.3118, 15.153), (1.9791, 15.138), (2.3688, 14.628), (2.4369, 13.790)]
A2 = [(0.2011, 7.4219), (0.4415, 11.1057), (0.4675, 13.5944), (0.6903, 14.7142), (1.3065, 15.1577), (1.9801, 15.1241), (2.3682, 14.6361), (2.4435, 13.8218)]
print("  by step, agent v1:  " + ", ".join(f"{100 * a / b:.2f}" for a, b in A1))
print("  by step, agent v2:  " + ", ".join(f"{100 * a / b:.2f}" for a, b in A2))
print(f"  by case, lead: {100 * 1.3581 / 16.4692:.2f}, {100 * 1.0682 / 12.3280:.2f}, {100 * 1.5796 / 12.5440:.2f};"
      f"  v1: {100 * 1.3587 / 16.442:.2f}, {100 * 1.0828 / 12.337:.2f}, {100 * 1.5873 / 12.564:.2f};"
      f"  v2: {100 * 1.3628 / 16.4467:.2f}, {100 * 1.0803 / 12.3447:.2f}, {100 * 1.5855 / 12.5534:.2f}")

print("\nsection 6 (runner_given_four.txt), points of Var(y):")
v = dict(t=1.2392, aM=0.6760, aS=1.0318, both=0.2806)
print(f"  both arrival steps remove {100 * (v['t'] - v['both']) / VAR:.2f};  M_(t-1)'s alone {100 * (v['t'] - v['aM']) / VAR:.2f};  S_(t-1)'s alone {100 * (v['t'] - v['aS']) / VAR:.2f}")
print(f"  top 3: {100 * 0.0755 / VAR:.3f}%, uniform {100 * 0.0342 / VARU:.3f}%;  top 4: {100 * 0.0111 / VAR:.3f}%, uniform {100 * 0.0043 / VARU:.3f}%")

print("\nM_(t-1), S_(t-1) only, variance left: lead 1.9984 / 16.4750 = %.2f%%, 1.9993 / 16.4750 = %.2f%%; agent 2.0059 / 16.4753 = %.2f%%" % (
    100 * 1.9984 / VAR, 100 * 1.9993 / VAR, 100 * 2.0059 / 16.4753))
wl, wa = 1 / 0.0041 ** 2, 1 / 0.0028 ** 2
print(f"  weighted mean of lead (1.9990 +- 0.0041) and agent (2.0059 +- 0.0028): {(1.9990 * wl + 2.0059 * wa) / (wl + wa):.4f} = {100 * (1.9990 * wl + 2.0059 * wa) / (wl + wa) / 16.47:.2f}%")
print("fit of result 4 in a state where nothing changes: 2.421 + 3.385 = %.3f;  comparator coefficients 1.41 - 0.20 - 5.38 + 4.10 = %.2f" % (2.421 + 3.385, 1.41 - 0.20 - 5.38 + 4.10))
print("readers' entries: 26 + 24 + 23 + 21 + 25 + 28 + 36 =", 26 + 24 + 23 + 21 + 25 + 28 + 36)
