# WHY: Verify the canonical weight structure and derive exact periods by modular arithmetic.
# No recurrence is iterated and no network activations or outputs are evaluated.
import json
import math
import numpy as np

a = np.load("/work/normalized.npz")
A, d, q = a["A"], a["d"], a["q"]
E = np.zeros_like(A)
f = np.zeros_like(d)

clocks = {
    "A": (1, 7, 4),
    "B": (2, 11, 6),
    "C": (15, 16, 0),
    "D": (18, 12, 8),
}
P, phase = {}, {}
for name, (x, p, z) in clocks.items():
    m = int(-A[x, p])
    P[name] = m
    phase[name] = int(q[x])
    E[x, x], E[x, p], f[x] = 1, -m, 1
    E[p, x], E[p, p], f[p] = 1, -m, -(m - 3)
    E[z, x], E[z, p] = -1, m
    assert 0 <= q[x] < m
    assert q[p] == int(q[x] == m - 1)
    assert q[z] == int(q[x] == 0)

N = {}
for name, (x, p, drive) in {"F": (9, 10, 17), "G": (3, 14, 12)}.items():
    n = int(-A[x, p])
    N[name] = n
    for row in (x, p):
        E[row, x], E[row, p], E[row, drive] = 1, -n, 1
    f[p] = -(n - 1)
    assert 0 <= q[x] < n and q[p] == 0

for gate, u, v in [(17, 0, 7), (5, 11, 14), (13, 8, 16)]:
    E[gate, u], E[gate, v], f[gate] = 1, 1, -1

assert np.array_equal(A, E)
assert np.array_equal(d, f)
expected_R = np.zeros((4, 19))
expected_R[0, 10], expected_R[1, 5] = 4, 3
expected_R[2, 13], expected_R[3, 14] = 5, 5
assert np.array_equal(a["R"], expected_R)

# A-terminal and C-zero: compatible iff their phase difference vanishes modulo gcd.
g_AC = math.gcd(P["A"], P["C"])
diff_AC = (-phase["A"] - 1) - (-phase["C"])
assert diff_AC % g_AC == 0
event_period_F = math.lcm(P["A"], P["C"])
period_0 = N["F"] * event_period_F

# G counts terminal events from clock D.
period_3 = N["G"] * P["D"]

# G's carry is delayed one step from a D-terminal event.
# Modulo this gcd, its event ordinal is irrelevant because the gcd divides P[D].
g_BG = math.gcd(P["B"], period_3)
assert P["D"] % g_BG == 0
diff_BG = (-phase["B"] - 1) - (-phase["D"])
assert diff_BG % g_BG == 0
period_1 = math.lcm(P["B"], period_3)

# C-terminal and D-zero are incompatible, making output 2 eventually constant.
g_CD = math.gcd(P["C"], P["D"])
diff_CD = (-phase["C"] - 1) - (-phase["D"])
assert diff_CD % g_CD != 0
period_2 = 1

periods = [period_0, period_1, period_2, period_3]
digits = np.array([[int(ch) for ch in f"{p:024d}"] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
np.savez("/work/answer.npz", period_digits=digits)

report = {
    "clock_periods": P,
    "event_counter_moduli": N,
    "AC_gcd_and_difference_residue": [g_AC, diff_AC % g_AC],
    "BG_gcd_and_difference_residue": [g_BG, diff_BG % g_BG],
    "CD_gcd_and_difference_residue": [g_CD, diff_CD % g_CD],
    "F_input_event_period": event_period_F,
    "output_periods": periods,
}
print(json.dumps(report, indent=2))
print("Digit rows:")
for p in periods:
    print(f"{p:024d}")
with open("/work/period_derivation.json", "w") as out:
    json.dump(report, out, indent=2)
