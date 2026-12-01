# WHY: Derive periods by integer arithmetic on the decoded counter parameters.
# No network trajectory, output, or hidden activation is evaluated.
import numpy as np
from math import gcd, lcm

data = np.load("/work/normalized_analysis.npz")
A, d, q = data["A"], data["d"], data["q_initial"]
expected_A = np.zeros_like(A)
expected_d = np.zeros_like(d)

def row(i, terms, bias):
    for j, value in terms.items():
        expected_A[i, j] = value
    expected_d[i] = bias

clock_indices = {
    "A": (0, 2, 5),
    "B": (1, 9, 14),
    "C": (12, 13, 10),
    "D": (15, 7, 17),
}
P, initial = {}, {}
for name, (x, p, z) in clock_indices.items():
    length = int(-A[x, p])
    P[name] = length
    initial[name] = int(q[x])
    row(x, {x: 1, p: -length}, 1)
    row(p, {x: 1, p: -length}, -(length - 3))
    row(z, {x: -1, p: length}, 0)
    assert 0 <= q[x] < length
    assert q[p] == int(q[x] == length - 1)
    assert q[z] == int(q[x] == 0)

N = {}
for name, (x, p, u) in {"E": (4, 18, 3), "F": (8, 11, 13)}.items():
    modulus = int(-A[x, p])
    N[name] = modulus
    row(x, {x: 1, p: -modulus, u: 1}, 0)
    row(p, {x: 1, p: -modulus, u: 1}, -(modulus - 1))
    assert 0 <= q[x] < modulus and q[p] == 0

row(3, {7: 1, 14: 1}, -1)
row(16, {2: 1, 11: 1}, -1)
row(6, {9: 1, 10: 1}, -1)
assert np.array_equal(A, expected_A)
assert np.array_equal(d, expected_d)

# Clock last-state and zero-state pulse congruence classes.
last = {k: P[k] - 1 - initial[k] for k in P}
zero = {k: -initial[k] for k in P}

gBD = gcd(P["B"], P["D"])
assert (last["D"] - zero["B"]) % gBD == 0
event_period = lcm(P["B"], P["D"])
period0 = N["E"] * event_period

# F is driven by C's last-state pulse; its carry is delayed one step.
period3 = N["F"] * P["C"]
phaseF = (N["F"] - int(q[8])) * P["C"] - initial["C"]
gAF = gcd(P["A"], period3)
assert (last["A"] - phaseF) % gAF == 0
period1 = lcm(P["A"], period3)

gBC = gcd(P["B"], P["C"])
assert (last["B"] - zero["C"]) % gBC != 0
period2 = 1

periods = [period0, period1, period2, period3]
digits = np.array([[int(ch) for ch in f"{p:024d}"] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
np.savez("/work/answer.npz", period_digits=digits)

print("Clock lengths:", P)
print("Event-counter moduli:", N)
print("B/D coincidence: compatible; gcd =", gBD)
print("A/F coincidence: compatible; gcd =", gAF)
print("B/C coincidence: incompatible; gcd =", gBC)
print("Periods:", periods)
for p in periods:
    print(f"{p:024d}")
