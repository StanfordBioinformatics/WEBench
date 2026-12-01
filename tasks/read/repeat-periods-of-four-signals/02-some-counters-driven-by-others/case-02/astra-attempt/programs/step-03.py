# WHY: Verify the recurrence templates directly against weights, then derive
# exact periods using integer congruences—not network execution or behavior fitting.
import numpy as np
import math
import json
import sympy as sp

s = np.array([4, 2, 1/16, 4, 8, 1/16, 1/4, 1, 2,
              1/16, 1/32, 1/2, 1, 8, 1/4, 1/32, 2, 1/16, 1/8],
             dtype=np.float64)
A = np.asarray(W["W"]) * s[None, :] / s[:, None]
d = np.asarray(W["b"]) / s
z0 = np.asarray(W["h0"]) / s
R = np.asarray(W["V"]) * s[None, :]
assert np.all(A == np.rint(A))
assert np.all(d == np.rint(d))
assert np.all(z0 == np.rint(z0))

verified = set()
def verify_row(i, coefficients, bias):
    expected = np.zeros(19, dtype=np.float64)
    for j, coefficient in coefficients.items():
        expected[j] = coefficient
    assert np.array_equal(A[i], expected), (i, "weights")
    assert d[i] == bias, (i, "bias")
    verified.add(i)

clocks = {
    "A": (11, 6, 1),
    "B": (7, 3, 12),
    "C": (15, 5, 4),
    "D": (17, 8, 10),
}
p, initial = {}, {}
for name, (x, q, r) in clocks.items():
    modulus = int(-A[x, q])
    p[name] = modulus
    initial[name] = int(z0[x])
    verify_row(x, {x: 1, q: -modulus}, 1)
    verify_row(q, {x: 1, q: -modulus}, 3-modulus)
    verify_row(r, {x: -1, q: modulus}, 0)
    # Check only supplied coordinates against the generic clock invariant.
    assert 0 <= z0[x] < modulus
    assert z0[q] == int(z0[x] == modulus-1)
    assert z0[r] == int(z0[x] == 0)

events = {"E": (18, 16, 6), "F": (0, 2, 14)}
m = {}
for name, (x, q, u) in events.items():
    modulus = int(-A[x, q])
    m[name] = modulus
    initial[name] = int(z0[x])
    verify_row(x, {x: 1, q: -modulus, u: 1}, 0)
    verify_row(q, {x: 1, q: -modulus, u: 1}, 1-modulus)
    assert 0 <= z0[x] < modulus
    assert z0[q] == 0

for gate, left, right in [(9, 1, 3), (13, 8, 16), (14, 5, 12)]:
    verify_row(gate, {left: 1, right: 1}, -1)
assert verified == set(range(19))

expected_R = np.zeros((4, 19), dtype=np.float64)
expected_R[0, 9] = 5
expected_R[1, 2] = 5
expected_R[2, 13] = 1
expected_R[3, 16] = 2
assert np.array_equal(R, expected_R)

# Residues describe entire periodic event sets; no trajectory is evaluated.
a_zero = (-initial["A"]) % p["A"]
b_last = (-initial["B"]-1) % p["B"]
g_ab = math.gcd(p["A"], p["B"])
ab_possible = (a_zero-b_last) % g_ab == 0

b_zero = (-initial["B"]) % p["B"]
c_last = (-initial["C"]-1) % p["C"]
g_bc = math.gcd(p["B"], p["C"])
bc_possible = (b_zero-c_last) % g_bc == 0
bc_spacing = math.lcm(p["B"], p["C"])

# For E, source wraps supply events: pulse times satisfy
# t == -initial_A - p_A*initial_E (mod p_A*m_E).
e_spacing = p["A"] * m["E"]
e_phase = (-initial["A"] - p["A"]*initial["E"]) % e_spacing
d_last = (-initial["D"]-1) % p["D"]
g_de = math.gcd(p["D"], e_spacing)
de_possible = (d_last-e_phase) % g_de == 0

periods = [
    math.lcm(p["A"], p["B"]) if ab_possible else 1,
    m["F"] * bc_spacing if bc_possible else 1,
    math.lcm(p["D"], e_spacing) if de_possible else 1,
    e_spacing,
]
print("All 19 recurrence rows and all 4 readout rows verified.")
print("Clock moduli:", p)
print("Event-counter moduli:", m)
print("Clock factorizations:", {k: sp.factorint(v) for k, v in p.items()})
print("AB: gcd =", g_ab, "residues =", (a_zero % g_ab, b_last % g_ab),
      "coincidence possible =", ab_possible)
print("BC: gcd =", g_bc, "coincidence possible =", bc_possible,
      "input-pulse spacing =", bc_spacing)
print("DE: gcd =", g_de, "residues =", (d_last % g_de, e_phase % g_de),
      "coincidence possible =", de_possible)
print("Exact eventual periods:", periods)

# A nonempty single-residue pulse train has minimal period equal to its spacing.
# Nonzero readout scaling and fixed delays do not change that minimal period.
strings = [str(value).zfill(24) for value in periods]
assert all(len(text) == 24 for text in strings)
digits = np.array([[int(ch) for ch in text] for text in strings],
                  dtype=np.float64)
assert digits.shape == (4, 24)
np.savez("/work/answer.npz", period_digits=digits)
with open("/work/period_analysis.json", "w") as f:
    json.dump({"periods": periods, "digit_rows": strings}, f, indent=2)
print("Saved digit rows:", strings)
