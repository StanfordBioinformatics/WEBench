# WHY: Verify an exact symbolic normal form and initial invariant membership; no trajectory is computed.
import sympy as sp
import numpy as np
import json

labels = [
    "Bdelay2a", "n1", "s0", "Adelay1", "s1", "dead",
    "s2", "n0", "g1", "A", "Bdelay1", "Bdelay5",
    "Bdelay2b", "Bdelay4", "s3", "g3", "Bdelay3",
    "B", "n3", "g0", "n2", "uA", "uB"
]
scales = [
    sp.Rational(1,16), 4, sp.Rational(1,2), sp.Rational(1,32),
    sp.Rational(1,32), 2, 2, sp.Rational(1,8), 2,
    sp.Rational(1,2), sp.Rational(1,8), 8, sp.Rational(1,2),
    sp.Rational(1,2), 1, 2, sp.Rational(1,4), sp.Rational(1,2),
    sp.Rational(1,2), 2, 1, sp.Rational(1,4), 32
]
def exact(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return sp.Matrix([sp.Rational(float(x)) for x in a])
    return sp.Matrix([[sp.Rational(float(x)) for x in row] for row in a])

D = sp.diag(*scales)
A = D.inv() * exact(W["W"]) * D
b = D.inv() * exact(W["b"])
C = exact(W["V"]) * D
c = exact(W["c"])

expected = {
    0: ({10:1}, 0),
    1: ({1:1, 4:-68, 8:1}, 0),
    2: ({7:1, 2:-246, 19:1}, -245),
    3: ({21:136, 9:-1}, 0),
    4: ({1:1, 4:-68, 8:1}, -67),
    5: ({2:1, 22:1}, -1),
    6: ({20:1, 6:-488, 4:1}, -487),
    7: ({7:1, 2:-246, 19:1}, 0),
    8: ({0:1, 2:1}, -1),
    9: ({9:1, 21:-136}, 1),
    10: ({22:465, 17:-1}, 0),
    11: ({13:1}, 0),
    12: ({10:1}, 0),
    13: ({16:1}, 0),
    14: ({18:1, 14:-580, 15:1}, -579),
    15: ({6:1, 11:1}, -1),
    16: ({12:1}, 0),
    17: ({17:1, 22:-465}, 1),
    18: ({18:1, 14:-580, 15:1}, 0),
    19: ({3:1, 22:1}, -1),
    20: ({20:1, 6:-488, 4:1}, 0),
    21: ({9:1, 21:-136}, -133),
    22: ({17:1, 22:-465}, -462),
}
symbols = sp.Matrix(sp.symbols(" ".join(labels)))
for i, (coeffs, bias) in expected.items():
    assert b[i] == bias
    assert all(A[i,j] == coeffs.get(j,0) for j in range(23))
    print(f"{labels[i]}' = relu({(A*symbols+b)[i]})")
expected_C = sp.zeros(4,23)
for row, col, val in [(0,4,5),(1,6,4),(2,14,4),(3,5,5)]:
    expected_C[row,col] = val
assert C == expected_C and c == sp.Matrix([-2,2,0,1])
print("outputs:", list(C*symbols+c))

# Only test the supplied initial tensor against abstract invariant sets.
z0 = D.inv() * exact(W["h0"])
for a, u, P in [(9,21,136),(17,22,465)]:
    assert z0[a].is_Integer and z0[u].is_Integer
    assert (z0[u] == 0 and 0 <= z0[a] <= P-2) or (z0[a] == P-1 and z0[u] == 1)
for n, s, N in [(7,2,246),(1,4,68),(20,6,488),(18,14,580)]:
    assert z0[n].is_Integer and z0[s].is_Integer
    assert (z0[s] == 0 and 0 <= z0[n] < N) or (z0[n] == N and z0[s] == 1)
core = {9,21,17,22,7,2,1,4,20,6,18,14}
assert all(z0[i] == 0 for i in range(23) if i not in core)
print("normal_form_certificate: exact coefficients and initial invariant membership verified.")

with open("/work/structure.json", "w") as f:
    json.dump({"clock_periods":[136,465], "event_moduli":[246,68,488,580]}, f)
