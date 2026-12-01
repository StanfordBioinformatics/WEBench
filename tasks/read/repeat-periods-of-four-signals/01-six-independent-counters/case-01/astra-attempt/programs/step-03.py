# WHY: Verify an exact coordinate transformation of the weights into counter and AND-gate equations.
# This does not evaluate the recurrence at any state.
import numpy as np
import json
from fractions import Fraction

A, b, V, c, h0 = (W[k] for k in ("W", "b", "V", "c", "h0"))
modules = [
    ("A", 14, 0, 6, 8082, 1/8, 1/8, 1/8),
    ("B", 12, 4, 20, 3324, 1/8, 1/8, 1),
    ("C", 17, 5, 10, 5592, 32, 1/8, 1/2),
    ("D", 9, 11, 21, 5526, 1/8, 32, 8),
    ("E", 3, 13, 2, 2439, 16, 2, 1/32),
    ("F", 15, 22, 16, 3123, 1/16, 1/8, 32),
]
s = np.ones(23, dtype=np.float64)
labels = {}
for name, x, p, q, N, sx, sp, sq in modules:
    s[[x,p,q]] = [sx,sp,sq]
    labels.update({x: "x"+name, p: "p"+name, q: "q"+name})
gates = [
    (8, 8, (4,5), "gBC"),
    (18, 1/8, (6,8), "gABC"),
    (7, 1/8, (0,16), "gAF"),
    (19, 1, (13,21), "gED"),
    (1, 1/16, (2,22), "gEF"),
]
for i, scale, sources, label in gates:
    s[i] = scale
    labels[i] = label
An = A * s[np.newaxis,:] / s[:,np.newaxis]
bn = b / s
initial_coordinates = h0 / s

records = []
for name, x, p, q, N, sx, sp, sq in modules:
    for row, cx, cp, bias in ((x,1,-N,1), (p,1,-N,-(N-3)), (q,-1,N,0)):
        expected = np.zeros(23)
        expected[x], expected[p] = cx, cp
        assert np.array_equal(An[row], expected)
        assert bn[row] == bias
    phase = initial_coordinates[x]
    assert phase == int(phase) and 0 < phase < N-2
    assert initial_coordinates[p] == initial_coordinates[q] == 0
    records.append({"name":name, "N":N, "phase":int(phase)})
    print(name, "modulus =", N, "initial phase =", int(phase))

for i, scale, sources, label in gates:
    expected = np.zeros(23)
    expected[list(sources)] = 1
    assert np.array_equal(An[i], expected)
    assert bn[i] == -1
    assert initial_coordinates[i] == 0
    print(label, "= AND of", [labels[j] for j in sources], "with one-step delay")
print("Rescaled output readouts:")
for j in range(4):
    print(j, [(labels[int(i)], float((V*s)[j,i])) for i in np.flatnonzero(V[j])],
          "bias", float(c[j]))

with open("/work/counter_structure.json", "w") as f:
    json.dump(records, f)
print("All structural identities verified exactly.")
