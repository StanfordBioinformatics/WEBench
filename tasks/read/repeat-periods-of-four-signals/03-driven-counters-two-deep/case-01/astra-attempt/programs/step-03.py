# WHY: Apply a positive diagonal coordinate change to the supplied arrays.
# This is weight algebra only, not evaluation of any recurrence.
import numpy as np
import sympy as sp

d = np.array([
    1/32, 1/2, 32, 1/8, 1, 1/4, 2, 16, 1/8, 16,
    2, 16, 1/8, 4, 16, 16, 1/8, 1/4, 16
], dtype=np.float64)

A = W["W"] * d[None, :] / d[:, None]
bb = W["b"] / d
vv = W["V"] * d[None, :]
initial = W["h0"] / d

assert np.all(A == np.round(A))
assert np.all(bb == np.round(bb))
assert np.all(initial == np.round(initial))

for i in range(19):
    terms = [(j, int(A[i, j])) for j in range(19) if A[i, j] != 0]
    print(f"z[{i}]': terms={terms}, bias={int(bb[i])}")
print("Normalized supplied initial state:", initial.astype(np.int64).tolist())
print("Normalized readouts:")
print(vv)
print("Readout biases:", W["c"])
print("Parameter factorizations:")
for n in (310, 606, 711, 348, 222, 642):
    print(n, sp.factorint(n))
