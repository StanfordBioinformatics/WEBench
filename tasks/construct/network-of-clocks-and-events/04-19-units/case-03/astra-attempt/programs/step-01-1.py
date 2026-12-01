# WHY: Construct the weights directly from counter/divider identities and
# statically audit the artifact; this code does not execute the network.
import numpy as np
from pathlib import Path

H = 19
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Units:
# 0,1,2: C1 value, MAX, ZERO
# 3,4,5: C2 value, MAX, ZERO
# 6,7,8: C3 value, MAX, ZERO
# 9: A
# 10,11: G4 carry-coded residue, G4 pulse
# 12: B
# 13,14: G5 carry-coded residue, G5 pulse
# 15,16: G6 carry-coded residue, G6 pulse
# 17: D
# 18: E

def counter(x, mx, zero, modulus, initial):
    # x' = x + 1 - modulus * MAX
    W[x, x] = 1
    W[x, mx] = -modulus
    b[x] = 1

    # MAX' = relu(x' - (modulus - 2))
    W[mx, x] = 1
    W[mx, mx] = -modulus
    b[mx] = 3 - modulus

    # ZERO' = relu(1 - x')
    W[zero, x] = -1
    W[zero, mx] = modulus

    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

def delayed_and(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

def divider(state, pulse, event, modulus, initial):
    # The state is q + modulus*pulse, with q = cumulative count mod modulus.
    W[state, state] = 1
    W[state, event] = 1
    W[state, pulse] = -modulus

    W[pulse, state] = 1
    W[pulse, event] = 1
    W[pulse, pulse] = -modulus
    b[pulse] = -(modulus - 1)

    h0[state] = initial
    h0[pulse] = 0

counter(0, 1, 2, 11, 5)
counter(3, 4, 5, 6, 2)
counter(6, 7, 8, 10, 7)

delayed_and(9, 1, 4)          # A
divider(10, 11, 9, 7, 5)     # G4
delayed_and(12, 11, 8)        # B
divider(13, 14, 12, 8, 6)    # G5
divider(15, 16, 14, 7, 4)    # G6
delayed_and(17, 2, 5)         # D
delayed_and(18, 11, 7)        # E

V[0, 18] = 2
V[1, 16] = 1
V[2, 14] = 5
V[3, 17] = 4

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
expected_shapes = {
    "W": (19, 19), "b": (19,), "V": (4, 19),
    "c": (4,), "h0": (19,)
}
for name, a in tensors.items():
    assert a.shape == expected_shapes[name]
    assert a.dtype == np.dtype(np.float64)
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e12
    assert np.array_equal(a, np.rint(a))

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)

with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == set(expected_shapes)
    for name, original in tensors.items():
        assert np.array_equal(saved[name], original)

print("Construction/static audit passed.")
print("File: /work/answer.npz")
print("Shapes:", expected_shapes)
print("Largest absolute tensor entry:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("All entries are exact float64 integers. No network execution performed.")
