# WHY: Write the analytically designed 16-unit network; no network is executed here.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

# Indices:
# 0,1: C1 storage and wrap pulse
# 2,3: C2 storage and wrap pulse
# 4,5: C3 storage and wrap pulse
# 6: A
# 7,8: G4 counter storage and pulse
# 9: B
# 10,11: G5 counter storage and pulse
# 12,13: G6 counter storage and pulse
# 14: D
# 15: E

def counter(storage, pulse, modulus, initial, input_unit=None):
    W[storage, storage] = 1
    W[storage, pulse] = -modulus
    W[pulse] = W[storage]
    if input_unit is None:
        b[storage] = 1
        b[pulse] = 2 - modulus
    else:
        W[storage, input_unit] += 1
        W[pulse, input_unit] += 1
        b[pulse] = 1 - modulus
    h0[storage] = initial

counter(0, 1, 8, 5)
counter(2, 3, 6, 2)
counter(4, 5, 14, 13)
counter(7, 8, 6, 3, input_unit=6)
counter(10, 11, 7, 0, input_unit=9)
counter(12, 13, 7, 1, input_unit=11)

x1 = np.zeros(16, dtype=np.float64)
x2 = np.zeros(16, dtype=np.float64)
x3 = np.zeros(16, dtype=np.float64)
x1[0], x1[1] = 1, -8
x2[2], x2[3] = 1, -6
x3[4], x3[5] = 1, -14

# A' = relu(x2 - x1 - 4)
W[6] = x2 - x1
b[6] = -4

# B' = relu(G4 - x3)
W[9] = -x3
W[9, 8] += 1

# D' = relu(x1 - x2 - 6)
W[14] = x1 - x2
b[14] = -6

# E' = relu(G4 + x3 - 13)
W[15] = x3
W[15, 8] += 1
b[15] = -13

V[0, 14] = 5
V[1, 11] = 3
V[2, 15] = 4
V[3, 13] = 2

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 for a in tensors.values())
assert all(np.isfinite(a).all() for a in tensors.values())
assert all(np.equal(a, np.rint(a)).all() for a in tensors.values())
np.savez("/work/answer.npz", **tensors)
np.save("/work/start.npy", h0[None, :])

print("Shapes:", {k: a.shape for k, a in tensors.items()})
print("Maximum tensor-entry magnitude:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("h0:", h0.tolist())
