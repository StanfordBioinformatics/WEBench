# WHY: Construct weights directly from exact counter and Boolean-gate recurrences; no network is run.
import numpy as np
import os

os.makedirs("/work", exist_ok=True)
W = np.zeros((24, 24), dtype=np.float64)
b = np.zeros(24, dtype=np.float64)
V = np.zeros((4, 24), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(24, dtype=np.float64)

# Clock blocks: (residue x, MAX flag, ZERO flag).
# x' = relu(x + 1 - m*MAX)
# MAX' = relu(x + 1 - m*MAX - (m-2))
# ZERO' = relu(m*MAX - x)
for start, modulus, initial in [(0, 7, 5), (3, 11, 1), (6, 12, 3)]:
    x, maximum, zero = start, start + 1, start + 2
    W[x, x], W[x, maximum], b[x] = 1, -modulus, 1
    W[maximum, x], W[maximum, maximum] = 1, -modulus
    b[maximum] = 3 - modulus
    W[zero, x], W[zero, maximum] = -1, modulus
    h0[x] = initial
    h0[maximum] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Delayed AND gates: A, B, D, E.
for dst, left, right in [(9, 1, 4), (12, 11, 8), (17, 2, 5), (18, 11, 7)]:
    W[dst, left] = 1
    W[dst, right] = 1
    b[dst] = -1

# Event blocks: z = (event count mod m) + m*G.
# z' = relu(z - m*G + input)
# G' = relu(z - m*G + input - (m-1))
for z, gate, source, modulus, seed in [
    (10, 11, 9, 7, 4),
    (13, 14, 12, 5, 2),
    (15, 16, 14, 5, 2),
]:
    for dst in [z, gate]:
        W[dst, z] = 1
        W[dst, gate] = -modulus
        W[dst, source] = 1
    b[gate] = -(modulus - 1)
    h0[z] = seed

V[0, 17] = 2
V[1, 18] = 4
V[2, 14] = 1
V[3, 16] = 4

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/start.npy", h0[None, :])
assert all(a.dtype == np.float64 for a in [W, b, V, c, h0])
assert all(np.isfinite(a).all() and np.abs(a).max() <= 1e12 for a in [W, b, V, c, h0])
print("Created /work/answer.npz with 19 active units and five zero units.")
print("h0:", h0.tolist())
