# WHY: Construct exact integer weights from counter and event-divider equations,
# without executing the network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
W = np.zeros((24, 24), dtype=np.float64)
b = np.zeros(24, dtype=np.float64)
V = np.zeros((4, 24), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(24, dtype=np.float64)

# Clock blocks: (x, MAX, ZERO).
for start, modulus, initial in [(0, 8, 6), (3, 11, 3), (6, 9, 3)]:
    x, mx, zero = start, start + 1, start + 2
    W[x, x], W[x, mx], b[x] = 1, -modulus, 1
    W[mx, x], W[mx, mx], b[mx] = 1, -modulus, -(modulus - 3)
    W[zero, mx] = 1
    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Delayed AND gates: A, B, D, E.
for dest, left, right in [
    (9, 2, 4),
    (12, 11, 7),
    (17, 1, 5),
    (18, 11, 8),
]:
    W[dest, left] = W[dest, right] = 1
    b[dest] = -1

# Event divider: r' = r+a-k*g; g' = relu(r+a-k*g-(k-1)).
for r, g, a, k, initial in [
    (10, 11, 9, 7, 1),
    (13, 14, 12, 5, 1),
    (15, 16, 14, 6, 0),
]:
    for dest in (r, g):
        W[dest, r] = 1
        W[dest, a] = 1
        W[dest, g] = -k
    b[g] = -(k - 1)
    h0[r] = initial

V[0, 17] = 4
V[1, 16] = 3
V[2, 18] = 5
V[3, 14] = 5

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
np.savez("/work/answer.npz", **tensors)
np.save("/work/start.npy", h0[None, :])
print("Saved /work/answer.npz")
print("Shapes:", {name: a.shape for name, a in tensors.items()})
print("Maximum entry magnitude:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Initial state:", h0.tolist())
