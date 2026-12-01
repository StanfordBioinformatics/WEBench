# WHY: Write weights directly from modular-counter and event-divider recurrences;
# this block does not execute the network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
W = np.zeros((24, 24), dtype=np.float64)
b = np.zeros(24, dtype=np.float64)
V = np.zeros((4, 24), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(24, dtype=np.float64)

# Clock block (x, MAX, ZERO):
# x' = x + 1 - m*MAX
# MAX' = relu(x - m*MAX - (m-3))
# ZERO' = MAX
for start, modulus, initial in [(0, 8, 6), (3, 11, 3), (6, 9, 3)]:
    x, mx, zero = start, start + 1, start + 2
    W[x, x], W[x, mx], b[x] = 1, -modulus, 1
    W[mx, x], W[mx, mx], b[mx] = 1, -modulus, -(modulus - 3)
    W[zero, mx] = 1
    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Delayed conjunctions.
for dest, left, right in [
    (9, 2, 4),    # A = previous ZERO_C1 AND MAX_C2
    (12, 11, 7),  # B = previous G4 AND MAX_C3
    (17, 1, 5),   # D = previous MAX_C1 AND ZERO_C2
    (18, 11, 8),  # E = previous G4 AND ZERO_C3
]:
    W[dest, left] = W[dest, right] = 1
    b[dest] = -1

# Event divider (r, g), driven by a:
# r' = r + a - k*g
# g' = relu(r + a - k*g - (k-1))
# The transient value r=k marks a crossing; it wraps on the next update.
for r, g, a, k, initial in [
    (10, 11, 9, 7, 1),    # G4
    (13, 14, 12, 5, 1),   # G5
    (15, 16, 14, 6, 0),   # G6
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
print("Shapes:", {name: array.shape for name, array in tensors.items()})
print("Maximum coefficient magnitude:",
      max(float(np.max(np.abs(array))) for array in tensors.values()))
print("Initial state:", h0.tolist())
