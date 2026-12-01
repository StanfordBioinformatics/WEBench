# WHY: Construct weights directly from the modular-counter invariant and Boolean formulas; no network is run.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

# Indices:
# 0,1: C1 raw residue and carry
# 2,3: C2 raw residue and carry
# 4,5: C3 raw residue and carry
# 6: A
# 7,8: G4 counter raw residue and G4
# 9: B
# 10,11: G5 counter raw residue and G5
# 12,13: G6 counter raw residue and G6
# 14: D
# 15: E

def counter_pair(raw, carry, modulus, initial, trigger=None):
    W[raw, raw] = W[carry, raw] = 1
    W[raw, carry] = W[carry, carry] = -modulus
    if trigger is None:
        b[raw] = 1
        b[carry] = 2 - modulus
    else:
        W[raw, trigger] = W[carry, trigger] = 1
        b[carry] = 1 - modulus
    h0[raw] = initial

counter_pair(0, 1, 7, 5)
counter_pair(2, 3, 11, 1)
counter_pair(4, 5, 12, 3)
counter_pair(7, 8, 7, 4, trigger=6)
counter_pair(10, 11, 5, 2, trigger=9)
counter_pair(12, 13, 5, 2, trigger=11)

# Linear decoders for the three base residues.
x1 = np.zeros(16, dtype=np.float64)
x2 = np.zeros(16, dtype=np.float64)
x3 = np.zeros(16, dtype=np.float64)
x1[0], x1[1] = 1, -7
x2[2], x2[3] = 1, -11
x3[4], x3[5] = 1, -12

# A' = relu(x1 + x2 - 15).
W[6] = x1 + x2
b[6] = -15

# B' = relu(G4 - x3).
W[9] = -x3
W[9, 8] = 1

# D' = relu(1 - x1 - x2).
W[14] = -x1 - x2
b[14] = 1

# E' = relu(G4 + x3 - 11).
W[15] = x3
W[15, 8] = 1
b[15] = -11

V[0, 14] = 2
V[1, 15] = 4
V[2, 11] = 1
V[3, 13] = 4

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
np.savez("/work/answer.npz", **tensors)
np.save("/work/initial_states.npy", h0[None, :])

print("Saved /work/answer.npz")
print("Shapes:", {k: v.shape for k, v in tensors.items()})
print("All float64:", all(v.dtype == np.float64 for v in tensors.values()))
print("Maximum absolute tensor entry:", max(np.abs(v).max() for v in tensors.values()))
print("Initial state:", h0.tolist())
