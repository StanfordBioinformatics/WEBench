# WHY: Construct weights directly from counter, event-divider, and Boolean-AND identities.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
H = 38
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Each triple stores (x, MAX, ZERO).
for start, modulus, initial in [(0, 11, 5), (3, 6, 2), (6, 10, 7)]:
    x, maximum, zero = start, start + 1, start + 2
    W[x, x] = 1
    W[x, maximum] = -modulus
    b[x] = 1

    W[maximum, x] = 1
    W[maximum, maximum] = -modulus
    b[maximum] = 3 - modulus

    W[zero, maximum] = 1

    h0[x] = initial
    h0[maximum] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Delayed Boolean conjunctions.
def conjunction(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

conjunction(9, 1, 4)    # A
conjunction(12, 11, 8)  # B
conjunction(17, 2, 5)   # D
conjunction(18, 11, 7)  # E

# Event divider: residue = q - modulus * pulse.
def divider(q, pulse, source, modulus, initial):
    for row in (q, pulse):
        W[row, q] = 1
        W[row, pulse] = -modulus
        W[row, source] = 1
    b[pulse] = -(modulus - 1)
    h0[q] = initial

divider(10, 11, 9, 7, 5)    # G4, driven by A
divider(13, 14, 12, 8, 6)   # G5, driven by B
divider(15, 16, 14, 7, 4)   # G6, driven by G5

V[0, 18] = 2
V[1, 16] = 1
V[2, 14] = 5
V[3, 17] = 4

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 for a in tensors.values())
assert all(np.isfinite(a).all() and np.abs(a).max() <= 1e12
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)
np.save("/work/initial.npy", h0[None, :])
print("Constructed /work/answer.npz: 19 active units, 19 zero-padding units.")
print("Largest tensor-entry magnitude:", max(np.abs(a).max() for a in tensors.values()))
