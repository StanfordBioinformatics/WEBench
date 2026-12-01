# WHY: Construct fixed integer weights directly from the program's counter,
# event-divider, and conjunction identities. No network is run here.
import numpy as np

W = np.zeros((19, 19), dtype=np.float64)
b = np.zeros(19, dtype=np.float64)
V = np.zeros((4, 19), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(19, dtype=np.float64)

def counter(i, modulus, initial):
    # Units i, i+1, i+2 represent x, MAX, ZERO.
    W[i, i] = 1
    W[i, i+1] = -modulus
    b[i] = 1
    W[i+1, i] = 1
    W[i+1, i+1] = -modulus
    b[i+1] = 3 - modulus
    W[i+2, i+1] = 1
    h0[i] = initial
    h0[i+1] = int(initial == modulus - 1)
    h0[i+2] = int(initial == 0)

def conjunction(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

def divider(raw, pulse, event, modulus, initial_count):
    # q = raw - modulus*pulse; raw' = q+event.
    # pulse' is one exactly when q+event reaches modulus.
    for row in (raw, pulse):
        W[row, raw] = 1
        W[row, pulse] = -modulus
        W[row, event] = 1
    b[pulse] = 1 - modulus
    h0[raw] = initial_count % modulus

counter(0, 8, 5)
counter(3, 6, 2)
counter(6, 14, 13)
conjunction(9, 2, 4)       # A
divider(10, 11, 9, 6, 3)   # G4
conjunction(12, 11, 8)     # B
divider(13, 14, 12, 7, 0)  # G5
divider(15, 16, 14, 7, 1)  # G6
conjunction(17, 1, 5)      # D
conjunction(18, 11, 7)     # E

V[0, 17] = 5
V[1, 14] = 3
V[2, 18] = 4
V[3, 16] = 2

arrays = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 for a in arrays.values())
assert all(np.all(np.isfinite(a)) for a in arrays.values())
assert all(np.max(np.abs(a)) <= 1e12 for a in arrays.values())
np.savez("/work/answer.npz", **arrays)
print("Saved /work/answer.npz")
print("h0 =", h0.tolist())
print("Largest tensor-entry magnitude:",
      max(float(np.max(np.abs(a))) for a in arrays.values()))
