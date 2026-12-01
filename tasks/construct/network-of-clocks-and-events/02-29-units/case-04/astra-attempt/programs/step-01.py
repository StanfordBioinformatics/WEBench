# WHY: Construct weights directly from modular-counter identities and Boolean
# ReLU gates. This writes the network without executing its recurrence.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
W = np.zeros((29, 29), dtype=np.float64)
b = np.zeros(29, dtype=np.float64)
V = np.zeros((4, 29), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(29, dtype=np.float64)

# Counter block (z, r, p):
# q = z - m*r, z' = q+1, r' = relu(q+1-(m-1)),
# p' = relu(q+1-(m-2)).
# ZERO = r; MAX = p-2*r.
def clock(z, r, p, m, initial):
    for row in (z, r, p):
        W[row, z] = 1
        W[row, r] = -m
    b[z] = 1
    b[r] = 2-m
    b[p] = 3-m
    h0[z] = initial
    h0[r] = 0
    h0[p] = max(initial-(m-2), 0)

clock(0, 1, 2, 8, 5)       # C1
clock(3, 4, 5, 6, 2)       # C2
clock(6, 7, 8, 14, 13)     # C3

# A' = AND(ZERO_C1, MAX_C2)
W[9, 1] = 1
W[9, 5] = 1
W[9, 4] = -2
b[9] = -1

# Event divider (z, g), driven by Boolean unit u:
# q = z-m*g, z' = q+u, g' = relu(q+u-(m-1)).
def divider(z, g, u, m, initial):
    for row in (z, g):
        W[row, z] = 1
        W[row, g] = -m
        W[row, u] = 1
    b[g] = 1-m
    h0[z] = initial

divider(10, 11, 9, 6, 3)   # G4 driven by A

# B' = AND(G4, ZERO_C3)
W[12, 11] = 1
W[12, 7] = 1
b[12] = -1

divider(13, 14, 12, 7, 0)  # G5 driven by B
divider(15, 16, 14, 7, 1)  # G6 driven by G5

# D' = AND(MAX_C1, ZERO_C2)
W[17, 2] = 1
W[17, 1] = -2
W[17, 4] = 1
b[17] = -1

# E' = AND(G4, MAX_C3)
W[18, 11] = 1
W[18, 8] = 1
W[18, 7] = -2
b[18] = -1

V[0, 17] = 5
V[1, 14] = 3
V[2, 18] = 4
V[3, 16] = 2

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial.npy", h0[None, :])
print("Wrote /work/answer.npz and /work/initial.npy.")
print("Active units: 0–18. Padding: 19–28.")
print("Largest tensor-entry magnitude:",
      max(float(np.abs(a).max()) for a in (W, b, V, c, h0)))
