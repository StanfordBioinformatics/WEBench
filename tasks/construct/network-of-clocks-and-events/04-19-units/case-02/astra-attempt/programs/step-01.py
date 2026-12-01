# WHY: Construct weights directly from exact clock, event-divider, and gate recurrences; no network is run.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
mat = np.zeros((19, 19), dtype=np.float64)
bias = np.zeros(19, dtype=np.float64)
out = np.zeros((4, 19), dtype=np.float64)
constant = np.array([1, 3, 3, 1], dtype=np.float64)
initial = np.zeros(19, dtype=np.float64)

# Units (x, MAX): C1=(0,1), C2=(2,3), C3=(4,5).
# x' = x+1-m*MAX; MAX' = ReLU(x+1-m*MAX-(m-2)).
for x, flag, modulus, offset in [(0, 1, 8, 6), (2, 3, 11, 3), (4, 5, 9, 3)]:
    mat[x, x] = 1
    mat[x, flag] = -modulus
    bias[x] = 1
    mat[flag, x] = 1
    mat[flag, flag] = -modulus
    bias[flag] = 3 - modulus
    initial[x] = offset
    initial[flag] = int(offset == modulus - 1)

# A'=ReLU(MAX_C2-x_C1).
mat[6, 3] = 1
mat[6, 0] = -1

# Event dividers: (r, pulse, input, modulus, initial count).
# G4=(7,8), G5=(10,11), G6=(12,13).
for r, pulse, inp, modulus, offset in [
    (7, 8, 6, 7, 1),
    (10, 11, 9, 5, 1),
    (12, 13, 11, 6, 0),
]:
    for row in (r, pulse):
        mat[row, r] = 1
        mat[row, inp] = 1
        mat[row, pulse] = -modulus
    bias[pulse] = 1 - modulus
    initial[r] = offset

# B'=ReLU(G4+MAX_C3-1).
mat[9, 8] = 1
mat[9, 5] = 1
bias[9] = -1

# D'=ReLU(MAX_C1-x_C2).
mat[14, 1] = 1
mat[14, 2] = -1

# E'=ReLU(G4-x_C3).
mat[15, 8] = 1
mat[15, 4] = -1

out[0, 14] = 4
out[1, 13] = 3
out[2, 15] = 5
out[3, 11] = 5

np.savez("/work/answer.npz", W=mat, b=bias, V=out, c=constant, h0=initial)
print("Saved /work/answer.npz")
print("h0:", initial.tolist())
print("Maximum absolute tensor entry:",
      max(np.max(np.abs(a)) for a in (mat, bias, out, constant, initial)))
