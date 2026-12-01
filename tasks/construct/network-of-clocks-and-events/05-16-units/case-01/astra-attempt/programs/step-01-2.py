# WHY: Write weights directly from analytically derived event periods and phases.
# This constructs the network without executing it or fitting any examples.
import numpy as np
import os

os.makedirs("/work", exist_ok=True)
periods = [24, 2496, 12480, 87360]
phases = [12, 1431, 3160, 40601]

W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

for j, (period, phase) in enumerate(zip(periods, phases)):
    x, q = 2*j, 2*j+1
    W[x, x] = 1
    W[x, q] = period
    b[x] = -1
    W[q, x] = -1
    W[q, q] = -period
    b[q] = 2
    h0[x] = phase
    V[j, q] = [4, 5, 1, 2][j]

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/inputs.npy", h0[None, :])
print("Saved /work/answer.npz")
print("h0:", h0.tolist())
