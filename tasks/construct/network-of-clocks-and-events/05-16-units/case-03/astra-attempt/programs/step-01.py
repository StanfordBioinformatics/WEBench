# WHY: Write analytically derived clock weights, without running a network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

clocks = [(66, 29), (18480, 4255), (129360, 41216)]
for k, (period, first) in enumerate(clocks):
    x, z = 2*k, 2*k+1
    W[x, x] = W[z, x] = 1
    W[x, z] = W[z, z] = -period
    b[x], b[z] = 1, 3-period
    h0[x] = period-1-first

V[3, 1] = 4
V[2, 3] = 5
V[1, 5] = 1

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)

# Additional starting states exercise each clock's maximum and reset.
# These are chosen inputs, not computed network trajectories.
inputs = np.zeros((3, 16), dtype=np.float64)
inputs[0] = h0
for k, (period, _) in enumerate(clocks):
    inputs[1, 2*k] = period-2
    inputs[2, 2*k] = period-1
    inputs[2, 2*k+1] = 1
np.save("/work/execute_inputs.npy", inputs)

print("Wrote /work/answer.npz")
print("h0:", h0.tolist())
print("Maximum parameter magnitude:",
      max(np.max(np.abs(a)) for a in (W, b, V, c, h0)))
