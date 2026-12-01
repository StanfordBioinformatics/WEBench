# WHY: Write the analytically derived periodic-counter network without running it.
import numpy as np

schedules = [(66, 29), (18480, 4255), (129360, 41216)]
W = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)

for block, (period, first) in enumerate(schedules):
    i = 2 * block
    W[i, i] = W[i+1, i] = 1
    W[i, i+1] = W[i+1, i+1] = -period
    b[i] = 1
    b[i+1] = 3 - period
    h0[i] = period - 1 - first

V = np.zeros((4, 6), dtype=np.float64)
V[1, 5] = 1
V[2, 3] = 5
V[3, 1] = 4
c = np.array([1, 0, 2, 2], dtype=np.float64)

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Schedules:", schedules)
print("h0:", h0.tolist())
print("Saved /work/answer.npz")
