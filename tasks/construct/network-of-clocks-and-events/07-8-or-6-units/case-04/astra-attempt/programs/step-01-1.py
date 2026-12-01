# WHY: Write the six-unit network from the stated exact integer clock design.
# This block does not execute a network.
import numpy as np

periods = (24, 7056, 49392)
first_events = (11, 6247, 41528)

W = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
V = np.zeros((4, 6), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)

for k, (period, first) in enumerate(zip(periods, first_events)):
    i = 2*k
    W[i:i+2, i:i+2] = [[1, -period], [1, -2]]
    b[i:i+2] = [1, 3-period]
    h0[i:i+2] = [period-1-first, 0]

V[0, 1] = 5
V[1, 3] = 3
V[3, 5] = 2

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Saved /work/answer.npz")
print("h0:", h0.tolist())
print("Largest coefficient magnitude:",
      max(np.abs(a).max() for a in (W, b, V, c, h0)))
