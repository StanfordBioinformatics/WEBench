# WHY: Construct the stated integer-clock design without executing a network.
import numpy as np

W = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
V = np.zeros((4, 6), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)

for k, (P, first) in enumerate([(24, 11), (7056, 6247), (49392, 41528)]):
    i = 2*k
    W[i:i+2, i:i+2] = [[1, -P], [1, -2]]
    b[i:i+2] = [1, 3-P]
    h0[i:i+2] = [P-1-first, 0]

V[0, 1] = 5
V[1, 3] = 3
V[3, 5] = 2

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Saved /work/answer.npz; h0 =", h0.tolist())
