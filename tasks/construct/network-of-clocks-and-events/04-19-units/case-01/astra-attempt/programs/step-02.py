# WHY: Write an analytic, exact-integer construction without executing a network.
import numpy as np

W = np.zeros((19, 19), dtype=np.float64)
b = np.zeros(19, dtype=np.float64)
V = np.zeros((4, 19), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(19, dtype=np.float64)

# Period, first pulse, output coefficient: D, E, G5, G6.
specs = [(24, 12, 4), (2496, 1431, 5),
         (12480, 3160, 1), (87360, 40601, 2)]

for j, (period, first, coefficient) in enumerate(specs):
    r, p = 2*j, 2*j + 1
    # r' = relu(r + 1 - period*p)
    # p' = relu(r + 3 - period - period*p)
    W[r, r] = W[p, r] = 1
    W[r, p] = W[p, p] = -period
    b[r] = 1
    b[p] = 3 - period
    h0[r] = period - 1 - first
    V[j, p] = coefficient

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Wrote /work/answer.npz; no network execution performed.")
print("Maximum entry magnitude:",
      max(float(np.max(np.abs(a))) for a in (W, b, V, c, h0)))
