# WHY: LIVE-NORMALIZATION — exact positive rescaling of live weight coordinates;
# this transforms tensors only and does not evaluate a network.
import numpy as np

names = ["qa", "pa", "ra", "qb", "pb", "qc", "pc",
         "u", "qd", "pd", "qe", "pe", "v"]
idx = np.array([3, 1, 8, 14, 4, 5, 11, 17, 18, 7, 15, 2, 16])
s = np.array([8, 1, .25, 1, 1/32, 1/8, 1/32,
              .25, 1/32, 1/32, .5, 1, 16], dtype=np.float64)
dead = sorted(set(range(20)) - set(idx))
assert np.all(W["W"][np.ix_(idx, dead)] == 0)
assert np.all(W["V"][:, dead] == 0)

A = s[:, None] * W["W"][np.ix_(idx, idx)] / s[None, :]
B = s * W["b"][idx]
C = W["V"][:, idx] / s[None, :]
x0 = s * W["h0"][idx]

for i, name in enumerate(names):
    terms = [f"{A[i,j]:g}*{names[j]}" for j in range(len(names)) if A[i,j]]
    print(f"{name}' = relu({' + '.join(terms)} + {B[i]:g})")
print("Rescaled initial-state tensor:", dict(zip(names, x0.tolist())))
print("Rescaled output weights:\n", C)
print("Output bias:", W["c"])

np.savez("/work/live_normalization.npz", A=A, B=B, C=C,
         x0=x0, names=np.array(names), c=W["c"])
