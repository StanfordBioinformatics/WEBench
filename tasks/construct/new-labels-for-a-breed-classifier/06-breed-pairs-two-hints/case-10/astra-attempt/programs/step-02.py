# WHY: Compare weight-only geometry of averaging and coordinatewise envelopes; no network is run.
import numpy as np
D = np.load("/work/head_weights.npz")
A, b, F, fb, pairs = (D[k] for k in ["fc2_w","fc2_b","fc1_w","fc1_b","pairs"])
M = A[pairs].mean(axis=1)
U = A[pairs].max(axis=1)
ub = b[pairs].max(axis=1)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("class | avg norm | max norm | avg mean | max mean | max positive count | envelope bias")
for c in range(10):
    print(c, np.linalg.norm(M[c]), np.linalg.norm(U[c]), M[c].mean(), U[c].mean(),
          (U[c]>0).sum(), ub[c])
print("fc1 row sums:")
print(F.sum(axis=1))
print("fc1 positive weight fractions:")
print((F>0).mean(axis=1))
print("fc2 centered singular values:")
print(np.linalg.svd(A-A.mean(axis=0),compute_uv=False))
print("Pair absolute-difference correlations:")
Q = np.abs(A[pairs[:,0]]-A[pairs[:,1]])
print(np.corrcoef(Q))
print("Mean pair max increments by hidden coordinate:")
print((U-M).mean(axis=0))
np.savez("/work/envelope.npz", new_fc2_w=U.astype(np.float64), new_fc2_b=ub.astype(np.float64))
