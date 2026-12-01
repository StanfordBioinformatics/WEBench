# WHY: Inspect the supplied weight tensors and the conditioning of the equations
# that determine the input Gaussian covariance; no network inputs are evaluated.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
A = np.asarray(W["W1"])
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
qs = np.linalg.svd(Q, compute_uv=False)
print("covariance equation rank:", np.linalg.matrix_rank(Q))
print("covariance equation singular range:", qs[0], qs[-1])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
