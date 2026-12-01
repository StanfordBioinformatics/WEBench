# WHY: Inspect weights and Gaussian moment constraints without evaluating any network inputs.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)))
A = np.asarray(W["W1"])
d = np.asarray(W["m1"]) - np.asarray(W["b1"])
mu, res, rank, s = np.linalg.lstsq(A, d, rcond=None)
print("mu:", mu, "residual", np.linalg.norm(A @ mu - d))
ii, jj = np.triu_indices(12)
Q = A[:, ii] * A[:, jj] * (1 + (ii != jj))
print("variance constraint rank", np.linalg.matrix_rank(Q))
print("constraint singular values", svdvals(Q))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
