# WHY: Inspect the supplied constants and the rank of the linear mean/variance equations.
import numpy as np
from scipy.linalg import svd

A = W["W1"]
mu, _, rank, s = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
ii, jj = np.triu_indices(12)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)[None, :]
sq = np.linalg.svd(Q, compute_uv=False)

print("W1 rank and singular values:", rank, s)
print("mu:", mu)
print("mean-equation max residual:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("variance-equation rank:", np.linalg.matrix_rank(Q), "shape:", Q.shape)
print("variance singular-value range:", sq.min(), sq.max())
for name in ["v1", "g1", "be1", "m2", "v2"]:
    a = W[name]
    print(name, "min/max/norm:", a.min(), a.max(), np.linalg.norm(a))
print("g1:", W["g1"])
print("be1:", W["be1"])
np.savez("/work/linear_setup.npz", mu=mu, Q=Q, ii=ii, jj=jj)
