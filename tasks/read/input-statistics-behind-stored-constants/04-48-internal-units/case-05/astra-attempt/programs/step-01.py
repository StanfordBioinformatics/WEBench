# WHY: Inspect supplied constants and the rank of the linear Gaussian moment equations.
import numpy as np
print("arrays", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
A = W["W1"]
mu, _, rank, s = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
print("mu", mu)
print("mean rank", rank, "residual", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
ii, jj = np.triu_indices(12)
D = A[:, ii] * A[:, jj] * np.where(ii == jj, 1., 2.)
print("variance equation rank", np.linalg.matrix_rank(D))
print("g1", W["g1"])
print("be1", W["be1"])
np.savez("/work/moment_setup.npz", mu=mu, D=D, ii=ii, jj=jj)
