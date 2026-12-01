# WHY: Inspect the supplied weights and the linear population-moment constraints.
import numpy as np
from scipy.linalg import null_space
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()))
A = np.asarray(W["W1"])
mu, *_ = np.linalg.lstsq(A, W["m1"]-W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.array([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs]).T
s = np.linalg.svd(D, compute_uv=False)
print("mean", mu)
print("mean residual", np.max(np.abs(A@mu + W["b1"] - W["m1"])))
print("W1 rank", np.linalg.matrix_rank(A), "variance constraint rank", np.linalg.matrix_rank(D))
print("variance singular values", s)
print("g1:", W["g1"])
print("be1:", W["be1"])
np.savez("/work/linear.npz", mu=mu, D=D, null=null_space(D),
         particular=np.linalg.lstsq(D,W["v1"],rcond=None)[0])
