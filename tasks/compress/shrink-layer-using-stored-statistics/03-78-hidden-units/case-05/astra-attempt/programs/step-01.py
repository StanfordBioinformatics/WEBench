# WHY: Inspect supplied weights and the linear systems that encode the Gaussian moments.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
A = np.asarray(W["W1"])
p = A.shape[1]
pairs = [(i,j) for i in range(p) for j in range(i,p)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i == j else 2) for i,j in pairs])
s = np.linalg.svd(Q, compute_uv=False)
print("mean-system condition:", np.linalg.cond(A))
print("covariance-system singular extremes, condition:", s[0], s[-1], s[0]/s[-1])
mu = np.linalg.lstsq(A, W["m1"]-W["b1"], rcond=None)[0]
coef = np.linalg.solve(Q, W["v1"])
Sigma = np.zeros((p,p))
for c, (i,j) in zip(coef,pairs):
    Sigma[i,j] = Sigma[j,i] = c
print("mu:", mu)
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mean residual:", np.linalg.norm(A@mu+W["b1"]-W["m1"]))
print("variance residual:", np.linalg.norm(Q@coef-W["v1"]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)
