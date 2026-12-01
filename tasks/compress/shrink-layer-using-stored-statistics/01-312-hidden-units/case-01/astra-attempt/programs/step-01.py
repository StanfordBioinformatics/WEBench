# WHY: Inspect the supplied weights and reconstruct the Gaussian mean and covariance from first-layer population normalization constants.
import numpy as np
from pathlib import Path

print("W type:", type(W))
for name in ["W1","b1","m1","v1","g1","be1","W2","b2","m2","v2","g2","be2","rank","gate"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", float(np.min(a)), float(np.max(a)),
          "norm", float(np.linalg.norm(a)))

A = np.asarray(W["W1"])
mu, *_ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
s, residuals, rank, sv = np.linalg.lstsq(D, W["v1"], rcond=None)
Sigma = np.zeros((12,12))
for value,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = value
print("mean residual:", np.linalg.norm(A@mu + W["b1"] - W["m1"]))
print("covariance design rank/condition:", rank, sv[0]/sv[-1])
print("variance relative residual:", np.linalg.norm(D@s-W["v1"])/np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("g1 quantiles:", np.quantile(W["g1"], [0,.1,.5,.9,1]))
print("be1 quantiles:", np.quantile(W["be1"], [0,.1,.5,.9,1]))
np.savez("/work/recovered_law.npz", mu=mu, Sigma=Sigma)
