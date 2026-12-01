# WHY: Recover Gaussian parameters from the supplied population moments by weight-only linear algebra.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})

A = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
T = np.column_stack([A[:,i]*A[:,j]*(1.0 if i==j else 2.0) for i,j in pairs])
q = np.linalg.solve(T, W["v1"])
Sigma = np.zeros((12,12))
for val, (i,j) in zip(q, pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("rank/gate:", W["rank"], W["gate"])
print("Moment-map condition numbers:", np.linalg.cond(A), np.linalg.cond(T))
print("Mean identity residual:", np.linalg.norm(A@mu+W["b1"]-W["m1"]))
print("Variance identity residual:", np.linalg.norm(np.einsum("ij,jk,ik->i", A,Sigma,A)-W["v1"]))
print("Recovered mu:", mu)
print("Recovered Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
np.savez("/work/gaussian_parameters.npz", mu=mu, Sigma=Sigma)
