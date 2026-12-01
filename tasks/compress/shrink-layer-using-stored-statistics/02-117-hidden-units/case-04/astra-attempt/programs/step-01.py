# WHY: Inspect supplied weights and recover Gaussian parameters from population-moment equations.
import numpy as np
from pathlib import Path

print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})

A = np.asarray(W["W1"])
mu, _, _, sv_mu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
T = np.column_stack([A[:,i]*A[:,j]*(1 if i == j else 2) for i,j in pairs])
s, _, rk, sv = np.linalg.lstsq(T, W["v1"], rcond=None)
Sigma = np.zeros((12,12))
for val,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("moment design rank/condition:", rk, sv[0]/sv[-1])
print("mean relative residual:", np.linalg.norm(A@mu + W["b1"]-W["m1"])/np.linalg.norm(W["m1"]))
print("variance relative residual:", np.linalg.norm(T@s-W["v1"])/np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("g2 zeros:", np.sum(W["g2"] == 0))
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)
