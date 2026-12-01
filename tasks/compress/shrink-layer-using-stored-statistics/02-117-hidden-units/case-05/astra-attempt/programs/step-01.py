# WHY: Inspect the supplied weight tensors and recover the Gaussian mean/covariance
# from their stated population-moment equations, without evaluating the network.
import numpy as np
from pathlib import Path

print("Keys:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})

A = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
Q = np.column_stack([A[:,i] * A[:,j] * (1 if i == j else 2) for i,j in pairs])
s, _, qrank, qsvals = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((12,12))
for a,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = a
print("Mean equation relative residual:",
      np.linalg.norm(A @ mu - (W["m1"] - W["b1"])) /
      np.linalg.norm(W["m1"] - W["b1"]))
print("Covariance equation rank, condition:", qrank, qsvals[0]/qsvals[-1])
print("Covariance equation relative residual:",
      np.linalg.norm(Q @ s - W["v1"]) / np.linalg.norm(W["v1"]))
print("Recovered mu:", mu)
print("Recovered Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
np.savez("/work/gaussian_law.npz", mu=mu, Sigma=Sigma)
