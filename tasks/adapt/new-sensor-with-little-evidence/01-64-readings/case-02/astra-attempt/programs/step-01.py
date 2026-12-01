# WHY: Inspect the supplied arrays and compute source/deployment summary statistics.
import numpy as np
from pathlib import Path

print("Arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3", "planes", "deploy_x"]
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in names})
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
np.savez("/work/moments.npz", C=C, mean=m, cov=S, n=np.array(len(X)))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes:", W["planes"])
print("mu:", mu)
print("deployment mean:", m)
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("S eigenvalues:", np.linalg.eigvalsh(S))
print("C:\n", C)
print("S:\n", S)
for k in ["W1", "b1", "W2", "b2", "W3", "b3"]:
    a = np.asarray(W[k])
    print(k, "norm", np.linalg.norm(a), "min/max", a.min(), a.max())
