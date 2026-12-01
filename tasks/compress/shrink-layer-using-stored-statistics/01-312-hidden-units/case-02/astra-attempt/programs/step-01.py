# WHY: Inspect the supplied weights and recover Gaussian parameters from the
# exact linear mean/variance identities, without evaluating any network inputs.
import numpy as np

for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()))
A = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)

d = A.shape[1]
pairs = [(i, j) for i in range(d) for j in range(i, d)]
design = np.column_stack([
    A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
    for i, j in pairs
])
coeff, _, rk, sv = np.linalg.lstsq(design, W["v1"], rcond=None)
Sigma = np.zeros((d, d))
for t, (i, j) in zip(coeff, pairs):
    Sigma[i, j] = Sigma[j, i] = t

print("rank, gate:", W["rank"], W["gate"])
print("mean identity relative residual:",
      np.linalg.norm(A @ mu - (W["m1"]-W["b1"])) /
      max(np.linalg.norm(W["m1"]-W["b1"]), 1e-300))
print("variance identity relative residual:",
      np.linalg.norm(design @ coeff-W["v1"]) / np.linalg.norm(W["v1"]))
print("variance design rank and condition:", rk, sv[0]/sv[-1])
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
np.savez("/work/gaussian_law.npz", mu=mu, Sigma=Sigma)
