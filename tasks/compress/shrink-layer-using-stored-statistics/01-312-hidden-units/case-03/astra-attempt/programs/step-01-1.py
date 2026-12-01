# WHY: Inspect the supplied weights and recover the input-law moments from their normalization identities.
import numpy as np

for name in ["W1", "b1", "m1", "v1", "g1", "be1", "W2", "b2", "m2", "v2", "g2", "be2", "rank", "gate"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()))

W1 = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(W1, W["m1"] - W["b1"], rcond=None)
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
A = np.column_stack([W1[:, i] * W1[:, j] * (1 if i == j else 2) for i, j in pairs])
coef, _, ident_rank, singular = np.linalg.lstsq(A, W["v1"], rcond=None)
Sigma = np.zeros((12, 12))
for c, (i, j) in zip(coef, pairs):
    Sigma[i, j] = Sigma[j, i] = c
print("mean-identity relative residual:",
      np.linalg.norm(W1 @ mu - (W["m1"] - W["b1"])) / np.linalg.norm(W["m1"] - W["b1"]))
print("variance-identity relative residual:",
      np.linalg.norm(A @ coef - W["v1"]) / np.linalg.norm(W["v1"]))
print("covariance identification rank and condition:", ident_rank, singular[0] / singular[-1])
print("mu:", mu)
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)
