# WHY: Recover Gaussian parameters from weight tensors and population constants,
# and validate analytic first moments without evaluating any network input.
import numpy as np
from scipy.special import ndtr

w = np.load("/work/source_weights.npz")
A = w["W1"]
mu, _, _, _ = np.linalg.lstsq(A, w["m1"] - w["b1"], rcond=None)

pairs = [(i, j) for i in range(12) for j in range(i, 12)]
T = np.column_stack([
    A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
    for i, j in pairs
])
s, _, _, _ = np.linalg.lstsq(T, w["v1"], rcond=None)
Sigma = np.zeros((12, 12))
for val, (i, j) in zip(s, pairs):
    Sigma[i, j] = Sigma[j, i] = val

var = np.einsum("ij,jk,ik->i", A, Sigma, A)
scale = np.abs(w["g1"]) * np.sqrt(var / w["v1"])
center = w["be1"]  # Population normalisation removes the input mean.
alpha = center / scale
phi = np.exp(-alpha**2 / 2.0) / np.sqrt(2.0 * np.pi)
hidden_mean = scale * phi + center * ndtr(alpha)
pre_cov = A @ Sigma @ A.T
corr = pre_cov / np.sqrt(var[:, None] * var[None, :])
corr *= np.sign(w["g1"])[:, None] * np.sign(w["g1"])[None, :]
np.fill_diagonal(corr, 1.0)

print("mean equation residual:", np.max(np.abs(A @ mu + w["b1"] - w["m1"])))
print("variance equation relative residual:", np.max(np.abs(var - w["v1"]) / w["v1"]))
print("covariance equation condition number:", np.linalg.cond(T))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("off-diagonal correlation range:", corr[np.triu_indices(117, 1)].min(),
      corr[np.triu_indices(117, 1)].max())
print("m2 analytic consistency, maximum absolute error:",
      np.max(np.abs(w["W2"] @ hidden_mean + w["b2"] - w["m2"])))
np.savez("/work/gaussian_moments.npz", mu=mu, Sigma=Sigma, scale=scale,
         center=center, alpha=alpha, hidden_mean=hidden_mean, corr=corr)
