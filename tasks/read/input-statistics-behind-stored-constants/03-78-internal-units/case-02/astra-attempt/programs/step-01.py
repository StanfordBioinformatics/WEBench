# WHY: Diagnose the linear moment equations without evaluating the network on inputs.
import numpy as np
from scipy.linalg import svdvals

print("Arrays:", sorted(W.keys()))
A = np.asarray(W["W1"])
mu, _, rank_mu, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
ij = np.triu_indices(12)
Q = A[:, ij[0]] * A[:, ij[1]]
Q[:, ij[0] != ij[1]] *= 2.0
sv = svdvals(Q)
c, _, rank_cov, _ = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((12,12))
Sigma[ij] = c
Sigma[(ij[1],ij[0])] = c
print("Mean rank, residual:", rank_mu, np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("mu:", mu)
print("Covariance equation singular values:", sv)
print("Covariance rank, residual:", rank_cov, np.max(np.abs(Q @ c - W["v1"])))
print("Covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("First-layer scales / offsets ranges:",
      (np.min(W["g1"]), np.max(W["g1"])),
      (np.min(W["be1"]), np.max(W["be1"])))
np.savez("/work/linear_moments.npz", mu=mu, Sigma=Sigma, Q=Q, ij=np.array(ij))
