# WHY: Solve the identifiable moment equations, bound error from the supplied constants, and write the required answer.
import numpy as np
W = np.load("/work/weights.npz")
A = W["W1"]
d = A.shape[1]
ii, jj = np.triu_indices(d)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)

P = np.linalg.pinv(A)
mu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)[0]
q = np.linalg.solve(Q, W["v1"])
Sigma = np.zeros((d, d), dtype=np.float64)
Sigma[ii, jj] = q
Sigma[jj, ii] = q

eps = 1e-9
mu_bound = np.abs(P) @ (eps * np.abs(W["m1"]) / (1 - eps))
Qinv = np.linalg.solve(Q, np.eye(Q.shape[0]))
sigma_bound = np.abs(Qinv) @ (eps * np.abs(W["v1"]) / (1 - eps))

print("Maximum mean error bound from moment uncertainty:", np.max(mu_bound))
print("Maximum covariance-entry error bound from moment uncertainty:", np.max(sigma_bound))
print("Mean-equation maximum residual:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("Variance-equation maximum residual:", np.max(np.abs(Q @ q - W["v1"])))
print("Difference from initial least-squares covariance:", np.max(np.abs(q - np.load("/work/linear_analysis.npz")["q"])))
print("Covariance minimum eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
print("Mean:", mu)
print("Covariance:\n", Sigma)
assert np.max(mu_bound) < 0.001
assert np.max(sigma_bound) < 0.001
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.linalg.eigvalsh(Sigma)[0] > 0
np.savez("/work/answer.npz", mu=mu.astype(np.float64), Sigma=Sigma)
print("Saved /work/answer.npz")
