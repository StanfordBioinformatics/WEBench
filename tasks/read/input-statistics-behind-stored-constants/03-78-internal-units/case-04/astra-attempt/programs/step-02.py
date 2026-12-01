# WHY: Solve the population-moment equations, bound sensitivity to their stated relative errors, and write the required answer.
import numpy as np

A = np.asarray(W["W1"], dtype=np.float64)
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0) for i, j in pairs])

P = np.linalg.pinv(A)
mu = np.asarray(P @ (W["m1"] - W["b1"]), dtype=np.float64)
s = np.linalg.solve(Q, W["v1"])
Sigma = np.zeros((12, 12), dtype=np.float64)
for value, (i, j) in zip(s, pairs):
    Sigma[i, j] = Sigma[j, i] = value

B = np.linalg.solve(Q, np.eye(78))
rel = 1e-9 / (1.0 - 1e-9)
r_mu = A @ mu + W["b1"] - W["m1"]
r_cov = Q @ s - W["v1"]
defect_mu = np.linalg.norm(np.eye(12) - P @ A, ord=np.inf)
defect_cov = np.linalg.norm(np.eye(78) - B @ Q, ord=np.inf)
mu_error_bound = np.max(np.abs(P) @ (rel * np.abs(W["m1"]) + np.abs(r_mu))) / (1.0 - defect_mu)
cov_error_bound = np.max(np.abs(B) @ (rel * np.abs(W["v1"]) + np.abs(r_cov))) / (1.0 - defect_cov)

print("Maximum first-moment residual:", np.max(np.abs(r_mu)))
print("Maximum first-variance residual:", np.max(np.abs(r_cov)))
print("Inverse defects:", defect_mu, defect_cov)
print("Estimated worst-case entrywise mean error:", mu_error_bound)
print("Estimated worst-case entrywise covariance error:", cov_error_bound)
print("Smallest covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
print("Change from initial covariance solve:", np.max(np.abs(Sigma - np.load("/work/initial.npz")["Sigma"])))

assert 10 * max(mu_error_bound, cov_error_bound) < 0.001
assert np.linalg.eigvalsh(Sigma)[0] > 0
assert np.isfinite(mu).all() and np.isfinite(Sigma).all()
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with exactly mu and Sigma, both float64.")
