# WHY: Save the unique moment solution and bound sensitivity to the stated constant errors.
import numpy as np
sol = np.load("/work/initial.npz")
mu = np.asarray(sol["mu"], dtype=np.float64)
Sigma = np.asarray(sol["Sigma"], dtype=np.float64)
A = W["W1"]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
theta = np.array([Sigma[i,j] for i,j in pairs])
eps = 1e-9 / (1 - 1e-9)
mean_error_bound = np.abs(np.linalg.pinv(A)) @ (
    eps*np.abs(W["m1"]) + np.abs(A@mu + W["b1"] - W["m1"]))
cov_error_bound = np.abs(np.linalg.pinv(Q)) @ (
    eps*np.abs(W["v1"]) + np.abs(Q@theta - W["v1"]))
print("Maximum mean sensitivity bound:", mean_error_bound.max())
print("Maximum covariance sensitivity bound:", cov_error_bound.max())
assert mean_error_bound.max() < 0.001
assert cov_error_bound.max() < 0.001
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma).min() > 0
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
