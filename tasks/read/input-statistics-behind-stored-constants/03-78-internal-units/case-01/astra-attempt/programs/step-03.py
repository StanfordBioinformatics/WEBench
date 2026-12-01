# WHY: Recover Sigma from the full-rank linear variance equations and bound uncertainty from the stated moment accuracy.
import numpy as np

D = np.load("/work/linear_analysis.npz")
A, B, mu = D["A"], D["B"], D["mu"]
v1 = np.asarray(W["v1"])
coeff = np.linalg.solve(A, v1)
Sigma = np.einsum("k,kij->ij", coeff, B)
Sigma = (Sigma + Sigma.T)/2

eps = 1e-9
Ainv = np.linalg.solve(A, np.eye(78))
coeff_bound = np.abs(Ainv) @ (eps/(1-eps)*np.abs(v1))
Sigma_bound = np.einsum("k,kij->ij", coeff_bound, np.abs(B))
mu_bound = np.abs(np.linalg.pinv(W["W1"])) @ (eps/(1-eps)*np.abs(W["m1"]))

print("Sigma:")
print(Sigma)
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Maximum first-moment residual:",
      np.max(np.abs(W["W1"]@mu + W["b1"] - W["m1"])))
print("Maximum variance residual:",
      np.max(np.abs(np.einsum("ni,ij,nj->n", W["W1"], Sigma, W["W1"]) - v1)))
print("Maximum entrywise uncertainty from moment accuracy:")
print("mu:", np.max(mu_bound), "Sigma:", np.max(Sigma_bound))
print("Covariance system condition number:", np.linalg.cond(A))

assert np.linalg.eigvalsh(Sigma).min() > 0
assert np.max(Sigma_bound) < 0.0009
assert np.max(mu_bound) < 0.0009
assert np.isfinite(mu).all() and np.isfinite(Sigma).all()
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
np.savez("/work/answer.npz",
         mu=np.asarray(mu, dtype=np.float64),
         Sigma=np.asarray(Sigma, dtype=np.float64))
