# WHY: Save the recovered population law, verify submission constraints, and bound sensitivity to the stated moment precision.
import numpy as np
data = np.load("/work/first_moments.npz")
mu = np.array(data["mu"], dtype=np.float64)
Sigma = np.array(data["Sigma"], dtype=np.float64)
A = np.asarray(W["W1"])
B = data["B"]
relative_error = 1e-9 / (1 - 1e-9)
mu_bound = relative_error * np.max(np.abs(np.linalg.pinv(A)) @ np.abs(W["m1"]))
sigma_bound = relative_error * np.max(np.abs(np.linalg.pinv(B)) @ np.abs(W["v1"]))
assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.min(np.linalg.eigvalsh(Sigma)) > 0
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with exactly mu and Sigma, both float64.")
print("Moment-precision sensitivity bounds (excluding floating-point roundoff):")
print("mu maximum entry error:", mu_bound)
print("Sigma maximum entry error:", sigma_bound)
