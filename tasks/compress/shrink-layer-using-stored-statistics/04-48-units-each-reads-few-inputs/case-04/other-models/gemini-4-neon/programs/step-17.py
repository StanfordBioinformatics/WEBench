# WHY: Generate a second independent batch of 8 draws from N(mu, Sigma) for a clean read-only EXECUTE confirmation pass.
import numpy as np

law = np.load("/work/law_params.npz")
mu, Sigma = law["mu"], law["Sigma"]

rng = np.random.default_rng(777)
X_ver2 = rng.multivariate_normal(mu, Sigma, size=8).astype(np.float64)
np.save("/work/verify_x2.npy", X_ver2)
dx = X_ver2 - mu[None, :]
ev, evec = np.linalg.eigh(Sigma)
z3 = np.sum(((dx @ evec[:, -3:]) / np.sqrt(ev[-3:])[None, :])**2, axis=1)
print("Saved /work/verify_x2.npy; ||top3_z||^2 per sample:", np.round(z3, 3))
