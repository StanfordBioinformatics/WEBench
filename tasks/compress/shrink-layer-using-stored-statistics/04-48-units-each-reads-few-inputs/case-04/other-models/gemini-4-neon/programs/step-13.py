# WHY: Generate 8 i.i.d. draws from the recovered N(mu, Sigma) to run a read-only end-to-end verification of /work/answer.npz via EXECUTE.
import numpy as np

law = np.load("/work/law_params.npz")
mu = law["mu"]
Sigma = law["Sigma"]

rng = np.random.default_rng(2026)
X_ver = rng.multivariate_normal(mu, Sigma, size=8).astype(np.float64)
np.save("/work/verify_x.npy", X_ver)
print("Saved /work/verify_x.npy with shape:", X_ver.shape, "max_abs:", np.max(np.abs(X_ver)))
