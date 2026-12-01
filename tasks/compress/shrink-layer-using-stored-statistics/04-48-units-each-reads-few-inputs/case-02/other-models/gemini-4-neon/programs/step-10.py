# WHY: Sample 4 batches of 8 inputs from the recovered Gaussian law N(mu, Sigma_sol) for end-to-end verification via EXECUTE (no network evaluation in Python).
import numpy as np

law = np.load("/work/recovered_law.npz")
mu = law["mu"]
Sigma = law["Sigma"]

rng = np.random.default_rng(2026)
for k in range(4):
    X = rng.multivariate_normal(mu, Sigma, size=8).astype(np.float64)
    np.save(f"/work/verify_x{k}.npy", X)
    print(f"Saved /work/verify_x{k}.npy: shape={X.shape}, max_abs={np.max(np.abs(X)):.4f}")
