# WHY: Construct the final affine species readout from source-head weights only.
import numpy as np
z = np.load("/work/source_head.npz")
A = z["A"]
b = z["b"]

# Species contrast and within-species centering.
t = np.r_[np.full(8, 1.0/8), np.full(12, -1.0/12)]
C = np.eye(20, dtype=np.float64)
C[:8, :8] -= 1.0/8
C[8:, 8:] -= 1.0/12
R = C @ A
v = A.T @ t

# Isotropic regularization at the mean nonzero within-species scatter eigenvalue.
lam = float(np.sum(R*R) / 18.0)
alpha = t - C @ np.linalg.solve(
    R @ R.T + lam*np.eye(20), R @ v
)
q = A.T @ alpha

# Preserve the original contrast's gain along the species-mean difference.
gain = float((v @ v) / (q @ v))
alpha *= gain
q = A.T @ alpha
delta = float(alpha @ b + np.log(8.0/12.0))

new_fc2_w = np.stack((0.5*q, -0.5*q)).astype(np.float64)
new_fc2_b = np.array([0.5*delta, -0.5*delta], dtype=np.float64)
assert new_fc2_w.shape == (2,128)
assert new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

print("regularization", lam, "gain", gain)
print("contrast norm", np.linalg.norm(q),
      "cosine with original", q@v/(np.linalg.norm(q)*np.linalg.norm(v)))
print("contrast bias", delta)
print("breed coefficients", np.round(alpha, 5))
print("centered breed-row inner products",
      np.round((A-A.mean(axis=0))@q, 5))
print("saved /work/answer.npz")
