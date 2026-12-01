# WHY: Construct the binary head by a fixed weight-only nuisance-suppression formula and known class priors.
import numpy as np
import os

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
q = np.r_[np.full(6, 1.0/6), np.full(14, -1.0/14)]

# Block-centering extracts differences among breeds of the same species.
P = np.zeros((20, 20), dtype=np.float64)
P[:6, :6] = np.eye(6) - np.ones((6, 6))/6
P[6:, 6:] = np.eye(14) - np.ones((14, 14))/14
R = P @ A
v0 = q @ A

# Ridge strength is the mean squared nonzero within-species singular value.
lam = float(np.sum(R*R) / 18)
t = np.linalg.solve(R @ R.T + lam*np.eye(20), R @ v0)
alpha = q - P.T @ t
v = alpha @ A

# Preserve the original contrast's projection onto its species direction.
gain = float((v0 @ v0) / (v @ v0))
alpha *= gain
v = alpha @ A
bias = float(alpha @ b)

new_fc2_w = np.stack((0.5*v, -0.5*v)).astype(np.float64)
new_fc2_b = np.array([0.5*bias + np.log(6/20),
                     -0.5*bias + np.log(14/20)], dtype=np.float64)

assert abs(alpha.sum()) < 1e-12
assert np.allclose(v @ v0, v0 @ v0, rtol=1e-12, atol=1e-12)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b))) <= 1e6
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

print("ridge strength:", lam)
print("contrast cosine with unmodified mean contrast:",
      (v @ v0)/(np.linalg.norm(v)*np.linalg.norm(v0)))
print("contrast norm:", np.linalg.norm(v))
print("source-row coefficients:", alpha)
print("output biases:", new_fc2_b)
print("saved /work/answer.npz")
