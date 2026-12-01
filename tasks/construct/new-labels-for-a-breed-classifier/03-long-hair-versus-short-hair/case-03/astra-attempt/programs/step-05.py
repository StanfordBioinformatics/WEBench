# WHY: Construct the final head by a weight-only spectral transformation, preserving the source biases' affine calibration.
import numpy as np
import json

D = np.load("/work/source_weights.npz")
A = np.asarray(D["fc2_w"], dtype=np.float64)
b = np.asarray(D["fc2_b"], dtype=np.float64)
long = np.array([1,5,9,10,12,13,14,15,17,19])
short = np.array([0,2,3,4,6,7,8,11,16,18])
y = -np.ones(20, dtype=np.float64)
y[long] = 1.0

C = A - A.mean(axis=0, keepdims=True)
K = C @ C.T
ridge = np.trace(K) / 19.0
alpha = np.linalg.solve(K + ridge*np.eye(20), y)
alpha -= alpha.mean()
alpha /= alpha[long].sum()

# Positive score favors class 0 (long-haired).
direction = alpha @ A
offset = float(alpha @ b)
new_w = np.stack([0.5*direction, -0.5*direction])
new_b = np.array([0.5*offset, -0.5*offset], dtype=np.float64)

assert new_w.shape == (2,128) and new_b.shape == (2,)
assert new_w.dtype == np.float64 and new_b.dtype == np.float64
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Regularization:", ridge)
print("Breed-combination coefficients:", alpha)
print("Coefficient sums, long / short:", alpha[long].sum(), alpha[short].sum())
print("All breed coefficients have the target sign:", bool(np.all(alpha*y > 0)))
print("Contrast norm and offset:", np.linalg.norm(direction), offset)
print("Cosine with unbalanced mean contrast:",
      float(direction @ (y@C)/(np.linalg.norm(direction)*np.linalg.norm(y@C))))
print("Saved /work/answer.npz")
with open("/work/design.json","w") as f:
    json.dump({"method":"regularized inverse-Gram breed contrast",
               "ridge":float(ridge), "coefficients":alpha.tolist(),
               "network_evaluations":0}, f, indent=2)
