# WHY: Compute least-squares relations between supplied weight tensors only.
# Folded batch normalization suggests b ≈ shared_beta - sum(kernel)*input_mean.
# This is an uncertain normalization-based diagnostic, not a network evaluation.
import numpy as np
d = np.load("/work/source_arrays.npz")
w = d["conv1_w"]
S = w.sum(axis=(2,3))
b = d["conv1_b"]
X = np.column_stack((-S, np.ones(32)))
theta, _, _, _ = np.linalg.lstsq(X,b,rcond=None)
residual = b-X@theta
print("normalization-based standardized mean estimate", theta[:3])
print("corresponding RGB mean", .5+.25*theta[:3])
print("shared beta estimate",theta[3])
print("bias residual rms",np.sqrt(np.mean(residual**2)))
print("mean estimate standard errors",
      np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(residual**2)/28)[:3])
print("kernel-sum singular values",np.linalg.svd(S,compute_uv=False))
