# WHY: Construct the final layer by the stated weight-only spectral transformation and breed aggregation.
import numpy as np

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)

groups = [[1,4], [0,2,3,5],
          [9,10,11,12,14,15,17,19],
          [6,7,8,13,16,18]]
Y = np.zeros((4,20), dtype=np.float64)
for k, ids in enumerate(groups):
    Y[k,ids] = 1.0
counts = Y.sum(axis=1)

Ac = A - A.mean(axis=0, keepdims=True)
small = np.argsort(np.linalg.norm(F, axis=1))[:8]
tau = float(A.shape[1] * np.var(Ac[:,small]))

U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
keep = s > 1e-12
U, s = U[:,keep], s[keep]
eigenvalues = s*s
shrink = np.maximum(1.0-tau/eigenvalues, 0.0)
B = ((Y@U) * (shrink/eigenvalues)) @ U.T

new_w = B @ A
new_b = B @ b + 0.5*np.log(counts)

# Remove a shared affine score; this does not change argmax.
new_w -= new_w.mean(axis=0, keepdims=True)
new_b -= new_b.mean()
new_w = np.ascontiguousarray(new_w, dtype=np.float64)
new_b = np.ascontiguousarray(new_b, dtype=np.float64)

assert new_w.shape == (4,128) and new_b.shape == (4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Saved /work/answer.npz")
print("Noise scale:", tau)
print("Retained spectral directions:", np.count_nonzero(shrink))
print("Output weight norms:", np.linalg.norm(new_w, axis=1))
print("Output biases:", new_b)
print("Maximum absolute entry:", max(np.abs(new_w).max(),np.abs(new_b).max()))
