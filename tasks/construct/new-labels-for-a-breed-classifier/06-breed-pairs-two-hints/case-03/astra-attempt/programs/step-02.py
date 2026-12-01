# WHY: Construct and certify pairwise affine upper envelopes using only source weights.
import numpy as np

pairs = np.array([
    [16,18], [1,5], [14,19], [6,7], [2,3],
    [8,11], [12,13], [0,4], [15,17], [9,10]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
new_fc2_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]])

assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
for member in range(2):
    assert np.all(new_fc2_w >= A[pairs[:,member]])
    assert np.all(new_fc2_b >= b[pairs[:,member]])
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w.astype(np.float64),
         new_fc2_b=new_fc2_b.astype(np.float64))

print("Written /work/answer.npz")
print("Certified: each merged logit dominates both member logits for every h >= 0.")
print("Maximum absolute entries:", np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max())
print("Output row norms:", np.round(np.linalg.norm(new_fc2_w, axis=1), 6))
