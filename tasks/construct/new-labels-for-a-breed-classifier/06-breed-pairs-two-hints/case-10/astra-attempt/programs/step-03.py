# WHY: Write the analytic paired-breed envelope and certify coefficientwise dominance for all nonnegative h.
import numpy as np
pairs = [(14,16),(1,5),(13,18),(9,19),(8,12),
         (15,17),(0,3),(10,11),(2,7),(4,6)]
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_w = np.stack([np.maximum(A[i], A[j]) for i,j in pairs])
new_b = np.array([max(b[i], b[j]) for i,j in pairs], dtype=np.float64)
for c, (i,j) in enumerate(pairs):
    assert np.all(new_w[c] >= A[i]) and np.all(new_w[c] >= A[j])
    assert new_b[c] >= b[i] and new_b[c] >= b[j]
assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Weight range:", new_w.min(), new_w.max())
print("Bias range:", new_b.min(), new_b.max())
print("Certified: each merged score dominates both constituent source scores for every h >= 0.")
