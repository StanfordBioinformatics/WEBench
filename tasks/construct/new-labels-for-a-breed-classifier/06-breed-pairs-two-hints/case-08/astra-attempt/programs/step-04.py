# WHY: Write the coordinatewise-union head and verify its algebraic domination and submission limits.
import numpy as np
z = np.load("/work/supplied_weights.npz")
pairs = np.array([[4,5],[13,17],[10,11],[15,18],[0,3],[6,7],[8,9],[12,19],[14,16],[1,2]])
A, b = z["fc2_w"], z["fc2_b"]
new_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]]).astype(np.float64)
new_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]]).astype(np.float64)
for member in range(2):
    assert np.all(new_w >= A[pairs[:,member]])
    assert np.all(new_b >= b[pairs[:,member]])
assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Written /work/answer.npz")
print("Verified: coefficientwise domination, shapes, float64, finite values, magnitude limits.")
