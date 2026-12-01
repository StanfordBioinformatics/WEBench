# WHY: Construct and algebraically audit the coordinatewise affine envelope of each breed pair.
import numpy as np

pairs = np.array([[15,19],[1,4],[14,18],[10,13],[2,7],
                  [16,17],[5,6],[3,8],[0,9],[11,12]])
old_w = np.asarray(W["fc2_w"], dtype=np.float64)
old_b = np.asarray(W["fc2_b"], dtype=np.float64)

new_w = np.maximum(old_w[pairs[:,0]], old_w[pairs[:,1]])
new_b = np.maximum(old_b[pairs[:,0]], old_b[pairs[:,1]])

for side in range(2):
    assert np.all(new_w >= old_w[pairs[:,side]])
    assert np.all(new_b >= old_b[pairs[:,side]])

assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))
print("Saved /work/answer.npz")
print("Coefficientwise dominance verified for all 20 original affine logits.")
print("Maximum absolute submitted coefficient:",
      max(np.abs(new_w).max(), np.abs(new_b).max()))
