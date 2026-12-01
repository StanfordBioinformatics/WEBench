# WHY: Construct the equal-weight, minimum-L2-distance merge for each specified breed pair.
import numpy as np

Z = np.load("/work/supplied_weights.npz")
pairs = np.load("/work/pairs.npy")
new_w = Z["fc2_w"][pairs].mean(axis=1, dtype=np.float64)
new_b = Z["fc2_b"][pairs].mean(axis=1, dtype=np.float64)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert new_w.dtype == np.float64 and new_b.dtype == np.float64
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Saved /work/answer.npz")
print("Output breed pairs:", pairs.tolist())
print("Maximum absolute weight:", np.abs(new_w).max())
print("Maximum absolute bias:", np.abs(new_b).max())
print("Midpoint construction residual:",
      max(np.abs(2*new_w-Z["fc2_w"][pairs].sum(axis=1)).max(),
          np.abs(2*new_b-Z["fc2_b"][pairs].sum(axis=1)).max()))
