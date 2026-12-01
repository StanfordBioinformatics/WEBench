# WHY: Construct the two affine species scores from group-mean source weights and log group sizes.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_w = np.stack([A[:8].mean(axis=0), A[8:].mean(axis=0)])
new_b = np.array([b[:8].mean() + np.log(8.0),
                  b[8:].mean() + np.log(12.0)], dtype=np.float64)

# Remove a common affine score; this leaves the predicted class unchanged.
new_w -= new_w.mean(axis=0, keepdims=True)
new_b -= new_b.mean()
new_w = np.asarray(new_w, dtype=np.float64)
new_b = np.asarray(new_b, dtype=np.float64)

assert new_w.shape == (2, 128) and new_b.shape == (2,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Saved /work/answer.npz")
print("Row norms:", np.linalg.norm(new_w, axis=1))
print("Biases:", new_b)
print("Construction identity error:",
      np.max(np.abs(new_w[0]-new_w[1]-(A[:8].mean(0)-A[8:].mean(0)))))
print("No network executions or photograph accuracy tests were performed.")
