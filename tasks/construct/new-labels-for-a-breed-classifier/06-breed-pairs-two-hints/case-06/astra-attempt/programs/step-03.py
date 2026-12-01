# WHY: Construct the specified linear upper envelope directly from source weights,
# preserving the target-class order and making no behavior-based adjustments.
import numpy as np
from pathlib import Path

pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],
                  [0,1],[16,18],[8,9],[12,13],[2,7]], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)

new_fc2_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]]).astype(np.float64)
new_fc2_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]]).astype(np.float64)

assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes:", new_fc2_w.shape, new_fc2_b.shape)
print("Dtypes:", new_fc2_w.dtype, new_fc2_b.dtype)
