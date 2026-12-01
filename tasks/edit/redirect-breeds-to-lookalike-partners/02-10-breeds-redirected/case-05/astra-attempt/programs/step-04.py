# WHY: Construct a fixed, weight-only pair-merging layer with a small preservation preference.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.asarray(W["redirect"], dtype=np.int64)
sources, targets = pairs[:, 0], pairs[:, 1]
assert len(set(sources) | set(targets)) == 20
assert len(set(sources) & set(targets)) == 0

target_fraction = 0.55
merged_w = target_fraction*A[targets] + (1-target_fraction)*A[sources]
merged_b = target_fraction*b[targets] + (1-target_fraction)*b[sources]

# Subtract a common affine score, leaving all target-vs-target decisions unchanged.
merged_w -= merged_w.mean(axis=0, keepdims=True)
merged_b -= merged_b.mean()

new_fc2_w = np.zeros((20, 128), dtype=np.float64)
new_fc2_b = np.full(20, -1e6, dtype=np.float64)
new_fc2_w[targets] = merged_w
new_fc2_b[targets] = merged_b

assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.abs(new_fc2_w).max() <= 1e6
assert np.abs(new_fc2_b).max() <= 1e6
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes/dtypes:", new_fc2_w.shape, new_fc2_w.dtype, new_fc2_b.shape, new_fc2_b.dtype)
print("Active target units:", targets.tolist())
print("Maximum absolute weight:", np.abs(new_fc2_w).max())
print("Target-row centering residual:", np.abs(new_fc2_w[targets].sum(axis=0)).max())
