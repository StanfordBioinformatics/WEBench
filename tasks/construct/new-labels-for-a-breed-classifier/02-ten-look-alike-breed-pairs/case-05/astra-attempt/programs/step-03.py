# WHY: Construct the head analytically from centered source weights, preserving each pair's RMS row norm.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([[13,17],[1,5],[8,9],[10,11],[0,4],
                  [12,19],[6,7],[2,3],[15,18],[14,16]], dtype=int)

# Remove the source softmax's arbitrary common affine score before rescaling.
A0 = A - A.mean(axis=0, keepdims=True)
b0 = b - b.mean()

M = A0[pairs].mean(axis=1)
mb = b0[pairs].mean(axis=1)
pair_rms = np.sqrt(np.mean(np.sum(A0[pairs]**2, axis=2), axis=1))
mean_norm = np.linalg.norm(M, axis=1)
assert np.all(mean_norm > 0)
scale = pair_rms / mean_norm

new_w = scale[:, None] * M
new_b = scale * mb

# A common affine score does not affect argmax; center the submitted rows.
new_w -= new_w.mean(axis=0, keepdims=True)
new_b -= new_b.mean()
new_w = np.ascontiguousarray(new_w, dtype=np.float64)
new_b = np.ascontiguousarray(new_b, dtype=np.float64)

assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Pair scales:", np.round(scale,6))
print("Saved /work/answer.npz")
print("Maximum absolute entries:", np.abs(new_w).max(), np.abs(new_b).max())
