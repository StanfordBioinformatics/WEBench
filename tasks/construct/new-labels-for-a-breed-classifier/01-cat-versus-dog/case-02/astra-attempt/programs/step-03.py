# WHY: Construct a gauge-invariant cat–dog readout by averaging each group's
# supplied breed weights and biases, with a log-cardinality pooling correction.
# This is an analytic parameter transformation, not a fit to network behavior.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)

contrast_w = A[:6].mean(axis=0) - A[6:].mean(axis=0)
contrast_b = b[:6].mean() - b[6:].mean() + np.log(6.0 / 14.0)

new_fc2_w = np.stack([0.5 * contrast_w, -0.5 * contrast_w]).astype(np.float64)
new_fc2_b = np.array([0.5 * contrast_b, -0.5 * contrast_b], dtype=np.float64)

assert new_fc2_w.shape == (2, 128)
assert new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Written /work/answer.npz")
print("Weight-row norms:", np.linalg.norm(new_fc2_w, axis=1))
print("Biases:", new_fc2_b)
print("Largest absolute weight:", np.abs(new_fc2_w).max())
