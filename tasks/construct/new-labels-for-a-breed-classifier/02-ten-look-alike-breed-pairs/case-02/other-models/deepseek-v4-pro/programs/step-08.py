# WHY: Inspect fc2_w and fc1_w statistics, and the rank of fc2_w.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)

print("fc2_w min, max:", fc2_w.min(), fc2_w.max())
print("fc2_w mean:", fc2_w.mean(), "std:", fc2_w.std())
print("fc1_w min, max:", fc1_w.min(), fc1_w.max())
print("fc1_b min, max:", fc1_b.min(), fc1_b.max())

# Rank of fc2_w
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values of fc2_w:", s)
print("Effective rank (sv > 1e-10):", np.sum(s > 1e-10))

# Also check if fc2_w rows are roughly in the span of fc1_w rows? Not necessary.
# Check the singular vectors of fc2_w
print("Top 5 singular values:", s[:5])
print("Last 5 singular values:", s[-5:])
