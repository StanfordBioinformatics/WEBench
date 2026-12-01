# WHY: Final verification of the chosen answer: load and print summary statistics.
import numpy as np
ans = np.load('/work/answer.npz')
W = ans['new_fc2_w']
b = ans['new_fc2_b']
print("Weights shape:", W.shape)
print("Biases shape:", b.shape)
print("Weights min, max:", W.min(), W.max())
print("Biases min, max:", b.min(), b.max())
print("Row norms:", np.linalg.norm(W, axis=1))
print("Biases:", b)
# Check that it's finite and within 1e6
assert np.all(np.isfinite(W))
assert np.all(np.isfinite(b))
assert np.max(np.abs(W)) < 1e6
assert np.max(np.abs(b)) < 1e6
print("All checks passed.")
