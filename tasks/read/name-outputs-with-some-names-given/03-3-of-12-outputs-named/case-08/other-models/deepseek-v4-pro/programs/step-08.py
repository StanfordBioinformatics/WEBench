# WHY: Compute effective biases and analyze fc1_b interaction to differentiate units within groups.
import numpy as np

fc1_w = W['fc1_w']  # 128x128
fc1_b = W['fc1_b']  # 128
fc2_w = W['fc2_w']  # 12x128
fc2_b = W['fc2_b']  # 12

# Effective linear classifier if ReLU is linear (i.e., positive activations)
W_eff = fc2_w @ fc1_w  # 12x128
b_eff = fc2_w @ fc1_b + fc2_b  # 12

print("Effective biases b_eff:")
for i in range(12):
    print(f"Unit {i}: {b_eff[i]:.6f}")

# Also compute the bias if we consider the ReLU zero for negative parts? Not needed.

# Let's also compute the cosine similarity between fc2_w rows and the principal components of W_eff.
U, S, Vt = np.linalg.svd(W_eff, full_matrices=False)
print("\nSingular values of W_eff:", S[:12])

# Project fc2_w rows onto the top singular vectors
proj = fc2_w @ Vt.T[:, :2]  # 12x2
print("\nProjection onto top 2 PCAs of W_eff:")
for i in range(12):
    print(f"Unit {i}: {proj[i]}")

# Also, the fc1_b might have a pattern related to breeds? fc1_b is the bias before ReLU.
# Let's see its distribution.
print("\nfc1_b stats: min", np.min(fc1_b), "max", np.max(fc1_b), "mean", np.mean(fc1_b))
