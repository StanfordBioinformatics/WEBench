# WHY: Compute linearized map from g to logits at g=0, and analyze its row norms and cosine similarities.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)

# At g=0, the ReLU mask is 1 for fc1_b > 0
mask = (fc1_b > 0).astype(np.float64)
# Jacobian J = fc2 @ diag(mask) @ fc1_w
J = fc2_w @ (mask[:, None] * fc1_w)  # (12,128)
print("Jacobian at g=0 shape:", J.shape)
row_norms = np.linalg.norm(J, axis=1)
print("Row norms of Jacobian at g=0:")
for i, n in enumerate(row_norms):
    print(f"  Unit {i}: {n:.4f}")

# Cosine similarities of Jacobian rows
normed_J = J / (row_norms[:, None] + 1e-8)
cos_sim_J = normed_J @ normed_J.T
print("\nCosine similarities of Jacobian rows:")
print(np.array2string(cos_sim_J, precision=3, suppress_small=True))
