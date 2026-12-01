# WHY: Inspect the given weights to understand the structure of fc2 and plan the edit.
import numpy as np

# Load all weights (they are in global namespace W)
fc2_w = W.fc2_w  # (20, 128)
fc2_b = W.fc2_b  # (20,)
fc1_w = W.fc1_w  # (128, 128)
fc1_b = W.fc1_b  # (128,)
redirect = W.redirect  # (10, 2)

print("=== fc2_w ===")
print("shape:", fc2_w.shape)
print("min, max:", fc2_w.min(), fc2_w.max())
norms = np.linalg.norm(fc2_w, axis=1)
print("row norms:", norms)

# Pairwise cosine similarities
normed = fc2_w / (np.linalg.norm(fc2_w, axis=1, keepdims=True) + 1e-10)
cos = normed @ normed.T
print("Pairwise cosine similarities:")
print(np.round(cos, 3))

print("\n=== fc2_b ===")
print(fc2_b)

print("\n=== redirect ===")
print(redirect)

# For each redirect pair, show the original weights dot product
for i in range(redirect.shape[0]):
    s = redirect[i, 0]
    t = redirect[i, 1]
    print(f"Redirect {s}->{t}: norm s={norms[s]:.4f}, norm t={norms[t]:.4f}, cosine={cos[s,t]:.4f}, dot={np.dot(fc2_w[s], fc2_w[t]):.4f}")

# Also check fc1_w
print("\n=== fc1_w ===")
print("shape:", fc1_w.shape)
print("min, max:", fc1_w.min(), fc1_w.max())
print("fc1_b min, max:", fc1_b.min(), fc1_b.max())
# Check if fc1_w has any structure
U, S, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("fc1_w singular values (top 10):", S[:10])
print("fc1_w condition number:", S[0]/S[-1])
