# WHY: Inspect the head weights (fc2_w, fc2_b) to see norms and similarities per class.
import numpy as np

# Access the preloaded arrays
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
print("fc2_w shape:", fc2_w.shape)
print("fc2_b values:", fc2_b)

# L2 norms of each row
norms = np.linalg.norm(fc2_w, axis=1)
for i in range(12):
    print(f"Class {i}: norm = {norms[i]:.6f}, bias = {fc2_b[i]:.6f}")

# Pairwise cosine similarities
normed = fc2_w / (np.linalg.norm(fc2_w, axis=1, keepdims=True) + 1e-8)
sim = np.dot(normed, normed.T)
print("\nPairwise cosine similarity matrix:")
print(np.array2string(sim, precision=4, suppress_small=True))
