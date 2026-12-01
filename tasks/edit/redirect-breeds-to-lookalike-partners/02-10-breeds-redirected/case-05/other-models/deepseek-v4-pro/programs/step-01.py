# WHY: Explore the given weights, especially fc2_w, fc2_b, and the redirect array.
# Compute similarities between the original class weight vectors to see which classes are close.
# Also check the magnitude of weights.
import numpy as np

# The arrays are in W (a dict-like). Let's list the keys.
# We can access them as W['fc2_w'], etc.
# But the context says "preloaded as read-only arrays in W". In this sandbox, they should be available.
# Let's try to print shapes and some stats.
fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10, 2) - column 0 is source, column 1 is target

print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)
print("redirect shape:", redirect.shape)
print("redirect pairs:")
for i in range(redirect.shape[0]):
    s, t = int(redirect[i,0]), int(redirect[i,1])
    print(f"  {s} -> {t}")

# Compute norms of weight vectors
norms = np.linalg.norm(fc2_w, axis=1)
print("Weight vector norms:", norms)

# Compute pairwise cosine similarities
norm_w = fc2_w / (np.linalg.norm(fc2_w, axis=1, keepdims=True) + 1e-10)
sim = np.dot(norm_w, norm_w.T)
print("Pairwise cosine similarity matrix (20x20):")
np.set_printoptions(precision=2, suppress=True, linewidth=120)
print(sim)

# Also check the bias values
print("fc2_b:", fc2_b)
