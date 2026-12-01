# WHY: Inspect the given weights, especially fc2_w and fc2_b, to understand their scale and relationships.
import numpy as np

# The weights are in a namespace called W; we can list them.
print("Available tensors:", dir(W))
# Let's look at fc2_w and fc2_b
fc2_w = W.fc2_w
fc2_b = W.fc2_b
print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)
print("fc2_w min, max:", fc2_w.min(), fc2_w.max())
print("fc2_b min, max:", fc2_b.min(), fc2_b.max())
# Compute norms of each class weight vector
norms = np.linalg.norm(fc2_w, axis=1)
print("fc2_w row norms:", norms)
# Pairwise dot products
dot = fc2_w @ fc2_w.T
print("Pairwise dot products (first 5x5):\n", dot[:5, :5])
# Also look at fc1_w and fc1_b
fc1_w = W.fc1_w
fc1_b = W.fc1_b
print("fc1_w shape:", fc1_w.shape)
print("fc1_b shape:", fc1_b.shape)
# Look at the redirect array
redirect = W.redirect
print("redirect:\n", redirect)
# Check the list of redirects
for i in range(redirect.shape[0]):
    src = redirect[i, 0]
    tgt = redirect[i, 1]
    print(f"Redirect: {src} -> {tgt}")
