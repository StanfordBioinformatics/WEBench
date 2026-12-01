# WHY: Use multidimensional scaling to embed fc2_w rows in 2D and infer breed mapping via proximity to known units.
import numpy as np
from sklearn.manifold import MDS  # but we don't have sklearn? We can use scipy or manual.

# Actually sklearn might not be available. We'll implement classical MDS (PCoA) manually.
fc2_w = W['fc2_w']
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
norms[norms == 0] = 1
fc2_w_n = fc2_w / norms
# Distance matrix (Euclidean between normalized vectors)
dist = np.linalg.norm(fc2_w_n[:, None, :] - fc2_w_n[None, :, :], axis=2)

# Classical MDS: double centering of squared distances
n = 12
H = np.eye(n) - np.ones((n,n))/n
B = -0.5 * H @ (dist**2) @ H
# Eigendecomposition
eigvals, eigvecs = np.linalg.eigh(B)
# Sort descending
idx = np.argsort(-eigvals)
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]
# Take first 2 dimensions
coords = eigvecs[:, :2] * np.sqrt(eigvals[:2])
print("2D coordinates:")
for i in range(12):
    print(f"Unit {i}: ({coords[i,0]:.4f}, {coords[i,1]:.4f})")

# Known units: 0 (breed 0), 3 (breed 6), 5 (breed 3)
known = {0:0, 3:6, 5:3}
print("\nKnown units in embedding:")
for u, b in known.items():
    print(f"Unit {u} (breed {b}): ({coords[u,0]:.4f}, {coords[u,1]:.4f})")
