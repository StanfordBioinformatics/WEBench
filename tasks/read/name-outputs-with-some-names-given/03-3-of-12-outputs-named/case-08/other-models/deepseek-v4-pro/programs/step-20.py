# WHY: Compute pairwise cosine similarity between linear filters to see which units are similar.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)
norms = np.linalg.norm(filters_flat, axis=1, keepdims=True)
norms[norms == 0] = 1
filters_n = filters_flat / norms
sim = filters_n @ filters_n.T
print("Linear filter cosine similarity:")
print(np.round(sim, 3))

# Also compute similarity to known units
known_units = {0:0, 3:6, 5:3}
for u, b in known_units.items():
    print(f"\nSimilarities to unit {u} (breed {b}):")
    for v in range(12):
        print(f"  unit {v}: {sim[u,v]:.4f}")
