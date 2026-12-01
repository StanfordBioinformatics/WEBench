# WHY: Analyze the similarity matrix more carefully to find natural groups of 3.
import numpy as np

fc2_w = W['fc2_w']
fc2_w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
sim = fc2_w_norm @ fc2_w_norm.T

print("Similarity matrix:")
print(np.array_str(sim, precision=3, suppress_small=True))

# For each unit, find the 3 most similar others
print("\nTop-3 most similar units for each unit:")
for i in range(12):
    # Get similarities excluding self
    s = sim[i].copy()
    s[i] = -2  # exclude self
    top3 = np.argsort(-s)[:3]
    print(f"unit {i}: top3={top3}, sims={[sim[i,j] for j in top3]}")

# Let's also try to cluster by building a graph: connect units with sim > threshold
# and find cliques?
