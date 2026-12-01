# WHY: Identify cat units by their distance to known dog units, and find tight clusters.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
dist = 1 - W_eff_norm @ W_eff_norm.T

known_dogs = [2, 4, 5]
unknowns = [i for i in range(12) if i not in known_dogs]

# Average distance to known dogs
print("Average distance of each unit to known dog units:")
for i in range(12):
    avg_dist = np.mean([dist[i,j] for j in known_dogs])
    print(f" unit {i}: avg_dist={avg_dist:.4f}")

# Also compute pairwise distances among all unknowns to find tight clusters.
print("\nDistance matrix among unknown units:")
for i in unknowns:
    for j in unknowns:
        if i < j:
            print(f"  {i}-{j}: {dist[i,j]:.4f}")
