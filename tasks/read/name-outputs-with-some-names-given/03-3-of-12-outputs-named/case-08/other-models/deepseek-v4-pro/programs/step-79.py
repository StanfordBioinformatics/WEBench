# WHY: Compute cosine similarity of each group B unit's effective weight to group A centroid.
import numpy as np

fc2_w = W['fc2_w']; fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms==0] = 1
W_eff_n = W_eff / norms

group_A = [0,3,4]
centroid_A = np.mean(W_eff_n[group_A], axis=0)
centroid_A /= np.linalg.norm(centroid_A)

for u in [1,2,7]:
    sim = np.dot(W_eff_n[u], centroid_A)
    print(f"Unit {u}: similarity to group A centroid = {sim:.4f}")

# Also compute similarity between unit1 and unit2 vs unit7
print("\nEffective cosine similarities within group B:")
print(f"1-2: {np.dot(W_eff_n[1], W_eff_n[2]):.4f}")
print(f"1-7: {np.dot(W_eff_n[1], W_eff_n[7]):.4f}")
print(f"2-7: {np.dot(W_eff_n[2], W_eff_n[7]):.4f}")

# And look at the raw fc2_w similarities
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
print("\nRaw fc2_w similarities within group B:")
print(f"1-2: {np.dot(fc2_n[1], fc2_n[2]):.4f}")
print(f"1-7: {np.dot(fc2_n[1], fc2_n[7]):.4f}")
print(f"2-7: {np.dot(fc2_n[2], fc2_n[7]):.4f}")
