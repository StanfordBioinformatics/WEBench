# WHY: Enumerate valid partitions and score them to find the correct grouping of units into breeds.
import numpy as np
from itertools import combinations, permutations
import time

# Load weights
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
known_units = W['known_units']

# We'll compute several feature vectors for each unit:
# 1. v = fc2_w @ fc1_w  (linear direction in g-space)
# 2. optimal g (maximizing logit)
# 3. h at optimal g

# Recompute optimal g quickly with a simple method
def compute_optimal_g_simple(u, steps=1000, lr=0.05):
    g = np.zeros(128)
    for t in range(steps):
        s = g @ fc1_w.T + fc1_b
        relu_grad = (s > 0).astype(np.float64)
        grad = fc1_w.T @ (fc2_w[u] * relu_grad)
        g += lr * grad
    return g

print("Computing optimal g for each unit...")
optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g_simple(u)
    # compute logit
    s = optimal_g[u] @ fc1_w.T + fc1_b
    h = np.maximum(s, 0)
    logit = h @ fc2_w.T + fc2_b
    print(f" Unit {u}: logit = {logit[u]:.4f}")

# Normalize g for cosine similarity
g_norm = np.linalg.norm(optimal_g, axis=1, keepdims=True)
g_normed = optimal_g / np.maximum(g_norm, 1e-10)
g_sim = g_normed @ g_normed.T

# h vectors
h_opt = np.maximum(optimal_g @ fc1_w.T + fc1_b, 0)
h_norm = np.linalg.norm(h_opt, axis=1, keepdims=True)
h_normed = h_opt / np.maximum(h_norm, 1e-10)
h_sim = h_normed @ h_normed.T

# v vectors
v = fc2_w @ fc1_w
v_norm = np.linalg.norm(v, axis=1, keepdims=True)
v_normed = v / np.maximum(v_norm, 1e-10)
v_sim = v_normed @ v_normed.T

# Use h_sim as the similarity matrix for grouping (seems to have better structure)
sim_matrix = h_sim  # can change to g_sim or v_sim

# Constraints: known units and their breeds
# Breed groups (by breed index):
# Group A: {0,1,3}   (cats)
# Group B: {6,10,11} (small dogs)  -> known units: 7 (breed 6), 8 (breed 11)
# Group C: {2,7,8}   (large dogs?)
# Group D: {4,5,9}   (other dogs)  -> known unit: 11 (breed 9)

# Unit to breed mapping (known):
# unit 7 -> breed 6 (Group B)
# unit 8 -> breed 11 (Group B)
# unit 11 -> breed 9 (Group D)

# So Group B must contain units 7 and 8.
# Group D must contain unit 11.
# The other units: 0,1,2,3,4,5,6,9,10 are unknown and distributed among groups.

# We need to partition the 12 units into 4 groups of 3, with the constraints:
# Group B: {7,8,x}
# Group D: {11,y,z}
# Group A: {a,b,c}  (all unknown)
# Group C: {d,e,f}  (all unknown)

# Enumerate all choices of x from unknown, then (y,z) from remaining, then split remaining 6 into A and C.

unknown_units = [u for u in range(12) if u not in [7,8,11]]  # [0,1,2,3,4,5,6,9,10]

best_score = -1e9
best_partition = None
best_group_labels = None

# Precompute pairwise similarity for quick access
def group_score(group, sim):
    if len(group) <= 1:
        return 0
    score = 0.0
    for i in range(len(group)):
        for j in range(i+1, len(group)):
            score += sim[group[i], group[j]]
    return score

# Iterate
count = 0
for x in unknown_units:
    rem1 = [u for u in unknown_units if u != x]
    for y, z in combinations(rem1, 2):
        rem2 = [u for u in rem1 if u not in (y, z)]
        # split rem2 into two groups of 3
        for a,b,c in combinations(rem2, 3):
            # group A
            group_A = [a,b,c]
            # group C
            group_C = [u for u in rem2 if u not in group_A]
            if len(group_C) != 3:
                continue
            group_B = [7,8,x]
            group_D = [11,y,z]
            partition = [group_A, group_B, group_C, group_D]
            # Compute total intra-group similarity
            score = 0.0
            for g in partition:
                score += group_score(g, sim_matrix)
            if score > best_score:
                best_score = score
                best_partition = partition
                best_group_labels = (tuple(group_A), tuple(group_B), tuple(group_C), tuple(group_D))
            count += 1
            if count % 500 == 0:
                print(f"Checked {count} partitions...")

print(f"Total partitions checked: {count}")
print(f"Best score: {best_score:.4f}")
print("Best partition:")
for i, g in enumerate(best_partition):
    breeds = [known_units[u] if known_units[u]>=0 else '?' for u in g]
    print(f" Group {i}: units {g}, known breeds {breeds}")
