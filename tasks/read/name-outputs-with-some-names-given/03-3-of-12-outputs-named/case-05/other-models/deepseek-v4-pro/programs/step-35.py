# WHY: Determine which of the two remaining clusters is the cat group (A) vs dog group (C) using similarity to known dog clusters.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']

# Compute optimal g again for similarity matrix
def compute_optimal_g(u, steps=1000, lr=0.05):
    g = np.zeros(128)
    for t in range(steps):
        s = g @ fc1_w.T + fc1_b
        relu_grad = (s > 0).astype(np.float64)
        grad = fc1_w.T @ (fc2_w[u] * relu_grad)
        g += lr * grad
    return g

optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)

# Compute h vectors and their cosine similarity
h_opt = np.maximum(optimal_g @ fc1_w.T + fc1_b, 0)
h_norm = np.linalg.norm(h_opt, axis=1, keepdims=True)
h_normed = h_opt / np.maximum(h_norm, 1e-10)
h_sim = h_normed @ h_normed.T

# Groups from partition
group_B_units = [7,8,1]  # known small dogs
group_D_units = [11,4,10]  # known other dogs
candidate_A_units = [0,6,9]
candidate_C_units = [2,3,5]

# Known dog units (all units in B and D that are known, plus the unknown ones in those groups)
# Actually we can treat the whole group as dogs for B and D. So dog clusters are B and D.
# We'll compute average similarity between candidate groups and the union of B and D units.

dog_units = group_B_units + group_D_units

def avg_sim(group, target_group):
    s = 0.0
    for u in group:
        for v in target_group:
            s += h_sim[u,v]
    return s / (len(group) * len(target_group))

sim_A_to_dogs = avg_sim(candidate_A_units, dog_units)
sim_C_to_dogs = avg_sim(candidate_C_units, dog_units)

print(f"Avg similarity of candidate A (units {candidate_A_units}) to dogs: {sim_A_to_dogs:.4f}")
print(f"Avg similarity of candidate C (units {candidate_C_units}) to dogs: {sim_C_to_dogs:.4f}")

# Also compute similarity between the two candidates
sim_A_to_C = avg_sim(candidate_A_units, candidate_C_units)
print(f"Avg similarity between A and C candidates: {sim_A_to_C:.4f}")

# Also compute within-group similarities
print(f"Within A: {avg_sim(candidate_A_units, candidate_A_units):.4f}")
print(f"Within C: {avg_sim(candidate_C_units, candidate_C_units):.4f}")
print(f"Within B: {avg_sim(group_B_units, group_B_units):.4f}")
print(f"Within D: {avg_sim(group_D_units, group_D_units):.4f}")

# Show the full h_sim matrix with unit labels
print("\nh_sim matrix:")
print(np.round(h_sim, 3))
