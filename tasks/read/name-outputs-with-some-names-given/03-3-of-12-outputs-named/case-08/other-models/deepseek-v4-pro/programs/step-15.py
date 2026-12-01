# WHY: Compute mean weight vector for each cluster and their pairwise cosine similarities to determine which cluster corresponds to which breed group (cats vs dogs).
import numpy as np

fc2_w = W['fc2_w']

# Cluster assignments from earlier (raw fc2_w clustering)
# Cluster 1: [9,10,11] (from raw clustering output: labels [3,4,4,3,3,2,2,4,2,1,1,1] but need to map)
# Actually earlier raw clusters printed: Raw cluster 1: units [9,10,11]; Raw cluster 2: [5,6,8]; Raw cluster 3: [0,3,4]; Raw cluster 4: [1,2,7]
# So let's use those directly.
clusters = {
    'A': [0,3,4],
    'B_candidate1': [1,2,7],
    'C_candidate2': [9,10,11],
    'D': [5,6,8]
}

# Compute mean normalized vector for each cluster
def mean_vec(units):
    vecs = fc2_w[units]
    # Normalize each to unit length first
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs_n = vecs / norms
    mean = np.mean(vecs_n, axis=0)
    return mean / np.linalg.norm(mean)

mA = mean_vec(clusters['A'])
mB1 = mean_vec(clusters['B_candidate1'])
mC2 = mean_vec(clusters['C_candidate2'])
mD = mean_vec(clusters['D'])

print("Cosine similarities between cluster means:")
for name, m in [('A', mA), ('B1 (1,2,7)', mB1), ('C2 (9,10,11)', mC2), ('D', mD)]:
    sim_A = np.dot(m, mA)
    sim_D = np.dot(m, mD)
    print(f"{name}: sim with A={sim_A:.4f}, sim with D={sim_D:.4f}")

# Also compute similarities between individual units and cluster means
print("\nSimilarities of each unit to cluster means:")
for u in range(12):
    v = fc2_w[u] / np.linalg.norm(fc2_w[u])
    sim_A = np.dot(v, mA)
    sim_B1 = np.dot(v, mB1)
    sim_C2 = np.dot(v, mC2)
    sim_D = np.dot(v, mD)
    print(f"Unit {u}: A={sim_A:.3f}, B1={sim_B1:.3f}, C2={sim_C2:.3f}, D={sim_D:.3f}")
