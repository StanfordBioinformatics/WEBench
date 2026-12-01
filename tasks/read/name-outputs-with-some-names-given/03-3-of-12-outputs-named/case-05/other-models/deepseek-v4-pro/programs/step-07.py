# WHY: Compute effective linear weight at g=0 and cluster units.
import numpy as np
from scipy.optimize import linear_sum_assignment
import itertools

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']  # (12,)

# Active ReLUs at g=0
active = (fc1_b > 0).astype(float)
print("Number of active ReLUs at g=0:", int(sum(active)))

# Effective weight: for each unit u, w_eff[u] = fc2_w[u] @ diag(active) @ fc1_w
# That is (12,128) @ (128,128) = (12,128) if we do it properly.
# diag(active) @ fc1_w is scaling rows of fc1_w by active.
fc1_w_active = fc1_w * active[:, np.newaxis]  # (128,128) each row i scaled by active[i]
w_eff = fc2_w @ fc1_w_active  # (12,128)

# Cosine similarity of w_eff
norm_eff = np.linalg.norm(w_eff, axis=1, keepdims=True)
normed_eff = w_eff / np.maximum(norm_eff, 1e-10)
sim_eff = normed_eff @ normed_eff.T
print("\nCosine similarity of w_eff (linearized at g=0):")
print(np.round(sim_eff, 3))

# Also compute logits at g=0
h0 = np.maximum(fc1_b, 0)
logit0 = fc2_w @ h0 + fc2_b
print("\nLogits at g=0:", np.round(logit0, 4))

# Now try to find groups of 3 that maximize within-group similarity.
# We'll use the sim_eff matrix. We need a partition of 12 units into 4 groups of 3.
# We have constraints: units 7 and 8 must be in same group (group B), unit 11 must be in a different group (group D).
# Since we don't know which group is which, we just enforce that 7 and 8 are together, and 11 is not with them.

# Let's brute-force search over all partitions? 12! is too big. But we can use a greedy or optimization.
# Since the groups are small, we can try to find groups by looking at highest similarities.

# Let's list the similarities and see if we can identify clusters.
# We'll print the sorted similarities for each unit.
for u in range(12):
    row = sim_eff[u].copy()
    row[u] = -2  # ignore self
    top = np.argsort(row)[::-1][:5]
    print(f"Unit {u}: top similar units: {top} with scores {[round(row[v],3) for v in top]}")

# Let's see the similarity between known group B units: 7 and 8
print(f"\nSimilarity between 7 and 8: {sim_eff[7,8]:.4f}")
print(f"Similarity between 7 and 11: {sim_eff[7,11]:.4f}")
print(f"Similarity between 8 and 11: {sim_eff[8,11]:.4f}")

# Let's try to build groups manually based on high similarities.
# We need three units per group.
# Group D: unit 11 is breed 9. Its top similar units: from above.
