# WHY: create candidate with target pairwise dot products within groups (not just target-mis), to better match unaffected statistics
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]  # target 9 at index 3 in group
group2 = [3, 4, 8, 11] # target 3 at index 0 in group
all_affected = group1 + group2

target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
mean_b_unaff = np.mean(fc2_b[unaff_idx])

# Compute target average dot product from unaffected group
U = fc2_w[unaff_idx]
dots_unaff = []
for i in range(4):
    for j in range(i+1, 4):
        dots_unaff.append(np.dot(U[i], U[j]))
target_dot = np.mean(dots_unaff)
print(f"Target norm: {target_norm:.4f}, Target pairwise dot: {target_dot:.4f}")

# Build linear system for d
# For each pair (i,j) in group, we want new_i · new_j = target_dot
# Linearized: old_i · d_j + old_j · d_i = target_dot - old_i · old_j
# We have 6 pairs per group, total 12 constraints.
# Variables: d_0..d_11, each 128-dim, total 1536.
# Build A (12 x 12 x 128) and b (12)

pairs_group1 = [(0,5), (0,6), (0,9), (5,6), (5,9), (6,9)]
pairs_group2 = [(3,4), (3,8), (3,11), (4,8), (4,11), (8,11)]
all_pairs = pairs_group1 + pairs_group2

n_constraints = len(all_pairs)
A = np.zeros((n_constraints, 12, 128))
b = np.zeros(n_constraints)

for k, (i, j) in enumerate(all_pairs):
    old_i = fc2_w[i]
    old_j = fc2_w[j]
    A[k, i, :] = old_j  # coefficient for d_i is old_j
    A[k, j, :] = old_i  # coefficient for d_j is old_i
    b[k] = target_dot - np.dot(old_i, old_j)

A_2d = A.reshape(n_constraints, -1)  # 12 x 1536
# Solve least-norm
# d = A^T (A A^T)^{-1} b
AAT = A_2d @ A_2d.T
print(f"Condition number of AAT: {np.linalg.cond(AAT):.4f}")
# Regularize slightly if needed
AAT_reg = AAT + 1e-8 * np.eye(n_constraints)
d_flat = A_2d.T @ np.linalg.solve(AAT_reg, b)
d = d_flat.reshape(12, 128)

new_fc2_w = fc2_w + d

# Check new dot products
print("\nNew pairwise dot products (should be ~target_dot):")
for k, (i, j) in enumerate(all_pairs):
    dot = np.dot(new_fc2_w[i], new_fc2_w[j])
    print(f"  {i}·{j}: {dot:.4f} (target {target_dot:.4f})")

# Scale affected rows to target norm
for i in all_affected:
    n = np.linalg.norm(new_fc2_w[i])
    if n > 0:
        new_fc2_w[i] = new_fc2_w[i] / n * target_norm

# After scaling, dot products will change. We can iterate or just accept.
print("\nAfter scaling, pairwise dot products:")
for k, (i, j) in enumerate(all_pairs):
    dot = np.dot(new_fc2_w[i], new_fc2_w[j])
    print(f"  {i}·{j}: {dot:.4f}")

# Set biases
new_fc2_b = fc2_b.copy()
for i in all_affected:
    new_fc2_b[i] = mean_b_unaff

# Build edit
delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1, 1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

# Check zero-input logits
h0 = np.maximum(0, fc1_b)
logits = new_fc2_w @ h0 + new_fc2_b
print("\nZero-input logits:")
for i, l in enumerate(logits):
    print(f"  class {i}: {l:.4f}")

# Check norms
print("\nNorms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f}")

print("\nMax abs V2:", np.max(np.abs(V2)))

np.savez('/work/candidate_final4.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("\nSaved candidate_final4.npz")
