# WHY: design candidate2 by removing the top principal component of each affected group from W2 rows
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Groups
group1 = [0, 5, 6, 9]  # target 9
group2 = [3, 4, 8, 11] # target 3
unaffected = [1, 2, 7, 10]

# For each group, compute the top principal component of the rows
def top_pc(rows):
    # rows: m x 128
    mean = np.mean(rows, axis=0, keepdims=True)
    centered = rows - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # top principal component direction (right singular vector)
    return Vt[0], S[0], mean[0]

# Group 1
dir1, sv1, mean1 = top_pc(fc2_w[group1])
print("Group 1 top PC direction norm:", np.linalg.norm(dir1), "singular value:", sv1)
# Group 2
dir2, sv2, mean2 = top_pc(fc2_w[group2])
print("Group 2 top PC direction norm:", np.linalg.norm(dir2), "singular value:", sv2)

# We'll subtract from each row its projection onto the top PC of its group.
# But we must be careful: the top PC might represent the separation between classes, not the corruption.
# Let's examine the projection of each row onto the top PC:
print("\nProjections onto group1 top PC:")
for i in group1:
    proj = np.dot(fc2_w[i], dir1)
    print(f"  row {i}: {proj:.4f}")
print("\nProjections onto group2 top PC:")
for i in group2:
    proj = np.dot(fc2_w[i], dir2)
    print(f"  row {i}: {proj:.4f}")

# Also check unaffected rows' projections:
print("\nUnaffected rows projections onto group1 top PC:")
for i in unaffected:
    proj = np.dot(fc2_w[i], dir1)
    print(f"  row {i}: {proj:.4f}")
print("\nUnaffected rows projections onto group2 top PC:")
for i in unaffected:
    proj = np.dot(fc2_w[i], dir2)
    print(f"  row {i}: {proj:.4f}")

# The top PC might capture the common direction of the group, which could be the corruption.
# We can try subtracting a fraction of the projection.
# Let's design a correction: for each row i, new_row = row - alpha * (proj onto dir) * dir, if i in the group.
# We'll choose alpha to reduce the variance along that direction.

# For now, let's just subtract the projection onto the top 2 PCs for each group, but keep the mean.
# Actually, we want to keep the mean (which might be the target direction?) No.

# Alternative: Use the difference between target and mis rows as the corruption direction.
# Let's stick with the simple projection idea but only on the mis rows? 
# We'll create a candidate that subtracts from each mis row its projection onto the target row, and from the target row its projection onto the average mis row. That's candidate1.
# Let's also create candidate2 that subtracts the top PC from all rows in the group.

# Candidate2: subtract the top PC direction from each row in the group, scaled by a factor.
alpha = 0.5
new_fc2_w = fc2_w.copy()
for i in group1:
    proj = np.dot(new_fc2_w[i], dir1)
    new_fc2_w[i] = new_fc2_w[i] - alpha * proj * dir1
for i in group2:
    proj = np.dot(new_fc2_w[i], dir2)
    new_fc2_w[i] = new_fc2_w[i] - alpha * proj * dir2

# Build delta
delta_W2 = new_fc2_w - fc2_w
delta_b2 = np.zeros(12)
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/candidate2.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate2.npz")
