# WHY: build final candidate combining fc2 orthogonalization, norm/bias adjustment, and fc1 projection
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1_target = 9
group1_mis = [0, 5, 6]
group2_target = 3
group2_mis = [4, 8, 11]
all_affected = group1_mis + group2_mis + [group1_target, group2_target]

target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
print(f"Target norm: {target_norm:.4f}")

# --- fc2 repair ---
# Least-norm orthogonalization
n_classes = 12
n_hidden = 128
A = np.zeros((6, 12, 128))
b = np.zeros(6)
row_idx = 0
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        A[row_idx, i, :] = rt
        A[row_idx, t, :] += ri
        b[row_idx] = -np.dot(rt, ri)
        row_idx += 1
A_2d = A.reshape(6, -1)
AAT = A_2d @ A_2d.T
d_flat = A_2d.T @ np.linalg.solve(AAT, b)
d = d_flat.reshape(12, 128)

new_fc2_w = fc2_w + d

# Scale affected rows to target norm
for i in all_affected:
    n = np.linalg.norm(new_fc2_w[i])
    if n > 0:
        new_fc2_w[i] = new_fc2_w[i] / n * target_norm

# Set biases of affected to mean of unaffected biases
new_fc2_b = fc2_b.copy()
mean_b_unaff = np.mean(fc2_b[unaff_idx])
print(f"Mean unaffected bias: {mean_b_unaff:.6f}")
for i in all_affected:
    new_fc2_b[i] = mean_b_unaff

# --- fc1 repair ---
# Difference vectors between target and mis rows (using original fc2_w)
v0 = fc2_w[9] - fc2_w[0]
v5 = fc2_w[9] - fc2_w[5]
v6 = fc2_w[9] - fc2_w[6]
v4 = fc2_w[3] - fc2_w[4]
v8 = fc2_w[3] - fc2_w[8]
v11 = fc2_w[3] - fc2_w[11]

# Stack into 128 x 6 matrix
U1_mat = np.column_stack([v0, v5, v6, v4, v8, v11])  # 128x6
# Orthonormalize
Q, R = np.linalg.qr(U1_mat)
# Pad to 12 columns with zeros
U1 = np.zeros((128, 12))
U1[:, :6] = Q  # Q is 128x6 (or less if rank deficient)
# V1 = -gamma * U1^T, and bias part = 0
gamma = 0.05  # small step
V1_w = -gamma * U1.T  # 12x128
V1_b = np.zeros(12)   # 12
V1 = np.concatenate([V1_w, V1_b.reshape(-1, 1)], axis=1)  # 12x129

# --- Build deltas and save ---
delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1, 1)], axis=1)

# Check stats
print("\nNew fc2 row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")
print("\nNew fc2 biases:")
for i in range(12):
    print(f"  class {i}: {new_fc2_b[i]:.6f} (orig {fc2_b[i]:.6f})")
print("\nTarget-mis dot products:")
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    wt = new_fc2_w[t]
    for i in mis_list:
        wi = new_fc2_w[i]
        print(f"  {t}·{i}: {np.dot(wt, wi):.6f}")

# Save
np.savez('/work/candidate_final2.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("\nSaved candidate_final2.npz")

# Also compute the effective fc1 change norm
fc1_delta = U1 @ V1  # 128x129
print(f"Fc1 delta norm: {np.linalg.norm(fc1_delta):.6f}")
print(f"Max abs U1: {np.max(np.abs(U1)):.4f}, max abs V1: {np.max(np.abs(V1)):.4f}")
