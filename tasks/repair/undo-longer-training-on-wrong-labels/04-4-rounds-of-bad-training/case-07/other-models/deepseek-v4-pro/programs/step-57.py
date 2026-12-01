# WHY: Build several candidates with different repair strategies (no bias adjustment) for comparison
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

def save_candidate(name, new_fc2_w, new_fc2_b, U1=None, V1=None):
    delta_W2 = new_fc2_w - fc2_w
    delta_b2 = new_fc2_b - fc2_b
    U2 = np.eye(12)
    V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
    if U1 is None:
        U1 = np.zeros((128, 12))
        V1 = np.zeros((12, 129))
    np.savez(f'/work/{name}.npz', U1=U1, V1=V1, U2=U2, V2=V2)
    print(f"Saved {name}.npz")

# Candidate A: least-norm orthogonalize + scale norms, keep biases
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
new_W_A = fc2_w + d
for i in all_affected:
    n = np.linalg.norm(new_W_A[i])
    if n > 0:
        new_W_A[i] = new_W_A[i] / n * target_norm
new_b_A = fc2_b.copy()
save_candidate('cand_A', new_W_A, new_b_A)

# Candidate B: same as A but set biases of affected to mean of unaffected biases
new_b_B = fc2_b.copy()
mean_b_unaff = np.mean(fc2_b[unaff_idx])
for i in all_affected:
    new_b_B[i] = mean_b_unaff
save_candidate('cand_B', new_W_A, new_b_B)

# Candidate C: inversion recovery for target, orthogonalize mis, scale, keep biases
r9 = fc2_w[group1_target]
sum_mis1 = np.sum(fc2_w[group1_mis], axis=0)
h9_est = 4 * r9 - sum_mis1
r3 = fc2_w[group2_target]
sum_mis2 = np.sum(fc2_w[group2_mis], axis=0)
h3_est = 4 * r3 - sum_mis2
new_W_C = fc2_w.copy()
new_W_C[group1_target] = h9_est
new_W_C[group2_target] = h3_est
for i in group1_mis:
    proj = np.dot(new_W_C[i], h9_est) / (np.dot(h9_est, h9_est) + 1e-10) * h9_est
    new_W_C[i] = new_W_C[i] - 0.8 * proj
for i in group2_mis:
    proj = np.dot(new_W_C[i], h3_est) / (np.dot(h3_est, h3_est) + 1e-10) * h3_est
    new_W_C[i] = new_W_C[i] - 0.8 * proj
for i in all_affected:
    n = np.linalg.norm(new_W_C[i])
    if n > 0:
        new_W_C[i] = new_W_C[i] / n * target_norm
new_b_C = fc2_b.copy()
save_candidate('cand_C', new_W_C, new_b_C)

# Candidate D: SVD matching (from candidate_svd) but keep biases unchanged
rows1 = fc2_w[group1]
mean1 = np.mean(rows1, axis=0)
centered1 = rows1 - mean1
U1_s, s1, Vt1 = np.linalg.svd(centered1, full_matrices=False)
rows2 = fc2_w[group2]
mean2 = np.mean(rows2, axis=0)
centered2 = rows2 - mean2
U2_s, s2, Vt2 = np.linalg.svd(centered2, full_matrices=False)
# Target singular values from unaffected
U_unaff = fc2_w[unaff_idx]
mean_unaff = np.mean(U_unaff, axis=0)
centered_unaff = U_unaff - mean_unaff
_, s_target, _ = np.linalg.svd(centered_unaff, full_matrices=False)
new_s1 = np.zeros_like(s1)
k = min(len(s1), len(s_target))
new_s1[:k] = s_target[:k]
new_centered1 = U1_s @ np.diag(new_s1) @ Vt1
new_rows1 = new_centered1 + mean1
new_s2 = np.zeros_like(s2)
new_s2[:k] = s_target[:k]
new_centered2 = U2_s @ np.diag(new_s2) @ Vt2
new_rows2 = new_centered2 + mean2
new_W_D = fc2_w.copy()
new_W_D[group1] = new_rows1
new_W_D[group2] = new_rows2
for i in all_affected:
    n = np.linalg.norm(new_W_D[i])
    if n > 0:
        new_W_D[i] = new_W_D[i] / n * target_norm
new_b_D = fc2_b.copy()
save_candidate('cand_D', new_W_D, new_b_D)

# Candidate E: group-wise decorrelation with alpha,beta (from candidate6) but no bias change
best_alpha1 = -0.2
best_beta1 = 0.1
best_alpha2 = 2.0
best_beta2 = 1.55
rows1_orig = fc2_w[group1].copy()
mean1_orig = np.mean(rows1_orig, axis=0)
new_rows1_E = rows1_orig.copy()
# mis local indices: group1 = [0,5,6,9], target local=3, mis local=0,1,2
for i_local in [0,1,2]:
    d = new_rows1_E[i_local] - mean1_orig
    new_rows1_E[i_local] = new_rows1_E[i_local] - best_alpha1 * d
d_target = new_rows1_E[3] - mean1_orig
new_rows1_E[3] = new_rows1_E[3] + best_beta1 * d_target
for i in range(4):
    n = np.linalg.norm(new_rows1_E[i])
    if n > 0:
        new_rows1_E[i] = new_rows1_E[i] / n * target_norm
rows2_orig = fc2_w[group2].copy()
mean2_orig = np.mean(rows2_orig, axis=0)
new_rows2_E = rows2_orig.copy()
# group2 = [3,4,8,11], target local=0, mis local=1,2,3
for i_local in [1,2,3]:
    d = new_rows2_E[i_local] - mean2_orig
    new_rows2_E[i_local] = new_rows2_E[i_local] - best_alpha2 * d
d_target2 = new_rows2_E[0] - mean2_orig
new_rows2_E[0] = new_rows2_E[0] + best_beta2 * d_target2
for i in range(4):
    n = np.linalg.norm(new_rows2_E[i])
    if n > 0:
        new_rows2_E[i] = new_rows2_E[i] / n * target_norm
new_W_E = fc2_w.copy()
new_W_E[group1] = new_rows1_E
new_W_E[group2] = new_rows2_E
new_b_E = fc2_b.copy()
save_candidate('cand_E', new_W_E, new_b_E)

print("All candidates saved.")
