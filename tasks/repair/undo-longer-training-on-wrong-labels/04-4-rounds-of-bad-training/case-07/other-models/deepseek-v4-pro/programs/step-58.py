# WHY: create remaining candidates D and E, and candidate with fc1 edit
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
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]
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

# Candidate D: SVD matching
rows1 = fc2_w[group1]
mean1 = np.mean(rows1, axis=0)
centered1 = rows1 - mean1
U1_s, s1, Vt1 = np.linalg.svd(centered1, full_matrices=False)
rows2 = fc2_w[group2]
mean2 = np.mean(rows2, axis=0)
centered2 = rows2 - mean2
U2_s, s2, Vt2 = np.linalg.svd(centered2, full_matrices=False)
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

# Candidate E: group-wise alpha, beta
best_alpha1 = -0.2; best_beta1 = 0.1
best_alpha2 = 2.0; best_beta2 = 1.55
rows1_orig = fc2_w[group1].copy()
mean1_orig = np.mean(rows1_orig, axis=0)
new_rows1_E = rows1_orig.copy()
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

# Candidate F: fc1 edit using difference vectors to suppress target directions
v0 = fc2_w[9] - fc2_w[0]
v5 = fc2_w[9] - fc2_w[5]
v6 = fc2_w[9] - fc2_w[6]
v4 = fc2_w[3] - fc2_w[4]
v8 = fc2_w[3] - fc2_w[8]
v11 = fc2_w[3] - fc2_w[11]
# Stack these 6 directions, pad with zeros to 12
U1_F = np.zeros((128, 12))
U1_F[:, 0] = v0
U1_F[:, 1] = v5
U1_F[:, 2] = v6
U1_F[:, 3] = v4
U1_F[:, 4] = v8
U1_F[:, 5] = v11
# Orthonormalize U1_F columns (they may be linearly dependent)
Q, R = np.linalg.qr(U1_F, mode='reduced')
U1_F = Q  # 128x12 (actually rank might be less, Q will have orthonormal columns)
# Choose V1 to subtract a small multiple of U1_F^T from fc1_w and adjust bias
# The idea: h = ReLU(fc1_w g + fc1_b). We want to reduce the component of h along these directions.
# If we set V1_w = -gamma * U1_F^T, then fc1_w_new = fc1_w - gamma * U1_F @ U1_F^T.
# This projects out the U1_F directions from the hidden representation (before ReLU).
gamma = 0.1
V1_F_w = -gamma * U1_F.T  # 12x128
V1_F_b = np.zeros(12)  # 12
V1_F = np.concatenate([V1_F_w, V1_F_b.reshape(-1,1)], axis=1)  # 12x129
# For fc2, use the same as candidate_final (least-norm orthogonalize, scale, bias adjust)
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
new_W_F = fc2_w + d
for i in all_affected:
    n = np.linalg.norm(new_W_F[i])
    if n > 0:
        new_W_F[i] = new_W_F[i] / n * target_norm
# Bias adjustment using h_zero
h_zero = np.maximum(0, fc1_b)
logits_zero_source = np.array([-1.9525842762354975, -3.7458968828498316, 0.11445937296796757, -0.7269295614632951, -4.803613229355047, -2.1869245495643437, -1.2683092794611206, -2.5341615575488206, -5.894908340411959, 3.9642496283674884, -0.6602669132993136, -4.961087878461163])
target_logit = np.mean(logits_zero_source[unaff_idx])
new_b_F = fc2_b.copy()
for i in all_affected:
    current_logit = np.dot(new_W_F[i], h_zero) + new_b_F[i]
    new_b_F[i] += target_logit - current_logit
save_candidate('cand_F', new_W_F, new_b_F, U1=U1_F, V1=V1_F)

print("All candidates saved.")
