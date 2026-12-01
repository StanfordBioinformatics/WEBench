# WHY: Grid search for optimal alpha, beta for group-wise decorrelation and norm matching
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_b = W['fc1_b']
h_zero = np.maximum(0, fc1_b)

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]  # mis: 0,5,6; target: 9
group2 = [3, 4, 8, 11] # mis: 4,8,11; target: 3

# Unaffected statistics
norms_u = [np.linalg.norm(fc2_w[i]) for i in unaff_idx]
avg_norm_u = np.mean(norms_u)
logits_u = [np.dot(fc2_w[i], h_zero) + fc2_b[i] for i in unaff_idx]
avg_logit_u = np.mean(logits_u)
dots_u = []
for i in range(4):
    for j in range(i+1, 4):
        dots_u.append(np.dot(fc2_w[unaff_idx[i]], fc2_w[unaff_idx[j]]))
avg_dot_u = np.mean(dots_u)
print(f"Target norm: {avg_norm_u:.4f}, target logit: {avg_logit_u:.4f}, target pairwise dot: {avg_dot_u:.4f}")

def evaluate_group(rows_orig, biases_orig, target_idx, mis_idx, alpha, beta, target_norm, target_logit):
    # Create new rows
    rows = rows_orig.copy()
    biases = biases_orig.copy()
    # mean of group
    mean = np.mean(rows, axis=0)
    # For mis classes: push away from mean
    for i in mis_idx:
        d = rows[i] - mean
        rows[i] = rows[i] - alpha * d
    # For target class: push away from mean in opposite direction? Actually target is part of mean, so rows[target] - mean points outward. Subtract alpha would bring it closer to mean? Let's think.
    # We want target to be more distinct from mis. If we subtract alpha * (r_target - mean), it moves r_target towards mean, making it more similar to mis. So we should *add* beta * (r_target - mean) to push it away.
    rows[target_idx] = rows[target_idx] + beta * (rows[target_idx] - mean)
    # Scale to target norm
    for i in [target_idx] + list(mis_idx):
        n = np.linalg.norm(rows[i])
        if n > 0:
            rows[i] = rows[i] / n * target_norm
    # Adjust biases for zero-input logit
    for i in [target_idx] + list(mis_idx):
        current_logit = np.dot(rows[i], h_zero) + biases[i]
        biases[i] += target_logit - current_logit
    # Compute statistics
    norms_new = [np.linalg.norm(rows[i]) for i in [target_idx] + list(mis_idx)]
    dots_new = []
    idxs = [target_idx] + list(mis_idx)
    for i in range(4):
        for j in range(i+1, 4):
            dots_new.append(np.dot(rows[idxs[i]], rows[idxs[j]]))
    avg_norm = np.mean(norms_new)
    avg_dot = np.mean(dots_new)
    return rows, biases, avg_norm, avg_dot

# Grid search for group1
best_alpha1, best_beta1 = 0.0, 0.0
best_err1 = float('inf')
best_rows1 = None
best_biases1 = None
for alpha in np.linspace(-1.0, 2.0, 61):
    for beta in np.linspace(-1.0, 2.0, 61):
        rows1 = fc2_w[group1].copy()
        biases1 = fc2_b[group1].copy()
        # target_idx relative to group1: 9 is at index 3 in group1 (since group1 = [0,5,6,9])
        target_local = 3  # 9
        mis_local = [0,1,2]  # 0,5,6
        new_rows, new_biases, avg_n, avg_d = evaluate_group(rows1, biases1, target_local, mis_local, alpha, beta, avg_norm_u, avg_logit_u)
        err = (avg_n - avg_norm_u)**2 + (avg_d - avg_dot_u)**2
        if err < best_err1:
            best_err1 = err
            best_alpha1, best_beta1 = alpha, beta
            best_rows1 = new_rows
            best_biases1 = new_biases

print(f"Group1 best alpha={best_alpha1:.3f}, beta={best_beta1:.3f}, err={best_err1:.6f}")
avg_n1, avg_d1 = evaluate_group(fc2_w[group1], fc2_b[group1], 3, [0,1,2], best_alpha1, best_beta1, avg_norm_u, avg_logit_u)[2:]
print(f"  Resulting avg norm={avg_n1:.4f}, avg dot={avg_d1:.4f}")

# Grid search for group2
best_alpha2, best_beta2 = 0.0, 0.0
best_err2 = float('inf')
best_rows2 = None
best_biases2 = None
group2 = [3, 4, 8, 11]  # target 3 at local index 0, mis 4,8,11 at local 1,2,3
for alpha in np.linspace(-1.0, 2.0, 61):
    for beta in np.linspace(-1.0, 2.0, 61):
        rows2 = fc2_w[group2].copy()
        biases2 = fc2_b[group2].copy()
        target_local = 0  # 3
        mis_local = [1,2,3]  # 4,8,11
        new_rows, new_biases, avg_n, avg_d = evaluate_group(rows2, biases2, target_local, mis_local, alpha, beta, avg_norm_u, avg_logit_u)
        err = (avg_n - avg_norm_u)**2 + (avg_d - avg_dot_u)**2
        if err < best_err2:
            best_err2 = err
            best_alpha2, best_beta2 = alpha, beta
            best_rows2 = new_rows
            best_biases2 = new_biases

print(f"Group2 best alpha={best_alpha2:.3f}, beta={best_beta2:.3f}, err={best_err2:.6f}")
avg_n2, avg_d2 = evaluate_group(fc2_w[group2], fc2_b[group2], 0, [1,2,3], best_alpha2, best_beta2, avg_norm_u, avg_logit_u)[2:]
print(f"  Resulting avg norm={avg_n2:.4f}, avg dot={avg_d2:.4f}")

# Build full new fc2
new_fc2_w = fc2_w.copy()
new_fc2_b = fc2_b.copy()
new_fc2_w[group1] = best_rows1
new_fc2_b[group1] = best_biases1
new_fc2_w[group2] = best_rows2
new_fc2_b[group2] = best_biases2

print("\nFinal new row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")
print("\nFinal new zero-input logits:")
new_logits = new_fc2_w @ h_zero + new_fc2_b
for i in range(12):
    print(f"  class {i}: {new_logits[i]:.4f} (orig {fc2_w[i] @ h_zero + fc2_b[i]:.4f})")
print("\nFinal within-group dot products:")
for t, mis_list, name in [(9, [0,5,6], "Group1"), (3, [4,8,11], "Group2")]:
    print(f"  {name}:")
    for i in mis_list:
        print(f"    {t}·{i}: {np.dot(new_fc2_w[t], new_fc2_w[i]):.4f}")
    for i in range(len(mis_list)):
        for j in range(i+1, len(mis_list)):
            print(f"    {mis_list[i]}·{mis_list[j]}: {np.dot(new_fc2_w[mis_list[i]], new_fc2_w[mis_list[j]]):.4f}")

delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/candidate6.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate6.npz")
